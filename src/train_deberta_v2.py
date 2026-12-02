import os
import math
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, AutoConfig, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

from features_v2 import extract_forensic_stylometry_features
from sinkhorn import sinkhorn_balance
from metrics import evaluate_predictions, TARGET_MODELS, LABEL_TO_ID, ID_TO_LABEL


class MultimodalStyleDataset(Dataset):
    def __init__(self, texts, dense_feats, labels, tokenizer, max_length=384):
        self.texts = list(texts)
        self.dense_feats = np.asarray(dense_feats, dtype=np.float32)
        self.labels = list(labels) if labels is not None else None
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            str(self.texts[idx]),
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        item = {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "dense": torch.tensor(self.dense_feats[idx], dtype=torch.float32),
        }
        if self.labels is not None:
            item["label"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


class WeightedLayerAttentionPooling(nn.Module):
    """
    Learns a softmax-weighted combination across the last K transformer hidden layers
    (capturing syntactic & punctuation signals from middle layers alongside semantic top layers),
    then applies both Mean Pooling and Learned Attention Pooling across non-padding tokens.
    """
    def __init__(self, hidden_size: int, num_layers: int = 4):
        super().__init__()
        self.num_layers = num_layers
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))
        self.attn = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1)
        )

    def forward(self, hidden_states, attention_mask):
        # Stack last num_layers: shape (K, B, T, H)
        selected = torch.stack(hidden_states[-self.num_layers:], dim=0)
        weights = torch.softmax(self.layer_weights, dim=0).view(-1, 1, 1, 1)
        seq_out = (weights * selected).sum(dim=0)  # (B, T, H)

        mask = attention_mask.unsqueeze(-1).float()  # (B, T, 1)
        # Mean pooling
        mean_pool = (seq_out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)

        # Learned attention pooling
        attn_scores = self.attn(seq_out).squeeze(-1)  # (B, T)
        attn_scores = attn_scores.masked_fill(attention_mask == 0, -1e4)
        attn_probs = torch.softmax(attn_scores, dim=1).unsqueeze(-1)
        attn_pool = (seq_out * attn_probs).sum(dim=1)

        return torch.cat([mean_pool, attn_pool], dim=-1)  # (B, 2*H)


class ForensicDeBERTaClassifier(nn.Module):
    """
    Multi-Modal Authorship Attribution Network:
    Fuses Disentangled Relative-Attention Transformer representations (Multi-Layer + Attention Pool)
    with 44 explicit non-topical Forensic Stylometric features via LayerNorm + Residual MLP.
    """
    def __init__(self, model_name: str, dense_dim: int, num_classes: int = 18, lora_r: int = 16):
        super().__init__()
        config = AutoConfig.from_pretrained(model_name, output_hidden_states=True)
        base_backbone = AutoModel.from_pretrained(model_name, config=config).to(torch.float32)

        peft_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_r * 2,
            lora_dropout=0.1,
            target_modules=["query_proj", "key_proj", "value_proj", "dense"],
            bias="none"
        )
        self.backbone = get_peft_model(base_backbone, peft_config)
        # Ensure all trainable LoRA params stay FP32 master weights
        for p in self.backbone.parameters():
            if p.requires_grad:
                p.data = p.data.to(torch.float32)

        hidden_size = config.hidden_size
        self.pooling = WeightedLayerAttentionPooling(hidden_size, num_layers=4)
        self.text_norm = nn.LayerNorm(hidden_size * 2)
        self.dense_proj = nn.Sequential(
            nn.LayerNorm(dense_dim),
            nn.Linear(dense_dim, 128),
            nn.GELU(),
            nn.Dropout(0.15)
        )
        fused_dim = hidden_size * 2 + 128
        self.classifier = nn.Sequential(
            nn.Dropout(0.20),
            nn.Linear(fused_dim, 256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, num_classes)
        )

    def forward(self, input_ids, attention_mask, dense):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        text_vec = self.pooling(outputs.hidden_states, attention_mask)
        text_vec = self.text_norm(text_vec)
        style_vec = self.dense_proj(dense)
        fused = torch.cat([text_vec, style_vec], dim=-1)
        return self.classifier(fused)


def train_epoch(model, loader, optimizer, scheduler, criterion, device, grad_accum_steps=2):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        dense = batch["dense"].to(device)
        labels = batch["label"].to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=input_ids, attention_mask=attention_mask, dense=dense)
            loss = criterion(logits.float(), labels) / grad_accum_steps

        loss.backward()

        if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * grad_accum_steps

    return total_loss / len(loader)


@torch.no_grad()
def predict_probs(model, loader, device):
    model.eval()
    all_probs = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        dense = batch["dense"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=input_ids, attention_mask=attention_mask, dense=dense)
            probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
        all_probs.append(probs)
    return np.vstack(all_probs)


def run_deberta_v2_pipeline(
    model_name="microsoft/deberta-v3-small",
    data_dir="data",
    output_dir="submissions",
    batch_size=6,
    grad_accum=3,
    epochs=7,
    backbone_lr=3e-4,
    head_lr=1e-3,
    max_length=352,
    lora_r=16,
):
    start_time = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 75)
    print(f"PHASE 2 - TRACK B: MULTIMODAL DEBERTA-V3 + ATTN POOL + STYLOMETRY ({model_name})")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 75, flush=True)

    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"))
    train_df["target_id"] = train_df["model"].map(LABEL_TO_ID)

    print(f"Loaded {len(train_df):,} train rows ({train_df['prompt_id'].nunique()} prompts) and {len(test_df):,} test rows.", flush=True)
    dense_tr_df = extract_forensic_stylometry_features(train_df)
    dense_te_df = extract_forensic_stylometry_features(test_df)
    dense_dim = dense_tr_df.shape[1]
    print(f"Fusing {dense_dim} dense forensic stylometric signals directly into Transformer head.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    n_splits = 5
    gkf = GroupKFold(n_splits=n_splits)
    groups = train_df["prompt_id"].values
    y = train_df["target_id"].values

    oof_probs = np.zeros((len(train_df), len(TARGET_MODELS)))
    test_probs = np.zeros((len(test_df), len(TARGET_MODELS)))
    fold_scores = []

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(train_df, y, groups=groups), 1):
        fold_start = time.time()
        print(f"\n--- [Fold {fold} / {n_splits}] ({len(va_idx)} unseen-prompt val samples) ---", flush=True)

        scaler = StandardScaler()
        d_tr = np.clip(scaler.fit_transform(dense_tr_df.iloc[tr_idx]), -5.0, 5.0)
        d_va = np.clip(scaler.transform(dense_tr_df.iloc[va_idx]), -5.0, 5.0)
        d_te = np.clip(scaler.transform(dense_te_df), -5.0, 5.0)

        tr_ds = MultimodalStyleDataset(train_df["text"].iloc[tr_idx], d_tr, y[tr_idx], tokenizer, max_length=max_length)
        va_ds = MultimodalStyleDataset(train_df["text"].iloc[va_idx], d_va, y[va_idx], tokenizer, max_length=max_length)
        te_ds = MultimodalStyleDataset(test_df["text"], d_te, None, tokenizer, max_length=max_length)

        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)
        va_loader = DataLoader(va_ds, batch_size=batch_size * 2, shuffle=False)
        te_loader = DataLoader(te_ds, batch_size=batch_size * 2, shuffle=False)

        model = ForensicDeBERTaClassifier(model_name, dense_dim=dense_dim, num_classes=len(TARGET_MODELS), lora_r=lora_r).to(device)
        if fold == 1:
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            total = sum(p.numel() for p in model.parameters())
            print(f"Trainable params: {trainable:,} / {total:,} ({100.0 * trainable / total:.2f}%)", flush=True)

        # Differential Learning Rates: Backbone LoRA vs New Pooling/Fusion Head
        backbone_params = [p for p in model.backbone.parameters() if p.requires_grad]
        head_params = list(model.pooling.parameters()) + list(model.text_norm.parameters()) + list(model.dense_proj.parameters()) + list(model.classifier.parameters())

        optimizer = torch.optim.AdamW([
            {"params": backbone_params, "lr": backbone_lr, "weight_decay": 0.01},
            {"params": head_params, "lr": head_lr, "weight_decay": 0.01},
        ])

        steps_per_epoch = math.ceil(len(tr_loader) / grad_accum)
        total_steps = steps_per_epoch * epochs
        warmup_steps = int(total_steps * 0.1)
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

        best_acc = 0.0
        best_val_probs = None
        best_test_fold_probs = None

        for epoch in range(1, epochs + 1):
            ep_t0 = time.time()
            loss = train_epoch(model, tr_loader, optimizer, scheduler, criterion, device, grad_accum_steps=grad_accum)
            val_probs = predict_probs(model, va_loader, device)
            val_acc = balanced_accuracy_score(y[va_idx], np.argmax(val_probs, axis=1))

            marker = ""
            if val_acc > best_acc:
                best_acc = val_acc
                best_val_probs = val_probs
                best_test_fold_probs = predict_probs(model, te_loader, device)
                marker = " * (Best)"

            print(f"  Epoch {epoch}/{epochs} ({time.time() - ep_t0:.1f}s) | Loss: {loss:.4f} | Val Bal Acc: {val_acc:.5f}{marker}", flush=True)

        oof_probs[va_idx] = best_val_probs
        test_probs += best_test_fold_probs / n_splits
        fold_scores.append(best_acc)
        print(f"Fold {fold} complete in {time.time() - fold_start:.1f}s | Peak Bal Acc: {best_acc:.5f}", flush=True)

        del model, optimizer, scheduler
        torch.cuda.empty_cache()

    print("\n" + "=" * 75)
    print("MULTIMODAL DEBERTA-V3 5-FOLD CROSS-VALIDATION SUMMARY")
    print("=" * 75)
    raw_oof_acc = balanced_accuracy_score(y, np.argmax(oof_probs, axis=1))
    sink_oof = sinkhorn_balance(oof_probs, alpha=0.35)
    sink_oof_acc = balanced_accuracy_score(y, np.argmax(sink_oof, axis=1))
    print(f"Mean Fold Peak Bal Acc : {np.mean(fold_scores):.5f} +/- {np.std(fold_scores):.5f}")
    print(f"Overall OOF Raw        : {raw_oof_acc:.5f}")
    print(f"Overall OOF + Sinkhorn : {sink_oof_acc:.5f}")

    oof_labels = [ID_TO_LABEL[i] for i in np.argmax(oof_probs, axis=1)]
    evaluate_predictions(train_df["model"], oof_labels, verbose=True)

    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, "oof_deberta_v2_probs.npy"), oof_probs)
    np.save(os.path.join(output_dir, "test_deberta_v2_probs.npy"), test_probs)

    print(f"\nCompleted in {(time.time() - start_time) / 60:.2f} mins.", flush=True)
    return raw_oof_acc


if __name__ == "__main__":
    run_deberta_v2_pipeline()
