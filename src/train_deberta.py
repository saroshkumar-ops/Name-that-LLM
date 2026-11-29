import os
import time
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_cosine_schedule_with_warmup
from peft import LoraConfig, get_peft_model, TaskType
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score
from metrics import evaluate_predictions, TARGET_MODELS, LABEL_TO_ID, ID_TO_LABEL

class LLMTextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=320):
        self.texts = list(texts)
        self.labels = list(labels) if labels is not None else None
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt"
        )
        item = {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0)
        }
        if self.labels is not None:
            item["label"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

def train_epoch(model, loader, optimizer, scheduler, criterion, device, grad_accum_steps=2):
    model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    for step, batch in enumerate(loader):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["label"].to(device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            loss = criterion(logits, labels) / grad_accum_steps

        loss.backward()

        if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        total_loss += loss.item() * grad_accum_steps

    return total_loss / len(loader)

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_probs = []
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=1).cpu().to(torch.float32).numpy()
        all_probs.append(probs)
    return np.vstack(all_probs)

def run_deberta_pipeline(
    model_name="microsoft/deberta-v3-small",
    data_dir="data",
    output_dir="submissions",
    batch_size=8,
    epochs=4,
    lr=2e-4,
    max_length=300
):
    start_time = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 70)
    print(f"STEP 12: DEEP LEARNING TRANSFORMER ENGINE ({model_name})")
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 70)

    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    train_df["target_id"] = train_df["model"].map(LABEL_TO_ID)

    print(f"\nLoaded {len(train_df)} training samples across {train_df['prompt_id'].nunique()} prompts.")
    print(f"Loaded {len(test_df)} test samples.")

    print(f"\nLoading tokenizer: {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    test_dataset = LLMTextDataset(test_df["text"], None, tokenizer, max_length=max_length)
    test_loader = DataLoader(test_dataset, batch_size=batch_size * 2, shuffle=False)

    n_splits = 5
    gkf = GroupKFold(n_splits=n_splits)
    groups = train_df["prompt_id"].values
    y = train_df["target_id"].values

    oof_probs = np.zeros((len(train_df), len(TARGET_MODELS)))
    test_probs = np.zeros((len(test_df), len(TARGET_MODELS)))
    fold_scores = []

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    print(f"\nTraining 5-Fold GroupKFold DeBERTa-v3 with LoRA (r=8, alpha=16)...")

    for fold, (train_idx, val_idx) in enumerate(gkf.split(train_df, y, groups=groups), 1):
        fold_start = time.time()
        print(f"\n--- [Fold {fold} / {n_splits}] (30 unseen prompts, {len(val_idx)} val samples) ---", flush=True)

        train_sub = train_df.iloc[train_idx]
        val_sub = train_df.iloc[val_idx]

        train_ds = LLMTextDataset(train_sub["text"], train_sub["target_id"], tokenizer, max_length=max_length)
        val_ds = LLMTextDataset(val_sub["text"], val_sub["target_id"], tokenizer, max_length=max_length)

        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size * 2, shuffle=False)

        # Initialize base model with explicit FP32 master weights
        base_model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=18)
        base_model = base_model.to(torch.float32)
        
        # Apply LoRA Adapter and retain FP32 classification head
        peft_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=8,
            lora_alpha=16,
            lora_dropout=0.1,
            target_modules=["query_proj", "value_proj"],
            modules_to_save=["classifier"]
        )
        model = get_peft_model(base_model, peft_config)

        for param in model.parameters():
            if param.requires_grad:
                param.data = param.data.to(torch.float32)

        model = model.to(device)

        if fold == 1:
            model.print_trainable_parameters()

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = (len(train_loader) // 2) * epochs
        warmup_steps = int(total_steps * 0.1)
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

        best_fold_acc = 0.0
        best_val_probs = None

        for epoch in range(1, epochs + 1):
            ep_start = time.time()
            train_loss = train_epoch(model, train_loader, optimizer, scheduler, criterion, device)
            val_probs = evaluate(model, val_loader, device)
            val_preds = np.argmax(val_probs, axis=1)
            val_acc = balanced_accuracy_score(val_sub["target_id"].values, val_preds)

            if val_acc > best_fold_acc:
                best_fold_acc = val_acc
                best_val_probs = val_probs

            print(f"  Epoch {epoch}/{epochs} ({time.time() - ep_start:.1f}s) - Train Loss: {train_loss:.4f} | Val Balanced Acc: {val_acc:.5f}{' 🌟 (Best)' if val_acc == best_fold_acc else ''}", flush=True)

        oof_probs[val_idx] = best_val_probs
        fold_scores.append(best_fold_acc)

        # Predict on test set using best fold model
        test_fold_probs = evaluate(model, test_loader, device)
        test_probs += test_fold_probs / n_splits
        print(f"Fold {fold} finished in {time.time() - fold_start:.1f}s. Peak Balanced Acc: {best_fold_acc:.5f}", flush=True)

        # Clean memory
        del model, base_model, optimizer, scheduler
        torch.cuda.empty_cache()

    # Overall OOF Evaluation
    print("\n" + "=" * 70)
    print("DEBERTA-V3 5-FOLD CROSS-VALIDATION SUMMARY")
    print("=" * 70)
    print(f"Mean Fold Balanced Accuracy: {np.mean(fold_scores):.5f} ± {np.std(fold_scores):.5f}")

    oof_preds = np.argmax(oof_probs, axis=1)
    oof_labels = [ID_TO_LABEL[i] for i in oof_preds]
    overall_metrics = evaluate_predictions(train_df["model"], oof_labels, verbose=True)

    # Save artifacts
    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, "oof_deberta_probs.npy"), oof_probs)
    np.save(os.path.join(output_dir, "test_deberta_probs.npy"), test_probs)

    test_preds = np.argmax(test_probs, axis=1)
    test_labels = [ID_TO_LABEL[i] for i in test_preds]
    sub_df = pd.DataFrame({"id": test_df["id"], "model": test_labels})
    sub_df.to_parquet(os.path.join(output_dir, "submission_deberta.parquet"), index=False)

    oof_df = pd.DataFrame({
        "id": train_df["id"],
        "prompt_id": train_df["prompt_id"],
        "true_model": train_df["model"],
        "pred_model": oof_labels
    })
    oof_df.to_csv(os.path.join(output_dir, "oof_deberta.csv"), index=False)

    elapsed = time.time() - start_time
    print(f"\nDeBERTa-v3 run completed in {elapsed:.1f} seconds ({elapsed / 60:.2f} mins)")
    return overall_metrics["balanced_accuracy"]

if __name__ == "__main__":
    run_deberta_pipeline()
