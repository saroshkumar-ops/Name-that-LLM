import os
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import GroupKFold
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

from features_v2 import extract_forensic_stylometry_features, to_word_shape, to_function_text
from train_forensic_v2 import build_channel_matrices
from sinkhorn import sinkhorn_balance
from metrics import evaluate_predictions, TARGET_MODELS, LABEL_TO_ID, ID_TO_LABEL


class ResidualMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.30):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(x)


class ForensicStyleMLP(nn.Module):
    """
    Deep Residual MLP operating over Dense Forensic Stylometry + 5-Channel Latent SVD Embeddings.
    Models non-linear interactions (e.g., typography x sentence burstiness x function-word SVD)
    that linear Ridge/SVM classifiers cannot express.
    """
    def __init__(self, in_dim: int, hidden_dim: int = 384, num_classes: int = 18):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Dropout(0.15),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.30),
        )
        self.block1 = ResidualMLPBlock(hidden_dim, dropout=0.30)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x):
        h = self.in_proj(x)
        h = self.block1(h)
        return self.head(h)


def run_mlp_v2(data_dir="data", output_dir="submissions", n_components=280, seeds=(42, 101, 2026)):
    start_time = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 75)
    print(f"PHASE 2 - TRACK C: DEEP RESIDUAL STYLOMETRY MLP (SVD-{n_components} + 44 FORENSICS)")
    print(f"Device: {device}")
    print("=" * 75, flush=True)

    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"))
    train_df["target_id"] = train_df["model"].map(LABEL_TO_ID)

    tr_dense = extract_forensic_stylometry_features(train_df)
    te_dense = extract_forensic_stylometry_features(test_df)

    tr_shapes = train_df["text"].apply(to_word_shape).to_numpy()
    te_shapes = test_df["text"].apply(to_word_shape).to_numpy()
    tr_funcs = train_df["text"].apply(to_function_text).to_numpy()
    te_funcs = test_df["text"].apply(to_function_text).to_numpy()
    tr_texts = train_df["text"].fillna("").to_numpy()
    te_texts = test_df["text"].fillna("").to_numpy()

    n_splits = 5
    gkf = GroupKFold(n_splits=n_splits)
    groups = train_df["prompt_id"].values
    y = train_df["target_id"].values

    oof_probs = np.zeros((len(train_df), len(TARGET_MODELS)))
    test_probs = np.zeros((len(test_df), len(TARGET_MODELS)))

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(train_df, y, groups=groups), 1):
        X_tr_sp, X_va_sp, X_te_sp = build_channel_matrices(
            tr_texts[tr_idx], tr_texts[va_idx], te_texts,
            tr_shapes[tr_idx], tr_shapes[va_idx], te_shapes,
            tr_funcs[tr_idx], tr_funcs[va_idx], te_funcs,
        )

        # Fold-safe SVD & StandardScaler
        svd = TruncatedSVD(n_components=n_components, random_state=42 + fold)
        svd_tr = svd.fit_transform(X_tr_sp)
        svd_va = svd.transform(X_va_sp)
        svd_te = svd.transform(X_te_sp)

        sc_svd = StandardScaler()
        svd_tr = sc_svd.fit_transform(svd_tr)
        svd_va = sc_svd.transform(svd_va)
        svd_te = sc_svd.transform(svd_te)

        sc_den = StandardScaler()
        den_tr = np.clip(sc_den.fit_transform(tr_dense.iloc[tr_idx]), -5.0, 5.0)
        den_va = np.clip(sc_den.transform(tr_dense.iloc[va_idx]), -5.0, 5.0)
        den_te = np.clip(sc_den.transform(te_dense), -5.0, 5.0)

        F_tr = np.hstack([svd_tr, den_tr]).astype(np.float32)
        F_va = np.hstack([svd_va, den_va]).astype(np.float32)
        F_te = np.hstack([svd_te, den_te]).astype(np.float32)

        y_tr, y_va = y[tr_idx], y[va_idx]

        fold_va_probs = np.zeros((len(va_idx), len(TARGET_MODELS)))
        fold_te_probs = np.zeros((len(test_df), len(TARGET_MODELS)))

        for seed in seeds:
            torch.manual_seed(seed + fold)
            tr_ds = TensorDataset(torch.tensor(F_tr), torch.tensor(y_tr, dtype=torch.long))
            tr_loader = DataLoader(tr_ds, batch_size=64, shuffle=True)

            model = ForensicStyleMLP(in_dim=F_tr.shape[1], hidden_dim=384, num_classes=len(TARGET_MODELS)).to(device)
            criterion = nn.CrossEntropyLoss(label_smoothing=0.08)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
            epochs = 35
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

            best_acc = 0.0
            best_va = None
            best_te = None

            X_va_t = torch.tensor(F_va, device=device)
            X_te_t = torch.tensor(F_te, device=device)

            for ep in range(epochs):
                model.train()
                for bx, by in tr_loader:
                    bx, by = bx.to(device), by.to(device)
                    optimizer.zero_grad()
                    loss = criterion(model(bx), by)
                    loss.backward()
                    optimizer.step()
                scheduler.step()

                model.eval()
                with torch.no_grad():
                    p_va = torch.softmax(model(X_va_t), dim=1).cpu().numpy()
                    acc = balanced_accuracy_score(y_va, np.argmax(p_va, axis=1))
                    if acc > best_acc:
                        best_acc = acc
                        best_va = p_va
                        best_te = torch.softmax(model(X_te_t), dim=1).cpu().numpy()

            fold_va_probs += best_va / len(seeds)
            fold_te_probs += best_te / len(seeds)

        oof_probs[va_idx] = fold_va_probs
        test_probs += fold_te_probs / n_splits
        fold_acc = balanced_accuracy_score(y_va, np.argmax(fold_va_probs, axis=1))
        print(f"  Fold {fold} | Multi-Seed Residual MLP Bal Acc: {fold_acc:.5f}", flush=True)

    raw_acc = balanced_accuracy_score(y, np.argmax(oof_probs, axis=1))
    sink_acc = balanced_accuracy_score(y, np.argmax(sinkhorn_balance(oof_probs, alpha=0.35), axis=1))
    print(f"\nOverall Residual MLP OOF Balanced Acc: {raw_acc:.5f} (w/ Sinkhorn: {sink_acc:.5f})")

    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, "oof_mlp_v2_probs.npy"), oof_probs)
    np.save(os.path.join(output_dir, "test_mlp_v2_probs.npy"), test_probs)
    print(f"Completed in {time.time() - start_time:.1f}s.", flush=True)
    return raw_acc


if __name__ == "__main__":
    run_mlp_v2()
