import os
import time
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from scipy.special import softmax
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import balanced_accuracy_score

from features_v2 import extract_forensic_stylometry_features, to_word_shape, to_function_text
from train_forensic_v2 import build_channel_matrices
from sinkhorn import sinkhorn_balance
from metrics import evaluate_predictions, TARGET_MODELS, LABEL_TO_ID, ID_TO_LABEL

LAB_GROUPS = {
    "anthropic": ['claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5'],
    "openai": ['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra'],
    "google": ['gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash'],
    "zhipu": ['glm-5.3', 'glm-5.3-flash'],
}


def train_sibling_specialists(data_dir="data", output_dir="submissions"):
    """
    Trains dedicated within-lab sibling specialists (5-Fold GroupKFold) and computes
    a conditional within-lab probability matrix for each multi-model lab.
    """
    start_time = time.time()
    print("=" * 75)
    print("WITHIN-LAB SIBLING SPECIALIST ENGINE (RESIDUAL SIBLING REFINEMENT)")
    print("=" * 75)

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

    # Store full (N, 18) conditional sibling probabilities (normalized within each lab)
    oof_sibling_cond = np.zeros((len(train_df), len(TARGET_MODELS)))
    test_sibling_cond = np.zeros((len(test_df), len(TARGET_MODELS)))

    for fold, (tr_idx, va_idx) in enumerate(gkf.split(train_df, y, groups=groups), 1):
        X_tr_sp, X_va_sp, X_te_sp = build_channel_matrices(
            tr_texts[tr_idx], tr_texts[va_idx], te_texts,
            tr_shapes[tr_idx], tr_shapes[va_idx], te_shapes,
            tr_funcs[tr_idx], tr_funcs[va_idx], te_funcs,
        )
        scaler = StandardScaler()
        d_tr = normalize(np.clip(scaler.fit_transform(tr_dense.iloc[tr_idx]), -5.0, 5.0)) * 0.6
        d_va = normalize(np.clip(scaler.transform(tr_dense.iloc[va_idx]), -5.0, 5.0)) * 0.6
        d_te = normalize(np.clip(scaler.transform(te_dense), -5.0, 5.0)) * 0.6

        X_tr = hstack([X_tr_sp, csr_matrix(d_tr.astype(np.float32))]).tocsr()
        X_va = hstack([X_va_sp, csr_matrix(d_va.astype(np.float32))]).tocsr()
        X_te = hstack([X_te_sp, csr_matrix(d_te.astype(np.float32))]).tocsr()

        y_tr = y[tr_idx]

        for lab_name, lab_models in LAB_GROUPS.items():
            cls_ids = [LABEL_TO_ID[m] for m in lab_models]
            mask_tr = np.isin(y_tr, cls_ids)
            y_lab_tr = y_tr[mask_tr]
            # Remap to 0..len(cls_ids)-1
            remap = {cid: idx for idx, cid in enumerate(cls_ids)}
            y_local = np.array([remap[c] for c in y_lab_tr])

            X_lab_tr = X_tr[mask_tr]
            # Specialist LogisticRegression + Ridge blend strictly inside this lab
            clf_lr = LogisticRegression(C=1.5, max_iter=300, tol=1e-3, class_weight="balanced", random_state=42 + fold)
            clf_lr.fit(X_lab_tr, y_local)
            p_va_lr = clf_lr.predict_proba(X_va)
            p_te_lr = clf_lr.predict_proba(X_te)

            clf_r = RidgeClassifier(alpha=3.0, class_weight="balanced", tol=1e-3, random_state=42 + fold)
            clf_r.fit(X_lab_tr, y_local)
            dec_va = clf_r.decision_function(X_va)
            dec_te = clf_r.decision_function(X_te)
            if dec_va.ndim == 1:
                dec_va = np.column_stack([-dec_va, dec_va])
                dec_te = np.column_stack([-dec_te, dec_te])
            p_va_r = softmax(dec_va * 1.5, axis=1)
            p_te_r = softmax(dec_te * 1.5, axis=1)

            p_va_spec = 0.65 * p_va_lr + 0.35 * p_va_r
            p_te_spec = 0.65 * p_te_lr + 0.35 * p_te_r

            for local_i, global_cid in enumerate(cls_ids):
                oof_sibling_cond[va_idx, global_cid] = p_va_spec[:, local_i]
                test_sibling_cond[:, global_cid] += p_te_spec[:, local_i] / n_splits

        print(f"  Fold {fold} sibling specialists trained.", flush=True)

    # Set single-model labs (qwen, kimi) conditional prob to 1.0
    for single in ['qwen3.8-max', 'kimi-k3']:
        cid = LABEL_TO_ID[single]
        oof_sibling_cond[:, cid] = 1.0
        test_sibling_cond[:, cid] = 1.0

    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, "oof_sibling_cond_probs.npy"), oof_sibling_cond)
    np.save(os.path.join(output_dir, "test_sibling_cond_probs.npy"), test_sibling_cond)
    print(f"Sibling specialist conditionals saved in {time.time() - start_time:.1f}s.")
    return oof_sibling_cond, test_sibling_cond


def apply_sibling_refinement(global_probs: np.ndarray, sibling_cond: np.ndarray, beta: float = 0.25) -> np.ndarray:
    """
    Preserves each lab's total predicted probability mass (`lab_mass`), while gently
    re-allocating probabilities WITHIN the lab toward the specialist's conditional distribution:
      P_refined[lab] = lab_mass * ((1 - beta) * P_global_within_lab + beta * P_sibling_cond)
    """
    out = global_probs.copy().astype(np.float64)
    out = np.clip(out, 1e-12, None)
    out /= out.sum(axis=1, keepdims=True)

    for lab_models in LAB_GROUPS.values():
        cids = [LABEL_TO_ID[m] for m in lab_models]
        lab_block = out[:, cids]
        lab_mass = lab_block.sum(axis=1, keepdims=True)
        within_global = lab_block / np.clip(lab_mass, 1e-12, None)
        within_spec = sibling_cond[:, cids]
        within_spec = np.clip(within_spec, 1e-12, None)
        within_spec /= within_spec.sum(axis=1, keepdims=True)
        out[:, cids] = lab_mass * ((1.0 - beta) * within_global + beta * within_spec)

    return out / out.sum(axis=1, keepdims=True)


if __name__ == "__main__":
    oof_cond, test_cond = train_sibling_specialists()
    # Quick diagnostic on forensic_v2 if available
    raw_path = os.path.join("submissions", "oof_forensic_v2_raw_probs.npy")
    if os.path.exists(raw_path):
        train_df = pd.read_csv("data/train.csv")
        y = train_df["model"].map(LABEL_TO_ID).values
        P_base = np.load(raw_path)
        print("\nEvaluating Sibling Refinement beta sweep on Forensic v2:")
        for beta in [0.0, 0.15, 0.25, 0.35, 0.50]:
            P_ref = apply_sibling_refinement(P_base, oof_cond, beta=beta)
            acc_raw = balanced_accuracy_score(y, np.argmax(P_ref, axis=1))
            acc_sink = balanced_accuracy_score(y, np.argmax(sinkhorn_balance(P_ref, alpha=0.35), axis=1))
            print(f"  beta={beta:.2f} -> Raw: {acc_raw:.5f} | +Sinkhorn(0.35): {acc_sink:.5f}")
