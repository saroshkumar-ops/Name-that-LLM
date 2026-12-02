import os
import time
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from scipy.special import softmax
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import balanced_accuracy_score

from features_v2 import extract_forensic_stylometry_features, to_word_shape, to_function_text
from sinkhorn import sinkhorn_balance, apply_fold_safe_typo_priors
from metrics import evaluate_predictions, TARGET_MODELS, LABEL_TO_ID, ID_TO_LABEL


def build_channel_matrices(train_texts, val_texts, test_texts, tr_shapes, va_shapes, te_shapes, tr_funcs, va_funcs, te_funcs):
    # 1. Character N-grams (2-5): typography, punctuation spacing, contractions
    char_vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3, max_features=35000, sublinear_tf=True, dtype=np.float32)
    # 2. Word-boundary Character N-grams (3-5): prefixes, suffixes, morphosyntax
    cwb_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=20000, sublinear_tf=True, dtype=np.float32)
    # 3. Topic-free Word Shape N-grams (1-3): capitalization, digits, hyphen structures
    shape_vec = TfidfVectorizer(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 3), min_df=3, max_features=15000, sublinear_tf=True, dtype=np.float32)
    # 4. Topic-free Function-Word & Connector N-grams (1-3): discourse & syntactic transitions
    func_vec = TfidfVectorizer(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 3), min_df=3, max_features=15000, sublinear_tf=True, dtype=np.float32)
    # 5. Filtered Word N-grams (1-2): lexical choices
    word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, max_features=15000, sublinear_tf=True, dtype=np.float32)

    X_tr = hstack([
        char_vec.fit_transform(train_texts),
        cwb_vec.fit_transform(train_texts),
        shape_vec.fit_transform(tr_shapes),
        func_vec.fit_transform(tr_funcs),
        word_vec.fit_transform(train_texts),
    ])
    X_va = hstack([
        char_vec.transform(val_texts),
        cwb_vec.transform(val_texts),
        shape_vec.transform(va_shapes),
        func_vec.transform(va_funcs),
        word_vec.transform(val_texts),
    ])
    X_te = hstack([
        char_vec.transform(test_texts),
        cwb_vec.transform(test_texts),
        shape_vec.transform(te_shapes),
        func_vec.transform(te_funcs),
        word_vec.transform(test_texts),
    ])
    return X_tr, X_va, X_te


def run_forensic_v2(data_dir="data", output_dir="submissions"):
    start_time = time.time()
    print("=" * 75)
    print("PHASE 2 - TRACK A: 5-CHANNEL FORENSIC STYLOMETRY + SINKHORN BALANCING")
    print("=" * 75)

    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"))
    train_df["target_id"] = train_df["model"].map(LABEL_TO_ID)

    print(f"\nLoaded {len(train_df):,} train rows ({train_df['prompt_id'].nunique()} prompts) and {len(test_df):,} test rows.")

    print("\n[1/4] Extracting 40+ Forensic Dense Features + Word Shapes + Function Texts...")
    tr_dense = extract_forensic_stylometry_features(train_df)
    te_dense = extract_forensic_stylometry_features(test_df)
    print(f"  Dense features extracted: {tr_dense.shape[1]} features")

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

    oof_ridge = np.zeros((len(train_df), len(TARGET_MODELS)))
    oof_lr = np.zeros((len(train_df), len(TARGET_MODELS)))
    oof_svc = np.zeros((len(train_df), len(TARGET_MODELS)))
    oof_typo = np.zeros((len(train_df), len(TARGET_MODELS)))

    test_ridge = np.zeros((len(test_df), len(TARGET_MODELS)))
    test_lr = np.zeros((len(test_df), len(TARGET_MODELS)))
    test_svc = np.zeros((len(test_df), len(TARGET_MODELS)))

    print("\n[2/4] Running Strictly Leak-Free 5-Fold GroupKFold Training...")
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
        y_tr, y_va = y[tr_idx], y[va_idx]

        # Estimator 1: RidgeClassifier
        ridge = RidgeClassifier(alpha=4.0, class_weight="balanced", tol=1e-3, random_state=42 + fold)
        ridge.fit(X_tr, y_tr)
        p_va_r = softmax(ridge.decision_function(X_va) * 1.5, axis=1)
        p_te_r = softmax(ridge.decision_function(X_te) * 1.5, axis=1)
        oof_ridge[va_idx] = p_va_r
        test_ridge += p_te_r / n_splits

        # Estimator 2: Multinomial LogisticRegression
        lr = LogisticRegression(C=1.5, max_iter=300, tol=1e-3, class_weight="balanced", random_state=42 + fold)
        lr.fit(X_tr, y_tr)
        p_va_l = lr.predict_proba(X_va)
        p_te_l = lr.predict_proba(X_te)
        oof_lr[va_idx] = p_va_l
        test_lr += p_te_l / n_splits

        # Estimator 3: LinearSVC (max-margin)
        svc = LinearSVC(C=0.40, dual=True, class_weight="balanced", tol=1e-3, max_iter=1000, random_state=42 + fold)
        svc.fit(X_tr, y_tr)
        p_va_s = softmax(svc.decision_function(X_va) * 2.0, axis=1)
        p_te_s = softmax(svc.decision_function(X_te) * 2.0, axis=1)
        oof_svc[va_idx] = p_va_s
        test_svc += p_te_s / n_splits

        # Fold-safe Typographic Gate check on combined fold probs
        p_va_mix = 0.45 * p_va_r + 0.25 * p_va_l + 0.30 * p_va_s
        p_va_typo = apply_fold_safe_typo_priors(
            p_va_mix, train_df["text"].iloc[tr_idx], y_tr, train_df["text"].iloc[va_idx], zero_penalty=0.15
        )
        oof_typo[va_idx] = p_va_typo

        acc_r = balanced_accuracy_score(y_va, np.argmax(p_va_r, axis=1))
        acc_l = balanced_accuracy_score(y_va, np.argmax(p_va_l, axis=1))
        acc_s = balanced_accuracy_score(y_va, np.argmax(p_va_s, axis=1))
        acc_m = balanced_accuracy_score(y_va, np.argmax(p_va_mix, axis=1))
        acc_t = balanced_accuracy_score(y_va, np.argmax(p_va_typo, axis=1))
        print(f"  Fold {fold} | Ridge: {acc_r:.4f} | LogReg: {acc_l:.4f} | LinearSVC: {acc_s:.4f} | Mix: {acc_m:.4f} | +Typo: {acc_t:.4f}", flush=True)

    print("\n[3/4] Out-Of-Fold Ablation Summary:")
    print(f"  1. Ridge (5-Channel Forensic)    : {balanced_accuracy_score(y, np.argmax(oof_ridge, axis=1)):.5f}")
    print(f"  2. LogReg (5-Channel Forensic)   : {balanced_accuracy_score(y, np.argmax(oof_lr, axis=1)):.5f}")
    print(f"  3. LinearSVC (5-Channel Forensic): {balanced_accuracy_score(y, np.argmax(oof_svc, axis=1)):.5f}")

    # Find best convex combination across the 3 linear paradigms
    best_acc = 0.0
    best_w = (0.45, 0.25, 0.30)
    for wr in np.linspace(0.0, 1.0, 21):
        for wl in np.linspace(0.0, 1.0 - wr, 21):
            ws = max(0.0, 1.0 - wr - wl)
            p_blend = wr * oof_ridge + wl * oof_lr + ws * oof_svc
            acc = balanced_accuracy_score(y, np.argmax(p_blend, axis=1))
            if acc > best_acc:
                best_acc = acc
                best_w = (wr, wl, ws)

    wr, wl, ws = best_w
    oof_raw = wr * oof_ridge + wl * oof_lr + ws * oof_svc
    test_raw = wr * test_ridge + wl * test_lr + ws * test_svc
    print(f"  4. Optimal Raw 3-Model Mix ({wr:.2f}/{wl:.2f}/{ws:.2f}): {best_acc:.5f}")

    # Apply fold-safe Typographic Gate with optimal weights
    oof_gated = np.zeros_like(oof_raw)
    for _, (tr_idx, va_idx) in enumerate(gkf.split(train_df, y, groups=groups)):
        oof_gated[va_idx] = apply_fold_safe_typo_priors(
            oof_raw[va_idx], train_df["text"].iloc[tr_idx], y[tr_idx], train_df["text"].iloc[va_idx], zero_penalty=0.15
        )
    acc_gated = balanced_accuracy_score(y, np.argmax(oof_gated, axis=1))
    print(f"  5. + Fold-Safe Typographic Gate  : {acc_gated:.5f}")

    test_gated = apply_fold_safe_typo_priors(
        test_raw, train_df["text"], y, test_df["text"], zero_penalty=0.15
    )

    # Apply Sinkhorn Marginal Balancing (unsupervised optimal transport!)
    print("\n[4/4] Evaluating Sinkhorn Marginal Balancing (α sweep):")
    base_for_sinkhorn = oof_gated if acc_gated >= best_acc else oof_raw
    test_for_sinkhorn = test_gated if acc_gated >= best_acc else test_raw

    best_sink_acc = balanced_accuracy_score(y, np.argmax(base_for_sinkhorn, axis=1))
    best_alpha = 0.0
    for alpha in [0.0, 0.15, 0.25, 0.35, 0.50, 0.70]:
        p_sink = sinkhorn_balance(base_for_sinkhorn, alpha=alpha) if alpha > 0 else base_for_sinkhorn
        acc_s = balanced_accuracy_score(y, np.argmax(p_sink, axis=1))
        print(f"    • Sinkhorn alpha={alpha:.2f} -> OOF Balanced Acc: {acc_s:.5f}")
        if acc_s > best_sink_acc:
            best_sink_acc = acc_s
            best_alpha = alpha

    final_oof = sinkhorn_balance(base_for_sinkhorn, alpha=best_alpha) if best_alpha > 0 else base_for_sinkhorn
    final_test = sinkhorn_balance(test_for_sinkhorn, alpha=best_alpha) if best_alpha > 0 else test_for_sinkhorn

    final_labels = [ID_TO_LABEL[i] for i in np.argmax(final_oof, axis=1)]
    print("\nDetailed Classification Report (Forensic v2 Final):")
    evaluate_predictions(train_df["model"], final_labels, verbose=True)

    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, "oof_forensic_v2_probs.npy"), final_oof)
    np.save(os.path.join(output_dir, "test_forensic_v2_probs.npy"), final_test)
    np.save(os.path.join(output_dir, "oof_forensic_v2_raw_probs.npy"), base_for_sinkhorn)
    np.save(os.path.join(output_dir, "test_forensic_v2_raw_probs.npy"), test_for_sinkhorn)

    print(f"\nForensic v2 finished in {time.time() - start_time:.1f}s. Best OOF Balanced Acc: {best_sink_acc:.5f}")
    return best_sink_acc


if __name__ == "__main__":
    run_forensic_v2()
