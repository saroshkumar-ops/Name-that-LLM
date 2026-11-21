import os
import time
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from scipy.special import softmax
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from features import extract_dense_stylometry_features
from metrics import evaluate_predictions, TARGET_MODELS, LABEL_TO_ID, ID_TO_LABEL

def run_fe_pipeline(data_dir="data", output_dir="submissions"):
    start_time = time.time()
    print("=" * 70)
    print("STEP 6 & 7: ADVANCED STYLOMETRY & DUAL LINEAR CLASSIFIER PIPELINE")
    print("=" * 70)

    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")

    print("\nLoading datasets...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    print(f"  Train: {len(train_df)} samples across {train_df['prompt_id'].nunique()} prompts")
    print(f"  Test : {len(test_df)} samples")

    train_df["target_id"] = train_df["model"].map(LABEL_TO_ID)

    # 1. Extract Dense Stylometry Features
    print("\n[Phase 1] Extracting Dense Non-Topical Stylometry Features...")
    train_dense = extract_dense_stylometry_features(train_df)
    test_dense = extract_dense_stylometry_features(test_df)
    dense_cols = list(train_dense.columns)
    print(f"  Extracted {len(dense_cols)} dense features:")
    print(" ", ", ".join(dense_cols))

    # 2. Extract Multi-Level Sparse N-Gram Representations
    print("\n[Phase 2] Fitting Multi-Scale N-Gram TF-IDF Vectorizers...")
    print("  - Character N-Grams (2 to 5): captures subword morphology, spacing & punctuation cadences")
    char_vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        max_features=35000,
        sublinear_tf=True
    )

    print("  - Character Word-Boundary N-Grams (3 to 5): captures prefix/suffix habits & morphosyntax")
    char_wb_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=20000,
        sublinear_tf=True
    )

    print("  - Word N-Grams (1 to 2): captures lexical combinations & phrase structures")
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=15000,
        sublinear_tf=True
    )

    X_train_char = char_vec.fit_transform(train_df["text"])
    X_test_char = char_vec.transform(test_df["text"])

    X_train_char_wb = char_wb_vec.fit_transform(train_df["text"])
    X_test_char_wb = char_wb_vec.transform(test_df["text"])

    X_train_word = word_vec.fit_transform(train_df["text"])
    X_test_word = word_vec.transform(test_df["text"])

    X_train_sparse = hstack([X_train_char, X_train_char_wb, X_train_word]).tocsr()
    X_test_sparse = hstack([X_test_char, X_test_char_wb, X_test_word]).tocsr()
    print(f"  Sparse TF-IDF Matrix Shape: {X_train_sparse.shape[0]} samples × {X_train_sparse.shape[1]} features")

    # 3. 5-Fold GroupKFold Cross-Validation Setup
    n_splits = 5
    gkf = GroupKFold(n_splits=n_splits)
    groups = train_df["prompt_id"].values
    y = train_df["target_id"].values

    # Storage arrays for Model A (Ridge) and Model B (Logistic Regression)
    oof_probs_ridge = np.zeros((len(train_df), len(TARGET_MODELS)))
    oof_probs_lr = np.zeros((len(train_df), len(TARGET_MODELS)))

    test_probs_ridge = np.zeros((len(test_df), len(TARGET_MODELS)))
    test_probs_lr = np.zeros((len(test_df), len(TARGET_MODELS)))

    fold_scores_ridge = []
    fold_scores_lr = []
    fold_scores_blend = []

    print(f"\n[Phase 3] Training 5-Fold GroupKFold Dual Pipelines across {n_splits} prompt groups...")

    for fold, (train_idx, val_idx) in enumerate(gkf.split(train_df, y, groups=groups), 1):
        # Fold-safe scaling of dense features
        scaler = StandardScaler()
        train_dense_scaled = scaler.fit_transform(train_dense.iloc[train_idx])
        val_dense_scaled = scaler.transform(train_dense.iloc[val_idx])
        test_dense_scaled = scaler.transform(test_dense)

        # Concatenate sparse text features with scaled dense stylometric features
        X_tr = hstack([X_train_sparse[train_idx], csr_matrix(train_dense_scaled)]).tocsr()
        X_val = hstack([X_train_sparse[val_idx], csr_matrix(val_dense_scaled)]).tocsr()
        X_te = hstack([X_test_sparse, csr_matrix(test_dense_scaled)]).tocsr()
        y_tr, y_val = y[train_idx], y[val_idx]

        val_prompts = len(np.unique(groups[val_idx]))

        # --- Model A: Tuned Ridge Classifier ---
        ridge = RidgeClassifier(alpha=2.0, class_weight="balanced", random_state=42 + fold)
        ridge.fit(X_tr, y_tr)
        val_ridge_decision = ridge.decision_function(X_val)
        val_ridge_probs = softmax(val_ridge_decision, axis=1)
        oof_probs_ridge[val_idx] = val_ridge_probs

        test_ridge_decision = ridge.decision_function(X_te)
        test_probs_ridge += softmax(test_ridge_decision, axis=1) / n_splits

        # --- Model B: Multinomial Logistic Regression ---
        lr = LogisticRegression(C=0.8, penalty="l2", solver="lbfgs", max_iter=1000, class_weight="balanced", random_state=42 + fold)
        lr.fit(X_tr, y_tr)
        val_lr_probs = lr.predict_proba(X_val)
        oof_probs_lr[val_idx] = val_lr_probs

        test_probs_lr += lr.predict_proba(X_te) / n_splits

        # --- Fold Scoring ---
        pred_ridge = np.argmax(val_ridge_probs, axis=1)
        pred_lr = np.argmax(val_lr_probs, axis=1)
        pred_blend = np.argmax(0.5 * val_ridge_probs + 0.5 * val_lr_probs, axis=1)

        acc_ridge = balanced_accuracy_score(y_val, pred_ridge)
        acc_lr = balanced_accuracy_score(y_val, pred_lr)
        acc_blend = balanced_accuracy_score(y_val, pred_blend)

        fold_scores_ridge.append(acc_ridge)
        fold_scores_lr.append(acc_lr)
        fold_scores_blend.append(acc_blend)

        print(f"  Fold {fold} ({val_prompts} unseen prompts, {len(val_idx)} samples):")
        print(f"    • Ridge Balanced Acc : {acc_ridge:.5f}")
        print(f"    • LogReg Balanced Acc: {acc_lr:.5f}")
        print(f"    • Blend Balanced Acc : {acc_blend:.5f}")

    # Overall Out-Of-Fold Evaluation
    print("\n" + "=" * 70)
    print("OVERALL 5-FOLD CROSS-VALIDATION SUMMARY")
    print("=" * 70)
    print(f"Model A (Ridge + Stylometry) : Mean = {np.mean(fold_scores_ridge):.5f} ± {np.std(fold_scores_ridge):.5f}")
    print(f"Model B (LogReg + Stylometry): Mean = {np.mean(fold_scores_lr):.5f} ± {np.std(fold_scores_lr):.5f}")
    print(f"Model C (Dual Blend Ensemble): Mean = {np.mean(fold_scores_blend):.5f} ± {np.std(fold_scores_blend):.5f}")

    # Optimal Blending Search
    print("\n[Phase 4] Optimizing Blend Weights between Ridge & LogReg...")
    best_w = 0.5
    best_score = 0.0
    for w in np.linspace(0.0, 1.0, 101):
        combined = w * oof_probs_ridge + (1.0 - w) * oof_probs_lr
        preds = np.argmax(combined, axis=1)
        score = balanced_accuracy_score(y, preds)
        if score > best_score:
            best_score = score
            best_w = w

    print(f"  Optimal Weights: {best_w:.2f} * Ridge + {1.0 - best_w:.2f} * LogReg")
    print(f"  Optimal Blended OOF Balanced Accuracy: {best_score:.5f}")

    final_oof_probs = best_w * oof_probs_ridge + (1.0 - best_w) * oof_probs_lr
    final_oof_preds = np.argmax(final_oof_probs, axis=1)
    final_oof_labels = [ID_TO_LABEL[i] for i in final_oof_preds]

    print("\nDetailed Diagnostics for Final Ensemble:")
    evaluate_predictions(train_df["model"], final_oof_labels, verbose=True)

    # 4. Save Final Submissions & Artifacts
    os.makedirs(output_dir, exist_ok=True)
    final_test_probs = best_w * test_probs_ridge + (1.0 - best_w) * test_probs_lr
    final_test_preds = np.argmax(final_test_probs, axis=1)
    final_test_labels = [ID_TO_LABEL[i] for i in final_test_preds]

    submission_df = pd.DataFrame({
        "id": test_df["id"],
        "model": final_test_labels
    })

    sub_path = os.path.join(output_dir, "submission_fe_blend.parquet")
    submission_df.to_parquet(sub_path, index=False)
    
    # Also overwrite the primary submission.parquet with our new best
    primary_sub_path = os.path.join(output_dir, "submission.parquet")
    submission_df.to_parquet(primary_sub_path, index=False)

    print(f"\nSubmissions saved to:")
    print(f"  - {sub_path}")
    print(f"  - {primary_sub_path}")

    # Save OOF predictions and probability matrices
    np.save(os.path.join(output_dir, "oof_fe_probs.npy"), final_oof_probs)
    np.save(os.path.join(output_dir, "test_fe_probs.npy"), final_test_probs)

    oof_save_path = os.path.join(output_dir, "oof_fe_blend.csv")
    oof_df = pd.DataFrame({
        "id": train_df["id"],
        "prompt_id": train_df["prompt_id"],
        "true_model": train_df["model"],
        "pred_model": final_oof_labels
    })
    oof_df.to_csv(oof_save_path, index=False)
    print(f"OOF predictions saved to: {oof_save_path}")

    elapsed = time.time() - start_time
    print(f"\nPipeline completed in {elapsed:.1f} seconds ({elapsed / 60:.2f} mins)")
    return best_score

if __name__ == "__main__":
    run_fe_pipeline()
