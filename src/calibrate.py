import os
import time
import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix
from scipy.special import softmax
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from features import extract_dense_stylometry_features
from metrics import evaluate_predictions, TARGET_MODELS, LABEL_TO_ID, ID_TO_LABEL

def optimize_class_multipliers(probs, y_true, n_classes=18):
    """
    Finds positive class multipliers w in R^18 to maximize Balanced Accuracy.
    Using Powell/Nelder-Mead optimization on a smoothed surrogate or direct search.
    """
    # Baseline weights
    init_w = np.ones(n_classes)

    def objective(w):
        # We want to maximize balanced accuracy, so minimize -balanced_accuracy
        # Softmax with temperatures/weights
        weighted_probs = probs * np.abs(w)
        preds = np.argmax(weighted_probs, axis=1)
        return -balanced_accuracy_score(y_true, preds)

    res = minimize(
        objective,
        init_w,
        method="Powell",
        options={"maxiter": 20, "ftol": 1e-4}
    )
    opt_w = np.abs(res.x)
    return opt_w

def run_calibrated_pipeline(data_dir="data", output_dir="submissions"):
    start_time = time.time()
    print("=" * 70)
    print("STEP 8: FOLD-SAFE LEAK-FREE THRESHOLD CALIBRATION PIPELINE")
    print("=" * 70)

    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")

    print("\nLoading datasets...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    train_df["target_id"] = train_df["model"].map(LABEL_TO_ID)

    # 1. Feature Extraction
    print("\n[1] Extracting Dense & Sparse Text Representations...")
    train_dense = extract_dense_stylometry_features(train_df)
    test_dense = extract_dense_stylometry_features(test_df)

    char_vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), max_features=35000, sublinear_tf=True)
    char_wb_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=20000, sublinear_tf=True)
    word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=15000, sublinear_tf=True)

    X_train_char = char_vec.fit_transform(train_df["text"])
    X_test_char = char_vec.transform(test_df["text"])

    X_train_char_wb = char_wb_vec.fit_transform(train_df["text"])
    X_test_char_wb = char_wb_vec.transform(test_df["text"])

    X_train_word = word_vec.fit_transform(train_df["text"])
    X_test_word = word_vec.transform(test_df["text"])

    X_train_sparse = hstack([X_train_char, X_train_char_wb, X_train_word]).tocsr()
    X_test_sparse = hstack([X_test_char, X_test_char_wb, X_test_word]).tocsr()

    # 2. 5-Fold GroupKFold Setup
    n_splits = 5
    gkf = GroupKFold(n_splits=n_splits)
    groups = train_df["prompt_id"].values
    y = train_df["target_id"].values

    oof_raw_probs = np.zeros((len(train_df), len(TARGET_MODELS)))
    oof_calibrated_probs = np.zeros((len(train_df), len(TARGET_MODELS)))
    test_raw_probs = np.zeros((len(test_df), len(TARGET_MODELS)))
    test_calibrated_probs = np.zeros((len(test_df), len(TARGET_MODELS)))

    fold_uncalibrated_scores = []
    fold_calibrated_scores = []
    learned_weights_list = []

    print(f"\n[2] Training 5-Fold GroupKFold Models & Computing Out-of-Fold Probabilities...")

    for fold, (train_idx, val_idx) in enumerate(gkf.split(train_df, y, groups=groups), 1):
        scaler = StandardScaler()
        train_dense_scaled = scaler.fit_transform(train_dense.iloc[train_idx])
        val_dense_scaled = scaler.transform(train_dense.iloc[val_idx])
        test_dense_scaled = scaler.transform(test_dense)

        X_tr = hstack([X_train_sparse[train_idx], csr_matrix(train_dense_scaled)]).tocsr()
        X_val = hstack([X_train_sparse[val_idx], csr_matrix(val_dense_scaled)]).tocsr()
        X_te = hstack([X_test_sparse, csr_matrix(test_dense_scaled)]).tocsr()
        y_tr, y_val = y[train_idx], y[val_idx]

        # Fit Ridge Classifier
        ridge = RidgeClassifier(alpha=2.0, class_weight="balanced", random_state=42 + fold)
        ridge.fit(X_tr, y_tr)
        val_decision = ridge.decision_function(X_val)
        val_probs = softmax(val_decision, axis=1)
        oof_raw_probs[val_idx] = val_probs

        test_decision = ridge.decision_function(X_te)
        test_probs = softmax(test_decision, axis=1)
        test_raw_probs += test_probs / n_splits

        # Uncalibrated fold score
        uncal_preds = np.argmax(val_probs, axis=1)
        uncal_acc = balanced_accuracy_score(y_val, uncal_preds)
        fold_uncalibrated_scores.append(uncal_acc)
        print(f"  Fold {fold} Raw Balanced Acc: {uncal_acc:.5f}")

    # Now perform strictly fold-safe calibration
    print(f"\n[3] Optimizing Class Multipliers Fold-Safely (Zero Leakage)...")
    for fold, (train_idx, val_idx) in enumerate(gkf.split(train_df, y, groups=groups), 1):
        # Learn multipliers on train folds only
        opt_w = optimize_class_multipliers(oof_raw_probs[train_idx], y[train_idx])
        learned_weights_list.append(opt_w)

        # Apply to validation fold
        cal_val_probs = oof_raw_probs[val_idx] * opt_w
        oof_calibrated_probs[val_idx] = cal_val_probs
        cal_preds = np.argmax(cal_val_probs, axis=1)
        cal_acc = balanced_accuracy_score(y[val_idx], cal_preds)
        fold_calibrated_scores.append(cal_acc)
        print(f"  Fold {fold} Calibrated Balanced Acc: {cal_acc:.5f} (Delta: {cal_acc - fold_uncalibrated_scores[fold-1]:+.5f})")

    # Average multiplier across folds applied to test set
    mean_weights = np.mean(learned_weights_list, axis=0)
    test_calibrated_probs = test_raw_probs * mean_weights

    # Overall Metrics Comparison
    raw_oof_preds = np.argmax(oof_raw_probs, axis=1)
    cal_oof_preds = np.argmax(oof_calibrated_probs, axis=1)

    raw_overall_acc = balanced_accuracy_score(y, raw_oof_preds)
    cal_overall_acc = balanced_accuracy_score(y, cal_oof_preds)

    print("\n" + "=" * 70)
    print("CALIBRATION RESULTS COMPARISON")
    print("=" * 70)
    print(f"Uncalibrated OOF Balanced Accuracy : {raw_overall_acc:.5f}")
    print(f"CALIBRATED OOF Balanced Accuracy   : {cal_overall_acc:.5f} (Gain: {cal_overall_acc - raw_overall_acc:+.5f} 🚀)")
    print(f"Fold Mean Calibrated Balanced Acc  : {np.mean(fold_calibrated_scores):.5f} ± {np.std(fold_calibrated_scores):.5f}")

    cal_oof_labels = [ID_TO_LABEL[i] for i in cal_oof_preds]
    print("\nDetailed Diagnostics After Threshold Calibration:")
    evaluate_predictions(train_df["model"], cal_oof_labels, verbose=True)

    # Save artifacts
    os.makedirs(output_dir, exist_ok=True)
    test_preds = np.argmax(test_calibrated_probs, axis=1)
    test_labels = [ID_TO_LABEL[i] for i in test_preds]

    submission_df = pd.DataFrame({
        "id": test_df["id"],
        "model": test_labels
    })

    sub_path = os.path.join(output_dir, "submission_calibrated.parquet")
    submission_df.to_parquet(sub_path, index=False)

    if cal_overall_acc > 0.36150:
        primary_sub_path = os.path.join(output_dir, "submission.parquet")
        submission_df.to_parquet(primary_sub_path, index=False)
        print(f"\n[NEW BEST MODEL] Updated {primary_sub_path} with calibrated predictions!")

    oof_save_path = os.path.join(output_dir, "oof_calibrated.csv")
    oof_df = pd.DataFrame({
        "id": train_df["id"],
        "prompt_id": train_df["prompt_id"],
        "true_model": train_df["model"],
        "pred_model": cal_oof_labels
    })
    oof_df.to_csv(oof_save_path, index=False)
    print(f"Calibrated OOF predictions saved to: {oof_save_path}")

    elapsed = time.time() - start_time
    print(f"\nCompleted in {elapsed:.1f} seconds ({elapsed / 60:.2f} mins)")
    return cal_overall_acc

if __name__ == "__main__":
    run_calibrated_pipeline()
