import os
import time
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeClassifier, LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from metrics import evaluate_predictions, TARGET_MODELS, LABEL_TO_ID, ID_TO_LABEL

def run_baseline(data_dir="data", output_dir="submissions"):
    start_time = time.time()
    print("=" * 70)
    print("STEP 5: 5-FOLD GROUP-KFOLD STYLOMETRY BASELINE (TF-IDF + RIDGE)")
    print("=" * 70)

    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")
    sub_template_path = os.path.join(data_dir, "sample_submission.parquet")

    print("\nLoading datasets...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    sub_template = pd.read_parquet(sub_template_path)

    print(f"  Train: {len(train_df)} samples across {train_df['prompt_id'].nunique()} prompts")
    print(f"  Test : {len(test_df)} samples")

    # Encode target labels
    train_df["target_id"] = train_df["model"].map(LABEL_TO_ID)

    # 1. Feature Extraction: Dual Word & Character N-Grams
    print("\nExtracting Stylometric TF-IDF Representations...")
    print("  - Character n-grams (3 to 5): captures subword morphology, punctuation & formatting habits")
    char_vec = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        max_features=25000,
        sublinear_tf=True
    )
    
    print("  - Word n-grams (1 to 2): captures lexical combinations & phrase structures")
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=15000,
        sublinear_tf=True
    )

    X_train_char = char_vec.fit_transform(train_df["text"])
    X_test_char = char_vec.transform(test_df["text"])

    X_train_word = word_vec.fit_transform(train_df["text"])
    X_test_word = word_vec.transform(test_df["text"])

    X_train = hstack([X_train_char, X_train_word]).tocsr()
    X_test = hstack([X_test_char, X_test_word]).tocsr()
    print(f"  Total Sparse Feature Matrix Shape: {X_train.shape[0]} samples × {X_train.shape[1]} features")

    # 2. Leak-Free Validation: GroupKFold on prompt_id
    n_splits = 5
    gkf = GroupKFold(n_splits=n_splits)
    groups = train_df["prompt_id"].values
    y = train_df["target_id"].values

    oof_preds = np.zeros(len(train_df), dtype=int)
    oof_probs = np.zeros((len(train_df), len(TARGET_MODELS)))
    test_decision_scores = np.zeros((len(test_df), len(TARGET_MODELS)))
    fold_scores = []

    print(f"\nTraining 5-Fold GroupKFold Ridge Classifier across {n_splits} prompt groups...")

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X_train, y, groups=groups), 1):
        X_tr, y_tr = X_train[train_idx], y[train_idx]
        X_val, y_val = X_train[val_idx], y[val_idx]
        val_prompts = len(np.unique(groups[val_idx]))

        model = RidgeClassifier(alpha=1.5, class_weight="balanced", random_state=42 + fold)
        model.fit(X_tr, y_tr)

        # Decision function values (margins)
        val_scores = model.decision_function(X_val)
        val_pred = np.argmax(val_scores, axis=1)
        
        oof_preds[val_idx] = val_pred
        oof_probs[val_idx] = val_scores

        fold_bal_acc = balanced_accuracy_score(y_val, val_pred)
        fold_scores.append(fold_bal_acc)
        print(f"  Fold {fold} ({val_prompts} unseen prompts, {len(val_idx)} samples) Balanced Acc: {fold_bal_acc:.5f}")

        # Accumulate test scores
        test_scores = model.decision_function(X_test)
        test_decision_scores += test_scores / n_splits

    # Overall OOF Evaluation
    print("\n" + "=" * 70)
    print("OVERALL CROSS-VALIDATION RESULTS (5-FOLD GROUP-KFOLD)")
    print("=" * 70)
    print(f"Mean Fold Balanced Accuracy: {np.mean(fold_scores):.5f} ± {np.std(fold_scores):.5f}")

    oof_model_preds = [ID_TO_LABEL[i] for i in oof_preds]
    overall_metrics = evaluate_predictions(train_df["model"], oof_model_preds, verbose=True)

    # 3. Generate Submission Artifacts
    os.makedirs(output_dir, exist_ok=True)
    test_preds = np.argmax(test_decision_scores, axis=1)
    test_model_preds = [ID_TO_LABEL[i] for i in test_preds]

    submission_df = pd.DataFrame({
        "id": test_df["id"],
        "model": test_model_preds
    })

    sub_path = os.path.join(output_dir, "submission.parquet")
    submission_df.to_parquet(sub_path, index=False)
    print(f"\nSubmission successfully saved to: {sub_path}")
    print(f"Submission verification:\n{submission_df.head()}")

    # Save OOF predictions
    oof_save_path = os.path.join(output_dir, "oof_baseline_ridge.csv")
    oof_df = pd.DataFrame({
        "id": train_df["id"],
        "prompt_id": train_df["prompt_id"],
        "true_model": train_df["model"],
        "pred_model": oof_model_preds
    })
    oof_df.to_csv(oof_save_path, index=False)
    print(f"OOF predictions saved to: {oof_save_path}")

    elapsed = time.time() - start_time
    print(f"\nBaseline run completed in {elapsed:.1f} seconds ({elapsed / 60:.2f} mins)")
    return overall_metrics["balanced_accuracy"]

if __name__ == "__main__":
    run_baseline()
