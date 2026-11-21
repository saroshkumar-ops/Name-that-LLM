import os
import time
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.model_selection import GroupKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score
import lightgbm as lgb
from features import extract_dense_stylometry_features
from metrics import evaluate_predictions, TARGET_MODELS, LABEL_TO_ID, ID_TO_LABEL

def run_lgb_pipeline(data_dir="data", output_dir="submissions"):
    start_time = time.time()
    print("=" * 70)
    print("STEP 9: NON-LINEAR GBDT (LIGHTGBM) + LATENT SEMANTIC SVD PIPELINE")
    print("=" * 70)

    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")

    print("\nLoading datasets...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    train_df["target_id"] = train_df["model"].map(LABEL_TO_ID)

    # 1. Dense Stylometry Features
    print("\n[Phase 1] Extracting Dense Stylometry Signatures...")
    train_dense = extract_dense_stylometry_features(train_df)
    test_dense = extract_dense_stylometry_features(test_df)
    dense_cols = list(train_dense.columns)
    print(f"  {len(dense_cols)} dense features extracted.")

    # 2. Sparse TF-IDF & Dimensionality Reduction (Truncated SVD)
    print("\n[Phase 2] Extracting Sparse TF-IDF & Truncated SVD Projections...")
    char_vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 5), max_features=35000, sublinear_tf=True)
    word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=15000, sublinear_tf=True)

    X_train_char = char_vec.fit_transform(train_df["text"])
    X_test_char = char_vec.transform(test_df["text"])

    X_train_word = word_vec.fit_transform(train_df["text"])
    X_test_word = word_vec.transform(test_df["text"])

    X_train_sparse = hstack([X_train_char, X_train_word]).tocsr()
    X_test_sparse = hstack([X_test_char, X_test_word]).tocsr()

    n_components = 120
    print(f"  Fitting TruncatedSVD ({n_components} latent stylometric components)...")
    svd = TruncatedSVD(n_components=n_components, random_state=42)
    X_train_svd = svd.fit_transform(X_train_sparse)
    X_test_svd = svd.transform(X_test_sparse)
    print(f"  Explained variance ratio sum: {svd.explained_variance_ratio_.sum():.4f}")

    # Combine Dense Stylometry + SVD Components
    svd_cols = [f"svd_{i}" for i in range(n_components)]
    train_svd_df = pd.DataFrame(X_train_svd, columns=svd_cols, index=train_df.index)
    test_svd_df = pd.DataFrame(X_test_svd, columns=svd_cols, index=test_df.index)

    X_train_all = pd.concat([train_dense, train_svd_df], axis=1)
    X_test_all = pd.concat([test_dense, test_svd_df], axis=1)
    feature_names = list(X_train_all.columns)
    print(f"  Total tabular feature dimension: {len(feature_names)} features")

    # 3. 5-Fold GroupKFold LightGBM Pipeline
    n_splits = 5
    gkf = GroupKFold(n_splits=n_splits)
    groups = train_df["prompt_id"].values
    y = train_df["target_id"].values

    oof_probs_lgb = np.zeros((len(train_df), len(TARGET_MODELS)))
    test_probs_lgb = np.zeros((len(test_df), len(TARGET_MODELS)))
    fold_scores = []

    lgb_params = {
        "objective": "multiclass",
        "num_class": 18,
        "metric": "multi_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": 6,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "min_child_samples": 15,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1
    }

    print(f"\n[Phase 3] Training 5-Fold GroupKFold LightGBM across {n_splits} prompt groups...")

    for fold, (train_idx, val_idx) in enumerate(gkf.split(X_train_all, y, groups=groups), 1):
        X_tr, y_tr = X_train_all.iloc[train_idx], y[train_idx]
        X_val, y_val = X_train_all.iloc[val_idx], y[val_idx]
        val_prompts = len(np.unique(groups[val_idx]))

        train_data = lgb.Dataset(X_tr, label=y_tr)
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data)

        model = lgb.train(
            lgb_params,
            train_data,
            num_boost_round=600,
            valid_sets=[train_data, val_data],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False), lgb.log_evaluation(period=0)]
        )

        val_probs = model.predict(X_val, num_iteration=model.best_iteration)
        oof_probs_lgb[val_idx] = val_probs

        test_probs_lgb += model.predict(X_test_all, num_iteration=model.best_iteration) / n_splits

        fold_preds = np.argmax(val_probs, axis=1)
        fold_acc = balanced_accuracy_score(y_val, fold_preds)
        fold_scores.append(fold_acc)
        print(f"  Fold {fold} ({val_prompts} unseen prompts, {len(val_idx)} samples) Balanced Acc: {fold_acc:.5f}")

    print("\n" + "=" * 70)
    print("LIGHTGBM 5-FOLD CROSS-VALIDATION SUMMARY")
    print("=" * 70)
    print(f"Mean Fold Balanced Accuracy: {np.mean(fold_scores):.5f} ± {np.std(fold_scores):.5f}")

    oof_preds_lgb = np.argmax(oof_probs_lgb, axis=1)
    oof_labels_lgb = [ID_TO_LABEL[i] for i in oof_preds_lgb]
    overall_metrics = evaluate_predictions(train_df["model"], oof_labels_lgb, verbose=True)

    # Save LightGBM OOF and Test Predictions
    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, "oof_lgb_probs.npy"), oof_probs_lgb)
    np.save(os.path.join(output_dir, "test_lgb_probs.npy"), test_probs_lgb)

    test_preds_lgb = np.argmax(test_probs_lgb, axis=1)
    test_labels_lgb = [ID_TO_LABEL[i] for i in test_preds_lgb]
    sub_df = pd.DataFrame({"id": test_df["id"], "model": test_labels_lgb})
    sub_df.to_parquet(os.path.join(output_dir, "submission_lgb.parquet"), index=False)

    oof_df = pd.DataFrame({
        "id": train_df["id"],
        "prompt_id": train_df["prompt_id"],
        "true_model": train_df["model"],
        "pred_model": oof_labels_lgb
    })
    oof_df.to_csv(os.path.join(output_dir, "oof_lgb.csv"), index=False)

    elapsed = time.time() - start_time
    print(f"\nLightGBM run completed in {elapsed:.1f} seconds ({elapsed / 60:.2f} mins)")
    return overall_metrics["balanced_accuracy"]

if __name__ == "__main__":
    run_lgb_pipeline()
