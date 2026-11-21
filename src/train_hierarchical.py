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

MODEL_TO_LAB = {
    # Anthropic
    'claude-fable-5': 'anthropic', 'claude-opus-4-6': 'anthropic', 'claude-opus-4-8': 'anthropic', 'claude-opus-5': 'anthropic', 'claude-sonnet-5': 'anthropic',
    # OpenAI
    'gpt-5.5': 'openai', 'gpt-5.6-luna': 'openai', 'gpt-5.6-sol': 'openai', 'gpt-5.6-terra': 'openai', 'gpt-6-astra': 'openai',
    # Google
    'gemini-3.1-pro-preview': 'google', 'gemini-3.6-flash': 'google', 'gemini-3.7-flash': 'google', 'gemini-3.8-flash': 'google',
    # Zhipu AI
    'glm-5.3': 'zhipu', 'glm-5.3-flash': 'zhipu',
    # Qwen
    'qwen3.8-max': 'qwen',
    # Moonshot AI
    'kimi-k3': 'moonshot'
}

LAB_LIST = ['anthropic', 'openai', 'google', 'zhipu', 'qwen', 'moonshot']
LAB_TO_ID = {lab: idx for idx, lab in enumerate(LAB_LIST)}

def run_hierarchical_pipeline(data_dir="data", output_dir="submissions"):
    start_time = time.time()
    print("=" * 70)
    print("STEP 10: 2-STAGE HIERARCHICAL CLASSIFIER (LAB ➔ SIBLING SPECIALIST)")
    print("=" * 70)

    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")

    print("\nLoading datasets...")
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    train_df["target_id"] = train_df["model"].map(LABEL_TO_ID)
    train_df["lab"] = train_df["model"].map(MODEL_TO_LAB)
    train_df["lab_id"] = train_df["lab"].map(LAB_TO_ID)

    # 1. Feature Extraction
    print("\n[Phase 1] Extracting Stylometric & Multi-Scale N-Gram Features...")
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

    # 2. 5-Fold GroupKFold Cross-Validation Setup
    n_splits = 5
    gkf = GroupKFold(n_splits=n_splits)
    groups = train_df["prompt_id"].values
    y_model = train_df["target_id"].values
    y_lab = train_df["lab_id"].values

    oof_final_probs = np.zeros((len(train_df), len(TARGET_MODELS)))
    test_final_probs = np.zeros((len(test_df), len(TARGET_MODELS)))
    fold_scores = []
    lab_scores = []

    print(f"\n[Phase 2] Training 2-Stage Hierarchical Models across {n_splits} prompt groups...")

    for fold, (train_idx, val_idx) in enumerate(gkf.split(train_df, y_model, groups=groups), 1):
        scaler = StandardScaler()
        train_dense_scaled = scaler.fit_transform(train_dense.iloc[train_idx])
        val_dense_scaled = scaler.transform(train_dense.iloc[val_idx])
        test_dense_scaled = scaler.transform(test_dense)

        X_tr = hstack([X_train_sparse[train_idx], csr_matrix(train_dense_scaled)]).tocsr()
        X_val = hstack([X_train_sparse[val_idx], csr_matrix(val_dense_scaled)]).tocsr()
        X_te = hstack([X_test_sparse, csr_matrix(test_dense_scaled)]).tocsr()

        # ==========================================
        # STAGE 1: LAB CLASSIFIER (6 Classes)
        # ==========================================
        lab_model = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42 + fold)
        lab_model.fit(X_tr, y_lab[train_idx])
        
        val_lab_probs = lab_model.predict_proba(X_val) # shape (N_val, 6)
        test_lab_probs_fold = lab_model.predict_proba(X_te) # shape (N_test, 6)

        val_lab_preds = np.argmax(val_lab_probs, axis=1)
        lab_acc = balanced_accuracy_score(y_lab[val_idx], val_lab_preds)
        lab_scores.append(lab_acc)

        # ==========================================
        # STAGE 2: SIBLING SPECIALIST CLASSIFIERS
        # ==========================================
        fold_oof_probs = np.zeros((len(val_idx), len(TARGET_MODELS)))
        fold_test_probs = np.zeros((len(test_df), len(TARGET_MODELS)))

        for lab_idx, lab_name in enumerate(LAB_LIST):
            # Find models belonging to this lab
            lab_models = [m for m, l in MODEL_TO_LAB.items() if l == lab_name]
            lab_model_global_indices = [LABEL_TO_ID[m] for m in lab_models]

            if len(lab_models) == 1:
                # Deterministic conditional probability = 1.0
                # P(Model) = P(Lab) * 1.0
                g_idx = lab_model_global_indices[0]
                fold_oof_probs[:, g_idx] = val_lab_probs[:, lab_idx]
                fold_test_probs[:, g_idx] = test_lab_probs_fold[:, lab_idx]
            else:
                # Mask training samples belonging to this lab
                lab_tr_mask = (y_lab[train_idx] == lab_idx)
                X_tr_lab = X_tr[lab_tr_mask]
                y_tr_lab_raw = y_model[train_idx][lab_tr_mask]

                # Map global model IDs to local lab model IDs (0 to len(lab_models)-1)
                local_map = {g_id: l_id for l_id, g_id in enumerate(lab_model_global_indices)}
                y_tr_lab_local = np.array([local_map[g_id] for g_id in y_tr_lab_raw])

                # Train specialized sibling classifier
                sibling_clf = RidgeClassifier(alpha=1.5, class_weight="balanced", random_state=42 + fold)
                sibling_clf.fit(X_tr_lab, y_tr_lab_local)

                # Conditional probabilities: P(Model | Lab)
                val_sibling_decision = sibling_clf.decision_function(X_val)
                if val_sibling_decision.ndim == 1:
                    val_sibling_decision = np.column_stack([-val_sibling_decision, val_sibling_decision])
                val_sibling_probs = softmax(val_sibling_decision, axis=1)

                test_sibling_decision = sibling_clf.decision_function(X_te)
                if test_sibling_decision.ndim == 1:
                    test_sibling_decision = np.column_stack([-test_sibling_decision, test_sibling_decision])
                test_sibling_probs = softmax(test_sibling_decision, axis=1)

                # Apply Chain Rule: P(Model m) = P(Lab L) * P(Model m | Lab L)
                for local_i, global_i in enumerate(lab_model_global_indices):
                    fold_oof_probs[:, global_i] = val_lab_probs[:, lab_idx] * val_sibling_probs[:, local_i]
                    fold_test_probs[:, global_i] = test_lab_probs_fold[:, lab_idx] * test_sibling_probs[:, local_i]

        oof_final_probs[val_idx] = fold_oof_probs
        test_final_probs += fold_test_probs / n_splits

        fold_preds = np.argmax(fold_oof_probs, axis=1)
        fold_bal_acc = balanced_accuracy_score(y_model[val_idx], fold_preds)
        fold_scores.append(fold_bal_acc)

        print(f"  Fold {fold}: Lab Balanced Acc = {lab_acc:.4f} | 18-Model Hierarchical Balanced Acc = {fold_bal_acc:.5f}")

    print("\n" + "=" * 70)
    print("HIERARCHICAL PIPELINE 5-FOLD CROSS-VALIDATION SUMMARY")
    print("=" * 70)
    print(f"Mean Lab Balanced Accuracy    : {np.mean(lab_scores):.4f} ± {np.std(lab_scores):.4f}")
    print(f"Mean Model Balanced Accuracy  : {np.mean(fold_scores):.5f} ± {np.std(fold_scores):.5f}")

    oof_final_preds = np.argmax(oof_final_probs, axis=1)
    oof_final_labels = [ID_TO_LABEL[i] for i in oof_final_preds]
    overall_metrics = evaluate_predictions(train_df["model"], oof_final_labels, verbose=True)

    # Save artifacts
    os.makedirs(output_dir, exist_ok=True)
    np.save(os.path.join(output_dir, "oof_hierarchical_probs.npy"), oof_final_probs)
    np.save(os.path.join(output_dir, "test_hierarchical_probs.npy"), test_final_probs)

    test_final_preds = np.argmax(test_final_probs, axis=1)
    test_final_labels = [ID_TO_LABEL[i] for i in test_final_preds]
    sub_df = pd.DataFrame({"id": test_df["id"], "model": test_final_labels})
    sub_df.to_parquet(os.path.join(output_dir, "submission_hierarchical.parquet"), index=False)

    oof_df = pd.DataFrame({
        "id": train_df["id"],
        "prompt_id": train_df["prompt_id"],
        "true_model": train_df["model"],
        "pred_model": oof_final_labels
    })
    oof_df.to_csv(os.path.join(output_dir, "oof_hierarchical.csv"), index=False)

    elapsed = time.time() - start_time
    print(f"\nHierarchical pipeline completed in {elapsed:.1f} seconds ({elapsed / 60:.2f} mins)")
    return overall_metrics["balanced_accuracy"]

if __name__ == "__main__":
    run_hierarchical_pipeline()
