import os
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score
from metrics import evaluate_predictions, TARGET_MODELS, LABEL_TO_ID, ID_TO_LABEL

def run_blend(data_dir="data", sub_dir="submissions"):
    print("=" * 70)
    print("STEP 11: MULTI-PARADIGM ENSEMBLE BLENDING & OPTIMIZATION")
    print("=" * 70)

    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    y_true = train_df["model"].values
    y_id = np.array([LABEL_TO_ID[m] for m in y_true])

    # Load Out-Of-Fold probabilities
    fe_path = os.path.join(sub_dir, "oof_fe_probs.npy")
    hier_path = os.path.join(sub_dir, "oof_hierarchical_probs.npy")
    lgb_path = os.path.join(sub_dir, "oof_lgb_probs.npy")
    deb_path = os.path.join(sub_dir, "oof_deberta_probs.npy")

    test_fe_path = os.path.join(sub_dir, "test_fe_probs.npy")
    test_hier_path = os.path.join(sub_dir, "test_hierarchical_probs.npy")
    test_lgb_path = os.path.join(sub_dir, "test_lgb_probs.npy")
    test_deb_path = os.path.join(sub_dir, "test_deberta_probs.npy")

    P_fe = np.load(fe_path)
    P_hier = np.load(hier_path)
    P_lgb = np.load(lgb_path)

    P_test_fe = np.load(test_fe_path)
    P_test_hier = np.load(test_hier_path)
    P_test_lgb = np.load(test_lgb_path)

    has_deberta = os.path.exists(deb_path) and os.path.exists(test_deb_path)
    if has_deberta:
        P_deb = np.load(deb_path)
        P_test_deb = np.load(test_deb_path)
        P_deb = P_deb / np.clip(P_deb.sum(axis=1, keepdims=True), 1e-12, None)
        P_test_deb = P_test_deb / np.clip(P_test_deb.sum(axis=1, keepdims=True), 1e-12, None)
        acc_deb = balanced_accuracy_score(y_id, np.argmax(P_deb, axis=1))

    # Normalize each probability matrix to sum to 1 row-wise
    P_fe = P_fe / np.clip(P_fe.sum(axis=1, keepdims=True), 1e-12, None)
    P_hier = P_hier / np.clip(P_hier.sum(axis=1, keepdims=True), 1e-12, None)
    P_lgb = P_lgb / np.clip(P_lgb.sum(axis=1, keepdims=True), 1e-12, None)

    P_test_fe = P_test_fe / np.clip(P_test_fe.sum(axis=1, keepdims=True), 1e-12, None)
    P_test_hier = P_test_hier / np.clip(P_test_hier.sum(axis=1, keepdims=True), 1e-12, None)
    P_test_lgb = P_test_lgb / np.clip(P_test_lgb.sum(axis=1, keepdims=True), 1e-12, None)

    # Evaluate individual models
    acc_fe = balanced_accuracy_score(y_id, np.argmax(P_fe, axis=1))
    acc_hier = balanced_accuracy_score(y_id, np.argmax(P_hier, axis=1))
    acc_lgb = balanced_accuracy_score(y_id, np.argmax(P_lgb, axis=1))

    print("\n[Phase 1] Individual Paradigm Standalone Scores:")
    print(f"  1. Flat Dual Linear Ensemble (Ridge + LogReg) : {acc_fe:.5f}")
    print(f"  2. 2-Stage Hierarchical (Lab ➔ Sibling Spec)   : {acc_hier:.5f}")
    print(f"  3. Non-Linear GBDT (LightGBM on SVD)          : {acc_lgb:.5f}")
    if has_deberta:
        print(f"  4. Deep Transformer (DeBERTa-v3 LoRA)        : {acc_deb:.5f}")

    if has_deberta:
        print("\n[Phase 2] Optimizing 4-Way Multi-Paradigm Ensemble Weights...")
        best_score = max(acc_fe, acc_hier, acc_lgb, acc_deb)
        best_weights = [0.0, 0.0, 0.0, 0.0]
        # Seed with best individual
        if best_score == acc_deb:
            best_weights = [1.0, 0.0, 0.0, 0.0] # deb, fe, hier, lgb
        elif best_score == acc_fe:
            best_weights = [0.0, 1.0, 0.0, 0.0]
        elif best_score == acc_hier:
            best_weights = [0.0, 0.0, 1.0, 0.0]
        else:
            best_weights = [0.0, 0.0, 0.0, 1.0]

        # Multi-resolution grid search over simplex
        step_sizes = [0.1, 0.05, 0.02]
        w_candidates = []
        for step in [0.05]:
            grid = np.arange(0.0, 1.0 + step/2, step)
            for w_deb in grid:
                for w_fe in grid:
                    if w_deb + w_fe > 1.0 + 1e-5:
                        break
                    for w_hier in grid:
                        if w_deb + w_fe + w_hier > 1.0 + 1e-5:
                            break
                        w_lgb = max(0.0, 1.0 - (w_deb + w_fe + w_hier))
                        w_candidates.append((w_deb, w_fe, w_hier, w_lgb))

        for w_deb, w_fe, w_hier, w_lgb in w_candidates:
            blend_probs = w_deb * P_deb + w_fe * P_fe + w_hier * P_hier + w_lgb * P_lgb
            preds = np.argmax(blend_probs, axis=1)
            score = balanced_accuracy_score(y_id, preds)
            if score > best_score:
                best_score = score
                best_weights = (w_deb, w_fe, w_hier, w_lgb)

        w_deb, w_fe, w_hier, w_lgb = best_weights
        print(f"\n[Phase 3] Optimal 4-Way Ensemble Weights Found:")
        print(f"  • {w_deb:.3f} × DeBERTa-v3 Transformer")
        print(f"  • {w_fe:.3f} × Flat Dual Linear Ensemble")
        print(f"  • {w_hier:.3f} × 2-Stage Hierarchical Model")
        print(f"  • {w_lgb:.3f} × LightGBM GBDT")
        print(f"\n🏆 Combined 4-Way Ensemble OOF Balanced Accuracy: {best_score:.5f} (Gain: {best_score - max(acc_fe, acc_deb):+.5f} over best single)")

        final_oof_probs = w_deb * P_deb + w_fe * P_fe + w_hier * P_hier + w_lgb * P_lgb
        final_test_probs = w_deb * P_test_deb + w_fe * P_test_fe + w_hier * P_test_hier + w_lgb * P_test_lgb

    else:
        # 3-Way Ensemble
        print("\n[Phase 2] Optimizing 3-Way Ensemble Blending Weights...")
        best_weights = (1.0, 0.0, 0.0)
        best_score = acc_fe

        for w1 in np.linspace(0.0, 1.0, 51):
            for w2 in np.linspace(0.0, 1.0 - w1, 51):
                w3 = max(0.0, 1.0 - w1 - w2)
                blend_probs = w1 * P_fe + w2 * P_hier + w3 * P_lgb
                preds = np.argmax(blend_probs, axis=1)
                score = balanced_accuracy_score(y_id, preds)
                if score > best_score:
                    best_score = score
                    best_weights = (w1, w2, w3)

        w1, w2, w3 = best_weights
        print(f"\n[Phase 3] Optimal Ensemble Weights Found:")
        print(f"  • {w1:.3f} × Flat Dual Linear Ensemble")
        print(f"  • {w2:.3f} × 2-Stage Hierarchical Model")
        print(f"  • {w3:.3f} × LightGBM GBDT")
        print(f"\n🏆 Combined Ensemble OOF Balanced Accuracy: {best_score:.5f} (Gain: {best_score - acc_fe:+.5f} over best single)")

        final_oof_probs = w1 * P_fe + w2 * P_hier + w3 * P_lgb
        final_test_probs = w1 * P_test_fe + w2 * P_test_hier + w3 * P_test_lgb

    final_oof_preds = np.argmax(final_oof_probs, axis=1)
    final_oof_labels = [ID_TO_LABEL[i] for i in final_oof_preds]

    print("\nDetailed Diagnostics for Final Ensemble:")
    evaluate_predictions(y_true, final_oof_labels, verbose=True)

    # Generate Final Test Submissions
    final_test_probs = w1 * P_test_fe + w2 * P_test_hier + w3 * P_test_lgb
    final_test_preds = np.argmax(final_test_probs, axis=1)
    final_test_labels = [ID_TO_LABEL[i] for i in final_test_preds]

    sub_df = pd.DataFrame({
        "id": test_df["id"],
        "model": final_test_labels
    })

    sub_path = os.path.join(sub_dir, "submission_ensemble_multi_paradigm.parquet")
    sub_df.to_parquet(sub_path, index=False)

    primary_sub = os.path.join(sub_dir, "submission.parquet")
    sub_df.to_parquet(primary_sub, index=False)

    oof_df = pd.DataFrame({
        "id": train_df["id"],
        "prompt_id": train_df["prompt_id"],
        "true_model": train_df["model"],
        "pred_model": final_oof_labels
    })
    oof_df.to_csv(os.path.join(sub_dir, "oof_ensemble_multi_paradigm.csv"), index=False)

    print(f"\nArtifacts successfully written:")
    print(f"  - {sub_path}")
    print(f"  - {primary_sub}")
    return best_score

if __name__ == "__main__":
    run_blend()
