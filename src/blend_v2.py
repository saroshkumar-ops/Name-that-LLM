import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold
from sklearn.metrics import balanced_accuracy_score

from sinkhorn import sinkhorn_balance, apply_fold_safe_typo_priors
from metrics import evaluate_predictions, TARGET_MODELS, LABEL_TO_ID, ID_TO_LABEL


def load_models(sub_dir="submissions"):
    candidates = [
        ("forensic_v2_raw", "oof_forensic_v2_raw_probs.npy", "test_forensic_v2_raw_probs.npy"),
        ("forensic_v2", "oof_forensic_v2_probs.npy", "test_forensic_v2_probs.npy"),
        ("fe_v1", "oof_fe_probs.npy", "test_fe_probs.npy"),
        ("hierarchical", "oof_hierarchical_probs.npy", "test_hierarchical_probs.npy"),
        ("lgb", "oof_lgb_probs.npy", "test_lgb_probs.npy"),
        ("mlp_v2", "oof_mlp_v2_probs.npy", "test_mlp_v2_probs.npy"),
        ("deberta_v2", "oof_deberta_v2_probs.npy", "test_deberta_v2_probs.npy"),
        ("deberta_v1", "oof_deberta_probs.npy", "test_deberta_probs.npy"),
    ]
    loaded = {}
    for name, oof_f, test_f in candidates:
        op = os.path.join(sub_dir, oof_f)
        tp = os.path.join(sub_dir, test_f)
        if os.path.exists(op) and os.path.exists(tp):
            P_o = np.load(op).astype(np.float64)
            P_t = np.load(tp).astype(np.float64)
            P_o = np.clip(P_o, 1e-12, None)
            P_t = np.clip(P_t, 1e-12, None)
            P_o /= P_o.sum(axis=1, keepdims=True)
            P_t /= P_t.sum(axis=1, keepdims=True)
            loaded[name] = (P_o, P_t)
    return loaded


def blend_probs(probs_list, weights, mode="linear"):
    w = np.asarray(weights, dtype=np.float64)
    w = np.maximum(w, 0.0)
    if w.sum() <= 1e-12:
        w = np.ones(len(probs_list)) / len(probs_list)
    else:
        w /= w.sum()

    if mode == "geometric":
        log_mix = np.zeros_like(probs_list[0])
        for wi, P in zip(w, probs_list):
            if wi > 0:
                log_mix += wi * np.log(np.clip(P, 1e-12, None))
        log_mix -= log_mix.max(axis=1, keepdims=True)
        out = np.exp(log_mix)
        return out / out.sum(axis=1, keepdims=True)
    else:
        mix = np.zeros_like(probs_list[0])
        for wi, P in zip(w, probs_list):
            if wi > 0:
                mix += wi * P
        return mix / mix.sum(axis=1, keepdims=True)


def run_blend_v2(data_dir="data", sub_dir="submissions"):
    print("=" * 75)
    print("PHASE 2: MULTI-PARADIGM ENSEMBLE OPTIMIZER (LINEAR + GEOMETRIC + SINKHORN)")
    print("=" * 75)

    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"))
    y = train_df["model"].map(LABEL_TO_ID).values
    groups = train_df["prompt_id"].values

    models = load_models(sub_dir)
    # Exclude sinkhorn-already-applied duplicate if raw exists when blending
    if "forensic_v2_raw" in models and "forensic_v2" in models:
        del models["forensic_v2"]

    names = list(models.keys())
    oof_list = [models[n][0] for n in names]
    test_list = [models[n][1] for n in names]

    print("\n[1] Standalone OOF Balanced Accuracy of Available Paradigms:")
    for n, P_o in zip(names, oof_list):
        acc = balanced_accuracy_score(y, np.argmax(P_o, axis=1))
        print(f"  * {n:<20}: {acc:.5f}")

    # Coordinate ascent + random Dirichlet search INSIDE nested CV?
    # Better yet: optimize weights on all OOF with coarse simplex + verify stability via 5-fold GroupKFold!
    rng = np.random.RandomState(42)
    best_score = -1.0
    best_cfg = None

    for mode in ["linear", "geometric"]:
        # Seed with individual + uniform + random Dirichlet samples
        weight_trials = [np.eye(len(names))[i] for i in range(len(names))]
        weight_trials.append(np.ones(len(names)) / len(names))
        for _ in range(1500):
            w = rng.dirichlet(np.ones(len(names)) * 0.8)
            weight_trials.append(w)

        for w in weight_trials:
            P_mix = blend_probs(oof_list, w, mode=mode)
            score = balanced_accuracy_score(y, np.argmax(P_mix, axis=1))
            if score > best_score:
                best_score = score
                best_cfg = (mode, w)

        # Local coordinate refinement around best weights for this mode
        if best_cfg[0] == mode:
            w_curr = best_cfg[1].copy()
            for step in [0.05, 0.02, 0.01]:
                improved = True
                while improved:
                    improved = False
                    for i in range(len(names)):
                        for delta in [-step, step]:
                            w_try = w_curr.copy()
                            w_try[i] = max(0.0, w_try[i] + delta)
                            if w_try.sum() <= 1e-12:
                                continue
                            w_try /= w_try.sum()
                            P_mix = blend_probs(oof_list, w_try, mode=mode)
                            sc = balanced_accuracy_score(y, np.argmax(P_mix, axis=1))
                            if sc > best_score + 1e-6:
                                best_score = sc
                                w_curr = w_try
                                best_cfg = (mode, w_curr.copy())
                                improved = True

    mode, best_w = best_cfg
    print(f"\n[2] Optimal Pre-Calibration Ensemble ({mode.upper()} mode): OOF = {best_score:.5f}")
    for n, wi in zip(names, best_w):
        if wi > 0.001:
            print(f"  * {wi:.4f} x {n}")

    # Strict Nested 5-Fold GroupKFold verification of ensemble weights (zero blend overfitting!)
    gkf = GroupKFold(n_splits=5)
    nested_preds = np.zeros(len(y), dtype=int)
    for tr_idx, va_idx in gkf.split(train_df, y, groups=groups):
        tr_list = [P[tr_idx] for P in oof_list]
        va_list = [P[va_idx] for P in oof_list]
        fold_best_sc = -1.0
        fold_best_w = best_w
        for wi in [np.eye(len(names))[i] for i in range(len(names))] + [rng.dirichlet(np.ones(len(names)) * 0.8) for _ in range(400)]:
            Pm = blend_probs(tr_list, wi, mode=mode)
            sc = balanced_accuracy_score(y[tr_idx], np.argmax(Pm, axis=1))
            if sc > fold_best_sc:
                fold_best_sc = sc
                fold_best_w = wi
        nested_preds[va_idx] = np.argmax(blend_probs(va_list, fold_best_w, mode=mode), axis=1)
    nested_acc = balanced_accuracy_score(y, nested_preds)
    print(f"  [Nested Leak-Free GroupKFold Blend Check] : {nested_acc:.5f}")

    raw_oof = blend_probs(oof_list, best_w, mode=mode)
    raw_test = blend_probs(test_list, best_w, mode=mode)

    # Check Sinkhorn Marginal Balancing
    best_final_score = best_score
    best_alpha = 0.0
    for alpha in [0.0, 0.15, 0.25, 0.35, 0.50]:
        P_s = sinkhorn_balance(raw_oof, alpha=alpha) if alpha > 0 else raw_oof
        sc = balanced_accuracy_score(y, np.argmax(P_s, axis=1))
        print(f"  * Sinkhorn alpha={alpha:.2f} -> OOF = {sc:.5f}")
        if sc > best_final_score:
            best_final_score = sc
            best_alpha = alpha

    final_oof = sinkhorn_balance(raw_oof, alpha=best_alpha) if best_alpha > 0 else raw_oof
    final_test = sinkhorn_balance(raw_test, alpha=best_alpha) if best_alpha > 0 else raw_test

    final_labels = [ID_TO_LABEL[i] for i in np.argmax(final_oof, axis=1)]
    print(f"\n[3] Final Ensemble OOF Balanced Accuracy: {best_final_score:.5f}")
    evaluate_predictions(train_df["model"], final_labels, verbose=True)

    test_labels = [ID_TO_LABEL[i] for i in np.argmax(final_test, axis=1)]
    sub_df = pd.DataFrame({"id": test_df["id"], "model": test_labels})
    sub_df.to_parquet(os.path.join(sub_dir, "submission.parquet"), index=False)
    sub_df.to_parquet("submission.parquet", index=False)
    print("\nSaved updated submission.parquet.")
    return best_final_score


if __name__ == "__main__":
    run_blend_v2()
