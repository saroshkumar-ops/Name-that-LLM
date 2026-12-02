import re
import numpy as np
import pandas as pd

def sinkhorn_balance(probs: np.ndarray, alpha: float = 0.35, target_prior: np.ndarray = None, n_iters: int = 20) -> np.ndarray:
    """
    Applies Sinkhorn-Knopp marginal balancing to an (N, K) probability matrix,
    then mixes back in log-probability space with weight `alpha`.
    Directly mitigates prediction cannibalism under Balanced Accuracy without
    learning overfit per-class thresholds.
    """
    P = np.clip(probs.astype(np.float64), 1e-12, None)
    P = P / P.sum(axis=1, keepdims=True)
    N, K = P.shape

    if target_prior is None:
        target_prior = np.full(K, 1.0 / K, dtype=np.float64)
    else:
        target_prior = np.asarray(target_prior, dtype=np.float64)
        target_prior = target_prior / target_prior.sum()

    target_col_sums = target_prior * N
    S = P.copy()

    for _ in range(n_iters):
        # Scale columns to match target marginal counts
        col_sums = np.clip(S.sum(axis=0, keepdims=True), 1e-12, None)
        S = S * (target_col_sums[None, :] / col_sums)
        # Re-normalize rows to sum to 1
        row_sums = np.clip(S.sum(axis=1, keepdims=True), 1e-12, None)
        S = S / row_sums

    # Geometric blend in log space
    log_P = np.log(np.clip(P, 1e-12, None))
    log_S = np.log(np.clip(S, 1e-12, None))
    log_out = (1.0 - alpha) * log_P + alpha * log_S
    log_out -= log_out.max(axis=1, keepdims=True)
    out = np.exp(log_out)
    return out / out.sum(axis=1, keepdims=True)


def extract_typo_flags(texts: pd.Series) -> dict:
    s = texts.fillna("").astype(str)
    return {
        "em_sp": s.str.contains(" \u2014 ", regex=False).to_numpy(),
        "em_any": s.str.contains("\u2014", regex=False).to_numpy(),
        "smart_ap": (s.str.contains("\u2019", regex=False) | s.str.contains("\u2018", regex=False)).to_numpy(),
        "smart_dq": (s.str.contains("\u201c", regex=False) | s.str.contains("\u201d", regex=False)).to_numpy(),
        "str_dq": s.str.contains('"', regex=False).to_numpy(),
        "str_ap": s.str.contains("'", regex=False).to_numpy(),
    }


def apply_fold_safe_typo_priors(
    probs: np.ndarray,
    train_texts: pd.Series,
    train_y: np.ndarray,
    eval_texts: pd.Series,
    n_classes: int = 18,
    zero_penalty: float = 0.10,
    min_signal_rate: float = 0.05,
) -> np.ndarray:
    """
    Fold-safe Bayes typographic gating:
    Inspects ONLY `train_texts` and `train_y` to find typographic markers that
    occurred 0 times for specific models (while occurring >= min_signal_rate overall).
    Softly scales probabilities on `eval_texts` by `zero_penalty`.
    """
    tr_flags = extract_typo_flags(train_texts)
    ev_flags = extract_typo_flags(eval_texts)

    out = probs.copy().astype(np.float64)
    for key, tr_mask in tr_flags.items():
        if tr_mask.mean() < min_signal_rate:
            continue
        ev_mask = ev_flags[key]
        if not ev_mask.any():
            continue
        for c in range(n_classes):
            c_idx = (train_y == c)
            if c_idx.sum() == 0:
                continue
            rate = tr_mask[c_idx].mean()
            if rate == 0.0:
                out[ev_mask, c] *= zero_penalty

    row_sums = np.clip(out.sum(axis=1, keepdims=True), 1e-12, None)
    return out / row_sums
