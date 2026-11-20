import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, classification_report, accuracy_score

# 18 Target models in the competition
TARGET_MODELS = [
    # Anthropic (5)
    'claude-fable-5', 'claude-opus-4-6', 'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5',
    # OpenAI (5)
    'gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra', 'gpt-6-astra',
    # Google (4)
    'gemini-3.1-pro-preview', 'gemini-3.6-flash', 'gemini-3.7-flash', 'gemini-3.8-flash',
    # Zhipu AI (2)
    'glm-5.3', 'glm-5.3-flash',
    # Qwen (1)
    'qwen3.8-max',
    # Moonshot AI (1)
    'kimi-k3'
]

LABEL_TO_ID = {model: idx for idx, model in enumerate(TARGET_MODELS)}
ID_TO_LABEL = {idx: model for idx, model in enumerate(TARGET_MODELS)}

def evaluate_predictions(y_true, y_pred, verbose=True):
    """
    Computes Balanced Accuracy and detailed per-class diagnostics.
    y_true: true string labels or integer IDs
    y_pred: predicted string labels or integer IDs
    """
    # Convert string labels to strings if needed
    if isinstance(y_true, pd.Series):
        y_true = y_true.values
    if isinstance(y_pred, pd.Series):
        y_pred = y_pred.values

    bal_acc = balanced_accuracy_score(y_true, y_pred)
    raw_acc = accuracy_score(y_true, y_pred)

    results = {
        "balanced_accuracy": float(bal_acc),
        "raw_accuracy": float(raw_acc),
    }

    if verbose:
        print(f"Balanced Accuracy : {bal_acc:.5f}")
        print(f"Raw Accuracy      : {raw_acc:.5f}")
        print("\nClassification Report (Per-Model Recall is the key driver of Balanced Acc):")
        print(classification_report(y_true, y_pred, zero_division=0))

    return results
