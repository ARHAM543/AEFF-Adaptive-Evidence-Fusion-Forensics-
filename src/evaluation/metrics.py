import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix
)
from typing import Dict, Any

def compute_expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """
    Computes Expected Calibration Error (ECE).
    """
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    accuracies = (predictions == y_true)

    ece = 0.0
    for bin_lower, bin_upper in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return float(ece)


def evaluate_authenticity(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """
    Evaluates Real vs Fake classification:
    Accuracy, Precision, Recall, F1, ROC-AUC, PR-AUC, ECE, Brier Score.
    """
    y_pred = (y_prob[:, 1] >= 0.5).astype(int)
    p_fake = y_prob[:, 1]

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    try:
        roc_auc = roc_auc_score(y_true, p_fake)
    except Exception:
        roc_auc = 0.0

    try:
        pr_auc = average_precision_score(y_true, p_fake)
    except Exception:
        pr_auc = 0.0

    brier = brier_score_loss(y_true, p_fake)
    ece = compute_expected_calibration_error(y_true, y_prob)

    return {
        "accuracy": round(float(acc) * 100, 2),
        "precision": round(float(prec) * 100, 2),
        "recall": round(float(rec) * 100, 2),
        "f1_score": round(float(f1) * 100, 2),
        "roc_auc": round(float(roc_auc) * 100, 2),
        "pr_auc": round(float(pr_auc) * 100, 2),
        "brier_score": round(float(brier), 4),
        "ece": round(float(ece), 4)
    }


def evaluate_family(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """
    Evaluates GAN vs Diffusion classification (ignoring real images where y_true == -1).
    """
    mask = (y_true != -1)
    if mask.sum() == 0:
        return {"accuracy": 0.0, "macro_f1": 0.0}

    y_t = y_true[mask]
    y_p = y_pred[mask]

    acc = accuracy_score(y_t, y_p)
    macro_f1 = f1_score(y_t, y_p, average="macro", zero_division=0)
    cm = confusion_matrix(y_t, y_p).tolist()

    return {
        "accuracy": round(float(acc) * 100, 2),
        "macro_f1": round(float(macro_f1) * 100, 2),
        "confusion_matrix": cm
    }


def evaluate_generator(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """
    Evaluates 7-Generator Attribution (ignoring real images where y_true == -1).
    """
    mask = (y_true != -1)
    if mask.sum() == 0:
        return {"macro_f1": 0.0}

    y_t = y_true[mask]
    y_p = y_pred[mask]

    macro_f1 = f1_score(y_t, y_p, average="macro", zero_division=0)
    cm = confusion_matrix(y_t, y_p).tolist()

    return {
        "macro_f1": round(float(macro_f1) * 100, 2),
        "confusion_matrix": cm
    }

