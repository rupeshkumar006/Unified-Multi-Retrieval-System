"""Evaluation metrics implemented with NumPy only, so they can be unit-tested
without PyTorch or scikit-learn installed."""

from typing import Dict, List, Sequence

import numpy as np


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int) -> np.ndarray:
    """Rows are true labels, columns are predicted labels."""
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def per_class_prf(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int) -> Dict[str, List[float]]:
    cm = confusion_matrix(y_true, y_pred, num_classes)
    tp = np.diag(cm).astype(float)
    pred_pos = cm.sum(axis=0).astype(float)
    true_pos = cm.sum(axis=1).astype(float)
    precision = np.divide(tp, pred_pos, out=np.zeros_like(tp), where=pred_pos > 0)
    recall = np.divide(tp, true_pos, out=np.zeros_like(tp), where=true_pos > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(tp), where=denom > 0)
    return {"precision": precision.tolist(), "recall": recall.tolist(), "f1": f1.tolist()}


def macro_f1(y_true: Sequence[int], y_pred: Sequence[int], num_classes: int) -> float:
    """Mean F1 over classes that appear in y_true or y_pred."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    present = sorted(set(y_true.tolist()) | set(y_pred.tolist()))
    f1 = per_class_prf(y_true, y_pred, num_classes)["f1"]
    return float(np.mean([f1[c] for c in present])) if present else 0.0


def accuracy(y_true: Sequence[int], y_pred: Sequence[int]) -> float:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float((y_true == y_pred).mean()) if len(y_true) else 0.0


def false_acceptance_rate(is_supported: Sequence[bool], accepted: Sequence[bool]) -> float:
    """Share of NOT-supported claims that were accepted as verified.

    This is the quantity risk-controlled answering guarantees to keep <= alpha.
    """
    is_supported = np.asarray(is_supported, dtype=bool)
    accepted = np.asarray(accepted, dtype=bool)
    negatives = ~is_supported
    if negatives.sum() == 0:
        return 0.0
    return float((accepted & negatives).sum() / negatives.sum())


def acceptance_coverage(is_supported: Sequence[bool], accepted: Sequence[bool]) -> float:
    """Share of truly supported claims that were accepted (how much of the answer is still shown)."""
    is_supported = np.asarray(is_supported, dtype=bool)
    accepted = np.asarray(accepted, dtype=bool)
    if is_supported.sum() == 0:
        return 0.0
    return float((accepted & is_supported).sum() / is_supported.sum())


def binary_f1(is_supported: Sequence[bool], accepted: Sequence[bool]) -> float:
    """F1 of the 'Supported' decision. Lets 3-class models be compared with the
    Phase I validator, which only says pass / fail."""
    y = np.asarray(is_supported, dtype=bool)
    p = np.asarray(accepted, dtype=bool)
    tp = float((y & p).sum())
    fp = float((~y & p).sum())
    fn = float((y & ~p).sum())
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall)


def expected_calibration_error(probs: np.ndarray, y_true: Sequence[int], n_bins: int = 15) -> float:
    """ECE of the top-class confidence."""
    probs = np.asarray(probs, dtype=float)
    y_true = np.asarray(y_true)
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    correct = (pred == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(correct[mask].mean() - conf[mask].mean())
    return float(ece)


def cohen_kappa(labels_a: Sequence, labels_b: Sequence) -> float:
    """Cohen's kappa between two annotators on the same items."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Both annotators must label the same items.")
    n = len(labels_a)
    if n == 0:
        return 0.0
    categories = sorted(set(labels_a) | set(labels_b))
    observed = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    expected = 0.0
    for c in categories:
        pa = sum(1 for a in labels_a if a == c) / n
        pb = sum(1 for b in labels_b if b == c) / n
        expected += pa * pb
    if expected >= 1.0:
        return 1.0
    return float((observed - expected) / (1.0 - expected))
