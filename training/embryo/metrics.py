"""Binary metrics, with equal weight per candidate individual when requested."""
from __future__ import annotations

import numpy as np


def _ratio(a, b):
    return float(a / b) if b else 0.0


def binary_metrics(labels, scores, weights=None, threshold=0.5):
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(scores, dtype=np.float64)
    w = np.ones(len(y), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    if not len(y) or y.shape != p.shape or y.shape != w.shape:
        raise ValueError("Nonempty matching one-dimensional labels, probabilities and weights required")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Expected binary labels and finite probabilities in [0,1]")
    if not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("Weights must be finite, nonnegative and have positive total")
    predicted = (p >= threshold).astype(int)
    confusion = np.zeros((2, 2), dtype=np.float64)
    np.add.at(confusion, (y, predicted), w)
    tn, fp, fn, tp = confusion.ravel()
    f0, f1 = _ratio(2 * tn, 2 * tn + fp + fn), _ratio(2 * tp, 2 * tp + fp + fn)
    positive_weight, negative_weight = w[y == 1].sum(), w[y == 0].sum()
    order = np.argsort(-p, kind="stable")
    yy, pp, ww = y[order], p[order], w[order]
    ends = np.r_[np.flatnonzero(np.diff(pp)), len(pp) - 1]
    tp_curve = np.cumsum(ww * yy)[ends]
    fp_curve = np.cumsum(ww * (1 - yy))[ends]
    average_precision = roc_auc = None
    if positive_weight:
        recall = tp_curve / positive_weight
        precision = tp_curve / np.maximum(tp_curve + fp_curve, 1e-15)
        average_precision = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    if positive_weight and negative_weight:
        roc_auc = float(np.trapezoid(np.r_[0.0, tp_curve / positive_weight],
                                     np.r_[0.0, fp_curve / negative_weight]))
    confidence = np.maximum(p, 1 - p)
    correct = predicted == y
    ece = 0.0
    bin_ids = np.minimum((confidence * 10).astype(np.int64), 9)
    for bin_id in range(10):
        ix = bin_ids == bin_id
        if w[ix].sum():
            ece += w[ix].sum() / w.sum() * abs(np.average(correct[ix], weights=w[ix])
                                              - np.average(confidence[ix], weights=w[ix]))
    return {
        "n": int(len(y)), "weight_sum": float(w.sum()),
        "confusion_matrix_normal_nodal": confusion.tolist(),
        "accuracy": _ratio(tp + tn, w.sum()), "macro_f1": float((f0 + f1) / 2),
        "nodal_recall": _ratio(tp, tp + fn), "normal_specificity": _ratio(tn, tn + fp),
        "nodal_precision": _ratio(tp, tp + fp),
        "average_precision_step_pr_auc": average_precision, "roc_auc": roc_auc,
        "brier": float(np.average((p - y) ** 2, weights=w)), "ece_10_bins": float(ece),
        "threshold": float(threshold),
    }


def grouped_metrics(labels, scores, track_ids):
    ids, counts = np.unique(np.asarray(track_ids), return_counts=True)
    count = dict(zip(ids, counts))
    weights = np.asarray([1.0 / count[x] for x in track_ids])
    return {
        "frame": binary_metrics(labels, scores),
        "track_balanced": binary_metrics(labels, scores, weights),
        "tracks": int(len(ids)),
        "primary": "track_balanced.macro_f1",
        "interpretation": "Each current-time prediction is evaluated; each track has total weight one. No future-frame averaging.",
    }
