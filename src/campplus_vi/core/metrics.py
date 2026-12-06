"""EER và minDCF."""
from __future__ import annotations

import numpy as np


def error_rates(scores: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """FNR và FPR tại mọi ngưỡng (ngưỡng tăng dần theo điểm)."""
    order = np.argsort(scores, kind="mergesort")
    labels = labels[order]
    n_tar, n_non = labels.sum(), (1 - labels).sum()
    fnr = np.concatenate([[0.0], np.cumsum(labels) / n_tar])
    fpr = np.concatenate([[1.0], 1 - np.cumsum(1 - labels) / n_non])
    return fnr, fpr


def eer(fnr: np.ndarray, fpr: np.ndarray) -> float:
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fnr[i] + fpr[i]) / 2)


def min_dcf(fnr: np.ndarray, fpr: np.ndarray, p_target: float, c_miss: float = 1.0, c_fa: float = 1.0) -> float:
    dcf = c_miss * fnr * p_target + c_fa * fpr * (1 - p_target)
    return float(dcf.min() / min(c_miss * p_target, c_fa * (1 - p_target)))
