#!/usr/bin/env python3
"""Tính EER và minDCF từ file điểm và file trials.

scores: mỗi dòng <utt_enroll> <utt_test> <score> (thường là cosine giữa hai embedding)
trials: mỗi dòng <utt_enroll> <utt_test> <target|nontarget>

Ví dụ:
    python scripts/compute_eer.py --scores exp/campplus_vi_ft/scores.txt --trials data/test/trials
"""
from __future__ import annotations

import argparse
from pathlib import Path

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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--trials", type=Path, required=True)
    ap.add_argument("--p-target", type=float, default=0.01)
    args = ap.parse_args()

    score = {}
    for line in args.scores.read_text().splitlines():
        a, b, s = line.split()[:3]
        score[(a, b)] = float(s)

    s, y, missing = [], [], 0
    for line in args.trials.read_text().splitlines():
        a, b, lab = line.split()[:3]
        if (a, b) not in score:
            missing += 1
            continue
        s.append(score[(a, b)])
        y.append(1 if lab == "target" else 0)
    if missing:
        print(f"cảnh báo: {missing} trial không có điểm")
    y_arr = np.asarray(y)
    if y_arr.min() == y_arr.max():
        raise SystemExit("Cần cả trial target và nontarget")

    fnr, fpr = error_rates(np.asarray(s), y_arr)
    print(f"trials : {len(y)}")
    print(f"EER    : {eer(fnr, fpr) * 100:.2f}%")
    print(f"minDCF : {min_dcf(fnr, fpr, args.p_target):.4f} (p_target={args.p_target})")


if __name__ == "__main__":
    main()
