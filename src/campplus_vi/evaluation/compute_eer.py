#!/usr/bin/env python3
"""Tính EER và minDCF từ file điểm và file trials.

scores: mỗi dòng <utt_enroll> <utt_test> <score> (thường là cosine giữa hai embedding)
trials: mỗi dòng <utt_enroll> <utt_test> <target|nontarget>

Ví dụ:
    python -m campplus_vi.evaluation.compute_eer --scores exp/campplus_vi_ft/scores.txt --trials data/test/trials
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from campplus_vi.core.metrics import eer, error_rates, min_dcf


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--trials", type=Path, required=True)
    ap.add_argument("--p-target", type=float, default=0.01)
    args = ap.parse_args()

    score = {}
    for line in args.scores.read_text(encoding="utf-8").splitlines():
        a, b, s = line.split()[:3]
        score[(a, b)] = float(s)

    s, y, missing = [], [], 0
    for line in args.trials.read_text(encoding="utf-8").splitlines():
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
