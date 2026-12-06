#!/usr/bin/env python3
"""Sinh dữ liệu giả <out>/raw/<spk_id>/*.wav để kiểm tra cài đặt (smoke test) mà không cần dữ liệu thật.

Mỗi "speaker" là một tín hiệu giả lập bằng toán học: chuỗi sóng hài có tần số cơ bản và đường bao phổ riêng,
cao độ dao động nhẹ theo từng câu, cộng nhiễu. Không phải tiếng người, chỉ đủ để chạy hết quy trình
prepare -> train -> evaluate.

    python -m campplus_vi.data.toy --out exp/smoke/data --speakers 24 --utts 8
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000


def voice(rng: np.random.Generator, f0: float, formants: np.ndarray, seconds: float) -> np.ndarray:
    n = int(seconds * SR)
    t = np.arange(n) / SR
    vibrato = 1 + 0.03 * np.sin(2 * np.pi * rng.uniform(3, 6) * t + rng.uniform(0, 6.3))
    phase = 2 * np.pi * np.cumsum(f0 * rng.uniform(0.92, 1.08) * vibrato) / SR
    y = np.zeros(n)
    for k in range(1, int(4000 // f0)):
        gain = np.exp(-((k * f0 - formants[:, None]) ** 2) / (2 * 150.0**2)).sum()
        y += gain / k * np.sin(k * phase)
    env = np.clip(np.sin(np.pi * t / seconds) * 3, 0, 1) * (0.6 + 0.4 * np.sin(2 * np.pi * rng.uniform(2, 5) * t) ** 2)
    y = y * env + 0.01 * rng.standard_normal(n)
    return (0.3 * y / (np.abs(y).max() + 1e-9)).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("exp/smoke/data"))
    ap.add_argument("--speakers", type=int, default=24)
    ap.add_argument("--utts", type=int, default=8, help="số câu mỗi speaker")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix", default="toy", help="tiền tố mã speaker (toy0001, toy0002, ...)")
    ap.add_argument("--min-seconds", type=float, default=1.5)
    ap.add_argument("--max-seconds", type=float, default=4.0)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    raw = args.out / "raw"
    for s in range(args.speakers):
        spk = f"{args.prefix}{s + 1:04d}"
        f0 = rng.uniform(90, 260)
        formants = np.sort(rng.uniform([300, 900, 2000], [900, 2200, 3500]))
        (raw / spk).mkdir(parents=True, exist_ok=True)
        for u in range(args.utts):
            sf.write(raw / spk / f"{spk}_{u:03d}.wav", voice(rng, f0, formants, rng.uniform(args.min_seconds, args.max_seconds)), SR)
    print(f"{raw}: {args.speakers} speaker x {args.utts} câu")


if __name__ == "__main__":
    main()
