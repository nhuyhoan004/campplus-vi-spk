#!/usr/bin/env python3
"""Trích embedding CAM++ cho các utterance trong trials, chấm cosine, in EER và minDCF.

Dùng cho cả checkpoint gốc (để có mốc so sánh) và checkpoint đã fine-tune.

Ví dụ:
    python -m campplus_vi.evaluation.evaluate --data-dir data/test --checkpoint pretrained/campplus_cn_common.bin --scores exp/pretrained_test.txt
    python -m campplus_vi.evaluation.evaluate --data-dir data/test --checkpoint exp/campplus_vi_ft/best.pt --scores exp/campplus_vi_ft/scores_test.txt
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from campplus_vi.core.lists import read_kv, read_trials, score_trials
from campplus_vi.core.metrics import eer, error_rates, min_dcf
from campplus_vi.core.model import build_campplus, embed_utts, pick_device


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("data/test"), help="có wav.scp và trials")
    ap.add_argument("--checkpoint", type=Path, required=True, help=".bin của 3D-Speaker hoặc best.pt/last.pt")
    ap.add_argument("--speakerlab-dir", type=Path, default=None, help="mặc định 3D-Speaker/ của repo")
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--scores", type=Path, default=None, help="ghi điểm: <utt1> <utt2> <cosine>")
    ap.add_argument("--max-seconds", type=float, default=None, help="cắt câu dài hơn (mặc định dùng cả câu)")
    ap.add_argument("--p-target", type=float, default=0.01)
    args = ap.parse_args()

    device = pick_device(args.device)
    model = build_campplus(args.speakerlab_dir, args.checkpoint).to(device)
    trials = read_trials(args.data_dir / "trials")
    wav = read_kv(args.data_dir / "wav.scp")
    utts = sorted({a for a, _, _ in trials} | {b for _, b, _ in trials})

    t0 = time.time()
    emb = embed_utts(model, wav, utts, device, args.max_seconds)
    scores, labels = score_trials(emb, trials)
    fnr, fpr = error_rates(scores, labels)
    if args.scores:
        args.scores.parent.mkdir(parents=True, exist_ok=True)
        args.scores.write_text("".join(f"{a} {b} {s:.6f}\n" for (a, b, _), s in zip(trials, scores)), encoding="utf-8")

    print(f"checkpoint: {args.checkpoint}")
    print(f"trials    : {len(trials)} ({int(labels.sum())} target), {len(utts)} utt, {time.time() - t0:.0f}s")
    print(f"EER       : {eer(fnr, fpr) * 100:.2f}%")
    print(f"minDCF    : {min_dcf(fnr, fpr, args.p_target):.4f} (p_target={args.p_target})")


if __name__ == "__main__":
    main()
