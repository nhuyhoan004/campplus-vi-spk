#!/usr/bin/env python3
"""Đánh giá nhiều checkpoint CAM++ trên một bộ trials bất kỳ (wav.scp + trials).

    python scripts/bench/bench_eval.py --wav-scp X/wav.scp --trials X/trials --ckpt a.bin --ckpt b.pt [--max-seconds 20]
In EER và minDCF (p_target 0.01 và 0.05) cho từng checkpoint, có thêm score-norm (AS-norm) nếu --cohort.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from common import build_campplus, embed_utts, read_kv, read_trials  # noqa: E402
from compute_eer import eer, error_rates, min_dcf  # noqa: E402


def metrics(scores, labels):
    fnr, fpr = error_rates(np.asarray(scores), np.asarray(labels))
    return eer(fnr, fpr) * 100, min_dcf(fnr, fpr, 0.01), min_dcf(fnr, fpr, 0.05)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav-scp", type=Path, required=True)
    ap.add_argument("--trials", type=Path, required=True)
    ap.add_argument("--ckpt", action="append", required=True)
    ap.add_argument("--cohort", type=Path, default=None, help="wav.scp cohort cho AS-norm (tuỳ chọn)")
    ap.add_argument("--cohort-n", type=int, default=600)
    ap.add_argument("--max-seconds", type=float, default=None)
    ap.add_argument("--name", default="")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trials = read_trials(args.trials)
    wav = read_kv(args.wav_scp)
    utts = sorted({a for a, _, _ in trials} | {b for _, b, _ in trials})
    labels = [y for _, _, y in trials]
    cohort = None
    if args.cohort:
        cw = read_kv(args.cohort)
        rng = np.random.default_rng(0)
        keys = sorted(cw)
        cohort = (cw, [keys[i] for i in rng.choice(len(keys), min(args.cohort_n, len(keys)), replace=False)])

    for ck in args.ckpt:
        t0 = time.time()
        model = build_campplus(ROOT / "3D-Speaker", ck).to(device)
        emb = embed_utts(model, wav, utts, device, args.max_seconds)
        idx = {u: i for i, u in enumerate(utts)}
        E = torch.stack([emb[u] for u in utts])
        a = torch.tensor([idx[x] for x, _, _ in trials]); b = torch.tensor([idx[y] for _, y, _ in trials])
        s = (E[a] * E[b]).sum(1).numpy()
        e, d1, d5 = metrics(s, labels)
        line = f"{args.name}\t{Path(ck).parent.name}/{Path(ck).name}\tEER {e:.2f}%\tminDCF0.01 {d1:.4f}\tminDCF0.05 {d5:.4f}"
        if cohort:
            cw, ckeys = cohort
            C = torch.stack([v for v in embed_utts(model, cw, ckeys, device, 10.0).values()])
            sc = E @ C.T  # (U, N)
            top = sc.topk(min(300, C.shape[0]), dim=1).values
            mu, sd = top.mean(1), top.std(1)
            sn = 0.5 * ((torch.from_numpy(s) - mu[a]) / sd[a] + (torch.from_numpy(s) - mu[b]) / sd[b])
            e2, d12, d52 = metrics(sn.numpy(), labels)
            line += f"\t| AS-norm EER {e2:.2f}%\tminDCF0.01 {d12:.4f}\tminDCF0.05 {d52:.4f}"
        print(line + f"\t({len(trials)} trials, {time.time() - t0:.0f}s)", flush=True)
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
