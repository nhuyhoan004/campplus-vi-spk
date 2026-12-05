#!/usr/bin/env python3
"""Benchmark Vietnam-Celeb (split test trên HF hustep-lab/Vietnam-Celeb) cho CAM++.

    python scripts/bench/vnceleb_eval.py prep --pq-dir PQ --out OUT        # parquet -> wav 16 kHz + wav.scp, utt2spk
    python scripts/bench/vnceleb_eval.py eval --out OUT --ckpt X [--max-seconds 60]

Giao thức "all-pairs": chấm cosine cho MỌI cặp câu khác nhau trong split test (không cần file trials,
tái lập được hoàn toàn); target = cùng nhãn speaker. Thêm giao thức "balanced": mỗi speaker tối đa
100 cặp target + cùng số cặp nontarget ngẫu nhiên (seed 1234), lưu ra OUT/balanced.trials.
"""
from __future__ import annotations

import argparse
import itertools
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))


def prep(pq_dir: Path, out: Path) -> None:
    import pyarrow.parquet as pq
    import soundfile as sf
    import torchaudio.functional as AF

    wav_dir = out / "wav"
    rows, durs = [], []
    for f in sorted(pq_dir.glob("test-*.parquet")):
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=64, columns=["file", "audio", "label"]):
            d = batch.to_pydict()
            for name, audio, label in zip(d["file"], d["audio"], d["label"]):
                y = np.asarray(audio["array"], dtype=np.float32)
                sr = int(audio["sampling_rate"])
                if sr != 16000:
                    y = AF.resample(torch.from_numpy(y), sr, 16000).numpy()
                spk = str(label).strip()
                stem = Path(str(name)).with_suffix("").as_posix().replace("/", "_")
                utt = f"{spk}-{len(rows):05d}-{stem}"
                p = wav_dir / spk / f"{utt}.wav"
                p.parent.mkdir(parents=True, exist_ok=True)
                sf.write(p, np.clip(y, -1, 1), 16000, subtype="PCM_16")
                rows.append((utt, spk, str(p)))
                durs.append(len(y) / 16000)
    rows.sort()
    (out / "wav.scp").write_text("".join(f"{u} {p}\n" for u, _, p in rows))
    (out / "utt2spk").write_text("".join(f"{u} {s}\n" for u, s, _ in rows))
    spk2utt: dict[str, list[str]] = {}
    for u, s, _ in rows:
        spk2utt.setdefault(s, []).append(u)
    rng = random.Random(1234)
    target = []
    for s in sorted(spk2utt):
        pairs = list(itertools.combinations(spk2utt[s], 2))
        rng.shuffle(pairs)
        target += [(a, b, "target") for a, b in pairs[:100]]
    spks = sorted(spk2utt)
    non, seen = [], set()
    while len(non) < len(target):
        s1, s2 = rng.sample(spks, 2)
        p = (rng.choice(spk2utt[s1]), rng.choice(spk2utt[s2]))
        if p not in seen:
            seen.add(p); non.append((*p, "nontarget"))
    trials = target + non
    rng.shuffle(trials)
    (out / "balanced.trials").write_text("".join(f"{a} {b} {l}\n" for a, b, l in trials))
    d = np.array(durs)
    n_per = np.array([len(v) for v in spk2utt.values()])
    print(f"{len(rows)} utt, {len(spk2utt)} speaker, {d.sum() / 3600:.2f} giờ; câu: TB {d.mean():.1f}s, "
          f"trung vị {np.median(d):.1f}s, max {d.max():.1f}s; câu/speaker: min {n_per.min()} TB {n_per.mean():.1f} max {n_per.max()}; "
          f"balanced: {len(target)} target + {len(non)} nontarget")


def evaluate(out: Path, ckpt: str, max_seconds: float | None) -> None:
    from common import build_campplus, embed_utts, read_kv, read_trials
    from compute_eer import eer, error_rates, min_dcf

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wav = read_kv(out / "wav.scp")
    u2s = read_kv(out / "utt2spk")
    utts = sorted(wav)
    t0 = time.time()
    model = build_campplus(ROOT / "3D-Speaker", ckpt).to(device)
    emb = embed_utts(model, wav, utts, device, max_seconds)
    E = torch.stack([emb[u] for u in utts]).to(device)
    spk_id = {s: i for i, s in enumerate(sorted(set(u2s.values())))}
    lab = torch.tensor([spk_id[u2s[u]] for u in utts], device=device)
    S = E @ E.T
    iu = torch.triu_indices(len(utts), len(utts), offset=1, device=device)
    scores = S[iu[0], iu[1]].float().cpu().numpy()
    labels = (lab[iu[0]] == lab[iu[1]]).cpu().numpy().astype(np.int64)
    fnr, fpr = error_rates(scores, labels)
    res = [f"all-pairs EER {eer(fnr, fpr) * 100:.2f}% minDCF0.01 {min_dcf(fnr, fpr, 0.01):.4f} "
           f"minDCF0.05 {min_dcf(fnr, fpr, 0.05):.4f} ({int(labels.sum())} target / {len(labels)} cặp)"]
    idx = {u: i for i, u in enumerate(utts)}
    tr = read_trials(out / "balanced.trials")
    a = torch.tensor([idx[x] for x, _, _ in tr], device=device); b = torch.tensor([idx[y] for _, y, _ in tr], device=device)
    s2 = (E[a] * E[b]).sum(1).float().cpu().numpy()
    fnr, fpr = error_rates(s2, np.array([y for _, _, y in tr]))
    res.append(f"balanced EER {eer(fnr, fpr) * 100:.2f}% minDCF0.01 {min_dcf(fnr, fpr, 0.01):.4f} "
               f"minDCF0.05 {min_dcf(fnr, fpr, 0.05):.4f} ({len(tr)} trials)")
    name = f"{Path(ckpt).parent.name}/{Path(ckpt).name}"
    for r in res:
        print(f"vnceleb\t{name}\t{r}\t({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prep", "eval"])
    ap.add_argument("--pq-dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--ckpt")
    ap.add_argument("--max-seconds", type=float, default=None)
    args = ap.parse_args()
    if args.mode == "prep":
        prep(args.pq_dir, args.out)
    else:
        evaluate(args.out, args.ckpt, args.max_seconds)
