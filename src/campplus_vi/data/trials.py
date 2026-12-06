#!/usr/bin/env python3
"""Sinh file trials (cặp enroll/test) cho một split để tính EER và minDCF.

Mỗi dòng: <utt_enroll> <utt_test> <target|nontarget>

Ví dụ:
    python -m campplus_vi.data.trials --data-dir data/test --target-per-spk 20 --nontarget-ratio 1
"""
from __future__ import annotations

import argparse
import itertools
import random
from pathlib import Path


def read_spk2utt(path: Path) -> dict[str, list[str]]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2:
            out[parts[0]] = parts[1:]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=Path("data/test"))
    ap.add_argument("--target-per-spk", type=int, default=20, help="số cặp cùng người tối đa mỗi speaker")
    ap.add_argument("--nontarget-ratio", type=float, default=1.0, help="số cặp khác người / số cặp cùng người")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", type=Path, default=None, help="mặc định <data-dir>/trials")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    spk2utt = read_spk2utt(args.data_dir / "spk2utt")
    speakers = sorted(spk2utt)
    if len(speakers) < 2:
        raise SystemExit("Cần ít nhất 2 speaker")

    target = []
    for spk in speakers:
        pairs = list(itertools.combinations(sorted(spk2utt[spk]), 2))
        rng.shuffle(pairs)
        target += [(a, b, "target") for a, b in pairs[: args.target_per_spk]]

    n_non = int(len(target) * args.nontarget_ratio)
    nontarget, seen = [], set()
    max_tries = n_non * 20 + 100
    while len(nontarget) < n_non and max_tries:
        max_tries -= 1
        s1, s2 = rng.sample(speakers, 2)
        pair = (rng.choice(spk2utt[s1]), rng.choice(spk2utt[s2]))
        if pair not in seen:
            seen.add(pair)
            nontarget.append((*pair, "nontarget"))

    trials = target + nontarget
    rng.shuffle(trials)
    out = args.out or args.data_dir / "trials"
    out.write_text("".join(f"{a} {b} {lab}\n" for a, b, lab in trials), encoding="utf-8")
    print(f"{out}: {len(target)} target, {len(nontarget)} nontarget")


if __name__ == "__main__":
    main()
