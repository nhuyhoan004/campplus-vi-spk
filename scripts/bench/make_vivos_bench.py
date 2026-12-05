#!/usr/bin/env python3
"""Tạo benchmark xác minh người nói từ VIVOS (65 speaker, CC BY-NC-SA 4.0): wav.scp + 2 bộ trials.

- vivos_all.trials: 150 cặp target/speaker + cùng số cặp nontarget ngẫu nhiên.
- vivos_hard.trials: cùng cặp target, nontarget chỉ lấy cùng giới tính (khó hơn).
"""
import itertools
import random
import sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
rng = random.Random(1234)
spk2utt, gender, wav = {}, {}, {}
for split in ("train", "test"):
    d = next(src.rglob(f"{split}/waves")).parent
    for line in (d / "genders.txt").read_text().splitlines():
        p = line.split()
        if len(p) >= 2:
            gender[p[0]] = p[1]
    for f in sorted((d / "waves").rglob("*.wav")):
        spk = f.parent.name
        utt = f"vivos-{f.stem}"
        wav[utt] = str(f.resolve())
        spk2utt.setdefault(spk, []).append(utt)

(out / "wav.scp").write_text("".join(f"{u} {p}\n" for u, p in sorted(wav.items())))
spks = sorted(spk2utt)
target = []
for s in spks:
    pairs = list(itertools.combinations(spk2utt[s], 2))
    rng.shuffle(pairs)
    target += [(a, b, "target") for a, b in pairs[:150]]


def nontarget(same_gender: bool):
    res, seen = [], set()
    while len(res) < len(target):
        s1, s2 = rng.sample(spks, 2)
        if same_gender and gender.get(s1) != gender.get(s2):
            continue
        p = (rng.choice(spk2utt[s1]), rng.choice(spk2utt[s2]))
        if p not in seen:
            seen.add(p); res.append((*p, "nontarget"))
    return res


for name, sg in (("vivos_all", False), ("vivos_hard", True)):
    t = target + nontarget(sg)
    rng.shuffle(t)
    (out / f"{name}.trials").write_text("".join(f"{a} {b} {l}\n" for a, b, l in t))
print(f"{len(spks)} speaker ({sum(1 for s in spks if gender.get(s)=='m')} nam), {len(wav)} utt, "
      f"{len(target)} target/trial-set")
