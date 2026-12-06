#!/usr/bin/env python3
"""In mô tả bộ dữ liệu từ data/spk_map.tsv: số giọng, giờ audio, nam/nữ, theo miền và theo tỉnh.

Ví dụ:
    python -m campplus_vi.data.describe --spk-map data/spk_map.tsv
"""
from __future__ import annotations

import argparse
import collections
import csv
import statistics
from pathlib import Path

REGION_VI = {"North": "Miền Bắc", "Central": "Miền Trung", "South": "Miền Nam"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spk-map", type=Path, default=Path("data/spk_map.tsv"))
    args = ap.parse_args()

    rows = list(csv.DictReader(args.spk_map.open(encoding="utf-8"), delimiter="\t"))
    utts = [int(r["n_utts"]) for r in rows]
    mins = [float(r["minutes"]) for r in rows]
    gender = collections.Counter(r["gender"] for r in rows)
    print(f"giọng      : {len(rows)} ({gender['female']} nữ, {gender['male']} nam)")
    print(f"utterance  : {sum(utts)}  ({sum(mins) / 60:.1f} giờ)")
    print(f"utt/giọng  : min {min(utts)}, trung vị {statistics.median(utts):.0f}, max {max(utts)}")
    print(f"phút/giọng : min {min(mins):.1f}, trung vị {statistics.median(mins):.1f}, max {max(mins):.1f}")
    print(f"tỉnh       : {len({r['province'] for r in rows})}")

    for region in ("North", "Central", "South"):
        sub = [r for r in rows if r["region"] == region]
        g = collections.Counter(r["gender"] for r in sub)
        prov = collections.Counter(r["province"] for r in sub)
        print(f"\n{REGION_VI[region]}: {len(sub)} giọng ({g['female']} nữ, {g['male']} nam), {len(prov)} tỉnh")
        print(", ".join(f"{p} {n}" for p, n in sorted(prov.items(), key=lambda x: (-x[1], x[0]))))


if __name__ == "__main__":
    main()
