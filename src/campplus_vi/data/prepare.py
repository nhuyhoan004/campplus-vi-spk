#!/usr/bin/env python3
"""Tạo danh sách kiểu Kaldi (wav.scp, utt2spk, spk2utt) và chia train/val/test theo speaker.

Đầu vào: <raw_dir>/<speaker_id>/**/*.wav (mỗi speaker một thư mục).
Speaker của val và test không xuất hiện trong train, để đo được embedding trên giọng chưa gặp.

Ví dụ:
    python -m campplus_vi.data.prepare --raw-dir data/raw --out-dir data --val-spk 50 --test-spk 100
"""
from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

AUDIO_EXTS = {".wav", ".flac"}


def scan(raw_dir: Path) -> dict[str, list[tuple[str, Path]]]:
    """Trả về {speaker: [(utt_id, path), ...]}; utt_id = <spk>-<đường dẫn tương đối>."""
    speakers: dict[str, list[tuple[str, Path]]] = defaultdict(list)
    for spk_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        spk = spk_dir.name
        for f in sorted(spk_dir.rglob("*")):
            if f.suffix.lower() in AUDIO_EXTS and f.is_file():
                rel = f.relative_to(spk_dir).with_suffix("")
                utt = f"{spk}-" + "_".join(rel.parts)
                if any(c.isspace() for c in utt):
                    sys.exit(f"utt_id có khoảng trắng: {utt!r}; đổi tên file trước")
                speakers[spk].append((utt, f.resolve()))
    return speakers


def write_split(out: Path, speakers: list[str], data: dict[str, list[tuple[str, Path]]]) -> int:
    out.mkdir(parents=True, exist_ok=True)
    rows = sorted((utt, spk, path) for spk in speakers for utt, path in data[spk])
    with (out / "wav.scp").open("w", encoding="utf-8") as wav, (out / "utt2spk").open("w", encoding="utf-8") as u2s:
        for utt, spk, path in rows:
            wav.write(f"{utt} {path}\n")
            u2s.write(f"{utt} {spk}\n")
    with (out / "spk2utt").open("w", encoding="utf-8") as s2u:
        for spk in sorted(speakers):
            s2u.write(f"{spk} {' '.join(sorted(u for u, _ in data[spk]))}\n")
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--out-dir", type=Path, default=Path("data"))
    ap.add_argument("--val-spk", type=int, default=50, help="số speaker cho val")
    ap.add_argument("--test-spk", type=int, default=100, help="số speaker cho test")
    ap.add_argument("--min-utts", type=int, default=2, help="bỏ speaker có ít utterance hơn")
    ap.add_argument("--seed", type=int, default=1234)
    args = ap.parse_args()

    if not args.raw_dir.is_dir():
        sys.exit(f"Không thấy {args.raw_dir}")
    data = scan(args.raw_dir)
    kept = sorted(s for s, utts in data.items() if len(utts) >= args.min_utts)
    dropped = len(data) - len(kept)
    if len(kept) <= args.val_spk + args.test_spk:
        sys.exit(f"Chỉ có {len(kept)} speaker hợp lệ, không đủ cho val={args.val_spk} + test={args.test_spk}")

    rng = random.Random(args.seed)
    rng.shuffle(kept)
    test = kept[: args.test_spk]
    val = kept[args.test_spk : args.test_spk + args.val_spk]
    train = kept[args.test_spk + args.val_spk :]

    for name, spks in (("train", train), ("val", val), ("test", test)):
        n = write_split(args.out_dir / name, spks, data)
        print(f"{name:5s}: {len(spks):5d} speaker, {n:7d} utterance")
    if dropped:
        print(f"bỏ {dropped} speaker có < {args.min_utts} utterance")


if __name__ == "__main__":
    main()
