#!/usr/bin/env python3
"""Gom các đoạn hội thoại đã cắt theo lượt nói thành data/raw/<spk_id>/*.wav cho prepare_data.py.

Đầu vào: một hoặc nhiều thư mục nguồn, mỗi cái chứa data_mock/<meeting>/labels.jsonl và segments/*.wav
(WAV 16 kHz mono, mỗi file là một lượt nói của một giọng).

Người nói = trường `voice` (định danh giọng xuyên suốt mọi cuộc họp), không phải S1/S2 vì nhãn đó chỉ có
nghĩa trong một cuộc họp. Mỗi giọng được đổi sang spkNNNN; bảng đối chiếu ghi ở <out-dir>/../spk_map.tsv.

Giữ một đoạn khi: status == "ok", không chồng lời (overlap == false), duration_s >= --min-dur,
file WAV tồn tại, đúng 16 kHz mono và không bị cắt cụt. File được hardlink (không tốn thêm dung lượng),
không link được thì chép.

Ví dụ:
    python -m campplus_vi.data.import_segments /path/to/src_a /path/to/src_b --out-dir data/raw
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import struct
import sys
import wave
from pathlib import Path


def wav_ok(p: Path) -> bool:
    try:
        with p.open("rb") as f:
            h = f.read(8)
        if h[:4] != b"RIFF" or struct.unpack("<I", h[4:8])[0] + 8 != p.stat().st_size:
            return False
        with wave.open(str(p)) as w:
            return w.getframerate() == 16000 and w.getnchannels() == 1
    except (OSError, wave.Error, EOFError):
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", nargs="+", type=Path, help="thư mục nguồn chứa data_mock/")
    ap.add_argument("--out-dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--min-dur", type=float, default=1.0, help="bỏ đoạn ngắn hơn (giây)")
    ap.add_argument("--keep-overlap", action="store_true", help="giữ cả đoạn bị chồng lời")
    args = ap.parse_args()

    rows, seen = [], set()
    for src in args.src:
        for lab in sorted(src.glob("data_mock/*/labels.jsonl")):
            for line in lab.open(encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                key = (r["meeting_id"], r["turn_id"])
                if key in seen:  # cùng cuộc họp có ở nhiều version: lấy bản đầu tiên
                    continue
                seen.add(key)
                r["_wav"] = lab.parent / r["audio"]
                rows.append(r)

    drop = collections.Counter()
    kept = []
    for r in rows:
        if r.get("status") != "ok":
            drop["status != ok"] += 1
        elif r.get("overlap") and not args.keep_overlap:
            drop["chồng lời"] += 1
        elif r["duration_s"] < args.min_dur:
            drop[f"< {args.min_dur}s"] += 1
        elif not wav_ok(r["_wav"]):
            drop["wav thiếu/hỏng"] += 1
        else:
            kept.append(r)

    voices = sorted({r["voice"] for r in kept})
    spk_of = {v: f"spk{i:04d}" for i, v in enumerate(voices, 1)}

    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        sys.exit(f"{args.out_dir} đã có dữ liệu; xóa hoặc chọn --out-dir khác")
    stats = collections.defaultdict(lambda: [0, 0.0])
    info = {}
    for r in kept:
        spk = spk_of[r["voice"]]
        dst = args.out_dir / spk / f"{r['meeting_id']}_{r['turn_id']}.wav"
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(r["_wav"], dst)
        except OSError:
            shutil.copy2(r["_wav"], dst)
        stats[spk][0] += 1
        stats[spk][1] += r["duration_s"]
        info[spk] = (r["voice"], r.get("gender", ""), r.get("region", ""), r.get("province", ""),
                     r.get("voice_source", ""))

    map_path = args.out_dir.parent / "spk_map.tsv"
    with map_path.open("w", encoding="utf-8") as f:
        f.write("spk_id\tvoice\tgender\tregion\tprovince\tn_utts\tminutes\tvoice_source\n")
        for spk in sorted(stats):
            v, g, reg, prov, vs = info[spk]
            n, d = stats[spk]
            f.write(f"{spk}\t{v}\t{g}\t{reg}\t{prov}\t{n}\t{d / 60:.1f}\t{vs}\n")

    total = sum(n for n, _ in stats.values())
    mins = sum(d for _, d in stats.values()) / 60
    print(f"đọc {len(rows)} đoạn, giữ {total} ({mins:.1f} phút) của {len(stats)} speaker -> {args.out_dir}")
    for why, n in drop.most_common():
        print(f"  bỏ {n:5d}: {why}")
    print(f"bảng đối chiếu: {map_path}")


if __name__ == "__main__":
    main()
