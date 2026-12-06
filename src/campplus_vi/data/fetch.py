#!/usr/bin/env python3
"""Đưa dữ liệu giọng nói về <out>/raw/<spk_id>/*.flac|wav (+ <out>/spk_map.tsv), ở mọi môi trường.

Nguồn:
  --hf REPO       dataset private trên Hugging Face (file vi_spk_data_flac.tar). Token lấy từ biến môi trường
                  HF_TOKEN hoặc từ `huggingface-cli login`.
  --archive FILE  file .zip / .tar / .tar.gz đã có sẵn (chép từ Drive, ổ cứng, S3...), chứa raw/<spk_id>/...

Không làm gì nếu <out>/raw đã có dữ liệu (thêm --force để giải nén lại).

    python -m campplus_vi.data.fetch --hf nhuyhoan2004/vi-spk-data
    python -m campplus_vi.data.fetch --archive /mnt/drive/campplus_vi_spk_data.zip
"""
from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import zipfile
from pathlib import Path

HF_FILE = "vi_spk_data_flac.tar"


def has_audio(raw: Path) -> bool:
    return raw.is_dir() and any(p.suffix.lower() in {".wav", ".flac"} for p in raw.rglob("*"))


def extract(archive: Path, out: Path) -> None:
    """Giải nén, chặn đường dẫn thoát ra ngoài <out>."""
    out.mkdir(parents=True, exist_ok=True)
    root = out.resolve()
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            for name in zf.namelist():
                if not (root / name).resolve().is_relative_to(root):
                    sys.exit(f"{archive}: đường dẫn không hợp lệ {name!r}")
            zf.extractall(out)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as tf:
            if hasattr(tarfile, "data_filter"):
                tf.extractall(out, filter="data")
            else:
                for m in tf.getmembers():
                    if not (root / m.name).resolve().is_relative_to(root) or m.issym() or m.islnk():
                        sys.exit(f"{archive}: đường dẫn không hợp lệ {m.name!r}")
                tf.extractall(out)
    else:
        sys.exit(f"{archive}: không phải zip hay tar")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf", metavar="REPO", help="dataset Hugging Face, vd nhuyhoan2004/vi-spk-data")
    src.add_argument("--archive", type=Path, help="file .zip/.tar/.tar.gz chứa raw/<spk_id>/...")
    ap.add_argument("--out", type=Path, default=Path("data"), help="thư mục đích (mặc định data/)")
    ap.add_argument("--cache-dir", type=Path, default=None, help="nơi tạm để tải file từ HF (mặc định <out>/.download)")
    ap.add_argument("--keep-archive", action="store_true", help="giữ file tar đã tải từ HF")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    raw = args.out / "raw"
    if has_audio(raw) and not args.force:
        print(f"{raw}: đã có dữ liệu, bỏ qua (--force để giải nén lại)")
        return

    if args.hf:
        try:
            from huggingface_hub import hf_hub_download
        except ImportError:
            sys.exit("cần huggingface_hub: pip install huggingface_hub")
        cache = args.cache_dir or args.out / ".download"
        print(f"tải {args.hf}/{HF_FILE} ...", flush=True)
        archive = Path(hf_hub_download(args.hf, HF_FILE, repo_type="dataset", local_dir=cache))
    else:
        archive = args.archive
        if not archive.is_file():
            sys.exit(f"không thấy {archive}")

    print(f"giải nén {archive} -> {args.out}", flush=True)
    extract(archive, args.out)
    if args.hf and not args.keep_archive:
        shutil.rmtree(args.cache_dir or args.out / ".download", ignore_errors=True)

    if not has_audio(raw):
        sys.exit(f"sau khi giải nén vẫn không có audio trong {raw}: archive phải chứa raw/<spk_id>/*.wav|flac")
    n_spk = sum(1 for p in raw.iterdir() if p.is_dir())
    print(f"{raw}: {n_spk} speaker")


if __name__ == "__main__":
    main()
