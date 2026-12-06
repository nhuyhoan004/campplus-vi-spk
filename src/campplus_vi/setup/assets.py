#!/usr/bin/env python3
"""Tải những gì train/evaluate cần ngoài pip: định nghĩa CAM++ (3D-Speaker) và checkpoint pretrained.

Chỉ dùng thư viện chuẩn của Python (không cần git, wget hay md5sum), nên chạy được trên Linux, macOS, Windows,
Docker, Colab và Kaggle. Chạy lại không tải lại nếu đã có đúng phiên bản.

    python -m campplus_vi.setup.assets                 # 3D-Speaker/ và pretrained/campplus_cn_common.bin
    python -m campplus_vi.setup.assets --root /app     # ghi vào thư mục khác
"""
from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from campplus_vi.core.paths import ROOT

SPEAKERLAB_REPO = "https://github.com/modelscope/3D-Speaker"
SPEAKERLAB_COMMIT = "065629c313eaf1a01c65c640c46d77e61e9607b4"  # 2025-12-08
PRETRAINED_URL = ("https://modelscope.cn/models/iic/speech_campplus_sv_zh-cn_16k-common/resolve/master/"
                  "campplus_cn_common.bin")
PRETRAINED_MD5 = "26af1054a87994349aabcc4dffd2f0cd"
PRETRAINED_NAME = "campplus_cn_common.bin"


def download(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "campplus-vi-spk-setup"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def setup_speakerlab(dest: Path) -> None:
    """Chỉ lấy thư mục speakerlab/ (và LICENSE) của 3D-Speaker ở commit đã cố định."""
    marker = dest / ".commit"
    if (dest / "speakerlab").is_dir() and (
        (marker.exists() and marker.read_text().strip() == SPEAKERLAB_COMMIT) or (dest / ".git").exists()
    ):
        print(f"3D-Speaker: đã có ({dest})")
        return
    print(f"3D-Speaker: tải {SPEAKERLAB_COMMIT[:10]} ...", flush=True)
    data = download(f"{SPEAKERLAB_REPO}/archive/{SPEAKERLAB_COMMIT}.zip")
    tmp = dest.with_name(dest.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        prefix = zf.namelist()[0].split("/")[0] + "/"
        for name in zf.namelist():
            rel = name[len(prefix):]
            if not rel or name.endswith("/") or not (rel.startswith("speakerlab/") or rel == "LICENSE"):
                continue
            out = tmp / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(zf.read(name))
    (tmp / ".commit").write_text(SPEAKERLAB_COMMIT + "\n")
    shutil.rmtree(dest, ignore_errors=True)
    tmp.replace(dest)
    print(f"3D-Speaker: xong ({dest})")


def setup_pretrained(dest_dir: Path) -> None:
    path = dest_dir / PRETRAINED_NAME
    if path.exists() and md5(path) == PRETRAINED_MD5:
        print(f"pretrained: đã có ({path})")
        return
    print(f"pretrained: tải {PRETRAINED_NAME} ...", flush=True)
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(download(PRETRAINED_URL))
    if md5(tmp) != PRETRAINED_MD5:
        tmp.unlink()
        sys.exit(f"pretrained: sai md5 khi tải {PRETRAINED_URL}")
    tmp.replace(path)
    print(f"pretrained: xong ({path})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=ROOT, help="thư mục chứa 3D-Speaker/ và pretrained/")
    ap.add_argument("--skip-pretrained", action="store_true")
    args = ap.parse_args()
    setup_speakerlab(args.root / "3D-Speaker")
    if not args.skip_pretrained:
        setup_pretrained(args.root / "pretrained")


if __name__ == "__main__":
    main()
