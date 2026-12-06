"""Chuyển toàn bộ WAV trong SRC sang FLAC 16-bit (không mất dữ liệu), giữ cấu trúc thư mục.

    python -m campplus_vi.hub.to_flac data/raw exp/upload/pkg/raw
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import soundfile as sf


def conv(job: tuple[Path, Path, Path]) -> int:
    f, src, dst = job
    out = dst / f.relative_to(src).with_suffix(".flac")
    if out.exists():
        return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    y, sr = sf.read(f, dtype="int16")
    sf.write(out, y, sr, format="FLAC", subtype="PCM_16")
    return 1


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    files = sorted(src.rglob("*.wav"))
    with Pool(max(1, (os.cpu_count() or 2) - 2)) as p:
        n = sum(p.imap_unordered(conv, [(f, src, dst) for f in files], chunksize=64))
    print("converted", n, "of", len(files))


if __name__ == "__main__":
    main()
