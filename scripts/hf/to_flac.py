import sys, os
from pathlib import Path
from multiprocessing import Pool
import soundfile as sf
src = Path(sys.argv[1]); dst = Path(sys.argv[2])
files = sorted(src.rglob("*.wav"))
def conv(f):
    out = dst / f.relative_to(src).with_suffix(".flac")
    if out.exists(): return 0
    out.parent.mkdir(parents=True, exist_ok=True)
    y, sr = sf.read(f, dtype="int16")
    sf.write(out, y, sr, format="FLAC", subtype="PCM_16")
    return 1
with Pool(14) as p:
    n = sum(p.imap_unordered(conv, files, chunksize=64))
print("converted", n, "of", len(files))
