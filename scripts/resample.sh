#!/usr/bin/env bash
# Chuyển toàn bộ audio trong SRC về wav 16 kHz mono, giữ cấu trúc thư mục speaker.
# Dùng: scripts/resample.sh <src_dir> <dst_dir>   (cần ffmpeg)
set -euo pipefail
src=${1:?src_dir}; dst=${2:?dst_dir}
command -v ffmpeg >/dev/null || { echo "Cần cài ffmpeg" >&2; exit 1; }
find "$src" -type f \( -iname '*.wav' -o -iname '*.flac' -o -iname '*.mp3' -o -iname '*.m4a' -o -iname '*.ogg' \) -print0 |
while IFS= read -r -d '' f; do
  rel=${f#"$src"/}
  out="$dst/${rel%.*}.wav"
  mkdir -p "$(dirname "$out")"
  ffmpeg -nostdin -loglevel error -y -i "$f" -ac 1 -ar 16000 -sample_fmt s16 "$out"
done
echo "Xong: $dst"
