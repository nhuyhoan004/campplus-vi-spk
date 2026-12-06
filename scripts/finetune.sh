#!/usr/bin/env bash
# Chạy trọn quy trình fine-tune (setup -> dữ liệu -> chia tập -> train -> đánh giá -> ONNX).
# Mọi tham số chuyển cho python -m campplus_vi.pipeline (xem --help), ví dụ:
#   bash scripts/finetune.sh --hf nhuyhoan2004/vi-spk-data                 # cần HF_TOKEN
#   bash scripts/finetune.sh --archive /data/campplus_vi_spk_data.zip --exp-dir /ckpt/campplus_vi_ft
#   bash scripts/finetune.sh --stages train,eval --set data.batch_size=32 --set optim.grad_accum=4
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-$([[ -x .venv/bin/python && -z "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" ]] && echo .venv/bin/python || echo python)}
PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" exec "$PY" -m campplus_vi.pipeline "$@"
