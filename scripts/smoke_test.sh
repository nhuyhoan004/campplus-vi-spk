#!/usr/bin/env bash
# Kiểm tra cài đặt bằng dữ liệu giả (vài phút, không cần dữ liệu thật): setup -> dữ liệu giả -> chia tập ->
# train 2 epoch -> đánh giá -> xuất ONNX. Kết quả ghi vào exp/smoke/ (xoá được).
#
# Dùng:  bash scripts/smoke_test.sh [--device cpu|cuda|mps] [các tham số khác của campplus_vi.pipeline]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-$([[ -x .venv/bin/python && -z "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" ]] && echo .venv/bin/python || echo python)}
PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}" exec "$PY" -m campplus_vi.pipeline --smoke --no-resume "$@"
