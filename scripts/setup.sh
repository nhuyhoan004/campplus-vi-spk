#!/usr/bin/env bash
# Cài môi trường fine-tune trên Linux / macOS / WSL / server GPU / Docker:
#   1. tạo virtualenv (mặc định .venv; bỏ qua nếu đang ở trong venv/conda hoặc --no-venv),
#   2. cài PyTorch (CUDA trên Linux, MPS/CPU trên macOS, hoặc --cpu),
#   3. pip install -e ".[all]" (gói campplus_vi + ONNX + Hugging Face),
#   4. tải 3D-Speaker và checkpoint pretrained.
#
# Dùng:  bash scripts/setup.sh [--cpu] [--no-venv] [--venv DIR] [--python PY]
#        bash scripts/setup.sh --cpu          # máy không có GPU NVIDIA: torch bản CPU, nhẹ hơn nhiều
# Windows (không có bash): xem mục "Môi trường" trong README.
set -euo pipefail
cd "$(dirname "$0")/.."

CPU=0; USE_VENV=1; VENV=${VENV:-.venv}; PY=${PYTHON:-python3}
while [[ $# -gt 0 ]]; do
  case "$1" in
    --cpu) CPU=1 ;;
    --no-venv) USE_VENV=0 ;;
    --venv) VENV=$2; shift ;;
    --python) PY=$2; shift ;;
    -h|--help) sed -n '2,11p' "$0"; exit 0 ;;
    *) echo "tham số không hợp lệ: $1" >&2; exit 2 ;;
  esac
  shift
done

if [[ $USE_VENV == 1 && -z "${VIRTUAL_ENV:-}" && -z "${CONDA_PREFIX:-}" ]]; then
  if [[ ! -x "$VENV/bin/python" ]]; then
    echo "== tạo virtualenv $VENV ($($PY --version))"
    "$PY" -m venv "$VENV"
  fi
  PY="$VENV/bin/python"
elif [[ -n "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" ]]; then
  PY=python
fi
"$PY" -m pip install -q --upgrade pip

if "$PY" -c "import torch, torchaudio" 2>/dev/null; then
  echo "== đã có torch $("$PY" -c 'import torch; print(torch.__version__)')"
elif [[ $CPU == 1 ]]; then
  echo "== cài torch (CPU)"
  "$PY" -m pip install -q torch torchaudio --index-url https://download.pytorch.org/whl/cpu
else
  echo "== cài torch"
  "$PY" -m pip install -q torch torchaudio
fi

echo "== cài campplus_vi"
"$PY" -m pip install -q -e ".[all]"

echo "== tải 3D-Speaker và checkpoint pretrained"
"$PY" -m campplus_vi.setup.assets

"$PY" - <<'PYEOF'
import torch
from campplus_vi.core.model import pick_device
d = pick_device()
name = torch.cuda.get_device_name(d) if d.type == "cuda" else d.type
print(f"== xong: torch {torch.__version__}, thiết bị mặc định: {name}")
PYEOF
[[ $USE_VENV == 1 && -z "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" ]] && echo "   kích hoạt: source $VENV/bin/activate"
echo "   kiểm tra nhanh: bash scripts/smoke_test.sh"
