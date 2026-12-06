# Image fine-tune CAM++ tiếng Việt: chạy được trên mọi máy có Docker (GPU NVIDIA hoặc chỉ CPU).
# Image chỉ chứa code, 3D-Speaker và checkpoint pretrained; dữ liệu và kết quả gắn vào bằng volume.
#
#   docker build -t campplus-vi-spk .                                     # torch CUDA (cần driver NVIDIA đủ mới)
#   docker build -t campplus-vi-spk:cpu --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cpu .
#   docker build -t campplus-vi-spk:cu126 --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu126 .  # driver cũ
#
#   docker run --rm --gpus all --shm-size 4g -v "$PWD/exp:/app/exp" campplus-vi-spk --smoke
#   docker run --rm --gpus all --shm-size 4g -e HF_TOKEN -v "$PWD/data:/app/data" -v "$PWD/exp:/app/exp" \
#       campplus-vi-spk --hf nhuyhoan2004/vi-spk-data
# Hoặc dùng docker compose (docker-compose.yml).
FROM python:3.12-slim

# Trống = torch mặc định trên PyPI (Linux: kèm CUDA). Đặt index của PyTorch để chọn bản CPU hoặc CUDA khác.
ARG TORCH_INDEX=""
ENV PYTHONUNBUFFERED=1 PYTHONUTF8=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/tmp CAMPPLUS_ROOT=/app

WORKDIR /app
# ffmpeg cho scripts/resample.sh; torch cài trước để lớp nặng nhất được cache khi sửa code
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/* \
 && pip install torch torchaudio ${TORCH_INDEX:+--index-url "$TORCH_INDEX"}

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install -e ".[all]" && python -m campplus_vi.setup.assets

COPY conf ./conf
COPY scripts ./scripts
COPY examples ./examples
RUN mkdir -p data exp && chmod 777 data exp

VOLUME ["/app/data", "/app/exp"]
ENTRYPOINT ["python", "-m", "campplus_vi.pipeline"]
CMD ["--help"]
