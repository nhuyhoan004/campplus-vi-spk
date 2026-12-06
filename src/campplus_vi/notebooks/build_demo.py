#!/usr/bin/env python3
"""Sinh notebooks/demo_hf.ipynb: demo Colab dùng model CAM++ tiếng Việt tải thẳng từ Hugging Face (bản ONNX).

Không cần GPU, PyTorch hay token: repo model là public. Tải file audio lên, in ma trận cosine giữa các file.

    python -m campplus_vi.notebooks.build_demo
"""
from __future__ import annotations

import json
from pathlib import Path

from campplus_vi.core.paths import ROOT

HF_MODEL_REPO = "nhuyhoan2004/campplus-vi-spk"
COLAB_URL = f"https://colab.research.google.com/#fileId=https://huggingface.co/{HF_MODEL_REPO}/blob/main/demo_hf.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


CELLS = [
    md(f"""
# Demo: so khớp giọng nói tiếng Việt với CAM++ (Hugging Face + Colab)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB_URL})

Model: [{HF_MODEL_REPO}](https://huggingface.co/{HF_MODEL_REPO}) — CAM++ fine-tune cho tiếng Việt, embedding 192 chiều.
Notebook dùng bản **ONNX** (`campplus_vi.onnx`) nên chạy được trên CPU, không cần GPU hay PyTorch.

1. Cài thư viện và tải model từ Hugging Face.
2. Tải lên từ 2 file audio trở lên (wav, mp3, m4a, flac...; tự chuyển về 16 kHz mono).
3. Xem ma trận điểm cosine: càng cao càng có khả năng cùng một người nói.

Audio bạn tải lên chỉ nằm trong phiên Colab này, không được gửi đi nơi khác.
"""),
    md("## 1. Cài đặt và tải model"),
    code(f"""
!pip -q install onnxruntime kaldi-native-fbank huggingface_hub librosa
from huggingface_hub import hf_hub_download
MODEL = hf_hub_download("{HF_MODEL_REPO}", "campplus_vi.onnx")
print("model:", MODEL)
"""),
    code("""
import kaldi_native_fbank as knf
import librosa
import numpy as np
import onnxruntime as ort

SR = 16000
sess = ort.InferenceSession(MODEL, providers=ort.get_available_providers())


def fbank(wav: np.ndarray) -> np.ndarray:
    # Fbank Kaldi 80 bin (25 ms / 10 ms, dither 0), trừ trung bình theo câu: giống hệt lúc train
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = SR
    opts.frame_opts.dither = 0.0
    opts.mel_opts.num_bins = 80
    opts.energy_floor = 1.0
    fb = knf.OnlineFbank(opts)
    fb.accept_waveform(SR, wav.tolist())
    fb.input_finished()
    feat = np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)])
    return (feat - feat.mean(0, keepdims=True)).astype(np.float32)


def embed(path: str) -> np.ndarray:
    wav, _ = librosa.load(path, sr=SR, mono=True)   # đọc mọi định dạng, resample về 16 kHz mono
    e = sess.run(["embedding"], {"feats": fbank(wav)[None]})[0][0]
    return e / np.linalg.norm(e)                     # chuẩn hoá L2: tích vô hướng = cosine
"""),
    md("## 2. Tải audio lên\nChọn từ 2 file trở lên. Nên dùng đoạn chỉ có **một người nói**, dài từ 3 giây."),
    code("""
from google.colab import files
uploaded = list(files.upload())
assert len(uploaded) >= 2, "cần ít nhất 2 file"
"""),
    md("## 3. Điểm cosine giữa các file"),
    code("""
import pandas as pd
embs = {name: embed(name) for name in uploaded}
names = list(embs)
E = np.stack([embs[n] for n in names])
pd.DataFrame(E @ E.T, index=names, columns=names).round(3)
"""),
    md("""
**Đọc kết quả.** Điểm là cosine trong khoảng [-1, 1]. Ngưỡng quyết định "cùng người" phụ thuộc chất lượng và độ dài audio:
hãy chọn ngưỡng trên vài cặp đã biết chắc (cùng người / khác người) từ chính nguồn audio của bạn.

Embedding (vector 192 chiều trong `embs`) dùng trực tiếp được cho phân cụm người nói (diarization), tìm kiếm giọng, v.v.
Chi tiết model, benchmark (Vietnam-Celeb, VIVOS) và cách train: xem model card trên Hugging Face.
"""),
]


def main() -> None:
    nb = {"cells": CELLS, "metadata": {"colab": {"provenance": []},
                                        "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                        "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    path = ROOT / "notebooks" / "demo_hf.ipynb"
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{path.relative_to(ROOT)}: {len(nb['cells'])} ô")


if __name__ == "__main__":
    main()
