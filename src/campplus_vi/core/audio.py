"""Đọc audio và trích fbank Kaldi 80 chiều giống pipeline của 3D-Speaker."""
from __future__ import annotations

import numpy as np
import soundfile as sf
import torch
import torchaudio.compliance.kaldi as kaldi

SR = 16000


def load_wav(path: str) -> np.ndarray:
    """WAV/FLAC 16 kHz mono -> float32 trong [-1, 1] (giống torchaudio.load mà 3D-Speaker dùng)."""
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(f"{path}: {sr} Hz, cần {SR} Hz (chạy bash scripts/resample.sh)")
    return y[:, 0]


def fbank(wav: torch.Tensor) -> torch.Tensor:
    """(N,) -> (T, 80): Kaldi fbank 80 chiều, trừ trung bình theo câu, như pipeline của 3D-Speaker."""
    feat = kaldi.fbank(wav.unsqueeze(0), num_mel_bins=80, sample_frequency=SR, dither=0.0)
    return feat - feat.mean(0, keepdim=True)


def fbank_batch(wavs: torch.Tensor) -> torch.Tensor:
    """(B, N) -> (B, T, 80); chạy trên device của wavs (GPU nhanh hơn CPU yếu của Colab/Kaggle)."""
    return torch.stack([fbank(w) for w in wavs])
