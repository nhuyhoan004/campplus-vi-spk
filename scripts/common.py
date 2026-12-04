"""Phần dùng chung cho train.py và evaluate.py: đọc danh sách Kaldi, audio, fbank, model CAM++."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio.compliance.kaldi as kaldi

SR = 16000


def read_kv(path: Path) -> dict[str, str]:
    """Đọc file kiểu Kaldi: <key> <value...> mỗi dòng."""
    out = {}
    for line in Path(path).read_text().splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            out[parts[0]] = parts[1]
    return out


def load_wav(path: str) -> np.ndarray:
    """WAV 16 kHz mono -> float32 trong [-1, 1] (giống torchaudio.load mà 3D-Speaker dùng)."""
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != SR:
        raise ValueError(f"{path}: {sr} Hz, cần {SR} Hz (chạy scripts/resample.sh)")
    return y[:, 0]


def fbank(wav: torch.Tensor) -> torch.Tensor:
    """(N,) -> (T, 80): Kaldi fbank 80 chiều, trừ trung bình theo câu, như pipeline của 3D-Speaker."""
    feat = kaldi.fbank(wav.unsqueeze(0), num_mel_bins=80, sample_frequency=SR, dither=0.0)
    return feat - feat.mean(0, keepdim=True)


def fbank_batch(wavs: torch.Tensor) -> torch.Tensor:
    """(B, N) -> (B, T, 80); chạy trên device của wavs (GPU nhanh hơn 2 CPU của Colab)."""
    return torch.stack([fbank(w) for w in wavs])


def build_campplus(speakerlab_dir: str | Path, checkpoint: str | Path | None = None,
                   embedding_size: int = 192) -> nn.Module:
    """CAM++ của 3D-Speaker. checkpoint: file .bin gốc của 3D-Speaker hoặc best/last.pt của train.py."""
    sys.path.insert(0, str(speakerlab_dir))
    from speakerlab.models.campplus.DTDNN import CAMPPlus  # noqa: E402

    # memory_efficient=False: không dùng gradient checkpointing (model 7M tham số, T4 đủ bộ nhớ) nên train nhanh hơn
    model = CAMPPlus(feat_dim=80, embedding_size=embedding_size, memory_efficient=False)
    if checkpoint:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if "model" in state:
            state = state["model"]
        model.load_state_dict(state, strict=True)
    return model


@torch.no_grad()
def embed_utts(model: nn.Module, wav_scp: dict[str, str], utts: list[str], device: torch.device,
               max_seconds: float | None = None) -> dict[str, torch.Tensor]:
    """Embedding (đã chuẩn hoá L2) cho từng utterance, dùng cả câu (cắt ở max_seconds nếu có)."""
    model.eval()
    out = {}
    for utt in utts:
        y = load_wav(wav_scp[utt])
        if max_seconds:
            y = y[: int(max_seconds * SR)]
        if len(y) < SR // 2:  # quá ngắn cho fbank ổn định: lặp lại cho đủ 0,5 s
            y = np.tile(y, int(np.ceil(SR / 2 / max(len(y), 1))))
        feat = fbank(torch.from_numpy(y).to(device)).unsqueeze(0)
        out[utt] = F.normalize(model(feat).float(), dim=-1)[0].cpu()
    return out


def read_trials(path: Path) -> list[tuple[str, str, int]]:
    rows = []
    for line in Path(path).read_text().splitlines():
        a, b, lab = line.split()[:3]
        rows.append((a, b, 1 if lab == "target" else 0))
    return rows


def score_trials(emb: dict[str, torch.Tensor], trials: list[tuple[str, str, int]]) -> tuple[np.ndarray, np.ndarray]:
    scores = np.array([float(emb[a] @ emb[b]) for a, b, _ in trials])
    labels = np.array([y for _, _, y in trials])
    return scores, labels
