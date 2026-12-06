"""Model CAM++ (3D-Speaker): chọn thiết bị, tìm 3D-Speaker, dựng model, trích embedding."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from campplus_vi.core.audio import SR, fbank, load_wav
from campplus_vi.core.paths import ROOT


def pick_device(name: str | None = "auto") -> torch.device:
    """auto: CUDA nếu có, rồi Apple MPS, cuối cùng CPU. Ghi đè bằng tên (cuda, cuda:1, mps, cpu)
    hoặc biến môi trường CAMPPLUS_DEVICE."""
    name = os.environ.get("CAMPPLUS_DEVICE") or name or "auto"
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_speakerlab(path: str | Path | None = None) -> Path:
    """Thư mục 3D-Speaker (chứa speakerlab/): đường dẫn đưa vào, biến SPEAKERLAB_DIR, hoặc <repo>/3D-Speaker."""
    tried = []
    for cand in (path, os.environ.get("SPEAKERLAB_DIR"), "3D-Speaker", ROOT / "3D-Speaker"):
        if not cand:
            continue
        cand = Path(cand)
        for c in (cand, ROOT / cand) if not cand.is_absolute() else (cand,):
            if (c / "speakerlab").is_dir():
                return c
            tried.append(str(c))
    raise SystemExit(f"Không thấy 3D-Speaker (đã tìm: {', '.join(dict.fromkeys(tried))}). "
                     "Chạy: python -m campplus_vi.setup.assets  (hoặc bash scripts/setup.sh)")


def build_campplus(speakerlab_dir: str | Path | None, checkpoint: str | Path | None = None,
                   embedding_size: int = 192, memory_efficient: bool = False) -> nn.Module:
    """CAM++ của 3D-Speaker. checkpoint: file .bin gốc của 3D-Speaker hoặc best/last.pt của training.train.

    memory_efficient=True bật gradient checkpointing: chậm hơn nhưng tốn ít VRAM (GPU 4–6 GB).
    """
    sys.path.insert(0, str(resolve_speakerlab(speakerlab_dir)))
    from speakerlab.models.campplus.DTDNN import CAMPPlus  # noqa: E402

    model = CAMPPlus(feat_dim=80, embedding_size=embedding_size, memory_efficient=memory_efficient)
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
