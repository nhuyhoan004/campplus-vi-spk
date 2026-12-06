"""Đọc/ghi danh sách kiểu Kaldi (wav.scp, utt2spk, trials) và chấm điểm trials."""
from __future__ import annotations

from pathlib import Path

import numpy as np


def read_kv(path: Path) -> dict[str, str]:
    """Đọc file kiểu Kaldi: <key> <value...> mỗi dòng."""
    out = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) == 2:
            out[parts[0]] = parts[1]
    return out


def read_trials(path: Path) -> list[tuple[str, str, int]]:
    """<utt_enroll> <utt_test> <target|nontarget> -> [(a, b, 1|0)]."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        a, b, lab = line.split()[:3]
        rows.append((a, b, 1 if lab == "target" else 0))
    return rows


def score_trials(emb: dict, trials: list[tuple[str, str, int]]) -> tuple[np.ndarray, np.ndarray]:
    """Cosine giữa hai embedding đã chuẩn hoá L2 cho từng trial."""
    scores = np.array([float(emb[a] @ emb[b]) for a, b, _ in trials])
    labels = np.array([y for _, _, y in trials])
    return scores, labels
