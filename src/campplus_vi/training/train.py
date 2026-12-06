#!/usr/bin/env python3
"""Fine-tune CAM++ (3D-Speaker, pretrained tiếng Trung) cho speaker embedding tiếng Việt.

- Dữ liệu: data/train (wav.scp, utt2spk) và data/val (+ trials) từ prepare_data.py / make_trials.py.
- Loss AAM-softmax; epoch đầu chỉ train lớp phân loại rồi mới mở backbone; lr giảm theo cosine.
- Cuối mỗi epoch tính EER trên val; lưu last.pt (chạy tiếp được sau khi Colab ngắt) và best.pt.
- best_campplus.bin: state_dict CAM++ thuần, nạp được như checkpoint gốc của 3D-Speaker.

Ví dụ:
    python -m campplus_vi.training.train --config conf/finetune.yaml
    python -m campplus_vi.training.train --config conf/finetune.yaml --set optim.epochs=30 --set exp_dir=/content/drive/MyDrive/exp
    python -m campplus_vi.training.train --set device=cpu --set data.batch_size=16      # máy không có GPU
    python -m campplus_vi.training.train --set data.batch_size=32 --set optim.grad_accum=4 --set model.memory_efficient=true  # GPU 4–6 GB
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

from campplus_vi.core.audio import SR, fbank_batch, load_wav
from campplus_vi.core.lists import read_kv, read_trials, score_trials
from campplus_vi.core.metrics import eer, error_rates, min_dcf
from campplus_vi.core.model import build_campplus, embed_utts, pick_device


# ---------------------------------------------------------------- cấu hình
def load_config(path: Path, overrides: list[str]) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, _, val = item.partition("=")
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    return cfg


def resolve_workers(value) -> int:
    """num_workers: số nguyên, hoặc "auto" = số CPU trừ 1 (tối đa 8)."""
    if value in (None, "auto"):
        return max(0, min(8, (os.cpu_count() or 1) - 1))
    return int(value)


def amp_dtype(value, device: torch.device) -> torch.dtype | None:
    """optim.amp: true/fp16 = float16, bf16 = bfloat16, false = tắt. Chỉ dùng trên CUDA."""
    if device.type != "cuda" or value in (False, None, "false", "off", "fp32"):
        return None
    if value == "bf16":
        if not torch.cuda.is_bf16_supported():
            print("GPU không hỗ trợ bf16, dùng fp16", flush=True)
            return torch.float16
        return torch.bfloat16
    return torch.float16


# ---------------------------------------------------------------- dữ liệu
class TrainSet(Dataset):
    """Mỗi phần tử: một đoạn chunk_seconds cắt ngẫu nhiên (câu ngắn thì lặp lại) và chỉ số speaker."""

    def __init__(self, data_dir: Path, chunk_seconds: float, gain_db: float):
        wav = read_kv(data_dir / "wav.scp")
        utt2spk = read_kv(data_dir / "utt2spk")
        self.utts = sorted(wav)
        self.paths = [wav[u] for u in self.utts]
        self.speakers = sorted(set(utt2spk.values()))
        index = {s: i for i, s in enumerate(self.speakers)}
        self.labels = [index[utt2spk[u]] for u in self.utts]
        self.n = int(chunk_seconds * SR)
        self.gain_db = gain_db

    def __len__(self) -> int:
        return len(self.utts)

    def __getitem__(self, i: int):
        y = load_wav(self.paths[i])
        if len(y) < self.n:
            y = np.tile(y, math.ceil(self.n / max(len(y), 1)))
        start = random.randint(0, len(y) - self.n)
        y = y[start : start + self.n]
        if self.gain_db > 0:
            y = y * 10 ** (random.uniform(-self.gain_db, self.gain_db) / 20)
        return torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)), self.labels[i]


# ---------------------------------------------------------------- loss
class AAMSoftmax(nn.Module):
    """Additive angular margin: logit của lớp đúng là s·cos(θ + m)."""

    def __init__(self, emb_dim: int, n_classes: int, scale: float):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_classes, emb_dim))
        nn.init.xavier_normal_(self.weight)
        self.scale = scale

    def forward(self, emb: torch.Tensor, labels: torch.Tensor, margin: float) -> tuple[torch.Tensor, torch.Tensor]:
        cos = F.linear(F.normalize(emb.float()), F.normalize(self.weight)).clamp(-1 + 1e-7, 1 - 1e-7)
        if margin > 0:
            sin = torch.sqrt(1 - cos**2)
            phi = cos * math.cos(margin) - sin * math.sin(margin)
            # khi θ + m > π thì cos(θ + m) không còn giảm đơn điệu: dùng cos - m·sin(m) thay thế
            phi = torch.where(cos > math.cos(math.pi - margin), phi, cos - math.sin(math.pi - margin) * margin)
            onehot = F.one_hot(labels, cos.size(1)).bool()
            logits = torch.where(onehot, phi, cos)
        else:
            logits = cos
        logits = logits * self.scale
        return F.cross_entropy(logits, labels), (cos.argmax(1) == labels).float().mean()


# ---------------------------------------------------------------- đánh giá
def evaluate(model, data_dir: Path, device, max_seconds, p_target) -> tuple[float, float]:
    trials = read_trials(data_dir / "trials")
    wav = read_kv(data_dir / "wav.scp")
    utts = sorted({a for a, _, _ in trials} | {b for _, b, _ in trials})
    emb = embed_utts(model, wav, utts, device, max_seconds)
    scores, labels = score_trials(emb, trials)
    fnr, fpr = error_rates(scores, labels)
    return eer(fnr, fpr), min_dcf(fnr, fpr, p_target)


# ---------------------------------------------------------------- train
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=Path("conf/finetune.yaml"))
    ap.add_argument("--set", action="append", default=[], metavar="KHÓA=GIÁ_TRỊ", help="ghi đè cấu hình, vd optim.lr=0.01")
    ap.add_argument("--no-resume", action="store_true", help="bỏ qua last.pt, train lại từ đầu")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    d, m, lo, o, ev = cfg["data"], cfg["model"], cfg["loss"], cfg["optim"], cfg["eval"]

    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    device = pick_device(cfg.get("device", "auto"))
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True  # đoạn train dài cố định: cuDNN chọn sẵn thuật toán nhanh nhất
    exp = Path(cfg["exp_dir"]); exp.mkdir(parents=True, exist_ok=True)
    log_f = (exp / "train.log").open("a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); log_f.write(line + "\n"); log_f.flush()

    train_set = TrainSet(Path(d["train"]), d["chunk_seconds"], d["gain_db"])
    workers = resolve_workers(d.get("num_workers", "auto"))
    if len(train_set) < d["batch_size"]:
        sys.exit(f"tập train chỉ có {len(train_set)} câu, ít hơn batch_size={d['batch_size']}")
    loader = DataLoader(train_set, batch_size=d["batch_size"], shuffle=True, drop_last=True,
                        num_workers=workers, pin_memory=device.type == "cuda",
                        persistent_workers=workers > 0)
    n_spk = len(train_set.speakers)

    model = build_campplus(m.get("speakerlab_dir"), m["pretrained"], m["embedding_size"],
                           memory_efficient=bool(m.get("memory_efficient", False))).to(device)
    head = AAMSoftmax(m["embedding_size"], n_spk, lo["scale"]).to(device)
    opt = torch.optim.SGD([{"params": model.parameters(), "lr": 0.0},
                           {"params": head.parameters(), "lr": o["head_lr"]}],
                          lr=o["lr"], momentum=o["momentum"], weight_decay=o["weight_decay"], nesterov=True)
    dtype = amp_dtype(o.get("amp", True), device)
    use_amp = dtype is not None
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)  # bf16 không cần scale loss
    accum = max(1, int(o.get("grad_accum", 1)))

    start_epoch, best_eer = 0, float("inf")
    last = exp / "last.pt"
    if last.exists() and not args.no_resume:
        ck = torch.load(last, map_location="cpu", weights_only=True)
        if ck["speakers"] != train_set.speakers:
            sys.exit(f"{last} train trên tập speaker khác; dùng --no-resume hoặc exp_dir khác")
        model.load_state_dict(ck["model"]); head.load_state_dict(ck["head"])
        opt.load_state_dict(ck["optim"]); scaler.load_state_dict(ck["scaler"])
        start_epoch, best_eer = ck["epoch"] + 1, ck["best_eer"]
        log(f"chạy tiếp từ {last}: epoch {start_epoch + 1}, best val EER {best_eer * 100:.2f}%")
    else:
        log(f"cấu hình: {json.dumps(cfg, ensure_ascii=False)}")
        if start_epoch == 0 and ev.get("eval_pretrained", True):
            e0, dcf0 = evaluate(model, Path(d["val"]), device, ev["val_max_seconds"], ev["p_target"])
            log(f"pretrained (chưa fine-tune): val EER {e0 * 100:.2f}%  minDCF {dcf0:.4f}")
    dev_name = torch.cuda.get_device_name(device) if device.type == "cuda" else device.type
    log(f"train: {len(train_set)} utt, {n_spk} speaker, {len(loader)} bước/epoch, device {dev_name}, "
        f"amp {str(dtype).replace('torch.', '') if use_amp else 'tắt'}, batch {d['batch_size']} x accum {accum}, "
        f"workers {workers}")

    steps_per_epoch = len(loader)
    freeze, epochs = o["freeze_epochs"], o["epochs"]
    tune_steps = max(1, (epochs - freeze) * steps_per_epoch)

    for epoch in range(start_epoch, epochs):
        frozen = epoch < freeze
        model.train(not frozen)  # khi đóng băng: giữ BatchNorm của backbone ở chế độ eval
        head.train()
        for p in model.parameters():
            p.requires_grad_(not frozen)
        t0, tot_loss, tot_acc, n = time.time(), 0.0, 0.0, 0
        for step, (wavs, labels) in enumerate(loader):
            g = epoch * steps_per_epoch + step
            if frozen:
                lr_b, margin = 0.0, 0.0
            else:
                prog = (g - freeze * steps_per_epoch) / tune_steps
                f = o["min_lr_ratio"] + (1 - o["min_lr_ratio"]) * 0.5 * (1 + math.cos(math.pi * prog))
                lr_b = o["lr"] * f
                warm = (g - freeze * steps_per_epoch) / max(1, lo["margin_warmup_epochs"] * steps_per_epoch)
                margin = lo["margin"] * min(1.0, warm)
            opt.param_groups[0]["lr"] = lr_b
            opt.param_groups[1]["lr"] = o["head_lr"] * (f if not frozen else 1.0)

            wavs, labels = wavs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            with torch.no_grad():
                feats = fbank_batch(wavs)
            with torch.autocast(device.type, dtype=dtype or torch.float16, enabled=use_amp):
                if frozen:
                    with torch.no_grad():
                        emb = model(feats)
                else:
                    emb = model(feats)
            loss, acc = head(emb, labels, margin)
            scaler.scale(loss / accum).backward()
            if (step + 1) % accum == 0 or step + 1 == steps_per_epoch:
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
            tot_loss += loss.item(); tot_acc += acc.item(); n += 1
            if step % 50 == 0:
                log(f"epoch {epoch + 1}/{epochs} bước {step}/{steps_per_epoch} loss {loss.item():.3f} "
                    f"acc {acc.item() * 100:.1f}% lr {lr_b:.2e} margin {margin:.3f}{' (đóng băng backbone)' if frozen else ''}")

        val_eer, val_dcf = evaluate(model, Path(d["val"]), device, ev["val_max_seconds"], ev["p_target"])
        log(f"== epoch {epoch + 1}: loss {tot_loss / n:.3f} acc {tot_acc / n * 100:.1f}% | val EER {val_eer * 100:.2f}% "
            f"minDCF {val_dcf:.4f} | {time.time() - t0:.0f}s")
        if val_eer < best_eer:
            best_eer = val_eer
            torch.save({"model": model.state_dict(), "epoch": epoch, "val_eer": val_eer}, exp / "best.pt")
            torch.save(model.state_dict(), exp / "best_campplus.bin")
            log(f"   lưu best (val EER {val_eer * 100:.2f}%)")
        torch.save({"model": model.state_dict(), "head": head.state_dict(), "optim": opt.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "best_eer": best_eer,
                    "speakers": train_set.speakers}, exp / "last.pt.tmp")
        (exp / "last.pt.tmp").replace(last)  # ghi xong mới thay: Colab ngắt giữa chừng không làm hỏng last.pt

    log(f"xong: best val EER {best_eer * 100:.2f}% -> {exp / 'best_campplus.bin'}")


if __name__ == "__main__":
    main()
