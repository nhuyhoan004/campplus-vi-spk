#!/usr/bin/env python3
"""Chạy trọn quy trình fine-tune bằng một lệnh, giống nhau trên máy cá nhân, server GPU, Docker, Colab và Kaggle.

Các bước (--stages, mặc định tất cả trừ baseline):
  setup     tải 3D-Speaker và checkpoint pretrained              (campplus_vi.setup.assets)
  data      lấy dữ liệu về <data-dir>/raw: --hf, --archive hoặc --toy (campplus_vi.data.fetch, data.toy);
            bỏ qua nếu không đưa nguồn nào (dùng <data-dir>/raw có sẵn)
  prepare   chia train/val/test theo speaker và sinh trials     (campplus_vi.data.prepare, data.trials)
  baseline  EER của checkpoint pretrained trên test            (campplus_vi.evaluation.evaluate)
  train     fine-tune, tự chạy tiếp từ last.pt                  (campplus_vi.training.train)
  eval      EER của best.pt trên test                           (campplus_vi.evaluation.evaluate)
  export    xuất ONNX từ best_campplus.bin                      (campplus_vi.export.export_onnx)

Ví dụ:
    python -m campplus_vi.pipeline --smoke                                  # kiểm tra cài đặt với dữ liệu giả, vài phút
    python -m campplus_vi.pipeline --hf nhuyhoan2004/vi-spk-data            # dữ liệu thật từ HF (cần HF_TOKEN)
    python -m campplus_vi.pipeline --archive /data/campplus_vi_spk_data.zip --exp-dir /ckpt/campplus_vi_ft
    python -m campplus_vi.pipeline --stages train,eval --set data.batch_size=32 --set optim.grad_accum=4
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from campplus_vi.core.paths import ROOT

SRC = Path(__file__).resolve().parent.parent  # thư mục src/: các bước con import được campplus_vi kể cả khi chưa pip install
STAGES = ["setup", "data", "prepare", "baseline", "train", "eval", "export"]
DEFAULT_STAGES = [s for s in STAGES if s != "baseline"]


def run(cmd: list[str]) -> None:
    print(f"\n$ {' '.join(str(c) for c in cmd)}", flush=True)
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8",  # Windows: tiếng Việt trong log và tên file
           "PYTHONPATH": os.pathsep.join(filter(None, [str(SRC), os.environ.get("PYTHONPATH")]))}
    r = subprocess.run([str(c) for c in cmd], cwd=ROOT, env=env)
    if r.returncode:
        sys.exit(f"lỗi (mã {r.returncode}): {' '.join(str(c) for c in cmd)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--hf", metavar="REPO", help="dataset Hugging Face chứa vi_spk_data_flac.tar")
    src.add_argument("--archive", type=Path, help="file .zip/.tar chứa raw/<spk_id>/...")
    src.add_argument("--toy", action="store_true", help="sinh dữ liệu giả (giống --smoke nhưng giữ cấu hình train)")
    ap.add_argument("--smoke", action="store_true",
                    help="kiểm tra nhanh: dữ liệu giả, 2 epoch, batch nhỏ, ghi vào exp/smoke/")
    ap.add_argument("--stages", default=",".join(DEFAULT_STAGES), help=f"các bước, cách nhau bởi dấu phẩy: {','.join(STAGES)}")
    ap.add_argument("--config", type=Path, default=Path("conf/finetune.yaml"))
    ap.add_argument("--data-dir", type=Path, default=None, help="mặc định data/ (exp/smoke/data khi --smoke)")
    ap.add_argument("--exp-dir", type=Path, default=None, help="mặc định exp_dir trong config (exp/smoke/exp khi --smoke)")
    ap.add_argument("--val-spk", type=int, default=None, help="mặc định 50 (4 khi --smoke)")
    ap.add_argument("--test-spk", type=int, default=None, help="mặc định 100 (4 khi --smoke)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--device", default=None, help="auto | cuda | mps | cpu")
    ap.add_argument("--set", action="append", default=[], metavar="KHÓA=GIÁ_TRỊ", help="chuyển tiếp cho train.py")
    ap.add_argument("--no-resume", action="store_true", help="train lại từ đầu, bỏ qua last.pt")
    args = ap.parse_args()

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    if unknown := set(stages) - set(STAGES):
        sys.exit(f"bước không hợp lệ: {', '.join(sorted(unknown))}")

    # Đường dẫn người dùng đưa vào tính theo thư mục hiện tại; các bước con chạy trong thư mục repo
    config = args.config if args.config.is_absolute() else (
        (Path.cwd() / args.config).resolve() if (Path.cwd() / args.config).exists() else ROOT / args.config)
    import yaml  # sau argparse để --help chạy được trước khi cài requirements
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))

    smoke = args.smoke
    data_dir = args.data_dir.resolve() if args.data_dir else Path("exp/smoke/data" if smoke else "data")
    exp_dir = args.exp_dir.resolve() if args.exp_dir else Path("exp/smoke/exp" if smoke else cfg["exp_dir"])
    val_spk = args.val_spk if args.val_spk is not None else (4 if smoke else 50)
    test_spk = args.test_spk if args.test_spk is not None else (4 if smoke else 100)
    py = sys.executable

    overrides = [f"data.train={data_dir / 'train'}", f"data.val={data_dir / 'val'}", f"exp_dir={exp_dir}"]
    if smoke:
        overrides += ["optim.epochs=2", "data.batch_size=16", "data.chunk_seconds=2.0", "data.num_workers=0"]
    if args.epochs:
        overrides.append(f"optim.epochs={args.epochs}")
    if args.batch_size:
        overrides.append(f"data.batch_size={args.batch_size}")
    if args.device:
        overrides.append(f"device={args.device}")
    overrides += args.set
    dev = ["--device", args.device] if args.device else []

    print(f"python {sys.version.split()[0]} ({py}), thư mục {ROOT}")
    print(f"bước: {', '.join(stages)} | dữ liệu {data_dir} | kết quả {exp_dir}")
    t0 = time.time()

    if "setup" in stages:
        run([py, "-m", "campplus_vi.setup.assets"])

    if "data" in stages:
        if args.hf:
            run([py, "-m", "campplus_vi.data.fetch", "--hf", args.hf, "--out", data_dir])
        elif args.archive:
            run([py, "-m", "campplus_vi.data.fetch", "--archive", args.archive.resolve(), "--out", data_dir])
        elif args.toy or smoke:
            if not (ROOT / data_dir / "raw").is_dir():
                run([py, "-m", "campplus_vi.data.toy", "--out", data_dir])
        elif not (ROOT / data_dir / "raw").is_dir():
            sys.exit(f"không có {data_dir / 'raw'}: thêm --hf REPO, --archive FILE hoặc --smoke")

    if "prepare" in stages:
        run([py, "-m", "campplus_vi.data.prepare", "--raw-dir", data_dir / "raw", "--out-dir", data_dir,
             "--val-spk", val_spk, "--test-spk", test_spk])
        run([py, "-m", "campplus_vi.data.trials", "--data-dir", data_dir / "val"])
        run([py, "-m", "campplus_vi.data.trials", "--data-dir", data_dir / "test"])

    pretrained = cfg["model"]["pretrained"]
    if "baseline" in stages:
        run([py, "-m", "campplus_vi.evaluation.evaluate", "--data-dir", data_dir / "test", "--checkpoint", pretrained,
             "--scores", exp_dir / "scores_test_pretrained.txt", *dev])

    if "train" in stages:
        cmd = [py, "-m", "campplus_vi.training.train", "--config", config]
        for o in overrides:
            cmd += ["--set", o]
        if args.no_resume:
            cmd.append("--no-resume")
        run(cmd)

    if "eval" in stages:
        run([py, "-m", "campplus_vi.evaluation.evaluate", "--data-dir", data_dir / "test", "--checkpoint", exp_dir / "best.pt",
             "--scores", exp_dir / "scores_test_best.txt", *dev])

    if "export" in stages:
        run([py, "-m", "campplus_vi.export.export_onnx", exp_dir / "best_campplus.bin", exp_dir / "campplus_vi.onnx"])

    print(f"\nxong sau {(time.time() - t0) / 60:.1f} phút; kết quả trong {exp_dir}")


if __name__ == "__main__":
    main()
