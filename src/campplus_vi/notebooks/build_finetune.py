#!/usr/bin/env python3
"""Sinh notebook fine-tune cho Colab (notebooks/colab_finetune.ipynb) và Kaggle (notebooks/kaggle_finetune.ipynb).

Hai notebook clone repo từ GitHub, `pip install -e .` rồi chạy các module campplus_vi; chỉ khác phần riêng của
từng nền tảng (thư mục làm việc, cách đọc secret, Google Drive). Sửa notebook ở đây rồi chạy lại:

    python -m campplus_vi.notebooks.build_finetune
"""
from __future__ import annotations

import json

from campplus_vi.core.paths import ROOT
from campplus_vi.notebooks.build_demo import code, md

REPO_URL = "https://github.com/nhuyhoan004/campplus-vi-spk.git"
REPO_REF = "main"
HF_DATA_REPO = "nhuyhoan2004/vi-spk-data"        # dataset PRIVATE: vi_spk_data_flac.tar (raw/<spk>/*.flac + spk_map.tsv)
HF_MODEL_REPO = "nhuyhoan2004/campplus-vi-spk"   # model: campplus_vi.bin + campplus_vi.onnx
VIVOS_URL = "https://zenodo.org/api/records/7068130/files/vivos.tar.gz/content"

PLATFORMS = {
    "colab": {
        "file": "colab_finetune.ipynb",
        "title": "Colab",
        "gpu": "Runtime → Change runtime type → **T4** hoặc **L4 GPU**",
        "secret": "🔑 *Secrets* ở thanh bên trái, bật *Notebook access*",
        "work": "/content/campplus-vi-spk",
        "data": "/content/campplus-vi-spk/data",
        "scratch": "/content",
        "exp": '"/content/drive/MyDrive/campplus_vi_exp" if USE_DRIVE else "/content/exp/campplus_vi_ft"',
        "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "L4"}},
    },
    "kaggle": {
        "file": "kaggle_finetune.ipynb",
        "title": "Kaggle",
        "gpu": "Settings → Accelerator → **GPU T4 x2** (P100 không còn được PyTorch mới hỗ trợ), "
               "Settings → **Internet on** (cần xác minh số điện thoại)",
        "secret": "*Add-ons → Secrets*, tạo secret `HF` và tick cho notebook này",
        "work": "/kaggle/working/campplus-vi-spk",
        # Dữ liệu giọng nói để ngoài /kaggle/working: thư mục đó được lưu thành output của notebook
        "data": "/kaggle/tmp/campplus_vi_data",
        "scratch": "/kaggle/tmp",
        "exp": '"/kaggle/working/exp/campplus_vi_ft"',
        "metadata": {"kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True}},
    },
}


def cells(p: str) -> list[dict]:
    c = PLATFORMS[p]
    colab = p == "colab"
    drive_cfg = ('DRIVE_ZIP = "/content/drive/MyDrive/campplus_vi_spk_data.zip"  # chỉ dùng khi DATA_SOURCE = "archive"\n'
                 'USE_DRIVE = False         # True: lưu checkpoint lên Drive (chạy tiếp được sau khi Colab ngắt)\n'
                 if colab else
                 'ARCHIVE = "/kaggle/input/<dataset>/campplus_vi_spk_data.zip"  # chỉ dùng khi DATA_SOURCE = "archive"\n')
    secret_cell = ('from google.colab import userdata\nos.environ["HF_TOKEN"] = userdata.get(HF_SECRET).strip()'
                   if colab else
                   'from kaggle_secrets import UserSecretsClient\n'
                   'os.environ["HF_TOKEN"] = UserSecretsClient().get_secret(HF_SECRET).strip()')
    archive = "DRIVE_ZIP" if colab else "ARCHIVE"
    out = [
        md(f"""
# Fine-tune CAM++ cho speaker embedding tiếng Việt ({c['title']})

Chạy lần lượt từ trên xuống. {c['gpu']}.

1. **Cấu hình**: nguồn dữ liệu, nơi lưu checkpoint, repo HF để push. Ngay sau đó là ô **token Hugging Face**
   ({c['secret']}).
2. **Code**: clone [campplus-vi-spk]({REPO_URL.removesuffix('.git')}) và `pip install -e .`.
3. **Chuẩn bị**: 3D-Speaker (định nghĩa CAM++) và checkpoint pretrained `iic/speech_campplus_sv_zh-cn_16k-common`.
4. **Dữ liệu**: tải `raw/<spk_id>/*.flac|wav` + `spk_map.tsv`, chia train/val/test theo speaker, sinh trials.
5. **Mốc so sánh**: EER của checkpoint pretrained trên test.
6. **Train**: lưu `last.pt` mỗi epoch, chạy lại ô train là tự chạy tiếp.
7. **Đánh giá** trên test nội bộ: pretrained, `best.pt`, `last.pt`.
8. **Benchmark công khai**: VIVOS (Zenodo) và Vietnam-Celeb test (HF, gated).
9. **Xuất ONNX và push** model lên Hugging Face (tuỳ chọn).

Dữ liệu giọng nói là dữ liệu cá nhân: dataset trên HF phải để **private**{', thư mục kết quả để ở Drive riêng' if colab else '; notebook để dữ liệu ngoài `/kaggle/working` nên dữ liệu không bị lưu vào output'}.

*Notebook này được sinh bởi `python -m campplus_vi.notebooks.build_finetune`, đừng sửa trực tiếp ở đây.*
"""),
        md("## 1. Cấu hình"),
        code(f"""
DATA_SOURCE   = "hf"      # "hf": dataset private {HF_DATA_REPO} | "archive": file zip/tar có sẵn
HF_DATA_REPO  = "{HF_DATA_REPO}"
HF_MODEL_REPO = "{HF_MODEL_REPO}"
HF_SECRET     = "HF"      # tên secret chứa token Hugging Face
{drive_cfg}EXP_DIR   = {c['exp']}
WORK      = "{c['work']}"
DATA      = "{c['data']}"
SCRATCH   = "{c['scratch']}"
REPO_REF  = "{REPO_REF}"  # nhánh / tag / commit của repo
VAL_SPK, TEST_SPK = 50, 100  # số speaker cho val / test (không xuất hiện trong train)
EPOCHS    = 20
BATCH     = 128
PUSH_TO_HF = False        # True: xuất ONNX và push checkpoint cuối lên HF_MODEL_REPO ở mục 9
"""),
        code("!nvidia-smi --query-gpu=name,memory.total --format=csv"
             + ('\nif USE_DRIVE or DATA_SOURCE == "archive":\n    from google.colab import drive\n    drive.mount("/content/drive")'
                if colab else "")),
        md("## Token Hugging Face" + (" (bấm chạy tay)\nColab chỉ trả secret khi ô được chạy từ giao diện. " if colab else "\n")
           + "Token cần quyền đọc dataset private và repo gated (Vietnam-Celeb), quyền ghi nếu push model."),
        code("import os\n" + secret_cell + '\nprint("đã nạp HF_TOKEN")'),
        md("## 2. Code của repo"),
        code(f"""
import os
if not os.path.isdir(f"{{WORK}}/.git"):
    !git clone -q {REPO_URL} "{{WORK}}"
!git -C "{{WORK}}" fetch -q origin && git -C "{{WORK}}" checkout -q {{REPO_REF}} && git -C "{{WORK}}" pull -q --ff-only || true
!git -C "{{WORK}}" log --oneline -1
# torch/torchaudio có sẵn trên nền tảng: pip chỉ cài phần còn thiếu
!pip install -q -e "{{WORK}}[bench,hub]"
%cd {{WORK}}
"""),
        md("## 3. 3D-Speaker và checkpoint pretrained"),
        code("!python -m campplus_vi.setup.assets"),
        md("## 4. Dữ liệu"),
        code(f"""
%cd {{WORK}}
if DATA_SOURCE == "hf":
    !python -m campplus_vi.data.fetch --hf {{HF_DATA_REPO}} --out "{{DATA}}"
else:
    !python -m campplus_vi.data.fetch --archive "{{{archive}}}" --out "{{DATA}}"
!python -m campplus_vi.data.prepare --raw-dir "{{DATA}}/raw" --out-dir "{{DATA}}" --val-spk {{VAL_SPK}} --test-spk {{TEST_SPK}}
!python -m campplus_vi.data.trials --data-dir "{{DATA}}/val"
!python -m campplus_vi.data.trials --data-dir "{{DATA}}/test"
!python -m campplus_vi.data.trials --data-dir "{{DATA}}/test" --target-per-spk 200 --out "{{DATA}}/test/trials_big"
"""),
        md("## 5. Mốc so sánh: checkpoint pretrained (chưa fine-tune)"),
        code("""
%cd {WORK}
!mkdir -p "{EXP_DIR}"
!python -m campplus_vi.evaluation.evaluate --data-dir "{DATA}/test" --checkpoint pretrained/campplus_cn_common.bin --scores "{EXP_DIR}/scores_test_pretrained.txt"
"""),
        md("## 6. Fine-tune\nChạy lại ô này sau khi phiên bị ngắt: tự chạy tiếp từ `last.pt` trong `EXP_DIR` "
           "(thêm `--no-resume` để train lại từ đầu). GPU ít VRAM: giảm `BATCH` và thêm "
           "`--set optim.grad_accum=4 --set model.memory_efficient=true`."),
        code("""
%cd {WORK}
!python -m campplus_vi.training.train --config conf/finetune.yaml --set data.train="{DATA}/train" --set data.val="{DATA}/val" --set exp_dir="{EXP_DIR}" --set optim.epochs={EPOCHS} --set data.batch_size={BATCH} --set data.num_workers={max(2, os.cpu_count() - 1)}
"""),
        md("## 7. Đánh giá trên test nội bộ\nSo sánh pretrained, checkpoint tốt nhất trên val (`best.pt`) và epoch cuối (`last.pt`)."),
        code("""
%cd {WORK}
CKPTS = {"pretrained": "pretrained/campplus_cn_common.bin", "best": f"{EXP_DIR}/best.pt", "last": f"{EXP_DIR}/last.pt"}
for name, ck in CKPTS.items():
    !python -m campplus_vi.benchmarks.bench_eval --name test --wav-scp "{DATA}/test/wav.scp" --trials "{DATA}/test/trials_big" --ckpt "{ck}"
"""),
        md("## 8. Benchmark công khai\n"
           "- **VIVOS** (Zenodo, CC BY-NC-SA 4.0): 65 speaker, `vivos_all` và `vivos_hard` (nontarget cùng giới tính).\n"
           "- **Vietnam-Celeb** split `test` (HF `hustep-lab/Vietnam-Celeb`, gated: bấm *Agree* trên trang dataset): "
           "giao thức tự định nghĩa all-pairs và balanced (trial list chính thức E/H không còn tải được)."),
        code(f"""
%cd {{WORK}}
![ -d "{{SCRATCH}}/bench/vivos" ] || (mkdir -p "{{SCRATCH}}/bench" && cd "{{SCRATCH}}/bench" && wget -q -O vivos.tar.gz "{VIVOS_URL}" && tar -xzf vivos.tar.gz && rm vivos.tar.gz)
!python -m campplus_vi.benchmarks.vivos "{{SCRATCH}}/bench/vivos" "{{SCRATCH}}/bench/vivos_kaldi"
for name, ck in CKPTS.items():
    for t in ["vivos_all", "vivos_hard"]:
        !python -m campplus_vi.benchmarks.bench_eval --name {{t}} --wav-scp "{{SCRATCH}}/bench/vivos_kaldi/wav.scp" --trials "{{SCRATCH}}/bench/vivos_kaldi/{{t}}.trials" --ckpt "{{ck}}"
"""),
        code("""
%cd {WORK}
from huggingface_hub import snapshot_download
pq = snapshot_download("hustep-lab/Vietnam-Celeb", repo_type="dataset", allow_patterns=["data/test-*"], local_dir=f"{SCRATCH}/bench/vnceleb_hf")
!python -m campplus_vi.benchmarks.vnceleb prep --pq-dir "{pq}/data" --out "{SCRATCH}/bench/vnceleb"
for name, ck in CKPTS.items():
    !python -m campplus_vi.benchmarks.vnceleb eval --out "{SCRATCH}/bench/vnceleb" --ckpt "{ck}" --max-seconds 60
"""),
        md("## 9. Xuất ONNX và push lên Hugging Face\n"
           "Chỉ chạy khi `PUSH_TO_HF = True` và kết quả ở mục 7–8 tốt hơn bản đang có trên `HF_MODEL_REPO`. "
           "Ghi đè `campplus_vi.bin` và `campplus_vi.onnx`; model card (README.md) giữ nguyên, cập nhật số liệu bằng tay."),
        code("""
%cd {WORK}
import torch
from huggingface_hub import HfApi
PUSH_CKPT = f"{EXP_DIR}/last.pt"   # hoặc best.pt
HF_OUT = f"{SCRATCH}/hf_model"
os.makedirs(HF_OUT, exist_ok=True)
torch.save(torch.load(PUSH_CKPT, map_location="cpu", weights_only=True)["model"], f"{HF_OUT}/campplus_vi.bin")
!python -m campplus_vi.export.export_onnx "{HF_OUT}/campplus_vi.bin" "{HF_OUT}/campplus_vi.onnx"
if PUSH_TO_HF:
    HfApi().upload_folder(folder_path=HF_OUT, repo_id=HF_MODEL_REPO, repo_type="model",
                          commit_message=f"Cập nhật checkpoint ({os.path.basename(PUSH_CKPT)})")
    print("đã push lên", HF_MODEL_REPO)
"""),
        md("Ví dụ: embedding 192 chiều bằng bản ONNX vừa xuất (không cần PyTorch) và cosine giữa hai câu test."),
        code("""
import sys
sys.path.insert(0, f"{WORK}/src")  # kernel đã chạy trước khi pip install -e: thêm src/ để import được
from campplus_vi.export.infer_onnx import Embedder
emb = Embedder(f"{HF_OUT}/campplus_vi.onnx")
wav_scp = dict(l.split(maxsplit=1) for l in open(f"{DATA}/test/wav.scp", encoding="utf-8").read().splitlines())
a, b = list(wav_scp)[:2]
print(a, b, "cosine =", float(emb(wav_scp[a]) @ emb(wav_scp[b])))
"""),
    ]
    return out


def main() -> None:
    for p, c in PLATFORMS.items():
        nb = {"cells": cells(p),
              "metadata": {**c["metadata"], "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                           "language_info": {"name": "python"}},
              "nbformat": 4, "nbformat_minor": 4}
        path = ROOT / "notebooks" / c["file"]
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"{path.relative_to(ROOT)}: {len(nb['cells'])} ô")


if __name__ == "__main__":
    main()
