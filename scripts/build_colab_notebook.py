#!/usr/bin/env python3
"""Sinh notebooks/colab_finetune.ipynb: notebook Colab chạy trọn quy trình, nhúng code của repo bằng %%writefile.

Notebook không clone repo mà nhúng sẵn code, để chỉ một file .ipynb là chạy được; sửa code trong scripts/ hoặc conf/ rồi chạy lại script này.

    python scripts/build_colab_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = "/content/campplus-vi-spk"
EMBED = ["conf/finetune.yaml", "scripts/common.py", "scripts/compute_eer.py", "scripts/prepare_data.py",
         "scripts/make_trials.py", "scripts/train.py", "scripts/evaluate.py",
         "scripts/bench/bench_eval.py", "scripts/bench/make_vivos_bench.py", "scripts/bench/vnceleb_eval.py",
         "scripts/bench/export_onnx.py", "scripts/bench/infer_onnx.py"]
HF_DATA_REPO = "nhuyhoan2004/vi-spk-data"        # dataset PRIVATE: vi_spk_data_flac.tar (raw/<spk>/*.flac + spk_map.tsv)
HF_MODEL_REPO = "nhuyhoan2004/campplus-vi-spk"   # model: campplus_vi.bin + campplus_vi.onnx
VIVOS_URL = "https://zenodo.org/api/records/7068130/files/vivos.tar.gz/content"
SPEAKERLAB_COMMIT = "065629c313eaf1a01c65c640c46d77e61e9607b4"  # modelscope/3D-Speaker, 2025-12-08
PRETRAINED_URL = ("https://modelscope.cn/models/iic/speech_campplus_sv_zh-cn_16k-common/resolve/master/"
                  "campplus_cn_common.bin")
PRETRAINED_MD5 = "26af1054a87994349aabcc4dffd2f0cd"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def cells() -> list[dict]:
    out = [
        md("""
# Fine-tune CAM++ cho speaker embedding tiếng Việt (Colab)

Chạy lần lượt từ trên xuống (Runtime → Change runtime type → **T4** hoặc **L4 GPU**):

1. **Cấu hình**: nguồn dữ liệu (dataset private trên Hugging Face hoặc file zip trên Drive), nơi lưu checkpoint, repo HF để push.
   Ngay sau đó là ô **token Hugging Face**: đọc từ Colab Secrets (🔑 bên trái, bật *Notebook access*), phải **bấm chạy bằng tay**.
2. **Code**: các ô `%%writefile` ghi code của repo `campplus-vi-spk` ra `/content/campplus-vi-spk`.
3. **Chuẩn bị**: 3D-Speaker (định nghĩa CAM++), checkpoint pretrained `iic/speech_campplus_sv_zh-cn_16k-common`.
4. **Dữ liệu**: tải `raw/<spk_id>/*.flac|wav` + `spk_map.tsv`, chia train/val/test theo speaker, sinh trials.
5. **Mốc so sánh**: EER của checkpoint pretrained trên test.
6. **Train**: lưu `last.pt` mỗi epoch; nếu `EXP_DIR` trên Drive thì Colab ngắt vẫn chạy tiếp được từ `last.pt`.
7. **Đánh giá** trên test nội bộ: pretrained, `best.pt`, `last.pt`.
8. **Benchmark công khai**: VIVOS (Zenodo) và Vietnam-Celeb test (HF, gated).
9. **Xuất ONNX và push** model lên Hugging Face (tuỳ chọn).

Dữ liệu giọng nói là dữ liệu cá nhân: dataset trên HF phải để **private**, thư mục kết quả để ở Drive riêng.

*Notebook này được sinh bởi `scripts/build_colab_notebook.py`, đừng sửa code trực tiếp ở đây.*
"""),
        md("## 1. Cấu hình"),
        code(f"""
DATA_SOURCE   = "hf"      # "hf": dataset private {HF_DATA_REPO} | "drive": file zip trên Drive
HF_DATA_REPO  = "{HF_DATA_REPO}"
HF_MODEL_REPO = "{HF_MODEL_REPO}"
HF_SECRET     = "HF"      # tên secret chứa token HF trong Colab Secrets
DRIVE_ZIP = "/content/drive/MyDrive/campplus_vi_spk_data.zip"  # chỉ dùng khi DATA_SOURCE = "drive"
USE_DRIVE = False         # True: lưu checkpoint lên Drive (chạy tiếp được sau khi Colab ngắt)
EXP_DIR   = "/content/drive/MyDrive/campplus_vi_exp" if USE_DRIVE else "/content/exp/campplus_vi_ft"
WORK      = "{WORK}"
VAL_SPK, TEST_SPK = 50, 100  # số speaker cho val / test (không xuất hiện trong train)
EPOCHS    = 20
BATCH     = 128
PUSH_TO_HF = False        # True: xuất ONNX và push checkpoint cuối lên HF_MODEL_REPO ở mục 9
"""),
        code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
if USE_DRIVE or DATA_SOURCE == "drive":
    from google.colab import drive
    drive.mount("/content/drive")
"""),
        md("## Token Hugging Face (bấm chạy tay)\n"
           "Colab chỉ trả secret khi ô được chạy từ giao diện. Token cần quyền đọc dataset private "
           "và repo gated (Vietnam-Celeb), quyền ghi nếu push model."),
        code("""
import os
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get(HF_SECRET).strip()
print("đã nạp HF_TOKEN")
"""),
        md("## 2. Code của repo"),
        code(f"!mkdir -p {WORK}/scripts/bench {WORK}/conf {WORK}/pretrained\n"
             "!pip -q install soundfile pyyaml huggingface_hub onnx onnxruntime kaldi-native-fbank pyarrow"),
    ]
    for rel in EMBED:
        out.append(code(f"%%writefile {WORK}/{rel}\n" + (ROOT / rel).read_text(encoding="utf-8")))
    out += [
        md("## 3. 3D-Speaker và checkpoint pretrained"),
        code(f"""
%cd {{WORK}}
![ -d 3D-Speaker/.git ] || (git init -q 3D-Speaker && cd 3D-Speaker && git remote add origin https://github.com/modelscope/3D-Speaker.git && git fetch -q --depth 1 origin {SPEAKERLAB_COMMIT} && git checkout -q FETCH_HEAD)
![ -s pretrained/campplus_cn_common.bin ] || wget -q -O pretrained/campplus_cn_common.bin "{PRETRAINED_URL}"
!echo "{PRETRAINED_MD5}  pretrained/campplus_cn_common.bin" | md5sum -c -
"""),
        md("## 4. Dữ liệu"),
        code("""
import os
%cd {WORK}
if not os.path.isdir("data/raw"):
    if DATA_SOURCE == "hf":
        from huggingface_hub import hf_hub_download
        tar = hf_hub_download(HF_DATA_REPO, "vi_spk_data_flac.tar", repo_type="dataset", local_dir="/content/dl")
        !mkdir -p data && tar -xf "{tar}" -C data && rm -f "{tar}"
    else:
        !mkdir -p data && unzip -q "{DRIVE_ZIP}" -d data   # chép ra đĩa của Colab: đọc nhanh hơn đọc thẳng từ Drive
!ls data/raw | wc -l && find data/raw -name '*.wav' -o -name '*.flac' | wc -l
!python scripts/prepare_data.py --raw-dir data/raw --out-dir data --val-spk {VAL_SPK} --test-spk {TEST_SPK}
!python scripts/make_trials.py --data-dir data/val
!python scripts/make_trials.py --data-dir data/test
!python scripts/make_trials.py --data-dir data/test --target-per-spk 200 --out data/test/trials_big
"""),
        md("## 5. Mốc so sánh: checkpoint pretrained (chưa fine-tune)"),
        code("""
%cd {WORK}
!mkdir -p "{EXP_DIR}"
!python scripts/evaluate.py --data-dir data/test --checkpoint pretrained/campplus_cn_common.bin --scores "{EXP_DIR}/scores_test_pretrained.txt"
"""),
        md("## 6. Fine-tune\nChạy lại ô này sau khi Colab ngắt: tự chạy tiếp từ `last.pt` trong `EXP_DIR` "
           "(thêm `--no-resume` để train lại từ đầu)."),
        code("""
%cd {WORK}
!python scripts/train.py --config conf/finetune.yaml --set exp_dir="{EXP_DIR}" --set optim.epochs={EPOCHS} --set data.batch_size={BATCH} --set data.num_workers={max(2, os.cpu_count() - 2)}
"""),
        md("## 7. Đánh giá trên test nội bộ\nSo sánh pretrained, checkpoint tốt nhất trên val (`best.pt`) và epoch cuối (`last.pt`)."),
        code("""
%cd {WORK}
CKPTS = {"pretrained": "pretrained/campplus_cn_common.bin", "best": f"{EXP_DIR}/best.pt", "last": f"{EXP_DIR}/last.pt"}
for name, ck in CKPTS.items():
    !python scripts/bench/bench_eval.py --name test --wav-scp data/test/wav.scp --trials data/test/trials_big --ckpt "{ck}"
"""),
        md("## 8. Benchmark công khai\n"
           "- **VIVOS** (Zenodo, CC BY-NC-SA 4.0): 65 speaker, `vivos_all` và `vivos_hard` (nontarget cùng giới tính).\n"
           "- **Vietnam-Celeb** split `test` (HF `hustep-lab/Vietnam-Celeb`, gated: bấm *Agree* trên trang dataset): "
           "giao thức tự định nghĩa all-pairs và balanced (trial list chính thức E/H không còn tải được)."),
        code(f"""
%cd {{WORK}}
![ -d /content/bench/vivos ] || (mkdir -p /content/bench && cd /content/bench && wget -q -O vivos.tar.gz "{VIVOS_URL}" && tar -xzf vivos.tar.gz && rm vivos.tar.gz)
!python scripts/bench/make_vivos_bench.py /content/bench/vivos /content/bench/vivos_kaldi
for name, ck in CKPTS.items():
    for t in ["vivos_all", "vivos_hard"]:
        !python scripts/bench/bench_eval.py --name {{t}} --wav-scp /content/bench/vivos_kaldi/wav.scp --trials /content/bench/vivos_kaldi/{{t}}.trials --ckpt "{{ck}}"
"""),
        code("""
%cd {WORK}
from huggingface_hub import snapshot_download
pq = snapshot_download("hustep-lab/Vietnam-Celeb", repo_type="dataset", allow_patterns=["data/test-*"], local_dir="/content/bench/vnceleb_hf")
!python scripts/bench/vnceleb_eval.py prep --pq-dir "{pq}/data" --out /content/bench/vnceleb
for name, ck in CKPTS.items():
    !python scripts/bench/vnceleb_eval.py eval --out /content/bench/vnceleb --ckpt "{ck}" --max-seconds 60
"""),
        md("## 9. Xuất ONNX và push lên Hugging Face\n"
           "Chỉ chạy khi `PUSH_TO_HF = True` và kết quả ở mục 7–8 tốt hơn bản đang có trên `HF_MODEL_REPO`. "
           "Ghi đè `campplus_vi.bin` và `campplus_vi.onnx`; model card (README.md) giữ nguyên, cập nhật số liệu bằng tay."),
        code("""
%cd {WORK}
import torch
from huggingface_hub import HfApi
PUSH_CKPT = f"{EXP_DIR}/last.pt"   # hoặc best.pt
os.makedirs("/content/hf_model", exist_ok=True)
torch.save(torch.load(PUSH_CKPT, map_location="cpu", weights_only=True)["model"], "/content/hf_model/campplus_vi.bin")
!python scripts/bench/export_onnx.py /content/hf_model/campplus_vi.bin /content/hf_model/campplus_vi.onnx
if PUSH_TO_HF:
    HfApi().upload_folder(folder_path="/content/hf_model", repo_id=HF_MODEL_REPO, repo_type="model",
                          commit_message=f"Cập nhật checkpoint từ Colab ({os.path.basename(PUSH_CKPT)})")
    print("đã push lên", HF_MODEL_REPO)
"""),
        md("Ví dụ: embedding 192 chiều bằng bản ONNX vừa xuất (không cần PyTorch) và cosine giữa hai câu test."),
        code("""
import sys
sys.path.insert(0, f"{WORK}/scripts/bench")
from infer_onnx import Embedder
emb = Embedder("/content/hf_model/campplus_vi.onnx")
wav_scp = dict(l.split(maxsplit=1) for l in open(f"{WORK}/data/test/wav.scp").read().splitlines())
a, b = list(wav_scp)[:2]
print(a, b, "cosine =", float(emb(wav_scp[a]) @ emb(wav_scp[b])))
"""),
    ]
    return out


def main() -> None:
    nb = {"cells": cells(), "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "L4"},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                         "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    path = ROOT / "notebooks" / "colab_finetune.ipynb"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{path.relative_to(ROOT)}: {len(nb['cells'])} ô")


if __name__ == "__main__":
    main()
