#!/usr/bin/env python3
"""Sinh notebooks/colab_finetune.ipynb: notebook Colab chạy trọn quy trình, nhúng code của repo bằng %%writefile.

Repo private nên notebook không clone repo; sửa code trong scripts/ hoặc conf/ rồi chạy lại script này.

    python scripts/build_colab_notebook.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORK = "/content/campplus-vi-spk"
EMBED = ["conf/finetune.yaml", "scripts/common.py", "scripts/compute_eer.py", "scripts/prepare_data.py",
         "scripts/make_trials.py", "scripts/train.py", "scripts/evaluate.py"]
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

Chạy lần lượt từ trên xuống (Runtime → Change runtime type → **T4 GPU**):

1. **Cấu hình**: đường dẫn file zip dữ liệu trên Drive và thư mục lưu checkpoint.
2. **Code**: các ô `%%writefile` ghi code của repo `campplus-vi-spk` ra `/content/campplus-vi-spk`.
3. **Chuẩn bị**: 3D-Speaker (định nghĩa CAM++), checkpoint pretrained `iic/speech_campplus_sv_zh-cn_16k-common`.
4. **Dữ liệu**: giải nén `campplus_vi_spk_data.zip` (`raw/<spk_id>/*.wav` + `spk_map.tsv`), chia train/val/test theo speaker, sinh trials.
5. **Mốc so sánh**: EER của checkpoint pretrained trên test.
6. **Train**: checkpoint lưu thẳng lên Drive mỗi epoch; Colab ngắt thì chạy lại từ đầu notebook, ô train tự chạy tiếp từ `last.pt`.
7. **Đánh giá** checkpoint tốt nhất trên test, và ví dụ trích embedding cho một file.

Dữ liệu giọng nói là dữ liệu cá nhân: giữ file zip và thư mục kết quả ở Drive riêng, không chia sẻ công khai.

*Notebook này được sinh bởi `scripts/build_colab_notebook.py`, đừng sửa code trực tiếp ở đây.*
"""),
        md("## 1. Cấu hình"),
        code(f"""
DRIVE_ZIP = "/content/drive/MyDrive/campplus_vi_spk_data.zip"  # file zip dữ liệu trên Drive
EXP_DIR   = "/content/drive/MyDrive/campplus_vi_exp"            # checkpoint + log (trên Drive để không mất khi ngắt)
WORK      = "{WORK}"
VAL_SPK, TEST_SPK = 25, 50   # số speaker cho val / test (không xuất hiện trong train)
EPOCHS    = 20
BATCH     = 128
"""),
        code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
from google.colab import drive
drive.mount("/content/drive")
"""),
        md("## 2. Code của repo"),
        code(f"!mkdir -p {WORK}/scripts {WORK}/conf {WORK}/pretrained"),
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
    !mkdir -p data && unzip -q "{DRIVE_ZIP}" -d data   # chép ra đĩa của Colab: đọc nhanh hơn đọc thẳng từ Drive
!ls data/raw | wc -l && find data/raw -name '*.wav' | wc -l
!python scripts/prepare_data.py --raw-dir data/raw --out-dir data --val-spk {VAL_SPK} --test-spk {TEST_SPK}
!python scripts/make_trials.py --data-dir data/val
!python scripts/make_trials.py --data-dir data/test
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
!python scripts/train.py --config conf/finetune.yaml --set exp_dir="{EXP_DIR}" --set optim.epochs={EPOCHS} --set data.batch_size={BATCH}
"""),
        md("## 7. Đánh giá checkpoint tốt nhất trên test"),
        code("""
%cd {WORK}
!python scripts/evaluate.py --data-dir data/test --checkpoint "{EXP_DIR}/best.pt" --scores "{EXP_DIR}/scores_test_finetuned.txt"
"""),
        md("Ví dụ: embedding 192 chiều cho một file wav (16 kHz mono) và cosine giữa hai file."),
        code("""
import sys, torch
sys.path.insert(0, f"{WORK}/scripts")
from common import build_campplus, embed_utts
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = build_campplus(f"{WORK}/3D-Speaker", f"{EXP_DIR}/best_campplus.bin").to(device)
wav_scp = dict(l.split(maxsplit=1) for l in open(f"{WORK}/data/test/wav.scp").read().splitlines())
a, b = list(wav_scp)[:2]
emb = embed_utts(model, wav_scp, [a, b], device)
print(a, b, "cosine =", float(emb[a] @ emb[b]))
"""),
    ]
    return out


def main() -> None:
    nb = {"cells": cells(), "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                         "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    path = ROOT / "notebooks" / "colab_finetune.ipynb"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{path.relative_to(ROOT)}: {len(nb['cells'])} ô")


if __name__ == "__main__":
    main()
