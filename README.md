# campplus-vi-spk

Fine-tune CAM++ để trích **speaker embedding tiếng Việt**, dùng cho tách giọng (diarization), nhận diện và xác minh người nói. Dữ liệu dự kiến khoảng 1000 speaker.

## Cấu trúc

```
campplus-vi-spk/
├── conf/finetune.yaml      # cấu hình fine-tune cho scripts/train.py
├── notebooks/colab_finetune.ipynb  # notebook Colab chạy trọn quy trình (sinh bởi build_colab_notebook.py)
├── data/                   # KHÔNG commit: audio và danh sách
│   ├── raw/<spk_id>/*.wav  # audio gốc, mỗi speaker một thư mục
│   ├── train/ val/ test/   # wav.scp, utt2spk, spk2utt (+ trials ở test, val)
├── pretrained/             # KHÔNG commit: checkpoint CAM++ gốc
├── exp/                    # KHÔNG commit: checkpoint, log, điểm
└── scripts/
    ├── resample.sh         # đưa audio về wav 16 kHz mono (cần ffmpeg)
    ├── prepare_data.py     # tạo wav.scp/utt2spk/spk2utt, chia theo speaker
    ├── make_trials.py      # sinh cặp target/nontarget
    ├── compute_eer.py      # EER và minDCF từ file điểm
    ├── import_segments.py  # gom các đoạn đã cắt theo lượt nói thành data/raw/<spk_id>/
    ├── common.py           # fbank, đọc danh sách, nạp CAM++ (3D-Speaker)
    ├── train.py            # fine-tune CAM++ (AAM-softmax), EER val mỗi epoch, chạy tiếp từ last.pt
    ├── evaluate.py         # embedding + cosine cho trials, in EER/minDCF
    └── build_colab_notebook.py  # sinh notebooks/colab_finetune.ipynb từ code của repo
```

## Quy trình

```bash
pip install -r requirements.txt

# 1. Chuẩn hóa audio
scripts/resample.sh /path/to/audio_goc data/raw

# 2. Chia tập theo speaker (speaker val/test không có trong train)
python scripts/prepare_data.py --raw-dir data/raw --out-dir data --val-spk 50 --test-spk 100

# 3. Sinh trials để đánh giá
python scripts/make_trials.py --data-dir data/val
python scripts/make_trials.py --data-dir data/test

# 4. Định nghĩa CAM++ (3D-Speaker) và checkpoint pretrained iic/speech_campplus_sv_zh-cn_16k-common
git clone https://github.com/modelscope/3D-Speaker.git
wget -O pretrained/campplus_cn_common.bin https://modelscope.cn/models/iic/speech_campplus_sv_zh-cn_16k-common/resolve/master/campplus_cn_common.bin

# 5. Mốc so sánh, fine-tune (AAM-softmax, chạy tiếp được từ last.pt), đánh giá
python scripts/evaluate.py --data-dir data/test --checkpoint pretrained/campplus_cn_common.bin
python scripts/train.py --config conf/finetune.yaml
python scripts/evaluate.py --data-dir data/test --checkpoint exp/campplus_vi_ft/best.pt
```

So sánh EER của checkpoint pretrained (chưa fine-tune) với bản fine-tune trên cùng `data/test/trials` để biết fine-tune có giúp hay không.

## Chạy trên Colab

`notebooks/colab_finetune.ipynb` chạy trọn quy trình trên GPU T4: gắn Drive, giải nén `campplus_vi_spk_data.zip`
(`raw/` + `spk_map.tsv`, tạo bằng `scripts/import_segments.py`), chia tập, đánh giá pretrained, fine-tune với checkpoint
lưu thẳng lên Drive, đánh giá lại. Notebook nhúng code của repo (repo private nên không clone); sửa code trong `scripts/`
hoặc `conf/` rồi chạy `python scripts/build_colab_notebook.py` để sinh lại.

## Lưu ý

- Đặt `spk_id` cố định độ dài, không dùng tên thật (`spk0001` … `spk1000`).
- Tên file audio không có khoảng trắng.
- Dữ liệu giọng nói là dữ liệu cá nhân: không commit `data/`, giữ repo private.
