# campplus-vi-spk

Fine-tune CAM++ để trích **speaker embedding tiếng Việt**, dùng cho tách giọng (diarization), nhận diện và xác minh người nói. Dữ liệu dự kiến khoảng 1000 speaker.

## Cấu trúc

```
campplus-vi-spk/
├── conf/finetune.yaml      # mẫu cấu hình fine-tune (chỉnh khóa cho khớp trainer)
├── data/                   # KHÔNG commit: audio và danh sách
│   ├── raw/<spk_id>/*.wav  # audio gốc, mỗi speaker một thư mục
│   ├── train/ val/ test/   # wav.scp, utt2spk, spk2utt (+ trials ở test, val)
├── pretrained/             # KHÔNG commit: checkpoint CAM++ gốc
├── exp/                    # KHÔNG commit: checkpoint, log, điểm
└── scripts/
    ├── resample.sh         # đưa audio về wav 16 kHz mono (cần ffmpeg)
    ├── prepare_data.py     # tạo wav.scp/utt2spk/spk2utt, chia theo speaker
    ├── make_trials.py      # sinh cặp target/nontarget
    └── compute_eer.py      # EER và minDCF từ file điểm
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

# 4. Tải checkpoint CAM++ pretrained vào pretrained/, fine-tune theo conf/finetune.yaml
#    (num_classes = số dòng của data/train/spk2utt)

# 5. Trích embedding, tính cosine cho từng cặp trong trials, rồi
python scripts/compute_eer.py --scores exp/campplus_vi_ft/scores.txt --trials data/test/trials
```

So sánh EER của checkpoint pretrained (chưa fine-tune) với bản fine-tune trên cùng `data/test/trials` để biết fine-tune có giúp hay không.

## Lưu ý

- Đặt `spk_id` cố định độ dài, không dùng tên thật (`spk0001` … `spk1000`).
- Tên file audio không có khoảng trắng.
- Dữ liệu giọng nói là dữ liệu cá nhân: không commit `data/`, giữ repo private.
