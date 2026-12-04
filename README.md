# campplus-vi-spk

Fine-tune CAM++ để trích **speaker embedding tiếng Việt**, dùng cho tách giọng (diarization), nhận diện và xác minh người nói.

## Dữ liệu

**600 giọng** (274 nữ, 326 nam) thuộc **63 tỉnh thành**, gồm 55.629 đoạn với tổng thời lượng 57,8 giờ. Audio là WAV 16 kHz mono,
mỗi đoạn là một lượt nói của đúng một người, cắt ra từ các cuộc họp hội thoại mô phỏng. Bộ dữ liệu chỉ giữ đoạn dài từ 1 giây
trở lên và bỏ các đoạn bị chồng lời. Mỗi giọng có từ 6 đến 447 đoạn (trung vị 74), tức 0,2–35,6 phút (trung vị 4,5 phút).

| Miền | Giọng | Nữ | Nam | Tỉnh |
|---|---:|---:|---:|---:|
| Miền Bắc | 226 | 96 | 130 | 25 |
| Miền Trung | 203 | 108 | 95 | 19 |
| Miền Nam | 171 | 70 | 101 | 19 |
| **Tổng** | **600** | **274** | **326** | **63** |

Số giọng theo tỉnh:

- **Miền Bắc (226):** Cao Bằng 18, Hà Giang 15, Sơn La 13, Bắc Kạn 12, Hà Nội 12, Bắc Ninh 11, Lào Cai 11, Hải Dương 10,
  Hòa Bình 10, Thái Bình 10, Thái Nguyên 10, Hà Nam 9, Quảng Ninh 9, Hải Phòng 8, Hưng Yên 8, Lai Châu 8, Điện Biên 7,
  Lạng Sơn 7, Phú Thọ 7, Tuyên Quang 7, Yên Bái 6, Bắc Giang 5, Nam Định 5, Vĩnh Phúc 5, Ninh Bình 3.
- **Miền Trung (203):** Kon Tum 15, Bình Thuận 14, Đắk Lắk 14, Quảng Bình 14, Quảng Ngãi 14, Đà Nẵng 13, Đắk Nông 13,
  Phú Yên 12, Nghệ An 11, Ninh Thuận 11, Quảng Nam 11, Quảng Trị 11, Bình Định 9, Thanh Hóa 9, Thừa Thiên Huế 9,
  Lâm Đồng 8, Hà Tĩnh 7, Khánh Hòa 5, Gia Lai 3.
- **Miền Nam (171):** TP. Hồ Chí Minh 17, Long An 13, Bà Rịa – Vũng Tàu 11, Bình Phước 11, Kiên Giang 11, Sóc Trăng 11,
  Tiền Giang 11, Cà Mau 10, An Giang 9, Bình Dương 8, Hậu Giang 8, Trà Vinh 8, Bạc Liêu 7, Đồng Nai 7, Đồng Tháp 7,
  Vĩnh Long 7, Cần Thơ 6, Tây Ninh 6, Bến Tre 3.

Chia tập theo speaker (seed 1234): train 450 giọng / 42.411 đoạn, val 50 / 3.901, test 100 / 9.317. Trials gồm
1.000 + 1.000 cặp target/nontarget cho val và 1.990 + 1.990 cặp cho test. Các số trên được in lại bằng
`python scripts/describe_data.py`.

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
    ├── describe_data.py    # thống kê giọng theo miền, tỉnh, giới tính từ data/spk_map.tsv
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
