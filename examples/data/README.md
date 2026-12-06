# Ví dụ dữ liệu

Hai speaker giả, mỗi speaker hai câu, để xem đúng định dạng dữ liệu mà pipeline cần.
Audio ở đây **không phải giọng người**: là tín hiệu giả lập sinh bởi `python -m campplus_vi.data.toy`
(dữ liệu thật là giọng nói cá nhân nên không đưa lên repo).

```
examples/data/
├── raw/                      # đầu vào của campplus_vi.data.prepare: mỗi speaker một thư mục
│   ├── spk9001/spk9001_000.wav, spk9001_001.wav
│   └── spk9002/spk9002_000.wav, spk9002_001.wav
├── spk_map.tsv               # thông tin từng speaker (dùng cho thống kê, campplus_vi.data.describe)
└── lists/                    # danh sách kiểu Kaldi mà prepare/trials sinh ra cho mỗi split
    ├── wav.scp               # <utt_id> <đường dẫn audio>
    ├── utt2spk               # <utt_id> <spk_id>
    ├── spk2utt               # <spk_id> <utt_id> <utt_id> ...
    └── trials                # <utt_enroll> <utt_test> <target|nontarget>
```

Yêu cầu với audio: WAV hoặc FLAC, **16 kHz mono**, mỗi file là một lượt nói của đúng một người, dài ít nhất 1 s,
không chồng lời. Mã speaker dài cố định, không dùng tên thật (`spk0001` … `spk1000`); tên file không có khoảng trắng.
Audio khác định dạng thì chuyển trước bằng `bash scripts/resample.sh <nguồn> <đích>` (cần ffmpeg).

`spk_map.tsv` có các cột: `spk_id`, `voice` (định danh giọng gốc), `gender` (`female`/`male`),
`region` (`North`/`Central`/`South`), `province`, `n_utts`, `minutes`, `voice_source` (nguồn của giọng).

Thử chấm điểm hai cặp cùng người và hai cặp khác người bằng checkpoint pretrained (chạy từ thư mục gốc repo):

```bash
python -m campplus_vi.evaluation.evaluate --data-dir examples/data/lists --checkpoint pretrained/campplus_cn_common.bin
```

Dữ liệu thật đặt theo đúng cấu trúc `raw/` ở trên, trong `data/raw/` (không commit), rồi chạy
`bash scripts/finetune.sh` hoặc `python -m campplus_vi.pipeline`.
