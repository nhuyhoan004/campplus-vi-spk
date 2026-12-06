"""CAM++ fine-tune cho speaker embedding tiếng Việt.

Các gói con, chia theo vai trò:
    core        dùng chung: audio + fbank, danh sách Kaldi, model CAM++, EER/minDCF, đường dẫn
    setup       tải 3D-Speaker và checkpoint pretrained
    data        lấy dữ liệu, sinh dữ liệu giả, chia train/val/test, trials, thống kê
    training    fine-tune (AAM-softmax)
    evaluation  embedding + chấm cosine, EER/minDCF từ file điểm
    benchmarks  VIVOS, Vietnam-Celeb, so sánh nhiều checkpoint
    export      xuất ONNX và suy luận ONNX không cần PyTorch
    hub         đóng gói dataset private lên Hugging Face
    notebooks   sinh notebook Colab / Kaggle / demo
    pipeline    chạy trọn quy trình bằng một lệnh
"""
__version__ = "0.2.0"

import sys as _sys

# Log và thông báo có tiếng Việt: trên Windows, stdout chuyển hướng (CI, pipe, file) mặc định là cp1252 và
# print sẽ lỗi. Chuyển sang UTF-8 khi stream cho phép.
for _s in (_sys.stdout, _sys.stderr):
    if hasattr(_s, "reconfigure") and (getattr(_s, "encoding", "") or "").lower().replace("-", "") != "utf8":
        try:
            _s.reconfigure(encoding="utf-8", errors="replace")
        except (ValueError, OSError):
            pass
