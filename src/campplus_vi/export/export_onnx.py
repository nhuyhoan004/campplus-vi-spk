"""Xuất CAM++ (campplus_vi.bin, best.pt, last.pt) sang ONNX: vào fbank (B, T, 80) -> ra embedding (B, 192),
T và B động; kiểm tra sai số so với PyTorch.

    python -m campplus_vi.export.export_onnx exp/campplus_vi_ft/best_campplus.bin exp/campplus_vi.onnx
"""
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch

from campplus_vi.core.model import build_campplus


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    model = build_campplus(None, src).eval()
    dummy = torch.randn(1, 200, 80)
    torch.onnx.export(model, (dummy,), dst, input_names=["feats"], output_names=["embedding"],
                      dynamic_axes={"feats": {0: "batch", 1: "frames"}, "embedding": {0: "batch"}},
                      opset_version=17, dynamo=False)
    m = onnx.load(dst)
    onnx.checker.check_model(m)
    m.metadata_props.extend([onnx.StringStringEntryProto(key=k, value=v) for k, v in {
        "model": "CAM++ (3D-Speaker) fine-tune tiếng Việt", "sample_rate": "16000",
        "features": "kaldi fbank 80 bins, 25ms/10ms, dither 0, trừ trung bình theo câu",
        "embedding_size": "192"}.items()])
    onnx.save(m, dst)

    sess = ort.InferenceSession(dst, providers=["CPUExecutionProvider"])
    worst = 0.0
    for b, t in [(1, 98), (1, 300), (2, 517), (4, 1500), (1, 3000)]:
        x = torch.randn(b, t, 80)
        with torch.no_grad():
            ref = model(x).numpy()
        out = sess.run(None, {"feats": x.numpy()})[0]
        cos = (ref * out).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(out, axis=1))
        diff = np.abs(ref - out).max()
        worst = max(worst, diff)
        print(f"B={b} T={t}: max|diff|={diff:.2e}, cosine min={cos.min():.7f}")
    print("worst", worst)


if __name__ == "__main__":
    main()
