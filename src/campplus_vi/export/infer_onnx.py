#!/usr/bin/env python3
"""Trích embedding người nói và chấm cosine bằng CAM++ tiếng Việt (ONNX), không cần PyTorch.

    pip install onnxruntime kaldi-native-fbank soundfile numpy
    python infer_onnx.py a.wav b.wav            # in điểm cosine giữa hai file
    python infer_onnx.py a.wav --save a.npy     # lưu embedding 192 chiều
"""
import argparse

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort
import soundfile as sf

SR = 16000


def fbank(wav: np.ndarray) -> np.ndarray:
    """Fbank Kaldi 80 bin (25 ms / 10 ms, dither 0), trừ trung bình theo câu — giống hệt lúc train."""
    opts = knf.FbankOptions()
    opts.frame_opts.samp_freq = SR
    opts.frame_opts.dither = 0.0
    opts.mel_opts.num_bins = 80
    opts.energy_floor = 1.0
    fb = knf.OnlineFbank(opts)
    fb.accept_waveform(SR, wav.tolist())
    fb.input_finished()
    feat = np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)])
    return (feat - feat.mean(0, keepdims=True)).astype(np.float32)


class Embedder:
    def __init__(self, path: str = "campplus_vi.onnx"):
        self.sess = ort.InferenceSession(path, providers=ort.get_available_providers())

    def __call__(self, wav_path: str) -> np.ndarray:
        wav, sr = sf.read(wav_path, dtype="float32", always_2d=True)
        if sr != SR:
            raise ValueError(f"{wav_path}: {sr} Hz, cần {SR} Hz mono")
        e = self.sess.run(["embedding"], {"feats": fbank(wav[:, 0])[None]})[0][0]
        return e / np.linalg.norm(e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("wav", nargs="+")
    ap.add_argument("--model", default="campplus_vi.onnx")
    ap.add_argument("--save")
    args = ap.parse_args()
    emb = Embedder(args.model)
    es = [emb(w) for w in args.wav]
    if args.save:
        np.save(args.save, es[0])
    if len(es) == 2:
        print(f"cosine = {float(es[0] @ es[1]):.4f}")
