#!/usr/bin/env python3
"""Generate notebooks/usage_hf.ipynb: a Colab tutorial on *using* the Vietnamese CAM++ model (no fine-tuning).

Runs on CPU with the ONNX model from Hugging Face. Sample audio: the public VIVOS test split
(parquet conversion on the Hub), so the notebook works without uploading anything.

    python -m campplus_vi.notebooks.build_usage
"""
from __future__ import annotations

import json
from pathlib import Path

from campplus_vi.core.paths import ROOT
from campplus_vi.notebooks.build_demo import code, md

HF_MODEL_REPO = "nhuyhoan2004/campplus-vi-spk"
NB_NAME = "usage_hf.ipynb"
COLAB_URL = f"https://colab.research.google.com/#fileId=https://huggingface.co/{HF_MODEL_REPO}/blob/main/{NB_NAME}"

CELLS = [
    md(f"""
# How to use the Vietnamese CAM++ speaker embedding model

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB_URL})
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-FFD21E)](https://huggingface.co/{HF_MODEL_REPO})

[{HF_MODEL_REPO}](https://huggingface.co/{HF_MODEL_REPO}) turns a 16 kHz mono utterance into a **192-dim speaker embedding**.
Two embeddings from the same person have a high cosine similarity. This notebook shows the common uses — no training,
CPU only (the ONNX model runs with `onnxruntime`, no PyTorch needed):

1. Setup: load the model, extract embeddings
2. Sample data: a few speakers from the public VIVOS test set
3. **Speaker verification**: is this the same person? How to choose a threshold
4. **Speaker identification**: who is speaking, among enrolled speakers
5. **Clustering**: group recordings by speaker when the speakers are unknown
6. **Mini diarization**: who spoke when, in one long recording
7. Your own audio
8. Tips: speed, saving embeddings, PyTorch

Run the cells in order (**Runtime → Run all** works; the upload cell in section 7 waits for your files).
"""),
    md("## 1. Setup"),
    code(f"""
!pip -q install onnxruntime kaldi-native-fbank
from huggingface_hub import hf_hub_download
MODEL = hf_hub_download("{HF_MODEL_REPO}", "campplus_vi.onnx")
print("model:", MODEL)
"""),
    md("""
The model expects **80-bin Kaldi fbank** features (25 ms window, 10 ms shift, dither 0) with **per-utterance mean
normalization** — exactly as in training. `embed()` below does all of it: waveform in, L2-normalized embedding out,
so the dot product of two embeddings is their cosine similarity.
"""),
    code("""
import io

import kaldi_native_fbank as knf
import librosa
import numpy as np
import onnxruntime as ort
import pandas as pd
import soundfile as sf
from IPython.display import Audio, display

SR = 16000
sess = ort.InferenceSession(MODEL, providers=["CPUExecutionProvider"])


def load_audio(src) -> np.ndarray:
    \"\"\"Path or raw bytes (wav, flac, mp3, m4a...) -> float32 mono waveform at 16 kHz.\"\"\"
    if isinstance(src, (bytes, bytearray)):
        wav, sr = sf.read(io.BytesIO(src), dtype="float32", always_2d=True)
        wav = wav.mean(1)
        return librosa.resample(wav, orig_sr=sr, target_sr=SR) if sr != SR else wav
    return librosa.load(src, sr=SR, mono=True)[0]


def fbank(wav: np.ndarray) -> np.ndarray:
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


def embed(wav: np.ndarray) -> np.ndarray:
    \"\"\"Waveform (16 kHz) -> L2-normalized 192-dim embedding.\"\"\"
    e = sess.run(["embedding"], {"feats": fbank(wav)[None]})[0][0]
    return e / np.linalg.norm(e)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(a @ b)
"""),
    md("""
## 2. Sample data: VIVOS

[VIVOS](https://huggingface.co/datasets/AILAB-VNUHCM/vivos) (AILAB, VNU-HCM University of Science, CC BY-NC-SA 4.0)
is a public Vietnamese read-speech corpus. Its test split (19 speakers, 760 utterances, ~85 MB) is downloaded below;
we keep 8 speakers × 12 utterances. The model never saw VIVOS during training.
"""),
    code("""
import pyarrow.parquet as pq

pq_path = hf_hub_download("AILAB-VNUHCM/vivos", "default/test/0000.parquet", repo_type="dataset",
                          revision="refs/convert/parquet")
table = pq.read_table(pq_path, columns=["speaker_id", "audio"]).to_pylist()

N_SPK, N_UTT = 8, 12
speakers = sorted({r["speaker_id"] for r in table})[:N_SPK]
samples = []                                   # (speaker, utt_id, waveform)
for spk in speakers:
    rows = sorted((r for r in table if r["speaker_id"] == spk), key=lambda r: r["audio"]["path"])[:N_UTT]
    samples += [(spk, r["audio"]["path"].removesuffix(".wav"), load_audio(r["audio"]["bytes"])) for r in rows]
del table

labels = np.array([s for s, _, _ in samples])
durs = np.array([len(w) / SR for _, _, w in samples])
print(f"{len(samples)} utterances, {len(speakers)} speakers, {durs.sum() / 60:.1f} min, "
      f"mean {durs.mean():.1f} s per utterance")
display(Audio(samples[0][2], rate=SR))
"""),
    code("""
import time

t0 = time.time()
E = np.stack([embed(w) for _, _, w in samples])          # (n_utts, 192)
dt = time.time() - t0
print(f"embeddings: {E.shape}, {dt:.1f} s for {durs.sum():.0f} s of audio (real-time factor {dt / durs.sum():.3f})")
"""),
    md("""
## 3. Speaker verification

Verification answers *"are these two recordings the same person?"*: compute the cosine score and compare it with a
threshold.
"""),
    code("""
a, b, c = samples[0], samples[1], samples[N_UTT]           # a, b: same speaker; c: another speaker
print(f"{a[1]} vs {b[1]} (same speaker):      {cosine(E[0], E[1]):.3f}")
print(f"{a[1]} vs {c[1]} (different speaker): {cosine(E[0], E[N_UTT]):.3f}")
"""),
    md("""
**Choosing a threshold.** There is no universal threshold: it depends on audio quality, length and channel.
Calibrate it on labelled pairs from the *same kind of audio* you will process. Below: all pairs of the sample set,
the score distributions, the **EER** (where false accepts = false rejects) and the threshold at that point.
Pick a higher threshold if false accepts are costly, a lower one if false rejects are.
"""),
    code("""
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

iu = np.triu_indices(len(E), k=1)
scores = (E @ E.T)[iu]
same = (labels[:, None] == labels[None, :])[iu]

fpr, tpr, thr = roc_curve(same, scores)
i = np.nanargmin(np.abs((1 - tpr) - fpr))
EER, THRESHOLD = (fpr[i] + 1 - tpr[i]) / 2, float(thr[i])
print(f"{same.sum()} same-speaker pairs, {(~same).sum()} different-speaker pairs")
print(f"EER = {EER * 100:.2f}%  at threshold {THRESHOLD:.3f}")

plt.figure(figsize=(7, 3))
plt.hist(scores[~same], bins=60, alpha=.6, density=True, label="different speakers")
plt.hist(scores[same], bins=60, alpha=.6, density=True, label="same speaker")
plt.axvline(THRESHOLD, color="k", ls="--", label=f"EER threshold {THRESHOLD:.2f}")
plt.xlabel("cosine score"); plt.legend(); plt.tight_layout(); plt.show()
"""),
    code("""
def verify(wav_a: np.ndarray, wav_b: np.ndarray, threshold: float = THRESHOLD) -> tuple[bool, float]:
    s = cosine(embed(wav_a), embed(wav_b))
    return s >= threshold, s


print(verify(samples[2][2], samples[3][2]))            # same speaker
print(verify(samples[2][2], samples[2 * N_UTT][2]))    # different speakers
"""),
    md("""
## 4. Speaker identification

Identification answers *"which of my known speakers is this?"*. **Enroll** each speaker by averaging the embeddings
of a few recordings, then give a new recording the label of the most similar enrolled speaker. Adding a threshold
lets you answer *"unknown"* for people who were never enrolled.
"""),
    code("""
N_ENROLL = 3
enroll, test_idx = {}, []
for spk in speakers:
    idx = np.where(labels == spk)[0]
    v = E[idx[:N_ENROLL]].mean(0)
    enroll[spk] = v / np.linalg.norm(v)                    # re-normalize the average
    test_idx += list(idx[N_ENROLL:])

names = list(enroll)
M = np.stack([enroll[s] for s in names])                    # (n_speakers, 192)


def identify(emb: np.ndarray, threshold: float = THRESHOLD) -> tuple[str, float]:
    sims = M @ emb
    k = int(sims.argmax())
    return (names[k] if sims[k] >= threshold else "unknown"), float(sims[k])


pred = [identify(E[i])[0] for i in test_idx]
acc = np.mean([p == labels[i] for p, i in zip(pred, test_idx)])
print(f"enrolled {len(names)} speakers with {N_ENROLL} utterances each; "
      f"top-1 accuracy on {len(test_idx)} other utterances: {acc * 100:.1f}%")
pd.crosstab(pd.Series(labels[test_idx], name="true"), pd.Series(pred, name="predicted"))
"""),
    md("""
## 5. Clustering: group recordings by unknown speakers

When nobody is enrolled, cluster the embeddings. Agglomerative clustering with cosine distance and a distance
threshold (1 − the verification threshold) finds the number of speakers by itself; pass `n_clusters=k` instead if
you know it. The adjusted Rand index (ARI) compares the clusters with the true speakers (1.0 = perfect).
"""),
    code("""
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score


def cluster(embs: np.ndarray, threshold: float = THRESHOLD, n_clusters: int | None = None) -> np.ndarray:
    algo = AgglomerativeClustering(n_clusters=n_clusters, metric="cosine", linkage="average",
                                   distance_threshold=None if n_clusters else 1 - threshold)
    return algo.fit_predict(embs)


found = cluster(E)
print(f"true speakers: {len(speakers)}, clusters found: {len(set(found))}, "
      f"ARI = {adjusted_rand_score(labels, found):.3f}")
pd.crosstab(pd.Series(labels, name="true speaker"), pd.Series(found, name="cluster"))
"""),
    md("""
## 6. Mini diarization: who spoke when

Diarization splits one long recording by speaker. A minimal pipeline with this model:

1. **voice activity detection** (here a simple energy-based one) finds the speech regions,
2. long regions are cut into ~1.5 s chunks, so a speaker change without a pause is still caught,
3. each chunk is embedded and the chunks are clustered with the verification threshold,
4. tiny clusters (< 10% of the speech, usually noise or a chunk spanning two speakers) are merged into the closest
   real speaker, and consecutive chunks with the same label become one segment.

Below we build a ~1-minute "conversation" by concatenating turns of 3 VIVOS speakers, so we know the reference.
Production systems use a neural VAD, handle overlapping speech and refine the boundaries
(e.g. [3D-Speaker](https://github.com/modelscope/3D-Speaker) or pyannote with this model as the embedding extractor).
"""),
    code("""
rng = np.random.default_rng(0)
conv_spk = speakers[:3]
turns = [(s, librosa.effects.trim(samples[int(np.where(labels == s)[0][k])][2], top_db=30)[0])  # cut edge silence
         for k in range(4) for s in conv_spk]
order = rng.permutation(len(turns))
gap = np.zeros(int(0.3 * SR), dtype=np.float32)

pieces, ref = [], []                                       # ref: (start_s, end_s, speaker)
t = 0.0
for j in order:
    spk, w = turns[j]
    pieces += [w, gap]
    ref.append((t, t + len(w) / SR, spk))
    t += (len(w) + len(gap)) / SR
conv = np.concatenate(pieces)
print(f"conversation: {len(conv) / SR:.1f} s, {len(ref)} turns, speakers {conv_spk}")
display(Audio(conv, rate=SR))
"""),
    code("""
def speech_regions(wav: np.ndarray, top_db: float = 35, min_gap: float = 0.2, min_len: float = 0.3):
    # energy VAD: (start_s, end_s) of regions within top_db of the loudest frame
    out = []
    for s, e in librosa.effects.split(wav, top_db=top_db, frame_length=400, hop_length=160) / SR:
        if out and s - out[-1][1] < min_gap:              # bridge short pauses
            out[-1][1] = e
        else:
            out.append([s, e])
    return [(s, e) for s, e in out if e - s >= min_len]


def diarize(wav: np.ndarray, threshold: float = THRESHOLD, chunk: float = 1.5, min_share: float = 0.1,
            n_speakers: int | None = None):
    pieces = []
    for s, e in speech_regions(wav):
        b = np.linspace(s, e, max(1, round((e - s) / chunk)) + 1)
        pieces += list(zip(b[:-1], b[1:]))
    embs = np.stack([embed(wav[int(s * SR): int(e * SR)]) for s, e in pieces])
    dur = np.array([e - s for s, e in pieces])
    lab = cluster(embs, threshold, n_speakers)

    share = np.array([dur[lab == k].sum() for k in range(lab.max() + 1)]) / dur.sum()
    big = np.where(share >= min_share)[0]
    cent = np.stack([embs[lab == k].mean(0) for k in big])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    lab = np.where(np.isin(lab, big), lab, big[(embs @ cent.T).argmax(1)])

    segs = []
    for (s, e), l in zip(pieces, lab):
        if segs and segs[-1][2] == l and s - segs[-1][1] < 0.5:
            segs[-1][1] = e
        else:
            segs.append([s, e, l])
    return [tuple(x) for x in segs]


hyp = diarize(conv)
print(f"speakers found: {len({l for *_, l in hyp})}, segments: {len(hyp)}")
for s, e, l in hyp:
    print(f"{s:6.2f} - {e:6.2f} s   speaker {l}")
"""),
    code("""
from scipy.optimize import linear_sum_assignment


def frame_labels(segs, n, names):
    out = np.full(n, -1)
    for s, e, l in segs:
        out[int(s * 100): int(e * 100)] = names.index(l)
    return out


n = int(len(conv) / SR * 100)                              # 10 ms frames
r = frame_labels(ref, n, conv_spk)
hyp_names = sorted({l for *_, l in hyp})
h = frame_labels(hyp, n, hyp_names)
speech = r >= 0
C = np.zeros((len(conv_spk), len(hyp_names)))
for i in range(len(conv_spk)):
    for j in range(len(hyp_names)):
        C[i, j] = np.sum((r == i) & (h == j))
ri, ci = linear_sum_assignment(-C)                         # best speaker <-> cluster mapping
print(f"reference speech attributed to the right speaker: {C[ri, ci].sum() / speech.sum() * 100:.1f}% "
      "(the rest is mostly short pauses inside turns that the VAD treats as silence)")

fig, ax = plt.subplots(figsize=(10, 2))
cols = plt.cm.tab10.colors
for s, e, l in ref:
    ax.barh(1, e - s, left=s, color=cols[conv_spk.index(l)])
m = dict(zip(ci, ri))
for s, e, l in hyp:
    j = hyp_names.index(l)
    ax.barh(0, e - s, left=s, color=cols[m[j]] if j in m else "grey")
ax.set_yticks([0, 1], ["predicted", "reference"]); ax.set_xlabel("time (s)"); plt.tight_layout(); plt.show()
"""),
    md("""
## 7. Your own audio

Upload two or more files (wav, mp3, m4a, flac...; converted to 16 kHz mono). Use clips with **a single speaker**,
ideally 3 s or longer. The files stay in this Colab session.
"""),
    code("""
try:
    from google.colab import files
    uploaded = files.upload()
except ImportError:                                         # not on Colab: put file paths here
    uploaded = {}

if len(uploaded) >= 2:
    mine = {name: embed(load_audio(data)) for name, data in uploaded.items()}
    keys = list(mine)
    Em = np.stack([mine[k] for k in keys])
    display(pd.DataFrame(Em @ Em.T, index=keys, columns=keys).round(3))
    print(f"pairs above the threshold {THRESHOLD:.2f} are likely the same speaker "
          "(calibrate it on your own audio, see section 3)")
else:
    print("upload at least 2 files")
"""),
    md("""
## 8. Tips

- **Input**: 16 kHz mono. `load_audio` resamples anything else. Embeddings of very short clips (< 1 s) are unreliable;
  3–10 s works best.
- **Speed**: about 0.01 real-time factor on one CPU thread (10 s of audio in ~0.1 s). Embed one utterance per call:
  padding several utterances into one batch changes the mean normalization and the result.
- **Storage**: embeddings are small (192 floats); save them once and compare later.
- **PyTorch**: `campplus_vi.bin` in the model repo is the same model as a 3D-Speaker CAM++ state dict;
  see the [model card](https://huggingface.co/nhuyhoan2004/campplus-vi-spk#pytorch). The ONNX output matches it
  (max difference 8.5e-6).
- **Limits**: trained on 450 Vietnamese speakers without noise augmentation; accuracy drops on noisy, far-field audio,
  so calibrate thresholds on your own data.
"""),
    code("""
np.savez("embeddings.npz", embeddings=E, speakers=labels, utt_ids=np.array([u for _, u, _ in samples]))
z = np.load("embeddings.npz")
print({k: z[k].shape for k in z.files})
"""),
]


def main() -> None:
    nb = {"cells": CELLS, "metadata": {"colab": {"provenance": []},
                                        "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                        "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 0}
    path = ROOT / "notebooks" / NB_NAME
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{path.relative_to(ROOT)}: {len(nb['cells'])} cells")


if __name__ == "__main__":
    main()
