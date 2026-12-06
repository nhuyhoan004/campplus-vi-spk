# campplus-vi-spk

<p align="center">
  <a href="https://huggingface.co/nhuyhoan2004/campplus-vi-spk"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-FFD21E" alt="Hugging Face Model"></a>
  &nbsp;
  <a href="https://huggingface.co/nhuyhoan2004/campplus-vi-spk-onnx"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-ONNX-FFD21E" alt="Hugging Face ONNX"></a>
  &nbsp;
  <a href="https://colab.research.google.com/#fileId=https://huggingface.co/nhuyhoan2004/campplus-vi-spk/blob/main/demo_hf.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open demo in Colab"></a>
  &nbsp;
  <a href="https://colab.research.google.com/#fileId=https://huggingface.co/nhuyhoan2004/campplus-vi-spk/blob/main/usage_hf.ipynb"><img src="https://img.shields.io/badge/Colab-Usage%20tutorial-F9AB00?logo=googlecolab&logoColor=white" alt="Usage tutorial in Colab"></a>
  &nbsp;
  <img src="https://img.shields.io/badge/ONNX-opset%2017-005CED?logo=onnx" alt="ONNX">
  &nbsp;
  <img src="https://img.shields.io/badge/language-Vietnamese-red" alt="Vietnamese">
  &nbsp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="License: Apache-2.0"></a>
</p>

Fine-tuning [CAM++](https://arxiv.org/abs/2303.00332) ([3D-Speaker](https://github.com/modelscope/3D-Speaker)) to extract
**Vietnamese speaker embeddings** (192-dim) for speaker diarization, identification and verification.

| | Link |
|---|---|
| Model (PyTorch + ONNX, model card with benchmarks) | [nhuyhoan2004/campplus-vi-spk](https://huggingface.co/nhuyhoan2004/campplus-vi-spk) |
| ONNX-only model | [nhuyhoan2004/campplus-vi-spk-onnx](https://huggingface.co/nhuyhoan2004/campplus-vi-spk-onnx) |
| Demo: compare your own audio files, CPU only | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/#fileId=https://huggingface.co/nhuyhoan2004/campplus-vi-spk/blob/main/demo_hf.ipynb) — [`notebooks/demo_hf.ipynb`](notebooks/demo_hf.ipynb) |
| Usage tutorial: verification, identification, clustering, diarization (CPU) | [![Usage tutorial](https://img.shields.io/badge/Colab-Usage%20tutorial-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/#fileId=https://huggingface.co/nhuyhoan2004/campplus-vi-spk/blob/main/usage_hf.ipynb) — [`notebooks/usage_hf.ipynb`](notebooks/usage_hf.ipynb) |
| Full fine-tune pipeline on a Colab GPU | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nhuyhoan004/campplus-vi-spk/blob/main/notebooks/colab_finetune.ipynb) — [`notebooks/colab_finetune.ipynb`](notebooks/colab_finetune.ipynb) |
| Training data | private Hugging Face dataset, not publicly available (personal voice data) |

## Results

EER (%), cosine scoring, no score normalization. Lower is better.

| Benchmark | Trials | Pretrained (zh-cn) | **Fine-tuned** |
|---|---:|---:|---:|
| Vietnam-Celeb test — all pairs | 8,551,180 | 11.06 | **9.66** |
| Vietnam-Celeb test — balanced | 15,652 | 9.23 | **8.84** |
| VIVOS — all | 19,500 | 2.35 | **1.61** |
| VIVOS — hard (same gender) | 19,500 | 3.29 | **2.27** |
| In-house test (100 unseen speakers) | 38,188 | 6.82 | **1.45** |

The Vietnam-Celeb protocols are self-defined on the Hub `test` split (the official E/H trial lists are no longer
downloadable). Protocols, minDCF and per-checkpoint tables: see the
[model card](https://huggingface.co/nhuyhoan2004/campplus-vi-spk#benchmarks).

## Quick start (ONNX, no PyTorch)

```bash
pip install onnxruntime kaldi-native-fbank soundfile numpy huggingface_hub
huggingface-cli download nhuyhoan2004/campplus-vi-spk-onnx --local-dir campplus-vi-onnx
python campplus-vi-onnx/infer_onnx.py a.wav b.wav     # prints the cosine score
```

Input: 16 kHz mono audio → 80-bin Kaldi fbank (dither 0) with per-utterance mean normalization → `(batch, frames, 80)`.
Output: a 192-dim embedding; L2-normalize and take the dot product to compare two utterances.
The same script lives here as [`scripts/bench/infer_onnx.py`](scripts/bench/infer_onnx.py).

## Data

**600 speakers** (274 female, 326 male) from **63 provinces**, 55,629 utterances, 60.9 hours of 16 kHz mono audio.
Each utterance is one turn of exactly one speaker, cut from simulated multi-party meeting conversations;
only segments of at least 1 s are kept and overlapped speech is removed. Each speaker has 6–447 utterances (median 74).
The audio is **not** in this repository: it is personal voice data, kept in a private Hugging Face dataset.

| Region | Speakers | Female | Male | Provinces |
|---|---:|---:|---:|---:|
| North | 226 | 96 | 130 | 25 |
| Central | 203 | 108 | 95 | 19 |
| South | 171 | 70 | 101 | 19 |
| **Total** | **600** | **274** | **326** | **63** |

Speakers per province:

- **North (226):** Cao Bằng 18, Hà Giang 15, Sơn La 13, Bắc Kạn 12, Hà Nội 12, Bắc Ninh 11, Lào Cai 11, Hải Dương 10,
  Hòa Bình 10, Thái Bình 10, Thái Nguyên 10, Hà Nam 9, Quảng Ninh 9, Hải Phòng 8, Hưng Yên 8, Lai Châu 8, Điện Biên 7,
  Lạng Sơn 7, Phú Thọ 7, Tuyên Quang 7, Yên Bái 6, Bắc Giang 5, Nam Định 5, Vĩnh Phúc 5, Ninh Bình 3.
- **Central (203):** Kon Tum 15, Bình Thuận 14, Đắk Lắk 14, Quảng Bình 14, Quảng Ngãi 14, Đà Nẵng 13, Đắk Nông 13,
  Phú Yên 12, Nghệ An 11, Ninh Thuận 11, Quảng Nam 11, Quảng Trị 11, Bình Định 9, Thanh Hóa 9, Thừa Thiên Huế 9,
  Lâm Đồng 8, Hà Tĩnh 7, Khánh Hòa 5, Gia Lai 3.
- **South (171):** Ho Chi Minh City 17, Long An 13, Bà Rịa – Vũng Tàu 11, Bình Phước 11, Kiên Giang 11, Sóc Trăng 11,
  Tiền Giang 11, Cà Mau 10, An Giang 9, Bình Dương 8, Hậu Giang 8, Trà Vinh 8, Bạc Liêu 7, Đồng Nai 7, Đồng Tháp 7,
  Vĩnh Long 7, Cần Thơ 6, Tây Ninh 6, Bến Tre 3.

Split by speaker (seed 1234): train 450 speakers / 42,411 utterances, validation 50 / 3,901, test 100 / 9,317.
`python scripts/describe_data.py` prints the per-region and per-province counts from `data/spk_map.tsv`.

## Repository layout

```
campplus-vi-spk/
├── LICENSE                           # Apache-2.0
├── CITATION.cff                      # how to cite this repo
├── requirements.txt                  # core, benchmark/ONNX and HF packaging dependencies
├── conf/finetune.yaml                # fine-tune config for scripts/train.py
├── notebooks/
│   ├── colab_finetune.ipynb          # full pipeline on Colab (generated by build_colab_notebook.py)
│   ├── demo_hf.ipynb                 # CPU demo with the ONNX model from Hugging Face (generated by build_demo_notebook.py)
│   └── usage_hf.ipynb                # CPU usage tutorial on VIVOS samples (generated by build_usage_notebook.py)
├── data/                             # NOT committed: audio and lists
│   ├── raw/<spk_id>/*.wav            # audio, one folder per speaker
│   └── train/ val/ test/             # wav.scp, utt2spk, spk2utt (+ trials for val and test)
├── pretrained/                       # NOT committed: original CAM++ checkpoint
├── exp/                              # NOT committed: checkpoints, logs, scores
└── scripts/
    ├── resample.sh                   # convert audio to 16 kHz mono wav (needs ffmpeg)
    ├── import_segments.py            # collect per-turn segments into data/raw/<spk_id>/
    ├── prepare_data.py               # wav.scp/utt2spk/spk2utt, split by speaker
    ├── make_trials.py                # target/nontarget trial pairs
    ├── describe_data.py              # speakers by region, province and gender
    ├── common.py                     # fbank, list readers, CAM++ loader (3D-Speaker)
    ├── train.py                      # fine-tune CAM++ (AAM-softmax), val EER every epoch, resumes from last.pt
    ├── evaluate.py                   # embeddings + cosine scoring of trials, EER/minDCF
    ├── compute_eer.py                # EER and minDCF from a score file
    ├── build_colab_notebook.py       # generates notebooks/colab_finetune.ipynb from the repo code
    ├── build_demo_notebook.py        # generates notebooks/demo_hf.ipynb
    ├── build_usage_notebook.py       # generates notebooks/usage_hf.ipynb
    ├── bench/                        # public benchmarks and ONNX
    │   ├── make_vivos_bench.py       # VIVOS wav.scp + all/hard trials
    │   ├── vnceleb_eval.py           # Vietnam-Celeb test split: prep + all-pairs/balanced eval
    │   ├── bench_eval.py             # EER/minDCF of several checkpoints on any wav.scp + trials
    │   ├── export_onnx.py            # PyTorch → ONNX (opset 17) with a numerical check
    │   └── infer_onnx.py             # standalone ONNX inference
    └── hf/                           # packaging the private Hugging Face dataset
        ├── to_flac.py                # WAV → FLAC (lossless)
        └── build_hf_dataset.py       # Parquet with an Audio column, pushed as a private dataset
```

## Workflow (local)

```bash
pip install -r requirements.txt

# 1. Normalize audio
scripts/resample.sh /path/to/source_audio data/raw

# 2. Split by speaker (val/test speakers are unseen in training)
python scripts/prepare_data.py --raw-dir data/raw --out-dir data --val-spk 50 --test-spk 100

# 3. Trials for evaluation
python scripts/make_trials.py --data-dir data/val
python scripts/make_trials.py --data-dir data/test

# 4. CAM++ definition (3D-Speaker) and the pretrained checkpoint iic/speech_campplus_sv_zh-cn_16k-common
git clone https://github.com/modelscope/3D-Speaker.git
wget -O pretrained/campplus_cn_common.bin https://modelscope.cn/models/iic/speech_campplus_sv_zh-cn_16k-common/resolve/master/campplus_cn_common.bin

# 5. Baseline, fine-tune (AAM-softmax, resumable from last.pt), evaluate
python scripts/evaluate.py --data-dir data/test --checkpoint pretrained/campplus_cn_common.bin
python scripts/train.py --config conf/finetune.yaml
python scripts/evaluate.py --data-dir data/test --checkpoint exp/campplus_vi_ft/best.pt

# 6. Public benchmarks and ONNX export
python scripts/bench/make_vivos_bench.py /path/to/vivos exp/bench/vivos
python scripts/bench/bench_eval.py --wav-scp exp/bench/vivos/wav.scp --trials exp/bench/vivos/vivos_hard.trials \
    --ckpt pretrained/campplus_cn_common.bin --ckpt exp/campplus_vi_ft/last.pt
python scripts/bench/vnceleb_eval.py prep --pq-dir /path/to/vietnam_celeb_test_parquet --out exp/bench/vnceleb
python scripts/bench/vnceleb_eval.py eval --out exp/bench/vnceleb --ckpt exp/campplus_vi_ft/last.pt --max-seconds 60
python scripts/bench/export_onnx.py exp/campplus_vi_ft/last.pt exp/campplus_vi.onnx
```

## Colab

- **Demo** ([`notebooks/demo_hf.ipynb`](notebooks/demo_hf.ipynb), also hosted on the model repo): downloads the ONNX model
  from Hugging Face, lets you upload two or more audio files and prints their cosine similarity matrix. CPU only,
  no token needed.
- **Usage tutorial** ([`notebooks/usage_hf.ipynb`](notebooks/usage_hf.ipynb), also hosted on the model repo): how to use
  the model on public VIVOS samples — speaker verification and choosing a threshold, identification with enrollment,
  clustering unknown speakers, a minimal diarization pipeline (energy VAD + chunk embeddings + clustering), then your
  own audio. CPU only, no token needed.
- **Fine-tune** ([`notebooks/colab_finetune.ipynb`](notebooks/colab_finetune.ipynb)): the whole pipeline on a Colab GPU (L4 or T4) —
  data download, speaker split, pretrained baseline, fine-tuning, in-house evaluation, VIVOS and Vietnam-Celeb benchmarks,
  ONNX export and optional push to Hugging Face. It reads the data from the private dataset, so it needs a Hugging Face
  token with access stored as a Colab secret (`HF`); it can also read a zip from Google Drive instead.
  The notebook embeds the repo code: edit `scripts/` or `conf/`, then run `python scripts/build_colab_notebook.py`
  to regenerate it.

## Notes

- Use fixed-length anonymous speaker ids (`spk0001` … `spk1000`), never real names.
- Audio file names must not contain spaces.
- Voice data is personal data: never commit `data/`, keep the dataset private, and publish aggregate statistics only.

## License

Code and released model weights: [Apache-2.0](LICENSE), the same license as
[3D-Speaker](https://github.com/modelscope/3D-Speaker) and the pretrained checkpoint
[`iic/speech_campplus_sv_zh-cn_16k-common`](https://modelscope.cn/models/iic/speech_campplus_sv_zh-cn_16k-common).
The training data is not covered: it is personal voice data and is not distributed.
VIVOS and Vietnam-Celeb are used for evaluation only, under their own terms.

## Citation

If you use this model or code, cite this repository ([`CITATION.cff`](CITATION.cff), or "Cite this repository" on GitHub)
and the CAM++ paper:

```bibtex
@inproceedings{wang2023campplus,
  title     = {{CAM++}: A Fast and Efficient Network for Speaker Verification Using Context-Aware Masking},
  author    = {Wang, Hui and Zheng, Siqi and Chen, Yafeng and Cheng, Luyao and Chen, Qian},
  booktitle = {Interspeech},
  year      = {2023}
}
```

## Acknowledgements

- [3D-Speaker](https://github.com/modelscope/3D-Speaker) (ModelScope) for the CAM++ model definition and the pretrained checkpoint.
- [VIVOS](https://ailab.hcmus.edu.vn/vivos) (AILAB, VNU-HCM University of Science) and
  [Vietnam-Celeb](https://huggingface.co/datasets/hustep-lab/Vietnam-Celeb) for the public benchmarks.
