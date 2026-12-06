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
  &nbsp;
  <a href="https://github.com/nhuyhoan004/campplus-vi-spk/actions/workflows/ci.yml"><img src="https://github.com/nhuyhoan004/campplus-vi-spk/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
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
| Full fine-tune pipeline on a Kaggle GPU | [`notebooks/kaggle_finetune.ipynb`](notebooks/kaggle_finetune.ipynb) (*File → Import Notebook* on Kaggle) |
| Fine-tune locally, on a GPU server or in Docker | [Environments](#environments) below |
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
The same script lives here as [`src/campplus_vi/export/infer_onnx.py`](src/campplus_vi/export/infer_onnx.py).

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
`python -m campplus_vi.data.describe` prints the per-region and per-province counts from `data/spk_map.tsv`.

The expected layout (`raw/<spk_id>/*.wav`, `spk_map.tsv`, Kaldi-style lists) is shown with two placeholder speakers in
[`examples/data/`](examples/data/). Those clips are generated signals, not human voices.

## Repository layout

```
campplus-vi-spk/
├── pyproject.toml                    # package campplus_vi, dependencies, extras [bench], [hub], [all], CLI commands
├── requirements.txt                  # same as pip install -e ".[all]"
├── environment.yml                   # conda / mamba environment
├── Dockerfile, docker-compose.yml    # GPU or CPU image; data and results mounted as volumes
├── conf/finetune.yaml                # fine-tune config (every key can be overridden with --set)
├── scripts/                          # shell entry points only
│   ├── setup.sh                      # venv + PyTorch + pip install -e ".[all]" + 3D-Speaker and pretrained checkpoint
│   ├── smoke_test.sh                 # whole pipeline on generated data in a few minutes
│   ├── finetune.sh                   # whole pipeline on real data (wraps python -m campplus_vi.pipeline)
│   ├── resample.sh                   # convert audio to 16 kHz mono wav (needs ffmpeg)
│   └── colab_browser.sh              # helper to open a Colab notebook from colab-mcp
├── src/campplus_vi/                  # Python code, one sub-package per role
│   ├── pipeline.py                   # setup -> data -> prepare -> train -> eval -> export in one command
│   ├── core/                         # shared: audio + fbank, Kaldi lists, CAM++ model and device, EER/minDCF, paths
│   ├── setup/assets.py               # download 3D-Speaker (pinned commit) and the pretrained checkpoint (md5-checked)
│   ├── data/                         # fetch (HF / archive), toy (generated data), import_segments, prepare, trials, describe
│   ├── training/train.py             # fine-tune CAM++ (AAM-softmax), val EER every epoch, resumes from last.pt
│   ├── evaluation/                   # evaluate (embeddings + cosine + EER/minDCF), compute_eer (from a score file)
│   ├── benchmarks/                   # bench_eval (several checkpoints), vivos, vnceleb
│   ├── export/                       # export_onnx (PyTorch -> ONNX with a numerical check), infer_onnx (standalone)
│   ├── hub/                          # to_flac, build_dataset: package the private Hugging Face dataset
│   └── notebooks/                    # generators for notebooks/*.ipynb
├── notebooks/                        # colab_finetune, kaggle_finetune, demo_hf, usage_hf (generated, do not edit)
├── examples/data/                    # two placeholder speakers showing the data layout
├── .github/workflows/ci.yml          # smoke test on Linux, Windows, macOS + Docker build
├── data/                             # NOT committed: audio and lists
├── pretrained/                       # NOT committed: original CAM++ checkpoint
└── exp/                              # NOT committed: checkpoints, logs, scores
```

## Environments

Every environment runs the same code (`campplus_vi`) and the same pipeline; only the installation differs.
Check any new environment first with the smoke test: it runs the whole pipeline on generated data
(setup → data → split → 2 training epochs → evaluation → ONNX export) in a few minutes and writes to `exp/smoke/`.

| Environment | Install | Smoke test | Fine-tune on real data |
|---|---|---|---|
| Linux / WSL / macOS, GPU server (venv) | `bash scripts/setup.sh` (`--cpu` without an NVIDIA GPU) | `bash scripts/smoke_test.sh` | `bash scripts/finetune.sh --hf nhuyhoan2004/vi-spk-data` |
| conda / mamba (Linux, macOS, Windows) | `conda env create -f environment.yml` then `python -m campplus_vi.setup.assets` | `python -m campplus_vi.pipeline --smoke` | `python -m campplus_vi.pipeline --hf nhuyhoan2004/vi-spk-data` |
| Windows (PowerShell, no bash) | `py -m venv .venv`, `.venv\Scripts\activate`, `pip install torch torchaudio`, `pip install -e ".[all]"`, `python -m campplus_vi.setup.assets` | `python -m campplus_vi.pipeline --smoke` | `python -m campplus_vi.pipeline --hf nhuyhoan2004/vi-spk-data` |
| Docker + NVIDIA GPU | `docker compose build finetune` (needs NVIDIA Container Toolkit) | `docker compose run --rm finetune --smoke` | `docker compose run --rm finetune --hf nhuyhoan2004/vi-spk-data` |
| Docker, CPU only | `docker compose --profile cpu build finetune-cpu` | `docker compose run --rm finetune-cpu --smoke` | (slow; for testing) |
| Google Colab | open [`colab_finetune.ipynb`](https://colab.research.google.com/github/nhuyhoan004/campplus-vi-spk/blob/main/notebooks/colab_finetune.ipynb) | — | run the cells top to bottom |
| Kaggle | import [`kaggle_finetune.ipynb`](notebooks/kaggle_finetune.ipynb), GPU T4 x2, Internet on, secret `HF` | — | run the cells top to bottom |

- **Data source**: `--hf REPO` downloads the private dataset (needs a token: `HF_TOKEN` or `huggingface-cli login`),
  `--archive FILE` unpacks a zip/tar you already have, and without either the pipeline uses `data/raw/` as it is.
- **Device**: CUDA, then Apple MPS, then CPU are picked automatically; force one with `--device cpu|cuda|mps`
  (or `CAMPPLUS_DEVICE`). Apple MPS has not been tested yet; if an operation is missing, set `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- **Small GPUs (4–6 GB)**: `--set data.batch_size=32 --set optim.grad_accum=4 --set model.memory_efficient=true`
  keeps the effective batch at 128 with gradient checkpointing. `--set optim.amp=bf16` uses bfloat16 on Ampere or newer GPUs.
- **Resuming**: training saves `last.pt` every epoch and continues from it when run again (`--no-resume` to start over).
- **Where things go**: `--data-dir` and `--exp-dir` move the data and the checkpoints, for example onto a mounted disk.
- **Tested**: the smoke test passed on an RTX 3050 Ti laptop GPU (torch 2.5, fp16 and bf16), on CPU with torch 2.15
  (Python 3.12 and 3.14) and in the CPU Docker image. CI runs it on Linux, Windows and macOS for every push.

## Workflow, step by step

`scripts/finetune.sh` / `python -m campplus_vi.pipeline` runs these steps for you; each one can also be run on its own
(after `pip install -e ".[all]"`, from the repository root):

```bash
# 1. CAM++ definition (3D-Speaker, pinned commit) and the pretrained checkpoint iic/speech_campplus_sv_zh-cn_16k-common
python -m campplus_vi.setup.assets

# 2. Data: private HF dataset, an archive, or your own audio normalized to 16 kHz mono
python -m campplus_vi.data.fetch --hf nhuyhoan2004/vi-spk-data       # or --archive data.zip
bash scripts/resample.sh /path/to/source_audio data/raw              # own audio

# 3. Split by speaker (val/test speakers are unseen in training) and make trials
python -m campplus_vi.data.prepare --raw-dir data/raw --out-dir data --val-spk 50 --test-spk 100
python -m campplus_vi.data.trials --data-dir data/val
python -m campplus_vi.data.trials --data-dir data/test

# 4. Baseline, fine-tune (AAM-softmax, resumable from last.pt), evaluate
python -m campplus_vi.evaluation.evaluate --data-dir data/test --checkpoint pretrained/campplus_cn_common.bin
python -m campplus_vi.training.train --config conf/finetune.yaml
python -m campplus_vi.evaluation.evaluate --data-dir data/test --checkpoint exp/campplus_vi_ft/best.pt

# 5. Public benchmarks and ONNX export
python -m campplus_vi.benchmarks.vivos /path/to/vivos exp/bench/vivos
python -m campplus_vi.benchmarks.bench_eval --wav-scp exp/bench/vivos/wav.scp --trials exp/bench/vivos/vivos_hard.trials \
    --ckpt pretrained/campplus_cn_common.bin --ckpt exp/campplus_vi_ft/last.pt
python -m campplus_vi.benchmarks.vnceleb prep --pq-dir /path/to/vietnam_celeb_test_parquet --out exp/bench/vnceleb
python -m campplus_vi.benchmarks.vnceleb eval --out exp/bench/vnceleb --ckpt exp/campplus_vi_ft/last.pt --max-seconds 60
python -m campplus_vi.export.export_onnx exp/campplus_vi_ft/last.pt exp/campplus_vi.onnx
```

The most used steps are also installed as commands: `campplus-setup`, `campplus-pipeline`, `campplus-train`,
`campplus-eval`, `campplus-export-onnx`, ...

## Notebooks

- **Demo** ([`notebooks/demo_hf.ipynb`](notebooks/demo_hf.ipynb), also hosted on the model repo): downloads the ONNX model
  from Hugging Face, lets you upload two or more audio files and prints their cosine similarity matrix. CPU only,
  no token needed.
- **Usage tutorial** ([`notebooks/usage_hf.ipynb`](notebooks/usage_hf.ipynb), also hosted on the model repo): how to use
  the model on public VIVOS samples — speaker verification and choosing a threshold, identification with enrollment,
  clustering unknown speakers, a minimal diarization pipeline (energy VAD + chunk embeddings + clustering), then your
  own audio. CPU only, no token needed.
- **Fine-tune** ([`notebooks/colab_finetune.ipynb`](notebooks/colab_finetune.ipynb) for Colab L4/T4,
  [`notebooks/kaggle_finetune.ipynb`](notebooks/kaggle_finetune.ipynb) for Kaggle T4): clone this repository,
  `pip install -e .`, then data download, speaker split, pretrained baseline, fine-tuning, in-house evaluation, VIVOS and
  Vietnam-Celeb benchmarks, ONNX export and optional push to Hugging Face. They read the data from the private dataset,
  so they need a Hugging Face token with access stored as a secret named `HF`; they can also read a zip archive instead.
  The notebooks are generated: edit `src/campplus_vi/notebooks/`, then run `python -m campplus_vi.notebooks.build_finetune`
  (CI fails if a notebook is out of date).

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
