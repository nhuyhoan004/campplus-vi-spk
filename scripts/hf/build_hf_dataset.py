#!/usr/bin/env python3
"""Đóng gói dữ liệu (FLAC 16 kHz) thành parquet có cột Audio để xem được trên HF, push lên repo dataset private.

Chia tập theo đúng data/{train,val,test} đã dùng để train model (theo speaker, seed 1234).
Chỉ đưa lên: audio, utt_id, speaker_id, gender, region, province, duration. Không đưa cột voice / voice_source.
"""
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

import soundfile as sf
from datasets import Audio, Dataset, DatasetDict, Features, Value

ROOT = Path(__file__).resolve().parents[2]
FLAC_ROOT = ROOT / "exp/upload/pkg/raw"
REPO = sys.argv[1] if len(sys.argv) > 1 else "nhuyhoan2004/vi-spk-data"

meta = {r["spk_id"]: r for r in csv.DictReader(open(ROOT / "data/spk_map.tsv", encoding="utf-8"), delimiter="\t")}
RAW_AUDIO = {"bytes": Value("binary"), "path": Value("string")}  # struct thô; cast sang Audio sau (không cần torchcodec)
features = Features({"audio": RAW_AUDIO, "utt_id": Value("string"), "speaker_id": Value("string"),
                     "gender": Value("string"), "region": Value("string"), "province": Value("string"),
                     "duration": Value("float32")})
splits, stats = {}, {}
LIMIT = int(sys.argv[2]) if len(sys.argv) > 2 else None  # thử nhanh: chỉ lấy N câu mỗi split, không push
for name, d in (("train", "train"), ("validation", "val"), ("test", "test")):
    rows = {k: [] for k in features}
    for line in sorted((ROOT / f"data/{d}/wav.scp").read_text().splitlines())[:LIMIT]:
        utt, wav = line.split(maxsplit=1)
        rel = Path(wav).resolve().relative_to((ROOT / "data/raw").resolve())
        flac = FLAC_ROOT / rel.with_suffix(".flac")
        spk = rel.parts[0]
        m = meta[spk]
        rows["audio"].append(str(flac)); rows["utt_id"].append(utt); rows["speaker_id"].append(spk)
        rows["gender"].append(m["gender"]); rows["region"].append(m["region"]); rows["province"].append(m["province"])
        rows["duration"].append(round(sf.info(flac).duration, 3))
    paths = rows["audio"]
    rows["audio"] = [None] * len(paths)

    def gen(paths=paths, rows=rows):
        for i, p in enumerate(paths):
            yield {"audio": {"bytes": Path(p).read_bytes(), "path": f"{rows['speaker_id'][i]}/{Path(p).name}"},
                   **{k: rows[k][i] for k in rows if k != "audio"}}

    splits[name] = Dataset.from_generator(gen, features=features).cast_column("audio", Audio(sampling_rate=16000))
    spk = sorted(set(rows["speaker_id"]))
    per_spk = Counter(rows["speaker_id"])
    stats[name] = {
        "speakers": len(spk), "utterances": len(rows["utt_id"]), "hours": round(sum(rows["duration"]) / 3600, 2),
        "female_speakers": sum(meta[s]["gender"] == "female" for s in spk),
        "male_speakers": sum(meta[s]["gender"] == "male" for s in spk),
        "region_speakers": dict(Counter(meta[s]["region"] for s in spk)),
        "provinces": len({meta[s]["province"] for s in spk}),
        "dur_mean": round(statistics.mean(rows["duration"]), 2), "dur_median": round(statistics.median(rows["duration"]), 2),
        "dur_min": round(min(rows["duration"]), 2), "dur_max": round(max(rows["duration"]), 2),
        "utt_per_spk_min": min(per_spk.values()), "utt_per_spk_median": statistics.median(per_spk.values()),
        "utt_per_spk_max": max(per_spk.values()),
    }
    print(name, json.dumps(stats[name], ensure_ascii=False), flush=True)

if LIMIT:
    print(DatasetDict(splits)); print(splits["test"].features); sys.exit(0)
(ROOT / "exp/upload/hf_dataset_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2))
DatasetDict(splits).push_to_hub(REPO, private=True, max_shard_size="500MB",
                                commit_message="Dạng parquet có cột Audio (xem được trên HF): train/validation/test theo speaker")
print("PUSH_DONE", flush=True)
