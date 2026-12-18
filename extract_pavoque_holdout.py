"""
Extracts a balanced German external holdout set from PAVOQUE (via the
CAMEO collection on Hugging Face) into external_holdout/german_pavoque/.

Why PAVOQUE and not EMO-DB: german_ML/ *is* EMO-DB (confirmed from its
filename convention, e.g. 03a01Fa.wav). PAVOQUE is a genuinely different
corpus -- different actor, different recording setup, different text --
so it's a real out-of-corpus test for German, not a re-test on training
data. See external_holdout/README.md for the full rationale.

Caveat (recorded here and in the README): PAVOQUE is a single-speaker
corpus (one male voice actor). It tests corpus/recording-domain shift,
not speaker generalization, for German specifically.

Source: PAVOQUE corpus, redistributed via amu-cai/CAMEO on Hugging Face.
License: CC BY-NC-SA 4.0 (non-commercial, share-alike -- fine for this
academic evaluation use).
"""
import csv
import io
from pathlib import Path

import pandas as pd
import soundfile as sf

PARQUET_PATH = Path(__file__).parent / "pavoque_raw.parquet"
OUT_DIR = Path(__file__).parent / "external_holdout" / "german_pavoque"

EMOTION_MAP = {"anger": "angry", "happiness": "happy", "neutral": "neutral", "sadness": "sad"}
PER_EMOTION = 50
SEED = 42


def main():
    df = pd.read_parquet(PARQUET_PATH)
    df = df[df["emotion"].isin(EMOTION_MAP.keys())].copy()
    df["emotion"] = df["emotion"].map(EMOTION_MAP)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_rows = []

    for emo, grp in df.groupby("emotion"):
        sample = grp.sample(n=min(PER_EMOTION, len(grp)), random_state=SEED)
        emo_dir = OUT_DIR / emo
        emo_dir.mkdir(exist_ok=True)
        for i, row in enumerate(sample.itertuples(), 1):
            audio_bytes = row.audio["bytes"]
            y, sr = sf.read(io.BytesIO(audio_bytes))
            fname = f"pavoque_{emo}_{i:03d}.wav"
            dest = emo_dir / fname
            sf.write(dest, y, sr)
            manifest_rows.append({
                "file_path": str(dest.resolve()),
                "emotion": emo,
                "language": "german",
                "speaker_id": f"pavoque_{row.speaker_id}",
                "source_dataset": "PAVOQUE",
            })

    manifest_path = OUT_DIR.parent / "german_pavoque_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file_path", "emotion", "language", "speaker_id", "source_dataset"])
        w.writeheader()
        w.writerows(manifest_rows)

    from collections import Counter
    print(f"Saved {len(manifest_rows)} clips -> {OUT_DIR}")
    print(f"Manifest -> {manifest_path}")
    print("Per-emotion counts:", Counter(r["emotion"] for r in manifest_rows))
    print("Unique speakers:", len(set(r["speaker_id"] for r in manifest_rows)),
          "(single-speaker corpus -- expected)")


if __name__ == "__main__":
    main()
