"""
Downloads a small, balanced, held-out EXTERNAL test set for cross-corpus
validation. This is deliberately kept OUTSIDE data_ML/, english_ML/,
german_ML/, hindi_ML/, telugu_ML/ so none of the existing pipeline scripts
(preprocess_ML.py, extract_features_ML.py, Splitdataset_ml.py, train_*.py)
ever see it -- those scripts hardcode their own source folders and never
glob the project root, so a sibling folder is invisible to them by
construction. See external_holdout/README.md for the isolation rationale.

Source: CREMA-D (Cao et al., 2014), an English SER corpus completely
different from RAVDESS (which is what english_ML/ actually is). Same
target emotion set {angry, happy, neutral, sad}, disjoint actors/sentences/
recording setup from anything used in training.

License: Open Data Commons ODbL v1.0 / DbCL v1.0 (free to use).
Repo: https://github.com/CheyneyComputerScience/CREMA-D
"""
import csv
import json
import time
import urllib.request
from pathlib import Path

TREE_URL = "https://api.github.com/repos/CheyneyComputerScience/CREMA-D/git/trees/master?recursive=1"
RAW_BASE = "https://media.githubusercontent.com/media/CheyneyComputerScience/CREMA-D/master/"

EMOTION_MAP = {"ANG": "angry", "HAP": "happy", "NEU": "neutral", "SAD": "sad"}
ACTORS_PER_EMOTION = 50  # -> up to 200 clips total, balanced 4-way

OUT_DIR = Path(__file__).parent / "external_holdout" / "english_cremad"
TREE_CACHE = Path(__file__).parent / "cremad_tree.json"


def fetch_tree():
    if TREE_CACHE.exists():
        return json.loads(TREE_CACHE.read_text())
    with urllib.request.urlopen(TREE_URL, timeout=30) as r:
        data = json.load(r)
    TREE_CACHE.write_text(json.dumps(data))
    return data


def select_files(tree):
    wav_paths = [t["path"] for t in tree["tree"]
                 if t["path"].startswith("AudioWAV/") and t["path"].endswith(".wav")]

    by_emotion = {v: {} for v in EMOTION_MAP.values()}  # emotion -> actor_id -> path
    for p in sorted(wav_paths):
        fname = Path(p).stem
        parts = fname.split("_")
        if len(parts) != 4:
            continue
        actor_id, _sentence, emo_code, _level = parts
        emo = EMOTION_MAP.get(emo_code)
        if emo is None:
            continue
        by_emotion[emo].setdefault(actor_id, p)  # keep first occurrence per actor

    selected = []
    for emo, actor_map in by_emotion.items():
        actor_ids = sorted(actor_map.keys())[:ACTORS_PER_EMOTION]
        for aid in actor_ids:
            selected.append((by_emotion[emo][aid], emo, aid))
    return selected


def download(selected):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for i, (repo_path, emo, actor_id) in enumerate(selected, 1):
        fname = Path(repo_path).name
        emo_dir = OUT_DIR / emo
        emo_dir.mkdir(exist_ok=True)
        dest = emo_dir / fname
        if not dest.exists():
            url = RAW_BASE + repo_path
            for attempt in range(3):
                try:
                    urllib.request.urlretrieve(url, dest)
                    break
                except Exception as e:
                    if attempt == 2:
                        print(f"  FAILED {fname}: {e}")
                        dest = None
                    time.sleep(1)
        if dest is not None and dest.exists() and dest.stat().st_size > 1000:
            manifest_rows.append({
                "file_path": str(dest.resolve()),
                "emotion": emo,
                "language": "english",
                "speaker_id": f"cremad_{actor_id}",
                "source_dataset": "CREMA-D",
            })
        if i % 25 == 0:
            print(f"  {i}/{len(selected)} downloaded")

    manifest_path = OUT_DIR.parent / "english_cremad_manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file_path", "emotion", "language", "speaker_id", "source_dataset"])
        w.writeheader()
        w.writerows(manifest_rows)
    print(f"\nSaved {len(manifest_rows)} clips -> {OUT_DIR}")
    print(f"Manifest -> {manifest_path}")
    return manifest_rows


if __name__ == "__main__":
    print("Fetching CREMA-D file tree...")
    tree = fetch_tree()
    selected = select_files(tree)
    print(f"Selected {len(selected)} files across {len(EMOTION_MAP)} emotions "
          f"({ACTORS_PER_EMOTION} actors/emotion target)")
    rows = download(selected)
    from collections import Counter
    print("Per-emotion counts:", Counter(r["emotion"] for r in rows))
    print("Unique speakers:", len(set(r["speaker_id"] for r in rows)))
