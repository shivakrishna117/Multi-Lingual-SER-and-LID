"""
evaluate_external_holdout.py
=============================
Runs the already-trained baseline SER ensemble on the external, out-of-corpus
holdout sets (external_holdout/english_cremad, external_holdout/german_pavoque)
to check whether the model generalizes beyond the training corpora
(RAVDESS/EMO-DB/IESC/in-house-Telugu) or has just learned corpus-specific
recording/actor quirks.

Reuses the project's own feature extraction (extract_features_ML.py) and
normalisation stats (data_ML/features/norm_*_ML.npy) so the external clips
are processed identically to how test_ML.npz was built -- this is a fair
apples-to-apples comparison, not a different pipeline.

Nothing here writes back into data_ML/ or retrains anything; this is
read-only evaluation.

Usage: python evaluate_external_holdout.py
"""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path

import numpy as np
import pandas as pd
from tensorflow import keras
from sklearn.metrics import classification_report, confusion_matrix, recall_score

from extract_features_ML import load_fixed, extract_features

FEAT_ROOT = Path("data_ML/features")
MODEL_DIR = Path("models_ML")
HOLDOUT_DIR = Path("external_holdout")
SEEDS = [42, 123, 7]

HOLDOUTS = {
    "english_cremad": HOLDOUT_DIR / "english_cremad_manifest.csv",
    "german_pavoque": HOLDOUT_DIR / "german_pavoque_manifest.csv",
}

# In-corpus (train-corpus) numbers already established, for direct comparison
INCORPUS_REF = {
    "english": {"acc": 61.8, "uar": 61.7, "n": 144},
    "german":  {"acc": 65.4, "uar": 67.8, "n": 52},
}


def load_encoders():
    d = np.load(FEAT_ROOT / "encoders_ML.npz", allow_pickle=True)
    return list(d["emotions"]), list(d["languages"])


def load_norm_stats():
    mean = np.load(FEAT_ROOT / "norm_mean_ML.npy")
    std = np.load(FEAT_ROOT / "norm_std_ML.npy")
    return mean, std


def load_ser_ensemble():
    models = []
    for seed in SEEDS:
        p = MODEL_DIR / "ser" / f"ser_seed{seed}_ML.h5"
        if p.exists():
            models.append(keras.models.load_model(str(p), compile=False))
    if not models:
        models = [keras.models.load_model(str(MODEL_DIR / "ser" / "best_ser_ML.h5"), compile=False)]
    print(f"  Loaded {len(models)} SER model(s)")
    return models


def ensemble_predict(models, X):
    probs = np.mean([m.predict(X, verbose=0) for m in models], axis=0)
    return np.argmax(probs, axis=1), probs


def build_features(manifest_path, emo_enc):
    df = pd.read_csv(manifest_path)
    X, y = [], []
    for _, row in df.iterrows():
        audio = load_fixed(row["file_path"])
        if audio is None or np.max(np.abs(audio)) < 1e-6:
            print(f"  [WARN] silent/unreadable: {row['file_path']}")
            continue
        X.append(extract_features(audio))
        y.append(emo_enc[row["emotion"]])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32)


def main():
    print("=" * 70)
    print("  EXTERNAL HOLDOUT EVALUATION -- cross-corpus generalization check")
    print("=" * 70)

    emotion_labels, _ = load_encoders()
    emo_enc = {e: i for i, e in enumerate(emotion_labels)}
    mean, std = load_norm_stats()
    models = load_ser_ensemble()

    report_lines = []

    for name, manifest_path in HOLDOUTS.items():
        if not manifest_path.exists():
            print(f"  [!] {manifest_path} missing, skipping {name}")
            continue

        lang = name.split("_")[0]
        print(f"\n  --- {name} ---")
        print(f"  Extracting features from {manifest_path}...")
        X, y = build_features(manifest_path, emo_enc)
        X = (X - mean) / std
        print(f"  X shape: {X.shape}")

        y_pred, probs = ensemble_predict(models, X)
        acc = (y_pred == y).mean() * 100
        uar = recall_score(y, y_pred, average="macro") * 100

        report = classification_report(y, y_pred, target_names=emotion_labels, zero_division=0)
        cm = confusion_matrix(y, y_pred)

        print(f"  External {lang.upper()} (n={len(y)}): ACC={acc:.1f}%  UAR={uar:.1f}%")
        print(report)
        print("  Confusion matrix (rows=true, cols=pred):")
        print(f"  {emotion_labels}")
        print(cm)

        ref = INCORPUS_REF.get(lang)
        gap_line = ""
        if ref:
            gap_line = (f"  In-corpus (RAVDESS/EMO-DB) ACC={ref['acc']:.1f}% UAR={ref['uar']:.1f}% (n={ref['n']})\n"
                        f"  Gap: {acc - ref['acc']:+.1f}pp ACC, {uar - ref['uar']:+.1f}pp UAR "
                        f"(negative = worse on genuinely new data)")
            print(f"\n{gap_line}")

        report_lines.append(
            f"=== {name} (external, n={len(y)}) ===\n"
            f"ACC={acc:.2f}%  UAR={uar:.2f}%\n"
            f"{report}\n"
            f"Confusion matrix {emotion_labels}:\n{cm}\n"
            f"{gap_line}\n"
        )

    out_path = Path("results_ML") / "external_holdout_report.txt"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"\n  Report saved -> {out_path}")


if __name__ == "__main__":
    main()
