"""
extract_wav2vec_ML.py
=====================
Step 1 of the wav2vec pipeline — Feature Extraction.

Replaces extract_features_ML.py for the wav2vec branch.
Does NOT touch your existing data_ML/features/ folder.

Reads:    data_ML/train_ML.csv  |  val_ML.csv  |  test_ML.csv
          (same CSVs your existing pipeline uses)

Extracts: wav2vec 2.0 embeddings — weighted mean of last 6 Transformer layers
          Shape per sample: (MAX_FRAMES=150, 768)
          Compare: your old features were (94, 250)
          wav2vec gives 3× richer features from 60,000h of pre-training.

Saves to: data_ML/features_w2v/train_w2v.npz   ← NEW folder, separate
          data_ML/features_w2v/val_w2v.npz
          data_ML/features_w2v/test_w2v.npz
          data_ML/features_w2v/encoders_w2v.npz  (same label encoding)
          data_ML/features_w2v/norm_mean_w2v.npy
          data_ML/features_w2v/norm_std_w2v.npy

Install requirements first:
    pip install transformers torch torchaudio

Model download: ~360 MB (facebook/wav2vec2-base, cached after first run)

Usage:
    cd multi-lang  (the project root)
    python extract_wav2vec_ML.py

Then run:
    python train_ser_wav2vec.py
"""

import warnings
warnings.filterwarnings("ignore")

import os
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # model is cached; don't hit the network
# On Windows, torch must be imported before numpy/librosa, or c10.dll fails
# to initialise (WinError 1114).
import torch
import numpy as np
import pandas as pd
import librosa
from pathlib import Path
from tqdm import tqdm

# ── wav2vec 2.0 imports ────────────────────────────────────────────────────
try:
    import torch
    from transformers import Wav2Vec2Processor, Wav2Vec2Model
except ImportError:
    print("\n  [ERROR] Missing packages. Run:")
    print("      pip install transformers torch torchaudio")
    raise

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

SR          = 16_000
DURATION    = 3.0                              # seconds — pad/trim same as before
HOP_FRAMES  = 320                              # wav2vec CNN downsamples by 320
MAX_FRAMES  = int(DURATION * SR / HOP_FRAMES)  # 150 frames for 3s @ 16kHz

W2V_MODEL   = "facebook/wav2vec2-base"        # 768-dim, 12 Transformer layers
N_LAST_LAYERS = 6                             # use last 6 layers (best for SER)

FEAT_ROOT   = Path("data_ML/features_w2v")    # NEW — separate from features/
SPLIT_FILES = {
    "train": Path("data_ML/train_ML.csv"),
    "val":   Path("data_ML/val_ML.csv"),
    "test":  Path("data_ML/test_ML.csv"),
}

FEAT_ROOT.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# LOAD WAV2VEC 2.0
# ══════════════════════════════════════════════════════════════════════════════

def load_wav2vec():
    """
    Load facebook/wav2vec2-base.

    Architecture recap:
        CNN Feature Extractor:  7 × Conv1D, total stride = 320
        Transformer Encoder:    12 layers, d_model = 768, 12 heads
        Output per frame:       768-dim, one frame per 20ms of audio
    """
    print(f"  Loading {W2V_MODEL} ...")
    print(f"  (First run: ~360 MB download, cached afterwards)")

    processor = Wav2Vec2Processor.from_pretrained(W2V_MODEL)
    model     = Wav2Vec2Model.from_pretrained(W2V_MODEL)
    model.eval()

    # Freeze feature extractor CNN — it extracts local acoustics,
    # very stable; fine-tuning it rarely helps for SER
    model.feature_extractor._freeze_parameters()

    # Move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = model.to(device)
    print(f"  Device: {device}")
    print(f"  Model loaded. Parameters: {sum(p.numel() for p in model.parameters()):,}")
    return processor, model, device


# ══════════════════════════════════════════════════════════════════════════════
# AUDIO LOADING  (same logic as your existing pipeline)
# ══════════════════════════════════════════════════════════════════════════════

def load_fixed(path: str) -> np.ndarray:
    """Load audio and fix to exactly DURATION seconds."""
    try:
        y, _ = librosa.load(path, sr=SR, mono=True, duration=DURATION)
    except Exception as e:
        print(f"  [WARN] {Path(path).name}: {e}")
        return np.zeros(int(SR * DURATION), dtype=np.float32)

    target = int(SR * DURATION)
    if len(y) < target:
        y = np.pad(y, (0, target - len(y)))
    else:
        y = y[:target]
    return y.astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# WAV2VEC FEATURE EXTRACTION
# ══════════════════════════════════════════════════════════════════════════════

def extract_wav2vec_features(y: np.ndarray,
                              processor,
                              model,
                              device) -> np.ndarray:
    """
    Extract wav2vec 2.0 embeddings for one audio clip.

    Pipeline:
        y ∈ ℝ^{48000}  (3s @ 16kHz)
            │
            ▼
        Processor normalisation:
            y_norm = (y - mean(y)) / std(y)   [zero-mean, unit-variance]
            │
            ▼
        CNN Feature Extractor (7 × Conv1D, stride=320):
            z ∈ ℝ^{150 × 512}   [local acoustic features, 20ms per frame]
            │
            ▼
        Transformer Encoder (12 layers):
            h^(1), h^(2), …, h^(12)  each ∈ ℝ^{150 × 768}
            │
            ▼
        Weighted mean of last N_LAST_LAYERS=6 layers:
            F = (1/6) · Σ_{l=7}^{12}  h^(l)   ∈ ℝ^{150 × 768}

        Why last 6 layers?
            Lower layers  (1–4):  acoustic/phonetic features
            Middle layers (5–9):  prosodic features  ← most relevant for emotion
            Upper layers (10–12): linguistic/semantic features
            Using last 6 captures prosodic + semantic — optimal for SER.

    Returns:
        F ∈ ℝ^{MAX_FRAMES × 768}  (150 × 768)
        Padded/trimmed to exactly MAX_FRAMES=150.
    """
    # Processor normalises input to zero mean, unit variance
    inputs = processor(
        y,
        sampling_rate=SR,
        return_tensors="pt",
        padding=True
    )
    input_values = inputs.input_values.to(device)

    with torch.no_grad():
        outputs = model(
            input_values,
            output_hidden_states=True    # get ALL 12 layer outputs
        )

    # outputs.hidden_states: tuple of 13 tensors (embedding + 12 layers)
    # Each: (1, T, 768)  where T ≈ MAX_FRAMES (may vary by ±1)
    last_n = outputs.hidden_states[-N_LAST_LAYERS:]   # last 6 layers

    # Stack and average:  (6, 1, T, 768) → mean → (1, T, 768) → (T, 768)
    stacked  = torch.stack(last_n, dim=0)             # (6, 1, T, 768)
    averaged = stacked.mean(dim=0).squeeze(0)         # (T, 768)
    feat     = averaged.cpu().numpy().astype(np.float32)  # (T, 768)

    # Pad or trim to exactly MAX_FRAMES
    T = feat.shape[0]
    if T < MAX_FRAMES:
        pad  = np.zeros((MAX_FRAMES - T, 768), dtype=np.float32)
        feat = np.vstack([feat, pad])
    else:
        feat = feat[:MAX_FRAMES]

    return feat   # (150, 768)


# ══════════════════════════════════════════════════════════════════════════════
# LABEL ENCODERS  (same logic as your existing pipeline)
# ══════════════════════════════════════════════════════════════════════════════

def build_encoders(dfs):
    all_emotions  = sorted({e for df in dfs for e in df["emotion"]})
    all_languages = sorted({l for df in dfs for l in df["language"]})
    emo_enc  = {e: i for i, e in enumerate(all_emotions)}
    lang_enc = {l: i for i, l in enumerate(all_languages)}
    print(f"  Emotions  : {emo_enc}")
    print(f"  Languages : {lang_enc}")
    return emo_enc, lang_enc


# ══════════════════════════════════════════════════════════════════════════════
# PROCESS ONE SPLIT
# ══════════════════════════════════════════════════════════════════════════════

def process_split(split: str,
                  df: pd.DataFrame,
                  emo_enc: dict,
                  lang_enc: dict,
                  processor,
                  model,
                  device) -> tuple:
    """Extract features for every file in one CSV split."""
    X, y_emo, y_lang, files = [], [], [], []
    errors = 0

    for _, row in tqdm(df.iterrows(), total=len(df),
                       desc=f"  [{split}]", unit="file"):
        audio = load_fixed(row["file_path"])

        # Skip silent/corrupt files
        if np.max(np.abs(audio)) < 1e-6:
            errors += 1
            continue

        feat = extract_wav2vec_features(audio, processor, model, device)

        X.append(feat)
        y_emo.append(emo_enc[row["emotion"]])
        y_lang.append(lang_enc[row["language"]])
        files.append(row["file_path"])

    if errors:
        print(f"  [WARN] {errors} files skipped in {split}.")

    return (
        np.array(X,     dtype=np.float32),
        np.array(y_emo, dtype=np.int32),
        np.array(y_lang,dtype=np.int32),
        files
    )


# ══════════════════════════════════════════════════════════════════════════════
# Z-SCORE NORMALISATION
# ══════════════════════════════════════════════════════════════════════════════

def fit_normalise(X_train: np.ndarray):
    """
    Compute per-feature-dimension mean and std from training set only.

    Math:
        μ = E_train[F]   ∈ ℝ^{1×768}
        σ = Std_train[F] + ε    ε = 10⁻⁸
    """
    mean = X_train.mean(axis=(0, 1), keepdims=True)   # (1, 1, 768)
    std  = X_train.std( axis=(0, 1), keepdims=True) + 1e-8
    return mean, std

def apply_normalise(X, mean, std):
    """F̂ = (F - μ) / σ"""
    return (X - mean) / std


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("  extract_wav2vec_ML.py")
    print("  wav2vec 2.0 Feature Extraction (facebook/wav2vec2-base)")
    print(f"  Output shape per sample: ({MAX_FRAMES}, 768)")
    print(f"  Saving to: {FEAT_ROOT}/")
    print("=" * 65)

    # ── Check CSV files exist ────────────────────────────────────────────────
    for split, path in SPLIT_FILES.items():
        if not path.exists():
            print(f"\n  [ERROR] {path} not found.")
            print("  Run Splitdataset_ml.py first (your existing pipeline).")
            return

    # ── Load split CSVs ──────────────────────────────────────────────────────
    dfs = {}
    for split, csv_path in SPLIT_FILES.items():
        dfs[split] = pd.read_csv(csv_path)
        print(f"  {split:6s}: {len(dfs[split])} rows")

    # ── Build encoders ───────────────────────────────────────────────────────
    print()
    emo_enc, lang_enc = build_encoders(list(dfs.values()))

    enc_path = FEAT_ROOT / "encoders_w2v.npz"
    np.savez(enc_path,
             emotions=list(emo_enc.keys()),
             languages=list(lang_enc.keys()))
    print(f"  Encoders saved → {enc_path}")

    # ── Load wav2vec model ───────────────────────────────────────────────────
    print()
    processor, w2v_model, device = load_wav2vec()

    # ── Extract features ─────────────────────────────────────────────────────
    print(f"\n  Extracting wav2vec features...")
    print(f"  NOTE: This is slower than MFCC (~3-5s per file on CPU).")
    print(f"  On GPU it's ~0.3s per file. Total time: 2-4 hours on CPU.")
    print()

    results = {}
    for split, df in dfs.items():
        X, y_emo, y_lang, files = process_split(
            split, df, emo_enc, lang_enc, processor, w2v_model, device
        )
        results[split] = (X, y_emo, y_lang, files)
        print(f"  {split:6s}: X={X.shape}  emo={y_emo.shape}  lang={y_lang.shape}")

    # ── Normalise ────────────────────────────────────────────────────────────
    print("\n  Normalising (z-score, fit on train only)...")
    X_train       = results["train"][0]
    mean_, std_   = fit_normalise(X_train)

    np.save(FEAT_ROOT / "norm_mean_w2v.npy", mean_)
    np.save(FEAT_ROOT / "norm_std_w2v.npy",  std_)
    print(f"  Norm stats saved → {FEAT_ROOT}/norm_mean_w2v.npy")

    # ── Save .npz files ───────────────────────────────────────────────────────
    for split, (X, y_emo, y_lang, files) in results.items():
        X_norm = apply_normalise(X, mean_, std_)
        out    = FEAT_ROOT / f"{split}_w2v.npz"
        np.savez_compressed(
            out,
            X          = X_norm,
            y_emotion  = y_emo,
            y_language = y_lang,
            files      = np.array(files)
        )
        print(f"  Saved {out}   shape={X_norm.shape}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n  ── Feature Summary ─────────────────────────────────────────")
    X_s = results["train"][0]
    print(f"  Shape per sample : ({MAX_FRAMES}, 768)")
    print(f"  Total train      : {X_s.shape[0]} samples")
    print(f"  Feature info     : Weighted mean of last {N_LAST_LAYERS} "
          f"wav2vec layers")
    print(f"  Model            : {W2V_MODEL}")
    print(f"\n  Compare to old features:")
    print(f"    Old: (94, 250)  = 23,500 values per sample")
    print(f"    New: (150, 768) = 115,200 values per sample  (~5× richer)")
    print(f"\n  Next step → python train_ser_wav2vec.py")
    print("=" * 65)


if __name__ == "__main__":
    main()