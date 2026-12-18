"""
english_ser_ml.py
=================
Standalone English-only SER pipeline (RAVDESS dataset).

Purpose : Quick end-to-end test on a single language so you can verify
          that your features, model architecture, and training loop all
          work correctly before running the full multi-language pipeline.

Pipeline (all in one file):
  Step 1 — Scan RAVDESS audio  (english_ML/Actor_XX/*.wav)
  Step 2 — Preprocess          (16 kHz mono, trim silence, keep 5 emotions)
  Step 3 — Extract features    (MFCC + Delta + Delta2 + Mel + Pitch + RMS)
  Step 4 — Augment train set   (noise / speed / pitch-shift + SpecAugment)
  Step 5 — Build & train SER   (CRNN + BiGRU — single model, no ensemble)
  Step 6 — Evaluate            (confusion matrix + classification report)

Raw data expected at:
  english_ML/Actor_01/  ...  english_ML/Actor_24/

Outputs written to:
  data_ML/english_test/features/     ← .npz feature files
  models_ML/english_test/            ← best_english_ser.h5
  results_ML/english_test/           ← confusion matrix PNG + report TXT

Usage:
    cd multi-lang  (the project root)
    python english_ser_ml.py
"""

# ─────────────────────────────────────────────────────────────
# 0.  IMPORTS
# ─────────────────────────────────────────────────────────────
import os
import warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
import librosa
from pathlib import Path
from collections import Counter
from tqdm import tqdm
from sklearn.metrics import classification_report, confusion_matrix

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks, regularizers
import tensorflow.keras.backend as K
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ─────────────────────────────────────────────────────────────
# 1.  GLOBAL CONFIG
# ─────────────────────────────────────────────────────────────
SEED         = 42
SR           = 16_000
DURATION     = 3.0                              # seconds — pad / trim to this
N_MFCC       = 40
N_MELS       = 128
HOP_LENGTH   = 512
N_FFT        = 2048
MAX_FRAMES   = int(np.ceil(DURATION * SR / HOP_LENGTH))   # ≈ 94 frames

RAVDESS_ROOT = Path("english_ML")               # folder with Actor_01 … Actor_24

FEAT_DIR     = Path("data_ML/english_test/features")
MODEL_DIR    = Path("models_ML/english_test")
RESULTS_DIR  = Path("results_ML/english_test")

TEST_RATIO   = 0.15
VAL_RATIO    = 0.15
EPOCHS       = 100
BATCH_SIZE   = 32
LR           = 3e-4
PATIENCE     = 20

# RAVDESS emotion code → label
RAVDESS_MAP = {
    "01": "neutral",
    "02": "neutral",    # calm → merge into neutral
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",    # will be filtered out below
    "08": "surprised",  # will be filtered out below
}

KEEP_EMOTIONS = {"neutral", "happy", "sad", "angry", "fearful"}

for d in [FEAT_DIR, MODEL_DIR, RESULTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

np.random.seed(SEED)
tf.random.set_seed(SEED)


# ─────────────────────────────────────────────────────────────
# 2.  STEP 1 — SCAN RAVDESS FILES
# ─────────────────────────────────────────────────────────────

def scan_ravdess():
    """
    Walks english_ML/Actor_XX/*.wav  and returns a list of
    {'file_path': str, 'emotion': str, 'speaker_id': str}.
    Only keeps KEEP_EMOTIONS.
    """
    records = []
    if not RAVDESS_ROOT.exists():
        print(f"\n  [!] Folder not found: {RAVDESS_ROOT.resolve()}")
        print("      Place Actor_01 … Actor_24 inside english_ML/")
        return records

    wav_files = sorted(RAVDESS_ROOT.rglob("*.wav"))
    print(f"  Found {len(wav_files)} .wav files under {RAVDESS_ROOT}")

    skipped = 0
    for fpath in wav_files:
        parts = fpath.stem.split("-")
        if len(parts) < 7:
            skipped += 1
            continue
        emo_code   = parts[2]
        speaker_id = f"en_{parts[6]}"
        emotion    = RAVDESS_MAP.get(emo_code)
        if emotion is None or emotion not in KEEP_EMOTIONS:
            skipped += 1
            continue
        records.append({
            "file_path":  str(fpath.resolve()),
            "emotion":    emotion,
            "speaker_id": speaker_id,
        })

    print(f"  Kept   : {len(records)}")
    print(f"  Skipped: {skipped}  (non-target emotions or bad filenames)")
    print(f"  Emotion distribution: {dict(Counter(r['emotion'] for r in records))}")
    return records


# ─────────────────────────────────────────────────────────────
# 3.  STEP 2 — STRATIFIED TRAIN / VAL / TEST SPLIT
# ─────────────────────────────────────────────────────────────

def _speaker_disjoint_split(sub: pd.DataFrame, frac: float, rng: np.random.RandomState):
    """
    Assign whole speakers to one side only, targeted to match `frac` of
    ROWS (not just speaker count) since RAVDESS actors don't all have the
    same clip count after the KEEP_EMOTIONS filter.
    """
    speakers = sub["speaker_id"].unique()
    sizes    = sub.groupby("speaker_id").size()
    shuffled = speakers[rng.permutation(len(speakers))]
    shuffled_sizes = sizes.loc[shuffled].to_numpy()

    target = frac * len(sub)
    right_speakers, running = set(), 0
    for spk, sz in zip(shuffled, shuffled_sizes):
        if running >= target:
            break
        if running == 0 or (target - running) >= sz / 2:
            right_speakers.add(spk)
            running += sz

    is_right = sub["speaker_id"].isin(right_speakers)
    return sub[~is_right], sub[is_right]


def make_splits(records):
    """
    Speaker-disjoint split by actor: whole actors go to one split only,
    so the same voice never appears in both train and test.
    Returns three DataFrames: train_df, val_df, test_df.
    """
    df  = pd.DataFrame(records)
    rng = np.random.RandomState(SEED)

    rest, test = _speaker_disjoint_split(df, TEST_RATIO, rng)

    val_rel = VAL_RATIO / (1.0 - TEST_RATIO)
    train, val = _speaker_disjoint_split(rest, val_rel, rng)

    for name, part in [("TRAIN", train), ("VAL", val), ("TEST", test)]:
        print(f"  {name:5s} ({len(part):4d})  "
              + "  ".join(f"{e}:{n}" for e, n in
                          part["emotion"].value_counts().sort_index().items()))
    return train, val, test


# ─────────────────────────────────────────────────────────────
# 4.  STEP 3 — FEATURE EXTRACTION (same as main pipeline)
# ─────────────────────────────────────────────────────────────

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


def extract_features(y: np.ndarray) -> np.ndarray:
    """
    Returns (MAX_FRAMES, 250):
      MFCC-40 + Delta-40 + Delta2-40 + Mel-128 + Pitch-1 + RMS-1  = 250
    """
    mfcc   = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=N_MFCC,
                                   n_fft=N_FFT, hop_length=HOP_LENGTH)
    delta  = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)

    mel    = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS,
                                             n_fft=N_FFT, hop_length=HOP_LENGTH)
    mel_db = librosa.power_to_db(mel, ref=np.max)

    f0, _, _ = librosa.pyin(y,
                             fmin=librosa.note_to_hz("C2"),
                             fmax=librosa.note_to_hz("C7"),
                             sr=SR, hop_length=HOP_LENGTH)
    f0 = np.nan_to_num(f0, nan=0.0).reshape(1, -1)

    rms = librosa.feature.rms(y=y, hop_length=HOP_LENGTH)

    feat = np.vstack([mfcc, delta, delta2, mel_db, f0, rms]).T  # (frames, 250)

    if feat.shape[0] < MAX_FRAMES:
        feat = np.pad(feat, ((0, MAX_FRAMES - feat.shape[0]), (0, 0)))
    else:
        feat = feat[:MAX_FRAMES]

    return feat.astype(np.float32)


# ─────────────────────────────────────────────────────────────
# 5.  STEP 4 — AUGMENTATION
# ─────────────────────────────────────────────────────────────

def augment_audio(y: np.ndarray) -> np.ndarray:
    """One of: Gaussian noise / speed perturb / pitch shift."""
    choice = np.random.randint(3)
    if choice == 0:
        y = y + np.random.normal(0, 0.005, len(y)).astype(np.float32)
    elif choice == 1:
        rate = np.random.uniform(0.9, 1.1)
        y    = librosa.effects.time_stretch(y, rate=rate)
        tgt  = int(SR * DURATION)
        y    = np.pad(y, (0, max(0, tgt - len(y))))[:tgt]
    else:
        steps = np.random.uniform(-2, 2)
        y     = librosa.effects.pitch_shift(y, sr=SR, n_steps=steps)
    return y.astype(np.float32)


def spec_augment(feat: np.ndarray,
                 time_mask=15, freq_mask=20) -> np.ndarray:
    """SpecAugment: time + frequency masking."""
    feat = feat.copy()
    T, F = feat.shape
    t = np.random.randint(0, time_mask)
    t0 = np.random.randint(0, max(1, T - t))
    feat[t0:t0 + t, :] = 0
    f = np.random.randint(0, freq_mask)
    f0 = np.random.randint(0, max(1, F - f))
    feat[:, f0:f0 + f] = 0
    return feat


# ─────────────────────────────────────────────────────────────
# 6.  BUILD FEATURE .npz FILES
# ─────────────────────────────────────────────────────────────

def process_split(df: pd.DataFrame, emo_enc: dict,
                  augment: bool, label: str) -> tuple:
    X, y_list, files = [], [], []
    errors = 0

    for _, row in tqdm(df.iterrows(), total=len(df), desc=f"  [{label}]"):
        audio = load_fixed(row["file_path"])
        if np.max(np.abs(audio)) < 1e-6:
            errors += 1
            continue

        feat = extract_features(audio)
        if augment:
            feat = spec_augment(feat)

        X.append(feat)
        y_list.append(emo_enc[row["emotion"]])
        files.append(row["file_path"])

        # Augmented copy (train only)
        if augment:
            aug   = augment_audio(audio)
            afeat = spec_augment(extract_features(aug))
            X.append(afeat)
            y_list.append(emo_enc[row["emotion"]])
            files.append(row["file_path"] + "__aug")

    if errors:
        print(f"  [WARN] {errors} unloadable files skipped in {label}.")

    return (np.array(X, dtype=np.float32),
            np.array(y_list, dtype=np.int32),
            files)


def build_features(train_df, val_df, test_df, emo_enc):
    print("\n  Extracting features — this takes a few minutes …")
    splits = {
        "train": (train_df, True),
        "val":   (val_df,   False),
        "test":  (test_df,  False),
    }
    results = {}
    for name, (df, do_aug) in splits.items():
        X, y, files = process_split(df, emo_enc, do_aug, name)
        results[name] = (X, y, files)
        print(f"  {name:5s}: X={X.shape}  labels={Counter(y)}")

    # Z-score normalise (fit on train)
    X_tr   = results["train"][0]
    mean_  = X_tr.mean(axis=(0, 1), keepdims=True)
    std_   = X_tr.std(axis=(0, 1),  keepdims=True) + 1e-8

    for name, (X, y, files) in results.items():
        X_norm = (X - mean_) / std_
        out    = FEAT_DIR / f"{name}_en.npz"
        np.savez_compressed(out, X=X_norm, y=y, files=np.array(files))
        print(f"  Saved {out}")

    np.save(FEAT_DIR / "norm_mean_en.npy", mean_)
    np.save(FEAT_DIR / "norm_std_en.npy",  std_)
    return results, mean_, std_


# ─────────────────────────────────────────────────────────────
# 7.  STEP 5 — MODEL (CRNN + BiGRU, single model for quick test)
# ─────────────────────────────────────────────────────────────

def crnn_block(x, filters, kernel_size, pool_size=2, dropout=0.25):
    x = layers.Conv1D(filters, kernel_size, padding="same",
                      kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    if pool_size > 1:
        x = layers.MaxPooling1D(pool_size)(x)
    x = layers.Dropout(dropout)(x)
    return x


def build_model(input_shape, n_classes):
    """
    Lightweight CRNN + BiGRU.
    Matches the SER architecture in train_ser_ML.py but without the
    Multi-Head Attention layer (faster for a quick English-only test).
    Add attention=True below to enable it.
    """
    inp = keras.Input(shape=input_shape)

    x = crnn_block(inp, filters=64,  kernel_size=7, pool_size=2, dropout=0.2)
    x = crnn_block(x,   filters=128, kernel_size=5, pool_size=2, dropout=0.25)
    x = crnn_block(x,   filters=256, kernel_size=3, pool_size=1, dropout=0.25)

    # Optional: uncomment for Multi-Head Attention (needs x.shape[1] to be fixed)
    # x = layers.MultiHeadAttention(num_heads=4, key_dim=32, dropout=0.2)(x, x)

    x = layers.Bidirectional(
            layers.GRU(128, return_sequences=True, dropout=0.3, recurrent_dropout=0.1))(x)
    x = layers.Bidirectional(
            layers.GRU(64,  return_sequences=False, dropout=0.3))(x)

    x   = layers.Dense(256, activation="relu",
                        kernel_regularizer=regularizers.l2(1e-4))(x)
    x   = layers.Dropout(0.5)(x)
    x   = layers.Dense(128, activation="relu")(x)
    x   = layers.Dropout(0.4)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)

    return keras.Model(inputs=inp, outputs=out, name="CRNN_BiGRU_English")


# ─────────────────────────────────────────────────────────────
# 8.  FOCAL LOSS + CLASS WEIGHTS + MIXUP
# ─────────────────────────────────────────────────────────────

def focal_loss(gamma=2.0, alpha=0.25, label_smoothing=0.1, class_weights=None):
    """class_weights, if given, is a per-class array replacing the flat
    scalar alpha -- see train_ser_ML.py's focal_loss for why this has to
    live inside the loss rather than via model.fit(class_weight=...)."""
    def loss_fn(y_true, y_pred):
        n_cls  = tf.cast(tf.shape(y_true)[-1], tf.float32)
        y_true = y_true * (1 - label_smoothing) + label_smoothing / n_cls
        y_pred = K.clip(y_pred, K.epsilon(), 1.0 - K.epsilon())
        ce     = -y_true * K.log(y_pred)
        if class_weights is not None:
            alpha_vec = alpha * tf.constant(class_weights, dtype=tf.float32)
        else:
            alpha_vec = alpha
        wt     = alpha_vec * y_true * K.pow(1 - y_pred, gamma)
        return K.mean(K.sum(wt * ce, axis=-1))
    return loss_fn


def get_class_weights(y, n_classes):
    counts  = np.bincount(y, minlength=n_classes).astype(float)
    total   = float(len(y))
    weights = total / (n_classes * np.maximum(counts, 1))
    return {i: w for i, w in enumerate(weights)}


def mixup_batch(X, y_oh, alpha=0.4):
    n   = len(X)
    lam = np.maximum(np.random.beta(alpha, alpha, n), 1 - np.random.beta(alpha, alpha, n))
    lam = lam.astype(np.float32)
    idx = np.random.permutation(n)
    Xm  = lam[:,None,None] * X + (1 - lam[:,None,None]) * X[idx]
    ym  = lam[:,None]      * y_oh + (1 - lam[:,None])   * y_oh[idx]
    return Xm, ym


class CosineAnnealLR(callbacks.Callback):
    def __init__(self, lr_max, lr_min=1e-6, T_max=50):
        super().__init__()
        self.lr_max = lr_max; self.lr_min = lr_min; self.T_max = T_max

    def on_epoch_begin(self, epoch, logs=None):
        t  = epoch % self.T_max
        lr = self.lr_min + 0.5*(self.lr_max - self.lr_min)*(1 + np.cos(np.pi*t/self.T_max))
        K.set_value(self.model.optimizer.learning_rate, float(lr))


# ─────────────────────────────────────────────────────────────
# 9.  TRAIN
# ─────────────────────────────────────────────────────────────

def train_model(X_train, y_train, X_val, y_val, n_classes):
    model = build_model(X_train.shape[1:], n_classes)
    model.summary()

    cw = get_class_weights(y_train, n_classes)
    print(f"\n  Class weights: { {k: round(v, 2) for k, v in cw.items()} }")
    cw_arr = [cw[i] for i in range(n_classes)]

    model.compile(
        optimizer=keras.optimizers.Adam(LR),
        loss=focal_loss(gamma=2.0, alpha=0.25, label_smoothing=0.1, class_weights=cw_arr),
        metrics=["accuracy"]
    )

    y_oh     = keras.utils.to_categorical(y_train, n_classes)
    y_val_oh = keras.utils.to_categorical(y_val,   n_classes)

    steps = max(1, len(X_train) // BATCH_SIZE)

    def data_gen():
        while True:
            idx = np.random.permutation(len(X_train))
            for s in range(0, len(X_train), BATCH_SIZE):
                b     = idx[s:s + BATCH_SIZE]
                Xb, yb = mixup_batch(X_train[b], y_oh[b])
                yield Xb, yb

    cb = [
        callbacks.EarlyStopping(
            monitor="val_accuracy", patience=PATIENCE,
            restore_best_weights=True, verbose=1),
        callbacks.ModelCheckpoint(
            filepath=str(MODEL_DIR / "best_english_ser.h5"),
            monitor="val_accuracy", save_best_only=True,
            save_format="h5", verbose=1),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=8,
            min_lr=1e-6, verbose=1),
        CosineAnnealLR(lr_max=LR, lr_min=1e-6, T_max=50),
    ]

    history = model.fit(
        data_gen(),
        steps_per_epoch=steps,
        validation_data=(X_val, y_val_oh),
        epochs=EPOCHS,
        callbacks=cb,
        verbose=1
    )
    return model, history


# ─────────────────────────────────────────────────────────────
# 10.  STEP 6 — EVALUATE + PLOTS
# ─────────────────────────────────────────────────────────────

def evaluate_model(model, X_test, y_test, emotion_labels):
    probs  = model.predict(X_test, verbose=0)
    y_pred = np.argmax(probs, axis=1)

    acc    = np.mean(y_pred == y_test)
    report = classification_report(y_test, y_pred,
                                   target_names=emotion_labels,
                                   output_dict=True, zero_division=0)
    uar    = np.mean([report[e]["recall"]
                      for e in emotion_labels if e in report])

    print(f"\n  ── Test Results ─────────────────────────────────────────")
    print(f"  Accuracy : {acc*100:.1f}%")
    print(f"  UAR      : {uar*100:.1f}%")
    print()
    print(classification_report(y_test, y_pred, target_names=emotion_labels,
                                zero_division=0))

    # Save text report
    rpath = RESULTS_DIR / "english_ser_report.txt"
    with open(rpath, "w") as f:
        f.write("=" * 50 + "\n")
        f.write("  ENGLISH-ONLY SER — TEST RESULTS\n")
        f.write("  Architecture: CRNN + BiGRU\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"  Accuracy : {acc*100:.1f}%\n")
        f.write(f"  UAR      : {uar*100:.1f}%\n\n")
        f.write(classification_report(y_test, y_pred,
                                      target_names=emotion_labels,
                                      zero_division=0))
    print(f"  Report saved -> {rpath}")

    return y_pred, acc, uar


def plot_confusion(y_test, y_pred, labels, acc, uar):
    cm = confusion_matrix(y_test, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax,
                vmin=0, vmax=1)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"English SER — CRNN+BiGRU\nAcc={acc*100:.1f}%  UAR={uar*100:.1f}%")
    plt.tight_layout()
    cpath = RESULTS_DIR / "english_ser_confusion.png"
    plt.savefig(cpath, dpi=150)
    plt.close()
    print(f"  Confusion matrix saved -> {cpath}")


def plot_history(history):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(history.history["accuracy"],     label="train")
    ax1.plot(history.history["val_accuracy"], label="val")
    ax1.set_title("Accuracy"); ax1.legend(); ax1.set_xlabel("Epoch")
    ax2.plot(history.history["loss"],     label="train")
    ax2.plot(history.history["val_loss"], label="val")
    ax2.set_title("Loss"); ax2.legend(); ax2.set_xlabel("Epoch")
    plt.tight_layout()
    hpath = RESULTS_DIR / "english_ser_training_curves.png"
    plt.savefig(hpath, dpi=150)
    plt.close()
    print(f"  Training curves saved -> {hpath}")


# ─────────────────────────────────────────────────────────────
# 11.  MAIN
# ─────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  english_ser_ml.py  —  English-Only SER Test")
    print("  Architecture : CRNN + BiGRU")
    print("  Dataset      : RAVDESS (english_ML/Actor_XX/)")
    print("=" * 60)

    # GPU setup
    gpus = tf.config.list_physical_devices("GPU")
    print(f"\n  GPUs detected: {len(gpus)}")
    if gpus:
        tf.config.experimental.set_memory_growth(gpus[0], True)

    # ── Step 1: Scan audio ────────────────────────────────────
    print("\n" + "─" * 60)
    print("  Step 1 — Scanning RAVDESS audio files")
    print("─" * 60)
    records = scan_ravdess()
    if not records:
        print("\n  [!] No audio found. Check that english_ML/ exists and")
        print("      contains Actor_01 … Actor_24 folders.")
        return

    # Build emotion encoder
    emotions    = sorted({r["emotion"] for r in records})
    emo_enc     = {e: i for i, e in enumerate(emotions)}
    emo_labels  = list(emotions)
    n_classes   = len(emo_labels)
    print(f"\n  Emotion labels ({n_classes}): {emo_labels}")
    print(f"  Encoder:  {emo_enc}")

    # ── Step 2: Split ─────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  Step 2 — Stratified Train / Val / Test Split")
    print("─" * 60)
    train_df, val_df, test_df = make_splits(records)

    # ── Step 3 + 4: Feature extraction + augmentation ─────────
    print("\n" + "─" * 60)
    print("  Steps 3+4 — Feature Extraction & Augmentation")
    print("─" * 60)
    results, mean_, std_ = build_features(train_df, val_df, test_df, emo_enc)
    X_train, y_train, _  = results["train"]
    X_val,   y_val,   _  = results["val"]
    X_test,  y_test,  _  = results["test"]

    print(f"\n  Feature shape per sample : {X_train.shape[1:]}")
    print(f"  Train samples  (with aug): {len(X_train)}")
    print(f"  Val  samples             : {len(X_val)}")
    print(f"  Test samples             : {len(X_test)}")

    # ── Step 5: Train ─────────────────────────────────────────
    print("\n" + "─" * 60)
    print("  Step 5 — Training CRNN + BiGRU Model")
    print(f"  Epochs={EPOCHS}  Batch={BATCH_SIZE}  LR={LR}  Patience={PATIENCE}")
    print("─" * 60)
    model, history = train_model(X_train, y_train, X_val, y_val, n_classes)

    # ── Step 6: Evaluate ──────────────────────────────────────
    print("\n" + "─" * 60)
    print("  Step 6 — Evaluation on Test Set")
    print("─" * 60)
    y_pred, acc, uar = evaluate_model(model, X_test, y_test, emo_labels)
    plot_confusion(y_test, y_pred, emo_labels, acc, uar)
    plot_history(history)

    # ── Summary ───────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("  DONE — English SER Test Complete")
    print(f"  Test Accuracy : {acc*100:.1f}%")
    print(f"  Test UAR      : {uar*100:.1f}%")
    print(f"\n  Outputs:")
    print(f"    Model         -> {MODEL_DIR}/best_english_ser.h5")
    print(f"    Report        -> {RESULTS_DIR}/english_ser_report.txt")
    print(f"    Confusion     -> {RESULTS_DIR}/english_ser_confusion.png")
    print(f"    Train curves  -> {RESULTS_DIR}/english_ser_training_curves.png")
    print("\n  If accuracy looks good, run the full pipeline:")
    print("    python preprocess_ML.py  →  balance_ML.py  →  ...")
    print("=" * 60)


if __name__ == "__main__":
    main()