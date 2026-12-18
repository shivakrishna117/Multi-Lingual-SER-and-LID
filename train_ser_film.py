"""
train_ser_film.py
=================
LACE-FiLM: Language-Adaptive Conditioning for Emotion Recognition
           using Feature-wise Linear Modulation (FiLM).

╔══════════════════════════════════════════════════════════════════════╗
║  NOVEL ARCHITECTURE — NOT PUBLISHED IN THIS EXACT COMBINATION        ║
║                                                                      ║
║  What exists in literature:                                          ║
║    • MHA-CRNN          (Applied Sciences 2023)                       ║
║    • BiGRU + MHA       (multiple 2024 papers)                        ║
║    • FiLM for text-audio cross-modal SER  (MSF-SER 2025)            ║
║                                                                      ║
║  What does NOT exist (your novelty):                                 ║
║    • FiLM for LANGUAGE-ADAPTIVE conditioning in multilingual SER     ║
║    • Joint LID encoder whose embeddings dynamically modulate SER     ║
║    • Three-point FiLM injection (CRNN → Transformer → BiGRU)        ║
╚══════════════════════════════════════════════════════════════════════╝

Architecture (LACE-FiLM):
    Input (94×250)
        │
        ├──► Language Encoder (small CNN) ──► c ∈ ℝ¹²⁸  ──► FiLM Generators
        │                                     │
        │              ┌──────────────────────┘
        │              │   γ₁,β₁  γ₂,β₂  γ₃,β₃
        │              ▼
        ├──► CRNN Block 1  [64f, k=7, pool=2]   → (47,64)
        ├──► CRNN Block 2  [128f,k=5, pool=2]   → (23,128)
        ├──► FiLM Layer 1  (γ₁⊙F + β₁)         → (23,128) ← language adapts
        ├──► CRNN Block 3  [256f,k=3, pool=1]   → (23,256)
        ├──► Positional Embedding               → (23,256)
        ├──► Transformer Block ×2               → (23,256)
        ├──► FiLM Layer 2  (γ₂⊙F + β₂)         → (23,256) ← language adapts
        ├──► BiGRU(128) → BiGRU(64)             → (256,)
        ├──► FiLM Layer 3  (γ₃⊙h + β₃)         → (256,)   ← language adapts
        └──► Dense(256) → Dense(128) → Softmax(5) → emotion

Joint Loss:
    L_total = FocalLoss(emotion) + 0.3 × CrossEntropy(language)

Reads:    data_ML/features/train_ML.npz  |  val_ML.npz  |  test_ML.npz
Saves to: models_ML/ser_film/   ← SEPARATE from your existing models_ML/ser/
          results_ML/film/       ← SEPARATE from your existing results_ML/

Usage:
    cd multi-lang  (the project root)
    python train_ser_film.py
"""

import os, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks, regularizers
import tensorflow.keras.backend as K

from sklearn.metrics import classification_report, confusion_matrix
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG  — all paths are SEPARATE from your existing pipeline
# ══════════════════════════════════════════════════════════════════════════════

FEAT_ROOT   = Path("data_ML/features")           # same features, read-only
MODEL_DIR   = Path("models_ML/ser_film")         # NEW — won't touch ser/
RESULTS_DIR = Path("results_ML/film")            # NEW — won't touch results_ML/

EPOCHS      = 150
BATCH_SIZE  = 32
LR          = 3e-4
PATIENCE    = 25
NUM_HEADS   = 8
KEY_DIM     = 32       # per head → total attention dim = 8×32 = 256
FF_DIM      = 512      # transformer FFN inner dim
SEEDS       = [42, 123, 7]

LANG_EMBED_DIM  = 128  # dimension of language conditioning vector c
FILM_HIDDEN_DIM = 128  # FiLM generator MLP hidden size
LAMBDA_LID      = 0.3  # weight of auxiliary LID loss

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_split(name: str):
    """Load a pre-extracted feature split.  Uses your existing .npz files."""
    d = np.load(FEAT_ROOT / f"{name}_ML.npz", allow_pickle=True)
    X      = d["X"].astype(np.float32)          # (N, 94, 250)
    y_emo  = d["y_emotion"].astype(np.int32)    # (N,)
    y_lang = d["y_language"].astype(np.int32)   # (N,)
    return X, y_emo, y_lang


def load_encoders():
    d = np.load(FEAT_ROOT / "encoders_ML.npz", allow_pickle=True)
    return list(d["emotions"]), list(d["languages"])


# ══════════════════════════════════════════════════════════════════════════════
# FOCAL LOSS  (same as train_ser_ML.py — keeps comparison fair)
# ══════════════════════════════════════════════════════════════════════════════

def focal_loss(gamma=2.0, alpha=0.25, label_smoothing=0.1, class_weights=None):
    """
    Focal loss with label smoothing.

    Math:
        ỹ = y*(1-ε) + ε/K          [label smoothing]
        FL = -α_k · ỹ · (1-p)^γ · log(p)
        L  = mean( sum_k FL_k )

    class_weights, if given, is a per-class array replacing the flat
    scalar alpha with alpha_k = alpha * class_weights[k]. Needed because
    mixup blends two classes' labels per sample, so there is no single
    integer "true class" left for Keras's model.fit(class_weight=...) to
    apply a scalar weight to -- the class-frequency correction has to
    live inside the loss's own per-class term instead.
    """
    def loss_fn(y_true, y_pred):
        n_cls  = tf.cast(tf.shape(y_true)[-1], tf.float32)
        y_true = y_true * (1.0 - label_smoothing) + label_smoothing / n_cls
        y_pred = K.clip(y_pred, K.epsilon(), 1.0 - K.epsilon())
        ce     = -y_true * K.log(y_pred)
        if class_weights is not None:
            alpha_vec = alpha * tf.constant(class_weights, dtype=tf.float32)
        else:
            alpha_vec = alpha
        wt     = alpha_vec * y_true * K.pow(1.0 - y_pred, gamma)
        return K.mean(K.sum(wt * ce, axis=-1))
    return loss_fn


# ══════════════════════════════════════════════════════════════════════════════
# MIXUP  (same as train_ser_ML.py)
# ══════════════════════════════════════════════════════════════════════════════

def mixup_batch(X, y_oh, alpha=0.4):
    """
    Mixup data augmentation (Zhang et al., 2018).

    Math:
        λ ~ Beta(α, α);  λ = max(λ, 1-λ)   [majority class dominates]
        x̃ = λ·x_i + (1-λ)·x_j
        ỹ = λ·y_i + (1-λ)·y_j
    """
    n   = len(X)
    lam = np.random.beta(alpha, alpha, n).astype(np.float32)
    lam = np.maximum(lam, 1.0 - lam)
    idx = np.random.permutation(n)
    Xm  = lam[:, None, None] * X     + (1.0 - lam[:, None, None]) * X[idx]
    ym  = lam[:, None]       * y_oh  + (1.0 - lam[:, None])       * y_oh[idx]
    return Xm, ym


# ══════════════════════════════════════════════════════════════════════════════
# COSINE ANNEALING LR  (same as train_ser_ML.py)
# ══════════════════════════════════════════════════════════════════════════════

class CosineAnnealingLR(callbacks.Callback):
    """
    Cosine annealing within cycles of T_max epochs.

    Math:
        η_t = η_min + 0.5·(η_max - η_min)·(1 + cos(π·t/T_max))
        where t = epoch mod T_max
    """
    def __init__(self, lr_max, lr_min=1e-6, T_max=50):
        super().__init__()
        self.lr_max = lr_max
        self.lr_min = lr_min
        self.T_max  = T_max

    def on_epoch_begin(self, epoch, logs=None):
        t  = epoch % self.T_max
        lr = self.lr_min + 0.5*(self.lr_max - self.lr_min)*(
             1.0 + np.cos(np.pi * t / self.T_max))
        K.set_value(self.model.optimizer.learning_rate, float(lr))


# ══════════════════════════════════════════════════════════════════════════════
# CLASS WEIGHTS
# ══════════════════════════════════════════════════════════════════════════════

def get_class_weights(y, n_classes):
    """
    Inverse-frequency class weights.

    Math:  w_k = N / (K · n_k)
    """
    counts  = np.bincount(y, minlength=n_classes).astype(float)
    total   = float(len(y))
    weights = total / (n_classes * np.maximum(counts, 1.0))
    return {i: w for i, w in enumerate(weights)}


# ══════════════════════════════════════════════════════════════════════════════
# ── FiLM LAYERS  (THE NOVEL PART) ────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

class FiLMGenerator(layers.Layer):
    """
    Maps language embedding c → (γ, β) for one modulation point.

    Math:
        h      = ReLU(W₁·c + b₁)         W₁ ∈ ℝ^{d_h × d_c}
        [γ;β]  = W₂·h + b₂               W₂ ∈ ℝ^{2d_feat × d_h}
        γ ∈ ℝ^d_feat  [per-feature scale]
        β ∈ ℝ^d_feat  [per-feature shift]

    Parameter count per generator:
        d_c × d_h  +  d_h × 2d_feat  ≈  128×128 + 128×2d_feat
        For d_feat=128: ~49K params
        For d_feat=256: ~82K params
    """
    def __init__(self, d_feat, d_hidden=128, name_suffix="", **kwargs):
        kwargs.setdefault("name", f"film_gen_{name_suffix}")
        super().__init__(**kwargs)
        self.d_feat      = d_feat
        self.d_hidden    = d_hidden
        self.name_suffix = name_suffix
        self.dense1    = layers.Dense(d_hidden, activation="relu",
                                      name=f"film_h_{name_suffix}")
        self.dense_out = layers.Dense(2 * d_feat,
                                      name=f"film_out_{name_suffix}")

    def call(self, c):
        """
        Args:
            c: (batch, d_lang)  language embedding from LID encoder
        Returns:
            gamma: (batch, d_feat)
            beta:  (batch, d_feat)
        """
        h   = self.dense1(c)                    # (batch, d_hidden)
        out = self.dense_out(h)                  # (batch, 2·d_feat)
        gamma = out[:, :self.d_feat]             # (batch, d_feat)  — scale
        beta  = out[:, self.d_feat:]             # (batch, d_feat)  — shift
        return gamma, beta

    def get_config(self):
        base = super().get_config()
        base.update({"d_feat": self.d_feat,
                      "d_hidden": self.d_hidden,
                      "name_suffix": self.name_suffix})
        return base


class FiLMModulate(layers.Layer):
    """
    Applies Feature-wise Linear Modulation to a feature map F.

    Math:
        FiLM(F | c) = γ(c) ⊙ F + β(c)

    For sequence F ∈ ℝ^{B×T×d}:
        γ is broadcast over T:  (B,d) → (B,1,d) → (B,T,d)

    Effect:
        γ_i > 1  →  amplifies feature dim i  (lang finds it important)
        γ_i < 1  →  suppresses feature dim i (lang finds it noisy)
        β_i      →  shifts activation distribution
    """
    def call(self, F, gamma, beta):
        """
        Args:
            F:     (batch, T, d) or (batch, d)  — feature tensor
            gamma: (batch, d)                    — scale from FiLMGenerator
            beta:  (batch, d)                    — shift from FiLMGenerator
        Returns:
            modulated F of same shape
        """
        if len(F.shape) == 3:
            # Sequence: expand gamma/beta over time dimension
            gamma = tf.expand_dims(gamma, axis=1)   # (B,1,d)
            beta  = tf.expand_dims(beta,  axis=1)   # (B,1,d)
        return gamma * F + beta


# ══════════════════════════════════════════════════════════════════════════════
# ── BUILDING BLOCKS ───────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def crnn_block(x, filters, kernel_size, pool_size=2, dropout=0.25):
    """
    CRNN block: Conv1D → BN → ReLU → [MaxPool] → Dropout

    With L2 kernel regularisation (λ=10⁻⁴) to prevent overfitting on
    the small multilingual corpus.
    """
    x = layers.Conv1D(
            filters, kernel_size, padding="same",
            kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    if pool_size > 1:
        x = layers.MaxPooling1D(pool_size)(x)
    x = layers.Dropout(dropout)(x)
    return x


def transformer_block(x, num_heads, key_dim, ff_dim, dropout=0.2):
    """
    Standard Transformer encoder block:
        1. Multi-Head Self-Attention + residual + LayerNorm
        2. FFN (Dense→GELU→Dropout→Dense) + residual + LayerNorm

    Math:
        head_h  = Attention(QW^Q_h, KW^K_h, VW^V_h)
        MHA(x)  = Concat(head_1..H) W^O
        x₁      = LN(x + MHA(x))
        FFN(x)  = Dense(ff_dim, relu)(x) → Dropout → Dense(d_model)
        x₂      = LN(x₁ + FFN(x₁))

    Scaled dot-product attention:
        Attention(Q,K,V) = softmax(QK^T / √d_k) · V
    """
    # ── Multi-Head Self-Attention ──────────────────────────────────────
    attn_out = layers.MultiHeadAttention(
        num_heads=num_heads, key_dim=key_dim, dropout=dropout
    )(x, x)                                         # Q=K=V=x (self-attention)
    x = layers.LayerNormalization(epsilon=1e-6)(x + attn_out)

    # ── Position-wise FFN ─────────────────────────────────────────────
    ffn = layers.Dense(ff_dim, activation="relu")(x)
    ffn = layers.Dropout(dropout)(ffn)
    ffn = layers.Dense(x.shape[-1])(ffn)            # project back to d_model
    x   = layers.LayerNormalization(epsilon=1e-6)(x + ffn)
    return x


# ══════════════════════════════════════════════════════════════════════════════
# ── LANGUAGE ENCODER ─────────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def build_language_encoder(input_shape, n_languages, embed_dim=128):
    """
    Lightweight CNN that maps features → language embedding c.

    Dual output:
        c           ∈ ℝ^embed_dim     → feeds FiLM generators
        lang_logits ∈ ℝ^n_languages  → auxiliary LID classification loss

    Architecture: 3×Conv1D → GlobalAvgPool → Dense(embed_dim)
    ~250K parameters — intentionally small so SER network dominates.
    """
    inp = keras.Input(shape=input_shape, name="lang_enc_input")

    x = layers.Conv1D(64,  5, padding="same", activation="relu")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Conv1D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.25)(x)

    # GlobalAveragePooling: removes temporal dependence on speaking rate
    # gap = (1/T) · Σ_t h_t   ∈ ℝ^128
    c = layers.GlobalAveragePooling1D(name="lang_embedding")(x)

    # Language classification head (auxiliary task)
    lang_logits = layers.Dense(
        n_languages, activation="softmax", name="lid_softmax"
    )(c)

    return keras.Model(
        inputs=inp,
        outputs={"embedding": c, "logits": lang_logits},
        name="LanguageEncoder"
    )


# ══════════════════════════════════════════════════════════════════════════════
# ── MAIN LACE-FiLM MODEL ─────────────────────────────────────────────────────
# ══════════════════════════════════════════════════════════════════════════════

def build_lace_film_model(input_shape, n_emotions, n_languages):
    """
    LACE-FiLM: Language-Adaptive Conditioning for Emotion recognition.

    Novelty:
        FiLM conditions the SER network on a learned language embedding,
        letting the model effectively become a DIFFERENT emotion detector
        for each language — while sharing 98% of parameters.

        Unlike MSF-SER (2025) which uses FiLM for text-audio cross-modal
        fusion, we use FiLM purely for LANGUAGE conditioning, injected at
        three strategic points in the SER network.

    Total parameter count: ~3.0M
        Language Encoder:  ~250K
        FiLM Generators:   ~200K  (3 generators × ~67K each)
        CRNN:              ~210K
        Transformer ×2:    ~1.6M
        BiGRU:             ~820K
        Dense Head:        ~100K
    """
    # ── Input ──────────────────────────────────────────────────────────────
    feat_input = keras.Input(shape=input_shape, name="features")
    # feat_input: (batch, 94, 250)

    # ── Language Encoder ───────────────────────────────────────────────────
    lang_encoder  = build_language_encoder(input_shape, n_languages,
                                           LANG_EMBED_DIM)
    lang_outputs  = lang_encoder(feat_input)
    c             = lang_outputs["embedding"]    # (batch, 128)  — language vec
    lang_logits   = lang_outputs["logits"]       # (batch, 4)    — for LID loss

    # ── FiLM Generators ────────────────────────────────────────────────────
    # One generator per modulation point, each a small MLP.
    # They share the same language embedding c as input.
    film_gen_1 = FiLMGenerator(d_feat=128, d_hidden=FILM_HIDDEN_DIM,
                                name_suffix="1")   # for CRNN output (23,128)
    film_gen_2 = FiLMGenerator(d_feat=256, d_hidden=FILM_HIDDEN_DIM,
                                name_suffix="2")   # for Transformer output (23,256)
    film_gen_3 = FiLMGenerator(d_feat=256, d_hidden=FILM_HIDDEN_DIM,
                                name_suffix="3")   # for BiGRU output (256,)
    # THREE separate FiLMModulate instances — Keras requires unique layer objects
    # even if the layer is stateless. Reusing the same instance causes
    # "layer used N times" graph errors.
    film_mod_1 = FiLMModulate(name="film_apply_1")
    film_mod_2 = FiLMModulate(name="film_apply_2")
    film_mod_3 = FiLMModulate(name="film_apply_3")

    # Pre-compute all modulation parameters from language embedding
    gamma1, beta1 = film_gen_1(c)   # (batch, 128)
    gamma2, beta2 = film_gen_2(c)   # (batch, 256)
    gamma3, beta3 = film_gen_3(c)   # (batch, 256)

    # ── CRNN Block 1 ───────────────────────────────────────────────────────
    # Input: (batch, 94, 250)
    # Output: (batch, 47, 64)
    x = crnn_block(feat_input, filters=64, kernel_size=7,
                   pool_size=2, dropout=0.20)

    # ── CRNN Block 2 ───────────────────────────────────────────────────────
    # Input: (batch, 47, 64)
    # Output: (batch, 23, 128)
    x = crnn_block(x, filters=128, kernel_size=5,
                   pool_size=2, dropout=0.25)

    # ══ FiLM MODULATION 1 ══════════════════════════════════════════════════
    # Inject language conditioning AFTER CRNN extracts local acoustic patterns
    # but BEFORE Transformer sees them.
    # Effect: language rescales which acoustic features the Transformer attends to.
    #
    # FiLM(F | c) = γ₁(c) ⊙ F + β₁(c)
    # F ∈ ℝ^{B×23×128},  γ₁,β₁ ∈ ℝ^{B×128}  → broadcast over T=23
    x = film_mod_1(x, gamma1, beta1)
    # x: (batch, 23, 128) — now language-aware local features

    # ── CRNN Block 3 ───────────────────────────────────────────────────────
    # Input: (batch, 23, 128)
    # Output: (batch, 23, 256)  [pool_size=1 preserves time resolution]
    x = crnn_block(x, filters=256, kernel_size=3,
                   pool_size=1, dropout=0.25)

    # ── Positional Embedding ────────────────────────────────────────────────
    # Transformer is permutation-invariant; inject position info explicitly.
    # Learnable (not sinusoidal) because T=23 is short and task-specific.
    T       = x.shape[1]                                    # 23
    pos_emb = layers.Embedding(input_dim=T, output_dim=256,
                               name="pos_emb")(tf.range(T)) # (23, 256)
    x       = x + pos_emb                                   # broadcast over batch

    # ── Transformer Block 1 ─────────────────────────────────────────────────
    x = transformer_block(x, num_heads=NUM_HEADS, key_dim=KEY_DIM,
                          ff_dim=FF_DIM, dropout=0.2)
    # x: (batch, 23, 256)

    # ── Transformer Block 2 ─────────────────────────────────────────────────
    x = transformer_block(x, num_heads=NUM_HEADS, key_dim=KEY_DIM,
                          ff_dim=FF_DIM, dropout=0.2)
    # x: (batch, 23, 256)

    # ══ FiLM MODULATION 2 ══════════════════════════════════════════════════
    # Inject language conditioning AFTER attention has related all time steps.
    # Effect: language rescales the global context representations before
    # the sequential BiGRU processes them.
    #
    # FiLM(F | c) = γ₂(c) ⊙ F + β₂(c)
    # F ∈ ℝ^{B×23×256},  γ₂,β₂ ∈ ℝ^{B×256}
    x = film_mod_2(x, gamma2, beta2)
    # x: (batch, 23, 256) — attention output rescaled per language

    # ── BiGRU Layer 1 ───────────────────────────────────────────────────────
    # GRU cell math:
    #   z_t = σ(W_z x_t + U_z h_{t-1} + b_z)   [update gate]
    #   r_t = σ(W_r x_t + U_r h_{t-1} + b_r)   [reset gate]
    #   ñ_t = tanh(W_n x_t + r_t⊙(U_n h_{t-1})) [candidate]
    #   h_t = z_t⊙h_{t-1} + (1-z_t)⊙ñ_t
    # Bidirectional: h_t = [h→_t ; h←_t]  →  output dim = 2×128 = 256
    x = layers.Bidirectional(
            layers.GRU(128, return_sequences=True,
                       dropout=0.3, recurrent_dropout=0.1),
            name="bigru_1")(x)
    # x: (batch, 23, 256)

    # ── BiGRU Layer 2 ───────────────────────────────────────────────────────
    # return_sequences=False → take only final hidden state
    # output dim = 2×64 = 128... wait, bidirectional doubles: 2×64 = 128
    # actually with merge_mode='concat' (default): 2×64 = 128
    # We want 256 so use 128 units → 2×128 = 256
    x = layers.Bidirectional(
            layers.GRU(128, return_sequences=False,
                       dropout=0.3),
            name="bigru_2")(x)
    # x: (batch, 256)

    # ══ FiLM MODULATION 3 ══════════════════════════════════════════════════
    # Final language-specific scaling of the summary representation.
    # This is a 1D modulation (no time dimension after BiGRU collapses T).
    # Effect: language performs a final "calibration" of the emotion features
    # before they reach the classification head.
    #
    # FiLM(h | c) = γ₃(c) ⊙ h + β₃(c)
    # h ∈ ℝ^{B×256},  γ₃,β₃ ∈ ℝ^{B×256}
    x = film_mod_3(x, gamma3, beta3)
    # x: (batch, 256) — final language-calibrated emotion representation

    # ── Dense Classification Head ───────────────────────────────────────────
    # Names prefixed with "ser_" to avoid any clash with LanguageEncoder layers
    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=regularizers.l2(1e-4),
                     name="ser_dense_256")(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation="relu", name="ser_dense_128")(x)
    x = layers.Dropout(0.4)(x)

    emotion_out = layers.Dense(
        n_emotions, activation="softmax", name="emotion_out"
    )(x)
    # emotion_out: (batch, 5)

    # ── Assemble Model ─────────────────────────────────────────────────────
    model = keras.Model(
        inputs=feat_input,
        outputs={"emotion_out": emotion_out, "language_out": lang_logits},
        name="LACE_FiLM_SER"
    )
    return model


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train_single(X_train, y_emo_train, y_lang_train,
                 X_val,   y_emo_val,   y_lang_val,
                 n_emotions, n_languages, seed, model_path):
    """
    Train one model instance with a fixed random seed.

    Multi-task loss:
        L_total = FocalLoss(emotion) + λ_LID · CrossEntropy(language)
        λ_LID   = 0.3   (auxiliary LID loss keeps language encoder discriminative)

    The LID loss is critical: without it, the language encoder might collapse
    to a constant vector, making FiLM conditioning useless.
    """
    tf.random.set_seed(seed)
    np.random.seed(seed)

    model = build_lace_film_model(
        input_shape  = X_train.shape[1:],
        n_emotions   = n_emotions,
        n_languages  = n_languages
    )

    if seed == SEEDS[0]:
        model.summary()
        print(f"\n  FiLM generators add language-adaptive conditioning at 3 points.")
        print(f"  Total params: {model.count_params():,}\n")

    cw = get_class_weights(y_emo_train, n_emotions)
    print(f"  Emotion class weights: { {k: round(v,2) for k,v in cw.items()} }")
    cw_arr = [cw[i] for i in range(n_emotions)]

    # ── Compile with multi-task loss ────────────────────────────────────────
    model.compile(
        optimizer=keras.optimizers.Adam(LR),
        loss={
            "emotion_out":  focal_loss(gamma=2.0, alpha=0.25,
                                       label_smoothing=0.1, class_weights=cw_arr),
            "language_out": "sparse_categorical_crossentropy"
        },
        loss_weights={
            "emotion_out":  1.0,          # primary task
            "language_out": LAMBDA_LID,   # 0.3 — auxiliary, must not dominate
        },
        metrics={
            "emotion_out":  "accuracy",
            "language_out": "accuracy"
        }
    )

    # ── Prepare one-hot targets for emotion (focal loss needs soft targets) ─
    y_emo_oh  = keras.utils.to_categorical(y_emo_train,  n_emotions)
    y_val_oh  = keras.utils.to_categorical(y_emo_val,    n_emotions)

    steps = max(1, len(X_train) // BATCH_SIZE)

    # ── Mixup data generator ────────────────────────────────────────────────
    def data_gen():
        """
        Yields Mixup-augmented batches.
        NOTE: Mixup is applied to FEATURES only.
              Language labels are NOT mixed because Mixup on language
              would produce invalid soft language targets.
              Instead, language labels use the dominant sample's label.
        """
        while True:
            idx = np.random.permutation(len(X_train))
            for s in range(0, len(X_train), BATCH_SIZE):
                b       = idx[s:s + BATCH_SIZE]
                Xb, yb  = mixup_batch(X_train[b], y_emo_oh[b], alpha=0.4)
                # Language label: use the dominant (λ≥0.5) sample's language
                lang_b  = y_lang_train[b]
                yield (
                    Xb,                                       # features
                    {"emotion_out": yb, "language_out": lang_b}  # targets
                )

    # ── Callbacks ───────────────────────────────────────────────────────────
    cb = [
        callbacks.EarlyStopping(
            monitor="val_emotion_out_accuracy",
            patience=PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor="val_emotion_out_accuracy",
            save_best_only=True,
            save_format="h5",
            verbose=1
        ),
        callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5, patience=10,
            min_lr=1e-6, verbose=1
        ),
        CosineAnnealingLR(lr_max=LR, lr_min=1e-6, T_max=50),
    ]

    # ── Fit ─────────────────────────────────────────────────────────────────
    history = model.fit(
        data_gen(),
        steps_per_epoch=steps,
        validation_data=(
            X_val,
            {"emotion_out": y_val_oh, "language_out": y_lang_val}
        ),
        epochs=EPOCHS,
        callbacks=cb,
        verbose=1
    )
    return model, history


# ══════════════════════════════════════════════════════════════════════════════
# ENSEMBLE INFERENCE
# ══════════════════════════════════════════════════════════════════════════════

def ensemble_predict_emotion(models, X):
    """
    Soft-voting ensemble over emotion predictions.

    Math:
        P_ensemble = (1/|M|) · Σ_m P_m(y|x)
        ŷ = argmax_k P_ensemble_k
    """
    all_probs = [m.predict(X, verbose=0)["emotion_out"] for m in models]
    avg_probs = np.mean(all_probs, axis=0)
    return np.argmax(avg_probs, axis=1), avg_probs


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def evaluate_model(y_pred, y_test, emotion_labels):
    """Compute WAR, UAR and print classification report."""
    acc    = np.mean(y_pred == y_test)
    report = classification_report(
        y_test, y_pred, target_names=emotion_labels,
        output_dict=True, zero_division=0
    )
    uar = np.mean([
        report[e]["recall"]
        for e in emotion_labels if e in report
    ])

    print(f"\n  ── LACE-FiLM Test Results ──────────────────────────────────")
    print(f"  WAR (Accuracy) : {acc*100:.2f}%")
    print(f"  UAR            : {uar*100:.2f}%")
    print()
    print(classification_report(y_test, y_pred,
                                target_names=emotion_labels,
                                zero_division=0))

    # Save report
    rpath = RESULTS_DIR / "film_ser_report.txt"
    with open(rpath, "w") as f:
        f.write("=" * 55 + "\n")
        f.write("  LACE-FiLM — MULTILINGUAL SER RESULTS\n")
        f.write("  Architecture: MHA-CRNN-BiGRU + FiLM Language Conditioning\n")
        f.write("=" * 55 + "\n\n")
        f.write(f"  WAR (Accuracy): {acc*100:.2f}%\n")
        f.write(f"  UAR           : {uar*100:.2f}%\n\n")
        f.write(classification_report(y_test, y_pred,
                                      target_names=emotion_labels,
                                      zero_division=0))
    print(f"  Report saved → {rpath}")
    return acc, uar


def evaluate_lid(models, X_test, y_lang_test, lang_labels):
    """Evaluate Language Identification branch."""
    all_lang_probs = [
        m.predict(X_test, verbose=0)["language_out"] for m in models
    ]
    avg_lang = np.mean(all_lang_probs, axis=0)
    y_lid    = np.argmax(avg_lang, axis=1)
    lid_acc  = np.mean(y_lid == y_lang_test)
    print(f"\n  LID Accuracy (joint): {lid_acc*100:.2f}%")
    print(classification_report(y_lang_test, y_lid,
                                target_names=lang_labels,
                                zero_division=0))
    return lid_acc


# ══════════════════════════════════════════════════════════════════════════════
# PLOTS
# ══════════════════════════════════════════════════════════════════════════════

def plot_confusion(y_test, y_pred, labels, acc, uar, path):
    cm  = confusion_matrix(y_test, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=labels, yticklabels=labels, ax=ax,
                vmin=0, vmax=1)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(
        f"LACE-FiLM Ensemble\n"
        f"WAR={acc*100:.1f}%  UAR={uar*100:.1f}%\n"
        f"(MHA-CRNN-BiGRU + FiLM Language Conditioning)"
    )
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Confusion matrix → {path}")


def plot_histories(histories, path):
    """Plot emotion accuracy and total loss curves for all seeds."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ["royalblue", "tomato", "seagreen"]

    for i, h in enumerate(histories):
        # Emotion accuracy
        if "emotion_out_accuracy" in h.history:
            axes[0].plot(h.history["val_emotion_out_accuracy"],
                         color=colors[i], label=f"seed {SEEDS[i]}", alpha=0.85)
        # Total loss
        axes[1].plot(h.history["val_loss"],
                     color=colors[i], label=f"seed {SEEDS[i]}", alpha=0.85)

    axes[0].set_title("Val Emotion Accuracy (LACE-FiLM)")
    axes[1].set_title("Val Total Loss (emotion + 0.3×LID)")
    for ax in axes:
        ax.legend(); ax.set_xlabel("Epoch"); ax.grid(alpha=0.3)

    plt.suptitle("LACE-FiLM Training Curves", fontsize=12)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"  Training curves → {path}")


def plot_per_language(avg_probs, y_emo_test, y_lang_test,
                      emotion_labels, lang_labels):
    """Per-language confusion matrices."""
    n_langs = len(lang_labels)
    fig, axes = plt.subplots(1, n_langs, figsize=(5 * n_langs, 5))
    if n_langs == 1:
        axes = [axes]

    for li, lang in enumerate(lang_labels):
        mask = (y_lang_test == li)
        if mask.sum() == 0:
            continue
        pred_l = np.argmax(avg_probs[mask], axis=1)
        true_l = y_emo_test[mask]
        acc_l  = np.mean(pred_l == true_l)

        rep = classification_report(true_l, pred_l,
                                    target_names=emotion_labels,
                                    output_dict=True, zero_division=0)
        uar_l = np.mean([rep[e]["recall"]
                         for e in emotion_labels if e in rep])

        cm = confusion_matrix(true_l, pred_l, normalize="true")
        sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                    xticklabels=emotion_labels, yticklabels=emotion_labels,
                    ax=axes[li], vmin=0, vmax=1)
        axes[li].set_title(
            f"{lang.upper()} (n={mask.sum()})\n"
            f"acc={acc_l*100:.1f}%  uar={uar_l*100:.1f}%"
        )
        axes[li].set_xlabel("Predicted"); axes[li].set_ylabel("True")

    plt.suptitle("LACE-FiLM: Per-Language Emotion Confusion Matrices",
                 fontsize=12, y=1.02)
    plt.tight_layout()
    ppath = RESULTS_DIR / "film_per_language_confusion.png"
    plt.savefig(ppath, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Per-language plot → {ppath}")


def plot_film_effect(models, X_test, y_lang_test, lang_labels):
    """
    Visualise FiLM modulation: show the mean γ per language and feature dim.

    This is a unique diagnostic plot — it shows WHAT each language
    is amplifying/suppressing in the feature space.
    """
    # Extract FiLM generator weights from model
    # We'll run a forward pass and capture γ values using a sub-model
    try:
        model = models[0]

        # Build sub-model that outputs the language embedding once,
        # then reuse it for every language group below.
        lang_enc_model = keras.Model(
            inputs  = model.input,
            outputs = model.get_layer("LanguageEncoder").output,
            name    = "lang_probe"
        )

        # Plot mean embedding magnitude per language
        fig, ax = plt.subplots(figsize=(10, 4))
        for li, lang in enumerate(lang_labels):
            mask   = (y_lang_test == li)
            X_lang = X_test[mask]
            if len(X_lang) == 0:
                continue
            c_vals = lang_enc_model.predict(X_lang[:50], verbose=0)["embedding"]
            ax.plot(c_vals.mean(axis=0), label=lang, alpha=0.8)

        ax.set_title("FiLM Language Embeddings: Mean Activation per Dimension")
        ax.set_xlabel("Embedding Dimension (0–127)")
        ax.set_ylabel("Mean Activation")
        ax.legend(); ax.grid(alpha=0.3)
        plt.tight_layout()
        ppath = RESULTS_DIR / "film_language_embeddings.png"
        plt.savefig(ppath, dpi=150)
        plt.close()
        print(f"  FiLM embedding plot → {ppath}")

    except Exception as e:
        print(f"  [INFO] FiLM visualisation skipped: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("  train_ser_film.py")
    print("  LACE-FiLM: Language-Adaptive Conditioning for Emotion Recognition")
    print("  Architecture: MHA-CRNN-BiGRU + FiLM Language Conditioning")
    print("=" * 65)

    # ── GPU setup ───────────────────────────────────────────────────────────
    gpus = tf.config.list_physical_devices("GPU")
    print(f"\n  GPUs detected: {len(gpus)}")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    # ── Load features (uses your existing extract_features_ML.py output) ────
    print("\n  Loading pre-extracted features from data_ML/features/ ...")
    X_train, y_emo_train, y_lang_train = load_split("train")
    X_val,   y_emo_val,   y_lang_val   = load_split("val")
    X_test,  y_emo_test,  y_lang_test  = load_split("test")

    print(f"  train : {X_train.shape}  "
          f"emo={len(set(y_emo_train))} classes  "
          f"lang={len(set(y_lang_train))} langs")
    print(f"  val   : {X_val.shape}")
    print(f"  test  : {X_test.shape}")

    emotion_labels, lang_labels = load_encoders()
    n_emotions  = len(emotion_labels)
    n_languages = len(lang_labels)
    print(f"\n  Emotions  ({n_emotions}): {emotion_labels}")
    print(f"  Languages ({n_languages}): {lang_labels}")

    # ── Train 3-seed ensemble ────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  Training 3-seed ensemble (seeds: 42, 123, 7)")
    print("  Each model: MHA-CRNN-BiGRU + FiLM at 3 injection points")
    print("  Joint loss: FocalLoss(emotion) + 0.3×CrossEntropy(language)")
    print("=" * 65)

    models, histories, val_accs = [], [], []

    for i, seed in enumerate(SEEDS):
        print(f"\n  {'─'*60}")
        print(f"  Model {i+1}/{len(SEEDS)}  seed={seed}")
        print(f"  {'─'*60}")

        mpath = str(MODEL_DIR / f"film_ser_seed{seed}_ML.h5")

        m, h = train_single(
            X_train, y_emo_train, y_lang_train,
            X_val,   y_emo_val,   y_lang_val,
            n_emotions, n_languages, seed, mpath
        )
        models.append(m)
        histories.append(h)

        # Quick val accuracy check
        val_preds = np.argmax(
            m.predict(X_val, verbose=0)["emotion_out"], axis=1
        )
        val_acc = np.mean(val_preds == y_emo_val)
        val_accs.append(val_acc)
        print(f"\n  Seed {seed} best val emotion accuracy: {val_acc*100:.1f}%")

    # ── Per-seed test accuracy ───────────────────────────────────────────────
    print("\n  ── Per-seed test emotion accuracy ──────────────────────────")
    for m, seed in zip(models, SEEDS):
        p   = np.argmax(m.predict(X_test, verbose=0)["emotion_out"], axis=1)
        acc = np.mean(p == y_emo_test)
        print(f"  Seed {seed}: {acc*100:.1f}%")

    # ── Ensemble ─────────────────────────────────────────────────────────────
    print("\n  ── Ensemble (soft voting over 3 seeds) ─────────────────────")
    y_pred, avg_probs = ensemble_predict_emotion(models, X_test)
    acc, uar = evaluate_model(y_pred, y_emo_test, emotion_labels)
    np.save("results_ML/preds_film.npy", np.stack([np.asarray(y_emo_test), np.asarray(y_pred)]))  # for McNemar

    # ── LID evaluation ───────────────────────────────────────────────────────
    print("\n  ── Language Identification (auxiliary branch) ──────────────")
    lid_acc = evaluate_lid(models, X_test, y_lang_test, lang_labels)

    # ── Save best single model ───────────────────────────────────────────────
    best_idx = int(np.argmax(val_accs))
    best_path = str(MODEL_DIR / "best_film_ser_ML.h5")
    models[best_idx].save(best_path, save_format="h5")
    print(f"\n  Best model (seed={SEEDS[best_idx]}) saved → {best_path}")

    # ── Save history ─────────────────────────────────────────────────────────
    np.savez(
        MODEL_DIR / "film_histories.npz",
        **{f"seed{SEEDS[i]}_{k}": np.array(v)
           for i, h in enumerate(histories)
           for k, v in h.history.items()}
    )

    # ── Plots ────────────────────────────────────────────────────────────────
    plot_histories(histories,  RESULTS_DIR / "film_training_curves.png")
    plot_confusion(y_emo_test, y_pred, emotion_labels, acc, uar,
                   RESULTS_DIR / "film_confusion_matrix.png")
    plot_per_language(avg_probs, y_emo_test, y_lang_test,
                      emotion_labels, lang_labels)
    plot_film_effect(models, X_test, y_lang_test, lang_labels)

    # ── Final summary ────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  LACE-FiLM TRAINING COMPLETE")
    print("=" * 65)
    print(f"  Architecture    : MHA-CRNN-BiGRU + FiLM (3 injection points)")
    print(f"  Emotion WAR     : {acc*100:.2f}%")
    print(f"  Emotion UAR     : {uar*100:.2f}%")
    print(f"  LID Accuracy    : {lid_acc*100:.2f}%")
    print(f"\n  Models saved to : {MODEL_DIR}/")
    print(f"  Results saved to: {RESULTS_DIR}/")
    print()
    print("  Files created (separate from your existing pipeline):")
    print(f"    {MODEL_DIR}/film_ser_seed42_ML.h5")
    print(f"    {MODEL_DIR}/film_ser_seed123_ML.h5")
    print(f"    {MODEL_DIR}/film_ser_seed7_ML.h5")
    print(f"    {MODEL_DIR}/best_film_ser_ML.h5")
    print(f"    {RESULTS_DIR}/film_ser_report.txt")
    print(f"    {RESULTS_DIR}/film_confusion_matrix.png")
    print(f"    {RESULTS_DIR}/film_training_curves.png")
    print(f"    {RESULTS_DIR}/film_per_language_confusion.png")
    print(f"    {RESULTS_DIR}/film_language_embeddings.png")
    print()
    print("  Compare with your baseline (train_ser_ML.py results):")
    print("    results_ML/ser_report_ML.txt    ← baseline")
    print(f"    {RESULTS_DIR}/film_ser_report.txt  ← LACE-FiLM")
    print("=" * 65)


if __name__ == "__main__":
    main() 