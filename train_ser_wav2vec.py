"""
train_ser_wav2vec.py
====================
LACE-FiLM v2 — wav2vec 2.0 + All Boosts Combined.

╔══════════════════════════════════════════════════════════════════════╗
║  COMPLETE NOVELTY STACK                                              ║
║                                                                      ║
║  [1] wav2vec 2.0 features  (facebook/wav2vec2-base)                 ║
║      768-dim embeddings from 960h pre-trained speech                ║
║                                                                      ║
║  [2] LACE-FiLM architecture                                          ║
║      FiLM language conditioning at 3 injection points               ║
║                                                                      ║
║  [3] Supervised Contrastive Loss                                     ║
║      Pulls same-emotion embeddings together across all languages    ║
║                                                                      ║
║  [4] Prototypical Classification Head                                ║
║      Classify by distance to learned class prototypes               ║
║                                                                      ║
║  [5] Test-Time Augmentation (TTA)                                    ║
║      Average 5 augmented predictions at inference — free +1-2% UAR  ║
║                                                                      ║
║  [6] 3-seed soft-voting Ensemble                                     ║
╚══════════════════════════════════════════════════════════════════════╝

EXECUTION ORDER:
    Step 1: preprocess_ML.py        (already done)
    Step 2: balance_ML.py           (already done)
    Step 3: Splitdataset_ml.py      (already done)
    Step 4: extract_wav2vec_ML.py   (NEW - run this first!)
    Step 5: train_ser_wav2vec.py    (THIS FILE)

Reads:    data_ML/features_w2v/train_w2v.npz
          data_ML/features_w2v/val_w2v.npz
          data_ML/features_w2v/test_w2v.npz
          data_ML/features_w2v/encoders_w2v.npz

Saves to: models_ML/ser_wav2vec/     <- NEW, separate from all existing
          results_ML/wav2vec/          <- NEW, separate from all existing

Usage:
    cd multi-lang  (the project root)
    python train_ser_wav2vec.py
"""

import os, re, warnings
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
# CONFIG — all paths are NEW and separate from your existing pipelines
# ══════════════════════════════════════════════════════════════════════════════

FEAT_ROOT   = Path("data_ML/features_w2v")      # from extract_wav2vec_ML.py
MODEL_DIR   = Path("models_ML/ser_wav2vec")      # NEW
RESULTS_DIR = Path("results_ML/wav2vec")         # NEW

# wav2vec2-base output dimensions
MAX_FRAMES  = 150    # 3s @ 16kHz / stride 320 = 150 frames
FEAT_DIM    = 768    # wav2vec2-base hidden size
PROJ_DIM    = 256    # project 768 → 256 inside model

# Training hyperparameters
EPOCHS      = 120
BATCH_SIZE  = 32
LR          = 2e-4
PATIENCE    = 20
SEEDS       = [42, 123, 7]

# Architecture
NUM_HEADS       = 8
KEY_DIM         = 32
FF_DIM          = 512
LANG_EMBED_DIM  = 256
FILM_HIDDEN_DIM = 256

# Loss weights
LAMBDA_LID         = 0.30
LAMBDA_CONTRASTIVE = 0.15
CONTRASTIVE_TEMP   = 0.07

# TTA
TTA_STEPS     = 5
TTA_TIME_MASK = 20
TTA_FEAT_MASK = 80

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════════

def load_split(name: str):
    path = FEAT_ROOT / f"{name}_w2v.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"\n  [ERROR] {path} not found.\n"
            f"  Run extract_wav2vec_ML.py first!\n"
            f"  Command: python extract_wav2vec_ML.py"
        )
    d = np.load(path, allow_pickle=True)
    return (d["X"].astype(np.float32),
            d["y_emotion"].astype(np.int32),
            d["y_language"].astype(np.int32))


def load_encoders():
    d = np.load(FEAT_ROOT / "encoders_w2v.npz", allow_pickle=True)
    return list(d["emotions"]), list(d["languages"])


# ══════════════════════════════════════════════════════════════════════════════
# SPECAUGMENT  (used in training and TTA)
# ══════════════════════════════════════════════════════════════════════════════

def spec_augment(feat: np.ndarray,
                 time_mask_max: int = 20,
                 feat_mask_max: int = 80) -> np.ndarray:
    """
    SpecAugment on wav2vec feature matrix F in R^{T x 768}.

    Time masking:
        tau  ~ U{0, time_mask_max}
        t0   ~ U{0, T - tau}
        F[t0 : t0+tau, :] = 0

    Feature masking:
        phi  ~ U{0, feat_mask_max}
        f0   ~ U{0, 768 - phi}
        F[:, f0 : f0+phi] = 0

    Larger masks than MFCC version because wav2vec 768 dims are highly
    redundant — masking 80/768 = 10% of features is safe.
    """
    feat = feat.copy()
    T, F = feat.shape

    t  = np.random.randint(0, time_mask_max + 1)
    t0 = np.random.randint(0, max(1, T - t))
    feat[t0:t0 + t, :] = 0.0

    f  = np.random.randint(0, feat_mask_max + 1)
    f0 = np.random.randint(0, max(1, F - f))
    feat[:, f0:f0 + f] = 0.0

    return feat


# ══════════════════════════════════════════════════════════════════════════════
# MIXUP
# ══════════════════════════════════════════════════════════════════════════════

def mixup_batch(X, y_oh, alpha=0.4):
    """
    Mixup (Zhang et al. 2018):
        lambda ~ Beta(alpha, alpha);  lambda = max(lambda, 1-lambda)
        x_mix  = lambda * xi + (1-lambda) * xj
        y_mix  = lambda * yi + (1-lambda) * yj
    """
    n   = len(X)
    lam = np.random.beta(alpha, alpha, n).astype(np.float32)
    lam = np.maximum(lam, 1.0 - lam)
    idx = np.random.permutation(n)
    Xm  = lam[:, None, None] * X    + (1.0 - lam[:, None, None]) * X[idx]
    ym  = lam[:, None]       * y_oh + (1.0 - lam[:, None])       * y_oh[idx]
    return Xm, ym


# ══════════════════════════════════════════════════════════════════════════════
# COSINE ANNEALING LR
# ══════════════════════════════════════════════════════════════════════════════

class CosineAnnealingLR(callbacks.Callback):
    """
    eta_t = eta_min + 0.5*(eta_max - eta_min)*(1 + cos(pi*t/T_max))
    t     = epoch mod T_max
    """
    def __init__(self, lr_max, lr_min=1e-6, T_max=40):
        super().__init__()
        self.lr_max = lr_max
        self.lr_min = lr_min
        self.T_max  = T_max

    def on_epoch_begin(self, epoch, logs=None):
        t  = epoch % self.T_max
        lr = self.lr_min + 0.5 * (self.lr_max - self.lr_min) * (
             1.0 + np.cos(np.pi * t / self.T_max))
        K.set_value(self.model.optimizer.learning_rate, float(lr))


# ══════════════════════════════════════════════════════════════════════════════
# CLASS WEIGHTS
# ══════════════════════════════════════════════════════════════════════════════

def get_class_weights(y, n_classes):
    """w_k = N / (K * n_k)  — inverse frequency weighting"""
    counts  = np.bincount(y, minlength=n_classes).astype(float)
    total   = float(len(y))
    weights = total / (n_classes * np.maximum(counts, 1.0))
    return {i: w for i, w in enumerate(weights)}


# ══════════════════════════════════════════════════════════════════════════════
# BOOST 1 — FOCAL LOSS WITH LABEL SMOOTHING
# ══════════════════════════════════════════════════════════════════════════════

def focal_loss(gamma=2.0, alpha=0.25, label_smoothing=0.1, class_weights=None):
    """
    Focal loss + label smoothing.

    y_smooth = y*(1-eps) + eps/K
    FL       = -alpha_k * y_smooth * (1-p)^gamma * log(p)
    L        = mean(sum_k FL_k)

    class_weights, if given, is a per-class array replacing the flat
    scalar alpha -- needed because mixup blends two classes' labels per
    sample, leaving no single integer "true class" for Keras's
    model.fit(class_weight=...) to apply a scalar weight to.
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
# BOOST 2 — SUPERVISED CONTRASTIVE LOSS
# ══════════════════════════════════════════════════════════════════════════════

def supervised_contrastive_loss(embeddings, labels, temperature=0.07):
    """
    Supervised Contrastive Loss (Khosla et al. 2020).

    Pulls same-emotion embeddings together across ALL 4 languages.
    This is cross-language emotion alignment — what FiLM alone cannot do.

    Math:
        z_i    = L2_normalise(embedding_i)
        sim    = z_i . z_j^T / tau              cosine similarity
        P(i)   = {samples with same emotion as i}

        L_con  = -(1/|P(i)|) * sum_{p in P(i)} log(
                     exp(sim(i,p)) / sum_{a != i} exp(sim(i,a))
                 )
    """
    embeddings = tf.math.l2_normalize(embeddings, axis=1)

    # Pairwise cosine similarity (B, B)
    sim_matrix  = tf.matmul(embeddings, embeddings, transpose_b=True)
    sim_matrix  = sim_matrix / temperature

    # Positive pair mask: 1 where same emotion label
    labels      = tf.cast(tf.reshape(labels, [-1, 1]), tf.int32)
    label_mask  = tf.cast(tf.equal(labels, tf.transpose(labels)), tf.float32)

    # Remove diagonal (self is not a positive pair)
    batch_size  = tf.shape(embeddings)[0]
    diag_mask   = 1.0 - tf.eye(tf.cast(batch_size, tf.int32))
    label_mask  = label_mask * diag_mask

    # Log-softmax over all non-self pairs
    exp_sim     = tf.exp(sim_matrix) * diag_mask
    log_prob    = sim_matrix - tf.math.log(
        tf.reduce_sum(exp_sim, axis=1, keepdims=True) + 1e-8
    )

    # Average over positive pairs per anchor
    n_pos       = tf.reduce_sum(label_mask, axis=1)
    loss_per    = -tf.reduce_sum(label_mask * log_prob, axis=1)
    loss_per    = loss_per / (n_pos + 1e-8)

    # Only average over anchors that have at least one positive
    has_pos     = tf.cast(n_pos > 0, tf.float32)
    return tf.reduce_sum(loss_per * has_pos) / (tf.reduce_sum(has_pos) + 1e-8)


# ══════════════════════════════════════════════════════════════════════════════
# BOOST 3 — FiLM LAYERS
# ══════════════════════════════════════════════════════════════════════════════

class FiLMGenerator(layers.Layer):
    """
    Maps language embedding c to (gamma, beta) for one modulation point.

    Math:
        h       = ReLU(W1 * c + b1)     W1 in R^{d_hidden x d_lang}
        [g ; b] = W2 * h + b2           W2 in R^{2*d_feat x d_hidden}
        gamma   = g  in R^{d_feat}      per-feature scale
        beta    = b  in R^{d_feat}      per-feature shift
    """
    def __init__(self, d_feat, d_hidden=256, sfx="", **kwargs):
        kwargs.setdefault("name", f"film_gen_{sfx}")
        super().__init__(**kwargs)
        self.d_feat    = d_feat
        self.d_hidden  = d_hidden
        self.sfx       = sfx
        self.fc1       = layers.Dense(d_hidden, activation="relu",
                                      name=f"fg_fc1_{sfx}")
        self.fc2       = layers.Dense(2 * d_feat, name=f"fg_fc2_{sfx}")

    def call(self, c):
        h     = self.fc1(c)
        out   = self.fc2(h)
        gamma = out[:, :self.d_feat]
        beta  = out[:, self.d_feat:]
        return gamma, beta

    def get_config(self):
        cfg = super().get_config()
        cfg["d_feat"]   = self.d_feat
        cfg["d_hidden"] = self.d_hidden
        cfg["sfx"]      = self.sfx
        return cfg


class FiLMModulate(layers.Layer):
    """
    FiLM(F | c) = gamma(c) * F + beta(c)

    Broadcasts gamma/beta over time dimension for sequence inputs.
    """
    def call(self, F, gamma, beta):
        if len(F.shape) == 3:
            gamma = tf.expand_dims(gamma, axis=1)   # (B,1,d)
            beta  = tf.expand_dims(beta,  axis=1)   # (B,1,d)
        return gamma * F + beta


# ══════════════════════════════════════════════════════════════════════════════
# BOOST 4 — PROTOTYPICAL CLASSIFICATION HEAD
# ══════════════════════════════════════════════════════════════════════════════

class PrototypicalHead(layers.Layer):
    """
    Prototypical Network classifier (Snell et al. 2017).

    Replaces Dense(n_classes, softmax).

    Math:
        prototype_k in R^{embed_dim}    learnable class centre

        dist(z, k)  = ||z - prototype_k||^2    squared Euclidean

        P(y=k | z)  = softmax(-dist(z, k))
                    = exp(-||z - p_k||^2) / sum_j exp(-||z - p_j||^2)

    Why better than Dense+Softmax here:
        With only ~700 training samples per emotion class, a prototype
        (class centroid) is a far more robust estimator than a full
        decision boundary hyperplane. Fewer parameters, more geometric
        structure, naturally handles the sad/neutral confusion by placing
        those prototypes close with calibrated uncertainty near the border.
    """
    def __init__(self, n_classes, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.n_classes = n_classes
        self.embed_dim = embed_dim
        self.prototypes = self.add_weight(
            shape=(n_classes, embed_dim),
            initializer="glorot_uniform",
            trainable=True,
            name="emotion_prototypes"
        )

    def call(self, z):
        # z: (B, embed_dim)
        z_exp = tf.expand_dims(z,              axis=1)   # (B, 1, d)
        p_exp = tf.expand_dims(self.prototypes, axis=0)  # (1, K, d)
        dists = tf.reduce_sum((z_exp - p_exp) ** 2, axis=-1)  # (B, K)
        return tf.nn.softmax(-dists, axis=-1)                  # (B, K)

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"n_classes": self.n_classes,
                    "embed_dim": self.embed_dim})
        return cfg


# ══════════════════════════════════════════════════════════════════════════════
# BUILDING BLOCKS
# ══════════════════════════════════════════════════════════════════════════════

def crnn_block(x, filters, kernel_size, pool_size=2, dropout=0.25, pfx="crnn"):
    """
    Conv1D -> BN -> ReLU -> [MaxPool] -> Dropout
    L2 regularisation on kernel (lambda = 1e-4).
    """
    x = layers.Conv1D(filters, kernel_size, padding="same",
                      kernel_regularizer=regularizers.l2(1e-4),
                      name=f"{pfx}_conv")(x)
    x = layers.BatchNormalization(name=f"{pfx}_bn")(x)
    x = layers.Activation("relu", name=f"{pfx}_relu")(x)
    if pool_size > 1:
        x = layers.MaxPooling1D(pool_size, name=f"{pfx}_pool")(x)
    x = layers.Dropout(dropout, name=f"{pfx}_drop")(x)
    return x


def transformer_block(x, num_heads, key_dim, ff_dim, dropout=0.2, pfx="tf"):
    """
    Pre-norm Transformer encoder block (more stable than post-norm
    when fine-tuning on top of pre-trained features).

    Math:
        x1 = x  + MHA(LN(x))       pre-norm self-attention
        x2 = x1 + FFN(LN(x1))      pre-norm FFN

    Scaled dot-product attention:
        Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) * V
    """
    # Pre-norm MHA
    x_n  = layers.LayerNormalization(epsilon=1e-6, name=f"{pfx}_ln1")(x)
    attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=key_dim,
                                     dropout=dropout,
                                     name=f"{pfx}_mha")(x_n, x_n)
    x    = layers.Add(name=f"{pfx}_add1")([x, attn])

    # Pre-norm FFN
    x_n  = layers.LayerNormalization(epsilon=1e-6, name=f"{pfx}_ln2")(x)
    ffn  = layers.Dense(ff_dim, activation="relu", name=f"{pfx}_ffn1")(x_n)
    ffn  = layers.Dropout(dropout, name=f"{pfx}_ffndrop")(ffn)
    ffn  = layers.Dense(x.shape[-1], name=f"{pfx}_ffn2")(ffn)
    x    = layers.Add(name=f"{pfx}_add2")([x, ffn])
    return x


# ══════════════════════════════════════════════════════════════════════════════
# LANGUAGE ENCODER
# ══════════════════════════════════════════════════════════════════════════════

def build_language_encoder(input_shape, n_languages, embed_dim=256):
    """
    Lightweight CNN -> language embedding c in R^{256}.
    Also outputs auxiliary LID classification logits.

    Note: wav2vec features already implicitly encode language very well
    (that is why LID hit 99.68% before). This encoder just reads it out.
    """
    inp = keras.Input(shape=input_shape, name="lang_enc_in")

    x = layers.Conv1D(128, 5, padding="same", activation="relu",
                      name="le_c1")(inp)
    x = layers.BatchNormalization(name="le_bn1")(x)
    x = layers.MaxPooling1D(2, name="le_p1")(x)
    x = layers.Dropout(0.25, name="le_d1")(x)

    x = layers.Conv1D(256, 3, padding="same", activation="relu",
                      name="le_c2")(x)
    x = layers.BatchNormalization(name="le_bn2")(x)
    x = layers.MaxPooling1D(2, name="le_p2")(x)
    x = layers.Dropout(0.25, name="le_d2")(x)

    x = layers.Conv1D(256, 3, padding="same", activation="relu",
                      name="le_c3")(x)
    x = layers.BatchNormalization(name="le_bn3")(x)
    x = layers.Dropout(0.25, name="le_d3")(x)

    # Global average pool: removes temporal dependence on speaking rate
    c = layers.GlobalAveragePooling1D(name="lang_embedding")(x)

    lid_out = layers.Dense(n_languages, activation="softmax",
                           name="lid_softmax")(c)

    return keras.Model(inputs=inp,
                       outputs={"embedding": c, "logits": lid_out},
                       name="LangEncoder")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN MODEL: LACE-FiLM v2 (wav2vec)
# ══════════════════════════════════════════════════════════════════════════════

def build_wav2vec_film_model(input_shape, n_emotions, n_languages):
    """
    LACE-FiLM v2 — wav2vec input, Prototypical head, 3-point FiLM.

    Architecture:
        Input (150, 768)               wav2vec2-base embeddings
            |
            +-> LangEncoder -> c in R^256 -> FiLM Generators
            |                                       |
            |          gamma1,beta1   gamma2,beta2  gamma3,beta3
            |                  |            |             |
            +-> Dense(256)     |            |             |     projection 768->256
            +-> CRNN Block 1   |            |             |     (75, 256)
            +-> FiLM Layer 1 <-+            |             |     language-adapted
            +-> CRNN Block 2                |             |     (37, 256)
            +-> Positional Embedding        |             |
            +-> Transformer x 2             |             |
            +-> FiLM Layer 2 <--------------+             |
            +-> BiGRU(128) x 2                            |     (256,)
            +-> FiLM Layer 3 <----------------------------+     final calibration
            +-> Dense(256) -> Dense(128)                        emotion embedding
            +-> PrototypicalHead(n_emotions)                    class probabilities

        emotion_embed also used for contrastive loss during training.
    """
    feat_input = keras.Input(shape=input_shape, name="wav2vec_input")

    # ── Language Encoder ───────────────────────────────────────────────────
    lang_enc   = build_language_encoder(input_shape, n_languages, LANG_EMBED_DIM)
    lang_out   = lang_enc(feat_input)
    c          = lang_out["embedding"]   # (B, 256)
    lid_logits = lang_out["logits"]      # (B, n_lang)

    # ── FiLM Generators ────────────────────────────────────────────────────
    fg1 = FiLMGenerator(PROJ_DIM, FILM_HIDDEN_DIM, sfx="1")
    fg2 = FiLMGenerator(PROJ_DIM, FILM_HIDDEN_DIM, sfx="2")
    fg3 = FiLMGenerator(PROJ_DIM, FILM_HIDDEN_DIM, sfx="3")

    # Three SEPARATE FiLMModulate instances (Keras requires unique objects)
    fm1 = FiLMModulate(name="film_mod_1")
    fm2 = FiLMModulate(name="film_mod_2")
    fm3 = FiLMModulate(name="film_mod_3")

    g1, b1 = fg1(c)
    g2, b2 = fg2(c)
    g3, b3 = fg3(c)

    # ── Linear Projection 768 -> PROJ_DIM=256 ─────────────────────────────
    # Compress wav2vec's 768 dims to 256 before CRNN.
    # Math: z = W_proj * x + b,   W_proj in R^{256 x 768}
    x = layers.Dense(PROJ_DIM, name="w2v_proj")(feat_input)
    # x: (B, 150, 256)

    # ── CRNN Block 1 ────────────────────────────────────────────────────────
    # (B, 150, 256) -> (B, 75, 256)
    x = crnn_block(x, PROJ_DIM, 5, pool_size=2, dropout=0.20, pfx="crnn1")

    # ══ FiLM 1 — after CRNN, before Transformer ════════════════════════════
    # FiLM(F|c) = gamma1(c) * F + beta1(c)
    x = fm1(x, g1, b1)      # (B, 75, 256) — language-aware acoustic features

    # ── CRNN Block 2 ────────────────────────────────────────────────────────
    # (B, 75, 256) -> (B, 37, 256)
    x = crnn_block(x, PROJ_DIM, 3, pool_size=2, dropout=0.25, pfx="crnn2")

    # ── Positional Embedding ────────────────────────────────────────────────
    T       = x.shape[1]   # 37
    pos_emb = layers.Embedding(T, PROJ_DIM, name="pos_emb")(tf.range(T))
    x       = x + pos_emb   # (B, 37, 256)

    # ── Transformer Block 1 ─────────────────────────────────────────────────
    x = transformer_block(x, NUM_HEADS, KEY_DIM, FF_DIM,
                          dropout=0.2, pfx="tf1")

    # ── Transformer Block 2 ─────────────────────────────────────────────────
    x = transformer_block(x, NUM_HEADS, KEY_DIM, FF_DIM,
                          dropout=0.2, pfx="tf2")

    # ══ FiLM 2 — after Transformer, before BiGRU ═══════════════════════════
    x = fm2(x, g2, b2)      # (B, 37, 256) — language-adapted attention output

    # ── BiGRU Layer 1 ───────────────────────────────────────────────────────
    # Bidirectional(GRU(128)) -> 2*128 = 256 per time step
    x = layers.Bidirectional(
            layers.GRU(128, return_sequences=True,
                       dropout=0.3, recurrent_dropout=0.1),
            name="bigru_1")(x)   # (B, 37, 256)

    # ── BiGRU Layer 2 ───────────────────────────────────────────────────────
    x = layers.Bidirectional(
            layers.GRU(128, return_sequences=False, dropout=0.3),
            name="bigru_2")(x)   # (B, 256)

    # ══ FiLM 3 — final language calibration ════════════════════════════════
    x = fm3(x, g3, b3)      # (B, 256) — final language-specific scaling

    # ── Emotion Embedding (used for contrastive loss) ──────────────────────
    emb = layers.Dense(256, activation="relu", name="ser_fc1")(x)
    emb = layers.Dropout(0.4, name="ser_drop1")(emb)
    emb = layers.Dense(128, name="ser_fc2")(emb)   # (B, 128)

    # ══ BOOST 4: Prototypical Head ══════════════════════════════════════════
    emotion_out = PrototypicalHead(
        n_classes=n_emotions, embed_dim=128, name="proto_head"
    )(emb)   # (B, n_emotions)

    model = keras.Model(
        inputs  = feat_input,
        outputs = {
            "emotion_out":  emotion_out,
            "language_out": lid_logits,
            "emotion_embed": emb        # contrastive loss input
        },
        name = "LACE_FiLM_v2_wav2vec"
    )
    return model


# ══════════════════════════════════════════════════════════════════════════════
# CUSTOM TRAINING LOOP (adds contrastive loss cleanly)
# ══════════════════════════════════════════════════════════════════════════════

class LACEFiLMTrainer(keras.Model):
    """
    Wraps the base model and adds supervised contrastive loss to the
    training step.

    Total loss per batch:
        L = FocalLoss(emotion_out, y_emo)
          + lambda_lid * CrossEntropy(language_out, y_lang)
          + lambda_con * ContrastiveLoss(emotion_embed, y_emo_int)
    """
    def __init__(self, base_model, n_emotions, n_languages,
                 lam_lid=0.3, lam_con=0.15, temp=0.07, class_weights=None):
        super().__init__()
        self.base       = base_model
        self.n_emotions = n_emotions
        self.n_languages= n_languages
        self.lam_lid    = lam_lid
        self.lam_con    = lam_con
        self.temp       = temp
        self.focal_fn   = focal_loss(gamma=2.0, alpha=0.25,
                                     label_smoothing=0.1,
                                     class_weights=class_weights)

        self.loss_t  = keras.metrics.Mean(name="loss")
        self.emo_acc = keras.metrics.SparseCategoricalAccuracy(
                           name="emotion_acc")
        self.lid_acc = keras.metrics.SparseCategoricalAccuracy(
                           name="lang_acc")

    def call(self, inputs, training=False):
        return self.base(inputs, training=training)

    @property
    def metrics(self):
        return [self.loss_t, self.emo_acc, self.lid_acc]

    def train_step(self, data):
        X, (y_emo_oh, y_lang) = data   # y_emo_oh: one-hot for focal loss

        with tf.GradientTape() as tape:
            out       = self.base(X, training=True)
            emo_pred  = out["emotion_out"]
            lang_pred = out["language_out"]
            embed     = out["emotion_embed"]
            y_emo_int = tf.argmax(y_emo_oh, axis=1)

            # Loss 1: Focal (primary emotion classification)
            l_focal = self.focal_fn(y_emo_oh, emo_pred)

            # Loss 2: LID cross-entropy (keeps language encoder discriminative)
            l_lid   = tf.reduce_mean(
                keras.losses.sparse_categorical_crossentropy(
                    y_lang, lang_pred
                )
            )

            # Loss 3: Supervised Contrastive (cross-language alignment)
            l_con   = supervised_contrastive_loss(
                embed, y_emo_int, temperature=self.temp
            )

            total = l_focal + self.lam_lid * l_lid + self.lam_con * l_con

        grads = tape.gradient(total, self.base.trainable_variables)
        self.optimizer.apply_gradients(
            zip(grads, self.base.trainable_variables)
        )

        self.loss_t.update_state(total)
        self.emo_acc.update_state(y_emo_int, emo_pred)
        self.lid_acc.update_state(y_lang, lang_pred)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        X, (y_emo_oh, y_lang) = data
        out       = self.base(X, training=False)
        emo_pred  = out["emotion_out"]
        lang_pred = out["language_out"]
        embed     = out["emotion_embed"]
        y_emo_int = tf.argmax(y_emo_oh, axis=1)

        l_focal = self.focal_fn(y_emo_oh, emo_pred)
        l_lid   = tf.reduce_mean(
            keras.losses.sparse_categorical_crossentropy(y_lang, lang_pred)
        )
        l_con   = supervised_contrastive_loss(
            embed, y_emo_int, temperature=self.temp
        )
        total = l_focal + self.lam_lid * l_lid + self.lam_con * l_con

        self.loss_t.update_state(total)
        self.emo_acc.update_state(y_emo_int, emo_pred)
        self.lid_acc.update_state(y_lang, lang_pred)
        return {m.name: m.result() for m in self.metrics}


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════════════════════

def train_single(X_train, y_emo_train, y_lang_train,
                 X_val,   y_emo_val,   y_lang_val,
                 n_emotions, n_languages, seed, weight_path):

    tf.random.set_seed(seed)
    np.random.seed(seed)

    base_model = build_wav2vec_film_model(
        input_shape  = (MAX_FRAMES, FEAT_DIM),
        n_emotions   = n_emotions,
        n_languages  = n_languages
    )

    cw       = get_class_weights(y_emo_train, n_emotions)
    print(f"  Class weights: { {k: round(v,2) for k,v in cw.items()} }")
    cw_arr   = [cw[i] for i in range(n_emotions)]

    trainer = LACEFiLMTrainer(
        base_model    = base_model,
        n_emotions    = n_emotions,
        n_languages   = n_languages,
        lam_lid       = LAMBDA_LID,
        lam_con       = LAMBDA_CONTRASTIVE,
        temp          = CONTRASTIVE_TEMP,
        class_weights = cw_arr
    )
    trainer.compile(optimizer=keras.optimizers.Adam(LR))

    if seed == SEEDS[0]:
        base_model.summary()
        print(f"\n  Trainable params: {base_model.count_params():,}")

    y_emo_oh = keras.utils.to_categorical(y_emo_train, n_emotions)
    y_val_oh = keras.utils.to_categorical(y_emo_val,   n_emotions)
    steps    = max(1, len(X_train) // BATCH_SIZE)

    # Data generator with SpecAugment + Mixup
    def data_gen():
        while True:
            idx = np.random.permutation(len(X_train))
            for s in range(0, len(X_train), BATCH_SIZE):
                b     = idx[s:s + BATCH_SIZE]
                # SpecAugment on each sample in the batch
                Xb    = np.stack([
                    spec_augment(X_train[i], TTA_TIME_MASK, TTA_FEAT_MASK)
                    for i in b
                ])
                # Mixup
                Xb, yb = mixup_batch(Xb, y_emo_oh[b], alpha=0.4)
                lb     = y_lang_train[b]
                yield Xb, (yb, lb)

    cb = [
        callbacks.EarlyStopping(
            monitor="val_emotion_acc",
            patience=PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        CosineAnnealingLR(lr_max=LR, lr_min=1e-6, T_max=40),
    ]

    history = trainer.fit(
        data_gen(),
        steps_per_epoch=steps,
        validation_data=(X_val, (y_val_oh, y_lang_val)),
        epochs=EPOCHS,
        callbacks=cb,
        verbose=1
    )

    # Save weights
    base_model.save_weights(weight_path)
    print(f"  Weights saved -> {weight_path}")
    return base_model, history


# ══════════════════════════════════════════════════════════════════════════════
# BOOST 5 — TEST-TIME AUGMENTATION (TTA)
# ══════════════════════════════════════════════════════════════════════════════

def predict_tta(model, X, n_aug=TTA_STEPS):
    """
    TTA prediction for a batch.

    Math:
        P_TTA = (1/n_aug) * [P(x) + sum_{i=1}^{n_aug-1} P(augment_i(x))]

    Free +1-2% UAR — no retraining needed.
    """
    # Original pass
    out   = model(tf.constant(X, dtype=tf.float32), training=False)
    preds = [out["emotion_out"].numpy()]

    # Augmented passes
    for _ in range(n_aug - 1):
        X_aug = np.stack([
            spec_augment(x, TTA_TIME_MASK, TTA_FEAT_MASK) for x in X
        ])
        out_a = model(tf.constant(X_aug, dtype=tf.float32), training=False)
        preds.append(out_a["emotion_out"].numpy())

    avg = np.mean(preds, axis=0)
    return np.argmax(avg, axis=1), avg


def batch_predict_tta(model, X, n_aug=TTA_STEPS, batch_size=32):
    """Run TTA prediction in batches to avoid OOM."""
    all_preds, all_probs = [], []
    for i in range(0, len(X), batch_size):
        Xb = X[i:i + batch_size]
        p, pr = predict_tta(model, Xb, n_aug)
        all_preds.append(p)
        all_probs.append(pr)
    return np.concatenate(all_preds), np.vstack(all_probs)


def ensemble_tta_predict(models, X_test):
    """
    Full ensemble + TTA prediction.

    For each model: TTA average over n_aug augmented versions.
    Then ensemble average over all models.

    Math:
        P_final = (1/|M|) * sum_{m in M} P_TTA_m(x)
    """
    all_model_probs = []
    for i, m in enumerate(models):
        print(f"  TTA for model {i+1}/{len(models)} "
              f"(seed={SEEDS[i]}, {TTA_STEPS} passes)...")
        _, probs = batch_predict_tta(m, X_test, n_aug=TTA_STEPS)
        all_model_probs.append(probs)
    avg = np.mean(all_model_probs, axis=0)
    return np.argmax(avg, axis=1), avg


# ══════════════════════════════════════════════════════════════════════════════
# EVALUATION
# ══════════════════════════════════════════════════════════════════════════════

def run_evaluation(models, X_test, y_emo_test, y_lang_test,
                   emotion_labels, lang_labels):

    # ── Ensemble + TTA emotion prediction ────────────────────────────────────
    print("\n  ── Ensemble + TTA Prediction ─────────────────────────────────")
    y_pred, probs = ensemble_tta_predict(models, X_test)
    np.save("results_ML/preds_wav2vec.npy", np.stack([np.asarray(y_emo_test), np.asarray(y_pred)]))  # for McNemar

    acc    = np.mean(y_pred == y_emo_test)
    report = classification_report(
        y_emo_test, y_pred,
        target_names=emotion_labels,
        output_dict=True, zero_division=0
    )
    uar = np.mean([
        report[e]["recall"] for e in emotion_labels if e in report
    ])

    print(f"\n  ── LACE-FiLM v2 (wav2vec) Results ───────────────────────────")
    print(f"  WAR (Accuracy) : {acc*100:.2f}%")
    print(f"  UAR            : {uar*100:.2f}%")
    print()
    print(classification_report(y_emo_test, y_pred,
                                target_names=emotion_labels,
                                zero_division=0))

    # ── LID evaluation ────────────────────────────────────────────────────────
    all_lid = []
    for m in models:
        lid_probs_batches = []
        for i in range(0, len(X_test), 32):
            Xb  = tf.constant(X_test[i:i+32], dtype=tf.float32)
            out = m(Xb, training=False)
            lid_probs_batches.append(out["language_out"].numpy())
        all_lid.append(np.vstack(lid_probs_batches))
    lid_avg = np.mean(all_lid, axis=0)
    y_lid   = np.argmax(lid_avg, axis=1)
    lid_acc = np.mean(y_lid == y_lang_test)

    print(f"  LID Accuracy   : {lid_acc*100:.2f}%")
    print(classification_report(y_lang_test, y_lid,
                                target_names=lang_labels,
                                zero_division=0))

    # ── Save report ───────────────────────────────────────────────────────────
    rpath = RESULTS_DIR / "wav2vec_ser_report.txt"
    with open(rpath, "w") as f:
        f.write("=" * 60 + "\n")
        f.write("  LACE-FiLM v2 — wav2vec 2.0 — Multilingual SER\n")
        f.write("  Boosts: FiLM + Contrastive + Prototypical + TTA\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"  WAR          : {acc*100:.2f}%\n")
        f.write(f"  UAR          : {uar*100:.2f}%\n")
        f.write(f"  LID Accuracy : {lid_acc*100:.2f}%\n\n")
        f.write(f"  Features     : wav2vec2-base, last 6 layers, ({MAX_FRAMES},{FEAT_DIM})\n")
        f.write(f"  TTA steps    : {TTA_STEPS}\n")
        f.write(f"  Seeds        : {SEEDS}\n\n")
        f.write(classification_report(y_emo_test, y_pred,
                                      target_names=emotion_labels,
                                      zero_division=0))
    print(f"\n  Report saved -> {rpath}")
    return y_pred, probs, acc, uar


# ══════════════════════════════════════════════════════════════════════════════
# PLOTS
# ══════════════════════════════════════════════════════════════════════════════

def plot_confusion(y_test, y_pred, labels, acc, uar):
    cm = confusion_matrix(y_test, y_pred, normalize="true")
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=labels, yticklabels=labels,
                ax=ax, vmin=0, vmax=1)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(
        f"LACE-FiLM v2 (wav2vec) — Ensemble + TTA\n"
        f"WAR={acc*100:.1f}%   UAR={uar*100:.1f}%"
    )
    plt.tight_layout()
    p = RESULTS_DIR / "wav2vec_confusion.png"
    plt.savefig(p, dpi=150); plt.close()
    print(f"  Confusion matrix -> {p}")


def plot_histories(histories):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = ["royalblue", "tomato", "seagreen"]
    for i, h in enumerate(histories):
        if "val_emotion_acc" in h.history:
            axes[0].plot(h.history["val_emotion_acc"],
                         color=colors[i], label=f"seed {SEEDS[i]}", alpha=0.85)
        if "val_loss" in h.history:
            axes[1].plot(h.history["val_loss"],
                         color=colors[i], label=f"seed {SEEDS[i]}", alpha=0.85)
    axes[0].set_title("Val Emotion Accuracy (wav2vec LACE-FiLM v2)")
    axes[1].set_title("Val Loss (focal + 0.3*LID + 0.15*contrastive)")
    for ax in axes:
        ax.legend(); ax.set_xlabel("Epoch"); ax.grid(alpha=0.3)
    plt.suptitle("LACE-FiLM v2 Training Curves", fontsize=12)
    plt.tight_layout()
    p = RESULTS_DIR / "wav2vec_curves.png"
    plt.savefig(p, dpi=150); plt.close()
    print(f"  Training curves -> {p}")


def plot_per_language(avg_probs, y_emo_test, y_lang_test,
                      emotion_labels, lang_labels):
    n = len(lang_labels)
    fig, axes = plt.subplots(1, n, figsize=(5*n, 5))
    if n == 1: axes = [axes]

    for li, lang in enumerate(lang_labels):
        mask   = (y_lang_test == li)
        if mask.sum() == 0: continue
        pred_l = np.argmax(avg_probs[mask], axis=1)
        true_l = y_emo_test[mask]
        acc_l  = np.mean(pred_l == true_l)
        rep    = classification_report(true_l, pred_l,
                                       target_names=emotion_labels,
                                       output_dict=True, zero_division=0)
        uar_l  = np.mean([rep[e]["recall"]
                          for e in emotion_labels if e in rep])
        cm = confusion_matrix(true_l, pred_l, normalize="true")
        sns.heatmap(cm, annot=True, fmt=".2f", cmap="Blues",
                    xticklabels=emotion_labels, yticklabels=emotion_labels,
                    ax=axes[li], vmin=0, vmax=1)
        axes[li].set_title(
            f"{lang.upper()} (n={mask.sum()})\n"
            f"acc={acc_l*100:.1f}%  uar={uar_l*100:.1f}%"
        )
        axes[li].set_xlabel("Predicted")
        axes[li].set_ylabel("True")

    plt.suptitle("LACE-FiLM v2 (wav2vec): Per-Language Confusion + TTA",
                 fontsize=11, y=1.02)
    plt.tight_layout()
    p = RESULTS_DIR / "wav2vec_per_language.png"
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  Per-language plot -> {p}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("  train_ser_wav2vec.py")
    print("  LACE-FiLM v2 — wav2vec 2.0 + All Boosts")
    print()
    print("  Active boosts:")
    print("    [1] wav2vec 2.0 features   (150 x 768, last 6 layers)")
    print("    [2] LACE-FiLM conditioning (3 FiLM injection points)")
    print("    [3] Supervised Contrastive Loss  (cross-language alignment)")
    print("    [4] Prototypical Head            (distance-based classifier)")
    print("    [5] Test-Time Augmentation       (5 passes at inference)")
    print("    [6] 3-seed soft-voting Ensemble")
    print("=" * 65)

    # ── GPU ──────────────────────────────────────────────────────────────────
    gpus = tf.config.list_physical_devices("GPU")
    print(f"\n  GPUs: {len(gpus)}")
    for g in gpus:
        tf.config.experimental.set_memory_growth(g, True)

    # ── Load wav2vec features ─────────────────────────────────────────────────
    print("\n  Loading wav2vec features from data_ML/features_w2v/ ...")
    X_train, y_emo_train, y_lang_train = load_split("train")
    X_val,   y_emo_val,   y_lang_val   = load_split("val")
    X_test,  y_emo_test,  y_lang_test  = load_split("test")

    print(f"  train: {X_train.shape}  "
          f"emo={len(set(y_emo_train))} classes  "
          f"lang={len(set(y_lang_train))} langs")
    print(f"  val  : {X_val.shape}")
    print(f"  test : {X_test.shape}")

    emotion_labels, lang_labels = load_encoders()
    n_emotions  = len(emotion_labels)
    n_languages = len(lang_labels)
    print(f"\n  Emotions  ({n_emotions}): {emotion_labels}")
    print(f"  Languages ({n_languages}): {lang_labels}")

    # ── Train 3-seed ensemble ─────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  Training 3-seed ensemble")
    print("  Loss = Focal + 0.3*LID + 0.15*Contrastive")
    print("=" * 65)

    models, histories = [], []

    for i, seed in enumerate(SEEDS):
        print(f"\n  {'─'*60}")
        print(f"  Model {i+1}/3   seed={seed}")
        print(f"  {'─'*60}")

        wpath = str(MODEL_DIR / f"w2v_film_s{seed}.weights.h5")

        m, h = train_single(
            X_train, y_emo_train, y_lang_train,
            X_val,   y_emo_val,   y_lang_val,
            n_emotions, n_languages, seed, wpath
        )
        models.append(m)
        histories.append(h)

        # Quick val check (no TTA)
        out     = m(tf.constant(X_val, dtype=tf.float32), training=False)
        val_acc = np.mean(
            np.argmax(out["emotion_out"].numpy(), axis=1) == y_emo_val
        )
        print(f"  Seed {seed} val emotion accuracy: {val_acc*100:.1f}%")

    # ── Per-seed test (no TTA, fast) ─────────────────────────────────────────
    print("\n  ── Per-seed test accuracy (no TTA) ──────────────────────────")
    for m, seed in zip(models, SEEDS):
        out = m(tf.constant(X_test, dtype=tf.float32), training=False)
        acc = np.mean(
            np.argmax(out["emotion_out"].numpy(), axis=1) == y_emo_test
        )
        print(f"  Seed {seed}: {acc*100:.1f}%")

    # ── Full evaluation: Ensemble + TTA ───────────────────────────────────────
    y_pred, probs, acc, uar = run_evaluation(
        models, X_test, y_emo_test, y_lang_test,
        emotion_labels, lang_labels
    )

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_histories(histories)
    plot_confusion(y_emo_test, y_pred, emotion_labels, acc, uar)
    plot_per_language(probs, y_emo_test, y_lang_test,
                      emotion_labels, lang_labels)

    # ── Final summary ──────────────────────────────────────────────────────────
    print("\n" + "=" * 65)
    print("  LACE-FiLM v2 (wav2vec) — TRAINING COMPLETE")
    print("=" * 65)
    print(f"  Emotion WAR  : {acc*100:.2f}%")
    print(f"  Emotion UAR  : {uar*100:.2f}%")
    print(f"  TTA steps    : {TTA_STEPS}")
    print(f"  Ensemble     : {len(SEEDS)} seeds")
    print()
    print("  Results saved to : results_ML/wav2vec/")
    print("  Models saved to  : models_ML/ser_wav2vec/")
    print()
    print("  ── Progress comparison ──────────────────────────────────────")
    for label, path in [("MHA-CRNN-BiGRU baseline", Path("results_ML/ser_report_ML.txt")),
                         ("LACE-FiLM v1 (MFCC)   ", Path("results_ML/film/film_ser_report.txt"))]:
        try:
            text = path.read_text()
            war = re.search(r"(?:Accuracy|WAR)[^:]*:\s*([\d.]+)%?", text)
            u   = re.search(r"UAR[^:]*:\s*([\d.]+)%?", text)
            print(f"    {label} : WAR={war.group(1)}%   UAR={u.group(1)}%   "
                  f"(read live from {path})")
        except (FileNotFoundError, AttributeError):
            print(f"    {label} : not found at {path} -- run that script first for a live comparison")
    print(f"    LACE-FiLM v2 (wav2vec) : WAR={acc*100:.1f}%   UAR={uar*100:.1f}%")
    print("=" * 65)


if __name__ == "__main__":
    main()