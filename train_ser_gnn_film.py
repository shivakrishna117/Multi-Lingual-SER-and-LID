"""
train_ser_gnn_film.py
======================
GNN-FiLM: Graph-Conditioned FiLM for multilingual SER.

Extends LACE-FiLM (train_ser_film.py) with one change: the language
conditioning vector no longer treats each language as fully independent.

Motivation
----------
Plain FiLM learns one language embedding per utterance from a CNN, with
no mechanism for one language's conditioning to borrow structure from
another. That is a plausible reason its measured benefit was small and
uniform across all four languages rather than concentrated on the
lowest-resource one (Telugu, 30 speakers / 332 clips) -- see
results_ML/eval_summary_ML.txt and the significance analysis in the
project report: FiLM lifted every language by roughly the same 1.4-2.0pp,
not disproportionately fixing the weakest one.

GNN-FiLM keeps everything about LACE-FiLM (the CRNN, transformer blocks,
BiGRU, FiLM injection points, focal loss, mixup, ensembling) and swaps
only the language encoder:

    plain FiLM:  c = CNN(x) -> language embedding, languages independent

    GNN-FiLM:    4 learnable per-language "node" embeddings are refined by
                 one graph-attention layer (GAT-style, Velickovic et al.
                 2018) over the complete graph on those 4 nodes:

                     v'_i = sum_j softmax_j( a(v_i, v_j) ) * v_j
                     a(v_i, v_j) = LeakyReLU( w^T [v_i ; v_j] )

                 Each utterance's conditioning vector c is then the
                 GRAPH-REFINED node embeddings mixed by the model's own
                 predicted language distribution for that utterance:

                     c = p(lang | x) . V'          where V' in R^{4 x d}

                 So a confident-Telugu utterance's conditioning vector is
                 v'_telugu, which itself already contains an attention-
                 weighted contribution from the other three languages'
                 node embeddings -- letting Telugu borrow statistical
                 strength from whichever language(s) the model finds
                 acoustically similar for emotion expression, learned
                 from data, not a hand-specified linguistic-family prior.

Honesty note: with only 4 languages this is a small, complete graph, not
a large-scale GNN -- described here as a single graph-attention layer
over 4 nodes, not oversold as more than that.

Reads:    data_ML/features/train_ML.npz | val_ML.npz | test_ML.npz
          (same features as train_ser_film.py -- nothing re-extracted)
Saves to: models_ML/ser_gnn_film/   <- separate from ser/ and ser_film/
          results_ML/gnn_film/      <- separate from existing results

Usage:
    python train_ser_gnn_film.py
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

# Reuse everything that isn't the language encoder from LACE-FiLM v1 --
# same FiLM layers (with the serialization fix already applied there),
# same CRNN/transformer blocks, same losses, same training utilities.
import train_ser_film as tsf

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG -- separate paths, everything else identical to train_ser_film.py
# ══════════════════════════════════════════════════════════════════════════════

FEAT_ROOT   = Path("data_ML/features")
MODEL_DIR   = Path("models_ML/ser_gnn_film")
RESULTS_DIR = Path("results_ML/gnn_film")

EPOCHS      = tsf.EPOCHS
BATCH_SIZE  = tsf.BATCH_SIZE
LR          = tsf.LR
PATIENCE    = tsf.PATIENCE
NUM_HEADS   = tsf.NUM_HEADS
KEY_DIM     = tsf.KEY_DIM
FF_DIM      = 512
SEEDS       = tsf.SEEDS

LANG_EMBED_DIM  = tsf.LANG_EMBED_DIM
FILM_HIDDEN_DIM = tsf.FILM_HIDDEN_DIM
LAMBDA_LID      = tsf.LAMBDA_LID

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# ══════════════════════════════════════════════════════════════════════════════
# GRAPH ATTENTION OVER LANGUAGE NODES -- the one new piece
# ══════════════════════════════════════════════════════════════════════════════

class LanguageGraphConditioning(layers.Layer):
    """
    Owns the learnable per-language node-embedding table itself (as a
    layer weight, via add_weight -- NOT via layers.Embedding fed a bare
    tf.range() constant, which Keras can evaluate eagerly instead of
    tracing into the functional graph since it has no path back to any
    real keras.Input). Refines that table once per call with one
    GAT-style attention layer, then mixes the refined nodes by the
    caller-supplied per-utterance language distribution.

    Math:
        e_ij   = LeakyReLU( w^T [v_i ; v_j] )
        alpha  = softmax_j(e_ij)
        v'_i   = sum_j alpha_ij * v_j
        c      = lang_probs . V'

    Taking lang_probs (batch, n_languages) as the call() input -- a real
    KerasTensor derived from the model's actual Input -- anchors this
    whole computation to the functional graph correctly.
    """
    def __init__(self, n_languages, dim, **kwargs):
        super().__init__(**kwargs)
        self.n_languages = n_languages
        self.dim         = dim
        self.score        = layers.Dense(1, name="gat_score")
        self.leaky         = layers.LeakyReLU(0.2)

    def build(self, input_shape):
        self.nodes = self.add_weight(
            shape=(self.n_languages, self.dim),
            initializer="glorot_uniform",
            trainable=True,
            name="lang_node_embeddings",
        )
        super().build(input_shape)

    def call(self, lang_probs):
        n = self.n_languages
        vi   = tf.repeat(self.nodes[:, None, :], n, axis=1)   # (n, n, dim)
        vj   = tf.repeat(self.nodes[None, :, :], n, axis=0)   # (n, n, dim)
        pair = tf.concat([vi, vj], axis=-1)                   # (n, n, 2*dim)
        e     = self.leaky(self.score(pair))[..., 0]          # (n, n)
        alpha = tf.nn.softmax(e, axis=-1)                      # (n, n)
        refined = tf.matmul(alpha, self.nodes)                 # (n, dim)
        c = tf.matmul(lang_probs, refined)                     # (batch, dim)
        return c, alpha

    def get_config(self):
        cfg = super().get_config()
        cfg.update({"n_languages": self.n_languages, "dim": self.dim})
        return cfg


def build_graph_language_encoder(input_shape, n_languages, embed_dim=128):
    """
    Same acoustic front-end as LACE-FiLM's LanguageEncoder (3xConv1D ->
    GlobalAvgPool -> LID softmax), but the conditioning vector c is no
    longer that pooled embedding directly. Instead:

      1. n_languages learnable node embeddings (LanguageGraphConditioning's
         own weight table) are refined once by one GAT-style attention layer.
      2. c for a given utterance = its own predicted language
         distribution (from the acoustic head) . the REFINED node table.

    So c is always a point in the span of the (graph-refined) language
    prototypes -- never an arbitrary acoustic embedding -- and each
    prototype has already absorbed a learned, weighted contribution from
    every other language before any utterance uses it.
    """
    inp = keras.Input(shape=input_shape, name="lang_enc_in")

    x = layers.Conv1D(64, 5, padding="same", activation="relu")(inp)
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

    pooled = layers.GlobalAveragePooling1D(name="acoustic_pool")(x)   # (B, 128)
    lang_logits = layers.Dense(n_languages, activation="softmax",
                                name="lid_softmax")(pooled)            # (B, n_lang)

    c, attn = LanguageGraphConditioning(
        n_languages, embed_dim, name="lang_graph_conditioning")(lang_logits)

    return keras.Model(
        inputs=inp,
        outputs={"embedding": c, "logits": lang_logits, "graph_attention": attn},
        name="GraphLanguageEncoder"
    )


# ══════════════════════════════════════════════════════════════════════════════
# FULL MODEL -- identical to LACE-FiLM except for the encoder above
# ══════════════════════════════════════════════════════════════════════════════

def build_gnn_film_model(input_shape, n_emotions, n_languages):
    feat_input = keras.Input(shape=input_shape, name="features")

    lang_encoder = build_graph_language_encoder(input_shape, n_languages, LANG_EMBED_DIM)
    lang_outputs = lang_encoder(feat_input)
    c           = lang_outputs["embedding"]
    lang_logits = lang_outputs["logits"]

    film_gen_1 = tsf.FiLMGenerator(d_feat=128, d_hidden=FILM_HIDDEN_DIM, name_suffix="g1")
    film_gen_2 = tsf.FiLMGenerator(d_feat=256, d_hidden=FILM_HIDDEN_DIM, name_suffix="g2")
    film_gen_3 = tsf.FiLMGenerator(d_feat=256, d_hidden=FILM_HIDDEN_DIM, name_suffix="g3")
    film_mod_1 = tsf.FiLMModulate(name="film_apply_g1")
    film_mod_2 = tsf.FiLMModulate(name="film_apply_g2")
    film_mod_3 = tsf.FiLMModulate(name="film_apply_g3")

    gamma1, beta1 = film_gen_1(c)
    gamma2, beta2 = film_gen_2(c)
    gamma3, beta3 = film_gen_3(c)

    x = tsf.crnn_block(feat_input, filters=64, kernel_size=7, pool_size=2, dropout=0.20)
    x = tsf.crnn_block(x, filters=128, kernel_size=5, pool_size=2, dropout=0.25)
    x = film_mod_1(x, gamma1, beta1)
    x = tsf.crnn_block(x, filters=256, kernel_size=3, pool_size=1, dropout=0.25)

    T = x.shape[1]
    pos_emb = layers.Embedding(input_dim=T, output_dim=256, name="pos_emb")(tf.range(T))
    x = x + pos_emb

    x = tsf.transformer_block(x, num_heads=NUM_HEADS, key_dim=KEY_DIM, ff_dim=FF_DIM, dropout=0.2)
    x = tsf.transformer_block(x, num_heads=NUM_HEADS, key_dim=KEY_DIM, ff_dim=FF_DIM, dropout=0.2)
    x = film_mod_2(x, gamma2, beta2)

    x = layers.Bidirectional(
            layers.GRU(128, return_sequences=True, dropout=0.3, recurrent_dropout=0.1),
            name="bigru_1")(x)
    x = layers.Bidirectional(
            layers.GRU(128, return_sequences=False, dropout=0.3),
            name="bigru_2")(x)
    x = film_mod_3(x, gamma3, beta3)

    x = layers.Dense(256, activation="relu", kernel_regularizer=regularizers.l2(1e-4),
                      name="ser_dense_256")(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(128, activation="relu", name="ser_dense_128")(x)
    x = layers.Dropout(0.4)(x)
    emotion_out = layers.Dense(n_emotions, activation="softmax", name="emotion_out")(x)

    return keras.Model(
        inputs=feat_input,
        outputs={"emotion_out": emotion_out, "language_out": lang_logits},
        name="GNN_FiLM_SER"
    )


# ══════════════════════════════════════════════════════════════════════════════
# TRAINING -- identical scheme to train_ser_film.py's train_single()
# ══════════════════════════════════════════════════════════════════════════════

def train_single(X_train, y_emo_train, y_lang_train,
                 X_val,   y_emo_val,   y_lang_val,
                 n_emotions, n_languages, seed, model_path,
                 epochs=None, patience=None):
    tf.random.set_seed(seed)
    np.random.seed(seed)

    epochs   = EPOCHS if epochs is None else epochs
    patience = PATIENCE if patience is None else patience

    model = build_gnn_film_model(X_train.shape[1:], n_emotions, n_languages)
    if seed == SEEDS[0]:
        model.summary()
        print(f"\n  Total params: {model.count_params():,}\n")

    cw = tsf.get_class_weights(y_emo_train, n_emotions)
    print(f"  Emotion class weights: { {k: round(v,2) for k,v in cw.items()} }")
    cw_arr = [cw[i] for i in range(n_emotions)]

    model.compile(
        optimizer=keras.optimizers.Adam(LR),
        loss={
            "emotion_out":  tsf.focal_loss(gamma=2.0, alpha=0.25, label_smoothing=0.1,
                                            class_weights=cw_arr),
            "language_out": "sparse_categorical_crossentropy"
        },
        loss_weights={"emotion_out": 1.0, "language_out": LAMBDA_LID},
        metrics={"emotion_out": "accuracy", "language_out": "accuracy"}
    )

    y_emo_oh = keras.utils.to_categorical(y_emo_train, n_emotions)
    y_val_oh = keras.utils.to_categorical(y_emo_val,   n_emotions)

    steps = max(1, len(X_train) // BATCH_SIZE)

    def data_gen():
        while True:
            idx = np.random.permutation(len(X_train))
            for s in range(0, len(X_train), BATCH_SIZE):
                b = idx[s:s + BATCH_SIZE]
                Xb, yb = tsf.mixup_batch(X_train[b], y_emo_oh[b], alpha=0.4)
                lang_b = y_lang_train[b]
                yield Xb, {"emotion_out": yb, "language_out": lang_b}

    cb = [
        callbacks.EarlyStopping(monitor="val_emotion_out_accuracy", patience=patience,
                                 restore_best_weights=True, verbose=1),
        callbacks.ModelCheckpoint(filepath=model_path, monitor="val_emotion_out_accuracy",
                                   save_best_only=True, save_format="h5", verbose=1),
        callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=10,
                                     min_lr=1e-6, verbose=1),
        tsf.CosineAnnealingLR(lr_max=LR, lr_min=1e-6, T_max=50),
    ]

    history = model.fit(
        data_gen(), steps_per_epoch=steps,
        validation_data=(X_val, {"emotion_out": y_val_oh, "language_out": y_lang_val}),
        epochs=epochs, callbacks=cb, verbose=1
    )
    return model, history


def ensemble_predict_emotion(models, X):
    all_probs = [m.predict(X, verbose=0)["emotion_out"] for m in models]
    avg_probs = np.mean(all_probs, axis=0)
    return np.argmax(avg_probs, axis=1), avg_probs


def evaluate_model(y_pred, y_test, emotion_labels):
    acc = np.mean(y_pred == y_test)
    report = classification_report(y_test, y_pred, target_names=emotion_labels,
                                    output_dict=True, zero_division=0)
    uar = np.mean([report[e]["recall"] for e in emotion_labels if e in report])
    print(f"\n  ── GNN-FiLM Test Results ──────────────────────────")
    print(f"  WAR (Accuracy) : {acc*100:.2f}%")
    print(f"  UAR            : {uar*100:.2f}%\n")
    print(classification_report(y_test, y_pred, target_names=emotion_labels, zero_division=0))

    rpath = RESULTS_DIR / "gnn_film_ser_report.txt"
    with open(rpath, "w") as f:
        f.write("=" * 55 + "\n")
        f.write("  GNN-FiLM -- Graph-Conditioned Language Adaptation for SER\n")
        f.write("=" * 55 + "\n\n")
        f.write(f"  WAR (Accuracy): {acc*100:.2f}%\n")
        f.write(f"  UAR           : {uar*100:.2f}%\n\n")
        f.write(classification_report(y_test, y_pred, target_names=emotion_labels, zero_division=0))
    print(f"  Report saved -> {rpath}")
    return acc, uar


def plot_graph_attention(model, lang_labels):
    """Visualise the learned attention matrix over the 4 language nodes --
    a direct, checkable artifact of what GNN-FiLM actually learned."""
    try:
        probe = keras.Model(inputs=model.input,
                             outputs=model.get_layer("GraphLanguageEncoder").output)
        dummy = np.zeros((1,) + model.input_shape[1:], dtype=np.float32)
        out = probe.predict(dummy, verbose=0)
        attn = out["graph_attention"]
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(attn, annot=True, fmt=".2f", cmap="Purples",
                    xticklabels=lang_labels, yticklabels=lang_labels, ax=ax,
                    vmin=0, vmax=1)
        ax.set_title("Learned language-graph attention\n(row = query language, col = attends-to)")
        plt.tight_layout()
        p = RESULTS_DIR / "gnn_film_language_attention.png"
        plt.savefig(p, dpi=150)
        plt.close()
        print(f"  Graph attention plot -> {p}")
    except Exception as e:
        print(f"  [INFO] graph attention visualisation skipped: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN -- same structure as train_ser_film.py
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 65)
    print("  train_ser_gnn_film.py")
    print("  GNN-FiLM: Graph-Conditioned Language Adaptation for SER")
    print("=" * 65)

    gpus = tf.config.list_physical_devices("GPU")
    print(f"\n  GPUs detected: {len(gpus)}")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    print("\n  Loading pre-extracted features from data_ML/features/ ...")
    X_train, y_emo_train, y_lang_train = tsf.load_split("train")
    X_val,   y_emo_val,   y_lang_val   = tsf.load_split("val")
    X_test,  y_emo_test,  y_lang_test  = tsf.load_split("test")

    emotion_labels, lang_labels = tsf.load_encoders()
    n_emotions, n_languages = len(emotion_labels), len(lang_labels)
    print(f"  Emotions  ({n_emotions}): {emotion_labels}")
    print(f"  Languages ({n_languages}): {lang_labels}")

    models, histories = [], []
    for i, seed in enumerate(SEEDS):
        print(f"\n  {'-'*60}\n  Model {i+1}/{len(SEEDS)}  seed={seed}\n  {'-'*60}")
        mpath = str(MODEL_DIR / f"gnn_film_seed{seed}_ML.h5")
        m, h = train_single(X_train, y_emo_train, y_lang_train,
                             X_val, y_emo_val, y_lang_val,
                             n_emotions, n_languages, seed, mpath)
        models.append(m); histories.append(h)

    y_pred, avg_probs = ensemble_predict_emotion(models, X_test)
    acc, uar = evaluate_model(y_pred, y_emo_test, emotion_labels)
    plot_graph_attention(models[0], lang_labels)

    print("\n" + "=" * 65)
    print(f"  GNN-FiLM WAR={acc*100:.2f}%  UAR={uar*100:.2f}%")
    print(f"  Compare against results_ML/film/film_ser_report.txt (plain FiLM)")
    print(f"  and results_ML/ser_report_ML.txt (no conditioning at all)")
    print("=" * 65)


if __name__ == "__main__":
    main()
