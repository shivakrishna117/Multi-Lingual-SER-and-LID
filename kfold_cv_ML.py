"""
kfold_cv_ML.py
===============
Generic grouped, stratified k-fold cross-validation harness for comparing
SER architectures on THIS project's already-extracted features.

Why this exists
----------------
Every architecture comparison so far (baseline vs FiLM vs GNN-FiLM) uses
one fixed train/val/test split. With only 10-30 speakers per language and
~300-450 held-out clips, a single split cannot reliably resolve a few
points of accuracy difference -- this is exactly why the FiLM-vs-baseline
McNemar test came back p=0.57 (see results_ML/ and the project report).

This script fixes that by rotating WHICH speakers are held out, K times,
and aggregating -- giving a real distribution of per-fold results instead
of one point estimate, and a paired statistical test across folds.

It does NOT re-extract audio. It reuses the feature tensors already saved
by extract_features_ML.py (data_ML/features/{train,val,test}_ML.npz),
pooling only the ORIGINAL (non-augmented) rows back together -- augmented
("__aug") rows are dropped for the CV pool specifically to avoid an
augmented copy and its original landing in different folds, which would
be a subtler, correlated form of leakage. Mixup + SpecAugment (already
built into each architecture's own data generator) remain the only
augmentation during CV training.

Does NOT modify or overwrite Splitdataset_ml.py, extract_features_ML.py,
or any existing training script -- it only imports from them.

Usage:
    python kfold_cv_ML.py --candidates baseline,film,gnn_film \\
                           --folds 5 --epochs 80 --patience 15

    python kfold_cv_ML.py --smoke-test     # tiny, fast correctness check
"""

import os, sys, argparse, warnings
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import numpy as np
import pandas as pd
from pathlib import Path

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import callbacks
from sklearn.metrics import classification_report

FEAT_ROOT    = Path("data_ML/features")
BALANCED_CSV = Path("data_ML/balanced_master_ML.csv")
RESULTS_DIR  = Path("results_ML/kfold_cv")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 32
SEED       = 42


# ══════════════════════════════════════════════════════════════════════════
# 1. POOL ALL ORIGINAL (NON-AUGMENTED) ROWS BACK TOGETHER
# ══════════════════════════════════════════════════════════════════════════

def load_pool():
    """
    Recombine train/val/test .npz into one pool of ORIGINAL rows only,
    with speaker_id recovered by joining back to balanced_master_ML.csv
    on file_path (the npz files don't store speaker_id directly).
    """
    Xs, y_emos, y_langs, files = [], [], [], []
    for split in ["train", "val", "test"]:
        d = np.load(FEAT_ROOT / f"{split}_ML.npz", allow_pickle=True)
        X, y_emo, y_lang, f = d["X"], d["y_emotion"], d["y_language"], d["files"]
        keep = np.array([not str(fp).endswith("__aug") for fp in f])
        Xs.append(X[keep]); y_emos.append(y_emo[keep]); y_langs.append(y_lang[keep])
        files.append(f[keep])

    X      = np.concatenate(Xs, axis=0).astype(np.float32)
    y_emo  = np.concatenate(y_emos, axis=0).astype(np.int32)
    y_lang = np.concatenate(y_langs, axis=0).astype(np.int32)
    files  = np.concatenate(files, axis=0)

    meta = pd.read_csv(BALANCED_CSV)[["file_path", "speaker_id", "language"]]
    meta = meta.set_index("file_path")
    speaker_id = np.array([meta.loc[fp, "speaker_id"] if fp in meta.index else "unk"
                            for fp in files])
    language_str = np.array([meta.loc[fp, "language"] if fp in meta.index else "unk"
                              for fp in files])

    n_unmatched = int(np.sum(speaker_id == "unk"))
    if n_unmatched:
        print(f"  [WARN] {n_unmatched}/{len(files)} rows could not be matched back "
              f"to balanced_master_ML.csv by file_path -- check for path formatting "
              f"drift between the two.")

    enc = np.load(FEAT_ROOT / "encoders_ML.npz", allow_pickle=True)
    emotion_labels, lang_labels = list(enc["emotions"]), list(enc["languages"])

    print(f"  Pooled {len(X)} original clips (augmented copies excluded).")
    return {
        "X": X, "y_emo": y_emo, "y_lang": y_lang, "files": files,
        "speaker_id": speaker_id, "language_str": language_str,
        "emotion_labels": emotion_labels, "lang_labels": lang_labels,
    }


# ══════════════════════════════════════════════════════════════════════════
# 2. GROUPED, STRATIFIED K-FOLD SPEAKER ASSIGNMENT
# ══════════════════════════════════════════════════════════════════════════

def make_speaker_folds(pool, k, seed=SEED):
    """
    Assign every speaker to exactly one of k folds, independently per
    language (so every fold still contains all languages), targeting
    each fold's ROW-count share as evenly as possible -- same row-count-
    aware greedy logic as the corrected Splitdataset_ml.py split, just
    repeated k times instead of once.

    Returns: dict speaker_id -> fold_index (0..k-1)
    """
    rng = np.random.RandomState(seed)
    speaker_fold = {}

    df = pd.DataFrame({"speaker_id": pool["speaker_id"], "language": pool["language_str"]})
    for _, sub in df.groupby("language"):
        sizes = sub.groupby("speaker_id").size()
        speakers = sizes.index.to_numpy()
        order = rng.permutation(len(speakers))
        speakers = speakers[order]
        sizes = sizes.loc[speakers].to_numpy()

        total = sizes.sum()
        target_per_fold = total / k
        fold_running = np.zeros(k)
        for spk, sz in zip(speakers, sizes):
            # assign to whichever fold is currently furthest below its target
            fold_idx = int(np.argmin(fold_running - target_per_fold))
            speaker_fold[spk] = fold_idx
            fold_running[fold_idx] += sz

    return speaker_fold


def fold_masks(pool, speaker_fold, fold_idx):
    fold_of_row = np.array([speaker_fold.get(s, -1) for s in pool["speaker_id"]])
    test_mask  = fold_of_row == fold_idx
    train_mask = ~test_mask
    return train_mask, test_mask


def carve_val_from_train(pool, train_mask, speaker_fold, val_frac=0.15, seed=SEED):
    """Speaker-disjoint validation subset carved out of a fold's training rows."""
    rng = np.random.RandomState(seed)
    train_speakers = np.unique(pool["speaker_id"][train_mask])
    shuffled = train_speakers[rng.permutation(len(train_speakers))]
    n_val = max(1, int(round(len(shuffled) * val_frac)))
    val_speakers = set(shuffled[:n_val])

    is_val_speaker = np.isin(pool["speaker_id"], list(val_speakers))
    val_mask   = train_mask & is_val_speaker
    fit_mask   = train_mask & ~is_val_speaker
    return fit_mask, val_mask


# ══════════════════════════════════════════════════════════════════════════
# 3. NORMALIZATION -- fit on this fold's training rows only
# ══════════════════════════════════════════════════════════════════════════

def fit_normalise(X_fit):
    mean = X_fit.mean(axis=(0, 1), keepdims=True)
    std  = X_fit.std(axis=(0, 1), keepdims=True) + 1e-8
    return mean, std


# ══════════════════════════════════════════════════════════════════════════
# 4. CANDIDATE ADAPTERS -- unify baseline / FiLM / GNN-FiLM under one API
# ══════════════════════════════════════════════════════════════════════════

def _mixup_gen(builder_module, X, y_emo_oh, y_lang, batch_size, is_multitask):
    def gen():
        while True:
            idx = np.random.permutation(len(X))
            for s in range(0, len(X), batch_size):
                b = idx[s:s + batch_size]
                Xb, yb = builder_module.mixup_batch(X[b], y_emo_oh[b], alpha=0.4)
                if is_multitask:
                    yield Xb, {"emotion_out": yb, "language_out": y_lang[b]}
                else:
                    yield Xb, yb
    return gen


def make_candidate(name):
    """
    Returns a dict describing one architecture in a uniform way:
        build(input_shape, n_emo, n_lang) -> keras.Model
        compile(model, cw_arr) -> None    -- cw_arr: per-class weights for THIS fold
        data_gen(X, y_emo_oh, y_lang, batch_size) -> generator
        predict_proba(model, X) -> (N, n_emotions) array
        val_target(y_emo_oh, y_lang) -> whatever validation_data needs
        monitor -> early-stopping metric name

    cw_arr is recomputed per fold (class balance shifts slightly with
    which speakers land in which fold) -- same class-weighted focal loss
    fix applied to the standalone training scripts.
    """
    if name == "baseline":
        import train_ser_ML as base
        return {
            "name": "baseline",
            "build": lambda shape, ne, nl: base.build_model(shape, ne),
            "compile": lambda m, cw_arr: m.compile(
                optimizer=keras.optimizers.Adam(base.LR),
                loss=base.focal_loss(gamma=2.0, alpha=0.25, label_smoothing=0.1,
                                      class_weights=cw_arr),
                metrics=["accuracy"]),
            "data_gen": lambda X, ye, yl, bs: _mixup_gen(base, X, ye, yl, bs, False)(),
            "predict_proba": lambda m, X: m.predict(X, verbose=0),
            "val_target": lambda ye, yl: ye,
            "monitor": "val_accuracy",
        }
    if name == "film":
        import train_ser_film as film
        return {
            "name": "film",
            "build": film.build_lace_film_model,
            "compile": lambda m, cw_arr: m.compile(
                optimizer=keras.optimizers.Adam(film.LR),
                loss={"emotion_out": film.focal_loss(gamma=2.0, alpha=0.25, label_smoothing=0.1,
                                                      class_weights=cw_arr),
                      "language_out": "sparse_categorical_crossentropy"},
                loss_weights={"emotion_out": 1.0, "language_out": film.LAMBDA_LID},
                metrics={"emotion_out": "accuracy", "language_out": "accuracy"}),
            "data_gen": lambda X, ye, yl, bs: _mixup_gen(film, X, ye, yl, bs, True)(),
            "predict_proba": lambda m, X: m.predict(X, verbose=0)["emotion_out"],
            "val_target": lambda ye, yl: {"emotion_out": ye, "language_out": yl},
            "monitor": "val_emotion_out_accuracy",
        }
    if name == "gnn_film":
        import train_ser_gnn_film as gnn
        return {
            "name": "gnn_film",
            "build": gnn.build_gnn_film_model,
            "compile": lambda m, cw_arr: m.compile(
                optimizer=keras.optimizers.Adam(gnn.LR),
                loss={"emotion_out": gnn.tsf.focal_loss(gamma=2.0, alpha=0.25, label_smoothing=0.1,
                                                         class_weights=cw_arr),
                      "language_out": "sparse_categorical_crossentropy"},
                loss_weights={"emotion_out": 1.0, "language_out": gnn.LAMBDA_LID},
                metrics={"emotion_out": "accuracy", "language_out": "accuracy"}),
            "data_gen": lambda X, ye, yl, bs: _mixup_gen(gnn.tsf, X, ye, yl, bs, True)(),
            "predict_proba": lambda m, X: m.predict(X, verbose=0)["emotion_out"],
            "val_target": lambda ye, yl: {"emotion_out": ye, "language_out": yl},
            "monitor": "val_emotion_out_accuracy",
        }
    raise ValueError(f"Unknown candidate: {name}")


# ══════════════════════════════════════════════════════════════════════════
# 5. ONE FOLD, ONE CANDIDATE
# ══════════════════════════════════════════════════════════════════════════

def get_class_weights(y, n_classes):
    """Inverse-frequency weights: w_k = N / (K * n_k). Recomputed per fold
    since the class balance among the fit rows shifts fold to fold."""
    counts = np.bincount(y, minlength=n_classes).astype(float)
    total  = float(len(y))
    weights = total / (n_classes * np.maximum(counts, 1))
    return [weights[i] for i in range(n_classes)]


def run_one_fold(candidate, pool, fit_mask, val_mask, test_mask,
                  n_emotions, n_languages, epochs, patience, seed=SEED):
    tf.random.set_seed(seed)
    np.random.seed(seed)

    X_fit, y_emo_fit, y_lang_fit = pool["X"][fit_mask], pool["y_emo"][fit_mask], pool["y_lang"][fit_mask]
    X_val, y_emo_val, y_lang_val = pool["X"][val_mask], pool["y_emo"][val_mask], pool["y_lang"][val_mask]
    X_test, y_emo_test, y_lang_test = pool["X"][test_mask], pool["y_emo"][test_mask], pool["y_lang"][test_mask]

    mean, std = fit_normalise(X_fit)
    X_fit  = (X_fit  - mean) / std
    X_val  = (X_val  - mean) / std
    X_test = (X_test - mean) / std

    y_emo_oh_fit = keras.utils.to_categorical(y_emo_fit, n_emotions)
    y_emo_oh_val = keras.utils.to_categorical(y_emo_val, n_emotions)

    cw_arr = get_class_weights(y_emo_fit, n_emotions)
    model = candidate["build"](X_fit.shape[1:], n_emotions, n_languages)
    candidate["compile"](model, cw_arr)

    steps = max(1, len(X_fit) // BATCH_SIZE)
    gen = candidate["data_gen"](X_fit, y_emo_oh_fit, y_lang_fit, BATCH_SIZE)

    cb = [callbacks.EarlyStopping(monitor=candidate["monitor"], patience=patience,
                                   restore_best_weights=True, verbose=0)]

    model.fit(gen, steps_per_epoch=steps,
              validation_data=(X_val, candidate["val_target"](y_emo_oh_val, y_lang_val)),
              epochs=epochs, callbacks=cb, verbose=0)

    probs = candidate["predict_proba"](model, X_test)
    y_pred = np.argmax(probs, axis=1)

    overall_acc = float(np.mean(y_pred == y_emo_test))
    report = classification_report(y_emo_test, y_pred, target_names=pool["emotion_labels"],
                                    output_dict=True, zero_division=0)
    overall_uar = float(np.mean([report[e]["recall"] for e in pool["emotion_labels"] if e in report]))

    per_lang = {}
    for li, lang in enumerate(pool["lang_labels"]):
        m = y_lang_test == li
        if m.sum() == 0:
            continue
        per_lang[lang] = {
            "n": int(m.sum()),
            "acc": float(np.mean(y_pred[m] == y_emo_test[m])),
        }

    return {"acc": overall_acc, "uar": overall_uar, "per_lang": per_lang,
            "y_pred": y_pred, "y_true": y_emo_test}


# ══════════════════════════════════════════════════════════════════════════
# 6. FULL K-FOLD SWEEP + AGGREGATION
# ══════════════════════════════════════════════════════════════════════════

def run_kfold(candidate_names, k, epochs, patience, seed=SEED):
    pool = load_pool()
    n_emotions, n_languages = len(pool["emotion_labels"]), len(pool["lang_labels"])
    speaker_fold = make_speaker_folds(pool, k, seed=seed)

    results = {name: [] for name in candidate_names}

    for fold_idx in range(k):
        print(f"\n{'='*60}\n  FOLD {fold_idx+1}/{k}\n{'='*60}")
        train_mask, test_mask = fold_masks(pool, speaker_fold, fold_idx)
        fit_mask, val_mask = carve_val_from_train(pool, train_mask, speaker_fold, seed=seed)

        # verify disjointness every fold, every run -- zero tolerance
        assert not (set(pool["speaker_id"][fit_mask]) & set(pool["speaker_id"][test_mask]))
        assert not (set(pool["speaker_id"][val_mask]) & set(pool["speaker_id"][test_mask]))

        print(f"  fit={fit_mask.sum()}  val={val_mask.sum()}  test={test_mask.sum()}")

        for name in candidate_names:
            candidate = make_candidate(name)
            r = run_one_fold(candidate, pool, fit_mask, val_mask, test_mask,
                              n_emotions, n_languages, epochs, patience, seed=seed)
            results[name].append(r)
            print(f"  [{name:10s}] fold {fold_idx+1}: acc={r['acc']*100:.1f}%  uar={r['uar']*100:.1f}%  "
                  f"telugu={r['per_lang'].get('telugu',{}).get('acc',float('nan'))*100:.1f}%")

    summarize(results, candidate_names, pool["lang_labels"])
    return results


def summarize(results, candidate_names, lang_labels):
    print(f"\n{'='*60}\n  K-FOLD SUMMARY (mean +/- std across folds)\n{'='*60}")
    rows = []
    for name in candidate_names:
        accs = [r["acc"] for r in results[name]]
        uars = [r["uar"] for r in results[name]]
        row = {"candidate": name, "acc_mean": np.mean(accs), "acc_std": np.std(accs),
               "uar_mean": np.mean(uars), "uar_std": np.std(uars)}
        for lang in lang_labels:
            vals = [r["per_lang"].get(lang, {}).get("acc", np.nan) for r in results[name]]
            row[f"{lang}_mean"] = np.nanmean(vals)
            row[f"{lang}_std"] = np.nanstd(vals)
        rows.append(row)
        print(f"  {name:10s}  acc={row['acc_mean']*100:.1f}%+/-{row['acc_std']*100:.1f}  "
              f"uar={row['uar_mean']*100:.1f}%+/-{row['uar_std']*100:.1f}  " +
              "  ".join(f"{l}={row[f'{l}_mean']*100:.1f}%" for l in lang_labels))

    df = pd.DataFrame(rows)
    out = RESULTS_DIR / "kfold_summary.csv"
    df.to_csv(out, index=False)
    print(f"\n  Saved -> {out}")

    if len(candidate_names) == 2:
        paired_test(results, candidate_names, lang_labels)


def paired_test(results, candidate_names, lang_labels):
    """Paired comparison across folds -- the point of doing k-fold at all."""
    from scipy import stats
    a, b = candidate_names
    print(f"\n  ── Paired fold-wise comparison: {a} vs {b} ──")
    for metric_name, getter in [
        ("overall acc", lambda r: r["acc"]),
        ("overall uar", lambda r: r["uar"]),
    ] + [(f"{lang} acc", lambda r, lang=lang: r["per_lang"].get(lang, {}).get("acc", np.nan))
         for lang in lang_labels]:
        va = np.array([getter(r) for r in results[a]])
        vb = np.array([getter(r) for r in results[b]])
        diffs = vb - va
        if len(diffs) >= 2 and not np.all(np.isnan(diffs)):
            t_stat, p_val = stats.ttest_rel(vb, va, nan_policy="omit")
            print(f"    {metric_name:14s}  mean Δ({b}-{a})={np.nanmean(diffs)*100:+.2f}pp  "
                  f"paired t-test p={p_val:.3f}")


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", default="baseline,film,gnn_film")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--smoke-test", action="store_true",
                     help="tiny fast run (2 folds, 2 epochs) to verify correctness only")
    args = ap.parse_args()

    if args.smoke_test:
        args.folds, args.epochs, args.patience = 2, 2, 2

    gpus = tf.config.list_physical_devices("GPU")
    print(f"GPUs: {len(gpus)}  (CPU-only expected on this machine)")

    names = args.candidates.split(",")
    print(f"Candidates: {names}   Folds: {args.folds}   "
          f"Epochs<= {args.epochs}   Patience: {args.patience}")

    run_kfold(names, args.folds, args.epochs, args.patience)


if __name__ == "__main__":
    main()
