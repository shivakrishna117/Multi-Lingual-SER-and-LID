# Multilingual Speech Emotion Recognition and Language ID (LACE-FiLM)

Speech emotion recognition (SER) across four languages: Telugu, Hindi, German and English. A language-ID model predicts the language, and FiLM layers use it to condition the emotion classifier ("language-adaptive conditioning", LACE-FiLM). The project started as a Telugu-only emotion recogniser ([telugu-emotion-detection](https://github.com/shivakrishna117/telugu-emotion-detection-)) and grew to cover the other three languages, where labelled emotion data is also scarce.

## Data

| Language | Corpus | Notes |
|---|---|---|
| English | RAVDESS | acted, 24 speakers |
| German | EMO-DB | acted, 10 speakers |
| Hindi | IESC | acted |
| Telugu | in-house corpus | recorded for my B.Tech project; not public |

Four emotion classes: angry, happy, neutral, sad. Classes are balanced across languages by `balance_ML.py`.

**No audio, features or trained models are in this repo.** RAVDESS, EMO-DB and IESC have their own licences; get them from their sources (`download_guide_ML.py` lists where). The Telugu corpus is not public.

**External test sets.** The model is also tested on two corpora it never saw in training: CREMA-D (English) and PAVOQUE (German). See `external_holdout/README.md`.

## Evaluation protocol

- **Speaker-independent split.** No speaker appears in more than one of train, validation and test. An earlier version grouped Telugu clips by recording session instead of speaker, so test speakers had also been seen in training. That bug is fixed in `balance_ML.py` (speaker IDs) and `Splitdataset_ml.py` splits by speaker, and every result below comes from the corrected split.
- **Metric.** Unweighted average recall (UAR, the mean of per-class recalls) is the main metric, with accuracy alongside. Test results are reported per language too.
- **Significance.** `mcnemar_compare.py` runs paired McNemar tests between models on the same test clips.
- Augmentation is applied to training clips only, after the split.

## Results (speaker-independent test set)

| Model | UAR | Accuracy |
|---|---|---|
Test set: 343 clips from speakers never seen in training. Chance UAR is 25%.

| Model | UAR | Accuracy |
|---|---|---|
| Baseline MFCC MHA-CRNN-BiGRU (3-seed ensemble) | 68.8% | 68.2% |
| + LACE-FiLM conditioning | 66.6% | 67.1% |
| wav2vec 2.0 features + FiLM + contrastive/prototypical losses + TTA | **74.0%** | 74.1% |

Baseline UAR per language: English 60.4%, German 73.8%, Hindi 89.6%, Telugu 49.5% (Telugu has only 51 test clips).

Language ID: 98.3% accuracy, 97.7% UAR.

McNemar test, baseline vs FiLM: 37 clips only the baseline gets right, 33 only FiLM gets right, exact p = 0.72. **FiLM conditioning gives no significant gain on this split.** Baseline vs wav2vec: 37 vs 57 clips, exact p = 0.049, so the wav2vec model is better at the 5% level, though only just. FiLM vs wav2vec: p = 0.015.

External holdout (baseline, 200 clips each, never seen in training):

| Corpus | UAR | Same-language in-corpus UAR |
|---|---|---|
| CREMA-D (English) | 53.5% | 60.4% |
| PAVOQUE (German) | 28.0% | 73.8% |

The model transfers reasonably to CREMA-D but collapses on PAVOQUE, predicting "sad" for most clips. EMO-DB, the only German training corpus, has 10 speakers, so German emotion cues learned from it don't carry over to a new recording setup.

The wav2vec model changes several things at once (features, losses and test-time augmentation), so its gain over the baseline can't be put down to wav2vec features alone.

`kfold_cv_ML.py` holds an earlier grouped k-fold experiment. Its numbers are not reported here: that run was done before the split fix and its results are not trustworthy.

## Pipeline

```
preprocess_ML.py          resample to 16 kHz, trim, normalise (all 4 corpora)
balance_ML.py             speaker IDs, class balancing
Splitdataset_ml.py        speaker-disjoint train/val/test split
extract_features_ML.py    MFCC features, augmentation on train only
train_lid_ML.py           language-ID model
train_ser_ML.py           baseline SER ensemble (MHA-CRNN-BiGRU)
evaluate_ML.py            per-language report
extract_wav2vec_ML.py     wav2vec 2.0 (facebook/wav2vec2-base) embeddings
train_ser_wav2vec.py      wav2vec SER model
train_ser_film.py         LACE-FiLM SER model
mcnemar_compare.py        paired significance tests
evaluate_external_holdout.py   CREMA-D / PAVOQUE test
```

`run_speaker_fix_rerun.sh` runs the whole pipeline from the split onwards and logs each stage.

Other files: `english_ser_ml.py` (English-only baseline), `train_ser_gnn_film.py` (experimental graph-conditioned variant, not in the results), `app_ML/` and `present_ML.py` (Streamlit demo), `doc_assets/` (architecture figures).

## Setup

```
pip install tensorflow==2.13 librosa pandas scikit-learn matplotlib tqdm joblib transformers torch streamlit
```

Place the corpora as `download_guide_ML.py` describes, run `preprocess_ML.py` and `balance_ML.py`, then `bash run_speaker_fix_rerun.sh`. Training uses TensorFlow on CPU; the wav2vec extraction uses a GPU through PyTorch if one is available.

## Limitations

- All four training corpora are acted speech, and three are small. Speaker-disjoint splits remove speaker leakage but not corpus effects (same microphones and rooms), which is why the external holdout matters.
- Telugu has the fewest speakers, so its per-language numbers have wide uncertainty.
- Results come from one train/validation/test split.
