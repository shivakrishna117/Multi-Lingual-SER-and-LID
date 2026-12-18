# External Holdout Set (cross-corpus validation)

**Purpose:** the current train/test split (post speaker-leakage fix) is still
*within-corpus* — train and test come from the same recording sessions/setup
for each language (RAVDESS for English, EMO-DB for German, IESC for Hindi,
the in-house corpus for Telugu). Speaker-disjoint splitting removes speaker
leakage but not corpus leakage (same mic, same room, same acted-emotion
style). This folder holds a genuinely *external* test set — a different
dataset entirely — to check whether the model generalizes beyond the
training corpora's own quirks, or whether it has just learned to fit
RAVDESS/EMO-DB/IESC-specific recording artifacts.

**Isolation guarantee:** this folder is a sibling of `data_ML/`, `english_ML/`,
`german_ML/`, `hindi_ML/`, `telugu_ML/` — not nested inside any of them.
`preprocess_ML.py` hardcodes its four source directories explicitly
(`telugu_ML/telugu`, `hindi_ML/Indian Emotional Speech Corpora (IESC)`,
`german_ML/wav`, `english_ML`) and never scans the project root, so this
folder is structurally invisible to the training pipeline. No script in this
repo references `external_holdout/`. The model has not and cannot have seen
these files during training.

## english_cremad/ — READY (200 clips)

- **Source:** [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D)
  (Cao et al., 2014), downloaded via GitHub's LFS media endpoint.
- **License:** Open Data Commons ODbL v1.0 / DbCL v1.0 — free to use.
- **Why this and not RAVDESS:** `english_ML/` *is* RAVDESS (confirmed from
  filename convention `03-01-...-Actor.wav`). CREMA-D is a completely
  different corpus — different actors, different sentences, different
  recording setup — so it's a genuine out-of-corpus test, not a re-test on
  training data.
- **Selection:** 50 distinct actors x 4 emotions (angry/happy/neutral/sad —
  CREMA-D's disgust/fear clips were dropped to match the project's label
  set), one clip per actor per emotion, chosen deterministically. All files
  verified as 16kHz mono PCM WAV, matching this project's expected input
  format.
- **Manifest:** `english_cremad_manifest.csv` — same schema as
  `data_ML/balanced_master_ML.csv` (`file_path,emotion,language,speaker_id`),
  plus a `source_dataset` column, so it can be fed straight into the
  existing feature-extraction/evaluation code as a drop-in extra test set.
- Regenerate anytime with `python download_external_holdout.py` (idempotent
  — skips files already on disk).

## german_emodb_alt, hindi_external, telugu_external — NOT AVAILABLE

Searched for genuinely different corpora in the other three languages:

- **German:** `german_ML/` is already EMO-DB (Berlin Database of Emotional
  Speech), confirmed from its filename convention (`03a01Fa.wav`). No other
  free, immediately-downloadable German emotional speech corpus was found —
  the next-best options (FAU-AIBO, etc.) are either a very different domain
  (spontaneous child speech) or gated behind institutional access requests.
- **Hindi:** the best candidate (BhavVani, from the sitcom *Sarabhai vs
  Sarabhai*) is not freely downloadable — access requires submitting a
  Google Form and waiting for approval from the dataset authors
  (`github.com/NLP-SBILAB/CAMuLeNet`). Not something that can be obtained
  immediately.
- **Telugu:** no publicly downloadable Telugu emotional speech corpus was
  found at all. This is consistent with what Section 13 of the architecture
  document already flags as the project's biggest data gap.

**Recommendation:** present the CREMA-D cross-corpus number as an honest
extra data point, and name German/Hindi/Telugu external validation as a
concrete, well-scoped future-work item (with the Hindi form-request as an
actionable next step) rather than a gap to gloss over.
