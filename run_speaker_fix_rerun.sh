#!/bin/bash
# Full re-run after fixing Telugu speaker IDs (SPK field, not session field).
# Old results backed up in _session_split_backup_2026-12-18/.
export PYTHONIOENCODING=utf-8
LOG="results_ML/rerun_speakerfix_log.txt"
echo "RERUN (telugu speaker fix) START: $(date)" > "$LOG"
stage () {
  echo "STAGE: $1   START: $(date)" >> "$LOG"
  shift
  "$@" >> "$LOG" 2>&1
  code=$?
  echo "STAGE END: $(date)   EXIT_CODE: $code" >> "$LOG"
  return $code
}
stage 1_split           python Splitdataset_ml.py          || exit 1
stage 2_features        python extract_features_ML.py      || exit 1
stage 3_lid             python train_lid_ML.py
stage 4_ser_baseline    python train_ser_ML.py
stage 5_evaluate        python evaluate_ML.py
stage 6_extract_w2v     python extract_wav2vec_ML.py
stage 7_ser_wav2vec     python train_ser_wav2vec.py
stage 8_ser_film        python train_ser_film.py
stage 9_mcnemar         python mcnemar_compare.py
stage 10_external       python evaluate_external_holdout.py
echo "ALL STAGES COMPLETE: $(date)" >> "$LOG"
