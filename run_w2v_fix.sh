#!/bin/bash
# Re-run wav2vec stages after the torch import-order fix (stage 6 failed in the main re-run).
export PYTHONIOENCODING=utf-8
LOG="results_ML/rerun_w2v_fix_log.txt"
echo "W2V FIX RERUN START: $(date)" > "$LOG"
stage () {
  echo "STAGE: $1   START: $(date)" >> "$LOG"
  shift
  "$@" >> "$LOG" 2>&1
  code=$?
  echo "STAGE END: $(date)   EXIT_CODE: $code" >> "$LOG"
  return $code
}
stage 6_extract_w2v     python extract_wav2vec_ML.py     || exit 1
stage 7_ser_wav2vec     python train_ser_wav2vec.py      || exit 1
stage 9_mcnemar         python mcnemar_compare.py
echo "ALL STAGES COMPLETE: $(date)" >> "$LOG"
