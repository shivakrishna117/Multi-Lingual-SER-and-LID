#!/bin/bash
LOG="_leaky_split_backup/improvement_rerun_log.txt"
echo "IMPROVEMENT RETRAIN START: $(date)" > "$LOG"

echo "STAGE: baseline_with_classweights   START: $(date)" >> "$LOG"
python train_ser_ML.py >> "$LOG" 2>&1
echo "STAGE: baseline_with_classweights   END: $(date)   EXIT_CODE: $?" >> "$LOG"

echo "STAGE: eval_baseline   START: $(date)" >> "$LOG"
python evaluate_ML.py >> "$LOG" 2>&1
echo "STAGE: eval_baseline   END: $(date)   EXIT_CODE: $?" >> "$LOG"

echo "STAGE: film_with_classweights   START: $(date)" >> "$LOG"
python train_ser_film.py >> "$LOG" 2>&1
echo "STAGE: film_with_classweights   END: $(date)   EXIT_CODE: $?" >> "$LOG"

echo "ALL STAGES COMPLETE: $(date)" >> "$LOG"
