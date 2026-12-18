"""
split_dataset_ML.py
===================
Week 1 - Step 4: Stratified Train / Val / Test Split.

Reads:    data_ML/balanced_master_ML.csv
Outputs:  data_ML/train_ML.csv  (70%)
          data_ML/val_ML.csv    (15%)
          data_ML/test_ML.csv   (15%)

Balanced by language, speaker-disjoint: entire speakers are assigned to
one split only, so the same voice never appears in both train and test.
Per-language emotion balance is preserved because every speaker in these
corpora records (close to) the full emotion set.

Usage: python split_dataset_ML.py
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

BALANCED_CSV = Path("data_ML/balanced_master_ML.csv")
TRAIN_CSV    = Path("data_ML/train_ML.csv")
VAL_CSV      = Path("data_ML/val_ML.csv")
TEST_CSV     = Path("data_ML/test_ML.csv")

VAL_RATIO  = 0.15
TEST_RATIO = 0.15
SEED       = 42
MIN_SPEAKERS_TO_GROUP = 4  # below this, a language falls back to row-level split


def split_df(df: pd.DataFrame, test_size: float) -> tuple:
    """
    Speaker-disjoint split, computed independently per language so the
    held-out fraction stays close to test_size for every language.

    A language whose speaker count is too small to hold any speaker out
    without losing an emotion class falls back to the old row-level,
    emotion-stratified split for that language only (rare edge case).
    """
    rng = np.random.RandomState(SEED)
    left_parts, right_parts = [], []

    for _, sub in df.groupby("language"):
        speakers = sub["speaker_id"].unique()

        if len(speakers) < MIN_SPEAKERS_TO_GROUP:
            strat = sub["emotion"]
            counts = strat.value_counts()
            valid  = counts[counts >= 2].index
            sub_ok, sub_bad = sub[strat.isin(valid)], sub[~strat.isin(valid)]
            if len(sub_ok) == 0:
                left_parts.append(sub)
                continue
            l, r = train_test_split(sub_ok, test_size=test_size,
                                     stratify=sub_ok["emotion"], random_state=SEED)
            left_parts.append(pd.concat([l, sub_bad], ignore_index=True))
            right_parts.append(r)
            continue

        # Target the desired ROW-count ratio, not just speaker-count ratio:
        # speakers have uneven clip counts, so picking speakers by count
        # alone can badly skew the achieved split (e.g. 29% instead of 15%).
        sizes = sub.groupby("speaker_id").size()
        order = rng.permutation(len(speakers))
        shuffled       = speakers[order]
        shuffled_sizes = sizes.loc[shuffled].to_numpy()

        target_right = test_size * sizes.sum()
        right_speakers, running = set(), 0
        for spk, sz in zip(shuffled, shuffled_sizes):
            if running >= target_right:
                break
            # only take this speaker if it doesn't overshoot the target
            # by more than it would undershoot by skipping it
            if running == 0 or (target_right - running) >= sz / 2:
                right_speakers.add(spk)
                running += sz

        is_right = sub["speaker_id"].isin(right_speakers)
        left_parts.append(sub[~is_right])
        right_parts.append(sub[is_right])

    left  = pd.concat(left_parts, ignore_index=True) if left_parts else df.iloc[0:0]
    right = pd.concat(right_parts, ignore_index=True) if right_parts else df.iloc[0:0]
    return left, right


def print_split(name: str, df: pd.DataFrame):
    print(f"\n  ── {name} ({len(df)} files) ──────────────────────────")
    pivot = df.groupby(["language","emotion"])["file_path"].count().unstack(fill_value=0)
    print(pivot.to_string())


def main():
    print("=" * 60)
    print("  split_dataset_ML.py  --  Train/Val/Test Split")
    print("=" * 60)

    if not BALANCED_CSV.exists():
        print(f"\n  [!] {BALANCED_CSV} not found.")
        print("  Run balance_ML.py first.")
        return

    df = pd.read_csv(BALANCED_CSV)
    print(f"\n  Loaded {len(df)} balanced rows.")

    # Step 1: carve test
    rest, test = split_df(df, TEST_RATIO)

    # Step 2: carve val from remaining
    val_rel = VAL_RATIO / (1.0 - TEST_RATIO)
    train, val = split_df(rest, val_rel)

    # Save
    train.to_csv(TRAIN_CSV, index=False)
    val.to_csv(VAL_CSV,     index=False)
    test.to_csv(TEST_CSV,   index=False)

    print_split("TRAIN", train)
    print_split("VAL",   val)
    print_split("TEST",  test)

    total = len(train)+len(val)+len(test)
    print(f"\n  train={len(train)} ({len(train)/total:.0%})  "
          f"val={len(val)} ({len(val)/total:.0%})  "
          f"test={len(test)} ({len(test)/total:.0%})")

    print(f"\n  Splits saved: {TRAIN_CSV} | {VAL_CSV} | {TEST_CSV}")
    print("  Next step --> python extract_features_ML.py")
    print("=" * 60)


if __name__ == "__main__":
    main()