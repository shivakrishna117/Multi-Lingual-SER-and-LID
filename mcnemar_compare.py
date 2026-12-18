"""
mcnemar_compare.py
Paired McNemar tests between models on the same speaker-independent test set.
Reads results_ML/preds_{baseline,film,wav2vec}.npy (row 0 = true, row 1 = pred),
written by train_ser_ML.py, train_ser_film.py and train_ser_wav2vec.py.
Writes results_ML/mcnemar_report.txt.
"""
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, chi2
from sklearn.metrics import recall_score

RES = Path("results_ML")
names = [n for n in ["baseline", "film", "wav2vec"] if (RES / f"preds_{n}.npy").exists()]
preds = {n: np.load(RES / f"preds_{n}.npy") for n in names}

lines = ["Paired McNemar tests, speaker-independent test set", ""]
for n in names:
    y, p = preds[n]
    lines.append(f"{n:9s} n={len(y)}  ACC={np.mean(y == p)*100:.2f}%  "
                 f"UAR={recall_score(y, p, average='macro')*100:.2f}%")
lines.append("")

for a, b in combinations(names, 2):
    ya, pa = preds[a]
    yb, pb = preds[b]
    if len(ya) != len(yb) or not np.array_equal(ya, yb):
        lines.append(f"{a} vs {b}: SKIPPED, test labels differ (not the same test set/order)")
        continue
    ca, cb = pa == ya, pb == yb
    n01 = int(np.sum(ca & ~cb))   # a right, b wrong
    n10 = int(np.sum(~ca & cb))   # a wrong, b right
    if n01 + n10 == 0:
        p_exact, p_cc = 1.0, 1.0
    else:
        p_exact = binomtest(n01, n01 + n10, 0.5).pvalue
        stat = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
        p_cc = chi2.sf(stat, 1)
    lines.append(f"{a} vs {b}: {a}-only correct={n01}, {b}-only correct={n10}, "
                 f"exact p={p_exact:.4g}, chi2(cc) p={p_cc:.4g}")

out = "\n".join(lines)
print(out)
(RES / "mcnemar_report.txt").write_text(out + "\n", encoding="utf-8")
