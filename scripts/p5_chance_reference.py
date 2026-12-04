#!/usr/bin/env python3
"""P5 revision: chance-referenced analysis computed from the shipped trial-level predictions.

Post hoc (added at revision, after the primary analysis was locked). Reads
P5_TRIAL_LEVEL_PREDICTIONS.csv only; writes P5_CHANCE_REFERENCE.csv next to it.
Per condition: subject-level accuracy and macro-F1, one-sided-free (two-sided) Wilcoxon
signed-rank of subject accuracy against 1/11 with Holm correction over the four
conditions, number of subjects above 1/11, and prediction concentration
(share of all test predictions falling in the single most-predicted class).
"""
import argparse, pandas as pd, numpy as np
from scipy import stats
from sklearn.metrics import f1_score
from pathlib import Path

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data-dir", type=Path, required=True, help="Extracted Reproducibility directory")
parser.add_argument("--output", type=Path, required=True, help="CSV output path")
args=parser.parse_args()
here=args.data_dir.expanduser().resolve()
d = pd.read_csv(here / "P5_TRIAL_LEVEL_PREDICTIONS.csv",
                usecols=["subject_id", "true_label", "eeg_only_prediction", "emg_only_prediction",
                         "early_fusion_prediction", "late_fusion_prediction"])
labels = sorted(d.true_label.unique())
chance = 1 / len(labels)
conds = {"EEG-only": "eeg_only_prediction", "EMG-only": "emg_only_prediction",
         "Early fusion": "early_fusion_prediction", "Late fusion": "late_fusion_prediction"}
rows, pvals = [], []
for name, col in conds.items():
    acc = d.groupby("subject_id").apply(lambda g: (g.true_label == g[col]).mean())
    f1 = d.groupby("subject_id").apply(
        lambda g: f1_score(g.true_label, g[col], average="macro", labels=labels, zero_division=0))
    p = stats.wilcoxon(acc - chance).pvalue
    pvals.append(p)
    share = d[col].value_counts(normalize=True)
    rows.append(dict(condition=name, mean_accuracy=acc.mean(), mean_macro_f1=f1.mean(),
                     n_subjects_acc_above_chance=int((acc > chance).sum()), n_subjects=len(acc),
                     wilcoxon_p_vs_1_over_11=p, top_class=share.index[0], top_class_share=share.iloc[0],
                     n_classes_never_predicted=int(len(labels) - d[col].nunique())))
order = np.argsort(pvals); m = len(pvals); adj = np.zeros(m); run = 0
for r, i in enumerate(order):
    run = max(run, min(1.0, (m - r) * pvals[i])); adj[i] = run
for r, a in zip(rows, adj): r["p_holm_over_4"] = a
out = pd.DataFrame(rows)
out.to_csv(args.output.expanduser().resolve(), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(out.round(5).to_string(index=False))
print("true-label shares:", d.true_label.value_counts(normalize=True).round(4).to_dict())
