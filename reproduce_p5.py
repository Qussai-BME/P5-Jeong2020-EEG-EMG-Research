#!/usr/bin/env python3
"""P5 — cached-input model reproduction.

Starts from the 24 verified derived-feature caches shipped in Reproducibility/cache and re-runs the whole
modelling stage (strict leave-one-subject-out; StandardScaler + shrinkage-LDA fitted on the 23 training
participants only; EEG-only, EMG-only, early fusion, late fusion). It then checks the regenerated
trial-level predictions and participant-level macro-F1 against the shipped files and re-runs the statistics.

What this does NOT re-execute: raw BDF/TSV -> feature extraction (raw recordings are not redistributed;
see Reproducibility/scripts/legacy_original_pipeline/prepare_p5_raw_rerun.py for the original extraction code).

Usage:  python reproduce_p5.py --data-dir path/to/Reproducibility [--output-dir reproduction_output]
"""
import argparse, json, sys, hashlib
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data-dir", type=Path, required=True, help="Path to the extracted Reproducibility folder from the companion data archive")
parser.add_argument("--output-dir", type=Path, default=Path("reproduction_output"), help="Directory for the validation report")
args = parser.parse_args()
R = args.data_dir.expanduser().resolve()
OUT = args.output_dir.expanduser().resolve(); OUT.mkdir(parents=True, exist_ok=True)
checks = []
def check(name, ok, detail=""):
    checks.append(dict(check=name, passed=bool(ok), detail=str(detail))); print(("PASS " if ok else "FAIL ") + name, detail)

# 1. cache integrity
subs = sorted([p.stem for p in (R / "cache").glob("sub-*.npz")], key=lambda s: int(s.split("-")[1]))
bad = []
for s in subs:
    prov = json.loads((R / "cache" / f"{s}.provenance.json").read_text())
    if hashlib.sha256((R / "cache" / f"{s}.npz").read_bytes()).hexdigest() != prov["cache_sha256"]: bad.append(s)
check("24 caches present and SHA-256 matches provenance", len(subs) == 24 and not bad, f"n={len(subs)} bad={bad}")

# 2. load caches (+ label names from provenance event rows, in cache row order)
D, names = {}, {}
for s in subs:
    z = np.load(R / "cache" / f"{s}.npz")
    prov = json.loads((R / "cache" / f"{s}.provenance.json").read_text())
    ev = prov["source_event_rows"]; y = z["labels"].astype(int)
    for yi, e in zip(y, ev): names.setdefault(int(yi), e["label"]); assert names[int(yi)] == e["label"]
    D[s] = dict(eeg=z["eeg_features"], emg=z["emg_features"], y=y)
labels = [names[i] for i in sorted(names)]
check("11 class labels recovered from provenance", len(labels) == 11, labels)

# 3. strict LOSO (same recipe as the original implementation)
def fit(x, y): return make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")).fit(x, y)
rows = []
for held in subs:
    tr = [s for s in subs if s != held]
    Xe = np.concatenate([D[s]["eeg"] for s in tr]); Xm = np.concatenate([D[s]["emg"] for s in tr]); y = np.concatenate([D[s]["y"] for s in tr])
    me, mm, mf = fit(Xe, y), fit(Xm, y), fit(np.concatenate([Xe, Xm], 1), y)
    te = D[held]; pe, pm = me.predict_proba(te["eeg"]), mm.predict_proba(te["emg"]); pf = mf.predict_proba(np.concatenate([te["eeg"], te["emg"]], 1))
    P = {"eeg_only": pe, "emg_only": pm, "early_fusion": pf, "late_fusion": (pe + pm) / 2}
    for i in range(len(te["y"])):
        r = dict(subject_id=held, trial_index_in_cache=i, true_label=labels[te["y"][i]])
        for k, v in P.items(): r[k + "_prediction"] = labels[int(np.argmax(v[i]))]
        rows.append(r)
new = pd.DataFrame(rows)

# 4. compare with shipped trial-level predictions
old = pd.read_csv(R / "P5_TRIAL_LEVEL_PREDICTIONS.csv", usecols=["subject_id", "trial_index_in_cache", "true_label"] + [c + "_prediction" for c in ["eeg_only", "emg_only", "early_fusion", "late_fusion"]])
m = old.merge(new, on=["subject_id", "trial_index_in_cache"], suffixes=("_old", "_new"))
check("13,200 trial rows aligned", len(m) == len(old) == len(new) == 13200, len(m))
for c in ["eeg_only", "emg_only", "early_fusion", "late_fusion"]:
    agree = (m[c + "_prediction_old"] == m[c + "_prediction_new"]).mean()
    check(f"{c}: regenerated predictions identical to shipped", agree == 1.0, f"agreement={agree:.6f}")

# 5. participant-level macro-F1 against the archived statistics
J = json.loads((R / "P5_FINAL_STATISTICAL_RESULTS.json").read_text())
per = pd.DataFrame(J["per_subject_model_metrics"]) if isinstance(J["per_subject_model_metrics"], list) else None
f1 = {c: pd.Series({sid: f1_score(g.true_label, g[c + "_prediction"], average="macro", labels=labels, zero_division=0) for sid, g in new.groupby("subject_id")}) for c in ["eeg_only", "emg_only", "early_fusion", "late_fusion"]}
arch = {r["condition"]: r for r in J["descriptive"] if r["metric"] == "macro_f1"}
for c, key in [("eeg_only", "EEG-only LDA"), ("emg_only", "EMG-only LDA"), ("early_fusion", "Early-fusion LDA"), ("late_fusion", "Late-fusion LDA")]:
    a = [v for k, v in arch.items() if k.lower().startswith(key.lower()[:6])][0]["mean"]
    check(f"{c}: mean macro-F1 equals archived", abs(f1[c].mean() - a) < 1e-9, f"regenerated={f1[c].mean():.9f} archived={a:.9f}")

# 6. statistics
F = pd.DataFrame(f1); chi, p = stats.friedmanchisquare(*[F[c] for c in F.columns]); a = J["friedman"]
ach = a.get("statistic", a.get("chi2", a.get("chi_square")))
check("Friedman chi-square equals archived", abs(chi - float(ach)) < 1e-9, f"{chi:.6f} vs {float(ach):.6f}")
# 7. six pairwise contrasts (two-sided paired Wilcoxon, Holm over 6, mean difference, Cohen's dz); bootstrap CIs follow in step 8
import itertools
lab = {"EEG only": "eeg_only", "EMG only": "emg_only", "Early fusion": "early_fusion", "Late fusion": "late_fusion"}
archived = [r for r in J["pairwise"] if r["metric"] == "macro_f1"]
pairs = [(lab[r["condition"].split(" - ")[0]], lab[r["condition"].split(" - ")[1]]) for r in archived]
raw = np.array([stats.wilcoxon(F[a] - F[b]).pvalue for a, b in pairs]); o = np.argsort(raw); holm = np.zeros(len(raw)); run = 0.0
for i, j in enumerate(o): run = max(run, min(1.0, (len(raw) - i) * raw[j])); holm[j] = run
dmax = 0.0
for r, (a, b), pr, ph in zip(archived, pairs, raw, holm):
    d = (F[a] - F[b]).values; dz = d.mean() / d.std(ddof=1)
    dmax = max(dmax, abs(pr - r["p_value"]), abs(ph - r["p_holm"]), abs(dz - r["effect_size"]), abs(d.mean() - r["mean_difference"]))
check("six pairwise contrasts: raw p, Holm p, mean difference and Cohen's dz equal archived", len(archived) == 6 and dmax < 1e-9, f"max|diff|={dmax:.2e}")

# 8. percentile-bootstrap confidence intervals (means of three metrics; paired differences of macro-F1), replicating the archived seed sequence
colmap = {"eeg": "eeg_only", "emg": "emg_only", "early": "early_fusion", "late": "late_fusion"}
keys = []
for r in J["descriptive"]:
    if r["record_type"] == "descriptive" and r["condition"] not in keys and r["condition"].split()[0].lower() in colmap: keys.append(r["condition"])
keys = [k for k in dict.fromkeys(r["condition"] for r in J["descriptive"] if r["record_type"] == "descriptive")]
subs_sorted = sorted(new.subject_id.unique(), key=lambda t: int(t.split("-")[1]))
def per_subject(cond, metric):
    col = colmap[cond.split()[0].lower().replace("-", "")] + "_prediction"
    g = new.set_index("subject_id")
    fn = {"macro_f1": lambda t: f1_score(t.true_label, t[col], average="macro", labels=labels, zero_division=0), "accuracy": lambda t: (t.true_label == t[col]).mean(), "balanced_accuracy": lambda t: balanced_accuracy_score(t.true_label, t[col])}[metric]
    return np.array([fn(g.loc[[s]]) for s in subs_sorted])
rng = np.random.default_rng(20261110); Bn = 10000; worst = 0.0
for cond in keys:
    for metric in ("macro_f1", "accuracy", "balanced_accuracy"):
        v = per_subject(cond, metric); boot = v[rng.integers(0, len(v), size=(Bn, len(v)))].mean(axis=1); lo, hi = np.quantile(boot, [.025, .975])
        r = [x for x in J["descriptive"] if x["record_type"] == "descriptive" and x["condition"] == cond and x["metric"] == metric][0]; worst = max(worst, abs(r["ci95_low"] - lo), abs(r["ci95_high"] - hi), abs(r["mean"] - v.mean()))
for i, a in enumerate(keys):
    for b in keys[i + 1:]:
        d = per_subject(a, "macro_f1") - per_subject(b, "macro_f1"); boot = d[rng.integers(0, len(d), size=(Bn, len(d)))].mean(axis=1); lo, hi = np.quantile(boot, [.025, .975])
        r = [x for x in J["pairwise"] if x["condition"].replace(" ", "").lower() == f"{a} - {b}".replace(" ", "").lower() and x["metric"] == "macro_f1"]
        assert r, (a, b); worst = max(worst, abs(r[0]["ci95_low"] - lo), abs(r[0]["ci95_high"] - hi))
check("bootstrap 95% CIs of the 12 condition means (3 metrics) and the 6 paired macro-F1 differences re-derived with the archived seed", worst < 1e-9, f"max|diff|={worst:.2e}")

out = dict(passed=all(c["passed"] for c in checks), checks=checks, friedman_chi2=chi, friedman_p=p, macro_f1_means={k: float(v.mean()) for k, v in F.items()},
           scope="cached-input model reproduction: caches -> LOSO LDA -> predictions -> statistics. Raw -> cache extraction is NOT re-executed.")
(OUT / "P5_REPRODUCTION_REPORT.json").write_text(json.dumps(out, indent=2))
print("\nOVERALL:", "PASS" if out["passed"] else "FAIL"); sys.exit(0 if out["passed"] else 1)
