#!/usr/bin/env python3
"""Regenerates the current P5 submission figures from the shipped trial-level predictions and archived statistics:
main Figures 1–3, Supplementary Figures S2–S4, and the graphical abstract. Supplementary Figure S1
is a conceptual reproducibility-boundary diagram supplied with the manuscript assets.
Usage: python p5_make_figures.py --data-dir <Reproducibility> --output-dir <figures>
"""
import argparse, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy import stats
from sklearn.metrics import f1_score

here = Path(__file__).resolve().parent.parent
parser = argparse.ArgumentParser(description="Regenerate P5 figures from the released trial-level predictions and statistics")
parser.add_argument("--data-dir", type=Path, default=here, help="Directory containing P5 predictions and statistics")
parser.add_argument("--output-dir", type=Path, default=here / "figures", help="Output directory for regenerated figures")
args = parser.parse_args()
data_dir = args.data_dir.resolve(); out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
C = {"EEG-only": "#0072B2", "EMG-only": "#E69F00", "Early fusion": "#CC79A7", "Late fusion": "#009E73"}
COLS = {"EEG-only": "eeg_only_prediction", "EMG-only": "emg_only_prediction",
        "Early fusion": "early_fusion_prediction", "Late fusion": "late_fusion_prediction"}
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 100})

d = pd.read_csv(data_dir / "P5_TRIAL_LEVEL_PREDICTIONS.csv",
                usecols=["subject_id", "true_label"] + list(COLS.values()))
labs = sorted(d.true_label.unique())
groups = list(d.groupby("subject_id", sort=True))
f1 = pd.DataFrame({k: pd.Series({sid: f1_score(g.true_label, g[c], average="macro", labels=labs, zero_division=0) for sid, g in groups}) for k, c in COLS.items()})
acc = pd.DataFrame({k: pd.Series({sid: (g.true_label == g[c]).mean() for sid, g in groups}) for k, c in COLS.items()})
J = json.load(open(data_dir / "P5_FINAL_STATISTICAL_RESULTS.json", encoding="utf-8"))
ci = {}
for r in J["descriptive"]:
    if r["metric"] in ("macro_f1", "accuracy"):
        ci[(r["condition"].replace(" only", "-only").replace("Early fusion LDA", "Early fusion"), r["metric"])] = (r["mean"], r["ci95_low"], r["ci95_high"])
def get_ci(cond, metric):
    for (c, m), v in ci.items():
        if m == metric and c.lower().startswith(cond.lower()[:5]): return v
DUMMY, CHANCE = 0.09046480333767688, 1 / 11
rng = np.random.default_rng(7)

# ---------- Main Figure 1: design ----------
fig, ax = plt.subplots(figsize=(10.4, 5.4)); ax.set_xlim(0, 100); ax.set_ylim(0, 56); ax.axis("off")
def box(x, y, w, h, text, fc, ec, bold=False, fs=8.4, tc="#222"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2,rounding_size=1.2", fc=fc, ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color=tc, linespacing=1.4)
ax.text(1, 54, "A  Cohort definition", fontsize=11, fontweight="bold", color="#2b1d4f")
for i, (t, fc, ec) in enumerate([("25 participants\nin source record", "#eaf1f7", "#b5c3d0"),
                                 ("sub-23: third MI run\nmissing; no compatible\nrecord elsewhere", "#fdeceb", "#e3b5b0"),
                                 ("24 subjects\n(sub-1…22, 24, 25)\n3 MI runs · 11 labels", "#e5f3ea", "#a9cdb6"),
                                 ("550 trials / subject\n(grasp_cup capped at\n50 in sub-14, sub-16)", "#e5f3ea", "#a9cdb6"),
                                 ("13,200 trials / condition\n24 folds × 4 conditions\n= 96 subject results", "#f1eef8", "#c6b9e0")]):
    box(1 + i * 19.6, 38, 17, 12, t, fc, ec, bold=(i == 4), tc="#5b3a9c" if i == 4 else "#222")
    if i < 4: ax.annotate("", xy=(18.9 + i * 19.6, 44), xytext=(18.1 + i * 19.6, 44), arrowprops=dict(arrowstyle="->", color="#6a7487", lw=1.5))
ax.text(1, 33, "B  Features and the four fixed pipelines (LDA throughout; scalers and models fit on the 23 training subjects only)",
        fontsize=9.6, fontweight="bold", color="#2b1d4f")
box(1, 19, 24, 10, "EEG · 60 channels\n\nlog-power 8–12, 13–30 Hz\n→ 120 features", "#e8f1fb", "#9dbbe0", tc="#0b4f80")
box(1, 3, 24, 10, "EMG · 7 channels\n\nMAV · RMS · waveform length\n→ 21 features", "#fff3d9", "#e9cf86", tc="#8a5a00")
ax.annotate("", xy=(33, 24), xytext=(26, 24), arrowprops=dict(arrowstyle="->", color="#6a7487", lw=1.5))
ax.annotate("", xy=(33, 8), xytext=(26, 8), arrowprops=dict(arrowstyle="->", color="#6a7487", lw=1.5))
for k, (name, rule, y) in enumerate([("EEG-only", "EEG LDA", 26), ("EMG-only", "EMG LDA", 20), ("Early fusion", "concatenate · 141 features → one LDA", 14), ("Late fusion", "mean of EEG-LDA and EMG-LDA class probabilities", 8)]):
    ax.add_patch(FancyBboxPatch((33, y - 2.2), 65, 4.8, boxstyle="round,pad=0.1,rounding_size=0.6", fc="white", ec=C[name], lw=2))
    ax.add_patch(plt.Rectangle((33, y - 2.2), 1.2, 4.8, fc=C[name], ec="none"))
    ax.text(36, y + 0.2, name, fontsize=9.4, fontweight="bold", va="center"); ax.text(52, y + 0.2, rule, fontsize=9, va="center")
fig.savefig(out / "fig1_design.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------- Main Figure 2: chance-referenced results ----------
fig, axs = plt.subplots(1, 2, figsize=(8.4, 4.0))
for ax, tab, metric, ref, rl, ttl in [(axs[0], f1, "macro_f1", DUMMY, "stratified dummy 0.0905", "A  Macro-F1 (primary endpoint)"),
                                       (axs[1], acc, "accuracy", CHANCE, "uniform chance 1/11 = 0.0909", "B  Accuracy (secondary)")]:
    for i, k in enumerate(COLS):
        y = tab[k].values; ax.scatter(i + rng.uniform(-0.17, 0.17, len(y)), y, s=16, color=C[k], alpha=0.55, lw=0, zorder=2)
        m, lo, hi = get_ci(k, metric); ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="D", color="black", ms=6, capsize=4, lw=1.6, zorder=3)
    ax.axhline(ref, ls="--", color="#b22222", lw=1.3, label=rl); ax.legend(frameon=False, loc="upper center", fontsize=7.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(list(COLS), fontsize=9.5); ax.set_title(ttl, loc="left", fontweight="bold", fontsize=11)
    ax.set_ylabel("held-out-subject " + ("macro-F1" if metric == "macro_f1" else "accuracy")); ax.set_xlim(-0.6, 3.6)
    ax.grid(axis="y", alpha=0.25)
fig.tight_layout(); fig.savefig(out / "Fig2_results_against_reference_levels.png", dpi=200, facecolor="white"); plt.close(fig)

# ---------- Main Figure 3: pairwise inference ----------
# Bootstrap Cohen's dz intervals from participant-level macro-F1 contrasts using the archived seed.
labmap = {"EEG only": "EEG-only", "EMG only": "EMG-only", "Early fusion": "Early fusion", "Late fusion": "Late fusion"}
P = [dict(r) for r in J["pairwise"] if r["metric"] == "macro_f1"]
rng_pair = np.random.default_rng(20261110)
for r in P:
    left, right = r["condition"].split(" - ")
    delta = (f1[labmap[left]] - f1[labmap[right]]).to_numpy()
    boots = delta[rng_pair.integers(0, len(delta), size=(10000, len(delta)))]
    dz_boot = boots.mean(axis=1) / boots.std(axis=1, ddof=1)
    r["dz_boot_low"], r["dz_boot_high"] = np.quantile(dz_boot, [0.025, 0.975])
P = sorted(P, key=lambda x: abs(float(x["effect_size"])), reverse=True)
cond_labels = ["EEG only", "EMG only", "Early fusion", "Late fusion"]
index = {v:i for i,v in enumerate(cond_labels)}
mat = np.full((4,4), np.nan)
for r in J["pairwise"]:
    if r["metric"] != "macro_f1": continue
    a, b = r["condition"].split(" - "); mat[index[a], index[b]] = float(r["p_holm"])
fig, axs = plt.subplots(1, 2, figsize=(10.2, 4.0), gridspec_kw={"width_ratios": [1.0, 2.05], "wspace": 0.52})
# Panel A: upper-triangular Holm-adjusted p-value matrix.
ax0 = axs[0]
for i in range(4):
    for j in range(4):
        if j <= i: continue
        v = mat[i,j]; sig = v < 0.05
        ax0.add_patch(plt.Rectangle((j-0.48, i-0.48), 0.96, 0.96, facecolor="#d9efe4" if sig else "#edf1f5", edgecolor="white"))
        ax0.text(j, i, f"{v:.3f}" if v >= .001 else f"{v:.1e}", ha="center", va="center", fontsize=8.2, color="#009e73" if sig else "#333", fontweight="bold" if sig else "normal")
ax0.set_xlim(-0.5,3.5); ax0.set_ylim(3.5,-0.5); ax0.set_xticks(range(4)); ax0.set_yticks(range(4)); ax0.set_xticklabels(["EEG","EMG","Early","Late"], rotation=25, ha="right"); ax0.set_yticklabels(["EEG","EMG","Early","Late"]); ax0.tick_params(axis="y", length=0, pad=6)
ax0.set_title("A  Holm-adjusted p (green < 0.05)", loc="left", fontweight="bold", fontsize=9.5)
for spine in ax0.spines.values(): spine.set_visible(False)
# Panel B: forest plot; category names are tick labels and adjusted p-values are a right-hand text column.
ax1 = axs[1]
N = len(P); MDE05 = (stats.norm.ppf(.975) + stats.norm.ppf(.8)) / np.sqrt(24); MDEbonf = (stats.norm.ppf(1-.05/12) + stats.norm.ppf(.8)) / np.sqrt(24)
ax1.axvspan(-MDE05, MDE05, color="#fff1d6", zorder=0); ax1.axvline(0, color="#333", lw=1)
for val, col, ls in [(MDE05,"#e69f00",":"),(MDEbonf,"#d55e00","--")]:
    ax1.axvline(val,color=col,ls=ls,lw=1.35); ax1.axvline(-val,color=col,ls=ls,lw=1.35)
labels=[]
for yi, r in enumerate(P):
    left,right=r["condition"].split(" - ")
    labels.append(f"{left.replace(' only','')} – {right.replace(' only','')}")
    effect=float(r["effect_size"]); lo=float(r["dz_boot_low"]); hi=float(r["dz_boot_high"])
    color="#009e73" if float(r["p_holm"]) < .05 else "#33205b"
    ax1.errorbar(effect, yi, xerr=[[effect-lo],[hi-effect]], fmt="o", color=color, capsize=3, lw=1.6, ms=5)
    ax1.text(2.02, yi, f"p = {float(r['p_holm']):.4f}", va="center", fontsize=7.6, color="#667", clip_on=False)
ax1.set_xlim(-1.55,2.35); ax1.set_ylim(N-.5,-.5); ax1.set_yticks(range(N)); ax1.set_yticklabels(labels, fontsize=7.7)
ax1.set_xlabel("Cohen's dz (paired, bootstrap 95% CI)", fontsize=8.5)
ax1.set_title("B  Effect sizes vs minimum detectable effect", loc="left", fontweight="bold", fontsize=9.5)
ax1.text(.5, -.18, f"MDE (dotted) {MDE05:.2f}; (dashed) {MDEbonf:.2f}", transform=ax1.transAxes, ha="center", fontsize=7, color="#667")
fig.savefig(out / "Fig3_pairwise_inference.png", dpi=220, bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------- Supplementary Figure S3: post hoc descriptive variance decomposition and mean ranks ----------
cond_keys = ["EEG-only", "EMG-only", "Early fusion", "Late fusion"]
X = f1[cond_keys].to_numpy(); n_sub, n_cond = X.shape; grand = X.mean()
ss_subject = n_cond * ((X.mean(axis=1)-grand)**2).sum()
ss_condition = n_sub * ((X.mean(axis=0)-grand)**2).sum()
ss_total = ((X-grand)**2).sum(); ss_resid = ss_total-ss_subject-ss_condition
shares = np.array([ss_subject,ss_condition,ss_resid])/ss_total*100
chi, p_fried = stats.friedmanchisquare(*[f1[c] for c in cond_keys]); W = chi/(n_sub*(n_cond-1))
ranks = f1[cond_keys].rank(axis=1, ascending=False).mean().sort_values()
fig, axs = plt.subplots(1,2,figsize=(8.6,3.2),gridspec_kw={"width_ratios":[1,1.15]})
ax=axs[0]; left=0
for share, label, color in zip(shares,["subject","condition","residual"],["#33205b","#e69f00","#cbd5df"]):
    ax.barh(0,share,left=left,color=color,height=.5)
    if share>6: ax.text(left+share/2,0,f"{label}\n{share:.1f}%",ha="center",va="center",color="white" if label=="subject" else "#222",fontsize=8)
    left+=share
ax.set_xlim(0,100); ax.set_ylim(-.6,.6); ax.set_yticks([]); ax.set_xlabel("share of total variance (%)"); ax.set_title("A  Where the variance lives",loc="left",fontweight="bold",fontsize=9.5)
ax=axs[1]
for yi,(name,val) in enumerate(ranks.items()):
    ax.hlines(yi,1,val,color=C[name],lw=5,alpha=.55); ax.plot(val,yi,"o",color=C[name],ms=7); ax.text(val+.07,yi,f"{val:.2f}",va="center",fontsize=8)
ax.set_yticks(range(4)); ax.set_yticklabels(list(ranks.index)); ax.invert_yaxis(); ax.set_xlim(1,4.2); ax.set_xlabel("mean Friedman rank (1 = best)")
ax.set_title("B  Mean ranks across 24 subjects",loc="left",fontweight="bold",fontsize=9.5); ax.text(.99,.52,f"Friedman χ²(3) = {chi:.2f}\np = {p_fried:.5f}; W = {W:.3f}",ha="right",va="center",transform=ax.transAxes,fontsize=7.2,color="#667")
fig.tight_layout(); fig.savefig(out / "SuppFig_S3_variance_and_ranks.png",dpi=220,facecolor="white"); plt.close(fig)

# ---------- Supplementary Figure S2: participant-by-condition heatmap ----------
order = f1.mean(axis=1).sort_values(ascending=False).index; H = f1.loc[order]
fig = plt.figure(figsize=(5.8, 6.6)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 12], width_ratios=[5, 1.3], hspace=0.04, wspace=0.05)
ax = fig.add_subplot(gs[1, 0]); im = ax.imshow(H.values, aspect="auto", cmap="viridis", vmin=0, vmax=0.17)
for (i, j), v in np.ndenumerate(H.values): ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.3, color="white" if v < 0.09 else "black")
ax.set_xticks(range(4)); ax.set_xticklabels(list(COLS)); ax.set_yticks(range(0, 24, 4)); ax.set_yticklabels([f"#{i+1}" for i in range(0, 24, 4)])
ax.set_ylabel("subjects, ranked by mean macro-F1 across conditions")
at = fig.add_subplot(gs[0, 0]); at.bar(range(4), H.mean().values, color=[C[k] for k in COLS]); at.set_xlim(-0.5, 3.5); at.axis("off")
for i, v in enumerate(H.mean().values): at.text(i, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
ar = fig.add_subplot(gs[1, 1]); ar.barh(range(24), H.mean(axis=1).values, color="#b9a3d9"); ar.set_ylim(23.5, -0.5); ar.set_yticks([]); ar.set_xlabel("subject mean")
cax = fig.add_axes([0.14, 0.04, 0.45, 0.014]); fig.colorbar(im, cax=cax, orientation="horizontal", label="macro-F1")
fig.savefig(out / "SuppFig_S2_subject_macro_f1_heatmap.png", dpi=200, bbox_inches="tight", facecolor="white"); plt.close(fig)

# ---------- Supplementary Figure S4: sensitivity ----------
n = 24; zb = stats.norm.ppf(0.8); alphas = {"α = 0.05": 0.05, "α = 0.0083 (Bonferroni, 6 tests)": 0.05 / 6}
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.7))
es = np.linspace(0, 1.6, 300); obs = [abs(float(r["effect_size"])) for r in sorted(J["pairwise"], key=lambda x: abs(float(x["effect_size"])), reverse=True) if r["metric"] == "macro_f1"]
for (lab, a), col in zip(alphas.items(), ["#E69F00", "#D55E00"]):
    za = stats.norm.ppf(1 - a / 2); pw = stats.norm.cdf(es * np.sqrt(n) - za) + stats.norm.cdf(-es * np.sqrt(n) - za)
    axs[0].plot(es, pw, color=col, lw=2.2, label=lab)
axs[0].axhline(0.8, ls="--", color="#667", lw=1); axs[0].text(0.02, 0.82, "80% power", color="#667", fontsize=9)
axs[0].plot(obs, [0.01] * 6, "|", color="#2b1d4f", ms=14, mew=2); axs[0].text(1.58, 0.045, "navy ticks: observed |dz|", ha="right", color="#2b1d4f", fontsize=7.5)
axs[0].set_xlabel("true effect size |dz|"); axs[0].set_ylabel("statistical power (n = 24)"); axs[0].set_title("A  What the design could detect", loc="left", fontweight="bold", fontsize=11); axs[0].legend(frameon=False, loc="center right", fontsize=7.5)
names = ["EEG – EMG", "EMG – Late", "EMG – Early", "Early – Late", "EEG – Early", "EEG – Late"]; yy = np.arange(6)
for off, (lab, a), col in zip([-0.2, 0.2], alphas.items(), ["#E69F00", "#D55E00"]):
    need = np.ceil(((stats.norm.ppf(1 - a / 2) + zb) / np.array(obs)) ** 2); axs[1].barh(yy + off, np.minimum(need, 300), 0.38, color=col, label=lab)
axs[1].axvline(24, color="#2b1d4f", lw=2); axs[1].text(27, 0.9, "n = 24", color="#2b1d4f", fontsize=7.5)
axs[1].set_yticks(yy); axs[1].set_yticklabels(names); axs[1].invert_yaxis(); axs[1].set_xlabel("subjects needed for 80% power (axis capped at 300)")
axs[1].set_title("B  Sample size needed per contrast", loc="left", fontweight="bold", fontsize=11); axs[1].legend(frameon=False, fontsize=7.5, loc="upper right")
fig.tight_layout(); fig.savefig(out / "SuppFig_S4_sensitivity_analysis.png", dpi=200, facecolor="white"); plt.close(fig)
print("figures written to", out)

# ---------- Graphical abstract (2656 x 1062 px) ----------
fig = plt.figure(figsize=(13.28, 5.31), dpi=200)
fig.text(0.03, 0.92, "EEG–EMG fusion in eleven-class, cross-subject motor imagery", fontsize=19, fontweight="bold", color="#2b1d4f")
fig.text(0.03, 0.855, "Jeong2020 · 24 participants · four fixed LDA pipelines · strict leave-one-subject-out, no calibration data from the held-out participant", fontsize=10.5, color="#555")
for k, (tab, metric, ref, rl, ttl, x0) in enumerate([(f1, "macro_f1", DUMMY, "stratified dummy 0.0905", "Macro-F1 (primary)", 0.05), (acc, "accuracy", CHANCE, "chance 1/11 = 0.0909", "Accuracy (secondary)", 0.54)]):
    ax = fig.add_axes([x0, 0.27, 0.40, 0.50])
    for i, kk in enumerate(COLS):
        m, lo, hi = get_ci(kk, metric); ax.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="o", color=C[kk], ms=10, capsize=6, lw=2.4)
        ax.text(i, hi + 0.0035, f"{m:.3f}" if metric == "macro_f1" else f"{m*100:.1f}%", ha="center", fontsize=10, fontweight="bold", color=C[kk])
    ax.axhline(ref, ls="--", color="#b22222", lw=1.6, label=rl); ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    ax.set_xticks(range(4)); ax.set_xticklabels(["EEG\nonly", "EMG\nonly", "Early\nfusion", "Late\nfusion"], fontsize=10)
    ax.set_title(ttl, loc="left", fontsize=12.5, fontweight="bold"); ax.set_xlim(-0.5, 3.5)
    lo_, hi_ = (0.03, 0.105) if metric == "macro_f1" else (0.07, 0.135); ax.set_ylim(lo_, hi_); ax.grid(axis="y", alpha=0.25)
fig.text(0.03, 0.10, "Result: no pipeline beat the dummy on macro-F1; EEG-based accuracy sits about two points above chance; EMG-only is at chance; fusion did not improve on EEG-only.",
         fontsize=11.5, color="#222")
fig.text(0.03, 0.045, "A negative result, reported with reference levels, a power analysis and a cached-input model reproduction.", fontsize=10.5, color="#555", style="italic")
fig.savefig(out / "05_Graphical_Abstract.png", dpi=200, facecolor="white"); plt.close(fig)
