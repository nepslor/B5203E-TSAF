"""Draws the seven lesson figures into figures/ from the CSVs in results/ (and the raw EnergyBench scores for F1).
Delete results/forest.csv to recompute the forest-plot numbers, including the EnergyBench day bootstrap."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]                  # W12/fm_meta_review
DATA = Path(os.environ.get("FM_DATA_DIR", ROOT / "data"))   # raw benchmark data, see README.md
import json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
OUT = f"{ROOT}/results/"
FIG = f"{ROOT}/figures/"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 12, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.titlecolor": INK,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white", "axes.facecolor": "white",
                     "legend.frameon": False, "legend.labelcolor": INK2, "lines.linewidth": 2})
def save(fig, name):
    fig.savefig(FIG + name, dpi=170, bbox_inches="tight", facecolor="white"); plt.close(fig)

# ------------------------------------------------------------------ data for the forest plot
fev = pd.read_csv(OUT + "fev_pairwise.csv"); gift = pd.read_csv(OUT + "gift_pairwise.csv")
def row(df, model, base, metric):
    r = df[(df.tsfm if "tsfm" in df else df.model).eq(model) & df.baseline.eq(base) & df.metric.eq(metric)].iloc[0]
    return r.gmean_ratio, r.ci_lo, r.ci_hi, r.win_rate
d = json.load(open(f"{DATA}/energybench/data_summary.json"))
s = pd.DataFrame(d["scores"], columns=d["score_columns"]); s = s[s.phase == "live"]; s["series"] = s.zone + "_" + s.target
s["ae"] = s.mae * s.n; s["ws"] = s.wis * s.n
rng = np.random.default_rng(5)
def eb_ratio(a, b, target=None, col="ae", B=4000):
    X = s[s.model.isin([a, b, "naive_weekly"])].pivot_table(index=["issue_date", "series"], columns="model", values=col).dropna()
    if target: X = X[X.index.get_level_values("series").str.endswith("_" + target)]
    days = X.index.get_level_values("issue_date").unique().values
    by_day = {k: v for k, v in X.groupby(level="issue_date")}
    def stat(dsel):
        Z = pd.concat([by_day[k] for k in dsel]); g = Z.groupby(level="series").sum()
        return (g[a] / g["naive_weekly"]).mean() / (g[b] / g["naive_weekly"]).mean()
    point = stat(days)
    boots = [stat(rng.choice(days, size=len(days), replace=True)) for _ in range(B // 4)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return point, lo, hi
import os
rows = []
if os.path.exists(OUT + "forest.csv"):
    fp = pd.read_csv(OUT + "forest.csv")
else:
  for lab, base, mp, mq in [("vs LightGBM, trained per task", "lightgbm", "MASE", "SQL"), ("vs best of 5 task-specific models (oracle)", "best_task_specific", "MASE", "SQL")]:
    rows.append(("fev-bench · 100 tasks", lab, row(fev, "chronos-2", base, mp)[:3], row(fev, "chronos-2", base, mq)[:3]))
  for lab, base in [("vs PatchTST, tuned per dataset", "PatchTST"), ("vs best of 7 tuned deep models (oracle)", "oracle_tuned_DL")]:
    rows.append(("GIFT-Eval · 97 configurations", lab, row(gift, "Chronos-2", base, "MASE")[:3], row(gift, "Chronos-2", base, "CRPS")[:3]))
  for t, lab in [("price", "price"), ("load", "load"), ("wind", "wind"), ("solar", "solar"), (None, "all 24 series")]:
    rows.append(("EnergyBench live · 47 days · vs production LightGBM", lab, eb_ratio("chronos2_cov", "lgbm_prod", t, "ae"), eb_ratio("chronos2_cov", "lgbm_prod", t, "ws")))
  fp = pd.DataFrame([(g, l, *p, *q) for g, l, p, q in rows], columns=["group", "label", "pt", "pt_lo", "pt_hi", "pr", "pr_lo", "pr_hi"])
  fp.to_csv(OUT + "forest.csv", index=False)
print(fp.round(3).to_string())

fig, ax = plt.subplots(figsize=(11, 7.2))
ypos, yl, y = [], [], 0
groups = list(dict.fromkeys(fp.group))
for g in groups:
    sub = fp[fp.group == g]
    ax.text(0.405, y - 0.05, {"EnergyBench live · 47 days · vs production LightGBM": "EnergyBench · live, 47 days · Chronos-2 + weather vs production LightGBM"}.get(g, g), fontsize=12.5, color=INK, fontweight="bold", va="bottom", ha="left")
    y -= 0.75
    for _, r in sub.iterrows():
        ax.errorbar(r.pt, y + 0.13, xerr=[[r.pt - r.pt_lo], [r.pt_hi - r.pt]], fmt="o", ms=8, mfc="white", mec=BLUE, mew=2, ecolor=BLUE, elinewidth=1.6, capsize=0)
        ax.errorbar(r.pr, y - 0.13, xerr=[[r.pr - r.pr_lo], [r.pr_hi - r.pr]], fmt="o", ms=8, color=BLUE, ecolor=BLUE, elinewidth=1.6, capsize=0)
        ypos.append(y); yl.append(r.label); y -= 0.7
    y -= 0.35
ax.axvline(1, color=INK2, lw=1.2)
ax.set_xscale("log"); ax.set_xlim(0.4, 1.7)
ticks = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5]; ax.set_xticks(ticks); ax.set_xticklabels([f"{t:g}" for t in ticks]); ax.minorticks_off()
ax.set_yticks(ypos); ax.set_yticklabels(yl, color=INK); ax.tick_params(axis="y", length=0); ax.grid(axis="y", visible=False)
ax.set_ylim(y + 0.2, 0.5)
ax.set_xlabel("Error of Chronos-2 ÷ error of the task-specific model (geometric mean, 95% bootstrap CI)")
ax.text(0.97, y + 0.35, "← Chronos-2 better", ha="right", color=INK2, fontsize=11)
ax.text(1.03, y + 0.35, "task-specific model better →", ha="left", color=INK2, fontsize=11)
ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=BLUE, mew=2, ms=8, label="point accuracy (MASE / MAE)"),
                   Line2D([], [], marker="o", ls="", color=BLUE, ms=8, label="probabilistic (CRPS / quantile loss / WIS)")],
          loc="lower left", bbox_to_anchor=(0.0, -0.2), ncol=2, fontsize=11)
ax.set_title("Chronos-2 (zero-shot) against task-specific models", loc="left", fontsize=15, pad=12)
save(fig, "f1_forest.png")

# ------------------------------------------------------------------ robustness ECDFs
G = f"{DATA}/gifteval/results/"
def load(m, col):
    x = pd.read_csv(f"{G}{m}/all_results.csv"); x.index = x.dataset.str.lower(); return x[col]
grp = {"foundation models, zero-shot": (["TimesFM-2.5", "TiRex", "TimesFM-3", "Chronos-2-Synth"], BLUE),
       "deep models tuned per dataset": (["DeepAR", "TFT", "TIDE", "N-BEATS", "PatchTST", "iTransformer", "DLinear"], ORANGE),
       "ARIMA / ETS / Theta": (["Auto_Arima", "Auto_ETS", "Auto_Theta"], AQUA)}
relS = pd.read_csv(OUT + "fev_rel_MASE.csv", index_col=0)
fgrp = {"foundation models, zero-shot": (["chronos-2", "timesfm-3", "tirex-2", "timesfm-2_5"], BLUE),
        "models tuned per task": (["lightgbm", "catboost", "patchtst", "tft", "deepar"], ORANGE),
        "ARIMA / ETS / Theta": (["autoarima", "autoets", "autotheta"], AQUA)}
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
for ax, title, spec, getter in [(axes[0], "GIFT-Eval · 97 configurations", grp, lambda m: load(m, "eval_metrics/MASE[0.5]") / load("Seasonal_Naive", "eval_metrics/MASE[0.5]")),
                                (axes[1], "fev-bench · 100 tasks", fgrp, lambda m: relS[m])]:
    for name, (ms, c) in spec.items():
        v = np.sort(np.concatenate([getter(m).dropna().values for m in ms]))
        e = np.arange(1, len(v) + 1) / len(v)
        ax.step(v, e, where="post", color=c, lw=2)
        worse = (v > 1).mean()
        ax.plot([], [], color=c, lw=2, label=f"{name} ({100 * worse:.0f}%)")
    ax.axvline(1, color=INK2, lw=1.2); ax.set_xscale("log"); ax.set_xlim(0.1, 25)
    ax.set_xticks([0.1, 0.2, 0.5, 1, 2, 5, 10, 20]); ax.set_xticklabels(["0.1", "0.2", "0.5", "1", "2", "5", "10", "20"]); ax.minorticks_off()
    ax.set_title(title, loc="left", fontsize=13)
    ax.set_xlabel("MASE ÷ MASE of seasonal naive (per dataset)")
    ax.legend(loc="lower right", fontsize=10.5, handlelength=1.5)
axes[0].set_ylabel("cumulative share of datasets")
fig.suptitle("Foundation models almost never do worse than seasonal naive", x=0.07, ha="left", fontsize=15, color=INK)
fig.tight_layout()
fig.text(0.07, -0.03, "In brackets: share of datasets where the method is worse than seasonal naive (right of the vertical line). Further left is better.", color=INK2, fontsize=10.5)
save(fig, "f2_robustness.png")

# ------------------------------------------------------------------ EnergyBench per target
tab = pd.read_csv(OUT + "eb_relmae_by_target.csv", index_col=0)
show = [("chronos2", "Chronos-2, history only", BLUE, "white"), ("chronos2_cov", "Chronos-2 + weather", BLUE, BLUE),
        ("timesfm3_cov", "TimesFM 3 + weather", BLUE, BLUE), ("t0_gamma_cov", "t0-gamma + weather", BLUE, BLUE),
        ("lgbm_cov", "LightGBM + weather, same 28 days", ORANGE, "white"),
        ("lgbm_prod", "LightGBM + weather, production set-up*", ORANGE, ORANGE),
        ("ens_hybrid", "median of 5 FMs + production LightGBM", AQUA, AQUA)]
fig, axes = plt.subplots(1, 4, figsize=(14, 4.8), sharey=True)
for ax, t in zip(axes, ["load", "price", "wind", "solar"]):
    for i, (m, lab, c, fc) in enumerate(show):
        ax.plot(tab.loc[m, t], i, "o", ms=9, mec=c, mfc=fc, mew=2)
    ax.set_title(t, loc="left", fontsize=13); ax.set_xlim(0, 1.0); ax.set_xticks([0, 0.25, 0.5, 0.75, 1]); ax.set_xticklabels(["0", ".25", ".5", ".75", "1"])
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(range(len(show))); axes[0].set_yticklabels([l for _, l, _, _ in show], color=INK); axes[0].invert_yaxis()
for ax in axes: ax.tick_params(axis="y", length=0)
fig.supxlabel("Rel. MAE = MAE ÷ MAE of repeating last week (1 = no better than that), mean over 6 zones, live 16 Oct – 2 Dec 2026 (47 days)\n* two years of history, retrained nightly (price, load), solar modelled as capacity factor. Foundation models and lgbm_cov see the 28-day window.", color=INK2, fontsize=11)
fig.suptitle("EnergyBench: who wins depends on the target", x=0.02, ha="left", fontsize=15, color=INK)
fig.tight_layout()
save(fig, "f3_energybench.png")

# ------------------------------------------------------------------ controlled experiments
e1 = pd.read_csv(OUT + "icl_experiment.csv"); e2 = pd.read_csv(OUT + "icl_experiment2.csv")
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
spec = [("Chronos-2 (zero-shot)", BLUE, "Chronos-2, zero-shot"), ("Local model, correct form (OLS)", ORANGE, "local model of the true form"),
        ("AutoETS", AQUA, "AutoETS"), ("Seasonal naive", INK2, "seasonal naive")]
for m, c, lab in spec:
    z = e1[e1.model == m].sort_values("cycles")
    ax.plot(z.cycles, z.gmean_rel_mae, "-o", color=c, ms=5, lw=2)
    dy = {"Chronos-2 (zero-shot)": 0.05, "Local model, correct form (OLS)": -0.035}.get(m, 0)
    ax.text(z.cycles.iloc[-1] * 1.08, z.gmean_rel_mae.iloc[-1] + dy, lab, color=INK2, va="center", fontsize=10.5)
ax.set_xscale("log"); ax.set_xticks([1.25, 2, 3, 5, 10, 20, 40]); ax.set_xticklabels(["1.25", "2", "3", "5", "10", "20", "40"]); ax.minorticks_off()
ax.set_xlim(1.1, 160); ax.set_ylim(0.95, 3.2); ax.axhline(1, color=AXIS, lw=1)
ax.set_xlabel("seasonal cycles in the context"); ax.set_ylabel("MAE ÷ MAE of the oracle forecast")
ax.set_title("A. Known model form: error vs amount of context", loc="left", fontsize=12.5)
ax = axes[1]
fams = ["seasonal + AR(1)", "+ trend", "+ level shift", "multiplicative, growing", "random-walk level"]
spec2 = [("Fixed-form local model", ORANGE, "local model of form 1"), ("AutoETS (selects form by AICc)", AQUA, "AutoETS (picks a form by AICc)"), ("Chronos-2 (zero-shot)", BLUE, "Chronos-2, zero-shot")]
for j, (m, c, lab) in enumerate(spec2):
    z = e2[e2.model == m].set_index("family")
    ys = np.arange(len(fams)) + (j - 1) * 0.22
    ax.plot(z.loc[fams, "gmean_rel_mae"], ys, "o", color=c, ms=8, label=lab)
ax.set_xscale("log"); ax.set_xticks([1, 1.5, 2, 3, 5, 10]); ax.set_xticklabels(["1", "1.5", "2", "3", "5", "10"]); ax.minorticks_off()
ax.set_yticks(range(len(fams))); ax.set_yticklabels(["1  " + fams[0], "2  " + fams[1], "3  " + fams[2], "4  " + fams[3], "5  " + fams[4]], color=INK)
ax.invert_yaxis(); ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0); ax.axvline(1, color=AXIS, lw=1)
ax.set_xlabel("MAE ÷ MAE of the oracle (10 cycles of context)")
ax.set_title("B. Unknown model form: five data-generating families", loc="left", fontsize=12.5)
ax.legend(loc="lower right", fontsize=10)
fig.suptitle("Controlled experiment: synthetic series where the optimal forecast is known", x=0.02, ha="left", fontsize=15, color=INK)
fig.tight_layout()
save(fig, "f4_experiments.png")

# ------------------------------------------------------------------ natural experiments on GIFT-Eval
ne = pd.read_csv(OUT + "gift_natural_experiments.csv"); ne = ne[ne.metric == "CRPS"].set_index(["A", "B"])
groups5 = [("A newer generation of the same family", [("Chronos (2024) → Chronos-2 (2025)", ("Chronos-2", "Chronos_large")),
                                                     ("TimesFM 1.0 (2024) → TimesFM 2.5 (2025)", ("TimesFM-2.5", "TimesFM")),
                                                     ("TimesFM 2.5 (2025) → TimesFM 3 (2026)", ("TimesFM-3", "TimesFM-2.5"))]),
           ("12–600× more parameters, same recipe", [("YingLong 6M → 300M", ("YingLong_300m", "YingLong_6m")),
                                                     ("Toto-2.0 4M → 2.5B", ("Toto-2.0-2.5B", "Toto-2.0-4m")),
                                                     ("Timestral 5M → 209M", ("Timestral-209M", "Timestral-5M")),
                                                     ("Simons 25M → 297M", ("Simons-297M", "Simons-25M"))]),
           ("Fine-tune on each dataset's training split", [("Toto-2.0-2.5B", ("Toto-2.0-2.5B-FT", "Toto-2.0-2.5B")),
                                                          ("TTM-R3", ("TTM-R3-FT", "TTM-R3-PT"))]),
           ("Add the benchmark's training split to pretraining", [("TiRex-2", ("TiRex-2-Pretrained", "TiRex-2-Zeroshot"))]),
           ("Add real data to a synthetic-only corpus", [("Chronos-2-Synth → Chronos-2", ("Chronos-2", "Chronos-2-Synth"))]),
           ("Let the test data leak in", [("MoiraiAgent → MoiraiAgent-leaking", ("MoiraiAgent-leaking", "MoiraiAgent"))])]
fig, ax = plt.subplots(figsize=(11, 7.8))
y, yt, yl = 0, [], []
for gname, its in groups5:
    ax.text(-0.33, y - 0.1, gname, fontsize=11.5, color=INK, fontweight="bold", ha="left", va="bottom", transform=ax.get_yaxis_transform())
    y -= 0.62
    for lab, k in its:
        v = 100 * (1 - ne.loc[k, "gmean_ratio_A_over_B"])
        ax.barh(y, v, color=BLUE, height=0.5, zorder=3)
        ax.text(v + 0.35, y, f"{v:.1f}%", va="center", color=INK, fontsize=10.5, zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        yt.append(y); yl.append(lab); y -= 0.62
    y -= 0.32
ax.axvline(10.5, color=ORANGE, lw=1.6, ls=(0, (4, 3)), zorder=1)
ax.text(10.9, y + 0.5, "for scale: Chronos-2's lead over the best\nof 7 deep models tuned on each dataset", color=INK2, fontsize=10, va="bottom")
ax.set_yticks(yt); ax.set_yticklabels(yl, color=INK, fontsize=10.5); ax.tick_params(axis="y", length=0)
ax.set_ylim(y + 0.2, 0.35); ax.grid(axis="y", visible=False)
ax.set_xlabel("CRPS reduction on GIFT-Eval (geometric mean over 97 configurations)"); ax.set_xlim(0, 32)
ax.set_title("What moves a foundation model's accuracy: one change at a time, same benchmark", loc="left", fontsize=14, x=-0.33)
save(fig, "f5_natural_experiments.png")

# ------------------------------------------------------------------ generations vs tuned PatchTST
dates = {"Lag-Llama": "2024-02-07", "Chronos_large": "2024-02-21", "TimesFM": "2024-05-03", "Moirai_large": "2024-06-14", "chronos_bolt_base": "2024-11-25",
         "timesfm_2_0_500m": "2024-12-20", "Toto_Open_Base_1.0": "2025-04-30", "sundial_base_128m": "2025-05-13", "Moirai2": "2025-08-06",
         "TimesFM-2.5": "2025-09-02", "TiRex": "2025-10-06", "Chronos-2": "2025-10-30", "TiRex-2-Zeroshot": "2026-06-24", "TimesFM-3": "2026-08-24",
         "t0-gamma": "2026-10-12", "Timestral-209M": "2026-10-14"}
nice = {"Lag-Llama": "Lag-Llama", "Chronos_large": "Chronos", "TimesFM": "TimesFM 1.0", "Moirai_large": "Moirai 1.1", "chronos_bolt_base": "Chronos-Bolt",
        "timesfm_2_0_500m": "TimesFM 2.0", "Toto_Open_Base_1.0": "Toto", "sundial_base_128m": "Sundial", "Moirai2": "Moirai 2", "TimesFM-2.5": "TimesFM 2.5",
        "TiRex": "TiRex", "Chronos-2": "Chronos-2", "TiRex-2-Zeroshot": "TiRex-2", "TimesFM-3": "TimesFM 3", "t0-gamma": "t0-gamma", "Timestral-209M": "Timestral"}
inv = pd.read_csv(OUT + "gift_models.csv").set_index("dir")
C = pd.DataFrame({m: load(m, "eval_metrics/mean_weighted_sum_quantile_loss") for m in list(dates) + ["PatchTST"]})
gm = {m: np.exp(np.log(C[m] / C["PatchTST"]).mean()) for m in dates}
fig, ax = plt.subplots(figsize=(11.5, 5.6))
for m, dt in dates.items():
    leak = inv.loc[m, "testdata_leakage"] == "Yes"
    x = pd.Timestamp(dt)
    ax.plot(x, gm[m], "o", ms=9, mec=BLUE, mfc="white" if leak else BLUE, mew=2)
    off = {"Lag-Llama": (9, -4, "left"), "Chronos_large": (9, -13, "left"), "TimesFM": (9, 3, "left"), "Moirai_large": (9, 4, "left"),
           "chronos_bolt_base": (-9, -14, "right"), "timesfm_2_0_500m": (9, -13, "left"), "Toto_Open_Base_1.0": (0, -19, "center"),
           "sundial_base_128m": (9, 3, "left"), "Moirai2": (0, 10, "center"), "TimesFM-2.5": (-8, -15, "right"), "TiRex": (0, -19, "center"),
           "Chronos-2": (9, 3, "left"), "TiRex-2-Zeroshot": (0, 10, "center"), "TimesFM-3": (-8, -15, "right"), "t0-gamma": (-6, 10, "center"),
           "Timestral-209M": (9, -5, "left")}[m]
    ax.annotate(nice[m], (x, gm[m]), xytext=off[:2], textcoords="offset points", fontsize=10, color=INK, ha=off[2])
ax.axhline(1, color=ORANGE, lw=2); ax.text(pd.Timestamp("2025-01-25"), 1.015, "PatchTST tuned on each dataset", color=INK2, fontsize=10.5)
ax.text(pd.Timestamp("2026-12-20"), 1.03, "worse than tuned PatchTST ↑", color=INK2, fontsize=10, ha="right")
ax.text(pd.Timestamp("2026-12-20"), 0.955, "better than tuned PatchTST ↓", color=INK2, fontsize=10, ha="right")
ax.set_ylabel("CRPS ÷ CRPS of tuned PatchTST\n(geometric mean, 97 configurations)")
ax.set_ylim(0.7, 1.75); ax.set_xlim(pd.Timestamp("2024-01-01"), pd.Timestamp("2026-12-31"))
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=BLUE, ms=8, label="no test leakage reported"),
                   Line2D([], [], marker="o", ls="", mfc="white", mec=BLUE, mew=2, ms=8, label="test leakage self-reported")], loc="upper right", fontsize=10.5)
ax.set_title("GIFT-Eval: the answer changed in 2025", loc="left", fontsize=15)
save(fig, "f6_generations.png")
print({nice[m]: round(v, 3) for m, v in gm.items()})

# ------------------------------------------------------------------ rank intervals
ri = pd.read_csv(OUT + "gift_rank_intervals.csv", index_col=0)
fig, ax = plt.subplots(figsize=(10, 5.6))
yy = np.arange(len(ri))
ax.hlines(yy, ri["rank_95%_lo"], ri["rank_95%_hi"], color=BLUE, lw=3)
ax.plot(ri["rank"], yy, "o", color=BLUE, ms=8, mec="white", mew=1.5)
ax.set_yticks(yy); ax.set_yticklabels([f"{i}" for i in ri.index], color=INK, fontsize=10.5); ax.invert_yaxis()
ax.grid(axis="y", visible=False); ax.tick_params(axis="y", length=0)
ax.set_xlabel("rank among 94 foundation models (dot: published order; bar: 95% interval, bootstrap over the 28 datasets)")
ax.set_xlim(0, 58)
ax.set_title("GIFT-Eval top 15: the order is mostly noise", loc="left", fontsize=15)
save(fig, "f7_rank_intervals.png")
