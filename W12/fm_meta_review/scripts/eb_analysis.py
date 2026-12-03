"""EnergyBench (live, gate-aligned, no leakage possible): tuned LightGBM vs foundation models, per target."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]                  # W12/fm_meta_review
DATA = Path(os.environ.get("FM_DATA_DIR", ROOT / "data"))   # raw benchmark data, see README.md
import json
import numpy as np, pandas as pd
D = f"{DATA}/energybench/data_summary.json"
OUT = f"{ROOT}/results/"
d = json.load(open(D))
s = pd.DataFrame(d["scores"], columns=d["score_columns"])
s["series"] = s.zone + "_" + s.target
live = s[s.phase == "live"].copy()
print("live rows", len(live), "days", live.issue_date.nunique(), live.issue_date.min(), live.issue_date.max())
MODELS = ["lgbm_prod", "lgbm_cov", "lgbm_lags", "lin_cov_2y", "lin_cov", "lin_lags",
          "timesfm3_cov", "chronos2_cov", "t0_gamma_cov", "timestral_cov", "tirex2_cov", "timeh2o_cov",
          "timesfm3", "chronos2", "t0_gamma", "timestral", "tirex2", "timeh2o", "toto2", "moirai2", "sundial",
          "ens_fm", "ens_fm_cov", "ens_hybrid", "tso_cutoff", "naive_daily", "naive_weekly", "climatology"]
live = live[live.model.isin(MODELS)]
live["abs_err_sum"] = live.mae * live.n
live["wis_sum"] = live.wis * live.n
A = live.pivot_table(index=["issue_date", "series"], columns="model", values="abs_err_sum")
W = live.pivot_table(index=["issue_date", "series"], columns="model", values="wis_sum")

def pooled(A, cols, base="naive_weekly", require=None):
    """Rel. MAE pooled per series over days where all `require` models have a score; mean over series per target."""
    need = list(set((require or cols) + [base]))
    X = A.dropna(subset=need)
    per_series = X.groupby(level="series")[cols].sum().div(X.groupby(level="series")[base].sum(), axis=0)
    return per_series, X

core = ["lgbm_prod", "lgbm_cov", "lin_cov_2y", "timesfm3_cov", "chronos2_cov", "t0_gamma_cov", "timestral_cov", "tirex2_cov",
        "timesfm3", "chronos2", "t0_gamma", "ens_fm_cov", "ens_hybrid", "naive_daily"]
per_series, X = pooled(A, core)
per_series["target"] = per_series.index.str.split("_").str[-1]
print("common days:", X.index.get_level_values(0).nunique(), "series:", per_series.shape[0])
tab = per_series.groupby("target").mean().T
tab["all (mean of 24)"] = per_series[core].mean()
pd.set_option("display.width", 220)
print("\n=== Rel. MAE vs naive_weekly, live, common days, mean over zones ===")
print(tab.round(3).to_string())
tab.to_csv(OUT + "eb_relmae_by_target.csv")

# probabilistic: WIS relative to naive_weekly's WIS? naive has WIS too (from its quantiles)
pw, XW = pooled(W, [c for c in core if c not in ("naive_daily",)], base="naive_weekly")
pw["target"] = pw.index.str.split("_").str[-1]
tw = pw.groupby("target").mean().T; tw["all"] = pw.drop(columns="target").mean()
print("\n=== Rel. WIS vs naive_weekly (probabilistic) ===")
print(tw.round(3).to_string())
tw.to_csv(OUT + "eb_relwis_by_target.csv")

# paired bootstrap over issue days: lgbm_prod vs each FM_cov, per target (ratio of pooled MAE)
rng = np.random.default_rng(7)
def paired(A, a, b, target, B=4000):
    X = A.dropna(subset=[a, b])
    X = X[X.index.get_level_values("series").str.endswith("_" + target)]
    days = X.index.get_level_values("issue_date").unique()
    g = X.groupby(level="issue_date")[[a, b]].sum()
    # per-series pooling then mean over series is the leaderboard; for the CI use the day-cluster bootstrap of the summed errors
    ratio = g[a].sum() / g[b].sum()
    idx = rng.integers(0, len(g), size=(B, len(g)))
    boots = g[a].values[idx].sum(1) / g[b].values[idx].sum(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    # win rate per day-series race
    win = (X[a] < X[b]).mean()
    return dict(target=target, A=a, B=b, days=len(days), races=len(X), mae_ratio=ratio, ci_lo=lo, ci_hi=hi, A_wins=win)
rows = []
for t in ["price", "wind", "solar", "load"]:
    for b in ["timesfm3_cov", "chronos2_cov", "t0_gamma_cov", "timestral_cov", "timeh2o_cov", "ens_fm_cov"]:
        rows.append(paired(A, "lgbm_prod", b, t))
    rows.append(paired(A, "ens_hybrid", "lgbm_prod", t))
    rows.append(paired(A, "ens_hybrid", "ens_fm_cov", t))
    rows.append(paired(A, "lgbm_cov", "lgbm_prod", t))
    rows.append(paired(A, "chronos2_cov", "chronos2", t))
    rows.append(paired(A, "lin_cov_2y", "chronos2", t))
pr = pd.DataFrame(rows)
print("\n=== paired, live: pooled-MAE ratio A/B with 95% day-bootstrap CI (<1: A better) ===")
print(pr.round(3).to_string(index=False))
pr.to_csv(OUT + "eb_paired.csv", index=False)
