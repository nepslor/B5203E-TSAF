"""Robustness and resolution: share of datasets where each group is worse than seasonal naive (GIFT-Eval, fev-bench),
and bootstrap rank intervals for the GIFT-Eval top 15 -> results/gift_robustness.csv, fev_robustness.csv, gift_rank_intervals.csv."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]                  # W12/fm_meta_review
DATA = Path(os.environ.get("FM_DATA_DIR", ROOT / "data"))   # raw benchmark data, see README.md
import numpy as np, pandas as pd, json
OUT = f"{ROOT}/results/"
G = f"{DATA}/gifteval/results/"
inv = pd.read_csv(OUT + "gift_models.csv").set_index("dir")
crps = {}; mase = {}
for m in inv.index:
    x = pd.read_csv(f"{G}{m}/all_results.csv"); x.index = x.dataset.str.lower()
    crps[m] = x["eval_metrics/mean_weighted_sum_quantile_loss"]; mase[m] = x["eval_metrics/MASE[0.5]"]
C = pd.DataFrame(crps); M = pd.DataFrame(mase)
cfg = pd.read_csv(OUT + "gift_configs.csv", index_col=0)
groups = {
    "zero-shot TSFM (TimesFM-2.5, TiRex, TimesFM-3, Chronos-2-Synth)": ["TimesFM-2.5", "TiRex", "TimesFM-3", "Chronos-2-Synth"],
    "tuned deep model (DeepAR, TFT, TiDE, N-BEATS, PatchTST, iTransformer, DLinear)": ["DeepAR", "TFT", "TIDE", "N-BEATS", "PatchTST", "iTransformer", "DLinear"],
    "auto statistical (AutoARIMA, AutoETS, AutoTheta)": ["Auto_Arima", "Auto_ETS", "Auto_Theta"],
}
print("=== GIFT-Eval robustness: per model, share of the 97 configs worse than seasonal naive, and tail of the error ratio ===")
rows = []
for gname, ms in groups.items():
    for m in ms:
        for met, T in [("MASE", M), ("CRPS", C)]:
            r = T[m] / T["Seasonal_Naive"]
            rows.append(dict(group=gname.split(" (")[0], model=m, metric=met, worse_than_SN=(r > 1).mean(), median=r.median(), p90=r.quantile(.9), worst=r.max()))
rb = pd.DataFrame(rows)
print(rb.groupby(["group", "metric"])[["worse_than_SN", "median", "p90", "worst"]].median().round(3).to_string())
rb.to_csv(OUT + "gift_robustness.csv", index=False)

# fev-bench robustness
relS = pd.read_csv(OUT + "fev_rel_SQL.csv", index_col=0); relM = pd.read_csv(OUT + "fev_rel_MASE.csv", index_col=0)
fg = {"zero-shot TSFM": ["chronos-2", "timesfm-3", "tirex-2", "timesfm-2_5"], "tuned task-specific": ["lightgbm", "catboost", "patchtst", "tft", "deepar"],
      "statistical": ["autoarima", "autoets", "autotheta", "stat_ensemble"]}
rows = []
for gname, ms in fg.items():
    for m in ms:
        for met, T in [("MASE", relM), ("SQL", relS)]:
            r = T[m]
            rows.append(dict(group=gname, model=m, metric=met, worse_than_SN=(r > 1).mean(), median=r.median(), p90=r.quantile(.9), worst=r.max()))
rf = pd.DataFrame(rows)
print("\n=== fev-bench robustness (share of 100 tasks worse than seasonal naive) ===")
print(rf.groupby(["group", "metric"])[["worse_than_SN", "median", "p90", "worst"]].median().round(3).to_string())
rf.to_csv(OUT + "fev_robustness.csv", index=False)

# ---- leaderboard resolution: cluster bootstrap over the 28 datasets, rank intervals of the top entries ----
rng = np.random.default_rng(3)
nonagent = [m for m in inv.index if inv.loc[m, "model_type"] in ("zero-shot", "pretrained") and inv.loc[m, "testdata_leakage"] == "No"]
L = np.log(C[nonagent].div(C["Seasonal_Naive"], axis=0))
L["ds"] = cfg.loc[L.index, "ds"]
point = L.drop(columns="ds").mean()
top = point.sort_values().index[:15].tolist()
dsets = L.ds.unique()
ranks = []
for _ in range(2000):
    pick = rng.choice(dsets, size=len(dsets), replace=True)
    rows = pd.concat([L[L.ds == k] for k in pick])
    sc = rows.drop(columns="ds").mean()
    ranks.append(sc.rank()[top])
R = pd.DataFrame(ranks)
res = pd.DataFrame({"gmean_CRPS": np.exp(point[top]).round(3), "rank": point.rank()[top].astype(int),
                    "rank_95%_lo": R.quantile(.025).astype(int), "rank_95%_hi": R.quantile(.975).astype(int)})
print(f"\n=== GIFT-Eval, {len(nonagent)} non-agentic foundation models without test leakage: bootstrap (over datasets) rank intervals of the top 15 ===")
print(res.to_string())
res.to_csv(OUT + "gift_rank_intervals.csv")
