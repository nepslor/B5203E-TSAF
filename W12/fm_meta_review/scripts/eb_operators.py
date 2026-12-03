"""EnergyBench: foundation models and the production LightGBM against the grid operators' own pre-gate forecasts
(tso_cutoff: load in 6 zones, wind and solar in BE and NL). All models are compared on the same days, the ones on which
every model below has a score; the 95% intervals come from resampling those days. -> results/eb_vs_operators.csv"""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]                  # W12/fm_meta_review
DATA = Path(os.environ.get("FM_DATA_DIR", ROOT / "data"))   # raw benchmark data, see README.md
import json
import numpy as np, pandas as pd

MODELS = ["chronos2_cov", "t0_gamma_cov", "timestral_cov", "tirex2_cov", "timesfm3_cov",
          "ens_fm_cov", "lgbm_prod", "ens_hybrid"]
d = json.load(open(f"{DATA}/energybench/data_summary.json"))
s = pd.DataFrame(d["scores"], columns=d["score_columns"])
s = s[s.phase == "live"].copy()
s["series"] = s.zone + "_" + s.target
s["ae"] = s.mae * s.n                                       # absolute error summed over the day's quarter-hours
X = s[s.model.isin(MODELS + ["tso_cutoff", "naive_weekly"])].pivot_table(
    index=["issue_date", "series"], columns="model", values="ae").dropna()
rng = np.random.default_rng(5)
rows = []
for target in ["load", "wind", "solar"]:
    Xt = X[X.index.get_level_values("series").str.endswith("_" + target)]
    days = Xt.index.get_level_values("issue_date").unique().values
    by_day = {k: v for k, v in Xt.groupby(level="issue_date")}

    def rel_mae(dsel):
        """Rel. MAE per model: MAE / MAE of repeating last week, per series, averaged over series."""
        g = pd.concat([by_day[k] for k in dsel]).groupby(level="series").sum()
        return g.div(g["naive_weekly"], axis=0).mean()

    point = rel_mae(days)
    boots = pd.DataFrame([rel_mae(rng.choice(days, size=len(days), replace=True)) for _ in range(1000)])
    for m in MODELS:
        ratio = boots[m] / boots["tso_cutoff"]
        rows.append(dict(target=target, model=m, rel_mae=point[m], rel_mae_operators=point["tso_cutoff"],
                         ratio=point[m] / point["tso_cutoff"], ci_lo=ratio.quantile(0.025), ci_hi=ratio.quantile(0.975),
                         days=len(days), series=Xt.index.get_level_values("series").nunique()))
res = pd.DataFrame(rows)
res.to_csv(f"{ROOT}/results/eb_vs_operators.csv", index=False)
print(res.round(3).to_string(index=False))
