"""GIFT-Eval audit: flags entries whose CRPS is implausible given their own point accuracy, or more than 2x better than
every other submission on the same configuration, and shows how much the flagged configurations move an entry's aggregate.
-> results/gift_consistency.csv (needs results/gift_models.csv from gift_inventory.py)."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]                  # W12/fm_meta_review
DATA = Path(os.environ.get("FM_DATA_DIR", ROOT / "data"))   # raw benchmark data, see README.md
import numpy as np, pandas as pd
OUT = f"{ROOT}/results/"
G = f"{DATA}/gifteval/results/"
inv = pd.read_csv(OUT + "gift_models.csv").set_index("dir")
rows = []
for m in inv.index:
    x = pd.read_csv(f"{G}{m}/all_results.csv"); x["config"] = x.dataset.str.lower(); x["model"] = m
    rows.append(x[["config", "model", "eval_metrics/mean_weighted_sum_quantile_loss", "eval_metrics/ND[0.5]", "eval_metrics/MASE[0.5]"]])
d = pd.concat(rows); d.columns = ["config", "model", "CRPS", "ND", "MASE"]
d["crps_over_nd"] = d.CRPS / d.ND
# 1) CRPS/ND outside the plausible range (a 9-quantile forecast's wQL is rarely below ~0.4 of its median's ND)
# 2) CRPS far better than every other entry on the same config while MASE is not
best_other = d.groupby("config").CRPS.transform(lambda s: s.nsmallest(2).iloc[-1])
d["crps_vs_2nd"] = d.CRPS / best_other
d["mase_pct_rank"] = d.groupby("config").MASE.rank(pct=True)
flag = d[(d.crps_over_nd < 0.4) | ((d.crps_vs_2nd < 0.5) & (d.mase_pct_rank > 0.25))]
print("suspicious entries:", len(flag), "models:", flag.model.value_counts().to_dict())
print(flag.sort_values("crps_over_nd").head(25).round(4).to_string(index=False))
print("\nCRPS/ND quantiles over all entries:", d.crps_over_nd.quantile([.001, .01, .05, .5, .95, .99]).round(3).to_dict())
d.to_csv(OUT + "gift_consistency.csv", index=False)

# entries more than 2x better than every other submission, and their effect on the entry's geometric mean
for met in ["CRPS", "MASE"]:
    d[f"{met}_vs_next"] = d[met] / d.groupby("config")[met].transform(lambda s: s.nsmallest(2).iloc[-1])
too_good = d[(d.CRPS_vs_next < 0.5) | (d.MASE_vs_next < 0.5)]
print("\nentries >2x better than every other submission on CRPS or MASE:")
print(too_good.sort_values("CRPS_vs_next")[["config", "model", "CRPS", "MASE", "CRPS_vs_next", "MASE_vs_next", "mase_pct_rank"]].round(4).to_string(index=False))
P = d.pivot_table(index="config", columns="model", values="CRPS")
sn = P["Seasonal_Naive"]
for m in ["TurkForecast-FM-Chronos2-LoRA-v1", "Chronos-2", "Crossformer"]:
    r = np.log(P[m] / sn)
    print(m, "gmean CRPS all:", np.exp(r.mean()).round(3), "| without its flagged configs:",
          np.exp(r.drop(too_good[too_good.model == m].config, errors="ignore").mean()).round(3),
          "| mean rank", P.rank(axis=1)[m].mean().round(1))
