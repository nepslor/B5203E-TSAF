"""GIFT-Eval inventory: one row per leaderboard entry (model type, self-reported test leakage, rows)
-> results/gift_models.csv. Optional arguments: <gift-eval folder containing results/> <output folder>."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]                  # W12/fm_meta_review
DATA = Path(os.environ.get("FM_DATA_DIR", ROOT / "data"))   # raw benchmark data, see README.md
import json, os, glob, sys
import pandas as pd
root = sys.argv[1] if len(sys.argv) > 1 else f"{DATA}/gifteval"
rows = []
for d in sorted(glob.glob(os.path.join(root, "results", "*"))):
    cfgp = os.path.join(d, "config.json")
    try:
        cfg = json.load(open(cfgp))
    except Exception as e:
        cfg = {"model": os.path.basename(d), "err": str(e)}
    resp = os.path.join(d, "all_results.csv")
    n = None
    if os.path.exists(resp):
        try:
            n = len(pd.read_csv(resp))
        except Exception as e:
            n = -1
    cfg["n_rows"] = n
    cfg["dir"] = os.path.basename(d)
    rows.append(cfg)
df = pd.DataFrame(rows)
pd.set_option("display.width", 250, "display.max_rows", 300, "display.max_colwidth", 40)
print(df[["dir", "model_type", "testdata_leakage", "replication_code_available", "org", "n_rows"]].to_string())
print(df.model_type.value_counts(dropna=False))
print(df.testdata_leakage.value_counts(dropna=False))
df.to_csv(os.path.join(sys.argv[2] if len(sys.argv) > 2 else f"{ROOT}/results", "gift_models.csv"), index=False)
