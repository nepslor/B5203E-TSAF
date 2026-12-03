"""fev-bench: zero-shot TSFMs vs task-specific (trained/tuned) models, per task."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]                  # W12/fm_meta_review
DATA = Path(os.environ.get("FM_DATA_DIR", ROOT / "data"))   # raw benchmark data, see README.md
import glob, os, re, sys, json
import numpy as np, pandas as pd
R = f"{DATA}/fev/results/"
OUT = f"{ROOT}/results/"
frames = []
for f in glob.glob(R + "*.csv"):
    d = pd.read_csv(f)
    d["file"] = os.path.basename(f)[:-4]
    frames.append(d)
df = pd.concat(frames, ignore_index=True)
df["has_cov"] = (df.known_dynamic_columns != "[]") | (df.past_dynamic_columns.fillna("[]") != "[]") | (df.static_columns.fillna("[]") != "[]")
df["known_cov"] = df.known_dynamic_columns != "[]"
tasks = sorted(df.task_name.unique())
print("models", df.file.nunique(), "tasks", len(tasks))

def table(metric):
    return df.pivot_table(index="task_name", columns="file", values=metric, aggfunc="first")

def skill(metric, clip=(1e-2, 100), impute=True):
    T = table(metric)
    base = T["seasonal_naive"]
    rel = T.div(base, axis=0)
    if impute:
        rel = rel.fillna(1.0)          # missing result -> seasonal naive (as fev-bench does)
    rel = rel.clip(*clip)
    return 1 - np.exp(np.log(rel).mean()), rel

for metric in ["SQL", "MASE"]:
    s, rel = skill(metric)
    print(f"\n=== leaderboard skill vs seasonal naive ({metric}), top 25 ===")
    print((100 * s).sort_values(ascending=False).head(25).round(2).to_string())
    rel.to_csv(OUT + f"fev_rel_{metric}.csv")

# --- pairwise comparisons on common tasks -------------------------------------------------
TSFM = ["chronos-2", "timesfm-3", "tirex-2", "t0-gamma", "timestral-209m", "tabpfn-ts-3", "toto-2_0-2_5b", "timesfm-2_5", "tirex", "moirai-2_0", "chronos-bolt"]
BASE = ["lightgbm", "catboost", "patchtst", "tft", "deepar", "stat_ensemble", "autoets", "autoarima", "autotheta"]
meta = df[df.file == "chronos-2"].set_index("task_name")
meta["dataset"] = meta.index.str.replace(r"_(\d+)?[A-Za-z]+$", "", regex=True)
rng = np.random.default_rng(0)

def boot_gmean_ratio(logr, groups, B=4000):
    # cluster bootstrap over datasets
    arrs = [v.values for _, v in pd.Series(logr.values).groupby(groups.values)]
    K = len(arrs); sums = np.array([a.sum() for a in arrs]); cnts = np.array([len(a) for a in arrs])
    idx = rng.integers(0, K, size=(B, K))
    stats = sums[idx].sum(1) / cnts[idx].sum(1)
    return np.exp(np.percentile(stats, [2.5, 97.5]))

rows = []
for metric in ["SQL", "MASE"]:
    T = table(metric)
    T["best_task_specific"] = T[["lightgbm", "catboost", "patchtst", "tft", "deepar"]].min(axis=1)
    T["best_gbdt"] = T[["lightgbm", "catboost"]].min(axis=1)
    for a in TSFM:
        for b in BASE + ["best_gbdt", "best_task_specific"]:
            m = T[[a, b]].dropna()
            logr = np.log(m[a] / m[b])
            lo, hi = boot_gmean_ratio(logr, meta.loc[m.index, "dataset"])
            rows.append(dict(metric=metric, tsfm=a, baseline=b, n=len(m), win_rate=(logr < 0).mean(),
                             gmean_ratio=np.exp(logr.mean()), ci_lo=lo, ci_hi=hi,
                             p90_ratio=np.exp(np.percentile(logr, 90)), worst_ratio=np.exp(logr.max())))
pw = pd.DataFrame(rows)
pw.to_csv(OUT + "fev_pairwise.csv", index=False)
pd.set_option("display.width", 220)
print("\n=== pairwise: ratio < 1 means the TSFM has lower error ===")
for metric in ["SQL", "MASE"]:
    sub = pw[(pw.metric == metric) & pw.tsfm.isin(["chronos-2", "timesfm-3", "tirex-2", "tabpfn-ts-3", "chronos-bolt"])]
    print(metric); print(sub.drop(columns="metric").round(3).to_string(index=False))

# --- subgroups: covariates, frequency ------------------------------------------------------
def freq_of(t):
    m = re.search(r"_(\d*)(T|min|H|h|D|W|M|Q|Y|A)$", t)
    return m.group(2) if m else "?"
meta["freq"] = [freq_of(t) for t in meta.index]
print("\nfreq counts", meta.freq.value_counts().to_dict(), "known-cov tasks", int(meta.known_cov.sum()))
sg = []
for metric in ["SQL"]:
    T = table(metric)
    T["best_task_specific"] = T[["lightgbm", "catboost", "patchtst", "tft", "deepar"]].min(axis=1)
    for a in ["chronos-2", "timesfm-3", "tirex-2", "tabpfn-ts-3"]:
        for b in ["lightgbm", "catboost", "patchtst", "best_task_specific", "stat_ensemble"]:
            for name, mask in [("known covariates", meta.known_cov), ("no known covariates", ~meta.known_cov)]:
                idx = meta.index[mask]
                m = T.loc[idx, [a, b]].dropna()
                logr = np.log(m[a] / m[b])
                sg.append(dict(tsfm=a, baseline=b, group=name, n=len(m), win_rate=(logr < 0).mean(), gmean_ratio=np.exp(logr.mean())))
sg = pd.DataFrame(sg)
print("\n=== by covariate availability (SQL) ===")
print(sg.round(3).to_string(index=False))
sg.to_csv(OUT + "fev_subgroups.csv", index=False)
meta.to_csv(OUT + "fev_task_meta.csv")
