"""GIFT-Eval: zero-shot TSFMs vs per-dataset tuned deep models and statistical models, per config."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]                  # W12/fm_meta_review
DATA = Path(os.environ.get("FM_DATA_DIR", ROOT / "data"))   # raw benchmark data, see README.md
import glob, os, json, re
import numpy as np, pandas as pd
from scipy import stats
G = f"{DATA}/gifteval/results/"
OUT = f"{ROOT}/results/"
models = pd.read_csv(OUT + "gift_models.csv").set_index("dir")
frames = []
for d in models.index:
    f = os.path.join(G, d, "all_results.csv")
    x = pd.read_csv(f)
    x["dir"] = d
    frames.append(x)
df = pd.concat(frames, ignore_index=True)
df = df.rename(columns={"eval_metrics/MASE[0.5]": "MASE", "eval_metrics/mean_weighted_sum_quantile_loss": "CRPS"})
df["config"] = df["dataset"].str.lower()
P = {m: df.pivot_table(index="config", columns="dir", values=m, aggfunc="first") for m in ["MASE", "CRPS"]}
cfg = pd.DataFrame(index=P["MASE"].index)
parts = cfg.index.str.split("/")
cfg["ds"] = [p[0] for p in parts]; cfg["freq"] = [p[1] for p in parts]; cfg["term"] = [p[2] for p in parts]
print("configs", len(cfg), cfg.term.value_counts().to_dict())

# leaderboard replication: gmean of ratio to seasonal naive
lb = pd.DataFrame({m: np.exp(np.log(P[m].div(P[m]["Seasonal_Naive"], axis=0)).mean()) for m in ["MASE", "CRPS"]})
ranks = P["CRPS"].rank(axis=1, method="min")
lb["CRPS_rank_mean"] = ranks.mean()
lb = lb.join(models[["model_type", "testdata_leakage"]])
lb.sort_values("CRPS").to_csv(OUT + "gift_leaderboard_recomputed.csv")
print(lb.sort_values("CRPS").head(25).round(3).to_string())
print("\nselected:", lb.loc[["Chronos-2", "TimesFM-2.5", "TiRex", "TimesFM-3", "Chronos-2-Synth", "PatchTST", "N-BEATS", "Auto_ETS", "Auto_Theta", "Seasonal_Naive"]].round(3).to_string())

# dataset statistics from the GIFT-Eval paper (Table 13), extracted once into a CSV
st = pd.read_csv(f"{DATA}/gifteval_paper_table13.csv")
def norm_freq(f):
    f = f.upper()
    return {"A": "A", "Y": "A", "Q": "Q", "M": "M", "W": "W", "D": "D", "H": "H"}.get(f, f)
cfg["freq_n"] = cfg.freq.map(norm_freq)
st["freq_n"] = st.freq_paper.map(norm_freq)
cfg = cfg.reset_index().merge(st, left_on=["ds", "freq_n"], right_on=["ds", "freq_n"], how="left").set_index("config")
cfg["n_obs"] = cfg.n_series * cfg.avg_len * cfg.variates
print("\nconfigs without stats:", cfg[cfg.n_obs.isna()].index.tolist())

# ---- comparisons -----------------------------------------------------------------------------
DL = ["DeepAR", "TFT", "TIDE", "N-BEATS", "PatchTST", "iTransformer", "DLinear"]  # Crossformer excluded: internally inconsistent scores (see audit)
ST = ["Auto_Arima", "Auto_ETS", "Auto_Theta"]
ZS = ["TimesFM-3", "TimesFM-2.5", "TiRex", "Chronos-2-Synth", "Timestral-209M", "TabPFN-TS", "Toto_Open_Base_1.0", "sundial_base_128m", "Moirai_large"]
PRE = ["Chronos-2", "TiRex-2-Pretrained", "t0-gamma", "Morpheus-2.0", "Toto-2.0-2.5B", "Moirai2"]
LEAK = ["Chronos_large", "chronos_bolt_base", "TimesFM"]
rng = np.random.default_rng(1)
def boot(logr, groups, B=4000):
    arrs = [v.values for _, v in pd.Series(logr.values).groupby(groups.values)]
    sums = np.array([a.sum() for a in arrs]); cnts = np.array([len(a) for a in arrs])
    idx = rng.integers(0, len(arrs), size=(B, len(arrs)))
    return np.exp(np.percentile(sums[idx].sum(1) / cnts[idx].sum(1), [2.5, 97.5]))
res = []
for metric in ["CRPS", "MASE"]:
    T = P[metric].copy()
    T["oracle_tuned_DL"] = T[DL].min(axis=1)
    T["oracle_stat"] = T[ST].min(axis=1)
    for a in ZS + PRE + LEAK:
        for b in ["PatchTST", "N-BEATS", "TFT", "DeepAR", "oracle_tuned_DL", "Auto_Theta", "Auto_ETS", "oracle_stat", "Seasonal_Naive"]:
            m = T[[a, b]].dropna()
            logr = np.log(m[a] / m[b])
            lo, hi = boot(logr, cfg.loc[m.index, "ds"])
            res.append(dict(metric=metric, model=a, group=("zero-shot" if a in ZS else "uses GIFT train split" if a in PRE else "test leakage"),
                            baseline=b, n=len(m), win_rate=(logr < 0).mean(), gmean_ratio=np.exp(logr.mean()), ci_lo=lo, ci_hi=hi))
res = pd.DataFrame(res)
res.to_csv(OUT + "gift_pairwise.csv", index=False)
pd.set_option("display.width", 220, "display.max_rows", 400)
print("\n=== pairwise vs per-dataset tuned DL and stats (ratio<1: TSFM better) ===")
print(res[res.baseline.isin(["PatchTST", "oracle_tuned_DL", "oracle_stat"])].round(3).to_string(index=False))

# ---- by term and by data size -----------------------------------------------------------------
T = P["CRPS"].copy(); T["oracle_tuned_DL"] = T[DL].min(axis=1); T["oracle_stat"] = T[ST].min(axis=1)
TM = P["MASE"].copy(); TM["oracle_tuned_DL"] = TM[DL].min(axis=1); TM["oracle_stat"] = TM[ST].min(axis=1)
zs_core = ["TimesFM-2.5", "TiRex", "TimesFM-3", "Chronos-2-Synth"]
cfg["zs_vs_dl_crps"] = np.log(T[zs_core].median(axis=1) / T["oracle_tuned_DL"])
cfg["zs_vs_dl_mase"] = np.log(TM[zs_core].median(axis=1) / TM["oracle_tuned_DL"])
cfg["zs_vs_stat_crps"] = np.log(T[zs_core].median(axis=1) / T["oracle_stat"])
cfg["zs_vs_stat_mase"] = np.log(TM[zs_core].median(axis=1) / TM["oracle_stat"])
cfg["patch_vs_dl_crps"] = np.log(T["PatchTST"] / T["oracle_tuned_DL"])
print("\n=== by term (gmean ratio of median core zero-shot TSFM vs oracle tuned DL / oracle stat) ===")
print(cfg.groupby("term")[["zs_vs_dl_crps", "zs_vs_dl_mase", "zs_vs_stat_crps", "zs_vs_stat_mase"]].agg(lambda v: np.exp(v.mean())).round(3).to_string())
print(cfg.groupby("term").size().to_dict())
ok = cfg.dropna(subset=["n_obs"])
for col in ["zs_vs_dl_crps", "zs_vs_dl_mase", "zs_vs_stat_crps", "zs_vs_stat_mase"]:
    for x in ["n_obs", "avg_len", "n_series"]:
        rho, p = stats.spearmanr(np.log10(ok[x]), ok[col])
        print(f"Spearman {col} vs log10({x}): rho={rho:.2f} p={p:.4f} (n={len(ok)})")
# size terciles
ok = ok.copy()
ok["size_bin"] = pd.qcut(np.log10(ok.n_obs), 3, labels=["small", "medium", "large"])
print("\n=== by dataset size tercile (total observations) ===")
g = ok.groupby("size_bin", observed=True)
print(pd.DataFrame({
    "n_configs": g.size(),
    "obs_range": g.n_obs.agg(lambda v: f"{v.min():.0e}-{v.max():.0e}"),
    "ZS/tunedDL CRPS": g.zs_vs_dl_crps.agg(lambda v: np.exp(v.mean())),
    "ZS win% CRPS": g.zs_vs_dl_crps.agg(lambda v: (v < 0).mean()),
    "ZS/tunedDL MASE": g.zs_vs_dl_mase.agg(lambda v: np.exp(v.mean())),
    "ZS win% MASE": g.zs_vs_dl_mase.agg(lambda v: (v < 0).mean()),
    "ZS/stat CRPS": g.zs_vs_stat_crps.agg(lambda v: np.exp(v.mean())),
}).round(3).to_string())
cfg.to_csv(OUT + "gift_configs.csv")
# ---- natural experiments ---------------------------------------------------------------------
pairs = [("Chronos-2", "Chronos-2-Synth"), ("TiRex-2-Pretrained", "TiRex-2-Zeroshot"), ("MoiraiAgent-leaking", "MoiraiAgent"),
         ("TTM-R3-FT", "TTM-R3-PT"), ("Toto-2.0-2.5B-FT", "Toto-2.0-2.5B"), ("Tabby", "Tabby-Pretrain"),
         ("Timestral-209M", "Timestral-5M"), ("Toto-2.0-2.5B", "Toto-2.0-4m"), ("YingLong_300m", "YingLong_6m"), ("Simons-297M", "Simons-25M"),
         ("TimesFM-2.5", "TimesFM"), ("Chronos-2", "Chronos_large"), ("TimesFM-3", "TimesFM-2.5")]
ne = []
for metric in ["CRPS", "MASE"]:
    for a, b in pairs:
        m = P[metric][[a, b]].dropna(); logr = np.log(m[a] / m[b])
        ne.append(dict(metric=metric, A=a, B=b, n=len(m), A_better_share=(logr < 0).mean(), gmean_ratio_A_over_B=np.exp(logr.mean()),
                       median=np.exp(np.median(logr)), max_gain=np.exp(logr.min())))
ne = pd.DataFrame(ne); ne.to_csv(OUT + "gift_natural_experiments.csv", index=False)
print("\n=== natural experiments (ratio<1: A better) ===")
print(ne.round(3).to_string(index=False))
