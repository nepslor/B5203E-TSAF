"""Controlled experiment: how much context does each method need?
Synthetic hourly-like series y = mu + scale*(seasonal profile + AR(1) noise); the optimal (oracle) forecast is known.
We compare a zero-shot TSFM (Chronos-2) with local models fitted on the same context, as the context grows."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]                  # W12/fm_meta_review
DATA = Path(os.environ.get("FM_DATA_DIR", ROOT / "data"))   # raw benchmark data, see README.md
import os, time
import numpy as np, pandas as pd, torch
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, AutoTheta, SeasonalNaive
from chronos import BaseChronosPipeline
OUT = f"{ROOT}/results/"
rng = np.random.default_rng(42)
N, m, H, TMAX = 300, 24, 24, 960
Ts = [30, 36, 48, 72, 120, 240, 480, 960]
t = np.arange(TMAX + H)
Y, O = [], []
for i in range(N):
    K = 3
    amps = rng.gamma(2.0, 1.0, size=K) / np.arange(1, K + 1)
    ph = rng.uniform(0, 2 * np.pi, size=K)
    s = sum(a * np.sin(2 * np.pi * (k + 1) * t / m + p) for k, (a, p) in enumerate(zip(amps, ph)))
    s = (s - s.mean()) / s.std()
    phi = rng.uniform(0.3, 0.95)
    sig_u = 1 / rng.uniform(0.7, 3.0)                 # noise std relative to the seasonal std
    sig_e = sig_u * np.sqrt(1 - phi ** 2)
    u = np.zeros(TMAX + H); u[0] = rng.normal(0, sig_u)
    for j in range(1, TMAX + H):
        u[j] = phi * u[j - 1] + rng.normal(0, sig_e)
    scale = 10 ** rng.uniform(0, 3); mu = scale * 6
    Y.append(mu + scale * (s + u))
    O.append(mu + scale * (s[TMAX:] + u[TMAX - 1] * phi ** np.arange(1, H + 1)))   # conditional mean given the true model
Y = np.array(Y); O = np.array(O); fut = Y[:, TMAX:]

def local_ols(ctx):
    """Correctly specified local model: seasonal means by phase + AR(1) on residuals, fitted by least squares."""
    T = len(ctx); phase = (np.arange(TMAX - T, TMAX)) % m
    prof = np.array([ctx[phase == p].mean() for p in range(m)])
    r = ctx - prof[phase]
    phi = np.clip(np.dot(r[1:], r[:-1]) / max(np.dot(r[:-1], r[:-1]), 1e-12), -0.99, 0.99)
    fp = (np.arange(TMAX, TMAX + H)) % m
    return prof[fp] + r[-1] * phi ** np.arange(1, H + 1)

pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
rows = []
for T in Ts:
    ctx = Y[:, TMAX - T:TMAX]
    preds = {}
    t0 = time.time()
    q, _ = pipe.predict_quantiles([c.astype(np.float32) for c in ctx], prediction_length=H, quantile_levels=[0.5])
    preds["Chronos-2 (zero-shot)"] = np.stack([x[0, :, 0].numpy() for x in q]); tc = time.time() - t0
    preds["Local model, correct form (OLS)"] = np.stack([local_ols(c) for c in ctx])
    df = pd.DataFrame({"unique_id": np.repeat(np.arange(N), T), "ds": np.tile(np.arange(TMAX - T, TMAX), N), "y": ctx.ravel()})
    sf = StatsForecast(models=[AutoETS(season_length=m), AutoTheta(season_length=m), SeasonalNaive(season_length=m)], freq=1, n_jobs=1)
    fc = sf.forecast(df=df, h=H).sort_values(["unique_id", "ds"])
    for col, name in [("AutoETS", "AutoETS"), ("AutoTheta", "AutoTheta"), ("SeasonalNaive", "Seasonal naive")]:
        preds[name] = fc[col].to_numpy().reshape(N, H)
    oracle_mae = np.abs(fut - O).mean(1)
    for name, P in preds.items():
        r = np.abs(fut - P).mean(1) / oracle_mae
        rows.append(dict(T=T, cycles=T / m, model=name, gmean_rel_mae=np.exp(np.log(r).mean()), median=np.median(r), share_worse_50pct=(r > 1.5).mean()))
    print(f"T={T} done (Chronos-2 {tc:.1f}s)", flush=True)
res = pd.DataFrame(rows)
res.to_csv(OUT + "icl_experiment.csv", index=False)
print(res.pivot(index="cycles", columns="model", values="gmean_rel_mae").round(3).to_string())
print(res.pivot(index="cycles", columns="model", values="share_worse_50pct").round(3).to_string())
