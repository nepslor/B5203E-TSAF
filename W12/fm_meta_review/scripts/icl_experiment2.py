"""Experiment 2: the model form is unknown. Five data-generating families; the oracle knows the family and its parameters.
A fixed-form local model is right for family 1 only; AutoETS selects among ETS forms by AICc; Chronos-2 is told nothing."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]                  # W12/fm_meta_review
DATA = Path(os.environ.get("FM_DATA_DIR", ROOT / "data"))   # raw benchmark data, see README.md
import os, time
import numpy as np, pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, AutoTheta, SeasonalNaive
from chronos import BaseChronosPipeline
OUT = f"{ROOT}/results/"
rng = np.random.default_rng(11)
m, H, T = 24, 24, 240           # 10 seasonal cycles of context
NPER = 120
def profile(tt):
    K = 3; a = rng.gamma(2.0, 1.0, size=K) / np.arange(1, K + 1); p = rng.uniform(0, 2 * np.pi, size=K)
    s = sum(ai * np.sin(2 * np.pi * (k + 1) * tt / m + pi) for k, (ai, pi) in enumerate(zip(a, p)))
    return (s - s.mean()) / s.std()
def ar1(n, phi, sig_u):
    sig_e = sig_u * np.sqrt(1 - phi ** 2); u = np.zeros(n); u[0] = rng.normal(0, sig_u)
    for j in range(1, n): u[j] = phi * u[j - 1] + rng.normal(0, sig_e)
    return u
tt = np.arange(T + H); h = np.arange(1, H + 1)
rows_y, rows_o, fam = [], [], []
for f in range(5):
    for i in range(NPER):
        s = profile(tt); phi = rng.uniform(0.3, 0.9); sig_u = 1 / rng.uniform(1.0, 3.0); u = ar1(T + H, phi, sig_u)
        sc = 10 ** rng.uniform(0, 3)
        if f == 0:   # seasonal + AR(1) noise (the fixed-form model is exactly right)
            y = 6 + s + u; o = 6 + s[T:] + u[T - 1] * phi ** h
        elif f == 1: # + linear trend
            b = rng.uniform(0.005, 0.02) * rng.choice([-1, 1]); y = 6 + b * tt + s + u; o = 6 + b * tt[T:] + s[T:] + u[T - 1] * phi ** h
        elif f == 2: # level shift inside the context (last 30%)
            k = rng.integers(int(0.7 * T), T - 12); d = rng.uniform(1.5, 3) * rng.choice([-1, 1])
            y = 6 + s + u + d * (tt >= k); o = 6 + d + s[T:] + u[T - 1] * phi ** h
        elif f == 3: # multiplicative seasonality on a growing level
            g = rng.uniform(0.002, 0.006); lev = 6 * np.exp(g * tt); y = lev * (1 + 0.25 * s) + 0.5 * u; o = lev[T:] * (1 + 0.25 * s[T:]) + 0.5 * u[T - 1] * phi ** h
        else:        # random-walk level + seasonality
            w = np.cumsum(rng.normal(0, 0.15, T + H)); y = 6 + w + s + 0.3 * u; o = 6 + w[T - 1] + s[T:] + 0.3 * u[T - 1] * phi ** h
        rows_y.append(sc * y); rows_o.append(sc * o); fam.append(f)
Y = np.array(rows_y); O = np.array(rows_o); fam = np.array(fam); N = len(Y)
ctx = Y[:, :T]; fut = Y[:, T:]
def fixed_form(c):
    phase = np.arange(len(c)) % m; prof = np.array([c[phase == p].mean() for p in range(m)]); r = c - prof[phase]
    phi = np.clip(np.dot(r[1:], r[:-1]) / max(np.dot(r[:-1], r[:-1]), 1e-12), -0.99, 0.99)
    return prof[np.arange(len(c), len(c) + H) % m] + r[-1] * phi ** h
pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
q, _ = pipe.predict_quantiles([c.astype(np.float32) for c in ctx], prediction_length=H, quantile_levels=[0.5])
P = {"Chronos-2 (zero-shot)": np.stack([x[0, :, 0].numpy() for x in q]), "Fixed-form local model": np.stack([fixed_form(c) for c in ctx])}
df = pd.DataFrame({"unique_id": np.repeat(np.arange(N), T), "ds": np.tile(np.arange(T), N), "y": ctx.ravel()})
fc = StatsForecast(models=[AutoETS(season_length=m), AutoTheta(season_length=m), SeasonalNaive(season_length=m)], freq=1, n_jobs=1).forecast(df=df, h=H).sort_values(["unique_id", "ds"])
for col, name in [("AutoETS", "AutoETS (selects form by AICc)"), ("AutoTheta", "AutoTheta"), ("SeasonalNaive", "Seasonal naive")]:
    P[name] = fc[col].to_numpy().reshape(N, H)
names = ["seasonal + AR(1)", "+ trend", "+ level shift", "multiplicative, growing", "random-walk level"]
om = np.abs(fut - O).mean(1)
res = []
for name, X in P.items():
    r = np.abs(fut - X).mean(1) / om
    for f in range(5):
        res.append(dict(model=name, family=names[f], gmean_rel_mae=np.exp(np.log(r[fam == f]).mean())))
    res.append(dict(model=name, family="all five", gmean_rel_mae=np.exp(np.log(r).mean())))
res = pd.DataFrame(res); res.to_csv(OUT + "icl_experiment2.csv", index=False)
pd.set_option("display.width", 200)
print(res.pivot(index="model", columns="family", values="gmean_rel_mae")[names + ["all five"]].round(2).to_string())
