"""Exercise 1 of the lesson (reproduce P2): Chronos-2 zero-shot error relative to the optimal forecast as the context grows.
One harmonic instead of the three in figure F4, so the ratios are lower. Expected output on CPU (about 15 s after the
model download): 1.5 days 1.233, 3.0 days 1.175, 10.0 days 1.054, 40.0 days 1.019."""
import numpy as np
from chronos import BaseChronosPipeline

pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cpu")
rng = np.random.default_rng(0)
m, H = 24, 24

def simulate(T):
    t = np.arange(T + H)
    profile = np.sin(2 * np.pi * t / m + rng.uniform(0, 2 * np.pi))
    phi, u = rng.uniform(0.3, 0.95), np.zeros(T + H)
    for i in range(1, T + H):
        u[i] = phi * u[i - 1] + rng.normal(0, 0.5)
    y = 10 + profile + u
    optimal = 10 + profile[T:] + u[T - 1] * phi ** np.arange(1, H + 1)
    return y[:T], y[T:], optimal

for T in [36, 72, 240, 960]:
    sims = [simulate(T) for _ in range(200)]
    q, _ = pipe.predict_quantiles([s[0].astype(np.float32) for s in sims],
                                  prediction_length=H, quantile_levels=[0.5])
    ratio = [np.abs(s[1] - p[0, :, 0].numpy()).mean() / np.abs(s[1] - s[2]).mean()
             for s, p in zip(sims, q)]
    print(f"{T / m:.1f} days: {np.exp(np.mean(np.log(ratio))):.3f}")
