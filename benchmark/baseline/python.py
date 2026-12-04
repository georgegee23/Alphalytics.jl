"""Speed baseline for the Python package: the jobs of v01.jl on panels of the same shape.

    python benchmark/baseline/python.py

Prints the best of three calls per job. The results of the run that set the
baseline are in baseline.md.
"""
import time
import warnings

import numpy as np
import pandas as pd

import alphalytics as al

warnings.filterwarnings("ignore")
rng = np.random.default_rng(1)

# A weekly factor panel: 523 dates x 5,184 assets.
T, N = 523, 5184
dates = pd.date_range("2016-11-06", periods=T, freq="W")
cols = [f"A{i}" for i in range(1, N + 1)]
F = rng.standard_normal((T, N)); F[rng.random((T, N)) < 0.2] = np.nan
R = 0.002 + 0.05 * rng.standard_normal((T, N)); R[rng.random((T, N)) < 0.1] = np.nan
V = np.abs(rng.standard_normal((T, N))); V[np.isnan(F)] = np.nan
f, r, v = (pd.DataFrame(M, index=dates, columns=cols) for M in (F, R, V))
vq = al.to_quantiles(v, 5)
q = al.to_quantiles(f, 10)
fs, rs = f.iloc[:30], r.iloc[:30]

# Daily strategies: 2,520 business days x 500 strategies and a benchmark.
D, S = 2520, 500
days = pd.bdate_range("2014-01-01", periods=D)
B = 0.0003 + 0.01 * rng.standard_normal(D)
X = 0.8 * B[:, None] + 0.0002 + 0.008 * rng.standard_normal((D, S))
d = pd.DataFrame(X, index=days, columns=[f"S{i}" for i in range(1, S + 1)])
b = pd.Series(B, index=days, name="Bench")

jobs = [
    ("forward_returns 1", lambda: al.forward_returns(r, 1)),
    ("forward_returns 26", lambda: al.forward_returns(r, 26)),
    ("information_coefficient", lambda: al.information_coefficient(f, r)),
    ("ic_summary periods=26", lambda: al.ic_summary(f, r, 26)),
    ("ic_decay max_periods=13", lambda: al.ic_decay(f, r, 13)),
    ("ic_summary groups", lambda: al.ic_summary(f, r, groups=vq)),
    ("to_quantiles 10", lambda: al.to_quantiles(f, 10)),
    ("to_quantiles 10 groups", lambda: al.to_quantiles(f, 10, groups=vq)),
    ("quantile_returns", lambda: al.quantile_returns(q, r)),
    ("long_short_returns holding=4", lambda: al.long_short_returns(q, r, holding=4, cost=0.001)),
    ("factor_rank_autocorrelation", lambda: al.factor_rank_autocorrelation(f)),
    ("information_coefficient kendall 30 rows", lambda: al.information_coefficient(fs, rs, method="kendall")),
    ("sharpe_ratio daily", lambda: al.sharpe_ratio(d, periods_per_year=252)),
    ("max_drawdown daily", lambda: al.max_drawdown(d)),
    ("rolling_volatility daily window=63", lambda: al.rolling_volatility(d, window=63, periods_per_year=252)),
    ("capture_table daily", lambda: al.capture_table(d, b)),
    ("performance_table daily", lambda: al.performance_table(d, periods_per_year=252)),
]

print(f"{'job':42s}{'best (s)':>10s}", flush=True)
for name, job in jobs:
    best = float("inf")
    for _ in range(3):
        t0 = time.perf_counter()
        job()
        best = min(best, time.perf_counter() - t0)
    print(f"{name:42s}{best:10.3f}", flush=True)
