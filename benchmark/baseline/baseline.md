# Speed baseline (Phase 0)

Measured on 2026-12-04, before the rewrite, with `v01.jl` and `python.py` in
this folder.

- **Machine:** Intel Core i7-1255U, 40 GB RAM, Windows 11.
- **Julia:** 1.13.4, one thread, Alphalytics.jl v0.1.0 (`109d06e`).
- **Python:** 3.12.8, pandas 2.3.3, NumPy 2.3.5, SciPy 1.18.1, alphalytics at
  `c02aacc`.

**Data:**

- **Factor panel:** 523 weekly dates × 5,184 assets, with 20% of factor values
  and 10% of returns missing.
- **Daily table:** 2,520 business days × 500 strategies, plus a benchmark.

Times are in seconds:

- **Julia first:** the first call, compilation included.
- **Julia warm:** the best of three later calls.
- **Python:** the best of three calls.

| Job | Julia v0.1 first | Julia v0.1 warm | Python |
| --- | ---: | ---: | ---: |
| forward_returns 1 | 0.193 | 0.052 | 0.030 |
| forward_returns 26 | 0.188 | 0.170 | 1.057 |
| information_coefficient | 1.707 | 0.250 | 1.167 |
| ic_summary periods=26 | 2.244 | 0.253 | 1.446 |
| ic_decay max_periods=13 | 6.302 | 6.027 | 12.498 |
| ic_summary groups | 1.609 | 0.640 | 2.131 |
| to_quantiles 10 | 0.357 | 0.243 | 0.327 |
| to_quantiles 10 groups | 0.709 | 0.337 | 1.186 |
| quantile_returns | 1.088 | 0.174 | 1.909 |
| long_short_returns holding=4 | 1.719 | 0.294 | 0.227 |
| factor_rank_autocorrelation | 0.523 | 0.316 | 0.450 |
| information_coefficient kendall 30 rows | 0.082 | 0.049 | 0.028 |
| sharpe_ratio daily | 0.369 | 0.022 | 0.013 |
| max_drawdown daily | 0.197 | 0.020 | 0.328 |
| rolling_volatility daily window=63 | 2.466 | 1.541 | 0.051 |
| capture_table daily | 0.837 | 0.029 | 0.817 |
| performance_table daily | 1.392 | 0.029 | 0.064 |

Where v0.2 has the most to gain:

- **`rolling_volatility`:** v0.1 recomputes every window and is 30× slower
  than pandas. Running sums (Phase 3) fix that.
- **`ic_decay`:** 6.0 s against 0.25 s for one `ic_summary`. It costs more
  than 13 separate summaries would, so v0.1 repeats work across horizons.
- **First calls:** 0.2–2.5 s of compilation per function. The
  PrecompileTools workload (Phase 8) targets that.

v0.2's exit checks compare single-threaded warm times against the v0.1 column.
