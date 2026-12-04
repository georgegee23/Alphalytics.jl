# Alphalytics.jl

Returns and equity-factor analytics for Julia: performance, risk and
benchmark-relative statistics of return series, and information coefficients,
quantile books, turnover and trading costs of factors.

> **Branch `v0.2`: rewrite in progress.** The module is empty while v0.2 is
> built; see [REWRITE_PLAN.md](REWRITE_PLAN.md) and the shared definitions in
> [docs/src/semantics.md](docs/src/semantics.md). The rest of this README
> describes v0.1, tagged `v0.1.0`.

This is a port of the Python package
[`alphalytics`](../../Python/Alphalytics) (`D:\QuantLibs\Python\Alphalytics`).
It has the same function names and the same semantics. A parity script checks
both packages against each other on shared inputs (see [Parity](#parity)).
Plotting is not ported yet.

```julia
using Pkg
Pkg.develop(path = raw"D:\QuantLibs\Julia\Alphalytics")
```

## Data layout

- **A table** is a `DataFrame` with a date column (`Date` or `DateTime`, the
  first column whose element type is a `TimeType`, whatever its name) and one
  numeric column per asset or strategy. `DataFrame(::TimeArray)` from
  TimeSeries.jl already has this shape. Dates must be strictly increasing:
  one row per date, oldest first. Every returns and factor function throws an
  `ArgumentError` for a repeated date or dates out of order, in `returns`, a
  benchmark, a factor, quantile labels, weights or `weight_by`. A table without
  a date column is not checked, and neither are the utilities.
- **Missing values**: `missing`, `nothing` and `NaN` all mark an absent value
  on input. Every result uses `missing` for a value that is absent or
  undefined (`Inf` stays `Inf`, e.g. a win/loss ratio with no losses).
- **A single series** is a plain vector. Functions that need dates take them as
  the `dates` keyword, e.g. `ytd_return(r; dates = d)`; others infer nothing
  from them. A vector in gives a scalar (or, for rolling functions, a vector
  with one value per row) out.
- **Per-asset results** are a `DataFrame` with an `"asset"` column and one
  value column. The value column takes the name of the Python result's Series
  where it has one (`"12 Period"`, `"3 Year"`, `"YTD"`, `"SI"`, `"IC"`), and
  the function's name otherwise (`sharpe_ratio(df).sharpe_ratio`). Multi-column
  tables keep the Python column names (`"1 Year"`, `"Volatility (Ann.)"`, ...).
- **Time-indexed results** keep the input's date column (and its name).
- **A benchmark** is either a vector lined up with the rows of `returns`, or a
  `DataFrame` with a date column and one value column, matched to the returns
  by date (a date the benchmark lacks is missing). `beta`, `bull_bear_beta` and
  `capm_table` need the benchmark on exactly the returns' dates.
- **Options** are `Symbol`s: `:periods`/`:calendar`, `:spearman`/`:pearson`/
  `:kendall`, `:two_sided`/`:greater`/`:less`, `:left`/`:right`,
  `:arithmetic`/`:geometric`. The Python strings work too (`"two-sided"`).
- **Errors**: Python's `ValueError` and `TypeError` are `ArgumentError`; an
  argument of the wrong type is usually a `MethodError`.
  `InsufficientHistoryError` (too short to annualize) is its own exception
  type.

```julia
using Alphalytics, DataFrames, Dates

dates = [lastdayofmonth(Date(2020, m, 1)) for m in 1:12]
returns = DataFrame(Date = dates, A = 0.01 .* randn(12), B = 0.01 .* randn(12))
bench = DataFrame(Date = dates, SPX = 0.01 .* randn(12))

sharpe_ratio(returns)                    # asset | sharpe_ratio
capture_table(returns, bench)            # asset | Up Capture | Down Capture | ...
rolling_beta(returns, bench; window = 6) # Date | A | B
sharpe_ratio(returns.A; dates)           # a scalar
```

Factor functions take the factor known at date t and the per-period returns on
the same dates, unshifted. The factor at t is scored against the compounded
return over t+1 .. t+periods ([`forward_returns`](src/factors/forward.jl)).

```julia
factor, asset_returns   # dates × assets, same dates and columns
ic_summary(factor, asset_returns, 3)               # Hansen-Hodrick t-test for overlapping horizons
q = to_quantiles(factor, 5; groups = sectors)      # sectors: Dict(asset => label)
long_short_returns(q, asset_returns; holding = 3, cost = 0.001)
```

`ic_summary` and `ic_decay` count the overlap of forward returns in dates: ICs
fewer than `periods` dates apart share returns, and a date without an IC leaves
a gap rather than bringing its neighbours closer.

Books (`portfolio_returns`, `long_short_returns`, `quantile_returns`) refuse a
date between the first and last returns on which no asset has a return:
drop or fill such rows. Blank rows before the first or after the last return
are fine. A book is formed on the first date with a target from the date
before the first return on, and earns a return on every date after that up to
the last return. When none of its names has a return, it holds cash (0%) until
the next rebalance, which buys the new book with turnover 0.5.

## API

Every function has a docstring (`?sharpe_ratio`). Defaults follow Python.

### Returns

| Topic | Functions |
| --- | --- |
| Performance | `trailing_return(returns, periods)`, `ytd_return(returns)`, `calendar_returns(returns; periods_per_year, ytd_label)`, `annualized_return(returns; years=3, periods_per_year, annualize=:periods)`, `annualized_return_common_inception(returns; periods_per_year, annualize, start)`, `annualized_return_since_inception(returns; periods_per_year, annualize, start)`, `cumulative_growth(returns; init_value=1.0)`, `average_gain(returns)`, `average_loss(returns)` |
| Volatility | `annualized_volatility(returns; periods_per_year, ddof=1)`, `vol_of_vol(returns; window, periods_per_year, ddof=1, normalized=true)`, `downside_variance(returns; mar=0, ddof=0)`, `upside_variance`, `annualized_downside_deviation(returns; mar, ddof, periods_per_year)`, `annualized_upside_deviation`, `variance_ratio(returns; mar=0, ddof=1)`, `deviation_ratio(returns; mar=0, ddof=0)` |
| Drawdowns | `to_drawdowns(returns)`, `max_drawdown(returns)`, `top_drawdowns(returns; n=5, periods_per_year)` (or `top_drawdowns(dates, values; ...)`), `compare_drawdowns(returns, benchmark; n=5, periods_per_year)`, `drawdowns_table(returns, benchmark; n=5)`, `time_to_recovery_table(returns, benchmark; n=5)`, `average_drawdown`, `average_drawdown_duration`, `ulcer_index` |
| Distribution | `cvar(returns; alpha=0.95)`, `anderson_darling_pvalue(returns)`, `bowley_skewness(returns; q=0.25)`, `tail_count(returns; tail=:left, quantile=0.05)`, `tail_index(returns; tail=:left, k, frac=0.1)`, `tail_dispersion_ratio(returns; upper=0.9, lower=0.1)` |
| Ratios | `sharpe_ratio(returns; rfr=0, periods_per_year, annualize=true)`, `sortino_ratio(returns; mar=0, periods_per_year, ddof=0, annualize=true)`, `calmar_ratio(returns; periods_per_year, annualize=:periods, start)`, `martin_ratio(returns; rfr, periods_per_year, annualize, start)`, `starr(returns; rfr, alpha=0.95, annualize=true, periods_per_year)`, `rachev_ratio(returns; alpha=0.95)`, `tail_ratio(returns; upper=0.9, lower=0.1)`, `omega_ratio(returns; mar=0.0)` (`mar` a number or a benchmark) |
| Benchmark | `beta(returns, benchmark)`, `bull_bear_beta(returns, benchmark)`, `capm_table(returns, benchmark=nothing; periods_per_year)`, `treynor_ratio(returns, benchmark; rfr, periods_per_year, annualize)`, `active_return(returns, benchmark; periods_per_year)`, `tracking_error`, `information_ratio` |
| Capture | `up_capture(returns, benchmark)`, `down_capture`, `capture_spread`, `overall_capture`, `tail_capture_ratio(returns, benchmark; upper, lower)`, `capture_table(returns, benchmark)` |
| Consistency | `hit_rate(returns, benchmark)`, `bull_hit_rate`, `bear_hit_rate`, `skill_hit_rate`, `hit_rate_table`, `win_loss_ratio`, `bull_win_loss_ratio`, `bear_win_loss_ratio` |
| Rolling | `rolling_volatility(returns; window, periods_per_year, ddof=1)`, `rolling_annualized_return(returns; window, periods_per_year)`, `rolling_beta(returns, benchmark; window=12)`, `rolling_active_return(returns, benchmark; window, periods_per_year, method=:arithmetic)`, `rolling_tracking_error`, `rolling_information_ratio`, `rolling_hit_rate(returns, benchmark; window)`, `rolling_omega_ratio(returns; mar=0.0, window=36)`, `rolling_up_capture(returns, benchmark; window)`, `rolling_down_capture`, `rolling_capture_spread` |
| Tables | `performance_table(returns; periods_per_year, annualize=:periods, start)`, `consistency_table(returns, benchmark; periods_per_year)`, `asymmetry_table(returns, benchmark)`, `risk_adjusted_return_table(returns, benchmark; rfr, periods_per_year, alpha)`, `dispersion_table(returns; window=36, periods_per_year, mar, normalized_vov)`, `distribution_table(returns; tail_quantile=0.05)` |
| Utilities | `detect_extreme_outliers(df; iqr_multiplier=4, threshold_percentage=0.10)`, `detect_internal_nan(df)`, `fill_first_nan(series, value=1.0)`; `DateLike`, `InsufficientHistoryError` |

### Factors

| Topic | Functions |
| --- | --- |
| Forward returns | `forward_returns(returns, periods=1)` |
| Information coefficient | `information_coefficient(factor, returns, periods=1; method=:spearman, groups)`, `time_series_ic(factor, returns, periods=1; method)`, `ic_summary(factor, returns, periods=1; alternative=:two_sided, method, groups)`, `ic_decay(factor, returns, max_periods=24; step=1, alternative, method, cumulative=true, groups)` |
| Quantiles | `to_quantiles(factor, n_quantiles; axis=1, groups)`, `quantile_members(quantiles, quantile)`, `quantile_returns(quantiles, returns, weight_by=nothing)`, `quantile_forward_returns(quantiles, returns, periods=1)`, `quantile_forward_table(quantiles, returns, periods=1)` |
| Turnover | `factor_autocorrelation(factor, lag=1)`, `factor_autocorrelation_decay(factor, max_lag=12)`, `factor_rank_autocorrelation(factor, lag=1)`, `quantile_turnover(quantiles, quantile=nothing)` |
| Portfolio | `quantile_weights(quantiles, quantile, weight_by=nothing)`, `portfolio_returns(weights, returns; holding=1, cost=0.0)`, `long_short_returns(quantiles, returns; long, short, weight_by, holding=1, cost=0.0)` |

`groups` is a `Dict` of labels by asset name (e.g. sectors), or a `DataFrame`
shaped like the factor for labels that change through time. `missing`,
`nothing` and `NaN` mean no group.

Factor outputs: IC by date is `Date | IC` (every date, missing where there is
no IC); `ic_summary` and `ic_decay` have a `"Periods"` column then `"Mean"`,
`"Std"`, `"ICIR"`, `"Skew"`, `"Kurtosis"`, `"T P-Value"`, `"Wilcoxon P-Value"`,
`"IC > 0"`, `"Sign P-Value"`, `"Observations"`; quantile labels are
`Union{Missing, Int}`; quantile tables have columns `"Q1"`, `"Q2"`, ...;
`quantile_forward_table` has a `"quantile"` column; `quantile_members` is a
table of `Bool`s.

## Differences from Python

Beyond the data layout above:

- **Containers.** pandas Series and DataFrames become vectors and DataFrames;
  an index becomes a column (`"asset"`, the date column, `"Year"`,
  `"Periods"`, `"Lag"`, `"quantile"`, `"Date Range"`). There is no pandas
  `freq` to carry over.
- **`compare_drawdowns`** returns one tidy `DataFrame` (one row per benchmark
  episode and strategy: `Peak`, `Trough`, `asset`, `Depth`,
  `"Volatility (Ann)"`, `"Time to Trough"`, `"Time to Recovery"`,
  `"Periods Underwater"`, episodes worst first) instead of a dict of tables keyed
  by peak date.
- **`top_drawdowns`** takes a table with one value column, or
  `top_drawdowns(dates, values)`, instead of a Series. `Peak`, `Trough` and
  `Recovery` are dates, not strings, and an ongoing episode's `Recovery` is
  `missing` rather than `"N/A"`. With no episodes it returns zero rows with the
  same columns.
- **`calendar_returns`** takes a table only (a one-column table for a single
  series). Years are an `Int` `"Year"` column, which becomes
  `Union{Int, String}` when `ytd_label` labels the last row.
- **Rolling functions on a vector** return one value per row, missing where
  the window is incomplete, instead of dropping those dates. On a table they
  drop the dates where every column is missing, as pandas'
  `dropna(how="all")` does (`rolling_annualized_return` and `rolling_beta`
  keep every row, as in Python).
- **Quantile labels** are `Union{Missing, Int}`; Python's are floats with
  NaN. The buckets are the same: by average rank, so ties share a bucket and a
  value on a boundary goes to the lower one.
- **Single-quantile `quantile_turnover`** returns a table (`Date | Q<q>`), not
  a Series. `factor_autocorrelation_decay` returns `Lag | factor_autocorrelation_decay`.
- **Keyword arguments.** Arguments that are positional-or-keyword in Python
  and come after the data are keywords here where that reads better:
  `portfolio_returns(...; holding, cost)`, `long_short_returns(...; long, short,
  weight_by, holding, cost)`, `to_quantiles(...; axis, groups)`,
  `information_coefficient(...; method, groups)`, `ic_decay(...; step, ...)`.
  The data and the horizon (`periods`, `lag`, `max_periods`, `n_quantiles`)
  stay positional.
- **Constant cross-sections.** A Pearson correlation of a side whose values are
  all equal is `missing`. pandas' vectorized `corrwith` can return a spurious
  value from rounding residue there (Python already does this for grouped IC).
- **A rolling window that loses exactly 100%.** `rolling_annualized_return`
  and the geometric `rolling_active_return` give -1 for it, as
  `annualized_return` does in both packages. Python gives NaN there, because
  pandas' rolling sum turns a window holding log(0) = -inf into NaN. Below
  -100% both give missing/NaN.
- **Dates.** `Date` and `DateTime` are supported, and mixed: a `DateTime`
  benchmark lines up with `Date` returns when the times are midnight. There are
  no time zones.
- **Plotting** is not ported. The Python `alphalytics.plotting` functions
  (`plot_growth`, `plot_ic_summary`, `plot_quantile_turnover`, ...) have no
  Julia counterpart yet; the plan is a Plots.jl or Makie package extension so
  the core stays light.

Numerically the two packages agree to floating-point tolerance; most results
are bit-for-bit identical. Rank correlations (Spearman, Kendall) follow
SciPy's arithmetic exactly, so ties between ICs, and therefore the Wilcoxon
tie correction, agree too.

## Tests

```julia
using Pkg; Pkg.test("Alphalytics")
```

`test/` ports the Python test suite (every non-plotting test) and adds
Julia-side checks: returns below -100%, `DateTime` benchmarks and the Kendall
pair counts against brute force. That is about 1,020 assertions. The random
fixtures of `tests/conftest.py` are drawn with the same NumPy seeds by
`test/make_fixtures.py` and stored in `test/fixtures.jl`, so the tests run on
the same numbers without Python.

## Parity

`parity/` runs both packages on the same inputs and compares every value of
218 cases: returns metrics, tables, IC statistics (the Hansen-Hodrick t-test,
its Newey-West fallback and the rank-test p-values), quantiles (including
heavily tied factors with empty buckets), turnover, and portfolio and
long-short returns. The data has gaps, late starts, ties, constant
cross-sections, IC series with gaps, returns of -100% and below, and
`DateTime` benchmarks against `Date` returns. Cases where Python raises check that Julia throws the
counterpart (`ArgumentError` for `ValueError`/`TypeError`,
`InsufficientHistoryError` for itself):

```powershell
$env:ALPHALYTICS_PYTHON = "C:\path\to\python.exe"   # a Python that imports alphalytics
julia --project=. parity/parity.jl
```

`parity.py` writes the inputs and the Python results to a temporary folder
(or the folder given as an argument), and `parity.jl` compares them to a
relative tolerance of 1e-9. A value present on only one side counts as a
difference, and the script exits with status 1 on any difference.
