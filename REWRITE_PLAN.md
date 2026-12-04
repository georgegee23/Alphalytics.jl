# Rewriting Alphalytics.jl in idiomatic Julia

Status: proposal, not started. Version 0.1 (the current `master`) is a faithful
port of the Python package: every function takes a `DataFrame` and returns a
`DataFrame`, values travel as `Float64` with `NaN` for "absent", and the
options are the Python ones. This plan rebuilds the package around Julia's own
idioms while keeping every financial and statistical definition we have
settled. v0.2 is numbers and tables only; plotting comes in v0.3.

## 1. What stays and what changes

**Stays: the semantics.** These are the contract, and the Python package plus
the golden outputs from the parity script pin them down:

- The factor at date t is scored against the compounded return over
  t+1 .. t+h.
- IC overlap is counted in dates (Hansen-Hodrick t-test with
  `min(h-1, dates-1)` lags; Newey-West fallback). Rank tests use ICs at least
  h dates apart, chosen greedily from the first.
- Quantiles are assigned by average rank, so ties share a bucket and a value on
  a boundary goes to the lower one. Group-neutral variants rank within groups.
- Dates must be unique and strictly increasing; otherwise an error, never a
  silent sort.
- Books refuse an all-blank row between the first and last returns. An emptied
  or wiped-out book holds cash, re-entry from cash has turnover 0.5, and the
  first formation is uncharged.
- Every metric's formula (ddof choices, pandas-style skew and kurtosis, CVaR,
  Hill tail index, capture ratios, Youden's J for `skill_hit_rate`, and so on).

**Changes: the shape.** Ten changes, each with the reason:

| # | v0.1 (port) | v0.2 (Julia-native) | Why |
| --- | --- | --- | --- |
| 1 | Every function takes and returns a `DataFrame` (`@_per_asset` macro) | Kernels on one series (`AbstractVector`, any iterable). Tables are a thin layer on top | Loops and closures are fast in Julia, so the unit of work is a vector; users compose with `map`, `eachcol`, `combine`, `groupby` |
| 2 | 100 exports, many variants (`rolling_*` ×11, `bull_*`/`bear_*`, `*_table` ×6) | About 60 exports: one `rolling(f, x, w)`, a `when =` predicate, `summarize(table, metrics)` with presets | Higher-order functions cost nothing in Julia, so variants become arguments |
| 3 | `Float64` everywhere (`Panel.values::Matrix{Float64}`) | Generic `T <: Real` for the smooth functions (returns, volatility, ratios, beta, books); `Float64` for rank, quantile, count and test functions | Smooth functions then work with `Float32`, `BigFloat` and ForwardDiff, e.g. the gradient of a portfolio's Sharpe ratio with respect to its weights. Differentiating a rank means nothing, so those stay simple |
| 4 | `missing` and `NaN` both mean "absent"; skipped silently | `missing` = absent and propagates (as `mean` does); `NaN` = undefined result. Skipping is explicit: `skipmissing`, `skipmissings` | Base convention; a `NaN` then points at a real problem |
| 5 | Options are `Symbol`s (`method = :spearman`) | Open sets are types (`Spearman()`, `HansenHodrick(h)`); closed sets stay `Symbol`s with ecosystem names (`tail = :both`) | Dispatch: users add a correlation or a standard error by defining one method |
| 6 | Tests and fits return tables (`ic_summary`, `capm_table`) | Result objects (`ICSummary`, `CAPMFit`) with StatsAPI accessors (`pvalue`, `nobs`, `stderror`, `confint`, `coef`, `r2`), a `show` method and a Tables.jl interface | How HypothesisTests.jl and GLM.jl report results |
| 7 | Annualization inferred inside each function; `annualize::Bool` flags | Kernels take `periods_per_year` explicitly (`1` = per period); the table layer infers it from the dates | Explicit is idiomatic at the kernel level; convenience lives in the table layer |
| 8 | Hard dependency on DataFrames | Input through Tables.jl (DataFrame, `TimeArray`, `CSV.File`, Arrow, NamedTuples); output via `Tables.materializer` of the input | Any table works, results come back in the type you passed in, and the dependency tree gets lighter (section 3) |
| 9 | Factor panels are wide DataFrames with in-house alignment | Panel functions on any `AbstractMatrix` (dates × assets); cross-sectional kernels exported so long-format users can `groupby(:date)` themselves | `DimArray`/`KeyedArray` inputs work for free; group-neutral work is a grouping column |
| 10 | Plotting not ported | Plotting in v0.3, as Makie recipes in a package extension | The core stays light; v0.2 concentrates on the analytics |

## 2. Decisions (recommended defaults; change before Phase 0 if you disagree)

1. **Numerical definitions stay identical to Python.** Use ecosystem
   functions only where they give the same numbers (e.g. `Statistics.quantile`
   default = pandas' linear rule; StatsBase `corspearman`/`corkendall` =
   SciPy's average-rank Spearman and tau-b). Keep our own code where the
   ecosystem differs (StatsBase `skewness` is the biased version;
   HypothesisTests' Wilcoxon may differ from SciPy in its exact/normal
   threshold and continuity correction; the Anderson-Darling p-value
   approximation may differ). The golden tests decide each case.
2. **Missing propagates in kernels; the table layer skips.** A kernel given a
   `missing` returns `missing`, as Base reductions do. The table layer applies
   `skipmissing` per column (and `skipmissings` per pair with a benchmark), so
   table results match v0.1 and Python.
3. **Names: keep descriptive snake_case; drop pandas-isms.** `to_drawdowns` →
   `drawdowns`, `to_quantiles` → `quantile_labels`, `ddof` → `corrected`
   (Statistics' keyword), `alternative = :two_sided` → `tail = :both`
   (HypothesisTests' keyword). Renames are outright: no deprecated aliases.
   The mapping table (section 5) is the reference for readers coming from v0.1
   or Python; no separate migration guide.
4. **Same repository and UUID, branch `v0.2`.** Tag the current `master` as
   `v0.1.0` first so the port stays available as the reference.
5. **Julia 1.10 (LTS) minimum.** Package extensions need 1.9; CI runs 1.10 and
   the latest release on Linux and Windows.
6. **Plotting moves to v0.3**, as a Makie extension, starting with the
   most-used plots.
7. **Registration in the General registry: later**, after v0.2 is used in
   real work.
8. **Python and Julia share definitions, not names** (section 8).

## 3. Dependencies

v0.1 depends on DataFrames, Distributions and StatsBase, plus the standard
libraries Dates, Statistics and Printf. v0.2 ends up lighter.

| Package | Role | Note |
| --- | --- | --- |
| Dates, Statistics, Printf | Runtime (standard library) | Kept |
| StatsBase | Runtime | Kept: `corspearman`, `corkendall`, `tiedrank` |
| Tables.jl | Runtime | Replaces DataFrames. Tables is tiny; DataFrames brings PrettyTables, InlineStrings, SentinelArrays, PooledArrays and more |
| StatsAPI.jl | Runtime | `pvalue`, `nobs`, `coef`, `stderror`, `r2`, shared with HypothesisTests and GLM so names don't clash. Already a StatsBase dependency |
| Missings.jl | Runtime | `skipmissings` for pairs. Already a StatsBase dependency |
| PrecompileTools.jl | Runtime | Precompile workload; tiny |
| StatsFuns.jl or Distributions | Runtime | We only need t, normal and binomial tail probabilities. Switch to StatsFuns (lighter; Distributions is built on it) if the prototype shows identical p-values |
| HypothesisTests.jl | Decided by golden tests | Wilcoxon, sign and Anderson-Darling. Expect to keep our own Wilcoxon (SciPy's exact/approximate switch and continuity correction may differ) |
| RollingFunctions.jl | Test only | Reference for `rolling`. Not at runtime: it recomputes every window (no speed gain), returns `missing` for any window containing one (pandas skips), needs both series to share an element type, and depends on LoopVectorization, deprecated for Julia 1.11+ |
| GLM.jl | Test only | Reference for `capm` against `lm` |
| ForwardDiff, Aqua, JET, DataFrames, TimeSeries | Test only | Generic types, quality, input tables |
| BenchmarkTools | `benchmark/` environment only | Speed tracking |

Not adding:

- **StructArrays**: about 20 lines make `Vector{ICSummary}` a table.
- **OhMyThreads**: no threading in v0.2 unless a benchmark asks for it; Base
  `Threads.@spawn` would do then.
- **CovarianceMatrices.jl**: it has the kernels (Truncated = Hansen-Hodrick,
  Bartlett = Newey-West), but our estimator's choices (lags in dates,
  zero-filled gaps, the n−1 divisor, the fallback) are about 30 lines of our
  own. A test reference at most.
- **ShiftedArrays, DimensionalData, WindowedFunctions**: lags and leads are
  one-liners; generic `AbstractMatrix` code already accepts labelled arrays;
  WindowedFunctions is a separate redesign with a different API.
- **PerformanceAnalytics.jl, RiskPerf.jl, OnlinePortfolioAnalytics.jl,
  PortfolioAnalytics.jl**: they overlap the returns half only; none covers the
  factor half. Useful for naming ideas and as cross-checks where definitions
  match.

Later: Makie as a package extension (v0.3); OnlineStats only if metrics should
update one observation at a time.

## 4. Conventions for every file

The prototype (Phase 0.5) tests these and may revise them.

### Kernels (one series, or a series and a benchmark)

```julia
"""
    sharpe_ratio(r; rf = 0, periods_per_year)

Mean excess return over its standard deviation, times `sqrt(periods_per_year)`.
`periods_per_year = 1` gives the per-period ratio. NaN when the excess return
has no volatility.
"""
function sharpe_ratio(r::AbstractVector{<:Union{Missing,Real}}; rf::Real = 0, periods_per_year::Real)
    excess = r .- rf
    sd = std(excess)
    return iszero(sd) ? oftype(float(sd), NaN) : mean(excess) / sd * sqrt(periods_per_year)
end
sharpe_ratio(itr; kw...) = sharpe_ratio(collect(itr); kw...)   # skipmissing(r) and other iterables
```

- The data is positional and the options are keywords. A required keyword
  (`periods_per_year`) has no default.
- **Smooth functions stay generic:** performance, volatility, drawdowns, the
  mean-and-variance ratios (Sharpe, Sortino, Calmar, Martin, Treynor,
  information ratio), beta and CAPM, active return and tracking error, forward
  returns and books. Use `float(T)`, `zero(T)` and `similar`, never
  `Vector{Float64}(undef, n)`.
- **Rank, quantile, count and test functions** (ICs, quantile labels, hit
  rates, tail and distribution measures, statistical tests) may convert to
  `Float64`.
- An undefined result is `NaN` of the right type. `missing` appears only when
  the input has one.
- Pairwise functions take aligned vectors, `f(r, b)`, and throw a
  `DimensionMismatch` when the lengths differ.
- Regime variants take a predicate on the benchmark: `hit_rate(r, b; when = >(0))`.
- Errors: `ArgumentError` for bad data, `DomainError` for a parameter out of
  range (`alpha ∉ (0, 1)`), `DimensionMismatch` for shapes, and
  `InsufficientHistoryError` (kept).

### Option types

```julia
abstract type CorrelationMethod end
struct Pearson  <: CorrelationMethod end
struct Spearman <: CorrelationMethod end
struct Kendall  <: CorrelationMethod end

abstract type LongRunVariance end
struct IID <: LongRunVariance end
struct HansenHodrick <: LongRunVariance; overlap::Int; end
struct NeweyWest     <: LongRunVariance; lags::Int; end
```

### The table layer

- Internal traits `annualizes(f)` and `relative(f)` say whether `f` takes
  `periods_per_year` and whether it takes a benchmark. `summarize` and
  `rolling` use them to call each metric correctly. They are not exported in
  v0.2; making them a public extension point can wait until someone needs it.
- The date column is the first `TimeType` column, or `date = :col`. Dates are
  checked strictly. `periods_per_year` is inferred from the dates unless given.
- `summarize(table, metrics; benchmark, periods_per_year, align = :own)`
  returns one row per asset and one column per metric. `align = :common` drops
  the rows where any asset is missing, which replaces the `*_common_inception`
  variants.
- Presets are `Vector{Pair{String, Function}}` constants, one per v0.1
  `*_table` function: `PERFORMANCE`, `CONSISTENCY`, `ASYMMETRY`,
  `RISK_ADJUSTED`, `DISPERSION`, `DISTRIBUTION`, `CAPTURE`, `HIT_RATES`.

### Factor panels

- Panel functions take `AbstractMatrix` (dates × assets), with `missing` for an
  asset outside the universe. Table methods unpack a wide table into
  `(dates, assets, matrix)` and label the result.
- Cross-sectional kernels are exported: `ic(f, r, method)`,
  `quantile_labels(f, n)` and `within_groups(x, groups)`.
- Single-threaded. Threads come only where the benchmark shows a slow step;
  each date would then write its own output slot, so results stay
  deterministic.
- `groups` is an `AbstractVector` of labels (static) or an `AbstractMatrix`
  (labels that change over time). The table layer also takes a `Dict`.

### Result objects

```julia
struct ICSummary{T} <: Tables.AbstractRow
    periods::Int; nobs::Int
    mean::T; std::T; icir::T; skew::T; kurtosis::T; hit_rate::T
    ttest::OverlapTTest{T}        # pvalue(s.ttest)
    wilcoxon::SignedRankResult{T} # pvalue(s.wilcoxon)
    sign::SignTestResult{T}       # pvalue(s.sign)
end
```

`ic_decay` returns a `Vector{ICSummary}`, which `DataFrame(...)` turns into
v0.1's table. `capm(r, b)` returns a `CAPMFit` with `coef`, `stderror`,
`pvalue` and `r2`. `portfolio_returns` returns a `BookReturns` table (dates,
gross, turnover, cost, net).

## 5. API mapping (every v0.1 export)

Key: **Keep** (same name, new conventions) · **Rename** · **Fold** (expressed
with another function; documented recipe) · **Drop** (one-liner in the docs).

| v0.1 | v0.2 | |
| --- | --- | --- |
| `trailing_return(r, n)` | `total_return(last(r, n))` | Fold |
| `ytd_return` | `last(period_returns(r, dates, Year))` | Fold |
| `calendar_returns` | `period_returns(r, dates, Year)` (also `Quarter`, `Month`) | Rename |
| `annualized_return` | `annualized_return(r; periods_per_year)` / `annualized_return(r, dates)` (calendar) | Keep |
| `annualized_return_common_inception`, `annualized_return_since_inception` | `summarize(...; align = :common / :own)` | Fold |
| `cumulative_growth` | `growth(r; init = 1)` | Rename |
| `average_gain`, `average_loss` | same | Keep |
| `annualized_volatility`, `vol_of_vol`, `downside_variance`, `upside_variance`, `annualized_downside_deviation`, `annualized_upside_deviation`, `variance_ratio`, `deviation_ratio` | same, `ddof` → `corrected` | Keep |
| `to_drawdowns` | `drawdowns(r)` | Rename |
| `max_drawdown`, `average_drawdown`, `average_drawdown_duration`, `ulcer_index` | same | Keep |
| `top_drawdowns` | `drawdown_episodes(r, dates; n)` → `Vector{DrawdownEpisode}` | Rename |
| `compare_drawdowns`, `drawdowns_table`, `time_to_recovery_table` | `compare_drawdowns(table; benchmark)` built on episodes; the two tables become presets | Keep / Fold |
| `cvar`, `anderson_darling_pvalue`, `bowley_skewness`, `tail_count`, `tail_index`, `tail_dispersion_ratio` | same | Keep |
| `sharpe_ratio`, `sortino_ratio`, `calmar_ratio`, `martin_ratio`, `starr`, `rachev_ratio`, `tail_ratio`, `omega_ratio` | same; no `annualize` flag (`periods_per_year = 1`) | Keep |
| `beta` | `beta(r, b; when)` | Keep |
| `bull_bear_beta` | `beta(r, b; when = >(0))`, `beta(r, b; when = <(0))` | Fold |
| `capm_table` | `capm(r, b)` → `CAPMFit` | Rename |
| `treynor_ratio`, `active_return`, `tracking_error`, `information_ratio` | same | Keep |
| `up_capture`, `down_capture`, `capture_spread`, `overall_capture`, `tail_capture_ratio` | same | Keep |
| `capture_table` | preset `CAPTURE` | Fold |
| `hit_rate`, `win_loss_ratio` | same, with `when` | Keep |
| `bull_hit_rate`, `bear_hit_rate`, `bull_win_loss_ratio`, `bear_win_loss_ratio` | `when = >(0)` / `<(0)` | Fold |
| `skill_hit_rate` | same (Youden's J) | Keep |
| `hit_rate_table` | preset `HIT_RATES` | Fold |
| `rolling_volatility`, `rolling_annualized_return`, `rolling_beta`, `rolling_active_return`, `rolling_tracking_error`, `rolling_information_ratio`, `rolling_hit_rate`, `rolling_omega_ratio`, `rolling_up_capture`, `rolling_down_capture`, `rolling_capture_spread` | `rolling(f, r, w)`, `rolling(f, r, b, w)`; fast methods for `std`, `mean`, `sum`, `beta` by dispatch on `f` | Fold |
| `performance_table`, `consistency_table`, `asymmetry_table`, `risk_adjusted_return_table`, `dispersion_table`, `distribution_table` | `summarize(table, PRESET)` | Fold |
| `detect_extreme_outliers` | `outlier_share(v; k = 4)`; recipe for a table | Rename |
| `detect_internal_nan` | `has_internal_missing(v)` | Rename |
| `fill_first_nan` | `coalesce` / one-liner | Drop |
| `DateLike`, `InsufficientHistoryError` | same | Keep |
| `forward_returns` | same, plus `forward_returns!` | Keep |
| `information_coefficient` | same (panel), plus kernel `ic(f, r, method)` | Keep |
| `time_series_ic` | same | Keep |
| `ic_summary` | `ic_test(ic; overlap, tail)` → `ICSummary`; `ic_summary(F, R, h)` = `ic_test ∘ information_coefficient` | Keep |
| `ic_decay` | same → `Vector{ICSummary}` | Keep |
| `to_quantiles` | `quantile_labels(F, n; groups)` | Rename |
| `quantile_members` | `labels .== q` | Drop |
| `quantile_returns`, `quantile_forward_returns`, `quantile_forward_table`, `quantile_turnover` | same | Keep |
| `factor_autocorrelation`, `factor_rank_autocorrelation` | `factor_autocorrelation(F, lag; method = Pearson())` | Fold |
| `factor_autocorrelation_decay` | `[factor_autocorrelation(F, l) for l in 1:L]` | Fold |
| `quantile_weights`, `portfolio_returns`, `long_short_returns` | same; books return `BookReturns` | Keep |

## 6. Phases

Phase 0, the prototype and the API checkpoint come first, in that order. After
Phase 1, the returns track (Phases 2–4) and the factor track (Phases 5–7)
depend on nothing else, so they can run in parallel. Each phase ends with its
exit check green in CI.

### Phase 0: groundwork (S)
- Tag `master` as `v0.1.0`; open branch `v0.2`.
- Freeze golden data: copy `parity/output` (inputs and Python results, 1.8 MB)
  to `test/golden/`, with a loader, and write `test/golden/update.jl` to
  regenerate it (section 8). Tests then need no Python; the parity script stays
  an optional cross-check.
- Write `docs/src/semantics.md` from the list in section 1.
- Baseline: time `bench.jl` (523 dates × 5,184 assets) on v0.1 and on Python.
- Scaffold: CI (1.10 and the latest release; Linux and Windows), Aqua.jl,
  JET.jl, Documenter with doctests, CompatHelper, TagBot, JuliaFormatter
  (Blue style), and a `benchmark/` suite.
- **Exit:** CI is green on an empty module.

### Phase 0.5: prototype (M)
Build one thin path through every layer before applying the conventions to
100 functions:

- `sharpe_ratio` (kernel and table), `rolling` (generic, plus the `std` fast
  path), `summarize` with a two-metric preset, `information_coefficient` and
  `ic_summary` (with `ICSummary`), and `portfolio_returns` (with `BookReturns`).

It must answer, with the findings written back into section 4:

- Do missing propagation in kernels and skipping in the table layer give
  v0.1's numbers?
- Do the internal traits pass `periods_per_year` and the benchmark cleanly?
- Does `Tables.materializer` return a DataFrame for a DataFrame and a
  NamedTuple for a NamedTuple?
- Do the smooth kernels work with ForwardDiff?
- Does StatsFuns give the same p-values as Distributions?
- How fast is the slice against v0.1 on the benchmark panel?

**Exit:** the slice matches golden values, and section 4 is revised.

### Checkpoint: API review (S)
- Write `docs/src/api.md`: every export's signature with a one-line docstring,
  grouped by topic, following the revised conventions.
- You review names, argument order and keywords. Renames are cheap here and
  expensive after Phase 2.
- **Exit:** your approval.

### Phase 1: conventions and primitives (M)
- Option types, error types, the internal `annualizes` and `relative` traits.
- Primitives: `total_return`, `growth`, `drawdowns`, `infer_periods_per_year`,
  `check_dates`, and log/simple return conversion.
- A generic-type test harness for the smooth functions (`Float64`, `Float32`,
  `BigFloat`, ForwardDiff duals) and a missing-propagation harness for all
  kernels.
- **Exit:** primitives match golden values; `@inferred` and JET are clean.

### Phase 2: returns kernels (L)
- Performance, volatility, drawdowns (with `DrawdownEpisode`), distribution,
  ratios, benchmark (with `CAPMFit`), capture, consistency.
- For each item marked "may differ" in decision 1, try the ecosystem function
  against the golden values and keep our own code if it disagrees.
- **Exit:** every metric matches golden values at rtol 1e-9; no allocations in
  the scalar kernels.

### Phase 3: rolling and calendar (M)
- `rolling(f, x, w)` and `rolling(f, x, y, w)`; fast specialisations with
  running sums (compensated summation) for `mean`, `std`, `sum` and `beta`.
- `period_returns(r, dates, P)` for any `Dates.Period`.
- **Exit:** reproduces v0.1's 11 rolling functions, `calendar_returns` and
  `ytd_return` on golden data, and agrees with RollingFunctions on windows
  without missing values.

### Phase 4: table layer (M)
- Tables.jl input, date detection and checks, inferring `periods_per_year`,
  aligning a benchmark by date, `summarize`, `colwise`, table methods for
  `rolling` and `drawdowns`, and presets.
- **Exit:** the six v0.1 summary tables match golden values with DataFrame and
  NamedTuple inputs, and one smoke test passes with a `TimeArray`.

### Phase 5: factor kernels and panels (L)
- `ic`, `within_groups`, `quantile_labels` (cross-sectional);
  `forward_returns(!)`, `information_coefficient`, `time_series_ic`,
  `quantile_returns`, `quantile_forward_*`, `quantile_turnover` and
  `factor_autocorrelation` (panel).
- Long-format recipes in the docs (`groupby(:date)` and `groupby([:date, :sector])`).
- **Exit:** golden values match; single-threaded, the benchmark is at least as
  fast as v0.1.

### Phase 6: inference (M)
- `OverlapTTest` (Hansen-Hodrick lags over dates, Newey-West fallback, n−1
  divisor and df), the spaced sample, Wilcoxon and sign tests, `ICSummary`,
  `ic_test`, `ic_summary`, `ic_decay`.
- StatsAPI methods, `show`, and the Tables.jl row interface.
- **Exit:** golden p-values match, including the cases with a gap in the IC
  series; `capm` agrees with GLM's `lm`.

### Phase 7: books (M)
- `quantile_weights`, `portfolio_returns`, `long_short_returns` and
  `BookReturns`, with all the edge cases: start date, cash, a wiped-out book,
  blank rows, leading and trailing rows, an emptied long-short leg.
- **Exit:** golden values and the v0.1 edge-case tests pass.

### Phase 8: real data, docs, release (M)
- **Real-data acceptance:** rerun the momentum notebook's workflow in Julia on
  your real data and compare the headline numbers with the Python notebook
  (IC summary and decay, quantile returns, turnover, long-short returns). The
  script and the data stay local and uncommitted (licensed, CUSIP-level).
- Documenter site: getting started, a returns tutorial, a factor-research
  tutorial on synthetic data, semantics, the API mapping table (section 5) for
  readers coming from v0.1 or Python, and the API reference.
- A PrecompileTools workload, then measure time to first `summarize` and first
  `ic_summary`.
- Rewrite the Julia side of `parity/parity.jl` for the new API; the Python
  side stays as it is.
- Merge `v0.2` into `master` and tag `v0.2.0`.
- **Exit:** the definition of done below.

### v0.3 (not in this plan): plotting
- `ext/AlphalyticsMakieExt.jl` with recipes for growth, drawdowns, rolling
  metrics, risk-return, capture, IC series/histogram/QQ, IC decay, quantile
  returns and turnover: about 15 of Python's 40 plotting functions, the rest on
  request.

## 7. Tests

- **Golden tests:** each of the parity script's 218 cases, run through the
  new API, at rtol 1e-9 / atol 1e-12.
- **Behaviour tests:** port v0.1's ~1,020 assertions by topic, rewritten
  against the new API (edge cases, errors and messages).
- **Property tests:** the smooth functions give the same values for `Float32`,
  `BigFloat` and ForwardDiff within each type's precision. The table layer
  equals `map` over the kernels. Shuffling the assets doesn't change
  cross-sectional results. Missing propagates.
- **Reference packages (test only):** RollingFunctions for `rolling`, GLM for
  `capm`.
- **Quality:** Aqua (ambiguities, unbound type parameters, stale dependencies,
  piracy); JET `@test_opt` and `@test_call` on hot kernels; doctests.
- **Performance:** `benchmark/` tracked against the Phase 0 baseline.
- **Real-data acceptance:** run locally in Phase 8, not in CI.

## 8. Keeping Python and Julia in step

The two packages share definitions, not names. v0.2's function names and
arguments diverge from Python's (section 5); the formulas and rules in
section 1 do not.

- `docs/src/semantics.md` is the written contract for both.
- A change to a definition lands in both packages in the same piece of work.
- Then run `test/golden/update.jl`. It runs `parity/parity.py` with the Python
  in `ENV["ALPHALYTICS_PYTHON"]`, rewrites `test/golden/`, and prints which
  values changed. Review that diff and commit it with the change.
- A change that only touches Python's or Julia's API needs no golden refresh.

Without this rule the packages drift apart without anyone noticing.

## 9. Risks

| Risk | Mitigation |
| --- | --- |
| A convention turns out wrong after many functions use it | The Phase 0.5 prototype and the API checkpoint come before bulk work |
| Ecosystem functions differ from SciPy or pandas in edge cases (Wilcoxon thresholds, AD p-value, rolling precision) | Golden tests decide; keep our own implementation when they disagree |
| `missing` propagating surprises pandas users | The table layer skips as v0.1 does; the docs say so up front |
| Generic code becomes type-unstable or slow | `@inferred`, JET, allocation tests and benchmarks in CI |
| Load time from StatsBase and the p-value functions | A PrecompileTools workload; measure in Phase 8 |
| Synthetic test data misses real-data problems | Real-data acceptance in Phase 8 |
| Python and Julia drift apart | The rule and script in section 8 |
| Scope creep (plotting, threads, labelled arrays) | Plotting is v0.3; threads only where the benchmark asks; generic `AbstractMatrix` code already accepts labelled arrays |

## 10. Definition of done for v0.2

- The API was approved at the checkpoint.
- All golden cases and ported behaviour tests pass.
- Aqua and JET are clean, and the doctests pass.
- CI is green on Julia 1.10 and the latest release, on Linux and Windows.
- Single-threaded benchmarks are no slower than v0.1.
- The real-data acceptance run matches the Python notebook's headline numbers.
- The docs build.
- `master` is tagged `v0.2.0`.
