# Semantics

This page is the contract that the Python package `alphalytics` and
Alphalytics.jl share. Function names and argument styles differ between the
two; the definitions on this page do not. The golden data in `test/golden`
(produced by the Python package) pins the numbers down, and every formula not
spelled out here is defined by the function's docstring and those values.

A change to anything on this page lands in both packages, followed by
`test/golden/update.jl` (see `test/golden/README.md`).

## Data

- **Returns** are simple periodic returns as decimals (`0.01` is 1%), one row
  per date, one column per asset or strategy.
- **Dates** must be unique and strictly increasing, oldest first. A repeated
  date or dates out of order are an error that names the first repeated date or
  says how to sort; the data are never sorted silently. This applies to
  returns, benchmarks, factors, quantile labels, weights and `weight_by`.
  Inputs without dates, and the data-cleaning utilities, are not checked.
- **Absent values.** A series is evaluated over its own values, skipping the
  dates where it has none. A function of a series and a benchmark uses the
  dates where both have a value. Exceptions (forward returns, books, quantile
  returns) are stated below.
- **Undefined results** (no volatility, too few values, an empty regime) are
  NaN in Python and in Julia v0.2, `missing` in Julia v0.1. `Inf` stays `Inf`,
  e.g. a win/loss ratio with no losses.

## Frequency and annualization

**Periods per year** is inferred from the median gap between dates when not
given:

| Median gap (days) | Periods per year |
| --- | --- |
| below 1 | error: pass it explicitly |
| 1 to 3 | 252, or 365 when Saturdays and Sundays each make up at least 10% of the dates |
| 6 to 8 | 52 |
| 13 to 16 | 26 |
| 27 to 33 | 12 |
| 85 to 95 | 4 |
| 360 to 370 | 1 |
| anything else | error: pass it explicitly |

Fewer than two dates is an error.

**Annualized return**, two methods:

- *Periods* (default): `prod(1 + r)^(periods_per_year / n) - 1`, with `n` the
  number of returns. A trailing window of `years` years is the last
  `years * periods_per_year` rows.
- *Calendar*: `prod(1 + r)^(365.25 / days) - 1`, with `days` the calendar span.
  A trailing window of `years` years holds the rows dated after the date
  `years` calendar years before the last date, moved to its month end when the
  last date is a month end or the last business day of its month. The base
  date (the last date on or before the window's start) must be among the dates
  and no further before the start than the slack: one period less a day for
  sub-monthly data, at least 6 days, and exactly 6 days for monthly or coarser
  data. Otherwise the window is not covered and the result is undefined.

Both methods:

- A strategy whose track record does not span the window is undefined.
- A growth factor below 0 (a loss beyond 100%, possible for a long-short
  spread) has no annualized return: undefined, never an error. A growth factor
  of exactly 0 annualizes to -1.
- *Since inception* annualizes each column over its own history, from the
  date before its first return. A history shorter than a year is annualized.
  For the calendar method, a column whose first return is on the first date
  needs an explicit `start`.
- *Common inception* annualizes every column over the dates where all have
  returns, and needs at least a year of them.

## Factors

### Timing

A factor value known at the close of date t is scored against the return
earned after t. The **forward return** over `h` periods at t is
`prod(1 + r[t+1 .. t+h]) - 1`. It is undefined when any return in the window
is missing (a gap is never compounded as 0%) or when the window runs past the
last row. A return of -100% or worse inside the window makes it -1. Factor
functions take the factor and the per-period returns on the same dates,
unshifted.

### Information coefficient

- **IC at date t**: the correlation across assets between the factor at t and
  the forward return at t, over the assets that have both. Spearman (rank IC)
  by default; Pearson and Kendall (tau-b) on request. Ranks are average ranks.
- **Undefined IC**: fewer than two assets with both values, or a side whose
  values are all equal.
- **Group-neutral IC**: each asset is compared only with others in its group
  on the same date. Spearman ranks both sides within each group, centres them
  and scales them by the group's size; Pearson demeans within each group. Then
  one correlation is taken across all assets. Assets without a group and groups
  with a single asset on a date are left out. Kendall has no group-neutral
  form (an error).

### IC summary and significance

Over the IC series, one entry per date, with gaps where there is no IC:

- **Descriptive statistics** use every IC: mean, standard deviation (n - 1),
  ICIR = mean / std (per period, not annualized), skewness and excess kurtosis
  (SciPy's biased definitions), the share of ICs above 0, and the count.
- **Overlap** for horizon `h`: the forward returns of ICs fewer than `h` dates
  apart share returns. Distances count dates, so a missing IC leaves a gap
  rather than bringing its neighbours closer.
- **t-test of the mean IC against 0** (Hansen-Hodrick):
  1. Demean the ICs and set the dates without an IC to 0. Call the result `e`.
  2. Add the autocovariances of `e` in full, over lags 1 .. min(h - 1, dates - 1)
     counted in dates: `gamma_0 + 2 * sum_k gamma_k`, divided by n - 1, where
     n is the number of ICs.
  3. If that is not positive, use Newey-West weights `1 - k/h` over the same
     lags instead.
  4. `t = mean / sqrt(long-run variance / n)`, with n - 1 degrees of freedom.

  For h = 1 this is the ordinary one-sample t-test.
- **Wilcoxon signed-rank and sign tests** use a sample of ICs at least `h`
  dates apart. It is taken greedily: the first IC, then the next one at least
  `h` dates after the last one kept, and so on.
  - Wilcoxon matches SciPy's defaults: zeros are dropped from the statistic,
    there is no continuity correction, and the method is chosen automatically:
    - exact for up to 50 observations without ties or zeros;
    - an exact sign-flip permutation for up to 13 observations with ties or
      zeros;
    - the normal approximation (with tie correction) otherwise.
  - The sign test is SciPy's exact binomial test of the share of positive ICs
    against 1/2.
- **Edge cases:** a constant IC series has p-value 0 when its mean is non-zero
  in the tested direction and 1 otherwise. Fewer than two ICs gives undefined
  p-values. No IC at all is an error.
- **Alternatives:** two-sided (default), greater (IC > 0) or less.

### Quantiles

- Each slice of m values (a date's cross-section by default) is cut by rank
  into `q` buckets that differ in size by at most one. The value at position p
  (0 for the lowest, m - 1 for the highest) gets label
  `max(1, ceil(p * q / (m - 1)))`. These are `pandas.qcut`'s buckets, computed
  exactly.
- Tied values take the label of their average position, so a tie never splits
  across buckets, and some buckets can be empty on a date.
- A slice with fewer than `q` values, or whose values are all equal, has no
  labels.
- Group-neutral quantiles bucket each group on its own on each date. An asset
  without a group has no label, nor do the assets of a group that is too small
  or constant on that date.

### Quantile returns and turnover

- **Quantile return at t+1**: the mean (equal weights, or weights from
  `weight_by` known at t) of the returns at t+1 of the assets labelled with
  that quantile at t. Every quantile is rebalanced every period. A member with
  a missing or zero weight is left out.
- **Quantile turnover at t**: the share of the quantile's names at t that were
  not in it at t-1. It is undefined on the first date and when the quantile is
  empty.

### Books

These rules apply to a long-only book from target weights (for example a
quantile's weights):

- **Formation.** The book is formed at the close of the first date with a
  target, counting from the date before the first return. It earns a return on
  every date after that, up to the last date with any return.
- **Rebalancing.** Every `holding` rows after formation, the book moves to the
  target. A rebalance date without a target holds the book as it is. In
  between, the weights drift with the assets' returns.
- **Missing returns.** An asset with no return in a period leaves the book from
  then on, as a delisting would, and the rest is reweighted. It comes back only
  at a rebalance.
- **Cash.** A book whose held names all lack a return, or whose value falls to
  0, holds cash (0%) until the next rebalance. That rebalance buys the new book
  with turnover 0.5.
- **Blank rows.** A date between the first and last dates with returns on
  which no asset has a return is an error ("drop or fill those rows"). Blank
  rows before the first return or after the last one are fine. The same rule
  applies to quantile returns and long-short books.
- **Turnover** is the sum of absolute weight changes / 2 at the previous
  close. It is 0 between rebalances, and undefined at formation, which is not
  charged.
- **Cost** is `cost` × the value traded (2 × turnover). Net = gross - cost.
  `cost` must not be negative, and weights must not be negative.
- **Long-short.** Each leg is a book of one unit. The spread is the long leg's
  return minus the short leg's, each per unit of its own value. Cost adds both
  legs' costs. A leg that empties holds cash, where the per-period quantile
  return would be undefined. The long and short labels must differ and must
  each occur at least once.

## Errors

Python raises `ValueError` (or `TypeError`) where Julia throws
`ArgumentError`. Too short a history to annualize is
`InsufficientHistoryError` in both. The golden data includes the error cases.
