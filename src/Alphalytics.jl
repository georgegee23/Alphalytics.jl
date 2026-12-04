"""
    Alphalytics

Returns and equity-factor analytics: performance, risk and benchmark-relative
statistics of return series, and information coefficients, quantile books and
turnover of factors.

Data are wide tables: a `DataFrame` with a `Date` (or `DateTime`) column and one
numeric column per asset or strategy. `missing` (or `NaN`) marks an absent
value on input; every result uses `missing` for a value that is absent or
undefined. Single series are plain vectors. See the README for the full layout.

Factor functions take the factor known at date t and the per-period returns
on the same dates, unshifted: the factor at t is scored against the compounded
return over t+1 .. t+periods (see [`forward_returns`](@ref)).
"""
module Alphalytics

using DataFrames
using Dates
using Distributions: Binomial, Normal, TDist, cdf, ccdf, logcdf, logccdf, logpdf
using Printf: @sprintf
using Statistics: mean, median
using StatsBase: tiedrank

include("data.jl")
include("stats.jl")
include("utils.jl")

# Returns-based analysis, one file per topic (as alphalytics.returns).
include("returns/_annualize.jl")
include("returns/performance.jl")
include("returns/rolling.jl")
include("returns/volatility.jl")
include("returns/drawdowns.jl")
include("returns/distribution.jl")
include("returns/ratios.jl")
include("returns/benchmark.jl")
include("returns/capture.jl")
include("returns/consistency.jl")
include("returns/tables.jl")

# Factor analysis (as alphalytics.factors).
include("factors/_checks.jl")
include("factors/forward.jl")
include("factors/ic.jl")
include("factors/quantiles.jl")
include("factors/turnover.jl")
include("factors/portfolio.jl")

export DateLike, InsufficientHistoryError
# performance
export trailing_return, ytd_return, calendar_returns,
    annualized_return, annualized_return_common_inception, annualized_return_since_inception,
    cumulative_growth, average_gain, average_loss
# volatility
export annualized_volatility, vol_of_vol,
    downside_variance, annualized_downside_deviation,
    upside_variance, annualized_upside_deviation,
    variance_ratio, deviation_ratio
# drawdowns
export to_drawdowns, max_drawdown, top_drawdowns, compare_drawdowns,
    drawdowns_table, time_to_recovery_table,
    average_drawdown, average_drawdown_duration, ulcer_index
# distribution
export cvar, anderson_darling_pvalue, bowley_skewness, tail_count, tail_index, tail_dispersion_ratio
# ratios
export sharpe_ratio, sortino_ratio, calmar_ratio, martin_ratio, starr,
    rachev_ratio, tail_ratio, omega_ratio
# benchmark
export beta, bull_bear_beta, capm_table, treynor_ratio,
    active_return, tracking_error, information_ratio
# capture
export up_capture, down_capture, capture_spread, overall_capture, tail_capture_ratio, capture_table
# consistency
export hit_rate, bull_hit_rate, bear_hit_rate, skill_hit_rate, hit_rate_table,
    win_loss_ratio, bull_win_loss_ratio, bear_win_loss_ratio
# rolling
export rolling_volatility, rolling_annualized_return, rolling_beta,
    rolling_active_return, rolling_tracking_error, rolling_information_ratio,
    rolling_hit_rate, rolling_omega_ratio,
    rolling_up_capture, rolling_down_capture, rolling_capture_spread
# tables
export performance_table, consistency_table, asymmetry_table,
    risk_adjusted_return_table, dispersion_table, distribution_table
# factors
export forward_returns,
    information_coefficient, time_series_ic, ic_summary, ic_decay,
    to_quantiles, quantile_members, quantile_returns, quantile_forward_returns, quantile_forward_table,
    factor_autocorrelation, factor_autocorrelation_decay, factor_rank_autocorrelation, quantile_turnover,
    quantile_weights, portfolio_returns, long_short_returns
# utils
export detect_extreme_outliers, detect_internal_nan, fill_first_nan

end # module
