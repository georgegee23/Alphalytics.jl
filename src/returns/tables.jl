# Summary tables: the trailing performance table and the multi-metric tearsheets.

"""
    performance_table(returns; periods_per_year=nothing, annualize=:periods, start=nothing) -> DataFrame

A standard institutional performance table: one row per strategy, columns
`"1M"`, `"3M"`, `"YTD"`, `"1 Year"`, `"3 Year"`, `"5 Year"`, `"10 Year"` and
`"SI"` (since the common inception).

Trailing windows are the last periods of the shared calendar. A missing return
in one strategy does not delete that date for the others, nor pull an older
return into the window. A strategy whose track record does not span a window
is missing for it; a gap strictly inside a window is skipped. SI is the only
column that needs every strategy on every date.

`annualize` picks one convention for every column:

- `:periods` (default): 1M and 3M are the last `P/12` and `P/4` rows (truncated),
  the year columns the last `k * P` rows, and SI is annualized over `n / P` years.
- `:calendar`: every window is an exact calendar span ending on the last date
  (see [`annualized_return`](@ref)), and SI is annualized over elapsed days
  (see [`annualized_return_common_inception`](@ref)). A window whose start the
  data do not reach is missing.

YTD is the calendar year either way. A common period shorter than a year
leaves SI missing.

# Throws
- `ArgumentError`: no returns; an invalid `annualize` or `start`; or, for
  calendar SI, no `start` and no date before the common period.
"""
function performance_table(returns::AbstractDataFrame; periods_per_year = nothing, annualize = :periods,
                           start = nothing)
    method = _check_annualize(annualize, start)
    p = _panel(returns)
    all(isnan, p.values) && throw(ArgumentError("No returns to tabulate."))
    k = size(p, 2)
    if method === :calendar
        m1 = _calendar_trailing(p, 1)
        m3 = _calendar_trailing(p, 3)
        years = [_annualized(p, y, nothing, :calendar) for y in (1, 3, 5, 10)]
        si = try
            _common_inception(p, nothing, :calendar, start)
        catch err
            err isa InsufficientHistoryError || rethrow()
            fill(NaN, k)
        end
    else
        ppy = _ppy(periods_per_year, p.dates)
        m1 = _trailing(p, trunc(Int, ppy / 12))
        m3 = _trailing(p, trunc(Int, ppy / 4))
        years = [_annualized(p, y, ppy, :periods) for y in (1, 3, 5, 10)]
        si = try
            _common_inception(p, ppy, :periods, nothing)
        catch err
            err isa InsufficientHistoryError || rethrow()
            fill(NaN, k)
        end
    end
    return _asset_table(p.assets, "1M" => m1, "3M" => m3, "YTD" => _ytd(p),
                        "1 Year" => years[1], "3 Year" => years[2], "5 Year" => years[3],
                        "10 Year" => years[4], "SI" => si)
end

"""
    consistency_table(returns, benchmark; periods_per_year=nothing) -> DataFrame

Relative consistency and active risk of each strategy: `"Hit Rate"`,
`"Bull Hit Rate"`, `"Bear Hit Rate"`, `"Skill Hit Rate"`, `"Act. Ret. (Ann.)"`,
`"TE (Ann.)"` and `"Info Ratio"`. Each strategy is paired with the benchmark on
its own dates.
"""
function consistency_table(returns::AbstractDataFrame, benchmark; periods_per_year = nothing)
    p = _panel(returns)
    b = _bench(benchmark, p)
    ppy = _ppy(periods_per_year, p.dates)
    col(f) = [f(view(p.values, :, j), b) for j in 1:size(p, 2)]
    vs(f) = [f(view(p.values, :, j), b, p.dates, ppy) for j in 1:size(p, 2)]
    return _asset_table(p.assets, "Hit Rate" => col(_hit_rate), "Bull Hit Rate" => col(_bull_hit_rate),
                        "Bear Hit Rate" => col(_bear_hit_rate), "Skill Hit Rate" => col(_skill_hit_rate),
                        "Act. Ret. (Ann.)" => vs(_active_return_one), "TE (Ann.)" => vs(_tracking_error_one),
                        "Info Ratio" => vs(_information_ratio_one))
end

"""
    asymmetry_table(returns, benchmark) -> DataFrame

Up/down asymmetry and payoff profile of each strategy: `"Up Capture"`,
`"Down Capture"`, `"Overall Capture"` (missing when down capture is zero or
negative), `"Tail Capture"`, `"Bull Win/Loss"`, `"Bear Win/Loss"` and
`"Win/Loss Ratio"`.
"""
function asymmetry_table(returns::AbstractDataFrame, benchmark)
    p = _panel(returns)
    b = _bench(benchmark, p)
    col(f) = [f(view(p.values, :, j), b) for j in 1:size(p, 2)]
    up = col(_up_capture)
    down = col(_down_capture)
    return _asset_table(p.assets, "Up Capture" => up, "Down Capture" => down,
                        "Overall Capture" => _overall_capture_one.(up, down),
                        "Tail Capture" => col(_tail_capture_ratio),
                        "Bull Win/Loss" => col(_bull_win_loss_ratio), "Bear Win/Loss" => col(_bear_win_loss_ratio),
                        "Win/Loss Ratio" => col(_win_loss_ratio))
end

"""
    risk_adjusted_return_table(returns, benchmark; rfr=0.0, periods_per_year=nothing, alpha=0.95) -> DataFrame

Risk-adjusted return of each strategy against six kinds of risk: `"Sharpe"`
(total volatility), `"Sortino"` (downside deviation, with MAR = `rfr`),
`"Treynor"` (beta to `benchmark`), `"Calmar"` (maximum drawdown), `"Martin"`
(Ulcer Index) and `"STARR"` (CVaR at `alpha`).
"""
function risk_adjusted_return_table(returns::AbstractDataFrame, benchmark; rfr::Real = 0.0,
                                    periods_per_year = nothing, alpha::Real = 0.95)
    p = _panel(returns)
    b = _bench(benchmark, p)
    ppy = _ppy(periods_per_year, p.dates)
    treynor = [_treynor(p.values[:, j:j], b, p.dates, rfr, ppy, true)[1] for j in 1:size(p, 2)]
    return _asset_table(p.assets,
                        "Sharpe" => _sharpe_ratio(p; rfr, periods_per_year = ppy),
                        "Sortino" => _sortino_ratio(p; mar = rfr, periods_per_year = ppy),
                        "Treynor" => treynor,
                        "Calmar" => _calmar_ratio(p; periods_per_year = ppy),
                        "Martin" => _martin_ratio(p; rfr, periods_per_year = ppy),
                        "STARR" => _starr(p; rfr, alpha, periods_per_year = ppy))
end

"""
    dispersion_table(returns; window=36, periods_per_year=nothing, mar=0.0, normalized_vov=true) -> DataFrame

Dispersion profile of each strategy: `"Volatility (Ann.)"`, `"Vol of Vol"`
(the coefficient of variation of `window`-period rolling volatility when
`normalized_vov`), `"Upside Dev (Ann.)"`, `"Downside Dev (Ann.)"` and
`"UD/DD Ratio"`, relative to `mar`.
"""
function dispersion_table(returns::AbstractDataFrame; window::Integer = 36, periods_per_year = nothing,
                          mar::Real = 0.0, normalized_vov::Bool = true)
    p = _panel(returns)
    ppy = _ppy(periods_per_year, p.dates)
    return _asset_table(p.assets,
                        "Volatility (Ann.)" => _annualized_volatility(p; periods_per_year = ppy),
                        "Vol of Vol" => _vol_of_vol(p; window, periods_per_year = ppy, normalized = normalized_vov),
                        "Upside Dev (Ann.)" => _annualized_upside_deviation(p; mar, periods_per_year = ppy),
                        "Downside Dev (Ann.)" => _annualized_downside_deviation(p; mar, periods_per_year = ppy),
                        "UD/DD Ratio" => _deviation_ratio(p; mar))
end

"""
    distribution_table(returns; tail_quantile=0.05) -> DataFrame

Distributional shape of each strategy: `"N Obs"`, `"N Left Tail"`,
`"N Right Tail"` (see [`tail_count`](@ref)), `"CVaR 95%"` (at
`1 - tail_quantile`, named accordingly), `"CVaR 99%"` (unless that is the
previous column), `"Skewness"` and `"Excess Kurtosis"` (the bias-adjusted
sample estimates).
"""
function distribution_table(returns::AbstractDataFrame; tail_quantile::Real = 0.05)
    p = _panel(returns)
    alpha_main = 1 - tail_quantile
    pairs = Pair{String, Any}[
        "N Obs" => [count(!isnan, view(p.values, :, j)) for j in 1:size(p, 2)],
        "N Left Tail" => _tail_count(p; tail = :left, quantile = tail_quantile),
        "N Right Tail" => _tail_count(p; tail = :right, quantile = tail_quantile),
        @sprintf("CVaR %.0f%%", 100 * alpha_main) => _cvar(p; alpha = alpha_main),
    ]
    isapprox(alpha_main, 0.99; rtol = 1e-5, atol = 1e-8) || push!(pairs, "CVaR 99%" => _cvar(p; alpha = 0.99))
    push!(pairs, "Skewness" => _per_column(_pd_skew, p))
    push!(pairs, "Excess Kurtosis" => _per_column(_pd_kurt, p))
    return _asset_table(p.assets, pairs...)
end
