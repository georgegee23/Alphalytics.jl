# Strategy against a benchmark: CAPM beta and alpha, Treynor, active return,
# tracking error and the information ratio.

"""Beta of `y` on `x` over the pairs where both are present; NaN with < 2 pairs or a flat benchmark."""
function _beta_one(y, x)
    keep = [!isnan(y[i]) && !isnan(x[i]) for i in eachindex(y, x)]
    yy = y[keep]
    xx = x[keep]
    n = length(xx)
    n < 2 && return NaN
    mx = sum(xx) / n
    var_x = sum(abs2(mx - v) for v in xx) / (n - 1)
    (var_x == 0 || _isclose0(var_x, 1e-15)) && return NaN
    my = sum(yy) / n
    cov = sum((yy[i] - my) * (xx[i] - mx) for i in 1:n) / (n - 1)
    return cov / var_x
end

_betas(M::AbstractMatrix, b) = [_beta_one(view(M, :, j), b) for j in axes(M, 2)]

"""
    beta(returns, benchmark)

Beta of each strategy against the benchmark, `Cov(r, b) / Var(b)` with sample
statistics, over the dates where both have a return (a gap in one strategy
does not shrink the others). Missing with fewer than 2 observations or a flat
benchmark.

`returns` and `benchmark` must share the same dates: a vector benchmark must
have one value per row, a table benchmark the same dates.
"""
function beta(returns::AbstractDataFrame, benchmark)
    p = _panel(returns)
    b = _bench(benchmark, p; same_dates = true)
    return _asset_table(p.assets, "beta" => _betas(p.values, b))
end
beta(returns::AbstractVector, benchmark::AbstractVector) =
    _out(_beta_one(_tofloat(returns), _bench(benchmark, returns)))

"""Rows where every strategy and the benchmark have a value."""
_complete_rows(M, b) = [i for i in axes(M, 1) if !isnan(b[i]) && all(!isnan, view(M, i, :))]

"""
    bull_bear_beta(returns, benchmark) -> DataFrame

Beta in bull markets (benchmark > 0) and bear markets (benchmark < 0) for each
strategy, in the columns `"Bull Beta"` and `"Bear Beta"`. Computed on the
period common to every strategy, so they compare; benchmark periods of exactly
0 are in neither regime. Missing for a regime with fewer than 2 observations.
"""
function bull_bear_beta(returns::AbstractDataFrame, benchmark)
    p = _panel(returns)
    b = _bench(benchmark, p)
    rows = _complete_rows(p.values, b)
    if isempty(rows)
        nan = fill(NaN, size(p, 2))
        return _asset_table(p.assets, "Bull Beta" => nan, "Bear Beta" => nan)
    end
    bull = [i for i in rows if b[i] > 0]
    bear = [i for i in rows if b[i] < 0]
    return _asset_table(p.assets, "Bull Beta" => _betas(p.values[bull, :], b[bull]),
                        "Bear Beta" => _betas(p.values[bear, :], b[bear]))
end

"""
    capm_table(returns, benchmark=nothing; periods_per_year=nothing) -> DataFrame

CAPM beta and alpha of each strategy: columns `Beta`, `"Periodic Alpha"`
(`mean(r) - beta * mean(b)`) and `"Annualized Alpha"` (periodic alpha times
`periods_per_year`, the linear Jensen's-alpha convention). Computed on the
dates where every strategy and the benchmark have a return. Without a
benchmark, the equal-weight average of the strategies is used. Missing with
fewer than 2 common dates.

# Throws
- `ArgumentError`: no rows, or a benchmark on other dates.
"""
function capm_table(returns::AbstractDataFrame, benchmark = nothing; periods_per_year = nothing)
    p = _panel(returns)
    _rows(p) == 0 && throw(ArgumentError("returns cannot be empty"))
    b = benchmark === nothing ? [_nanmean(view(p.values, i, :)) for i in 1:_rows(p)] :
        _bench(benchmark, p; same_dates = true)
    ppy = _ppy(periods_per_year, p.dates)
    rows = _complete_rows(p.values, b)
    if length(rows) < 2
        nan = fill(NaN, size(p, 2))
        return _asset_table(p.assets, "Beta" => nan, "Periodic Alpha" => nan, "Annualized Alpha" => nan)
    end
    M = p.values[rows, :]
    bb = b[rows]
    betas = _betas(M, bb)
    mb = sum(bb) / length(bb)
    alphas = [sum(view(M, :, j)) / length(rows) - betas[j] * mb for j in axes(M, 2)]
    return _asset_table(p.assets, "Beta" => betas, "Periodic Alpha" => alphas,
                        "Annualized Alpha" => alphas .* ppy)
end

function _treynor(M::AbstractMatrix, b, dates, rfr, periods_per_year, annualize)
    rows = _complete_rows(M, b)
    betas = _betas(M[rows, :], b[rows])
    betas = [_isclose0(x, 1e-15) ? NaN : x for x in betas]
    mean_excess = [_nanmean(M[rows, j]) - rfr for j in axes(M, 2)]
    out = mean_excess ./ betas
    annualize || return out
    return out .* _ppy(periods_per_year, dates)
end

"""
    treynor_ratio(returns, benchmark; rfr=0.0, periods_per_year=nothing, annualize=true)

Treynor ratio: mean excess return per unit of beta,
`mean(r - rfr) / beta`, times `periods_per_year` when `annualize` (linear,
since beta has no time unit). Computed on the dates where the strategies (all
of them, for a table) and the benchmark have a return. Missing where beta is
zero or undefined.
"""
function treynor_ratio(returns::AbstractDataFrame, benchmark; rfr::Real = 0.0, periods_per_year = nothing,
                       annualize::Bool = true)
    p = _panel(returns)
    b = _bench(benchmark, p)
    return _asset_table(p.assets, "treynor_ratio" =>
                        _treynor(p.values, b, p.dates, rfr, periods_per_year, annualize))
end
function treynor_ratio(returns::AbstractVector, benchmark::AbstractVector; rfr::Real = 0.0,
                       periods_per_year = nothing, annualize::Bool = true, dates = nothing)
    M = reshape(_tofloat(returns), :, 1)
    return _out(_treynor(M, _bench(benchmark, returns), dates, rfr, periods_per_year, annualize)[1])
end

"""Excess returns `r - b` on the dates where both exist, and those dates (or nothing)."""
function _excess(c, b, dates)
    keep = [!isnan(c[i]) && !isnan(b[i]) for i in eachindex(c, b)]
    return c[keep] .- b[keep], dates === nothing ? nothing : dates[keep]
end

function _active_return_one(c, b, dates, periods_per_year)
    e, d = _excess(c, b, dates)
    isempty(e) && return NaN
    return sum(e) / length(e) * _ppy(periods_per_year, d)
end

function _tracking_error_one(c, b, dates, periods_per_year)
    e, d = _excess(c, b, dates)
    length(e) < 2 && return NaN
    return _nanstd(e, 1) * sqrt(_ppy(periods_per_year, d))
end

function _information_ratio_one(c, b, dates, periods_per_year)
    ar = _active_return_one(c, b, dates, periods_per_year)
    te = _tracking_error_one(c, b, dates, periods_per_year)
    return (isnan(te) || te == 0) ? NaN : ar / te
end

for (fname, kernel) in ((:active_return, :_active_return_one), (:tracking_error, :_tracking_error_one),
                        (:information_ratio, :_information_ratio_one))
    @eval begin
        function $fname(returns::AbstractDataFrame, benchmark; periods_per_year = nothing)
            p = _panel(returns)
            b = _bench(benchmark, p)
            vals = [$kernel(view(p.values, :, j), b, p.dates, periods_per_year) for j in 1:size(p, 2)]
            return _asset_table(p.assets, $(string(fname)) => vals)
        end
        $fname(returns::AbstractVector, benchmark::AbstractVector; periods_per_year = nothing, dates = nothing) =
            _out($kernel(_tofloat(returns), _bench(benchmark, returns),
                         dates === nothing ? nothing : collect(dates), periods_per_year))
    end
end

@doc """
    active_return(returns, benchmark; periods_per_year=nothing)

Annualized arithmetic mean of the excess return `r - b`, over the dates where
both exist. `periods_per_year` is inferred from those dates when omitted.
""" active_return

@doc """
    tracking_error(returns, benchmark; periods_per_year=nothing)

Annualized standard deviation of the excess return `r - b`. Missing with fewer
than 2 observations.
""" tracking_error

@doc """
    information_ratio(returns, benchmark; periods_per_year=nothing)

Annualized information ratio: [`active_return`](@ref) over
[`tracking_error`](@ref). Missing when the tracking error is zero.
""" information_ratio
