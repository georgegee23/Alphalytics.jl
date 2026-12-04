# Volatility: total, downside and upside dispersion, and vol-of-vol.

# Per-asset kernel `f(p::Panel) -> Vector{Float64}` wrapped as a table method
# (one row per asset, column `name`) and a vector method (a scalar).
macro _per_asset(fname, name, kernel)
    quote
        function $(esc(fname))(returns::AbstractDataFrame; kwargs...)
            p = _panel(returns)
            return _asset_table(p.assets, $name => $(esc(kernel))(p; kwargs...))
        end
        function $(esc(fname))(returns::AbstractVector; dates = nothing, kwargs...)
            return _out($(esc(kernel))(_vecpanel(returns, dates); kwargs...)[1])
        end
    end
end

_per_column(f, p::Panel) = [f(view(p.values, :, j)) for j in 1:size(p, 2)]

function _annualized_volatility(p::Panel; periods_per_year = nothing, ddof::Integer = 1)
    ppy = _ppy(periods_per_year, p.dates)
    return _per_column(c -> _nanstd(c, ddof) * sqrt(ppy), p)
end

"""
    annualized_volatility(returns; periods_per_year=nothing, ddof=1)

Annualized standard deviation of returns: `std(r) * sqrt(periods_per_year)`,
skipping gaps. `ddof=1` is the sample standard deviation. `periods_per_year`
is inferred from the dates when omitted (pass `dates=` with a vector).
"""
function annualized_volatility end
@_per_asset annualized_volatility "annualized_volatility" _annualized_volatility

function _vol_of_vol(p::Panel; window::Integer, periods_per_year = nothing, ddof::Integer = 1,
                     normalized::Bool = true)
    ppy = _ppy(periods_per_year, p.dates)
    return _per_column(p) do c
        sigma = _roll(w -> _win_std(w, ddof), collect(c), window) .* sqrt(ppy)
        sd = _nanstd(sigma, ddof)
        normalized || return sd
        m = _nanmean(sigma)
        (isnan(m) || m == 0) ? NaN : sd / m
    end
end

"""
    vol_of_vol(returns; window, periods_per_year=nothing, ddof=1, normalized=true)

Volatility of volatility: the dispersion of the rolling volatility series.

    VolOfVol Ratio = std(sigma_t) / mean(sigma_t)   if normalized=true (default)
    VolOfVol       = std(sigma_t)                   if normalized=false

`sigma_t` is the annualized rolling volatility from [`rolling_volatility`](@ref).
The normalized form is the coefficient of variation of rolling volatility:
unitless, so strategies with different absolute risk compare. `ddof` applies to
both the rolling and the outer standard deviation. Missing when the rolling
series is too short, or (normalized) when its mean is zero.
"""
function vol_of_vol end
@_per_asset vol_of_vol "vol_of_vol" _vol_of_vol

"""Second moment on one side of `mar`; the denominator is the count of finite returns minus `ddof`."""
function _semi_variance(c, mar, ddof, side::Symbol)
    valid = count(!isnan, c)
    s = 0.0
    for x in c
        isnan(x) && continue
        d = x - mar
        d = side === :down ? min(d, 0.0) : max(d, 0.0)
        s += d * d
    end
    return valid > ddof ? s / (valid - ddof) : NaN
end

_downside_variance(p::Panel; mar::Real = 0.0, ddof::Integer = 0) =
    _per_column(c -> _semi_variance(c, mar, ddof, :down), p)
_upside_variance(p::Panel; mar::Real = 0.0, ddof::Integer = 0) =
    _per_column(c -> _semi_variance(c, mar, ddof, :up), p)

"""
    downside_variance(returns; mar=0.0, ddof=0)

Downside variance: the mean squared shortfall below the minimum acceptable
return `mar`. The denominator is the count of finite observations (not only
the downside periods) minus `ddof`, the Sortino convention. Missing when
there are `ddof` or fewer observations.
"""
function downside_variance end
@_per_asset downside_variance "downside_variance" _downside_variance

"""
    upside_variance(returns; mar=0.0, ddof=0)

Upside variance: the mirror of [`downside_variance`](@ref), counting only
returns above `mar`, with the same denominator.
"""
function upside_variance end
@_per_asset upside_variance "upside_variance" _upside_variance

function _annualized_downside_deviation(p::Panel; mar::Real = 0.0, ddof::Integer = 0, periods_per_year = nothing)
    ppy = _ppy(periods_per_year, p.dates)
    return sqrt.(_downside_variance(p; mar, ddof) .* ppy)
end

function _annualized_upside_deviation(p::Panel; mar::Real = 0.0, ddof::Integer = 0, periods_per_year = nothing)
    ppy = _ppy(periods_per_year, p.dates)
    return sqrt.(_upside_variance(p; mar, ddof) .* ppy)
end

"""
    annualized_downside_deviation(returns; mar=0.0, ddof=0, periods_per_year=nothing)

Annualized downside deviation: `sqrt(downside_variance * periods_per_year)`.
"""
function annualized_downside_deviation end
@_per_asset annualized_downside_deviation "annualized_downside_deviation" _annualized_downside_deviation

"""
    annualized_upside_deviation(returns; mar=0.0, ddof=0, periods_per_year=nothing)

Annualized upside deviation: `sqrt(upside_variance * periods_per_year)`, the
mirror of [`annualized_downside_deviation`](@ref).
"""
function annualized_upside_deviation end
@_per_asset annualized_upside_deviation "annualized_upside_deviation" _annualized_upside_deviation

function _variance_ratio(p::Panel; mar::Real = 0.0, ddof::Integer = 1)
    down = _downside_variance(p; mar, ddof)
    total = _per_column(c -> _nanvar(c, ddof), p)
    return [(isnan(t) || t == 0) ? NaN : d / t for (d, t) in zip(down, total)]
end

"""
    variance_ratio(returns; mar=0.0, ddof=1)

Downside variance over total variance: the share of return dispersion that
comes from moves below `mar`. Both use the same `ddof`. With `mar` equal to
the mean the ratio lies in [0, 1]; with `mar=0` it can exceed 1 when the mean
is negative enough. Missing when the total variance is zero or undefined.
"""
function variance_ratio end
@_per_asset variance_ratio "variance_ratio" _variance_ratio

function _deviation_ratio(p::Panel; mar::Real = 0.0, ddof::Integer = 0)
    up = _upside_variance(p; mar, ddof)
    dn = _downside_variance(p; mar, ddof)
    return [(isnan(d) || !(d > 0)) ? NaN : sqrt(u / d) for (u, d) in zip(up, dn)]
end

"""
    deviation_ratio(returns; mar=0.0, ddof=0)

Upside over downside deviation (UD/DD): `sqrt(upside_variance / downside_variance)`
relative to `mar`. Above 1, the upside dispersion exceeds the downside: a
positively skewed risk profile. Missing when the downside variance is zero.
"""
function deviation_ratio end
@_per_asset deviation_ratio "deviation_ratio" _deviation_ratio
