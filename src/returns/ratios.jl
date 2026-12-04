# Risk-adjusted return ratios on a strategy's own returns: Sharpe, Sortino,
# Calmar, Martin, STARR, Rachev, Omega and the tail ratio. Ratios against a
# benchmark are in benchmark.jl.

function _sharpe_ratio(p::Panel; rfr::Real = 0.0, periods_per_year = nothing, annualize::Bool = true)
    ratios = _per_column(p) do c
        excess = c .- rfr
        sd = _nanstd(excess, 1)
        (!isnan(sd) && _isclose0(sd, 1e-12)) ? NaN : _nanmean(excess) / sd
    end
    annualize || return ratios
    return ratios .* sqrt(_ppy(periods_per_year, p.dates))
end

"""
    sharpe_ratio(returns; rfr=0.0, periods_per_year=nothing, annualize=true)

Sharpe ratio: mean excess return over its standard deviation, scaled by
`sqrt(periods_per_year)` when `annualize`. `rfr` is a per-period rate. Missing
for a series with no volatility.
"""
function sharpe_ratio end
@_per_asset sharpe_ratio "sharpe_ratio" _sharpe_ratio

function _sortino_ratio(p::Panel; mar::Real = 0.0, periods_per_year = nothing, ddof::Integer = 0,
                        annualize::Bool = true)
    down_dev = sqrt.(_downside_variance(p; mar, ddof))
    ratios = [(dd == 0 ? NaN : (_nanmean(view(p.values, :, j)) - mar) / dd) for (j, dd) in enumerate(down_dev)]
    annualize || return ratios
    return ratios .* sqrt(_ppy(periods_per_year, p.dates))
end

"""
    sortino_ratio(returns; mar=0.0, periods_per_year=nothing, ddof=0, annualize=true)

Sortino ratio: mean excess return over `mar` per unit of downside deviation
(see [`downside_variance`](@ref)), scaled by `sqrt(periods_per_year)` when
`annualize`. Missing when the downside deviation is zero.
"""
function sortino_ratio end
@_per_asset sortino_ratio "sortino_ratio" _sortino_ratio

function _calmar_ratio(p::Panel; periods_per_year = nothing, annualize = :periods, start = nothing)
    ann = _since_inception(p, periods_per_year, annualize, start)
    mdd = abs.(_max_drawdown(p))
    return [m == 0 ? NaN : a / m for (a, m) in zip(ann, mdd)]
end

"""
    calmar_ratio(returns; periods_per_year=nothing, annualize=:periods, start=nothing)

Calmar ratio: the compounded annual return of the sample
([`annualized_return_since_inception`](@ref)) over the absolute maximum drawdown.
Missing for a series that was never underwater.
"""
function calmar_ratio end
@_per_asset calmar_ratio "calmar_ratio" _calmar_ratio

function _martin_ratio(p::Panel; rfr::Real = 0.0, periods_per_year = nothing, annualize = :periods,
                       start = nothing)
    if annualize isa Union{Symbol, AbstractString} && _symbol(annualize) === :calendar
        ann = _since_inception(p, nothing, :calendar, start)
        rf = Panel(p.datename, p.dates, p.assets, p.values .* 0 .+ rfr)
        ann_rfr = _since_inception(rf, nothing, :calendar, start)
    else
        _check_annualize(annualize, start)
        ppy = _ppy(periods_per_year, p.dates)
        ann = _since_inception(p, ppy, :periods, nothing)
        ann_rfr = fill((1 + rfr)^ppy - 1, size(p, 2))
    end
    ui = _ulcer_index(p)
    return [(!isnan(u) && _isclose0(u, 1e-12)) ? NaN : (a - r) / u for (a, r, u) in zip(ann, ann_rfr, ui)]
end

"""
    martin_ratio(returns; rfr=0.0, periods_per_year=nothing, annualize=:periods, start=nothing)

Martin ratio (Ulcer Performance Index): annualized excess return over the
[`ulcer_index`](@ref). The strategy return is the compounded sample return, as
in [`calmar_ratio`](@ref); a constant per-period `rfr` compounds to
`(1 + rfr)^periods_per_year - 1`. With `annualize=:calendar` both are
annualized over elapsed time, `rfr` over the same returns and days as each
column. Missing when the Ulcer Index is zero.
"""
function martin_ratio end
@_per_asset martin_ratio "martin_ratio" _martin_ratio

function _starr(p::Panel; rfr::Real = 0.0, alpha::Real = 0.95, annualize::Bool = true, periods_per_year = nothing)
    es = abs.(_cvar(p; alpha))
    es = [(!isnan(e) && _isclose0(e, 1e-12)) ? NaN : e for e in es]
    if !annualize
        return [_nanmean(view(p.values, :, j) .- rfr) / es[j] for j in 1:size(p, 2)]
    end
    ppy = _ppy(periods_per_year, p.dates)
    ann = _since_inception(p, ppy, :periods, nothing)
    ann_rfr = (1 + rfr)^ppy - 1
    return (ann .- ann_rfr) ./ (es .* sqrt(ppy))
end

"""
    starr(returns; rfr=0.0, alpha=0.95, annualize=true, periods_per_year=nothing)

STARR (Stable Tail-Adjusted Return Ratio): excess return per unit of tail
risk, with the absolute [`cvar`](@ref) in place of the standard deviation.

    STARR      = mean(r - rfr) / |CVaR_α|                       (annualize=false)
    STARR_ann  = (R_ann - R_f_ann) / (|CVaR_α| * sqrt(P))       (annualize=true)

The annualized numerator is the compounded annual return less the compounded
`rfr`; scaling CVaR by `sqrt(P)` is exact only for i.i.d. Gaussian returns.
Missing where CVaR is zero or undefined.
"""
function starr end
@_per_asset starr "starr" _starr

function _rachev_ratio(p::Panel; alpha::Real = 0.95)
    neg = Panel(p.datename, p.dates, p.assets, -p.values)
    upper = .-_cvar(neg; alpha)
    lower = .-_cvar(p; alpha)
    return [(!isnan(l) && _isclose0(l, 1e-12)) ? NaN : u / l for (u, l) in zip(upper, lower)]
end

"""
    rachev_ratio(returns; alpha=0.95)

Rachev ratio: expected gain in the best `1 - α` of periods over the absolute
expected loss in the worst `1 - α`, `CVaR_α(gains) / |CVaR_α(losses)|`. Above
1, the average upper-tail win beats the average lower-tail loss. Missing when
either tail is empty or the loss tail is zero.
"""
function rachev_ratio end
@_per_asset rachev_ratio "rachev_ratio" _rachev_ratio

function _tail_ratio(p::Panel; upper::Real = 0.9, lower::Real = 0.1)
    return _per_column(p) do c
        r = sort(_finite(c))
        isempty(r) && return NaN
        q_up = _pd_quantile(r, upper)
        q_lo = _pd_quantile(r, lower)
        up = filter(>(q_up), r)
        lo = filter(<(q_lo), r)
        (isempty(up) || isempty(lo)) && return NaN
        avg_lo = abs(sum(lo) / length(lo))
        avg_lo == 0 ? NaN : (sum(up) / length(up)) / avg_lo
    end
end

"""
    tail_ratio(returns; upper=0.9, lower=0.1)

Tail gain/loss ratio: the mean return above the `upper` quantile over the
absolute mean return below the `lower` quantile. Above 1, the winning tail is
larger than the losing tail. Missing when either tail is empty or the
lower-tail mean is zero.
"""
function tail_ratio end
@_per_asset tail_ratio "tail_ratio" _tail_ratio

function _omega_one(c, m)
    gains = 0.0
    losses = 0.0
    n = 0
    for i in eachindex(c)
        e = c[i] - m[i]
        isnan(e) && continue
        n += 1
        e > 0 && (gains += e)
        e < 0 && (losses += e)
    end
    n == 0 && return NaN
    losses = abs(losses)
    return losses == 0 ? NaN : gains / losses
end

"""
    omega_ratio(returns; mar=0.0)

Omega ratio: the sum of excess gains over `mar` divided by the sum of excess
losses. `mar` is a per-period threshold, or a benchmark (a vector lined up with
the rows, or a table matched by date) for a relative Omega. Missing when there
are no losses.
"""
function omega_ratio(returns::AbstractDataFrame; mar = 0.0)
    p = _panel(returns)
    m = mar isa Real ? _mar_vector(mar, _rows(p)) : _bench(mar, p; name = "mar")
    return _asset_table(p.assets, "omega_ratio" => _per_column(c -> _omega_one(c, m), p))
end
function omega_ratio(returns::AbstractVector; mar = 0.0)
    m = mar isa Real ? _mar_vector(mar, length(returns)) : _bench(mar, returns; name = "mar")
    return _out(_omega_one(_tofloat(returns), m))
end
