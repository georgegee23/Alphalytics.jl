# The shape of the return distribution: tail risk, skew, and normality.

function _cvar_one(c, alpha)
    r = sort(_finite(c))
    isempty(r) && return NaN
    threshold = _pd_quantile(r, 1 - alpha)
    tail = filter(<=(threshold), r)
    return isempty(tail) ? NaN : sum(tail) / length(tail)
end

function _cvar(p::Panel; alpha::Real = 0.95)
    0 < alpha < 1 || throw(ArgumentError("alpha must be in (0, 1), got $alpha"))
    return _per_column(c -> _cvar_one(c, alpha), p)
end

"""
    cvar(returns; alpha=0.95)

Historical Conditional Value-at-Risk (Expected Shortfall):
`CVaR_α = E[r | r <= q_(1-α)]`, the mean return in the worst `1 - α` tail of
the empirical distribution. Losses come out negative (a CVaR of -0.04 means
the expected loss in the worst-tail scenario is 4%). Missing for an empty
series. The quantile uses linear interpolation.
"""
function cvar end
@_per_asset cvar "cvar" _cvar

function _ad_pvalue_one(c)
    r = _finite(c)
    n = length(r)
    n < 8 && return NaN
    y = sort(r)
    xbar = sum(r) / n
    s = sqrt(sum(abs2(x - xbar) for x in r) / (n - 1))
    w = (y .- xbar) ./ s
    N = Normal()
    lcdf = logcdf.(N, w)
    lsf = logccdf.(N, w)
    a2 = -n - sum((2i - 1.0) / n * (lcdf[i] + lsf[n - i + 1]) for i in 1:n)
    a2m = a2 * (1 + 0.75 / n + 2.25 / n^2)
    p = if a2m >= 0.6
        exp(1.2937 - 5.709 * a2m + 0.0186 * a2m^2)
    elseif a2m >= 0.34
        exp(0.9177 - 4.279 * a2m - 1.38 * a2m^2)
    elseif a2m >= 0.2
        1 - exp(-8.318 + 42.796 * a2m - 59.938 * a2m^2)
    else
        1 - exp(-13.436 + 101.14 * a2m - 223.73 * a2m^2)
    end
    return clamp(p, 0.0, 1.0)
end

_anderson_darling_pvalue(p::Panel) = _per_column(_ad_pvalue_one, p)

"""
    anderson_darling_pvalue(returns)

p-value of the Anderson-Darling test that the returns are normal (mean and
standard deviation estimated). Small values reject normality; the statistic
weights the tails, so it is sensitive to fat tails. The p-value comes from the
modified statistic through the D'Agostino & Stephens (1986) approximation.
Missing with fewer than 8 observations.
"""
function anderson_darling_pvalue end
@_per_asset anderson_darling_pvalue "anderson_darling_pvalue" _anderson_darling_pvalue

function _bowley_skewness(p::Panel; q::Real = 0.25)
    0 < q < 0.5 || throw(ArgumentError("q must be in (0, 0.5), got $q"))
    return _per_column(p) do c
        r = sort(_finite(c))
        length(r) < 3 && return NaN
        lo, med, hi = _pd_quantile(r, q), _pd_quantile(r, 0.5), _pd_quantile(r, 1 - q)
        iqr = hi - lo
        iqr <= 0 ? NaN : (hi + lo - 2 * med) / iqr
    end
end

"""
    bowley_skewness(returns; q=0.25)

Bowley (quartile) skewness: `(Q_{1-q} + Q_q - 2 median) / (Q_{1-q} - Q_q)`,
bounded in [-1, 1]. Negative is left-skewed. Pass a smaller `q` (e.g. 0.10)
for the Hinkley generalization, which weights the tails more. Missing when the
inter-quantile range is zero or there are fewer than 3 observations.
"""
function bowley_skewness end
@_per_asset bowley_skewness "bowley_skewness" _bowley_skewness

function _check_tail(tail)
    t = _symbol(tail)
    t in (:left, :right) || throw(ArgumentError("tail must be :left or :right, got $(repr(tail))"))
    return t
end

function _tail_count(p::Panel; tail = :left, quantile::Real = 0.05)
    t = _check_tail(tail)
    0 < quantile < 0.5 || throw(ArgumentError("quantile must be in (0, 0.5), got $quantile"))
    return [begin
                r = sort(_finite(view(p.values, :, j)))
                if isempty(r)
                    0
                elseif t === :left
                    count(<(_pd_quantile(r, quantile)), r)
                else
                    count(>(_pd_quantile(r, 1 - quantile)), r)
                end
            end for j in 1:size(p, 2)]
end

"""
    tail_count(returns; tail=:left, quantile=0.05)

Count of observations beyond an empirical tail quantile:
`#{r < Q(quantile)}` for `:left`, `#{r > Q(1 - quantile)}` for `:right`. The
strict inequality leaves out values on the cut-off, so ties at the cut-off can
lower the count. 0 for an empty series. Returns integers.
"""
function tail_count(returns::AbstractDataFrame; kwargs...)
    p = _panel(returns)
    return _asset_table(p.assets, "tail_count" => _tail_count(p; kwargs...))
end
tail_count(returns::AbstractVector; kwargs...) = _tail_count(_vecpanel(returns); kwargs...)[1]

function _tail_index(p::Panel; tail = :left, k::Union{Nothing, Integer} = nothing, frac::Real = 0.1)
    t = _check_tail(tail)
    0 < frac < 1 || throw(ArgumentError("frac must be in (0, 1), got $frac"))
    return _per_column(p) do c
        r = _finite(c)
        length(r) < 20 && return NaN
        vals = t === :left ? [-x for x in r if x < 0] : [x for x in r if x > 0]
        n_tail = length(vals)
        n_tail < 11 && return NaN
        x = sort(vals; rev = true)
        k_use = k === nothing ? max(10, trunc(Int, frac * n_tail)) : Int(k)
        k_use = min(k_use, n_tail - 1)
        k_use < 5 && return NaN
        threshold = x[k_use + 1]
        threshold <= 0 && return NaN
        xi = sum(log(x[i] / threshold) for i in 1:k_use) / k_use
        xi <= 0 ? NaN : 1.0 / xi
    end
end

"""
    tail_index(returns; tail=:left, k=nothing, frac=0.1)

Hill estimator of the tail index α of a power-law tail `P(|R| > x) ~ x^-α`:
smaller α is a heavier tail (equities sit around 3-5; below 3 the kurtosis is
infinite, below 2 the variance).

    ξ = (1/k) Σ_{i=1..k} ln(X_(i) / X_(k+1)),   α = 1 / ξ

over the `k` largest tail magnitudes (losses for `:left`, gains for `:right`).
`k` defaults to `max(10, floor(frac * n_tail))`. Missing with fewer than 20
observations, fewer than 11 in the tail, or a degenerate estimate.
"""
function tail_index end
@_per_asset tail_index "tail_index" _tail_index

function _tail_dispersion_ratio(p::Panel; upper::Real = 0.9, lower::Real = 0.1)
    return _per_column(p) do c
        r = sort(_finite(c))
        isempty(r) && return NaN
        q_up = _pd_quantile(r, upper)
        q_lo = _pd_quantile(r, lower)
        up = filter(>(q_up), r)
        lo = filter(<(q_lo), r)
        (length(up) < 2 || length(lo) < 2) && return NaN
        lo_std = _nanstd(lo, 1)
        lo_std == 0 ? NaN : _nanstd(up, 1) / lo_std
    end
end

"""
    tail_dispersion_ratio(returns; upper=0.9, lower=0.1)

Standard deviation of the returns above the `upper` quantile over that of the
returns below the `lower` quantile. Above 1, the upper tail is more spread out.
Compares tail spreads, where [`tail_ratio`](@ref) compares tail means. Missing
when either tail has fewer than 2 observations or the lower-tail deviation is 0.
"""
function tail_dispersion_ratio end
@_per_asset tail_dispersion_ratio "tail_dispersion_ratio" _tail_dispersion_ratio
