# How fast a factor, and the quantile books built from it, change.
#
# Lags are applied on the original rows, so a missing date stays a gap instead
# of closing up.

function _factor_autocorrelation(F::AbstractMatrix{Float64}, lag::Int)
    lagged = _shift_rows(F, lag, NaN)
    return map(axes(F, 2)) do j
        count(!isnan, view(F, :, j)) > lag + 1 || return NaN
        rho = _pearson(view(F, :, j), view(lagged, :, j))
        isinf(rho) ? NaN : rho
    end
end

"""
    factor_autocorrelation(factor, lag=1) -> DataFrame

Autocorrelation through time of each asset's raw factor value: the Pearson
correlation of each column with itself `lag` rows earlier, over the dates where
both are present.

# Returns
One row per asset, columns `"asset"` and `"factor_autocorrelation"`. Missing
for an asset with `lag + 1` or fewer values, or whose values do not vary over
the overlap.
"""
function factor_autocorrelation(factor::AbstractDataFrame, lag = 1)
    p = _panel(factor; name = "factor")
    k = _check_positive_int(lag, "lag")
    return _asset_table(p.assets, "factor_autocorrelation" => _factor_autocorrelation(p.values, k))
end

"""
    factor_autocorrelation_decay(factor, max_lag=12) -> DataFrame

Mean across assets of [`factor_autocorrelation`](@ref) at lags 1 .. `max_lag`,
skipping assets where it is missing.

# Returns
Columns `"Lag"` and `"factor_autocorrelation_decay"`, one row per lag.
"""
function factor_autocorrelation_decay(factor::AbstractDataFrame, max_lag = 12)
    kmax = _check_positive_int(max_lag, "max_lag")
    p = _panel(factor; name = "factor")
    means = [_nanmean(_factor_autocorrelation(p.values, lag)) for lag in 1:kmax]
    return DataFrame("Lag" => collect(1:kmax), "factor_autocorrelation_decay" => _outvec(means))
end

"""
    factor_rank_autocorrelation(factor, lag=1) -> DataFrame

Cross-sectional rank correlation of the factor with itself `lag` rows earlier.

The usual proxy for a factor's turnover: near 1 the ranking barely changes and
a portfolio built on it trades little.

# Returns
The date column and `"Rank Autocorrelation"` (Spearman), one row per date.
Missing on the first `lag` dates and on a date with fewer than two assets
ranked on both.
"""
function factor_rank_autocorrelation(factor::AbstractDataFrame, lag = 1)
    p = _panel(factor; name = "factor")
    k = _check_positive_int(lag, "lag")
    FT = permutedims(p.values)  # each date one contiguous column
    rho = [i > k ? _spearman(view(FT, :, i), view(FT, :, i - k)) : NaN for i in axes(FT, 2)]
    return _timeframe(p, ["Rank Autocorrelation"], reshape(rho, :, 1))
end

"""Turnover of one label on the rows with any label: `(rows, turnover)`."""
function _single_quantile_turnover(L::AbstractMatrix{Float64}, quantile)
    rows = _filled_rows(L)
    turnover = fill(NaN, length(rows))
    for (t, i) in enumerate(rows)
        t == 1 && continue  # the first date has no prior book
        prev = rows[t - 1]
        size = 0
        entered = 0
        for j in axes(L, 2)
            # A missing label is not a holding.
            held = L[i, j] == quantile
            held || continue
            size += 1
            L[prev, j] == quantile || (entered += 1)
        end
        # An empty quantile has no share of names to replace: undefined, not 0.
        turnover[t] = size > 0 ? entered / size : NaN
    end
    return rows, turnover
end

"""
    quantile_turnover(quantiles, quantile=nothing) -> DataFrame

Turnover of quantile membership from each date to the next.

Turnover is the share of the names in a quantile that were not in it on the
previous date: `|new names| / |names now|`, the usual one-sided measure (as in
alphalens). A full replacement is 1. For a quantile that keeps its size, names
that leave equal names that enter, so this is also the share of the book sold.
Multiply the mean by periods per year for an annual figure. The first date is
missing, as is a date when nobody is in the quantile.

# Returns
For one `quantile`, the date column and `"Q<quantile>"` on the dates with any
label. For `nothing` (default), the date column and `"Q1"`, `"Q2"`, ... for
every quantile present in `quantiles`, on the dates on which any of them has a
value.
"""
function quantile_turnover(quantiles::AbstractDataFrame, quantile = nothing)
    p = _panel(quantiles; name = "quantiles")
    L = p.values
    if quantile !== nothing
        rows, turnover = _single_quantile_turnover(L, quantile)
        df = DataFrame()
        p.dates === nothing || (df[!, p.datename] = p.dates[rows])
        df[!, _qname(quantile)] = _outvec(turnover)
        return df
    end
    labels = _labels(L)
    rows = _filled_rows(L)
    M = isempty(labels) ? zeros(length(rows), 0) : reduce(hcat, [_single_quantile_turnover(L, q)[2] for q in labels])
    keep = [t for t in eachindex(rows) if any(!isnan, view(M, t, :))]
    df = DataFrame()
    p.dates === nothing || (df[!, p.datename] = p.dates[rows[keep]])
    for (c, q) in enumerate(labels)
        df[!, _qname(q)] = _outvec(view(M, keep, c))
    end
    return df
end
