# Information coefficient: how well a factor ranks the returns that follow it.
#
# Every function here takes the factor as known at date t and the asset returns
# as earned in each period, on the same dates. A factor value at t is scored
# against the compounded return over the next `periods` rows, t+1 .. t+periods
# (see `forward_returns`), so neither input needs shifting.

const _METHODS = (:spearman, :pearson, :kendall)

function _method(method)
    m = method isa Union{Symbol, AbstractString} ? _symbol(method) : method
    m in _METHODS || throw(ArgumentError("method must be one of $(_METHODS), got $(repr(method))"))
    return m
end

function _factor_inputs(factor::AbstractDataFrame, returns::AbstractDataFrame, method)
    f = _panel(factor; name = "factor")
    r = _panel(returns)
    # Forward returns are built from the rows of `returns`; a factor on other
    # dates would be scored against the wrong horizon.
    _check_same_shape(f, r, "factor", "returns")
    return f, r, _method(method)
end

"""
Pearson correlation of `x` and `y` (the same missing cells): NaN with fewer than
two values or a constant side. Tests for a constant on the values, since
rounding can leave a constant row with tiny deviations that correlate perfectly.
"""
function _pearson_flat(x, y)
    n = 0
    sx = 0.0
    sy = 0.0
    xmin = Inf; xmax = -Inf; ymin = Inf; ymax = -Inf
    for i in eachindex(x, y)
        isnan(x[i]) && continue
        n += 1
        sx += x[i]; sy += y[i]
        xmin = min(xmin, x[i]); xmax = max(xmax, x[i])
        ymin = min(ymin, y[i]); ymax = max(ymax, y[i])
    end
    n < 2 && return NaN
    (xmin == xmax || ymin == ymax) && return NaN
    mx = sx / n
    my = sy / n
    num = 0.0; vx = 0.0; vy = 0.0
    for i in eachindex(x, y)
        isnan(x[i]) && continue
        dx = x[i] - mx
        dy = y[i] - my
        num += dx * dy
        vx += dx * dx
        vy += dy * dy
    end
    den = sqrt(vx * vy)
    den > 0 || return NaN
    return clamp(num / den, -1.0, 1.0)
end

"""
Values made comparable only within their group: Spearman, the rank within the
group, centred and divided by the group's size; Pearson, the value minus its
group's mean. `slices` holds each group's positions (see `_group_slices`); a
group with a single value is left out (NaN).
"""
function _within_groups(values::AbstractVector{Float64}, slices, method::Symbol)
    out = fill(NaN, length(values))
    for idx in slices
        size = length(idx)
        size > 1 || continue
        vals = values[idx]
        if method === :spearman
            out[idx] .= (tiedrank(vals) .- (size + 1) / 2) ./ size
        else
            out[idx] .= vals .- sum(vals) / size
        end
    end
    return out
end

"""Cross-sectional correlation on each row, over the assets with both values (and a group)."""
function _cross_sectional_ic(F::AbstractMatrix{Float64}, FWD::AbstractMatrix{Float64}, method::Symbol,
                             codes::Union{Nothing, AbstractMatrix{Int}})
    n = size(F, 1)
    codes === nothing || method !== :kendall ||
        throw(ArgumentError("groups works with the spearman and pearson methods"))
    # Transposed, each date is one contiguous column.
    FT, RT = permutedims(F), permutedims(FWD)
    if codes === nothing
        return [_correlation(view(FT, :, i), view(RT, :, i), method) for i in 1:n]
    end
    CT = permutedims(codes)
    ic = fill(NaN, n)
    x = Vector{Float64}(undef, size(FT, 1))
    y = similar(x)
    for i in 1:n
        f, r, c = view(FT, :, i), view(RT, :, i), view(CT, :, i)
        for j in eachindex(f, r, c)
            both = !isnan(f[j]) && !isnan(r[j]) && c[j] > 0
            x[j] = both ? f[j] : NaN
            y[j] = both ? r[j] : NaN
        end
        # x and y have values on the same cells, so they share the groups' slices.
        slices = _group_slices(c, j -> !isnan(x[j]))
        ic[i] = _pearson_flat(_within_groups(x, slices, method), _within_groups(y, slices, method))
    end
    return ic
end

function _ic_series(f::Panel, r::Panel, periods::Int, method::Symbol, codes)
    return _cross_sectional_ic(f.values, _forward(r.values, periods), method, codes)
end

"""
    information_coefficient(factor, returns, periods=1; method=:spearman, groups=nothing) -> DataFrame

Cross-sectional correlation of the factor with the returns that follow.

At each date t, the correlation across assets between the factor at t and the
forward return over t+1 .. t+periods, over the assets that have both. Spearman
(the default) is the usual rank IC.

With `groups` (e.g. sectors), assets are compared only with others in their
group on the same date, so a factor gets no credit for picking the better
group. Both the factor and the forward return are ranked within each group,
centred and scaled by the group's size (`:spearman`), or demeaned within each
group (`:pearson`), before the correlation is taken across all assets. The
result is close to the average of the within-group ICs, weighted by group size.

# Arguments
- `factor`: factor values known at each date, dates × assets.
- `returns`: periodic returns with the same dates and columns.
- `periods`: forward horizon in rows.
- `method`: `:spearman`, `:pearson` or `:kendall`.
- `groups`: group labels, as a `Dict` of labels by asset name or, for labels
  that change through time, a DataFrame like `factor`. Assets without a group,
  and groups with a single asset on a date, are left out. Not available with
  `:kendall`.

# Returns
The date column and `"IC"`, one row per date. Missing on a date with fewer than
two assets that have both values (which includes the last `periods` dates),
and on a date when either side is constant.
"""
function information_coefficient(factor::AbstractDataFrame, returns::AbstractDataFrame, periods = 1;
                                 method = :spearman, groups = nothing)
    f, r, m = _factor_inputs(factor, returns, method)
    k = _check_positive_int(periods, "periods")
    codes = _group_codes(groups, f)
    return _timeframe(f, ["IC"], reshape(_ic_series(f, r, k, m, codes), :, 1))
end

"""
    time_series_ic(factor, returns, periods=1; method=:spearman) -> DataFrame

Correlation through time of each asset's factor with its forward return.

A per-asset diagnostic rather than a test of the factor. For `periods > 1`
consecutive forward returns overlap.

# Returns
One row per asset, columns `"asset"` and `"IC"`. Missing for an asset with
fewer than two dates that have both values.
"""
function time_series_ic(factor::AbstractDataFrame, returns::AbstractDataFrame, periods = 1; method = :spearman)
    f, r, m = _factor_inputs(factor, returns, method)
    k = _check_positive_int(periods, "periods")
    fwd = _forward(r.values, k)
    ic = [_correlation(view(f.values, :, j), view(fwd, :, j), m) for j in 1:size(f, 2)]
    return _asset_table(f.assets, "IC" => ic)
end

"""
t-test of mean IC = 0 for ICs whose forward returns span `overlap` periods.

`x` has one entry per date, NaN where there is no IC. ICs up to `overlap - 1`
dates apart share periods of returns, so their autocovariances run to lag
`overlap - 1` and stop there. Lags count dates, not ICs: a date without an IC
is a gap, so it does not make two ICs look closer than they are; a pair with a
missing side adds nothing.

The long-run variance adds those autocovariances in full (Hansen-Hodrick): for
ICs of independent periods it estimates the true variance, which Newey-West's
declining weights understate (by about a third at 26 periods). Sampling noise
can make that sum zero or negative; Newey-West over the same lags, which cannot
be negative, is used then.

With `overlap=1` both are the ordinary one-sample t-test on the ICs there are:
the variance uses the `n - 1` divisor, and the test has `n - 1` degrees of
freedom.
"""
function _overlap_t_pvalue(x::AbstractVector{Float64}, overlap::Integer, alternative::Symbol)
    valid = .!isnan.(x)
    n = count(valid)
    dates = length(x)
    m = sum(x[valid]) / n
    e = [v ? xi - m : 0.0 for (xi, v) in zip(x, valid)]
    gamma0 = sum(abs2, e)
    lags = 1:min(overlap - 1, dates - 1)
    autocov = [sum(e[i + k] * e[i] for i in 1:(dates - k)) for k in lags]
    long_run = (gamma0 + 2 * sum(autocov; init = 0.0)) / (n - 1)
    if long_run <= 0
        long_run = (gamma0 + 2 * sum((1 - k / overlap) * g for (k, g) in zip(lags, autocov); init = 0.0)) / (n - 1)
    end
    long_run <= 0 && return NaN
    return _t_pvalue(m / sqrt(long_run / n), n - 1, alternative)
end

"""Which of the increasing `positions` to keep so that each is at least `gap` after the last kept."""
function _spaced(positions::AbstractVector{<:Integer}, gap::Integer)
    keep = Int[]
    last = typemin(Int) ÷ 2
    for (i, position) in enumerate(positions)
        if position - last >= gap
            push!(keep, i)
            last = position
        end
    end
    return keep
end

const _IC_COLUMNS = ["Mean", "Std", "ICIR", "Skew", "Kurtosis", "T P-Value", "Wilcoxon P-Value",
                     "IC > 0", "Sign P-Value", "Observations"]

"""
Summary statistics and significance tests for one series of ICs.

`ic_by_date` has one entry per date, NaN where there is no IC, so that
distances between ICs are counted in dates. `overlap` is the number of periods
each IC's forward return spans: ICs fewer than `overlap` dates apart share
returns, so the t-test uses autocovariances up to lag `overlap - 1`
(`_overlap_t_pvalue`), and the rank tests use ICs at least `overlap` dates
apart, taken in order from the first, which share none.
"""
function _ic_stats(ic_by_date::AbstractVector{Float64}, alternative::Symbol, overlap::Integer = 1)
    positions = findall(!isnan, ic_by_date)
    ic = ic_by_date[positions]
    n = length(ic)
    m = n > 0 ? sum(ic) / n : NaN
    sd = n > 1 ? _nanstd(ic, 1) : NaN
    spread = n > 1 && !_isclose0(sd, 1e-12)
    sample = ic[_spaced(positions, overlap)]
    positive = count(>(0), sample)

    if n < 2
        t_pval = wilcoxon_pval = NaN
    elseif !spread
        # A constant IC has an infinite t-statistic.
        rejects = (alternative === :greater && m > 0) || (alternative === :less && m < 0) ||
                  (alternative === :two_sided && m != 0)
        t_pval = wilcoxon_pval = rejects ? 0.0 : 1.0
    else
        t_pval = _overlap_t_pvalue(ic_by_date, overlap, alternative)
        wilcoxon_pval = (length(sample) > 1 && any(!=(0), sample)) ? _wilcoxon_pvalue(sample, alternative) : NaN
    end

    return (m, sd, spread ? m / sd : NaN, spread ? _sp_skew(ic) : NaN, spread ? _sp_kurtosis(ic) : NaN,
            t_pval, wilcoxon_pval, n > 0 ? count(>(0), ic) / n : NaN,
            isempty(sample) ? NaN : _binom_pvalue(positive, length(sample), alternative), n)
end

function _ic_table(periods::AbstractVector{<:Integer}, rows)
    df = DataFrame("Periods" => collect(Int, periods))
    for (c, name) in enumerate(_IC_COLUMNS)
        vals = [row[c] for row in rows]
        df[!, name] = name == "Observations" ? collect(Int, vals) : _outvec(vals)
    end
    return df
end

"""
    ic_summary(factor, returns, periods=1; alternative=:two_sided, method=:spearman, groups=nothing) -> DataFrame

Mean, dispersion and significance of the information coefficient.

Columns:

- `"Periods"`: the horizon.
- `"Mean"`, `"Std"`: of the IC by date.
- `"ICIR"`: Mean / Std, the IC information ratio (per period, not annualized).
- `"Skew"`, `"Kurtosis"`: of the IC by date (excess kurtosis).
- `"T P-Value"`: t-test of mean IC against 0.
- `"Wilcoxon P-Value"`: signed-rank test of the IC against 0.
- `"IC > 0"`: share of dates with a positive IC.
- `"Sign P-Value"`: binomial test of the share of positive ICs against 1/2.
- `"Observations"`: dates with an IC.

For `periods > 1` the forward returns of consecutive dates overlap by
`periods - 1` rows, so neighbouring ICs are correlated and ordinary tests
overstate significance. The t-test then uses a Hansen-Hodrick variance, which
adds the ICs' autocovariances up to lag `periods - 1` in full (Newey-West over
the same lags when that sum is not positive), and the Wilcoxon and sign tests
use ICs at least `periods` dates apart, taken in order from the first, which
share no returns. Distances count dates, so a date without an IC leaves a gap
rather than bringing its neighbours closer. The descriptive columns use every
IC. For `periods=1` all three are the ordinary tests.

`alternative` is the alternative hypothesis of the tests: `:two_sided` (the
default), `:greater` (IC > 0, for a factor whose sign was fixed before looking
at the data) or `:less`. `method` and `groups` are as in
[`information_coefficient`](@ref).

# Returns
One row.

# Throws
- `ArgumentError`: no date has an IC.
"""
function ic_summary(factor::AbstractDataFrame, returns::AbstractDataFrame, periods = 1;
                    alternative = :two_sided, method = :spearman, groups = nothing)
    alt = _alternative(alternative)
    f, r, m = _factor_inputs(factor, returns, method)
    k = _check_positive_int(periods, "periods")
    ic = _ic_series(f, r, k, m, _group_codes(groups, f))
    all(isnan, ic) && throw(ArgumentError(
        "No date has an IC: each needs two assets with a factor and a forward return"))
    return _ic_table([k], [_ic_stats(ic, alt, k)])
end

"""
    ic_decay(factor, returns, max_periods=24; step=1, alternative=:two_sided, method=:spearman,
             cumulative=true, groups=nothing) -> DataFrame

IC statistics at each horizon from 1 to `max_periods`.

Two ways to read "horizon k":

- `cumulative=true` (default): the factor against the compounded return over
  the next k periods, i.e. [`ic_summary`](@ref) with `periods=k`. A factor
  whose signal persists shows a mean IC that grows with k simply because more
  periods of the same edge add up.
- `cumulative=false`: the factor against the single return k periods ahead
  (at t+k only). This is the factor's marginal information about period k, and
  shows directly when the signal has faded: the lag at which its mean IC
  reaches 0 is how long a position stays useful.

Groups that change through time are taken on the factor's date.

# Returns
The [`ic_summary`](@ref) columns, one row per horizon (`"Periods"`). A horizon
with no IC has missing statistics and 0 observations. Cumulative rows use the
overlap-robust tests of `ic_summary`; single-period returns do not overlap, so
marginal rows use the ordinary tests.
"""
function ic_decay(factor::AbstractDataFrame, returns::AbstractDataFrame, max_periods = 24; step = 1,
                  alternative = :two_sided, method = :spearman, cumulative::Bool = true, groups = nothing)
    f, r, m = _factor_inputs(factor, returns, method)
    kmax = _check_positive_int(max_periods, "max_periods")
    s = _check_positive_int(step, "step")
    alt = _alternative(alternative)
    codes = _group_codes(groups, f)
    horizons = 1:s:kmax
    rows = map(horizons) do k
        if cumulative
            return _ic_stats(_ic_series(f, r, k, m, codes), alt, k)
        end
        # The factor at t, moved to t+k-1, meets the one-period return at t+k;
        # its groups move with it.
        lagged = codes === nothing ? nothing : _shift_rows(codes, k - 1, 0)
        ic = _cross_sectional_ic(_shift_rows(f.values, k - 1, NaN), _forward(r.values, 1), m, lagged)
        return _ic_stats(ic, alt)
    end
    return _ic_table(collect(horizons), rows)
end
