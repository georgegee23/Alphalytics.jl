# Quantile buckets and the returns each bucket earns.
#
# Quantile labels formed at date t earn the returns after t: `quantile_returns`
# labels them on the date they are earned (a return series), while
# `quantile_forward_returns` labels them on the formation date (the counterpart
# of the IC).

"""
Quantile labels of the values `x[idx]`, written to `out[idx]` (a slice left
alone stays NaN).

The value of average rank r among m values (r = 1 .. m, half numbers for ties)
gets label max(1, ceil((r - 1) * n / (m - 1))). (r - 1) * n is exact and so is
the quotient whenever it is a whole number, so a value on a boundary lands in
the lower bucket, as in a right-closed `pandas.qcut` bin. A slice with fewer
than `n` values, or whose values are all equal, is left alone.
"""
function _rank_labels!(out::AbstractVector{Float64}, x::AbstractVector{Float64}, idx::AbstractVector{Int}, n::Int)
    m = length(idx)
    m >= n || return out
    vals = x[idx]
    lo, hi = extrema(vals)
    hi > lo || return out
    r = tiedrank(vals)
    for (k, j) in enumerate(idx)
        out[j] = max(ceil((r[k] - 1) * n / (m - 1)), 1.0)
    end
    return out
end

function _to_quantiles(F::AbstractMatrix{Float64}, n::Int, axis::Int, codes)
    if codes === nothing && axis == 0
        L = fill(NaN, size(F))
        for (x, out) in zip(eachcol(F), eachcol(L))
            _rank_labels!(out, x, findall(!isnan, x), n)
        end
        return L
    end
    # Transposed, each date is one contiguous column.
    FT = permutedims(F)
    LT = fill(NaN, size(FT))
    CT = codes === nothing ? nothing : permutedims(codes)
    for i in axes(FT, 2)
        x, out = view(FT, :, i), view(LT, :, i)
        if CT === nothing
            _rank_labels!(out, x, findall(!isnan, x), n)
        else
            for idx in _group_slices(view(CT, :, i), j -> !isnan(x[j]))
                _rank_labels!(out, x, idx, n)
            end
        end
    end
    return permutedims(LT)
end

function _label_frame(p::Panel, L::AbstractMatrix{Float64})
    df = DataFrame()
    p.dates === nothing || (df[!, p.datename] = p.dates)
    for (j, name) in enumerate(p.assets)
        df[!, name] = Union{Missing, Int}[isnan(x) ? missing : Int(x) for x in view(L, :, j)]
    end
    return df
end

"""
    to_quantiles(factor, n_quantiles; axis=1, groups=nothing) -> DataFrame

Bucket factor values into quantiles labelled 1 .. `n_quantiles`.

The default ranks each row across assets (a cross-section). Pass `axis=0` to
rank each asset through time instead.

Each slice of m values is cut by rank into `n_quantiles` buckets that differ in
size by at most one: the value at position p, from 0 for the lowest to m - 1,
gets label max(1, ceil(p * n_quantiles / (m - 1))). These are the buckets of
`pandas.qcut`, computed exactly (qcut's interpolated edges can put a value that
sits on a boundary in the bucket above). Tied values take the label of their
average position, so a tie never splits across buckets; with many ties some
buckets can be empty on a date, but a label always means the same slice of the
ranking. A slice with fewer than `n_quantiles` values, or whose values are all
equal, is missing.

With `groups` (e.g. sectors), each group is bucketed on its own on each date,
so every quantile holds a slice of every group and a portfolio built on it
takes no bet on the groups themselves.

# Arguments
- `factor`: factor values, dates × assets.
- `n_quantiles`: number of quantiles, a positive integer.
- `axis`: 1 (default) to rank each row, 0 to rank each column.
- `groups`: group labels, as a `Dict` of labels by asset name or, for labels
  that change through time, a DataFrame like `factor`. Requires `axis=1`. An
  asset without a group is missing, as are the assets of a group that is too
  small or constant on a date.

# Returns
Integer quantile labels (`missing` where none) with the shape of `factor`.

# Throws
- `ArgumentError`: a bad `n_quantiles` or `axis`, `groups` with `axis=0`, or
  no asset column.
"""
function to_quantiles(factor::AbstractDataFrame, n_quantiles; axis = 1, groups = nothing)
    p = _panel(factor; name = "factor")
    n = _check_positive_int(n_quantiles, "n_quantiles")
    axis in (0, 1) || throw(ArgumentError("axis must be 0 (columns) or 1 (rows)"))
    isempty(p.assets) && throw(ArgumentError("factor must contain at least one numeric column"))
    groups !== nothing && axis != 1 &&
        throw(ArgumentError("groups needs axis=1: quantiles within each group on each date"))
    return _label_frame(p, _to_quantiles(p.values, n, axis, _group_codes(groups, p)))
end

"""
    quantile_members(quantiles, quantile) -> DataFrame

`true` where an asset is in `quantile` on a date: a table of booleans with the
shape of `quantiles`. A missing label is `false`.
"""
function quantile_members(quantiles::AbstractDataFrame, quantile)
    p = _panel(quantiles; name = "quantiles")
    df = DataFrame()
    p.dates === nothing || (df[!, p.datename] = p.dates)
    for (j, name) in enumerate(p.assets)
        df[!, name] = [x == quantile for x in view(p.values, :, j)]
    end
    return df
end

"""
Mean of `V` per row and label of `L`: `(labels, rows, M)`, with a column of `M`
for each label that has a value and a row for each row that has one.
Equal-weighted, or weighted by `W` over the cells with a positive weight.
"""
function _mean_by_quantile(L::AbstractMatrix{Float64}, V::AbstractMatrix{Float64},
                           W::Union{Nothing, AbstractMatrix{Float64}} = nothing)
    use(i, j) = !isnan(L[i, j]) && !isnan(V[i, j]) && (W === nothing || (!isnan(W[i, j]) && W[i, j] > 0))
    # Columns outer, rows inner: down each contiguous column. Each cell of
    # `num` still adds its assets in column order.
    labels = sort!(unique(L[i, j] for j in axes(L, 2) for i in axes(L, 1) if use(i, j)))
    num = zeros(size(L, 1), length(labels))
    den = zeros(size(L, 1), length(labels))
    for j in axes(L, 2), i in axes(L, 1)
        use(i, j) || continue
        c = searchsortedfirst(labels, L[i, j])
        w = W === nothing ? 1.0 : W[i, j]
        num[i, c] += V[i, j] * w
        den[i, c] += w
    end
    rows = [i for i in axes(L, 1) if any(>(0), view(den, i, :))]
    M = [den[i, c] > 0 ? num[i, c] / den[i, c] : NaN for i in rows, c in eachindex(labels)]
    return labels, rows, M
end

function _quantile_frame(p::Panel, labels, rows, M)
    df = DataFrame()
    p.dates === nothing || (df[!, p.datename] = p.dates[rows])
    for (c, l) in enumerate(labels)
        df[!, _qname(l)] = _outvec(view(M, :, c))
    end
    return df
end

"""
    quantile_returns(quantiles, returns, weight_by=nothing) -> DataFrame

Return of each quantile, on the date it is earned.

The labels at t pick the assets whose returns at t+1 are averaged, so the
result is a return series per quantile, ready for the returns functions
([`performance_table`](@ref), ...). Each quantile is rebalanced every period;
[`portfolio_returns`](@ref) holds a book for longer and charges trading costs.

`weight_by` holds values to weight the members by, known at each date and
shaped like `returns` (e.g. market caps). `nothing` (default) weights members
equally. A member with a missing or zero weight is left out.

# Returns
The date column and `"Q1"`, `"Q2"`, ...; the dates on which any quantile has a
return.

# Throws
- `ArgumentError`: the inputs differ in dates or columns, a weight is
  negative, or a date between the first and last with returns has none.
"""
function quantile_returns(quantiles::AbstractDataFrame, returns::AbstractDataFrame, weight_by = nothing)
    q = _panel(quantiles; name = "quantiles")
    r = _panel(returns)
    _check_same_shape(q, r, "quantiles", "returns")
    _check_no_blank_rows(r)
    w = _weight_panel(weight_by, r, "returns")
    W = w === nothing ? nothing : _shift_rows(w.values, 1, NaN)
    labels, rows, M = _mean_by_quantile(_shift_rows(q.values, 1, NaN), r.values, W)
    return _quantile_frame(r, labels, rows, M)
end

"""
    quantile_forward_returns(quantiles, returns, periods=1) -> DataFrame

Equal-weighted forward return of each quantile, on its formation date.

At each date t, the mean over the assets labelled q at t of their compounded
return over t+1 .. t+periods (see [`forward_returns`](@ref)). An asset whose
forward window has a gap is left out of that date's mean.

# Returns
The date column and `"Q1"`, `"Q2"`, ...; the dates on which any quantile has a
value.
"""
function quantile_forward_returns(quantiles::AbstractDataFrame, returns::AbstractDataFrame, periods = 1)
    q = _panel(quantiles; name = "quantiles")
    r = _panel(returns)
    _check_same_shape(q, r, "quantiles", "returns")
    k = _check_positive_int(periods, "periods")
    labels, rows, M = _mean_by_quantile(q.values, _forward(r.values, k))
    return _quantile_frame(r, labels, rows, M)
end

"""
    quantile_forward_table(quantiles, returns, periods=1) -> DataFrame

Mean forward return of each quantile, and that mean over its dispersion.

Summarizes [`quantile_forward_returns`](@ref) across dates. `"Risk-Adjusted
Return"` is the mean divided by the standard deviation across dates, per
`periods` horizon and not annualized; missing when the deviation is 0. For
`periods > 1` the forward returns of consecutive dates overlap.

# Returns
One row per quantile label present in `quantiles` (column `"quantile"`:
`"Q1"`, ...), columns `"Return"` and `"Risk-Adjusted Return"`.
"""
function quantile_forward_table(quantiles::AbstractDataFrame, returns::AbstractDataFrame, periods = 1)
    q = _panel(quantiles; name = "quantiles")
    r = _panel(returns)
    _check_same_shape(q, r, "quantiles", "returns")
    k = _check_positive_int(periods, "periods")
    labels, _, M = _mean_by_quantile(q.values, _forward(r.values, k))
    col = Dict(l => c for (c, l) in enumerate(labels))
    all_labels = _labels(q.values)
    means = Float64[]
    ratios = Float64[]
    for l in all_labels
        c = get(col, l, 0)
        v = c == 0 ? Float64[] : M[:, c]
        m = _nanmean(v)
        sd = _nanstd(v, 1)
        push!(means, m)
        push!(ratios, sd > 0 ? m / sd : NaN)
    end
    return DataFrame("quantile" => _qname.(all_labels), "Return" => _outvec(means),
                     "Risk-Adjusted Return" => _outvec(ratios))
end
