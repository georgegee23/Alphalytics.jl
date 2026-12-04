# Books built from quantile labels: weights, holding period and trading costs.
#
# A book formed at the close of date t, from the labels and weights known at t,
# earns the returns of t+1 onward, as in `quantile_returns`. Between rebalances
# its weights drift with its assets' returns, so turnover and costs count every
# trade needed to reach the new target from the drifted book, including the
# trades that restore equal (or target) weights, not only the names that change.

"""
Weights of the book holding the assets labelled `quantile`, assets × dates (one
contiguous column per date): equal, or `W` over the members with a weight, each
date scaled to sum to 1 (all 0 on a date without a member).
"""
function _quantile_weights_t(L::AbstractMatrix{Float64}, quantile, W::Union{Nothing, AbstractMatrix{Float64}})
    LT = permutedims(L)
    WT = W === nothing ? nothing : permutedims(W)
    raw = zeros(size(LT))
    for t in axes(LT, 2)
        for j in axes(LT, 1)
            @inbounds LT[j, t] == quantile || continue
            if WT === nothing
                @inbounds raw[j, t] = 1.0
            elseif @inbounds !isnan(WT[j, t])
                @inbounds raw[j, t] = WT[j, t]
            end
        end
        col = view(raw, :, t)
        total = sum(col)
        if total > 0
            col ./= total
        else
            col .= 0.0
        end
    end
    return raw
end

_quantile_weights(L::AbstractMatrix{Float64}, quantile, W) = permutedims(_quantile_weights_t(L, quantile, W))

"""
    quantile_weights(quantiles, quantile, weight_by=nothing) -> DataFrame

Target weights of the book that holds the assets labelled `quantile`.

`weight_by` holds values to weight the members by, known at each date and
shaped like `quantiles` (e.g. market caps). `nothing` (default) weights members
equally. A member with a missing or zero weight is not held.

# Returns
Weights shaped like `quantiles`, summing to 1 on each date with a member and 0
everywhere else.
"""
function quantile_weights(quantiles::AbstractDataFrame, quantile, weight_by = nothing)
    q = _panel(quantiles; name = "quantiles")
    w = _weight_panel(weight_by, q, "quantiles")
    weights = _quantile_weights(q.values, quantile, w === nothing ? nothing : w.values)
    df = DataFrame()
    q.dates === nothing || (df[!, q.datename] = q.dates)
    for (j, name) in enumerate(q.assets)
        df[!, name] = weights[:, j]
    end
    return df
end

_nan_to_num(x::Float64) = isnan(x) ? 0.0 : clamp(x, -floatmax(Float64), floatmax(Float64))

"""
Gross return and turnover of a drifting long-only book on each date (NaN where
it earned none). `target` (weights) and `R` (returns) are assets × dates, one
contiguous column per date.

The book is formed at `start`, the first date with a target from the base date
of the first return on (one row before the first row with any return), and is
rebalanced every `holding` rows after that on the dates with a target. It earns
a return on every date from `start + 1` to the last row with any return. When
none of its names has a return, or its value is wiped out, it holds cash (0%)
until the next rebalance buys the new book (turnover 0.5).
"""
function _portfolio(target::AbstractMatrix{Float64}, R::AbstractMatrix{Float64}, holding::Int)
    k, n = size(target)
    totals = [sum(view(target, :, t)) for t in 1:n]
    gross = fill(NaN, n)
    turnover = fill(NaN, n)
    has_return = [any(!isnan, view(R, :, t)) for t in 1:n]
    first_return = findfirst(has_return)
    first_return === nothing && return gross, turnover
    last_return = findlast(has_return)
    start = findfirst(t -> t >= first_return - 1 && totals[t] > 0, 1:n)
    start === nothing && return gross, turnover
    held = zeros(k)    # weights after the last trade, drifted to the latest close (all 0 = cash)
    work = zeros(k)
    formed = false
    traded = NaN       # one-sided turnover of the trade that formed `held`
    for t in start:last_return
        if formed
            r = view(R, :, t)
            @inbounds for j in 1:k
                work[j] = isnan(r[j]) ? 0.0 : held[j]
            end
            size = sum(work)
            if size > 0
                @inbounds for j in 1:k
                    work[j] = work[j] / size * (1 + max(_nan_to_num(r[j]), -1.0))
                end
                value = sum(work)
                gross[t] = value - 1
                if value > 0
                    held .= work ./ value
                else
                    held .= 0.0  # wiped out: cash
                end
            else
                # No held name has a return (or the book is cash): it earns 0 as cash.
                gross[t] = 0.0
                held .= 0.0
            end
            turnover[t] = traded
            traded = 0.0
        end
        if (t - start) % holding == 0 && totals[t] > 0
            new = view(target, :, t)
            if formed
                @inbounds for j in 1:k
                    work[j] = abs(new[j] / totals[t] - held[j])
                end
                traded = sum(work) / 2
            else
                traded = NaN
            end
            held .= new ./ totals[t]
            formed = true
        end
    end
    return gross, turnover
end

"""
`returns` may not have a row without any value between rows that have one: a
book would earn nothing there without saying why. Leading and trailing blank
rows are allowed.
"""
function _check_no_blank_rows(r::Panel)
    n = _rows(r)
    filled = falses(n)
    for j in axes(r.values, 2), i in 1:n
        @inbounds filled[i] |= !isnan(r.values[i, j])
    end
    first_row = findfirst(filled)
    first_row === nothing && return nothing
    blank = [i for i in first_row:findlast(filled) if !filled[i]]
    isempty(blank) && return nothing
    unit = r.dates === nothing ? "row" : "date"
    at = r.dates === nothing ? "row $(blank[1])" : _datestr(r.dates[blank[1]])
    others = length(blank) - 1
    more = others == 0 ? "" : " (and $others other $(unit)s)"  # Python's wording, plural throughout
    throw(ArgumentError("returns has no values on $at$more, between $(unit)s that have them; " *
                        "drop or fill those rows"))
end

"""The target weights of `p`, assets × dates, missing as 0."""
function _target_weights(p::Panel)
    target = permutedims(replace(p.values, NaN => 0.0))
    any(<(0), target) &&
        throw(ArgumentError("weights must not be negative: the book is long-only (see long_short_returns)"))
    return target
end

"""
    portfolio_returns(weights, returns; holding=1, cost=0.0) -> DataFrame

Returns, turnover and trading costs of a long-only book.

The book is formed at the close of the first date with a target, counting from
the date before the first return (earlier targets have nothing to earn), and is
rebalanced to the target every `holding` rows after that; in between, its
weights drift with its assets' returns. On a rebalance date without a target
(no asset has a weight) the book is held as it is. An asset with no return in a
period leaves the book from then on, as a delisting would, and the rest is
reweighted; it comes back only at a rebalance. A book whose held names all lack
a return holds cash (0%) until the next rebalance, which buys the new book with
turnover 0.5.

# Arguments
- `weights`: target weights known at each date, dates × assets, e.g. from
  [`quantile_weights`](@ref). Each row is scaled to sum to 1; missing means 0.
- `returns`: periodic returns with the same dates and columns.
- `holding`: rows between rebalances. 1 (default) rebalances every period.
- `cost`: one-way trading cost as a fraction of the value traded, e.g. 0.001
  for 10 bp.

# Returns
The date column and, on each date from the one after formation to the last
date with any return:

- `"Gross"`: the book's return over the period (0 while it holds cash).
- `"Turnover"`: share of the book sold (and bought) when it was last traded, at
  the previous close: the sum of absolute weight changes / 2. 0 between
  rebalances; missing after the first formation, which is not charged.
- `"Cost"`: `cost` times the value traded, 2 × Turnover.
- `"Net"`: Gross - Cost.

# Throws
- `ArgumentError`: mismatched inputs, a negative weight, a bad `holding` or
  `cost`, or a date between the first and last with returns on which no asset
  has one (drop or fill such rows).
"""
function portfolio_returns(weights::AbstractDataFrame, returns::AbstractDataFrame; holding = 1, cost = 0.0)
    w = _panel(weights; name = "weights")
    r = _panel(returns)
    _check_same_shape(w, r, "weights", "returns")
    _check_no_blank_rows(r)
    h = _check_positive_int(holding, "holding")
    c = _check_cost(cost)
    gross, turnover = _portfolio(_target_weights(w), permutedims(r.values), h)
    return _book_frame(r, gross, turnover, c)
end

function _book_frame(p::Panel, gross, turnover, cost)
    rows = findall(!isnan, gross)
    charge = [2 * cost * (isnan(x) ? 0.0 : x) for x in turnover[rows]]
    df = DataFrame()
    p.dates === nothing || (df[!, p.datename] = p.dates[rows])
    df[!, "Gross"] = _outvec(gross[rows])
    df[!, "Turnover"] = _outvec(turnover[rows])
    df[!, "Cost"] = _outvec(charge)
    df[!, "Net"] = _outvec(gross[rows] .- charge)
    return df
end

"""
    long_short_returns(quantiles, returns; long=nothing, short=nothing, weight_by=nothing,
                       holding=1, cost=0.0) -> DataFrame

Long one quantile and short another, with a holding period and costs.

Each leg is a [`portfolio_returns`](@ref) book of one unit, built with
[`quantile_weights`](@ref), so the spread is the long leg's return minus the
short leg's, each per unit of its own value. With `holding=1` and no
`weight_by`, Gross is the difference of the two [`quantile_returns`](@ref)
columns.

`long` defaults to the highest label and `short` to the lowest.

# Returns
The date column and, on each date on which both legs earned a return:

- `"Long"`, `"Short"`: each leg's gross return.
- `"Gross"`: Long - Short.
- `"Cost"`: the cost of both legs' trades, per unit of each leg.
- `"Net"`: Gross - Cost.
- `"Long Turnover"`, `"Short Turnover"`: as Turnover in `portfolio_returns`.

# Throws
- `ArgumentError`: mismatched inputs, no labels, the same label on both sides,
  a label that no asset ever has, or a blank row of `returns` between dates
  that have returns.
"""
function long_short_returns(quantiles::AbstractDataFrame, returns::AbstractDataFrame; long = nothing,
                            short = nothing, weight_by = nothing, holding = 1, cost = 0.0)
    q = _panel(quantiles; name = "quantiles")
    r = _panel(returns)
    _check_same_shape(q, r, "quantiles", "returns")
    _check_no_blank_rows(r)
    labels = _labels(q.values)
    isempty(labels) && throw(ArgumentError("quantiles has no labels"))
    long = long === nothing ? labels[end] : long
    short = short === nothing ? labels[1] : short
    long == short && throw(ArgumentError("long and short must be different labels, got $(repr(long)) for both"))
    for side in (long, short)
        side in labels || throw(ArgumentError("no asset is ever labelled $(repr(side))"))
    end
    w = _weight_panel(weight_by, q, "quantiles")
    h = _check_positive_int(holding, "holding")
    c = _check_cost(cost)
    W = w === nothing ? nothing : w.values
    RT = permutedims(r.values)
    legs = map((long, short)) do side
        _portfolio(_quantile_weights_t(q.values, side, W), RT, h)
    end
    (lg, lt), (sg, st) = legs
    rows = [i for i in eachindex(lg) if !isnan(lg[i]) && !isnan(sg[i])]
    charge(t) = 2 * c * (isnan(t) ? 0.0 : t)
    lc = charge.(lt[rows])
    sc = charge.(st[rows])
    df = DataFrame()
    r.dates === nothing || (df[!, r.datename] = r.dates[rows])
    df[!, "Long"] = _outvec(lg[rows])
    df[!, "Short"] = _outvec(sg[rows])
    df[!, "Gross"] = _outvec(lg[rows] .- sg[rows])
    df[!, "Cost"] = _outvec(lc .+ sc)
    df[!, "Net"] = _outvec((lg[rows] .- sg[rows]) .- (lc .+ sc))
    df[!, "Long Turnover"] = _outvec(lt[rows])
    df[!, "Short Turnover"] = _outvec(st[rows])
    return df
end
