# Input checks and conversions shared by the factor functions.

function _check_positive_int(value, name::AbstractString)
    (value isa Integer && !(value isa Bool) && value >= 1) ||
        throw(ArgumentError("$name must be a positive integer, got $(repr(value))"))
    return Int(value)
end

function _check_cost(cost)
    (cost isa Real && !(cost isa Bool) && isfinite(cost) && cost >= 0) ||
        throw(ArgumentError("cost must be a non-negative number, got $(repr(cost))"))
    return Float64(cost)
end

"""
Both panels have the same dates and the same assets, in the same order.

Requiring the same columns, not just overlapping ones, stops an asset that is
missing from one input from silently dropping out.
"""
function _check_same_shape(frame::Panel, like::Panel, name::AbstractString, like_name::AbstractString)
    same_dates = _rows(frame) == _rows(like) &&
                 (frame.dates === nothing ? like.dates === nothing : like.dates !== nothing && frame.dates == like.dates)
    (same_dates && frame.assets == like.assets) ||
        throw(ArgumentError("$name and $like_name must have the same dates and columns"))
    return nothing
end

function _check_weight_by(weight_by::Panel, like::Panel, like_name::AbstractString)
    _check_same_shape(weight_by, like, "weight_by", like_name)
    any(<(0), weight_by.values) && throw(ArgumentError("weight_by must not be negative"))
    return nothing
end

_weight_panel(::Nothing, like::Panel, like_name) = nothing
function _weight_panel(weight_by::AbstractDataFrame, like::Panel, like_name)
    w = _panel(weight_by; name = "weight_by")
    _check_weight_by(w, like, like_name)
    return w
end
_weight_panel(weight_by, like::Panel, like_name) =
    throw(ArgumentError("weight_by must be a DataFrame, got $(typeof(weight_by))"))

_no_group(x) = x === missing || x === nothing || (x isa AbstractFloat && isnan(x))

"""
Group labels by date and asset as integer codes shaped like `like` (0 = no group).

`groups` is either a dictionary of labels by asset name, the same on every date
(e.g. sectors), or a DataFrame shaped like the factor for labels that change
through time. An asset missing from the dictionary has no group, as does a
`missing`, `nothing` or `NaN` label.
"""
function _group_codes(groups::AbstractDict, like::Panel)
    codes = Dict{Any, Int}()
    row = zeros(Int, length(like.assets))
    for (j, asset) in enumerate(like.assets)
        label = haskey(groups, asset) ? groups[asset] :
                haskey(groups, Symbol(asset)) ? groups[Symbol(asset)] : nothing
        _no_group(label) && continue
        row[j] = get!(codes, label, length(codes) + 1)
    end
    return repeat(permutedims(row), _rows(like), 1)
end

function _group_codes(groups::AbstractDataFrame, like::Panel)
    datename = _datecol(groups)
    dates = datename === nothing ? nothing : collect(groups[!, datename])
    assets = datename === nothing ? names(groups) : filter(!=(datename), names(groups))
    same_dates = nrow(groups) == _rows(like) &&
                 (dates === nothing ? like.dates === nothing : like.dates !== nothing && isequal(dates, like.dates))
    (same_dates && assets == like.assets) ||
        throw(ArgumentError("groups and factor must have the same dates and columns"))
    codes = Dict{Any, Int}()
    out = zeros(Int, _rows(like), length(assets))
    for (j, name) in enumerate(assets)
        _code_column!(view(out, :, j), groups[!, name], codes)
    end
    return out
end

"""
Codes of one column of labels into `out`, shared across columns through
`codes`: a label gets the next code the first time any column has it. A typed
lookup per column keeps the scan off `Dict{Any}`.
"""
function _code_column!(out::AbstractVector{Int}, col::AbstractVector{T}, codes::Dict{Any, Int}) where {T}
    seen = Dict{T, Int}()
    for (i, label) in enumerate(col)
        _no_group(label) && continue
        out[i] = get!(() -> get!(codes, label, length(codes) + 1), seen, label)
    end
    return out
end

_group_codes(::Nothing, like::Panel) = nothing
_group_codes(groups, like::Panel) =
    throw(ArgumentError("groups must be a Dict of labels by asset or a DataFrame shaped like the factor, " *
                        "got $(typeof(groups))"))

"""
The positions of one row of group `codes` that have a group (code > 0) and pass
`keep`, split by group: one vector of positions per group, groups in code
order, each in column order (a stable counting sort). The counterpart of
Python's `_cells_by_group`, one row at a time.
"""
function _group_slices(codes::AbstractVector{Int}, keep)
    n_codes = maximum(codes; init = 0)
    counts = zeros(Int, n_codes)
    for j in eachindex(codes)
        c = codes[j]
        c > 0 && keep(j) && (counts[c] += 1)
    end
    starts = Vector{Int}(undef, n_codes)
    next = 1
    for c in 1:n_codes
        starts[c] = next
        next += counts[c]
    end
    js = Vector{Int}(undef, next - 1)
    fill_at = copy(starts)
    for j in eachindex(codes)
        c = codes[j]
        if c > 0 && keep(j)
            js[fill_at[c]] = j
            fill_at[c] += 1
        end
    end
    return [js[starts[c]:(starts[c] + counts[c] - 1)] for c in 1:n_codes if counts[c] > 0]
end

"""`M` moved down `k` rows (pandas `shift(k)`), filled with `fill`."""
function _shift_rows(M::AbstractMatrix{T}, k::Integer, fill::T) where {T}
    out = similar(M)
    n = size(M, 1)
    for j in axes(M, 2), i in 1:n
        src = i - k
        @inbounds out[i, j] = 1 <= src <= n ? M[src, j] : fill
    end
    return out
end

"""Sorted distinct labels present anywhere in `L` (NaN = no label)."""
_labels(L::AbstractMatrix{Float64}) = sort!(unique(x for x in L if !isnan(x)))

_qname(q) = "Q$(trunc(Int, q))"
