# The data layout and the conversions every function shares.
#
# A table is a DataFrame. Its date column is the first column whose element
# type is a `Dates.TimeType` (Date or DateTime); every other column is an asset
# (or strategy) and must be numeric. A table without a date column is allowed
# where no dates are needed. Internally values are Float64 with NaN for an
# absent value, so the kernels follow pandas' skip-NaN rules; results convert
# NaN back to `missing`.

"""
    DateLike

Anything accepted as a single date: a `Date`, a `DateTime`, or a string such
as `"2020-12-31"`.
"""
const DateLike = Union{Dates.TimeType, AbstractString}

"""
    InsufficientHistoryError(msg)

The history is too short to annualize (less than one year).
"""
struct InsufficientHistoryError <: Exception
    msg::String
end
Base.showerror(io::IO, e::InsufficientHistoryError) = print(io, "InsufficientHistoryError: ", e.msg)

# ------------------------------------------------------------------ scalars

_float(x::Real) = Float64(x)
_float(::Missing) = NaN
_float(::Nothing) = NaN
_float(x) = throw(ArgumentError("expected a number or missing, got $(repr(x))"))

_out(x::Real) = isnan(x) ? missing : Float64(x)
_out(::Missing) = missing

_outvec(v) = Union{Missing, Float64}[_out(x) for x in v]

function _tofloat(v::AbstractVector)
    out = Vector{Float64}(undef, length(v))
    for (i, x) in enumerate(v)
        out[i] = _float(x)
    end
    return out
end

# ------------------------------------------------------------------ tables

_is_timecol(col) = nonmissingtype(eltype(col)) <: Dates.TimeType

"""The name of the date column of `df`, or `nothing`."""
function _datecol(df::AbstractDataFrame)
    for name in names(df)
        _is_timecol(df[!, name]) && return name
    end
    return nothing
end

"""A wide table split into its parts: dates, asset names and a Float64 matrix (NaN = absent)."""
struct Panel
    datename::Union{Nothing, String}
    dates::Union{Nothing, Vector}
    assets::Vector{String}
    values::Matrix{Float64}
end

Base.size(p::Panel, d) = size(p.values, d)

"""
The table `df` as a `Panel`. `name` is the argument it was passed as, for
messages. Its dates, if it has a date column, must be strictly increasing (see
`_check_dates`), except with `check_dates=false`.
"""
function _panel(df::AbstractDataFrame; name::AbstractString = "returns", check_dates::Bool = true)
    datename = _datecol(df)
    dates = nothing
    if datename !== nothing
        col = df[!, datename]
        any(ismissing, col) && throw(ArgumentError("the date column \"$datename\" has missing dates"))
        dates = collect(nonmissingtype(eltype(col)), col)
        check_dates && _check_dates(dates, name, "sort it first, e.g. sort!(df, $(_column_ref(datename)))")
    end
    assets = datename === nothing ? names(df) : filter(!=(datename), names(df))
    values = Matrix{Float64}(undef, nrow(df), length(assets))
    for (j, name) in enumerate(assets)
        col = df[!, name]
        T = nonmissingtype(eltype(col))
        if !(T <: Real) && !(T === Union{} || T === Nothing)
            all(x -> x === missing || x === nothing || x isa Real, col) ||
                throw(ArgumentError("column \"$name\" is not numeric (element type $(eltype(col)))"))
        end
        _copy_floats!(view(values, :, j), col)
    end
    return Panel(datename, dates, assets, values)
end

"""
`dates` must be strictly increasing: one row per date, oldest first. Throws an
`ArgumentError` naming the first repeated date (checked first), or saying the
dates are out of order and how to sort them (`sort_hint`).
"""
function _check_dates(dates::AbstractVector, name::AbstractString, sort_hint::AbstractString)
    keys = _datekey.(dates)
    seen = Set{eltype(keys)}()
    for (key, d) in zip(keys, dates)
        key in seen && throw(ArgumentError("$name has more than one row for $(_datestr(d)); keep one row per date"))
        push!(seen, key)
    end
    for i in 2:length(keys)
        keys[i] < keys[i - 1] && throw(ArgumentError("$name has dates out of order; $sort_hint"))
    end
    return nothing
end

"""How to name column `name` in Julia code: `:Date`, or `"Trade Date"` when it is not an identifier."""
_column_ref(name::AbstractString) = Base.isidentifier(name) ? ":" * name : repr(name)

"""A date for a message: `2024-01-31`, with the time only when it is not midnight."""
_datestr(d::DateTime) = Time(d) == Time(0) ? _ymd(d) : string(d)
_datestr(d) = string(d)

"""`col` into `dest` as Float64 (NaN = absent): behind a function barrier, so
the loop is compiled for the column's concrete type."""
function _copy_floats!(dest::AbstractVector{Float64}, col::AbstractVector)
    for (k, x) in enumerate(col)
        @inbounds dest[k] = _float(x)
    end
    return dest
end

_rows(p::Panel) = size(p.values, 1)

"""A time-indexed result: the date column of `p` (if any) on `rows`, then one column per name."""
function _timeframe(p::Panel, names::AbstractVector, M::AbstractMatrix; rows = 1:size(M, 1))
    df = DataFrame()
    if p.dates !== nothing
        df[!, p.datename] = p.dates[rows]
    end
    for (j, name) in enumerate(names)
        df[!, String(name)] = _outvec(view(M, rows, j))
    end
    return df
end

"""Rows of `M` with at least one value (pandas `dropna(how="all")`)."""
_filled_rows(M::AbstractMatrix) = [i for i in axes(M, 1) if any(!isnan, view(M, i, :))]

"""A per-asset result: an `asset` column, then one column per (name => values)."""
function _asset_table(assets::AbstractVector, pairs::Pair...)
    df = DataFrame("asset" => String.(assets))
    for (name, vals) in pairs
        df[!, name] = eltype(vals) <: Integer ? collect(vals) : _outvec(vals)
    end
    return df
end

# ------------------------------------------------------------------ benchmarks

"""
The benchmark as a Float64 vector lined up with the rows of `p`.

A vector must have one value per row. A DataFrame needs one value column; it
is matched to `p`'s dates (a date the benchmark lacks is NaN), or by row when
either side has no dates. With `same_dates`, its dates must equal `p`'s.
"""
function _bench(bench, p::Panel; same_dates::Bool = false, name::AbstractString = "benchmark")
    n = _rows(p)
    if bench isa AbstractDataFrame
        b = _panel(bench; name)
        length(b.assets) == 1 ||
            throw(ArgumentError("$name must have one value column besides its dates, got $(length(b.assets))"))
        if b.dates === nothing || p.dates === nothing
            _rows(b) == n || throw(ArgumentError("returns and $name must share the same dates (or rows)"))
            return b.values[:, 1]
        end
        if same_dates
            b.dates == p.dates || throw(ArgumentError(
                "returns and $name must share the same dates. Align them before calling this function."))
            return b.values[:, 1]
        end
        # Date and DateTime compare equal but hash differently: key both sides alike.
        lookup = Dict(zip(_datekey.(b.dates), view(b.values, :, 1)))
        return [get(lookup, _datekey(d), NaN) for d in p.dates]
    elseif bench isa AbstractVector
        length(bench) == n || throw(ArgumentError(
            "$name has $(length(bench)) values but returns have $n rows; they must line up row by row"))
        return _tofloat(bench)
    end
    throw(ArgumentError("$name must be a vector lined up with the rows of returns, or a DataFrame " *
                        "with a date column and one value column; got $(typeof(bench))"))
end

"""Vector-method benchmark: the same length as `r`."""
function _bench(bench::AbstractVector, r::AbstractVector; name = "benchmark")
    length(bench) == length(r) || throw(ArgumentError(
        "$name has $(length(bench)) values but returns have $(length(r)); they must line up"))
    return _tofloat(bench)
end

# ------------------------------------------------------------------ dates

_days_between(a::Date, b::Date) = Dates.value(b - a)
_days_between(a::DateTime, b::DateTime) = fld(Dates.value(b - a), 86_400_000)
_days_between(a::Dates.TimeType, b::Dates.TimeType) = _days_between(DateTime(a), DateTime(b))

_as_date(d::Dates.TimeType, like) = like isa Date ? Date(d) : (like isa DateTime ? DateTime(d) : d)
_as_date(s::AbstractString, like) = _as_date(Date(s), like)

"""A dictionary key for a date that a `Date` and the equal `DateTime` share."""
_datekey(d::Union{Date, DateTime}) = DateTime(d)
_datekey(d) = d

_ymd(d::Dates.TimeType) = Dates.format(Date(d), "yyyy-mm-dd")

_symbol(x::Symbol) = x
_symbol(x::AbstractString) = Symbol(replace(x, "-" => "_"))
_symbol(x) = throw(ArgumentError("expected a Symbol, got $(repr(x))"))
