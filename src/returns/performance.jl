# Returns over periods: trailing, year-to-date, calendar-year and annualized
# returns, cumulative growth, and average gain and loss.

"""A single series as a one-column Panel, with optional dates."""
function _vecpanel(r::AbstractVector, dates = nothing)
    if dates !== nothing
        length(dates) == length(r) ||
            throw(ArgumentError("dates has $(length(dates)) entries but the series has $(length(r))"))
        dates = collect(dates)
        _check_dates(dates, "returns", "sort the returns and their dates by date first")
    end
    return Panel(dates === nothing ? nothing : "date", dates, ["value"], reshape(_tofloat(r), :, 1))
end

"""Growth of one unit in column `j` of `M` over `rows`: prod(1 + r), skipping gaps."""
function _growth(M::AbstractMatrix, j::Integer, rows)
    g = 1.0
    for i in rows
        x = M[i, j]
        isnan(x) || (g *= 1 + x)
    end
    return g
end

"""Compounded return of column `j` of `M` over `rows`, skipping gaps."""
_compound(M::AbstractMatrix, j::Integer, rows) = _growth(M, j, rows) - 1

"""
Whether column `j` has a track record spanning rows `start` through `stop`: an
observation on or before `start` and one on `stop`. A strategy that launched
inside the window, or stopped reporting before it ended, does not cover it:
compounding its shorter history would understate a multi-year return once
annualized over the full window. A gap strictly inside the window is skipped.
"""
_covers(M::AbstractMatrix, j::Integer, start::Integer, stop::Integer) =
    any(!isnan, view(M, 1:start, j)) && !isnan(M[stop, j])

function _window_returns(M::AbstractMatrix, start::Integer, stop::Integer = size(M, 1))
    return [_covers(M, j, start, stop) ? _compound(M, j, start:stop) : NaN for j in axes(M, 2)]
end

function _calendar_trailing(p::Panel, months::Integer)
    _require_calendar_index(p.dates)
    start = _calendar_window_start(p.dates, months)
    start === nothing && return fill(NaN, size(p, 2))
    return _window_returns(p.values, start)
end

function _trailing(p::Panel, periods::Integer)
    n = _rows(p)
    (periods < 1 || n < periods) && return fill(NaN, size(p, 2))
    return _window_returns(p.values, n - periods + 1)
end

"""
    trailing_return(returns, periods)

Cumulative return over the last `periods` rows.

A window shorter than one period is undefined and is `missing`, as is a
strategy whose track record does not span the window (it launched inside it,
or has no return on the last row). A gap strictly inside the window is
skipped. For a window of calendar months, see [`performance_table`](@ref) with
`annualize=:calendar`.

Returns a scalar for a vector; for a table, one row per asset with the column
`"\$periods Period"`.
"""
function trailing_return(returns::AbstractDataFrame, periods::Integer)
    p = _panel(returns)
    return _asset_table(p.assets, "$periods Period" => _trailing(p, periods))
end
trailing_return(returns::AbstractVector, periods::Integer) = _out(_trailing(_vecpanel(returns), periods)[1])

function _ytd(p::Panel)
    n = _rows(p)
    n == 0 && return zeros(size(p, 2))
    p.dates === nothing && throw(ArgumentError("ytd_return needs dates: give the table a Date column"))
    current = year(p.dates[end])
    in_year = findall(d -> year(d) == current, p.dates)
    start = first(in_year)
    return [_covers(p.values, j, start, n) ? _compound(p.values, j, in_year) : NaN for j in 1:size(p, 2)]
end

"""
    ytd_return(returns; dates=nothing)

Return over the calendar year of the last date. Assumes ascending dates.

A strategy with no observation on or before the first date of that year (it
launched during the year) or on the last date is `missing`. An empty table
gives 0.0 for every asset. Pass `dates` with a vector. Table column: `"YTD"`.
"""
function ytd_return(returns::AbstractDataFrame)
    p = _panel(returns)
    return _asset_table(p.assets, "YTD" => _ytd(p))
end
ytd_return(returns::AbstractVector; dates) = _out(_ytd(_vecpanel(returns, dates))[1])

# Weekends and holidays move the first and last trading days of a year by up
# to three days, so sub-monthly data gets that much slack at the year's edges.
const _EDGE_SLACK_DAYS = 3

function _starts_year(d, periods_per_year)
    periods_per_year <= 12 && return month(d) <= fld(12, periods_per_year)
    return dayofyear(d) <= _DAYS_PER_YEAR / periods_per_year + _EDGE_SLACK_DAYS
end

function _ends_year(d, periods_per_year)
    periods_per_year <= 12 && return month(d) > 12 - fld(12, periods_per_year)
    days_left = Dates.value(Date(year(d), 12, 31) - Date(d))
    return days_left <= _DAYS_PER_YEAR / periods_per_year + _EDGE_SLACK_DAYS
end

"""
    calendar_returns(returns; periods_per_year=nothing, ytd_label=nothing) -> DataFrame

Compounded return for each calendar year.

A year is reported only when the data begin by its first period, so a first
year that starts part-way through is left out, even when it is also the final
year. The final year is reported year-to-date when the data end before its
last period; that value equals [`ytd_return`](@ref).

Each asset follows the same coverage rule as the trailing returns: it needs an
observation on or before the year's first row and on its last row, or that
year is `missing` for it. A gap strictly inside a year is skipped.

# Arguments
- `returns`: a table of periodic returns with ascending dates.
- `periods_per_year`: used only to recognize the first and last period of a
  year. Inferred from the dates when omitted.
- `ytd_label`: if given, an incomplete final year is labelled with this
  string (e.g. `"YTD"`) instead of its year number.

# Returns
A `DataFrame` with a `"Year"` column (oldest first) and one column per asset.
"""
function calendar_returns(returns::AbstractDataFrame; periods_per_year = nothing,
                          ytd_label::Union{Nothing, AbstractString} = nothing)
    p = _panel(returns)
    M = p.values
    years = Int[]
    rows = Vector{Vector{Float64}}()
    if _rows(p) > 0
        p.dates === nothing && throw(ArgumentError("calendar_returns needs dates: give the table a Date column"))
        periods_per_year = _ppy(periods_per_year, p.dates)
        ys = year.(p.dates)
        for y in unique(ys)
            pos = findall(==(y), ys)
            start, stop = first(pos), last(pos)
            start == 1 && !_starts_year(p.dates[1], periods_per_year) && continue
            push!(years, y)
            push!(rows, [_covers(M, j, start, stop) ? _compound(M, j, start:stop) : NaN for j in axes(M, 2)])
        end
    end
    label = years
    if ytd_label !== nothing && !isempty(years) && years[end] == year(p.dates[end]) &&
       !_ends_year(p.dates[end], periods_per_year)
        label = Union{Int, String}[years[1:end-1]; ytd_label]
    end
    out = DataFrame("Year" => label)
    for (j, name) in enumerate(p.assets)
        out[!, name] = _outvec([r[j] for r in rows])
    end
    return out
end

function _annualized(p::Panel, years::Integer, periods_per_year, annualize)
    years < 1 && throw(ArgumentError("years must be >= 1 to annualize, got $years"))
    method = _check_annualize(annualize)
    if method === :calendar
        n_ret = _calendar_trailing(p, 12 * years)
        return [_pow(r + 1, 1 / years) - 1 for r in n_ret]
    end
    periods_per_year = _ppy(periods_per_year, p.dates)
    nf = years * periods_per_year
    isinteger(nf) || throw(ArgumentError(
        "years * periods_per_year must be a whole number of rows, got $nf"))
    n = Int(nf)
    _rows(p) < n && return fill(NaN, size(p, 2))
    n_ret = _window_returns(p.values, _rows(p) - n + 1)
    return [_pow(r + 1, 1 / years) - 1 for r in n_ret]
end

"""
    annualized_return(returns; years=3, periods_per_year=nothing, annualize=:periods)

Annualized trailing return over `years` years: `(1 + R_window)^(1 / years) - 1`.

The two methods choose the window differently:

- `:periods` (default): the last `years * periods_per_year` rows.
  `periods_per_year` is inferred from the dates when omitted.
- `:calendar`: the rows dated within `years` calendar years of the last date,
  the exact span a trailing return "as of" that date covers, however many
  sessions it held. The data must reach back to the window's start: the base
  date before its first return has to be among the dates. `periods_per_year`
  is ignored. For month-end or coarser data with no missing rows, both methods
  select the same rows.

A strategy whose track record does not span the window is `missing`. So is a
window that loses more than 100% (a negative growth factor, possible for a
long-short spread), which has no annualized return; one that loses exactly
100% is -1. Table column: `"\$years Year"`.
"""
function annualized_return(returns::AbstractDataFrame; years::Integer = 3, periods_per_year = nothing,
                           annualize = :periods)
    p = _panel(returns)
    return _asset_table(p.assets, "$years Year" => _annualized(p, years, periods_per_year, annualize))
end
annualized_return(returns::AbstractVector; years::Integer = 3, periods_per_year = nothing,
                  annualize = :periods, dates = nothing) =
    _out(_annualized(_vecpanel(returns, dates), years, periods_per_year, annualize)[1])

function _common_inception(p::Panel, periods_per_year, annualize, start)
    method = _check_annualize(annualize, start)
    (_rows(p) == 0 || size(p, 2) == 0) && return fill(NaN, size(p, 2))
    method === :calendar && return _common_inception_calendar(p, start)
    periods_per_year = _ppy(periods_per_year, p.dates)
    complete = [i for i in 1:_rows(p) if all(!isnan, view(p.values, i, :))]
    total = length(complete)
    total < periods_per_year && throw(InsufficientHistoryError(
        "The overlapping 'apples-to-apples' history is less than 1 year. Cannot annualize."))
    years = total / periods_per_year
    return [_pow(1 + _compound(p.values, j, complete), 1 / years) - 1 for j in 1:size(p, 2)]
end

function _common_inception_calendar(p::Panel, start)
    dates = p.dates
    _require_calendar_index(dates)
    complete = [i for i in 1:_rows(p) if all(!isnan, view(p.values, i, :))]
    isempty(complete) && throw(InsufficientHistoryError(
        "There is no overlapping 'apples-to-apples' history. Cannot annualize."))
    first_row, last_row = complete[1], complete[end]
    first_date, end_date = dates[first_row], dates[last_row]
    if start === nothing
        first_row == 1 && throw(ArgumentError(
            "annualize=:calendar needs the base date before the first common return " *
            "($(_ymd(first_date))), and the dates have no earlier one. Pass start= with the " *
            "inception date: the date of the starting level, one period before the first return."))
        base = dates[first_row - 1]
    else
        base = _parse_start(start, dates)
        base > first_date && throw(ArgumentError(
            "start ($(_ymd(base))) is after the first common return ($(_ymd(first_date))). " *
            "start is the base date before that return."))
    end
    days = _days_between(base, end_date)
    days < _DAYS_PER_YEAR && throw(InsufficientHistoryError(
        "The overlapping 'apples-to-apples' history is $days days, less than 1 calendar year. " *
        "Cannot annualize."))
    years = days / _DAYS_PER_YEAR
    return [_pow(1 + _compound(p.values, j, complete), 1 / years) - 1 for j in 1:size(p, 2)]
end

"""
    annualized_return_common_inception(returns; periods_per_year=nothing, annualize=:periods, start=nothing)

Annualized since-inception return over the period common to every strategy:
only the dates where all of them have a return are used, an apples-to-apples
comparison.

With `R` the compounded return over the common rows:

    periods:   R_ann = (1 + R)^(P / n) - 1          (default)
    calendar:  R_ann = (1 + R)^(365.25 / days) - 1

`:periods` divides the count of common returns `n` by a fixed
`P = periods_per_year`. `:calendar` uses the elapsed time
`days = end - start` in days, where `end` is the last date of the common
period and `start` its base date: the Morningstar / GIPS convention, which
does not drift when a year has more or fewer than 252 sessions.

# Arguments
- `periods_per_year`: `P` for the periods method; inferred from the dates when
  omitted, before incomplete rows are dropped. Ignored for `:calendar`.
- `annualize`: `:periods` (default) or `:calendar`.
- `start`: calendar method only. The inception (base) date: the date of the
  starting level, before the first common return. When omitted, the date
  immediately before the first common return is used, for example the
  leading missing row a price-to-return conversion leaves on the base date.

# Returns
Annualized return per strategy, in the column `"SI"`.

# Throws
- `InsufficientHistoryError`: the common period is shorter than one year (`P`
  returns, or 365.25 days for calendar), or there is none.
- `ArgumentError`: an invalid `annualize`; `start` with the periods method, or
  after the first common return; the calendar method with no `start` and no
  date before the first common return; or dates not in ascending order.

A row dropped inside the common period (a gap in any one strategy) is skipped
by both methods. The periods method also leaves it out of `n`; the calendar
method still counts its time.
"""
function annualized_return_common_inception(returns::AbstractDataFrame; periods_per_year = nothing,
                                            annualize = :periods, start = nothing)
    p = _panel(returns)
    return _asset_table(p.assets, "SI" => _common_inception(p, periods_per_year, annualize, start))
end

function _since_inception(p::Panel, periods_per_year, annualize, start)
    method = _check_annualize(annualize, start)
    method === :calendar && return _since_inception_calendar(p, start)
    periods_per_year = _ppy(periods_per_year, p.dates)
    periods_per_year <= 0 && throw(ArgumentError("periods_per_year must be positive, got $periods_per_year"))
    out = fill(NaN, size(p, 2))
    for j in 1:size(p, 2)
        col = view(p.values, :, j)
        n = count(!isnan, col)
        n == 0 && continue
        growth = _growth(p.values, j, axes(p.values, 1))
        if growth < 0
            continue
        elseif growth == 0
            out[j] = -1.0
        else
            out[j] = growth^(periods_per_year / n) - 1
        end
    end
    return out
end

function _since_inception_calendar(p::Panel, start)
    dates = p.dates
    _require_calendar_index(dates)
    base_start = _parse_start(start, dates)
    if base_start !== nothing && !isempty(dates) && base_start > dates[1]
        throw(ArgumentError("start ($(_ymd(base_start))) is after the first date ($(_ymd(dates[1]))). " *
                            "start is the base date before the first row."))
    end
    out = fill(NaN, size(p, 2))
    for j in 1:size(p, 2)
        pos = findall(!isnan, view(p.values, :, j))
        isempty(pos) && continue
        growth = _growth(p.values, j, pos)
        if growth < 0
            continue
        elseif growth == 0
            out[j] = -1.0
            continue
        end
        if pos[1] > 1
            base = dates[pos[1] - 1]
        elseif base_start !== nothing
            base = base_start
        else
            throw(ArgumentError(
                "annualize=:calendar needs the base date before \"$(p.assets[j])\"'s first return " *
                "($(_ymd(dates[1]))), and the dates have no earlier one. Pass start= with the date " *
                "of the starting level."))
        end
        days = _days_between(base, dates[pos[end]])
        days <= 0 && continue
        out[j] = growth^(_DAYS_PER_YEAR / days) - 1
    end
    return out
end

"""
    annualized_return_since_inception(returns; periods_per_year=nothing, annualize=:periods, start=nothing)

Annualized compounded return over the whole sample:

    periods:   R_ann = prod(1 + r)^(periods_per_year / n) - 1   (default)
    calendar:  R_ann = prod(1 + r)^(365.25 / days) - 1

`n` is the count of returns in each column; gaps are skipped per column. A
non-positive growth path (a return below -100%, or a negative product) is
`missing`; a path that hits exactly -100% annualizes to -1.

For `:calendar`, `days` runs from each column's base date to its last return.
The base date is the date immediately before the column's first return, so a
strategy that launched later uses its own; a column whose first return is on
the first date uses `start`. A gap inside a column still counts as elapsed
time. Unlike [`annualized_return_common_inception`](@ref), a history shorter
than a year is annualized, as in the periods method.

Vector methods take `dates=` for the calendar method. Table column:
`"annualized_return_since_inception"`.

# Throws
- `ArgumentError`: an invalid `annualize`; `start` with the periods method or
  after the first date; or, for `:calendar`, a column whose first return is on
  the first date when `start` is not given.
"""
function annualized_return_since_inception(returns::AbstractDataFrame; periods_per_year = nothing,
                                           annualize = :periods, start = nothing)
    p = _panel(returns)
    return _asset_table(p.assets, "annualized_return_since_inception" =>
                        _since_inception(p, periods_per_year, annualize, start))
end
annualized_return_since_inception(returns::AbstractVector; periods_per_year = nothing,
                                  annualize = :periods, start = nothing, dates = nothing) =
    _out(_since_inception(_vecpanel(returns, dates), periods_per_year, annualize, start)[1])

_month_index(d) = 12 * year(d) + month(d)

function _prev_bday(d)
    d -= Day(1)
    while dayofweek(d) > 5
        d -= Day(1)
    end
    return d
end

function _last_bday_of_month(d::Date)
    last = lastdayofmonth(d)
    while dayofweek(last) > 5
        last -= Day(1)
    end
    return last
end

"""
The date one period before `dates[1]` when the dates follow a regular calendar
(month ends, business month ends, a fixed gap, business days or month starts,
as pandas infers a frequency), else `nothing`.
"""
function _previous_period(dates)
    n = length(dates)
    n < 3 && return nothing
    steps(f) = [f(dates[i]) - f(dates[i-1]) for i in 2:n]
    if all(_is_month_end, dates)
        k = steps(_month_index)
        if k[1] >= 1 && all(==(k[1]), k)
            return _to_month_end(dates[1] - Month(k[1]))
        end
    end
    if all(_is_bmonth_end, dates)
        k = steps(_month_index)
        if k[1] >= 1 && all(==(k[1]), k)
            prev = _last_bday_of_month(Date(dates[1]) - Month(k[1]))
            return _as_date(prev, dates[1])
        end
    end
    gaps = [dates[i] - dates[i-1] for i in 2:n]
    if gaps[1] > zero(gaps[1]) && all(==(gaps[1]), gaps)
        return dates[1] - gaps[1]
    end
    if all(d -> dayofweek(d) <= 5, dates) && all(i -> _prev_bday(dates[i]) == dates[i-1], 2:n)
        return _prev_bday(dates[1])
    end
    if all(d -> day(d) == 1, dates)
        k = steps(_month_index)
        if k[1] >= 1 && all(==(k[1]), k)
            return dates[1] - Month(k[1])
        end
    end
    return nothing
end

"""
    cumulative_growth(returns; init_value=1.0) -> DataFrame

Growth of `init_value` invested in each asset: `init_value * cumprod(1 + r)`.
A gap stays `missing` and the product continues past it.

When the dates follow a regular calendar (month ends, a fixed gap, business
days, ...), a first row of `init_value` is added one period before the first
date; otherwise a warning is logged and no row is added.
"""
function cumulative_growth(returns::AbstractDataFrame; init_value::Real = 1.0)
    p = _panel(returns)
    M = p.values
    G = similar(M)
    for j in axes(M, 2)
        g = 1.0
        for i in axes(M, 1)
            x = M[i, j]
            if isnan(x)
                G[i, j] = NaN
            else
                g *= 1 + x
                G[i, j] = g * init_value
            end
        end
    end
    out = _timeframe(p, p.assets, G)
    prev = p.dates === nothing ? nothing : _previous_period(p.dates)
    if prev === nothing
        @warn "Could not infer the date frequency: initial value row not prepended."
        return out
    end
    first_row = DataFrame(p.datename => [prev])
    for name in p.assets
        first_row[!, name] = Union{Missing, Float64}[Float64(init_value)]
    end
    return vcat(first_row, out)
end

function _average_sign(p::Panel, keep)
    return [_nanmean([keep(x) ? x : NaN for x in view(p.values, :, j)]) for j in 1:size(p, 2)]
end

"""
    average_gain(returns)

Mean of the positive periodic returns: the typical winning period. Zero
returns and gaps are in neither `average_gain` nor [`average_loss`](@ref).
`missing` when there is no positive period.
"""
average_gain(returns::AbstractDataFrame) =
    (p = _panel(returns); _asset_table(p.assets, "average_gain" => _average_sign(p, >(0))))
average_gain(returns::AbstractVector) = _out(_average_sign(_vecpanel(returns), >(0))[1])

"""
    average_loss(returns)

Mean of the negative periodic returns: the typical losing period. The result
is negative. Zero returns and gaps are excluded. `missing` when there is no
negative period.
"""
average_loss(returns::AbstractDataFrame) =
    (p = _panel(returns); _asset_table(p.assets, "average_loss" => _average_sign(p, <(0))))
average_loss(returns::AbstractVector) = _out(_average_sign(_vecpanel(returns), <(0))[1])
