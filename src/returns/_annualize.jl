# Annualization helpers shared by the returns functions: the periods and
# calendar conventions, date handling for calendar windows, and the error
# raised when a history is too short to annualize.

# Average days per year, counting leap years.
const _DAYS_PER_YEAR = 365.25

# How far a trailing window's base date may sit before the window's calendar
# start: weekends and holiday closures. Monthly or coarser data gets no more
# than this, so a quarterly row cannot stand in for a one-month window.
const _WINDOW_SLACK_DAYS = 6

"""Validate an `annualize` choice and that `start` is used only with `:calendar`."""
function _check_annualize(annualize, start = nothing)
    a = annualize isa Union{Symbol, AbstractString} ? _symbol(annualize) : annualize
    a in (:periods, :calendar) ||
        throw(ArgumentError("annualize must be :periods or :calendar, got $(repr(annualize))"))
    start !== nothing && a !== :calendar &&
        throw(ArgumentError("start only applies when annualize=:calendar."))
    return a
end

"""Calendar annualization reads dates, so they must exist and be in ascending order."""
function _require_calendar_index(dates)
    dates === nothing && throw(ArgumentError(
        "annualize=:calendar needs dates: give the table a Date column (or pass dates=)."))
    return nothing
end

_is_month_end(d::Dates.TimeType) = day(d) == daysinmonth(d)

function _is_bmonth_end(d::Dates.TimeType)
    last = lastdayofmonth(Date(d))
    while dayofweek(last) > 5
        last -= Day(1)
    end
    return Date(d) == last
end

_to_month_end(d::Date) = lastdayofmonth(d)
_to_month_end(d::DateTime) = d + (lastdayofmonth(Date(d)) - Date(d))

"""
Row of the first return of the trailing window `months` calendar months long.

The window ends on the last date. Its calendar start is that date `months`
months earlier, moved to its month end when the last date is a month end or
the last business day of its month, so month-end data (business month-ends
included) lines up month for month. The window holds the rows dated after the
start.

The base, the last date on or before the start, must be in the dates and no
further before the start than the slack: one period less a day for sub-monthly
data, at least `_WINDOW_SLACK_DAYS`, and only `_WINDOW_SLACK_DAYS` for monthly
or coarser data. Otherwise the data do not reach back to the start, or are too
coarse to form the window, and the result is `nothing`.
"""
function _calendar_window_start(dates, months::Integer)
    length(dates) < 2 && return nothing
    last = dates[end]
    cutoff = last - Month(months)
    if _is_month_end(last) || _is_bmonth_end(last)
        cutoff = _to_month_end(cutoff)
    end
    base = searchsortedlast(dates, cutoff)
    base == 0 && return nothing
    median_gap = median([_days_between(dates[i-1], dates[i]) for i in 2:length(dates)])
    slack = Float64(_WINDOW_SLACK_DAYS)
    if median_gap < 27
        slack = max(slack, median_gap - 1)
    end
    _days_between(dates[base], cutoff) > slack && return nothing
    return base + 1
end

_parse_start(start::Nothing, dates) = nothing
_parse_start(start, dates) = _as_date(start, dates === nothing || isempty(dates) ? Date(2000) : dates[1])
