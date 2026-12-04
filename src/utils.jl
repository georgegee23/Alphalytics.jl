# Data cleaning helpers and frequency inference.

"""
    detect_extreme_outliers(df; iqr_multiplier=4, threshold_percentage=0.10) -> Vector{String}

Columns that contain extreme outliers relative to the column's values.

A value is an extreme outlier when it lies more than `iqr_multiplier` times the
interquartile range below the first quartile or above the third. A column is
flagged when at least `threshold_percentage` of its values are extreme
outliers. Columns with no values are skipped.
"""
function detect_extreme_outliers(df::AbstractDataFrame; iqr_multiplier::Real = 4,
                                 threshold_percentage::Real = 0.10)
    p = _panel(df; check_dates = false)
    flagged = String[]
    for (j, name) in enumerate(p.assets)
        col = view(p.values, :, j)
        x = sort(_finite(col))
        isempty(x) && continue
        q1 = _pd_quantile(x, 0.25)
        q3 = _pd_quantile(x, 0.75)
        iqr = q3 - q1
        lower = q1 - iqr_multiplier * iqr
        upper = q3 + iqr_multiplier * iqr
        n_out = count(v -> v < lower || v > upper, x)
        n_out / length(x) >= threshold_percentage && push!(flagged, name)
    end
    return flagged
end

"""
    detect_internal_nan(df) -> Vector{String}

Columns with a missing value between their first and last values: the series
starts and ends with data but is interrupted in between. Columns shorter than
three rows, and columns with no values, are never flagged.

# Example
```julia
df = DataFrame(date = Date(2023, 1, 31):Month(1):Date(2023, 6, 30),
               A = [0.01, 0.02, 0.03, -0.02, 0.03, 0.05],
               D = [0.01, missing, missing, missing, 0.05, 0.06])
detect_internal_nan(df)  # ["D"]
```
"""
function detect_internal_nan(df::AbstractDataFrame)
    p = _panel(df; check_dates = false)
    flagged = String[]
    _rows(p) < 3 && return flagged
    for (j, name) in enumerate(p.assets)
        col = view(p.values, :, j)
        first = findfirst(!isnan, col)
        first === nothing && continue
        last = findlast(!isnan, col)
        any(isnan, view(col, first:last)) && push!(flagged, name)
    end
    return flagged
end

"""
    fill_first_nan(series, value=1.0) -> Vector

A copy of `series` with its first missing (or NaN) value replaced by `value`.
A series without one is returned unchanged.

# Throws
- `ArgumentError`: the series is empty.
"""
function fill_first_nan(series::AbstractVector, value::Real = 1.0)
    isempty(series) && throw(ArgumentError("Series is empty"))
    i = findfirst(x -> x === missing || (x isa AbstractFloat && isnan(x)), series)
    i === nothing && return series
    out = Vector{Union{eltype(series), typeof(value)}}(series)
    out[i] = value
    return out
end

# Seven-day data has each weekend day on 1/7 (14%) of its dates. A trading-day
# series with a few stray weekend prints stays far below this.
const _SEVEN_DAY_WEEKEND_SHARE = 0.10

"""
    _infer_periods_per_year(dates) -> Int

Periods per year from the median gap between dates: daily (252), weekly (52),
biweekly (26), monthly (12), quarterly (4) or annual (1). Daily data with
Saturdays and Sundays each on at least a tenth of the dates trades seven days
a week and is 365. Anything else, sub-daily data and fewer than two dates
throw an `ArgumentError`.
"""
function _infer_periods_per_year(dates)
    dates === nothing && throw(ArgumentError(
        "Cannot infer periods_per_year without dates. Give the table a Date column, " *
        "or pass periods_per_year explicitly (252 daily, 52 weekly, 12 monthly)."))
    length(dates) < 2 && throw(ArgumentError(
        "Cannot infer periods_per_year from fewer than two dates. Pass periods_per_year explicitly."))
    gaps = [_days_between(dates[i-1], dates[i]) for i in 2:length(dates)]
    median_days = median(gaps)
    median_days < 1 && throw(ArgumentError(
        "Cannot infer periods_per_year from a sub-daily median gap ($(median_days) days). " *
        "Pass periods_per_year explicitly."))
    if median_days <= 3
        saturdays = mean(d -> dayofweek(d) == 6, dates)
        sundays = mean(d -> dayofweek(d) == 7, dates)
        return min(saturdays, sundays) >= _SEVEN_DAY_WEEKEND_SHARE ? 365 : 252
    end
    6 <= median_days <= 8 && return 52
    13 <= median_days <= 16 && return 26
    27 <= median_days <= 33 && return 12
    85 <= median_days <= 95 && return 4
    360 <= median_days <= 370 && return 1
    throw(ArgumentError(
        "Cannot infer periods_per_year from a median gap of $(median_days) days. " *
        "Pass periods_per_year explicitly (252 daily, 52 weekly, 26 biweekly, 12 monthly, 4 quarterly, 1 annual)."))
end

function _ppy(periods_per_year, dates)
    # The dates of a vector method arrive here unchecked (a table's were checked by `_panel`).
    dates === nothing || _check_dates(dates, "returns", "sort the returns and their dates by date first")
    return periods_per_year === nothing ? _infer_periods_per_year(dates) : periods_per_year
end
