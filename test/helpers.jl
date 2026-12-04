# Shared helpers and the fixtures of tests/conftest.py.

include("fixtures.jl")

# ------------------------------------------------------------------ helpers

"""`pytest.approx`: relative 1e-6, absolute 1e-12; missing only matches missing."""
approx(a::Real, b::Real; rtol = 1e-6, atol = 1e-12) = isapprox(a, b; rtol, atol) || (isnan(a) && isnan(b))
approx(a::Missing, b::Missing; kwargs...) = true
approx(a, b; kwargs...) = false
approx(a::AbstractVector, b::AbstractVector; kwargs...) =
    length(a) == length(b) && all(approx(x, y; kwargs...) for (x, y) in zip(a, b))

"""The value of `column` for `asset` in a per-asset result."""
val(df::AbstractDataFrame, asset, column) = only(df[df.asset .== asset, column])

"""Month ends starting with the month of `start`."""
month_ends(start::Date, n::Integer) = [lastdayofmonth(firstdayofmonth(start) + Month(i)) for i in 0:(n - 1)]
month_ends(start::AbstractString, n::Integer) = month_ends(Date(start), n)

"""Business month ends (the last weekday of each month)."""
function bmonth_ends(start::Date, n::Integer)
    return map(month_ends(start, n)) do d
        while dayofweek(d) > 5
            d -= Day(1)
        end
        d
    end
end

"""Weekdays from `start` to `stop`, or `n` weekdays from `start`."""
bdays(start::Date, stop::Date) = [d for d in start:Day(1):stop if dayofweek(d) <= 5]
function bdays(start::Date, n::Integer)
    out = Date[]
    d = start
    while length(out) < n
        dayofweek(d) <= 5 && push!(out, d)
        d += Day(1)
    end
    return out
end

quarter_ends(start::Date, n::Integer) = [lastdayofmonth(firstdayofmonth(start) + Month(3i)) for i in 0:(n - 1)]

"""A table with a `Date` column and one column per pair."""
frame(dates, pairs::Pair...) = DataFrame("Date" => dates, (String(k) => v for (k, v) in pairs)...)

"""A one-column benchmark table."""
bench_frame(dates, values; name = "Benchmark") = DataFrame("Date" => dates, name => values)

"""`f()` throws a `T` whose message contains `pattern`."""
function raises(f, T::Type, pattern::AbstractString = "")
    try
        f()
    catch err
        err isa T && occursin(pattern, sprint(showerror, err)) && return true
        @error "unexpected exception" exception = err
        return false
    end
    return false
end

"""The value of `column` on the row where `key_column` equals `key`."""
rowval(df, key_column, key, column) = only(df[isequal.(df[!, key_column], key), column])

# ------------------------------------------------------------------ fixtures (conftest.py)

monthly_index() = month_ends("2020-01-31", 36)
daily_index() = bdays(Date(2023, 1, 2), 252)
returns_df() = frame(monthly_index(), "StratA" => copy(RETURNS_A), "StratB" => copy(RETURNS_B))
benchmark_series() = bench_frame(monthly_index(), copy(BENCH))
flat_returns() = frame(monthly_index(), "Flat" => fill(0.01, 36))
flat_benchmark() = bench_frame(monthly_index(), fill(0.005, 36); name = "FlatBench")
positive_only_returns() = frame(monthly_index(), "AlwaysUp" => copy(ALWAYS_UP))
const ASSETS = ["Asset$i" for i in 0:9]
matrix_frame(dates, M, cols) = DataFrame("Date" => dates, (c => M[:, j] for (j, c) in enumerate(cols))...)
factor_df() = matrix_frame(monthly_index(), FACTOR, ASSETS)
asset_returns() = matrix_frame(monthly_index(), ASSET_RETURNS, ASSETS)
opening_loss_returns() = [-0.50, 0.10, -0.10]
alternating_monthly_returns() = repeat([0.20, -0.10], 12)
gapped_downside_returns() = [0.01, NaN, -0.02, -0.03, 0.01]
beta_gap_returns() = frame(month_ends("2020-01-31", 5), "A" => [0.02, missing, -0.02, 0.04, 0.01])
beta_gap_benchmark() = bench_frame(month_ends("2020-01-31", 5), [0.01, 0.02, -0.01, 0.03, 0.00]; name = "Bench")
bull_gap_strategy() = [0.02, missing, 0.03, 0.01]
bull_gap_benchmark() = [0.01, 0.01, 0.01, -0.02]

