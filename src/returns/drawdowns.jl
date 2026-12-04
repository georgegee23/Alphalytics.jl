# Drawdowns: the underwater path, episodes, and drawdown-based risk.

"""Drawdown path of one series, anchored at starting wealth of 1; a gap stays NaN."""
function _series_drawdowns(c::AbstractVector{Float64})
    out = fill(NaN, length(c))
    wealth = 1.0
    peak = 1.0
    for i in eachindex(c)
        x = c[i]
        isnan(x) && continue
        wealth *= 1 + x
        peak = max(peak, wealth)
        dd = wealth / peak - 1.0
        # A new high is exactly zero. Tiny positives are floating-point noise.
        out[i] = dd > 0 ? 0.0 : dd
    end
    return out
end

"""
    to_drawdowns(returns)

Drawdown from the running peak of wealth, as a negative decimal. Wealth starts
at 1 before the first return, so a loss in the opening period is a drawdown
from invested capital. Each column is computed on its own: a missing return
in one column does not remove that date from the others, and stays missing.
"""
function to_drawdowns(returns::AbstractDataFrame)
    p = _panel(returns)
    return _timeframe(p, p.assets, _columns(_series_drawdowns, p))
end
to_drawdowns(returns::AbstractVector) = _outvec(_series_drawdowns(_tofloat(returns)))

_max_drawdown(p::Panel) = _per_column(c -> _nanmin(_series_drawdowns(collect(c))), p)

"""
    max_drawdown(returns)

The deepest drawdown (most negative value of [`to_drawdowns`](@ref)).
"""
function max_drawdown end
@_per_asset max_drawdown "max_drawdown" _max_drawdown

"""
Underwater episodes on a drawdown path, as row numbers. `inception` is true when
the episode begins before the first return (no in-sample date at zero ahead of
it): its peak is then its first underwater row, and that row's return belongs
to the episode. Gaps are dropped before the runs are formed, so a gap inside a
decline does not start a second episode.
"""
function _episode_bounds(dd::AbstractVector{Float64})
    obs = findall(!isnan, dd)
    episodes = NamedTuple[]
    k = 1
    while k <= length(obs)
        if !(dd[obs[k]] < 0)
            k += 1
            continue
        end
        k1 = k
        while k < length(obs) && dd[obs[k+1]] < 0
            k += 1
        end
        k2 = k
        start = obs[k1]
        prior = findlast(i -> dd[i] == 0, view(obs, 1:k1-1))
        peak, inception = prior === nothing ? (start, true) : (obs[prior], false)
        after = findfirst(i -> dd[i] == 0, view(obs, k2+1:length(obs)))
        recovery = after === nothing ? nothing : obs[k2 + after]
        run = view(obs, k1:k2)
        depth, at = findmin(dd[run])
        push!(episodes, (peak = peak, trough = run[at], depth = depth, inception = inception,
                         recovery = recovery, status = recovery === nothing ? "Ongoing" : "Recovered"))
        k += 1
    end
    return episodes
end

"""Rows of `c` (with a value) that belong to an episode, through `stop` inclusive."""
function _episode_rows(c, peak, stop, inception)
    valid = findall(!isnan, c)
    isempty(valid) && return Int[]
    stop = stop === nothing ? valid[end] : stop
    return inception ? filter(i -> i <= stop, valid) : filter(i -> peak < i <= stop, valid)
end

function _top_drawdowns(dates, c::Vector{Float64}, n::Integer, periods_per_year)
    ppy = _ppy(periods_per_year, dates)
    dd = _series_drawdowns(c)
    episodes = _episode_bounds(dd)
    T = eltype(dates)
    out = DataFrame("Peak" => T[], "Trough" => T[], "Recovery" => Union{Missing, T}[],
                    "Depth" => Float64[], "Duration" => Int[], "Volatility (Ann)" => Union{Missing, Float64}[],
                    "Status" => String[])
    isempty(episodes) && return out
    last_valid = findlast(!isnan, dd)
    for ep in episodes
        duration_end = ep.recovery === nothing ? last_valid : ep.recovery
        duration = length(_episode_rows(c, ep.peak, duration_end, ep.inception))
        vol_rows = _episode_rows(c, ep.peak, ep.trough, ep.inception)
        vol = length(vol_rows) < 2 ? NaN : _nanstd(c[vol_rows], 1) * sqrt(ppy)
        push!(out, (dates[ep.peak], dates[ep.trough],
                    ep.recovery === nothing ? missing : dates[ep.recovery],
                    ep.depth, duration, _out(vol), ep.status))
    end
    sort!(out, "Depth")
    return first(out, n)
end

"""
    top_drawdowns(returns; n=5, periods_per_year=nothing) -> DataFrame

The `n` worst drawdown episodes of a single series, worst first.

`returns` is a table with a date column and exactly one value column (or call
`top_drawdowns(dates, values)`). Columns: `Peak`, `Trough`, `Recovery`
(missing while the episode is ongoing), `Depth`, `Duration` (periods from the
peak to the recovery, or to the last date), `"Volatility (Ann)"` (annualized
standard deviation of the returns from the peak to the trough) and `Status`
(`"Recovered"` or `"Ongoing"`). No rows when the series never went underwater.
"""
function top_drawdowns(returns::AbstractDataFrame; n::Integer = 5, periods_per_year = nothing)
    p = _panel(returns)
    size(p, 2) == 1 || throw(ArgumentError(
        "top_drawdowns takes a single series: a table with a date column and one value column " *
        "(e.g. df[:, [:date, :SPY]]), got $(size(p, 2)) value columns"))
    p.dates === nothing && throw(ArgumentError("top_drawdowns needs dates: give the table a Date column"))
    return _top_drawdowns(p.dates, p.values[:, 1], n, periods_per_year)
end
top_drawdowns(dates::AbstractVector{<:Dates.TimeType}, returns::AbstractVector; n::Integer = 5,
              periods_per_year = nothing) =
    _top_drawdowns(collect(dates), _tofloat(returns), n, periods_per_year)

function _cumwealth(v)
    w = similar(v)
    g = 1.0
    for i in eachindex(v)
        g *= 1 + v[i]
        w[i] = g
    end
    return w
end

"""
    compare_drawdowns(returns, benchmark; n=5, periods_per_year=nothing) -> DataFrame

How each strategy behaved during the benchmark's `n` worst drawdowns.

One row per benchmark episode and strategy, episodes in order of benchmark
depth (worst first), with the columns:

- `Peak`, `Trough`: the benchmark episode's dates.
- `asset`: the strategy.
- `Depth`: the strategy's worst drawdown inside the window.
- `"Volatility (Ann)"`: annualized standard deviation of its returns in the window.
- `"Time to Trough"`: periods from the peak to the strategy's own wealth low
  inside the benchmark's peak-to-trough window.
- `"Time to Recovery"`: periods from the peak until its wealth is back at its
  pre-episode level, after first falling below it inside the window. The
  recovery may come after the benchmark trough. 0 if it never trades below
  that level inside the window; missing if it went below and has not
  recovered by the end of the sample.
- `"Periods Underwater"`: periods from the peak through the benchmark trough
  with wealth below the pre-episode level.

The window covers only dates of the benchmark episode: when the episode
starts at the benchmark's first return, strategy returns before that date are
ignored. A strategy with no returns inside the window is missing in every
numeric column. `benchmark` is a vector lined up with the rows of `returns`,
or a table matched by date.
"""
function compare_drawdowns(returns::AbstractDataFrame, benchmark; n::Integer = 5, periods_per_year = nothing)
    p = _panel(returns)
    b = _bench(benchmark, p)
    bench_dates = benchmark isa AbstractDataFrame ? _panel(benchmark; name = "benchmark").dates : p.dates
    p.dates === nothing && throw(ArgumentError("compare_drawdowns needs dates: give the table a Date column"))
    ppy = _ppy(periods_per_year, bench_dates === nothing ? p.dates : bench_dates)
    T = eltype(p.dates)
    out = DataFrame("Peak" => T[], "Trough" => T[], "asset" => String[], "Depth" => Union{Missing, Float64}[],
                    "Volatility (Ann)" => Union{Missing, Float64}[], "Time to Trough" => Union{Missing, Float64}[],
                    "Time to Recovery" => Union{Missing, Float64}[], "Periods Underwater" => Union{Missing, Float64}[])
    episodes = _episode_bounds(_series_drawdowns(b))
    isempty(episodes) && return out
    episodes = first(sort(episodes; by = ep -> ep.depth), n)
    for ep in episodes
        for (j, name) in enumerate(p.assets)
            c = p.values[:, j]
            post_rows = ep.inception ? findall(i -> !isnan(c[i]) && i >= ep.peak, eachindex(c)) :
                                       findall(i -> !isnan(c[i]) && i > ep.peak, eachindex(c))
            post = c[post_rows]
            in_window = post_rows .<= ep.trough
            episode_returns = post[in_window]
            depth = vol = ttt = ttr = under = NaN
            if !isempty(episode_returns)
                depth = minimum(_series_drawdowns(episode_returns))
                length(episode_returns) > 1 && (vol = _nanstd(episode_returns, 1) * sqrt(ppy))
                wealth = _cumwealth(post)
                wealth_episode = wealth[in_window]
                ttt = Float64(argmin(wealth_episode))
                underwater = wealth_episode .< 1.0
                under = Float64(count(underwater))
                if !any(underwater)
                    ttr = 0.0
                else
                    breach = findfirst(underwater)
                    rec = findfirst(>=(1.0), view(wealth, breach:length(wealth)))
                    rec === nothing || (ttr = Float64(breach + rec - 1))
                end
            end
            push!(out, (p.dates[ep.peak], p.dates[ep.trough], name, _out(depth), _out(vol),
                        _out(ttt), _out(ttr), _out(under)))
        end
    end
    return out
end

function _pivot_comparison(comparison::DataFrame, field::AbstractString, assets)
    ranges = String[]
    keys = Tuple[]
    for g in groupby(comparison, ["Peak", "Trough"]; sort = false)
        push!(keys, (g[1, "Peak"], g[1, "Trough"]))
    end
    order = sortperm(keys; by = k -> _ymd(k[1]))
    out = DataFrame("Date Range" => String[_ymd(keys[i][1]) * " to " * _ymd(keys[i][2]) for i in order])
    for name in assets
        vals = Union{Missing, Float64}[]
        for i in order
            row = findfirst(r -> r.Peak == keys[i][1] && r.asset == name, eachrow(comparison))
            push!(vals, row === nothing ? missing : comparison[row, field])
        end
        out[!, name] = vals
    end
    return out
end

"""
    drawdowns_table(returns, benchmark; n=5) -> DataFrame

Strategy drawdown depths during the benchmark's `n` worst drawdowns: one row
per benchmark window, labelled `"YYYY-MM-DD to YYYY-MM-DD"` (peak to trough)
in the `"Date Range"` column and sorted by peak date, one column per strategy
holding its worst drawdown inside that window. No rows when the benchmark
never went underwater. A compact reshape of [`compare_drawdowns`](@ref).
"""
function drawdowns_table(returns::AbstractDataFrame, benchmark; n::Integer = 5)
    assets = _panel(returns).assets
    return _pivot_comparison(compare_drawdowns(returns, benchmark; n), "Depth", assets)
end

"""
    time_to_recovery_table(returns, benchmark; n=5) -> DataFrame

Periods each strategy took to return to its pre-episode wealth during the
benchmark's `n` worst drawdowns, laid out as [`drawdowns_table`](@ref). 0 means
the strategy never went below that level inside the benchmark's peak-to-trough
window; missing means it went under and has not recovered, or has no returns
inside the window.
"""
function time_to_recovery_table(returns::AbstractDataFrame, benchmark; n::Integer = 5)
    assets = _panel(returns).assets
    return _pivot_comparison(compare_drawdowns(returns, benchmark; n), "Time to Recovery", assets)
end

function _average_drawdown(p::Panel)
    return _per_column(p) do c
        dd = _series_drawdowns(collect(c))
        m = _nanmean([d < 0 ? d : NaN for d in dd])
        isnan(m) ? 0.0 : m
    end
end

"""
    average_drawdown(returns)

Mean drawdown over the underwater periods only (drawdown below zero). 0.0 for
a series that was never underwater.
"""
function average_drawdown end
@_per_asset average_drawdown "average_drawdown" _average_drawdown

function _average_drawdown_duration(p::Panel)
    return _per_column(p) do c
        dd = _series_drawdowns(collect(c))
        sizes = Dict{Int, Int}()
        period = 0
        for d in dd
            d == 0 && (period += 1)
            d < 0 && (sizes[period] = get(sizes, period, 0) + 1)
        end
        isempty(sizes) ? 0.0 : mean(values(sizes))
    end
end

"""
    average_drawdown_duration(returns)

Mean number of periods spent underwater per drawdown episode (peak to
recovery). 0.0 for a series that was never underwater.
"""
function average_drawdown_duration end
@_per_asset average_drawdown_duration "average_drawdown_duration" _average_drawdown_duration

_ulcer_index(p::Panel) = _per_column(c -> sqrt(_nanmean(_series_drawdowns(collect(c)) .^ 2)), p)

"""
    ulcer_index(returns)

Ulcer Index (Peter Martin): the root-mean-square drawdown,
`sqrt(mean(D_t^2))`, peaks included. Unlike [`max_drawdown`](@ref) it
penalizes both the depth and the duration of drawdowns. On the decimal scale
of [`to_drawdowns`](@ref).
"""
function ulcer_index end
@_per_asset ulcer_index "ulcer_index" _ulcer_index
