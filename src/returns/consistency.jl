# Consistency against a benchmark: hit rates and win/loss (payoff) ratios.

function _hit_rate(s, b)
    n = 0
    hits = 0
    for i in eachindex(s, b)
        e = s[i] - b[i]
        isnan(e) && continue
        n += 1
        hits += e > 0
    end
    return n == 0 ? NaN : hits / n
end

function _regime_hit_rate(s, b, regime)
    n = 0
    hits = 0
    any_pair = false
    for i in eachindex(s, b)
        (isnan(s[i]) || isnan(b[i])) && continue
        any_pair = true
        regime(b[i]) || continue
        n += 1
        hits += s[i] - b[i] > 0
    end
    (!any_pair || n == 0) && return NaN
    return hits / n
end

_bull_hit_rate(s, b) = _regime_hit_rate(s, b, >(0))
_bear_hit_rate(s, b) = _regime_hit_rate(s, b, <(0))
_skill_hit_rate(s, b) = _bull_hit_rate(s, b) + _bear_hit_rate(s, b) - 1

"""
    hit_rate(returns, benchmark)

Share of periods in which the strategy beats the benchmark, over the periods
where both have a return.
"""
function hit_rate end
@_vs_benchmark hit_rate "hit_rate" _hit_rate

"""
    bull_hit_rate(returns, benchmark)

Hit rate over the periods where the benchmark rose. Missing with no up periods.
"""
function bull_hit_rate end
@_vs_benchmark bull_hit_rate "bull_hit_rate" _bull_hit_rate

"""
    bear_hit_rate(returns, benchmark)

Hit rate over the periods where the benchmark fell. Missing with no down periods.
"""
function bear_hit_rate end
@_vs_benchmark bear_hit_rate "bear_hit_rate" _bear_hit_rate

"""
    skill_hit_rate(returns, benchmark)

Outperformance consistency net of market direction:
`bull_hit_rate + bear_hit_rate - 1`, from -1 to +1.

A strategy that beats the benchmark in every up and every down period scores
+1; one that never does scores -1. A high-beta fund that wins whenever the
market rises and loses whenever it falls nets 0, despite a flattering overall
hit rate. Each regime is weighted equally, so the result does not drift with
the sample's mix of up and down periods, as [`hit_rate`](@ref) does. Periods
where the benchmark is exactly 0 are in neither regime. This is Youden's J
statistic (sensitivity + specificity - 1) applied to relative returns. Missing
when the sample has no up or no down periods.
"""
function skill_hit_rate end
@_vs_benchmark skill_hit_rate "skill_hit_rate" _skill_hit_rate

"""
    hit_rate_table(returns, benchmark) -> DataFrame

Overall, bull-market, bear-market and skill hit rates of each strategy, in the
columns `"Hit Rate"`, `"Bull Hit Rate"`, `"Bear Hit Rate"` and
`"Skill Hit Rate"`. All are computed on the period common to every strategy
and the benchmark, so the strategies compare. Up and down markets exclude
benchmark periods of exactly 0.
"""
function hit_rate_table(returns::AbstractDataFrame, benchmark)
    p = _panel(returns)
    b = _bench(benchmark, p)
    rows = _complete_rows(p.values, b)
    k = size(p, 2)
    if isempty(rows)
        nan = fill(NaN, k)
        return _asset_table(p.assets, "Hit Rate" => nan, "Bull Hit Rate" => nan, "Bear Hit Rate" => nan,
                            "Skill Hit Rate" => nan)
    end
    share(rs, j) = isempty(rs) ? NaN : count(i -> p.values[i, j] > b[i], rs) / length(rs)
    up = [i for i in rows if b[i] > 0]
    down = [i for i in rows if b[i] < 0]
    overall = [share(rows, j) for j in 1:k]
    bull = [share(up, j) for j in 1:k]
    bear = [share(down, j) for j in 1:k]
    return _asset_table(p.assets, "Hit Rate" => overall, "Bull Hit Rate" => bull, "Bear Hit Rate" => bear,
                        "Skill Hit Rate" => bull .+ bear .- 1)
end

function _win_loss(excess)
    isempty(excess) && return NaN
    wins = filter(>(0), excess)
    losses = filter(<(0), excess)
    (isempty(wins) && isempty(losses)) && return NaN
    avg_win = isempty(wins) ? 0.0 : sum(wins) / length(wins)
    avg_loss = isempty(losses) ? 0.0 : abs(sum(losses) / length(losses))
    avg_loss == 0 && return Inf
    return avg_win / avg_loss
end

function _excess_where(s, b, regime)
    out = Float64[]
    for i in eachindex(s, b)
        regime(b[i]) || continue
        e = s[i] - b[i]
        isnan(e) || push!(out, e)
    end
    return out
end

_win_loss_ratio(s, b) = _win_loss(_excess_where(s, b, x -> true))
_bull_win_loss_ratio(s, b) = _win_loss(_excess_where(s, b, >(0)))
_bear_win_loss_ratio(s, b) = _win_loss(_excess_where(s, b, <(0)))

"""
    win_loss_ratio(returns, benchmark)

Average outperformance over the absolute average underperformance against the
benchmark. `Inf` when the strategy never underperforms; missing when it never
differs from the benchmark.
"""
function win_loss_ratio end
@_vs_benchmark win_loss_ratio "win_loss_ratio" _win_loss_ratio

"""
    bull_win_loss_ratio(returns, benchmark)

[`win_loss_ratio`](@ref) over the periods where the benchmark rose.
"""
function bull_win_loss_ratio end
@_vs_benchmark bull_win_loss_ratio "bull_win_loss_ratio" _bull_win_loss_ratio

"""
    bear_win_loss_ratio(returns, benchmark)

[`win_loss_ratio`](@ref) over the periods where the benchmark fell.
"""
function bear_win_loss_ratio end
@_vs_benchmark bear_win_loss_ratio "bear_win_loss_ratio" _bear_win_loss_ratio
