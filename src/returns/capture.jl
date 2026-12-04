# Capture ratios: how much of the benchmark's up and down markets a strategy takes.

"""
Geometric capture of one strategy, paired with the benchmark on its own dates.
A return at or below -100% makes the log-return undefined: NaN.
"""
function _geometric_capture_one(s, b, direction::Symbol)
    n = 0
    ls = 0.0
    lb = 0.0
    wiped = false
    for i in eachindex(s, b)
        (isnan(s[i]) || isnan(b[i])) && continue
        (direction === :down ? b[i] < 0 : b[i] > 0) || continue
        n += 1
        if s[i] <= -1 || b[i] <= -1
            wiped = true
        else
            ls += log1p(s[i])
            lb += log1p(b[i])
        end
    end
    (n == 0 || wiped) && return NaN
    port = exp(ls / n) - 1
    bench = exp(lb / n) - 1
    return bench == 0 ? NaN : port / bench
end

_overall_capture_one(up, down) = (isnan(down) || down <= 0) ? NaN : up / down

function _capture_values(p::Panel, b)
    up = [_geometric_capture_one(view(p.values, :, j), b, :up) for j in 1:size(p, 2)]
    down = [_geometric_capture_one(view(p.values, :, j), b, :down) for j in 1:size(p, 2)]
    return up, down
end

function _tail_capture_one(s, b, upper, lower)
    keep = [!isnan(s[i]) && !isnan(b[i]) for i in eachindex(s, b)]
    ss = s[keep]
    bb = b[keep]
    isempty(bb) && return NaN
    sorted = sort(bb)
    q_up = _pd_quantile(sorted, upper)
    q_lo = _pd_quantile(sorted, lower)
    up = bb .>= q_up
    lo = bb .<= q_lo
    (any(up) && any(lo)) || return NaN
    bench_up = sum(bb[up]) / count(up)
    bench_lo = sum(bb[lo]) / count(lo)
    (bench_up == 0 || bench_lo == 0) && return NaN
    up_capture = (sum(ss[up]) / count(up)) / bench_up
    lo_capture = (sum(ss[lo]) / count(lo)) / bench_lo
    return lo_capture == 0 ? NaN : up_capture / lo_capture
end

# Table method: one value per strategy in column `name`; vector method: a scalar.
macro _vs_benchmark(fname, name, kernel)
    quote
        function $(esc(fname))(returns::AbstractDataFrame, benchmark; kwargs...)
            p = _panel(returns)
            b = _bench(benchmark, p)
            return _asset_table(p.assets, $name => [$(esc(kernel))(view(p.values, :, j), b; kwargs...)
                                                     for j in 1:size(p, 2)])
        end
        function $(esc(fname))(returns::AbstractVector, benchmark::AbstractVector; kwargs...)
            return _out($(esc(kernel))(_tofloat(returns), _bench(benchmark, returns); kwargs...))
        end
    end
end

_up_capture(s, b) = _geometric_capture_one(s, b, :up)
_down_capture(s, b) = _geometric_capture_one(s, b, :down)
_capture_spread(s, b) = _up_capture(s, b) - _down_capture(s, b)
_overall_capture(s, b) = _overall_capture_one(_up_capture(s, b), _down_capture(s, b))
_tail_capture_ratio(s, b; upper::Real = 0.9, lower::Real = 0.1) = _tail_capture_one(s, b, upper, lower)

"""
    up_capture(returns, benchmark)

Up capture ratio, geometric mean method: over the periods where the benchmark
is positive, the strategy's geometric-mean return over the benchmark's (1.05
is 105%). Each strategy is paired with the benchmark on its own dates. Missing
with no up periods or a return at or below -100%.
"""
function up_capture end
@_vs_benchmark up_capture "up_capture" _up_capture

"""
    down_capture(returns, benchmark)

Down capture ratio, geometric mean method: as [`up_capture`](@ref) over the
periods where the benchmark is negative.
"""
function down_capture end
@_vs_benchmark down_capture "down_capture" _down_capture

"""
    capture_spread(returns, benchmark)

Up capture minus down capture. Positive: the strategy takes more of the
rallies than of the declines.
"""
function capture_spread end
@_vs_benchmark capture_spread "capture_spread" _capture_spread

"""
    overall_capture(returns, benchmark)

Up capture over down capture. Above 1, the strategy keeps more of the
benchmark's rallies than of its declines. Missing when the down capture is
zero or negative (the strategy did not lose in down markets): dividing by it
would flip the sign and rank the best defensive profiles as the worst; compare
those with [`capture_spread`](@ref).
"""
function overall_capture end
@_vs_benchmark overall_capture "overall_capture" _overall_capture

"""
    tail_capture_ratio(returns, benchmark; upper=0.9, lower=0.1)

Ratio of upper-tail to lower-tail capture, each the strategy's mean over the
benchmark's mean in the same benchmark-tail regime:

    Tail Up Capture   = E[r | b >= q_upper] / E[b | b >= q_upper]
    Tail Down Capture = E[r | b <= q_lower] / E[b | b <= q_lower]
    Tail Capture      = Tail Up Capture / Tail Down Capture

Above 1 is favourable tail asymmetry; the benchmark against itself is 1.
Missing when either tail is empty or a denominator is zero.
"""
function tail_capture_ratio end
@_vs_benchmark tail_capture_ratio "tail_capture_ratio" _tail_capture_ratio

"""
    capture_table(returns, benchmark) -> DataFrame

Up capture, down capture, overall capture and spread for each strategy, in the
columns `"Up Capture"`, `"Down Capture"`, `"Overall Capture"` and `"Spread"`.
Overall capture is missing when down capture is zero or negative; use Spread
to compare those strategies.
"""
function capture_table(returns::AbstractDataFrame, benchmark)
    p = _panel(returns)
    b = _bench(benchmark, p)
    up, down = _capture_values(p, b)
    return _asset_table(p.assets, "Up Capture" => up, "Down Capture" => down,
                        "Overall Capture" => _overall_capture_one.(up, down), "Spread" => up .- down)
end
