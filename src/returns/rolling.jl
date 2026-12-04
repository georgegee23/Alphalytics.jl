# Rolling-window versions of the return, risk and benchmark metrics.
#
# Every function here uses the same window rule: a window produces a value
# only when each of its `window` rows has the data the metric needs (the
# strategy's return and, where used, the benchmark's or the MAR). Otherwise it
# is missing. A table in gives a table out, without the rows on which no asset
# has a value (except `rolling_annualized_return` and `rolling_beta`, which
# keep every row). A vector in gives a vector of the same length out.

"""Apply `f` to each full window of `x` (no gap), at the window's last row."""
function _roll(f, x::AbstractVector{Float64}, window::Integer)
    n = length(x)
    out = fill(NaN, n)
    window < 1 && return out
    for t in window:n
        win = view(x, t-window+1:t)
        any(isnan, win) && continue
        out[t] = f(win)
    end
    return out
end

"""Apply `f(xwin, ywin)` to each window where both `x` and `y` are complete."""
function _roll2(f, x::AbstractVector{Float64}, y::AbstractVector{Float64}, window::Integer)
    n = length(x)
    out = fill(NaN, n)
    window < 1 && return out
    for t in window:n
        r = t-window+1:t
        xw = view(x, r)
        yw = view(y, r)
        (any(isnan, xw) || any(isnan, yw)) && continue
        out[t] = f(xw, yw)
    end
    return out
end

"""Standard deviation of a complete window; exactly 0 when every value is equal."""
function _win_std(w, ddof::Integer)
    n = length(w)
    n - ddof <= 0 && return NaN
    minimum(w) == maximum(w) && return 0.0
    m = sum(w) / n
    return sqrt(sum(abs2(m - x) for x in w) / (n - ddof))
end

function _rolling_result(p::Panel, R::AbstractMatrix; drop::Bool = true)
    rows = drop ? _filled_rows(R) : (1:size(R, 1))
    return _timeframe(p, p.assets, R; rows = rows)
end

_columns(f, p::Panel) = reduce(hcat, [f(p.values[:, j]) for j in 1:size(p, 2)]; init = zeros(_rows(p), 0))

"""
    rolling_volatility(returns; window, periods_per_year=nothing, ddof=1)

Annualized rolling volatility: `std(r[t-w+1 .. t]) * sqrt(P)`, the rolling
counterpart of [`annualized_volatility`](@ref).
"""
function rolling_volatility(returns::AbstractDataFrame; window::Integer, periods_per_year = nothing,
                            ddof::Integer = 1)
    p = _panel(returns)
    ppy = _ppy(periods_per_year, p.dates)
    R = _columns(x -> _roll(w -> _win_std(w, ddof), x, window) .* sqrt(ppy), p)
    return _rolling_result(p, R)
end
function rolling_volatility(returns::AbstractVector; window::Integer, periods_per_year = nothing,
                            ddof::Integer = 1, dates = nothing)
    ppy = _ppy(periods_per_year, dates)
    return _outvec(_roll(w -> _win_std(w, ddof), _tofloat(returns), window) .* sqrt(ppy))
end

function _rolling_annualized(x, window, ppy)
    f = ppy / window
    return _roll(w -> (1 + expm1(sum(_log1p, w)))^f - 1, x, window)
end

function _check_rolling_return(window, n)
    window < 1 && throw(ArgumentError("window must be >= 1, got $window"))
    window > n && @warn "window ($window) exceeds the length of returns ($n). Result will be all missing."
end

"""
    rolling_annualized_return(returns; window, periods_per_year=nothing)

Annualized rolling return of simple periodic returns: the compounded return
over each window raised to `periods_per_year / window`. Every row is kept;
the first `window - 1` are missing, as is a window holding a return below -100%.
Warns when `window` exceeds the length of the data.
"""
function rolling_annualized_return(returns::AbstractDataFrame; window::Integer, periods_per_year = nothing)
    p = _panel(returns)
    _check_rolling_return(window, _rows(p))
    ppy = _ppy(periods_per_year, p.dates)
    ppy <= 0 && throw(ArgumentError("periods_per_year must be positive, got $ppy"))
    return _rolling_result(p, _columns(x -> _rolling_annualized(x, window, ppy), p); drop = false)
end
function rolling_annualized_return(returns::AbstractVector; window::Integer, periods_per_year = nothing,
                                   dates = nothing)
    _check_rolling_return(window, length(returns))
    ppy = _ppy(periods_per_year, dates)
    ppy <= 0 && throw(ArgumentError("periods_per_year must be positive, got $ppy"))
    return _outvec(_rolling_annualized(_tofloat(returns), window, ppy))
end

function _rolling_beta(x, b, window)
    return _roll2(x, b, window) do xw, bw
        n = length(bw)
        mb = sum(bw) / n
        var_b = minimum(bw) == maximum(bw) ? 0.0 : sum(abs2(v - mb) for v in bw) / (n - 1)
        _isclose0(var_b, 1e-15) && return NaN
        mx = sum(xw) / n
        cov = sum((xw[i] - mx) * (bw[i] - mb) for i in 1:n) / (n - 1)
        cov / var_b
    end
end

"""
    rolling_beta(returns, benchmark; window=12)

Rolling beta, `Cov(R, B) / Var(B)` with sample statistics, over each window.

The window stays on the original calendar: a missing row is not dropped
before the roll, so it cannot pull a later return into an earlier window. A
window with fewer than `window` paired observations, or a flat benchmark, is
missing. Every row is kept.
"""
function rolling_beta(returns::AbstractDataFrame, benchmark; window::Integer = 12)
    p = _panel(returns)
    b = _bench(benchmark, p)
    return _rolling_result(p, _columns(x -> _rolling_beta(x, b, window), p); drop = false)
end
rolling_beta(returns::AbstractVector, benchmark::AbstractVector; window::Integer = 12) =
    _outvec(_rolling_beta(_tofloat(returns), _bench(benchmark, returns), window))

function _active(x, b, window, ppy, method)
    m = _symbol(method)
    if m === :arithmetic
        return _roll(w -> sum(w) / length(w), x .- b, window) .* ppy
    elseif m === :geometric
        f = ppy / window
        geo(v) = _roll(w -> exp(sum(_log1p, w))^f - 1, v, window)
        return geo(x) .- geo(b)
    end
    throw(ArgumentError("method must be :arithmetic or :geometric, got $(repr(method))"))
end

"""
    rolling_active_return(returns, benchmark; window, periods_per_year=nothing, method=:arithmetic)

Rolling annualized active return (strategy minus benchmark).

- `:arithmetic`: the rolling mean of excess returns, times `periods_per_year`.
- `:geometric`: the annualized compound return of each series over the
  window, then differenced.
"""
function rolling_active_return(returns::AbstractDataFrame, benchmark; window::Integer,
                               periods_per_year = nothing, method = :arithmetic)
    p = _panel(returns)
    b = _bench(benchmark, p)
    ppy = _ppy(periods_per_year, p.dates)
    return _rolling_result(p, _columns(x -> _active(x, b, window, ppy, method), p))
end
function rolling_active_return(returns::AbstractVector, benchmark::AbstractVector; window::Integer,
                               periods_per_year = nothing, method = :arithmetic, dates = nothing)
    ppy = _ppy(periods_per_year, dates)
    return _outvec(_active(_tofloat(returns), _bench(benchmark, returns), window, ppy, method))
end

function _tracking(x, b, window, ppy, method)
    m = _symbol(method)
    excess = m === :arithmetic ? x .- b :
             m === :geometric ? (1 .+ x) ./ (1 .+ b) .- 1 :
             throw(ArgumentError("method must be :arithmetic or :geometric, got $(repr(method))"))
    return _roll(w -> _win_std(w, 1), excess, window) .* sqrt(ppy)
end

"""
    rolling_tracking_error(returns, benchmark; window, periods_per_year=nothing, method=:arithmetic)

Rolling annualized tracking error, the standard deviation of active returns
times `sqrt(periods_per_year)`.

- `:arithmetic`: of `r - b`.
- `:geometric`: of the per-period geometric excess `(1 + r) / (1 + b) - 1`.
"""
function rolling_tracking_error(returns::AbstractDataFrame, benchmark; window::Integer,
                                periods_per_year = nothing, method = :arithmetic)
    p = _panel(returns)
    b = _bench(benchmark, p)
    ppy = _ppy(periods_per_year, p.dates)
    return _rolling_result(p, _columns(x -> _tracking(x, b, window, ppy, method), p))
end
function rolling_tracking_error(returns::AbstractVector, benchmark::AbstractVector; window::Integer,
                                periods_per_year = nothing, method = :arithmetic, dates = nothing)
    ppy = _ppy(periods_per_year, dates)
    return _outvec(_tracking(_tofloat(returns), _bench(benchmark, returns), window, ppy, method))
end

function _info_ratio(x, b, window, ppy)
    ir = _active(x, b, window, ppy, :arithmetic) ./ _tracking(x, b, window, ppy, :arithmetic)
    return [isinf(v) ? NaN : v for v in ir]
end

"""
    rolling_information_ratio(returns, benchmark; window, periods_per_year=nothing)

Rolling annualized information ratio: the annualized mean excess return over
the annualized tracking error in each window. Infinite values are missing.
"""
function rolling_information_ratio(returns::AbstractDataFrame, benchmark; window::Integer,
                                   periods_per_year = nothing)
    p = _panel(returns)
    b = _bench(benchmark, p)
    ppy = _ppy(periods_per_year, p.dates)
    return _rolling_result(p, _columns(x -> _info_ratio(x, b, window, ppy), p))
end
function rolling_information_ratio(returns::AbstractVector, benchmark::AbstractVector; window::Integer,
                                   periods_per_year = nothing, dates = nothing)
    ppy = _ppy(periods_per_year, dates)
    return _outvec(_info_ratio(_tofloat(returns), _bench(benchmark, returns), window, ppy))
end

function _hit(x, b, window)
    hits = [isnan(e) ? NaN : Float64(e > 0) for e in x .- b]
    return _roll(w -> sum(w) / length(w), hits, window)
end

"""
    rolling_hit_rate(returns, benchmark; window)

Rolling hit rate (batting average): the share of periods in each window with
a positive excess return. The window stays on the original calendar; a window
with a missing period is missing rather than counting it as a miss.
"""
function rolling_hit_rate(returns::AbstractDataFrame, benchmark; window::Integer)
    p = _panel(returns)
    b = _bench(benchmark, p)
    return _rolling_result(p, _columns(x -> _hit(x, b, window), p))
end
rolling_hit_rate(returns::AbstractVector, benchmark::AbstractVector; window::Integer) =
    _outvec(_hit(_tofloat(returns), _bench(benchmark, returns), window))

function _omega_window(e)
    gains = sum(v -> max(v, 0.0), e)
    losses = sum(v -> max(-v, 0.0), e)
    any(>(0), e) || (gains = 0.0)
    any(<(0), e) || return NaN
    return gains / losses
end

_mar_vector(mar::Real, n) = fill(Float64(mar), n)

"""
    rolling_omega_ratio(returns; mar=0.0, window=36)

Rolling Omega ratio: in each full window, the sum of excess gains over `mar`
divided by the sum of excess losses, as [`omega_ratio`](@ref) on that window.
`mar` is a per-period threshold or a benchmark (a vector lined up with the
rows, or a table matched by date) for a relative Omega. Missing for a window
with a missing return (or MAR) or with no losses.
"""
function rolling_omega_ratio(returns::AbstractDataFrame; mar = 0.0, window::Integer = 36)
    p = _panel(returns)
    m = mar isa Real ? _mar_vector(mar, _rows(p)) : _bench(mar, p; name = "mar")
    return _rolling_result(p, _columns(x -> _roll(_omega_window, x .- m, window), p))
end
function rolling_omega_ratio(returns::AbstractVector; mar = 0.0, window::Integer = 36)
    m = mar isa Real ? _mar_vector(mar, length(returns)) : _bench(mar, returns; name = "mar")
    return _outvec(_roll(_omega_window, _tofloat(returns) .- m, window))
end

function _rolling_geometric_capture(s, b, window, direction::Symbol)
    n = length(s)
    out = fill(NaN, n)
    for t in window:n
        r = t-window+1:t
        any(i -> isnan(s[i]) || isnan(b[i]), r) && continue
        k = 0
        wiped = false
        ls = 0.0
        lb = 0.0
        for i in r
            in_regime = direction === :up ? b[i] > 0 : b[i] < 0
            in_regime || continue
            k += 1
            if s[i] <= -1 || b[i] <= -1
                wiped = true
            else
                ls += log1p(s[i])
                lb += log1p(b[i])
            end
        end
        (k == 0 || wiped) && continue
        geo_s = exp(ls / k) - 1
        geo_b = exp(lb / k) - 1
        out[t] = geo_b == 0 ? NaN : geo_s / geo_b
    end
    return out
end

function _rolling_capture(x, b, window, directions)
    parts = [_rolling_geometric_capture(x, b, window, d) for d in directions]
    return length(parts) == 1 ? parts[1] : parts[1] .- parts[2]
end

for (fname, directions, what) in (
        (:rolling_up_capture, (:up,), "Up"),
        (:rolling_down_capture, (:down,), "Down"),
        (:rolling_capture_spread, (:up, :down), "Spread"))
    @eval begin
        function $fname(returns::AbstractDataFrame, benchmark; window::Integer)
            p = _panel(returns)
            b = _bench(benchmark, p)
            return _rolling_result(p, _columns(x -> _rolling_capture(x, b, window, $directions), p))
        end
        $fname(returns::AbstractVector, benchmark::AbstractVector; window::Integer) =
            _outvec(_rolling_capture(_tofloat(returns), _bench(benchmark, returns), window, $directions))
    end
end

@doc """
    rolling_up_capture(returns, benchmark; window)

Rolling up capture ratio (geometric mean method): within each window, over the
periods where the benchmark is positive, the geometric-mean strategy return
divided by the geometric-mean benchmark return, as [`up_capture`](@ref) on the
window. Missing where a window has a missing return, no up periods, a return
at or below -100%, or a benchmark geometric mean of zero.
""" rolling_up_capture

@doc """
    rolling_down_capture(returns, benchmark; window)

Rolling down capture ratio (geometric mean method), as [`down_capture`](@ref)
on each window: over the periods where the benchmark is negative. Missing
where a window has a missing return, no down periods, a return at or below
-100%, or a benchmark geometric mean of zero.
""" rolling_down_capture

@doc """
    rolling_capture_spread(returns, benchmark; window)

Rolling capture spread: rolling up capture minus rolling down capture. Missing
where either side is.
""" rolling_capture_spread
