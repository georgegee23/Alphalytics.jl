# Forward returns: what a factor value known at t is scored against.

"""Forward returns of each column of `M` over `periods` rows, labelled at the start (NaN = none)."""
function _forward(M::AbstractMatrix{Float64}, periods::Int)
    n, k = size(M)
    out = fill(NaN, n, k)
    for j in 1:k, t in 1:(n - periods)
        if periods == 1
            r = M[t + 1, j]
            out[t, j] = r <= -1 ? -1.0 : r
            continue
        end
        total = 0.0
        wiped = false
        gap = false
        for s in (t + 1):(t + periods)
            r = M[s, j]
            if isnan(r)
                gap = true
                break
            elseif r <= -1
                wiped = true
            else
                total += log1p(r)
            end
        end
        out[t, j] = gap ? NaN : (wiped ? -1.0 : expm1(total))
    end
    return out
end

"""
    forward_returns(returns, periods=1)

Compounded return over the next `periods` rows, labelled at the start.

The value at date t is `prod(1 + r[t+1 .. t+periods]) - 1`: the return earned by
holding from the close of t. A factor value known at t is scored against it
without any further shifting.

A window with a missing return is missing, as is a window that runs past the
last row, so a gap is never compounded as a 0% period. A return of -100% or
worse inside the window makes it -1.

`returns` is a table (dates × assets) or a vector; the result has the same
shape. `periods` must be a positive integer.
"""
function forward_returns(returns::AbstractDataFrame, periods = 1)
    p = _panel(returns)
    k = _check_positive_int(periods, "periods")
    return _timeframe(p, p.assets, _forward(p.values, k))
end

function forward_returns(returns::AbstractVector, periods = 1)
    k = _check_positive_int(periods, "periods")
    return _outvec(vec(_forward(reshape(_tofloat(returns), :, 1), k)))
end
