# Statistics with pandas / NumPy / SciPy conventions, on Float64 vectors where
# NaN is an absent value. Each one follows the arithmetic of the Python
# function it stands in for, so results agree to floating-point tolerance and
# threshold decisions (quantile cut points, ties) agree exactly.

_finite(v) = filter(!isnan, v)

function _nanmean(v)
    s = 0.0
    n = 0
    for x in v
        isnan(x) && continue
        s += x
        n += 1
    end
    return n == 0 ? NaN : s / n
end

_nansum(v) = sum((x for x in v if !isnan(x)); init = 0.0)

function _nanvar(v, ddof::Integer = 1)
    x = _finite(v)
    n = length(x)
    n - ddof <= 0 && return NaN
    m = sum(x) / n
    return sum(abs2(m - xi) for xi in x) / (n - ddof)
end

_nanstd(v, ddof::Integer = 1) = sqrt(_nanvar(v, ddof))

function _nanmin(v)
    m = NaN
    for x in v
        isnan(x) && continue
        m = isnan(m) ? x : min(m, x)
    end
    return m
end

function _nanmax(v)
    m = NaN
    for x in v
        isnan(x) && continue
        m = isnan(m) ? x : max(m, x)
    end
    return m
end

_isclose0(x, atol) = abs(x) <= atol

"""`log1p(x)` as NumPy computes it: NaN below -1 (and -Inf at -1), where Julia throws."""
_log1p(x::Real) = x < -1 ? NaN : log1p(x)

"""
`base^e` as NumPy computes it: NaN for a negative base and a fractional
exponent, where Julia throws. A growth factor below 0 (a loss of more than
100%) has no annualized return; a growth factor of exactly 0 gives -1.
"""
_pow(base::Real, e::Real) = base < 0 && !isinteger(e) ? NaN : float(base)^e

"""
`Series.quantile(q)` on sorted finite values: NumPy's linear method, with the
probability passed through pandas' `q * 100 / 100` round trip.
"""
function _pd_quantile(sorted::AbstractVector{Float64}, q::Real)
    n = length(sorted)
    n == 0 && return NaN
    qq = (Float64(q) * 100.0) / 100.0
    vi = (n - 1) * qq
    vi >= n - 1 && return sorted[end]
    vi < 0 && return sorted[1]
    lo = floor(vi)
    g = vi - lo
    a = sorted[Int(lo) + 1]
    b = sorted[Int(lo) + 2]
    d = b - a
    return g >= 0.5 ? b - d * (1 - g) : a + d * g
end

_quantile_of(v, q) = _pd_quantile(sort(_finite(v)), q)

"""pandas `Series.skew()`: the adjusted Fisher-Pearson coefficient (G1)."""
function _pd_skew(v)
    x = _finite(v)
    n = length(x)
    n < 3 && return NaN
    m = sum(x) / n
    adj = x .- m
    m2 = sum(adj .^ 2)
    m3 = sum(adj .^ 2 .* adj)
    m2 = abs(m2) < 1e-14 ? 0.0 : m2
    m3 = abs(m3) < 1e-14 ? 0.0 : m3
    m2 == 0 && return 0.0
    return (n * (n - 1)^0.5 / (n - 2)) * (m3 / m2^1.5)
end

"""pandas `Series.kurt()`: the adjusted excess kurtosis (G2)."""
function _pd_kurt(v)
    x = _finite(v)
    n = length(x)
    n < 4 && return NaN
    m = sum(x) / n
    adj2 = (x .- m) .^ 2
    m2 = sum(adj2)
    m4 = sum(adj2 .^ 2)
    adj = 3 * (n - 1)^2 / ((n - 2) * (n - 3))
    numerator = n * (n + 1) * (n - 1) * m4
    denominator = (n - 2) * (n - 3) * m2^2
    numerator = abs(numerator) < 1e-14 ? 0.0 : numerator
    denominator = abs(denominator) < 1e-14 ? 0.0 : denominator
    denominator == 0 && return 0.0
    return numerator / denominator - adj
end

"""`scipy.stats.skew` with its default `bias=True`."""
function _sp_skew(x)
    n = length(x)
    m = sum(x) / n
    m2 = sum(abs2(xi - m) for xi in x) / n
    m3 = sum((xi - m)^3 for xi in x) / n
    return m3 / m2^1.5
end

"""`scipy.stats.kurtosis` with its defaults: Fisher (excess), `bias=True`."""
function _sp_kurtosis(x)
    n = length(x)
    m = sum(x) / n
    m2 = sum(abs2(xi - m) for xi in x) / n
    m4 = sum((xi - m)^4 for xi in x) / n
    return m4 / m2^2 - 3
end

# ------------------------------------------------------------------ correlation

"""
Pearson correlation over the pairs where both are present, as pandas' vectorized
`corrwith`: `sum(dx * dy) / ((n - 1) * std(x) * std(y))`. NaN with fewer than two
pairs or a constant side.
"""
function _pearson(x, y)
    n = 0
    sx = 0.0
    sy = 0.0
    for i in eachindex(x, y)
        (isnan(x[i]) || isnan(y[i])) && continue
        n += 1
        sx += x[i]
        sy += y[i]
    end
    n < 2 && return NaN
    mx = sx / n
    my = sy / n
    num = 0.0
    vx = 0.0
    vy = 0.0
    xmin = Inf; xmax = -Inf; ymin = Inf; ymax = -Inf
    for i in eachindex(x, y)
        (isnan(x[i]) || isnan(y[i])) && continue
        dx = x[i] - mx
        dy = y[i] - my
        num += dx * dy
        vx += dx * dx
        vy += dy * dy
        xmin = min(xmin, x[i]); xmax = max(xmax, x[i])
        ymin = min(ymin, y[i]); ymax = max(ymax, y[i])
    end
    (xmin == xmax || ymin == ymax) && return NaN
    dom = (n - 1) * sqrt(vx / (n - 1)) * sqrt(vy / (n - 1))
    return num / dom
end

function _pairs(x, y)
    keep = [!isnan(x[i]) && !isnan(y[i]) for i in eachindex(x, y)]
    return x[keep], y[keep]
end

"""
Pearson correlation of two complete vectors as `np.corrcoef(a, b)[1, 0]`: the
covariance and variances scaled by `1 / (n - 1)`, then divided by each standard
deviation in turn. On ranks every sum is exact, so the result is bit-for-bit
NumPy's (ties between correlations then agree too). NaN when either is constant.
"""
function _corr_complete(a, b)
    n = length(a)
    ma = sum(a) / n
    mb = sum(b) / n
    sab = 0.0; saa = 0.0; sbb = 0.0
    for i in 1:n
        da = a[i] - ma
        db = b[i] - mb
        sab += da * db
        saa += da * da
        sbb += db * db
    end
    (saa == 0 || sbb == 0) && return NaN
    scale = 1.0 / (n - 1)
    r = (sab * scale / sqrt(sbb * scale)) / sqrt(saa * scale)
    return clamp(r, -1.0, 1.0)
end

"""Spearman rank correlation over the complete pairs (`scipy.stats.spearmanr`)."""
function _spearman(x, y)
    a, b = _pairs(x, y)
    length(a) < 2 && return NaN
    (minimum(a) == maximum(a) || minimum(b) == maximum(b)) && return NaN
    return _corr_complete(tiedrank(a), tiedrank(b))
end

"""
Kendall's tau-b over the complete pairs, with `scipy.stats.kendalltau`'s
arithmetic: `(C - D) / sqrt(n0 - n1) / sqrt(n0 - n2)` from exact pair counts.

O(n log n) (Knight's algorithm): sorted by (x, y), the discordant pairs are the
strict inversions of y, counted by a merge sort; the tied pairs come from runs
of equal values. Then C - D = n0 - xties - yties + joint ties - 2D, as in SciPy.
"""
function _kendall(x, y)
    a, b = _pairs(x, y)
    n = length(a)
    n < 2 && return NaN
    (minimum(a) == maximum(a) || minimum(b) == maximum(b)) && return NaN
    a .+= 0.0  # -0.0 == 0.0 is one value: keep it one in the sort
    b .+= 0.0
    order = sortperm(collect(zip(a, b)))
    as, bs = a[order], b[order]
    xtie = _tied_pairs(i -> as[i] == as[i - 1], n)
    ntie = _tied_pairs(i -> as[i] == as[i - 1] && bs[i] == bs[i - 1], n)
    sorted_b = sort(b)
    ytie = _tied_pairs(i -> sorted_b[i] == sorted_b[i - 1], n)
    dis = _count_inversions!(bs, similar(bs), 1, n)
    total = n * (n - 1) ÷ 2
    net = total - xtie - ytie + ntie - 2 * dis  # concordant minus discordant pairs
    tau = net / sqrt(total - xtie) / sqrt(total - ytie)
    return clamp(tau, -1.0, 1.0)
end

"""Pairs within runs of equal values in sorted order: `same(i)` says item i equals item i - 1."""
function _tied_pairs(same, n::Int)
    total = 0
    run = 1
    for i in 2:n
        if same(i)
            run += 1
        else
            total += run * (run - 1) ÷ 2
            run = 1
        end
    end
    return total + run * (run - 1) ÷ 2
end

"""Strict inversions (i < j, v[i] > v[j]) of `v[lo:hi]`, which it sorts (merge sort, `buf` as scratch)."""
function _count_inversions!(v::Vector{Float64}, buf::Vector{Float64}, lo::Int, hi::Int)
    hi <= lo && return 0
    mid = (lo + hi) >>> 1
    inversions = _count_inversions!(v, buf, lo, mid) + _count_inversions!(v, buf, mid + 1, hi)
    i, j, k = lo, mid + 1, lo
    @inbounds while i <= mid && j <= hi
        if v[j] < v[i]
            buf[k] = v[j]
            inversions += mid - i + 1
            j += 1
        else
            buf[k] = v[i]
            i += 1
        end
        k += 1
    end
    @inbounds while i <= mid
        buf[k] = v[i]
        i += 1
        k += 1
    end
    @inbounds while j <= hi
        buf[k] = v[j]
        j += 1
        k += 1
    end
    copyto!(v, lo, buf, lo, hi - lo + 1)
    return inversions
end

function _correlation(x, y, method::Symbol)
    method === :spearman && return _spearman(x, y)
    method === :pearson && return _pearson(x, y)
    method === :kendall && return _kendall(x, y)
    throw(ArgumentError("method must be one of (:spearman, :pearson, :kendall), got :$method"))
end

# ------------------------------------------------------------------ tests

const _ALTERNATIVES = (:two_sided, :greater, :less)

function _alternative(alt)
    a = _symbol(alt)
    a in _ALTERNATIVES ||
        throw(ArgumentError("alternative must be one of $(_ALTERNATIVES), got $(repr(alt))"))
    return a
end

"""p-value of a t statistic with `df` degrees of freedom."""
function _t_pvalue(t, df, alternative::Symbol)
    d = TDist(df)
    alternative === :greater && return ccdf(d, t)
    alternative === :less && return cdf(d, t)
    return 2 * ccdf(d, abs(t))
end

"""`scipy.stats.binomtest(k, n, p).pvalue`."""
function _binom_pvalue(k::Integer, n::Integer, alternative::Symbol; p::Float64 = 0.5)
    B = Binomial(n, p)
    alternative === :less && return cdf(B, k)
    alternative === :greater && return ccdf(B, k - 1)
    pmf(x) = exp(logpdf(B, x))
    d = pmf(k)
    rerr = 1 + 1e-7
    if k == p * n
        return 1.0
    elseif k < p * n
        # first i >= mode with pmf(i) <= d * rerr, searching from the mode up
        lo = Int(ceil(p * n)); hi = n
        ix = _binsearch(x -> -pmf(x), -d * rerr, lo, hi)
        y = n - ix + Int(d * rerr == pmf(ix))
        pval = cdf(B, k) + ccdf(B, n - y)
    else
        lo = 0; hi = Int(floor(p * n))
        ix = _binsearch(pmf, d * rerr, lo, hi)
        y = ix + 1
        pval = cdf(B, y - 1) + ccdf(B, k - 1)
    end
    return min(1.0, pval)
end

# SciPy's _binary_search_for_binom_tst: the i in [lo, hi] with a(i) <= d < a(i + 1).
function _binsearch(a, d, lo, hi)
    while lo < hi
        mid = lo + (hi - lo) ÷ 2
        midval = a(mid)
        if midval < d
            lo = mid + 1
        elseif midval > d
            hi = mid - 1
        else
            return mid
        end
    end
    return a(lo) <= d ? lo : lo - 1
end

"""Exact null distribution of the signed-rank statistic for `n` observations."""
function _wilcoxon_pmf(n::Integer)
    c = [1.0]
    for k in 1:n
        prev = c
        c = zeros(k * (k + 1) ÷ 2 + 1)
        m = length(prev)
        c[1:m] .+= prev .* 0.5
        c[end-m+1:end] .+= prev .* 0.5
    end
    return c
end

"""
`scipy.stats.wilcoxon(x, alternative=...)` p-value with SciPy's defaults:
zeros dropped (`zero_method="wilcox"`), no continuity correction, and
`method="auto"`: exact for 50 or fewer observations without ties or zeros,
an exact sign-flip permutation test for 13 or fewer with ties or zeros, and
the normal approximation (tie-corrected) otherwise.
"""
function _wilcoxon_pvalue(x::AbstractVector{Float64}, alternative::Symbol)
    n_total = length(x)
    n_total == 0 && return NaN
    nonzero = filter(!=(0.0), x)
    n_zero = n_total - length(nonzero)
    count = length(nonzero)
    absd = abs.(nonzero)
    r = tiedrank(absd)
    r_plus = sum(r[i] for i in eachindex(nonzero) if nonzero[i] > 0; init = 0.0)
    ties = _tie_counts(absd)
    has_ties = any(>(1), ties)
    method = n_total > 50 ? :asymptotic :
             (!(has_ties || n_zero > 0) ? :exact : (n_total <= 13 ? :permutation : :asymptotic))
    if method === :asymptotic
        mn = count * (count + 1.0) * 0.25
        se = count * (count + 1.0) * (2.0 * count + 1.0)
        tie_correct = sum(t^3 - t for t in ties; init = 0.0)
        se = sqrt((se - tie_correct / 2) / 24)
        z = (r_plus - mn) / se
        N = Normal()
        alternative === :less && return cdf(N, z)
        alternative === :greater && return ccdf(N, z)
        return 2 * ccdf(N, abs(z))
    elseif method === :exact
        pmf = _wilcoxon_pmf(count)
        mn = count * (count + 1) / 4
        cdfk(k) = k <= mn ? sum(pmf[1:k+1]) : 1 - sum(pmf[k+2:end])
        sfk(k) = k <= mn ? sum(pmf[k+1:end]) : 1 - sum(pmf[1:k])
        alternative === :less && return cdfk(Int(ceil(r_plus)))
        alternative === :greater && return sfk(Int(floor(r_plus)))
        p = 2 * min(sfk(Int(floor(r_plus))), cdfk(Int(ceil(r_plus))))
        return clamp(p, 0.0, 1.0)
    end
    # Exact permutation test: every sign flip of the n_total observations
    # (zeros, dropped from the statistic, are flipped too, as in SciPy).
    ranks = zeros(n_total)
    j = 0
    for i in 1:n_total
        x[i] == 0 && continue
        j += 1
        ranks[i] = r[j]
    end
    signs = [x[i] > 0 for i in 1:n_total]
    observed = r_plus
    gamma = abs(eps(Float64) * 100 * observed)
    total = 2^n_total
    less = 0
    greater = 0
    for mask in 0:total-1
        stat = 0.0
        for i in 1:n_total
            x[i] == 0 && continue
            positive = ((mask >> (i - 1)) & 1 == 1) ? !signs[i] : signs[i]
            positive && (stat += ranks[i])
        end
        stat <= observed + gamma && (less += 1)
        stat >= observed - gamma && (greater += 1)
    end
    p_less = less / total
    p_greater = greater / total
    alternative === :less && return p_less
    alternative === :greater && return p_greater
    return min(1.0, 2 * min(p_less, p_greater))
end

"""Sizes of the groups of equal values in `v`."""
function _tie_counts(v)
    s = sort(v)
    counts = Int[]
    i = 1
    while i <= length(s)
        j = i
        while j < length(s) && s[j+1] == s[i]
            j += 1
        end
        push!(counts, j - i + 1)
        i = j + 1
    end
    return counts
end
