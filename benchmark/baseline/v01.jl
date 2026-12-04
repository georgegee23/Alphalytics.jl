# Speed baseline for v0.1 (the port). Runs against the v0.1 API only:
#
#     git worktree add ../Alphalytics-v01 v0.1.0
#     julia --project=../Alphalytics-v01 benchmark/baseline/v01.jl
#
# Prints, per job, the first call (compilation included) and the best of three
# warm calls. python.py runs the same jobs in the Python package. The results
# of the run that set the baseline are in baseline.md.

using Alphalytics, DataFrames, Dates, Random

Random.seed!(1)

# A weekly factor panel: 523 dates x 5,184 assets (about ten years of a broad
# equity universe), 20% of factor values and 10% of returns missing.
T, N = 523, 5184
dates = [Date(2016, 11, 6) + Week(i) for i in 0:(T - 1)]
assets = ["A$i" for i in 1:N]
function table(M, dates, names)
    df = DataFrame(M, names)
    insertcols!(df, 1, "Date" => dates)
    return df
end
F = randn(T, N)
F[rand(T, N) .< 0.2] .= NaN
R = 0.002 .+ 0.05 .* randn(T, N)
R[rand(T, N) .< 0.1] .= NaN
V = abs.(randn(T, N))
V[isnan.(F)] .= NaN
f, r, v = table(F, dates, assets), table(R, dates, assets), table(V, dates, assets)
vq = to_quantiles(v, 5)
q = to_quantiles(f, 10)
fs, rs = f[1:30, :], r[1:30, :]

# Daily strategies: 2,520 business days x 500 strategies and a benchmark.
D, S = 2520, 500
days = collect(
    Iterators.take(
        Iterators.filter(d -> dayofweek(d) <= 5, Date(2014, 1, 1):Day(1):Date(2030, 1, 1)),
        D,
    ),
)
B = 0.0003 .+ 0.01 .* randn(D)
X = 0.8 .* B .+ 0.0002 .+ 0.008 .* randn(D, S)
d = table(X, days, ["S$i" for i in 1:S])
b = table(reshape(B, :, 1), days, ["Bench"])

jobs = [
    ("forward_returns 1", () -> forward_returns(r, 1)),
    ("forward_returns 26", () -> forward_returns(r, 26)),
    ("information_coefficient", () -> information_coefficient(f, r)),
    ("ic_summary periods=26", () -> ic_summary(f, r, 26)),
    ("ic_decay max_periods=13", () -> ic_decay(f, r, 13)),
    ("ic_summary groups", () -> ic_summary(f, r; groups=vq)),
    ("to_quantiles 10", () -> to_quantiles(f, 10)),
    ("to_quantiles 10 groups", () -> to_quantiles(f, 10; groups=vq)),
    ("quantile_returns", () -> quantile_returns(q, r)),
    ("long_short_returns holding=4", () -> long_short_returns(q, r; holding=4, cost=0.001)),
    ("factor_rank_autocorrelation", () -> factor_rank_autocorrelation(f)),
    (
        "information_coefficient kendall 30 rows",
        () -> information_coefficient(fs, rs; method=:kendall),
    ),
    ("sharpe_ratio daily", () -> sharpe_ratio(d; periods_per_year=252)),
    ("max_drawdown daily", () -> max_drawdown(d)),
    (
        "rolling_volatility daily window=63",
        () -> rolling_volatility(d; window=63, periods_per_year=252),
    ),
    ("capture_table daily", () -> capture_table(d, b)),
    ("performance_table daily", () -> performance_table(d; periods_per_year=252)),
]

println(rpad("job", 42), lpad("first (s)", 10), lpad("warm (s)", 10))
for (name, job) in jobs
    first = @elapsed job()
    warm = minimum(@elapsed(job()) for _ in 1:3)
    println(
        rpad(name, 42), lpad(round(first; digits=3), 10), lpad(round(warm; digits=3), 10)
    )
end
