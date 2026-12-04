# The v0.2 benchmark suite. Run from the repository root:
#
#     julia --project=benchmark -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
#     JULIA_NUM_THREADS=1 julia --project=benchmark benchmark/benchmarks.jl
#
# Each phase adds the jobs of baseline/v01.jl that it implements, on the same
# data shapes, and compares the warm times with baseline/baseline.md.

using Alphalytics
using BenchmarkTools
using Random

const SUITE = BenchmarkGroup()
SUITE["factors"] = BenchmarkGroup()
SUITE["returns"] = BenchmarkGroup()

"""The panels of baseline/v01.jl as matrices: factor, returns and size (dates × assets)."""
function factor_panel(; T=523, N=5184, seed=1)
    rng = Xoshiro(seed)
    F = Matrix{Union{Missing,Float64}}(randn(rng, T, N))
    F[rand(rng, T, N) .< 0.2] .= missing
    R = Matrix{Union{Missing,Float64}}(0.002 .+ 0.05 .* randn(rng, T, N))
    R[rand(rng, T, N) .< 0.1] .= missing
    V = Matrix{Union{Missing,Float64}}(abs.(randn(rng, T, N)))
    V[ismissing.(F)] .= missing
    return (; F, R, V)
end

"""The daily strategies of baseline/v01.jl: returns (days × strategies) and a benchmark."""
function daily_table(; D=2520, S=500, seed=2)
    rng = Xoshiro(seed)
    B = 0.0003 .+ 0.01 .* randn(rng, D)
    X = 0.8 .* B .+ 0.0002 .+ 0.008 .* randn(rng, D, S)
    return (; X, B)
end

if abspath(PROGRAM_FILE) == @__FILE__
    results = run(SUITE; verbose=true)
    show(stdout, MIME"text/plain"(), results)
    println()
end
