using Alphalytics
using DataFrames
using Dates
using Statistics
using Test

const AL = Alphalytics

include("helpers.jl")

@testset "Alphalytics" begin
    include("test_utils.jl")
    include("test_api.jl")
    include("test_metrics.jl")
    include("test_risk.jl")
    include("test_ratios.jl")
    include("test_relative.jl")
    include("test_capm.jl")
    include("test_aggregators.jl")
    include("test_rolling.jl")
    include("test_factors.jl")
    include("test_portfolio.jl")
end
