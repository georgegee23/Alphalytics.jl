using Alphalytics
using Aqua
using Dates
using JET
using Test

include(joinpath(@__DIR__, "golden", "golden.jl"))

@testset "Alphalytics" begin
    @testset "Aqua" begin
        Aqua.test_all(Alphalytics)
    end

    @testset "JET" begin
        JET.test_package(Alphalytics; target_modules=(Alphalytics,))
    end

    @testset "Golden data" begin
        cases = Golden.cases()
        @test length(cases) == 218
        for name in Golden.inputs()
            name == "groups_series" && continue
            t = Golden.read_input(name; strings=(name == "groups_frame"))
            @test issorted(t.dates; lt=(<=))
            @test size(t.values) == (length(t.dates), length(t.names))
        end
        @test !isempty(Golden.read_groups_series())
        errors = 0
        for case in cases
            rows = Golden.read_expected(case)
            err = Golden.expected_error(case)
            if err === nothing
                @test all(r -> Golden.value(r.value) isa Union{Float64,Date,String}, rows)
            else
                errors += 1
                @test err in ("ValueError", "TypeError", "InsufficientHistoryError")
            end
        end
        @test errors > 0
    end
end
