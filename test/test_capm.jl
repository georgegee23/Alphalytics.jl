# Port of tests/test_capm.py: beta, CAPM, rolling beta.

@testset "beta" begin
    result = beta(returns_df(), benchmark_series())
    @test result isa DataFrame
    @test nrow(result) == 2
    @test !any(ismissing, result.beta)
    # A flat benchmark has no beta.
    @test all(ismissing, beta(returns_df(), bench_frame(monthly_index(), fill(0.005, 36))).beta)
    one = frame(monthly_index()[1:1], "A" => [0.01])
    @test all(ismissing, beta(one, bench_frame(monthly_index()[1:1], [0.02])).beta)
    @test approx(val(beta(beta_gap_returns(), beta_gap_benchmark()), "A", "beta"), 1.4)
    @test_throws ArgumentError beta(returns_df(), bench_frame(month_ends("2000-01-31", 36), fill(0.01, 36)))
end

@testset "bull_bear_beta" begin
    result = bull_bear_beta(returns_df(), benchmark_series())
    @test result isa DataFrame
    @test issubset(["Bull Beta", "Bear Beta"], names(result))
    @test_throws MethodError bull_bear_beta(RETURNS_A, benchmark_series())
    @test_throws ArgumentError bull_bear_beta(returns_df(), returns_df())
end

@testset "capm_table" begin
    result = capm_table(returns_df(), benchmark_series(); periods_per_year = 12)
    @test result isa DataFrame
    @test issubset(["Beta", "Annualized Alpha"], names(result))
    @test nrow(result) == 2
    @test all(ismissing, capm_table(returns_df(), flat_benchmark(); periods_per_year = 12).Beta)
    @test capm_table(returns_df(); periods_per_year = 12) isa DataFrame
    @test_throws ArgumentError capm_table(DataFrame("Date" => Date[], "A" => Float64[]))
end

@testset "rolling_beta" begin
    result = rolling_beta(returns_df(), benchmark_series(); window = 12)
    @test result isa DataFrame
    @test names(result)[2:end] == ["StratA", "StratB"]
    flat = rolling_beta(returns_df(), flat_benchmark(); window = 12)
    @test all(ismissing, Matrix(flat[:, ["StratA", "StratB"]]))

    idx = month_ends("2020-01-31", 6)
    b = [0.01, -0.02, 0.03, -0.01, 0.02, 0.04]
    s = allowmissing(1.5 .* b)
    s[3] = missing
    result = rolling_beta(frame(idx, "S" => s), bench_frame(idx, b; name = "B"); window = 3)
    @test approx(result.S[end], 1.5)
    @test ismissing(rowval(result, "Date", idx[4], "S"))
end
