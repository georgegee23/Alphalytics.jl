# Port of tests/test_ratios.py: Sharpe, Sortino, Calmar, Martin, STARR, Omega.

@testset "calendar ratios" begin
    dates = month_ends("2020-12-31", 25)
    rets = [NaN; repeat([0.03, -0.01], 12)]
    si = annualized_return_since_inception(rets; dates, annualize = :calendar)
    @test approx(calmar_ratio(rets; dates, annualize = :calendar), si / abs(max_drawdown(rets)))

    rfr = 0.002
    exponent = 24 * 365.25 / 730
    expected = (si - ((1 + rfr)^exponent - 1)) / ulcer_index(rets)
    @test approx(martin_ratio(rets; dates, rfr, annualize = :calendar), expected)
    @test raises(ArgumentError, "calendar") do
        martin_ratio(rets; dates, start = "2020-12-31")
    end
end

@testset "sharpe_ratio" begin
    result = sharpe_ratio(returns_df(); periods_per_year = 12)
    @test result isa DataFrame
    @test nrow(result) == 2
    @test !any(ismissing, result.sharpe_ratio)
    @test sharpe_ratio(RETURNS_A; periods_per_year = 12) isa Float64
    # Zero volatility is missing, not Inf.
    @test all(ismissing, sharpe_ratio(flat_returns(); periods_per_year = 12).sharpe_ratio)
    @test ismissing(sharpe_ratio(fill(0.01, 36); periods_per_year = 12))
    @test sharpe_ratio(SHARPE_POSITIVE; periods_per_year = 12) > 0
end

@testset "sortino_ratio" begin
    result = sortino_ratio(returns_df(); periods_per_year = 12)
    @test result isa DataFrame
    @test !any(ismissing, result.sortino_ratio)
    # No downside periods: missing, not Inf.
    @test all(ismissing, sortino_ratio(positive_only_returns(); periods_per_year = 12).sortino_ratio)
    @test sortino_ratio(RETURNS_A; periods_per_year = 12) isa Float64
end

@testset "calmar_ratio" begin
    @test calmar_ratio(returns_df(); periods_per_year = 12) isa DataFrame
    # Zero maximum drawdown: missing, not Inf.
    @test all(ismissing, calmar_ratio(positive_only_returns(); periods_per_year = 12).calmar_ratio)

    alt = alternating_monthly_returns()
    ann = annualized_return_since_inception(alt; periods_per_year = 12)
    mdd = abs(max_drawdown(alt))
    @test approx(ann, 1.08^6 - 1)
    @test approx(calmar_ratio(alt; periods_per_year = 12), ann / mdd)
    @test approx(martin_ratio(alt; periods_per_year = 12), ann / ulcer_index(alt))
    @test approx(starr(alt; periods_per_year = 12), ann / (abs(cvar(alt)) * sqrt(12)))
end

@testset "omega_ratio" begin
    result = omega_ratio(returns_df())
    @test result isa DataFrame
    @test !any(ismissing, result.omega_ratio)
    @test all(ismissing, omega_ratio(positive_only_returns()).omega_ratio)
    @test ismissing(omega_ratio(ALWAYS_UP))
end
