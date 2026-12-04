# Port of tests/test_risk.py: volatility and drawdowns.

@testset "annualized_volatility" begin
    result = annualized_volatility(returns_df(); periods_per_year = 12)
    @test result isa DataFrame
    @test all(>(0), result.annualized_volatility)
    @test all(x -> abs(x) < 1e-10, annualized_volatility(flat_returns(); periods_per_year = 12).annualized_volatility)
end

@testset "downside_variance" begin
    result = downside_variance(returns_df())
    @test result isa DataFrame
    @test all(>=(0), result.downside_variance)
    @test all(==(0), downside_variance(positive_only_returns(); mar = 0.0).downside_variance)
    @test ismissing(downside_variance([0.01]; ddof = 1))
    @test downside_variance(RETURNS_A) isa Float64
    @test approx(downside_variance(gapped_downside_returns(); ddof = 0), 0.000325)
end

@testset "drawdowns" begin
    dd = to_drawdowns(returns_df())
    @test all(x -> ismissing(x) || x <= 0, Matrix(dd[:, ["StratA", "StratB"]]))
    @test all(<=(0), max_drawdown(returns_df()).max_drawdown)
    @test all(==(0), max_drawdown(positive_only_returns()).max_drawdown)

    result = top_drawdowns(returns_df()[:, ["Date", "StratA"]]; n = 3, periods_per_year = 12)
    @test result isa DataFrame
    @test nrow(result) <= 3
    @test nrow(top_drawdowns(positive_only_returns(); n = 3, periods_per_year = 12)) == 0
    # A table with several value columns is not a single series.
    @test_throws ArgumentError top_drawdowns(returns_df(); n = 3)

    opening = opening_loss_returns()
    opening_dates = month_ends("2020-01-31", 3)
    @test approx(max_drawdown(opening), -0.505)
    @test approx(top_drawdowns(opening_dates, opening; n = 1, periods_per_year = 12).Depth[1], -0.505)

    idx = month_ends("2020-01-31", 5)
    episodes = top_drawdowns(idx, [0.10, -0.20, NaN, -0.10, 0.50]; n = 5, periods_per_year = 12)
    @test nrow(episodes) == 1
    @test approx(episodes.Depth[1], -0.28)
    @test episodes.Peak[1] == idx[1]
    @test episodes.Trough[1] == idx[4]

    idx = month_ends("2020-01-31", 4)
    series = [0.0, -0.10, -0.20, 0.40]
    vol(df) = df[1, "Volatility (Ann)"]
    inferred = top_drawdowns(idx, series; n = 1)
    @test approx(vol(inferred), vol(top_drawdowns(idx, series; n = 1, periods_per_year = 12)))
    @test !approx(vol(inferred), vol(top_drawdowns(idx, series; n = 1, periods_per_year = 252)))

    t = frame(idx, "A" => [-0.5, 0.1, -0.1, 0.2], "B" => [-0.5, missing, -0.1, 0.2])
    @test isequal(to_drawdowns(t).A, to_drawdowns(t.A))
end

@testset "recovery" begin
    idx = month_ends("2020-01-31", 6)
    bench = bench_frame(idx, [0.0, -0.30, -0.10, 0.05, 0.80, 0.01]; name = "Bench")
    first_value(table) = table[1, 2]

    up = frame(idx, "Up" => fill(0.01, 6))
    @test approx(first_value(time_to_recovery_table(up, bench; n = 1)), 0.0)

    early = frame(idx, "Early" => [0.0, -0.05, 0.10, 0.02, 0.02, 0.01])
    # Feb is the breach (period 1) and March is back above the peak (period 2).
    @test approx(first_value(time_to_recovery_table(early, bench; n = 1)), 2.0)
    @test approx(compare_drawdowns(early, bench; n = 1, periods_per_year = 12).Depth[1], -0.05)

    slow = frame(idx, "Slow" => [0.0, -0.10, 0.0, 0.05, 0.10, 0.01])
    # Breach in Feb, inside the window. Back above the peak in May (period 4).
    @test approx(first_value(time_to_recovery_table(slow, bench; n = 1)), 4.0)

    idx10 = month_ends("2020-01-31", 10)
    bench10 = bench_frame(idx10, [0.0, -0.30, -0.10, 0.05, 0.80, 0.01, 0.01, 0.01, 0.01, 0.01]; name = "Bench")
    # Rises through the benchmark's Feb-Mar decline, then crashes in June.
    late = frame(idx10, "Late" => [0.0, 0.02, 0.02, 0.02, 0.02, -0.40, 0.10, 0.50, 0.10, 0.10])
    @test approx(first_value(time_to_recovery_table(late, bench10; n = 1)), 0.0)

    after = frame(idx, "After" => [missing, missing, missing, 0.01, 0.01, 0.01])
    row = compare_drawdowns(after, bench; n = 1, periods_per_year = 12)[1, :]
    @test ismissing(row.Depth)
    @test ismissing(row["Time to Recovery"])
    @test ismissing(row["Periods Underwater"])

    idx8 = month_ends("2020-01-31", 8)
    # Benchmark starts in April with a loss, so the episode opens at inception.
    bench8 = bench_frame(idx8, [missing, missing, missing, -0.10, -0.05, 0.20, 0.01, 0.01]; name = "Bench")
    older = frame(idx8, "Older" => [-0.30, -0.30, -0.30, 0.01, 0.01, 0.01, 0.01, 0.01])
    row = compare_drawdowns(older, bench8; n = 1, periods_per_year = 12)[1, :]
    @test row.Peak == idx8[4]
    @test approx(row.Depth, 0.0)
    @test approx(row["Time to Recovery"], 0.0)
    @test row["Periods Underwater"] == 0
end

@testset "average drawdown" begin
    @test average_drawdown(returns_df()) isa DataFrame
    @test all(==(0), average_drawdown(positive_only_returns()).average_drawdown)
    @test average_drawdown_duration(returns_df()) isa DataFrame
    @test all(==(0), average_drawdown_duration(positive_only_returns()).average_drawdown_duration)
end
