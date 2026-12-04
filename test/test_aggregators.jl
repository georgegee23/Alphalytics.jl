# Port of tests/test_aggregators.py: performance tables.

@testset "performance_table" begin
    idx = quarter_ends(Date(2015, 3, 31), 40)
    table = performance_table(frame(idx, "A" => fill(0.02, 40), "B" => fill(0.01, 40)))
    @test all(ismissing, table[!, "1M"])
    @test approx(collect(table[!, "3M"]), [0.02, 0.01])

    a = [0.0; 0.0; fill(0.01, 12)]
    b = allowmissing(copy(a))
    b[end] = missing
    table = performance_table(frame(month_ends("2019-01-31", 14), "A" => a, "B" => b); periods_per_year = 12)
    @test approx(val(table, "A", "1 Year"), 1.01^12 - 1)

    table = performance_table(frame(month_ends("2019-01-31", 72), "A" => fill(0.01, 72), "B" => fill(0.005, 72)))
    @test names(table) == ["asset", "1M", "3M", "YTD", "1 Year", "3 Year", "5 Year", "10 Year", "SI"]
    @test all(ismissing, table[!, "10 Year"])

    idx = month_ends("2015-01-31", 120)
    table = performance_table(frame(idx, "OLD" => fill(0.01, 120), "NEW" => [fill(missing, 96); fill(0.01, 24)]))
    @test approx(val(table, "NEW", "1 Year"), 1.01^12 - 1)
    @test all(c -> ismissing(val(table, "NEW", c)), ["3 Year", "5 Year", "10 Year"])
    @test approx(val(table, "OLD", "10 Year"), 1.01^12 - 1)
end

@testset "performance_table, calendar" begin
    idx = bdays(Date(2015, 1, 1), Date(2024, 12, 31))
    daily() = frame(idx, "A" => fill(0.0004, length(idx)), "B" => fill(0.0002, length(idx)))

    table = performance_table(daily(); annualize = :calendar, start = "2014-12-31")
    @test names(table) == ["asset", "1M", "3M", "YTD", "1 Year", "3 Year", "5 Year", "10 Year", "SI"]
    dec = count(d -> year(d) == 2024 && month(d) == 12, idx)
    @test approx(val(table, "A", "1M"), 1.0004^dec - 1)
    @test approx(val(table, "A", "1 Year"), 1.0004^count(d -> year(d) == 2024, idx) - 1)
    days = Dates.value(idx[end] - Date(2014, 12, 31))
    @test approx(val(table, "A", "SI"), 1.0004^(length(idx) * 365.25 / days) - 1)

    @test raises(ArgumentError, "start=") do
        performance_table(daily(); annualize = :calendar)
    end

    table = performance_table(daily()[end-199:end, :]; annualize = :calendar, start = "2024-03-01")
    @test all(ismissing, table.SI)
    @test all(ismissing, table[!, "1 Year"])

    quarterly = frame(quarter_ends(Date(2015, 3, 31), 40), "A" => fill(0.02, 40))
    table = performance_table(quarterly; annualize = :calendar, start = "2014-12-31")
    @test ismissing(val(table, "A", "1M"))
    @test approx(val(table, "A", "3M"), 0.02)

    @test raises(ArgumentError, "annualize") do
        performance_table(daily(); annualize = :actual)
    end
    @test raises(ArgumentError, "calendar") do
        performance_table(daily(); start = "2014-12-31")
    end
end

@testset "asymmetry_table" begin
    idx = month_ends("2020-01-31", 24)
    b = repeat([0.03, -0.02], 12)
    convex = frame(idx, "Convex" => [x > 0 ? 0.3x : -0.2x for x in b])
    table = asymmetry_table(convex, bench_frame(idx, b; name = "Bench"))
    @test val(table, "Convex", "Down Capture") < 0
    @test ismissing(val(table, "Convex", "Overall Capture"))
end

# Tables with no Python test of their own: shape and column names.
@testset "other tables" begin
    r = returns_df()
    b = benchmark_series()
    @test names(consistency_table(r, b)) == ["asset", "Hit Rate", "Bull Hit Rate", "Bear Hit Rate", "Skill Hit Rate",
                                             "Act. Ret. (Ann.)", "TE (Ann.)", "Info Ratio"]
    @test names(risk_adjusted_return_table(r, b)) == ["asset", "Sharpe", "Sortino", "Treynor", "Calmar", "Martin", "STARR"]
    @test names(dispersion_table(r; window = 12)) == ["asset", "Volatility (Ann.)", "Vol of Vol", "Upside Dev (Ann.)",
                                                      "Downside Dev (Ann.)", "UD/DD Ratio"]
    dist = distribution_table(r)
    @test names(dist) == ["asset", "N Obs", "N Left Tail", "N Right Tail", "CVaR 95%", "CVaR 99%", "Skewness", "Excess Kurtosis"]
    @test dist[!, "N Obs"] == [36, 36]
    @test names(distribution_table(r; tail_quantile = 0.01))[5:6] == ["CVaR 99%", "Skewness"]
end
