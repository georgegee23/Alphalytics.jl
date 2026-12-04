# Port of tests/test_relative.py: hit rates, capture ratios, information ratio.

@testset "hit_rate" begin
    result = hit_rate(RETURNS_A, BENCH)
    @test result isa Float64
    @test 0 <= result <= 1
    result = hit_rate(returns_df(), benchmark_series())
    @test result isa DataFrame
    @test nrow(result) == 2
    @test ismissing(hit_rate(Float64[], Float64[]))
    @test bull_hit_rate(RETURNS_A, BENCH) isa Float64
    @test bear_hit_rate(RETURNS_A, BENCH) isa Float64
    # A gap is not a miss.
    @test approx(bull_hit_rate(bull_gap_strategy(), bull_gap_benchmark()), 1.0)
    @test approx(hit_rate(bull_gap_strategy(), bull_gap_benchmark()), 1.0)
end

@testset "rolling active return and hit rate across a gap" begin
    idx = month_ends("2020-01-31", 6)
    result = rolling_active_return([0.01, 0.02, NaN, 0.03, 0.04, 0.05], zeros(6); window = 3, periods_per_year = 12)
    @test approx(result[end], 0.04 * 12)
    # The compressed calendar would score mean(0.01, 0.02, 0.03) on the date of
    # the first valid point after the gap.
    @test ismissing(result[3])
    @test ismissing(result[4])
    t = rolling_active_return(frame(idx, "S" => [0.01, 0.02, missing, 0.03, 0.04, 0.05]), bench_frame(idx, zeros(6));
                              window = 3, periods_per_year = 12)
    @test !(idx[3] in t.Date) || ismissing(rowval(t, "Date", idx[3], "S"))
    @test !(idx[4] in t.Date) || ismissing(rowval(t, "Date", idx[4], "S"))

    result = rolling_hit_rate([0.02, 0.02, NaN, -0.01, 0.02, 0.02], zeros(6); window = 3)
    @test approx(result[end], 2 / 3)
    @test ismissing(result[4])
end

@testset "win_loss_ratio" begin
    result = win_loss_ratio(RETURNS_A, BENCH)
    @test result isa Float64
    @test result >= 0
    @test win_loss_ratio(fill(0.02, 36), fill(0.01, 36)) == Inf
end

@testset "active return, tracking error, information ratio" begin
    dates = monthly_index()
    @test active_return(RETURNS_A, BENCH; dates) isa Float64
    @test active_return(returns_df(), benchmark_series()) isa DataFrame

    te = tracking_error(RETURNS_A, BENCH; dates)
    @test te isa Float64
    @test te >= 0
    @test tracking_error(BENCH, BENCH; dates) == 0.0
    @test ismissing(tracking_error([0.01], [0.02]; dates = dates[1:1]))

    @test information_ratio(RETURNS_A, BENCH; dates) isa Float64
    # Zero tracking error: missing.
    @test ismissing(information_ratio(BENCH, BENCH; dates))
end

@testset "rolling_information_ratio" begin
    @test rolling_information_ratio(returns_df(), benchmark_series(); window = 12) isa DataFrame
    # A vector in gives a vector out, the same as every other rolling function.
    result = rolling_information_ratio(RETURNS_A, BENCH; window = 12, periods_per_year = 12)
    @test result isa AbstractVector
    @test length(result) == 36
end

@testset "hit_rate_table" begin
    result = hit_rate_table(returns_df(), benchmark_series())
    @test result isa DataFrame
    @test "Hit Rate" in names(result)
    @test_throws MethodError hit_rate_table(RETURNS_A, BENCH)
end

@testset "capture ratios" begin
    @test up_capture(returns_df(), benchmark_series()) isa DataFrame
    @test down_capture(returns_df(), benchmark_series()) isa DataFrame
    result = capture_table(returns_df(), benchmark_series())
    @test result isa DataFrame
    @test issubset(["Up Capture", "Down Capture", "Overall Capture", "Spread"], names(result))

    idx = month_ends("2020-01-31", 24)
    b = repeat([0.03, -0.02], 12)
    # Gains in both regimes: 30% up capture, -20% down capture.
    t = frame(idx, "Convex" => [x > 0 ? 0.3x : -0.2x for x in b], "Index" => b)
    table = capture_table(t, bench_frame(idx, b; name = "Bench"))
    @test val(table, "Convex", "Down Capture") < 0
    @test ismissing(val(table, "Convex", "Overall Capture"))
    @test val(table, "Convex", "Spread") > 0
    @test approx(val(table, "Index", "Overall Capture"), 1.0)

    @test all(ismissing, down_capture(returns_df(), bench_frame(monthly_index(), fill(0.01, 36))).down_capture)

    idx = month_ends("2020-01-31", 4)
    b = [-0.10, -0.20, 0.10, 0.05]
    t = frame(idx, "A" => [-0.05, -0.10, 0.10, 0.05], "B" => [-0.05, missing, 0.10, 0.05])
    alone = down_capture(collect(t.A), b)
    @test approx(val(down_capture(t, bench_frame(idx, b)), "A", "down_capture"), alone)
    # A strategy column named like the benchmark is still the strategy.
    @test approx(val(down_capture(frame(idx, "bench" => t.A), bench_frame(idx, b; name = "bench")), "bench", "down_capture"), alone)

    @test ismissing(down_capture([-1.0, -0.10, 0.10], [-0.10, -0.20, 0.10]))
end

@testset "a DateTime benchmark against Date returns" begin
    # Date and DateTime compare equal but hash differently; the benchmark must
    # still line up by date.
    idx = month_ends("2020-01-31", 12)
    r = frame(idx, "A" => 0.01 .* (1:12) .- 0.05)
    b = [0.005 * i - 0.03 for i in 1:12]
    as_date = bench_frame(idx, b)
    as_datetime = DataFrame("Date" => DateTime.(idx), "bench" => b)
    for fn in (hit_rate, up_capture, down_capture, tracking_error)
        @test isequal(fn(r, as_datetime), fn(r, as_date))
        @test !all(ismissing, fn(r, as_datetime)[!, 2])
    end
    @test isequal(rolling_beta(r, as_datetime; window = 6), rolling_beta(r, as_date; window = 6))
    # A DateTime benchmark with a time of day does not match a date.
    shifted = DataFrame("Date" => DateTime.(idx) .+ Hour(1), "bench" => b)
    @test all(ismissing, hit_rate(r, shifted).hit_rate)
end
