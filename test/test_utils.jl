# Port of tests/test_utils.py: frequency inference.

@testset "infer periods per year" begin
    infer = AL._infer_periods_per_year
    @test infer([Date(2020, 1, 5) + Week(2i) for i in 0:19]) == 26          # biweekly
    @test infer(monthly_index()) == 12
    @test infer(quarter_ends(Date(2015, 3, 31), 20)) == 4
    @test infer(daily_index()) == 252
    @test infer(collect(Date(2020, 1, 1):Day(1):(Date(2020, 1, 1) + Day(399)))) == 365
    sun_to_thu = filter(d -> dayofweek(d) in (7, 1, 2, 3, 4), collect(Date(2020, 1, 1):Day(1):Date(2022, 12, 31)))[1:400]
    @test infer(sun_to_thu) == 252
    @test_throws ArgumentError infer([DateTime(2020, 1, 1) + Hour(i) for i in 0:47])
    @test_throws ArgumentError infer([Date(2020, 1, 31)])
end

# Utilities with no Python test of their own.
@testset "data utilities" begin
    df = frame(month_ends("2020-01-31", 6), "A" => [missing, 0.01, missing, 0.02, 0.03, missing],
               "B" => [0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    @test detect_internal_nan(df) == ["A"]
    @test fill_first_nan([NaN, 0.01, 0.02]) == [1.0, 0.01, 0.02]
    @test_throws ArgumentError fill_first_nan(Float64[])
    spike = frame(month_ends("2020-01-31", 20), "A" => [fill(0.01, 19); 5.0], "B" => fill(0.01, 20))
    @test detect_extreme_outliers(spike; threshold_percentage = 0.01) == ["A"]
end
