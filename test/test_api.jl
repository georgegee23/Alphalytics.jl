# Port of tests/test_api.py: the public API.

@testset "api" begin
    @testset "every exported name exists" begin
        exported = names(Alphalytics)
        @test all(n -> isdefined(Alphalytics, n), exported)
        @test allunique(exported)
    end

    @testset "old names are gone" begin
        for name in ["ann_return", "return_n", "capture_ratios", "pain_ratio", "evaluate_rar",
                     "cs_spearmanr", "compute_ic_stats", "factor_decay", "compute_quantile_returns",
                     "fwd_quantile_stats", "compute_forward_returns", "compute_quantile_turnover",
                     "plot_spearman_rank", "qqplot_ic", "plot_factor_decay", "plot_quantiles_annual_turnover"]
            @test !isdefined(Alphalytics, Symbol(name))
        end
        for mod in ["metrics", "risk", "relative", "capm", "aggregators"]
            @test !isdefined(Alphalytics, Symbol(mod))
        end
    end

    @testset "single column table gives a table, a vector a scalar" begin
        one = returns_df()[:, ["Date", "StratA"]]
        @test downside_variance(one) isa DataFrame
        @test sortino_ratio(one; periods_per_year = 12) isa DataFrame
        @test sortino_ratio(one.StratA; periods_per_year = 12) isa Float64
        @test upside_variance(one.StratA) isa Float64
    end

    @testset "overall capture" begin
        idx = month_ends("2020-01-31", 24)
        b = repeat([0.03, -0.02], 12)
        t = frame(idx, "Convex" => [x > 0 ? 0.3x : -0.2x for x in b], "Index" => b)
        bench = bench_frame(idx, b; name = "Bench")
        result = overall_capture(t, bench)
        @test ismissing(val(result, "Convex", "overall_capture"))
        @test approx(val(result, "Index", "overall_capture"), 1.0)
        @test isequal(result.overall_capture, capture_table(t, bench)[!, "Overall Capture"])
    end
end

@testset "dates must be strictly increasing" begin
    idx = month_ends("2020-01-31", 6)
    r = frame(idx, "A" => [0.01, 0.02, -0.01, 0.03, 0.0, 0.01], "B" => [0.0, 0.01, 0.02, -0.02, 0.01, 0.0])
    b = bench_frame(idx, [0.005, 0.01, -0.01, 0.02, 0.0, 0.01])
    swapped = [2, 1, 3, 4, 5, 6]
    doubled = [1, 2, 2, 3, 4, 5]

    # A returns function.
    @test raises(ArgumentError, "returns has dates out of order; sort it first, e.g. sort!(df, :Date)") do
        max_drawdown(r[swapped, :])
    end
    @test raises(ArgumentError, "returns has more than one row for 2020-02-29; keep one row per date") do
        max_drawdown(r[doubled, :])
    end
    # Repeated dates are reported before the order.
    @test raises(ArgumentError, "more than one row for 2020-01-31") do
        max_drawdown(r[[2, 1, 1, 3], :])
    end
    # The hint names the real date column.
    @test raises(ArgumentError, "sort!(df, \"Trade Date\")") do
        max_drawdown(rename(r[swapped, :], "Date" => "Trade Date"))
    end
    # A vector's dates too.
    @test raises(ArgumentError, "out of order") do
        annualized_volatility(r.A; dates = idx[swapped])
    end

    # A benchmark table.
    @test raises(ArgumentError, "benchmark has dates out of order") do
        beta(r, b[swapped, :])
    end
    @test raises(ArgumentError, "benchmark has more than one row for 2020-02-29") do
        beta(r, b[doubled, :])
    end

    # Factor functions.
    f, ar = factor_df(), asset_returns()
    rows = [2; 1; 3:36]
    @test raises(ArgumentError, "factor has dates out of order") do
        information_coefficient(f[rows, :], ar[rows, :])
    end
    @test raises(ArgumentError, "factor has more than one row for 2020-01-31") do
        to_quantiles(f[[1; 1:35], :], 3)
    end
    @test raises(ArgumentError, "returns has dates out of order") do
        forward_returns(ar[rows, :])
    end
    q = to_quantiles(f, 3)
    @test raises(ArgumentError, "quantiles has dates out of order") do
        quantile_turnover(q[rows, :])
    end

    # A table without dates is not checked, and neither are the utilities.
    @test max_drawdown(r[swapped, ["A", "B"]]) isa DataFrame
    @test detect_internal_nan(r[swapped, :]) isa Vector

    # Python's TestDateOrder (test_metrics.py).
    @test raises(ArgumentError, "returns has dates out of order") do
        calendar_returns(returns_df()[end:-1:1, :])
    end
    @test raises(ArgumentError, "out of order") do
        average_gain(returns_df()[[2, 1, 3], ["Date", "StratA"]])
    end
    repeated = returns_df()[[1, 2, 2, 3], :]
    @test raises(ArgumentError, "more than one row for $(repeated.Date[2])") do
        cumulative_growth(repeated)
    end
    bench = bench_frame(monthly_index(), BENCH)
    @test raises(ArgumentError, "benchmark has dates out of order") do
        hit_rate(returns_df(), bench[end:-1:1, :])
    end
    # A plain vector has no dates to check.
    @test !any(ismissing, hit_rate(returns_df(), reverse(BENCH)).hit_rate)
end

@testset "every returns function checks its dates" begin
    # Each exported returns function, called the first way it accepts, refuses
    # a table with two dates swapped (Python's test_every_public_function_checks).
    not_returns = Set([:forward_returns, :information_coefficient, :time_series_ic, :ic_summary, :ic_decay,
                       :to_quantiles, :quantile_members, :quantile_returns, :quantile_forward_returns,
                       :quantile_forward_table, :factor_autocorrelation, :factor_autocorrelation_decay,
                       :factor_rank_autocorrelation, :quantile_turnover, :quantile_weights, :portfolio_returns,
                       :long_short_returns, :detect_extreme_outliers, :detect_internal_nan, :fill_first_nan])
    d = month_ends("2020-01-31", 24)
    u = frame(d[[2; 1; 3:24]], "A" => 0.01 .* sin.(1:24), "B" => 0.01 .* cos.(1:24))
    b = bench_frame(d, 0.005 .* sin.(2:25))
    calls = [fn -> fn(u), fn -> fn(u, b), fn -> fn(u, 3), fn -> fn(u; window = 3), fn -> fn(u, b; window = 3)]
    checked = Symbol[]
    for name in names(Alphalytics)
        fn = getfield(Alphalytics, name)
        (fn isa Function && !(name in not_returns)) || continue
        refused = false
        for call in calls
            try
                call(fn)
                break
            catch err
                # This way of calling it does not apply: try the next. (The date
                # check comes first, so a MethodError means no method matched; a
                # keyword call reports `Core.kwcall` rather than `fn`.)
                err isa Union{MethodError, UndefKeywordError} && continue
                refused = err isa ArgumentError && occursin("out of order", err.msg)
                break
            end
        end
        refused || @error "$name does not refuse unsorted dates"
        refused && push!(checked, name)
    end
    @test length(checked) > 70
    @test length(checked) == count(n -> getfield(Alphalytics, n) isa Function && !(n in not_returns),
                                   names(Alphalytics))
end
