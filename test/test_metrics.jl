# Port of tests/test_metrics.py: return calculations.

col(df, name) = df[!, name]

@testset "trailing_return" begin
    result = trailing_return(returns_df(), 12)
    @test result isa DataFrame
    @test !any(ismissing, result[!, "12 Period"])
    @test all(ismissing, trailing_return(returns_df(), 100)[!, "100 Period"])
    zero = trailing_return(returns_df(), 0)
    @test all(ismissing, zero[!, "0 Period"])
    @test zero.asset == ["StratA", "StratB"]
end

@testset "ytd_return" begin
    @test ytd_return(returns_df()) isa DataFrame
    empty = DataFrame("Date" => Date[], "A" => Float64[])
    @test all(==(0), ytd_return(empty).YTD)
end

@testset "annualized_return" begin
    @test annualized_return(returns_df(); years = 1, periods_per_year = 12) isa DataFrame
    @test all(ismissing, annualized_return(returns_df(); years = 10, periods_per_year = 12)[!, "10 Year"])
    @test_throws ArgumentError annualized_return(returns_df(); years = 0)
    @test isequal(annualized_return(returns_df(); years = 1), annualized_return(returns_df(); years = 1, periods_per_year = 12))
end

@testset "trailing coverage" begin
    function coverage_frame()
        new = Union{Missing, Float64}[fill(missing, 36); fill(0.01, 24)]
        return frame(month_ends("2015-01-31", 60), "OLD" => fill(0.01, 60), "NEW" => new)
    end
    f = coverage_frame()
    three = annualized_return(f; years = 3, periods_per_year = 12)
    @test approx(val(three, "OLD", "3 Year"), 1.01^12 - 1)
    @test ismissing(val(three, "NEW", "3 Year"))
    @test approx(val(annualized_return(f; years = 2, periods_per_year = 12), "NEW", "2 Year"), 1.01^12 - 1)

    @test ismissing(val(trailing_return(f, 36), "NEW", "36 Period"))
    @test approx(val(trailing_return(f, 24), "NEW", "24 Period"), 1.01^24 - 1)

    stale = coverage_frame()
    stale.OLD = allowmissing(stale.OLD)
    stale.OLD[end] = missing
    @test ismissing(val(annualized_return(stale; years = 1, periods_per_year = 12), "OLD", "1 Year"))

    gap = coverage_frame()
    gap.OLD = allowmissing(gap.OLD)
    gap.OLD[end - 5] = missing
    @test approx(val(annualized_return(gap; years = 1, periods_per_year = 12), "OLD", "1 Year"), 1.01^11 - 1)

    idx = month_ends("2020-01-31", 18)  # ends Jun 2021
    ytd = ytd_return(frame(idx, "A" => fill(0.01, 18), "B" => [d >= Date(2021, 3, 31) ? 0.01 : missing for d in idx]))
    @test approx(val(ytd, "A", "YTD"), 1.01^6 - 1)
    @test ismissing(val(ytd, "B", "YTD"))

    @test "10 Year" in names(annualized_return(f; years = 10, periods_per_year = 12))
    @test "100 Period" in names(trailing_return(f, 100))
end

@testset "calendar trailing" begin
    daily() = frame(bdays(Date(2021, 1, 1), Date(2024, 12, 31)), "A" => fill(0.0004, length(bdays(Date(2021, 1, 1), Date(2024, 12, 31)))))
    rets = daily()
    n_2024 = count(d -> year(d) == 2024, rets.Date)
    @test approx(only(annualized_return(rets; years = 1, annualize = :calendar).var"1 Year"), 1.0004^n_2024 - 1)
    @test approx(only(annualized_return(rets; years = 1, periods_per_year = 252).var"1 Year"), 1.0004^252 - 1)

    n = count(d -> year(d) >= 2022, rets.Date)
    @test approx(only(annualized_return(rets; years = 3, annualize = :calendar).var"3 Year"), 1.0004^(n / 3) - 1)

    monthly = frame(month_ends("2015-01-31", 73), "A" => MONTHLY73_1)
    for k in (1, 3, 5)
        @test isequal(annualized_return(monthly; years = k, annualize = :calendar),
                      annualized_return(monthly; years = k, periods_per_year = 12))
    end

    bme = frame(bmonth_ends(Date(2015, 1, 1), 73), "A" => MONTHLY73_2)
    for k in (1, 3, 5)
        @test approx(collect(annualized_return(bme; years = k, annualize = :calendar)[!, "$k Year"]),
                     collect(annualized_return(bme; years = k, periods_per_year = 12)[!, "$k Year"]))
    end

    weekly_idx = [Date(2018, 1, 5) + Week(i) for i in 0:297]  # ends mid-month
    weeks = count(>(weekly_idx[end] - Year(1)), weekly_idx)
    weekly = frame(weekly_idx, "A" => fill(0.001, 298))
    @test approx(only(annualized_return(weekly; years = 1, annualize = :calendar).var"1 Year"), 1.001^weeks - 1)

    no_base = frame(month_ends("2020-01-31", 36), "A" => fill(0.01, 36))  # no row for 2019-12-31
    @test ismissing(only(annualized_return(no_base; years = 3, annualize = :calendar).var"3 Year"))
    with_base = frame(month_ends("2019-12-31", 37), "A" => [missing; fill(0.01, 36)])
    @test approx(only(annualized_return(with_base; years = 3, annualize = :calendar).var"3 Year"), 1.01^12 - 1)

    late = daily()
    late.NEW = [d >= Date(2023, 6, 1) ? 0.0004 : missing for d in late.Date]
    @test ismissing(val(annualized_return(late; years = 3, annualize = :calendar), "NEW", "3 Year"))
    one = annualized_return(late; years = 1, annualize = :calendar)
    @test approx(val(one, "NEW", "1 Year"), val(one, "A", "1 Year"))

    @test "10 Year" in names(annualized_return(daily(); years = 10, annualize = :calendar))
    @test raises(ArgumentError, "annualize") do
        annualized_return(daily(); years = 1, annualize = :actual)
    end
end

with_base_row() = frame(month_ends("2020-12-31", 25), "A" => [missing; fill(0.01, 24)])

@testset "annualized_return_since_inception, calendar" begin
    si(df; kw...) = annualized_return_since_inception(df; kw...)
    @test approx(only(si(with_base_row(); annualize = :calendar).annualized_return_since_inception),
                 1.01^(24 * 365.25 / 730) - 1)

    rets = with_base_row()
    rets.B = [d >= Date(2021, 7, 31) ? 0.02 : missing for d in rets.Date]  # base 2021-06-30, 18 returns
    days = Dates.value(rets.Date[end] - Date(2021, 6, 30))
    @test approx(val(si(rets; annualize = :calendar), "B", "annualized_return_since_inception"),
                 1.02^(18 * 365.25 / days) - 1)

    no_base = with_base_row()[2:end, :]
    @test raises(ArgumentError, "start=") do
        si(no_base; annualize = :calendar)
    end
    result = annualized_return_since_inception(collect(no_base.A); dates = no_base.Date, annualize = :calendar,
                                               start = "2020-12-31")
    @test approx(result, 1.01^(24 * 365.25 / 730) - 1)
    @test raises(ArgumentError, "after the first date") do
        si(no_base; annualize = :calendar, start = "2021-02-15")
    end
    @test raises(ArgumentError, "calendar") do
        si(returns_df(); start = "2019-12-31")
    end
end

@testset "annualized_return_common_inception" begin
    short = frame(monthly_index()[1:6], "A" => fill(0.01, 6))
    @test_throws InsufficientHistoryError annualized_return_common_inception(short; periods_per_year = 12)

    result = annualized_return_common_inception(returns_df(); periods_per_year = 12)
    @test result isa DataFrame
    @test !any(ismissing, result.SI)

    @test isequal(annualized_return_common_inception(returns_df()),
                  annualized_return_common_inception(returns_df(); periods_per_year = 12))

    daily = frame(daily_index(), "A" => fill(0.001, 252))
    inferred = only(annualized_return_common_inception(daily).SI)
    as_monthly = only(annualized_return_common_inception(daily; periods_per_year = 12).SI)
    @test approx(inferred, only(annualized_return_common_inception(daily; periods_per_year = 252).SI))
    @test !approx(inferred, as_monthly)

    default = annualized_return_common_inception(returns_df())
    @test isequal(default, annualized_return_common_inception(returns_df(); annualize = :periods))
    expected = [prod(1 .+ RETURNS_A)^(12 / 36) - 1, prod(1 .+ RETURNS_B)^(12 / 36) - 1]
    @test approx(collect(default.SI), expected)

    weekly = frame([Date(2020, 1, 3) + Week(i) for i in 0:59], "A" => fill(0.002, 60))
    ppy = 365.25 / 7
    @test approx(only(annualized_return_common_inception(weekly; periods_per_year = ppy).SI), 1.002^ppy - 1)
end

@testset "annualized_return_common_inception, calendar" begin
    ci(df; kw...) = annualized_return_common_inception(df; kw...)
    result = ci(with_base_row(); annualize = :calendar)
    # 2020-12-31 to 2022-12-31 is 730 days.
    @test approx(only(result.SI), 1.01^(24 * 365.25 / 730) - 1)
    @test names(result) == ["asset", "SI"]

    no_base = with_base_row()[2:end, :]
    @test approx(only(ci(no_base; annualize = :calendar, start = "2020-12-31").SI), 1.01^(24 * 365.25 / 730) - 1)

    idx = month_ends("2019-12-31", 37)
    rets = frame(idx, "A" => [missing; fill(0.01, 36)], "B" => [d >= Date(2021, 1, 31) ? 0.02 : missing for d in idx])
    # Base date 2020-12-31 to 2022-12-31: 730 days, 24 common returns.
    @test approx(collect(ci(rets; annualize = :calendar).SI),
                 [1.01^(24 * 365.25 / 730) - 1, 1.02^(24 * 365.25 / 730) - 1])

    @test raises(ArgumentError, "start=") do
        ci(no_base; annualize = :calendar)
    end
    @test raises(ArgumentError, "after the first common return") do
        ci(with_base_row(); annualize = :calendar, start = "2021-02-15")
    end

    # 252 sessions passes the periods check, but spans only 354 days.
    daily = frame(daily_index(), "A" => fill(0.001, 252))
    ci(daily; periods_per_year = 252)
    @test raises(InsufficientHistoryError, "less than 1 calendar year") do
        ci(daily; annualize = :calendar, start = "2022-12-30")
    end

    irregular = frame(Date.(["2020-02-15", "2020-06-01", "2020-09-30", "2021-03-31", "2021-06-30"]), "A" => fill(0.05, 5))
    @test approx(only(ci(irregular; annualize = :calendar, start = "2020-01-01").SI), 1.05^(5 * 365.25 / 546) - 1)

    # DateTime dates accept a Date start (the Python test uses a tz-aware index).
    timed = copy(no_base)
    timed.Date = DateTime.(timed.Date)
    @test isequal(ci(timed; annualize = :calendar, start = Date(2020, 12, 31)),
                  ci(no_base; annualize = :calendar, start = "2020-12-31"))

    @test raises(ArgumentError, "annualize") do
        ci(returns_df(); annualize = :actual)
    end
    @test raises(ArgumentError, "calendar") do
        ci(returns_df(); start = "2019-12-31")
    end
    @test raises(ArgumentError, "out of order") do
        ci(with_base_row()[end:-1:1, :]; annualize = :calendar)
    end
    @test_throws ArgumentError ci(DataFrame("A" => fill(0.01, 24)); annualize = :calendar, start = "2020-12-31")
end

@testset "annualized_return_since_inception" begin
    @test approx(annualized_return_since_inception(alternating_monthly_returns(); periods_per_year = 12), 1.08^6 - 1)
end

@testset "calendar_returns" begin
    monthly(start, n, value = 0.01) = frame(month_ends(start, n), "A" => fill(value, n))
    yearval(result, y, column = "A") = rowval(result, "Year", y, column)

    result = calendar_returns(monthly("2020-01-31", 24); periods_per_year = 12)
    @test result.Year == [2020, 2021]
    @test approx(collect(result.A), fill(1.01^12 - 1, 2))
    @test names(result)[1] == "Year"

    @test calendar_returns(monthly("2019-03-31", 22); periods_per_year = 12).Year == [2020]
    @test nrow(calendar_returns(monthly("2021-03-31", 6); periods_per_year = 12)) == 0

    f = monthly("2020-01-31", 18)  # ends Jun 2021
    result = calendar_returns(f; periods_per_year = 12)
    @test result.Year == [2020, 2021]
    @test approx(yearval(result, 2021), 1.01^6 - 1)
    @test approx(yearval(result, 2021), only(ytd_return(f).YTD))

    @test calendar_returns(monthly("2020-01-31", 18); periods_per_year = 12, ytd_label = "YTD").Year == [2020, "YTD"]
    @test calendar_returns(monthly("2020-01-31", 24); periods_per_year = 12, ytd_label = "YTD").Year == [2020, 2021]

    late = monthly("2019-01-31", 36)
    late.B = [d >= Date(2020, 3, 31) ? 0.02 : missing for d in late.Date]
    result = calendar_returns(late; periods_per_year = 12)
    @test ismissing(yearval(result, 2020, "B"))
    @test approx(yearval(result, 2021, "B"), 1.02^12 - 1)
    @test approx(yearval(result, 2020, "A"), 1.01^12 - 1)

    stale = monthly("2019-01-31", 36)
    stale.B = [d >= Date(2021, 10, 31) ? missing : 0.01 for d in stale.Date]  # stopped reporting in 2021
    result = calendar_returns(stale; periods_per_year = 12)
    @test ismissing(yearval(result, 2021, "B"))
    @test approx(yearval(result, 2020, "B"), 1.01^12 - 1)

    gap = monthly("2020-01-31", 12)
    gap.A = allowmissing(gap.A)
    gap.A[6] = missing
    @test approx(yearval(calendar_returns(gap; periods_per_year = 12), 2020), 1.01^11 - 1)

    one = calendar_returns(monthly("2020-01-31", 24); periods_per_year = 12)
    @test names(one) == ["Year", "A"]
    @test nrow(one) == 2

    f = monthly("2019-03-31", 30)
    @test isequal(calendar_returns(f), calendar_returns(f; periods_per_year = 12))

    quarterly = frame(quarter_ends(Date(2020, 3, 31), 8), "A" => fill(0.02, 8))
    result = calendar_returns(quarterly)
    @test result.Year == [2020, 2021]
    @test approx(collect(result.A), fill(1.02^4 - 1, 2))

    # 2021 opens on a Monday, Jan 4 (Jan 1 holiday, then a weekend): still a full year.
    idx = bdays(Date(2021, 1, 4), Date(2022, 6, 30))
    result = calendar_returns(frame(idx, "A" => fill(0.001, length(idx))); ytd_label = "YTD")
    @test result.Year == [2021, "YTD"]
    @test approx(yearval(result, 2021), 1.001^count(d -> year(d) == 2021, idx) - 1)

    idx = bdays(Date(2021, 1, 15), Date(2022, 12, 30))
    @test calendar_returns(frame(idx, "A" => fill(0.001, length(idx)))).Year == [2022]

    result = calendar_returns(DataFrame("Date" => Date[], "A" => Float64[]))
    @test nrow(result) == 0
    @test names(result) == ["Year", "A"]
end

@testset "average_gain and average_loss" begin
    r = [0.02, -0.01, 0.04, -0.03, 0.0]
    @test approx(average_gain(r), 0.03)
    @test approx(average_loss(r), -0.02)
    r = [0.02, 0.0, NaN, -0.04]
    @test approx(average_gain(r), 0.02)
    @test approx(average_loss(r), -0.04)
    @test ismissing(average_loss([0.01, 0.02]))
    df = DataFrame("A" => [0.01, -0.02, 0.03], "B" => [-0.01, -0.03, 0.05])
    @test approx(collect(average_gain(df).average_gain), [0.02, 0.05])
    @test approx(collect(average_loss(df).average_loss), [-0.02, -0.02])
end

@testset "cumulative_growth" begin
    result = cumulative_growth(returns_df())
    @test result isa DataFrame
    @test all(>(0), collect(result[end, ["StratA", "StratB"]]))
    result = cumulative_growth(returns_df(); init_value = 100)
    @test all(>=(99), collect(result[1, ["StratA", "StratB"]]))
end

@testset "rolling_annualized_return" begin
    result = rolling_annualized_return(returns_df(); window = 12, periods_per_year = 12)
    @test result isa DataFrame
    @test nrow(result) == 36
    @test_logs (:warn,) rolling_annualized_return(returns_df(); window = 100, periods_per_year = 12)
    @test_throws MethodError rolling_annualized_return((0.01, 0.02); window = 1, periods_per_year = 12)
end

@testset "returns below -100%" begin
    # A long-short spread can lose more than everything. Its growth factor is
    # then negative and has no annualized return: missing, as in Python,
    # never a DomainError. A growth factor of exactly 0 annualizes to -1.
    dates = month_ends("2020-01-31", 48)
    base = [0.02 + 0.01 * sin(i) for i in 1:48]
    r = copy(base)
    r[30] = -1.3
    df = frame(dates, "Spread" => r)
    last12 = prod(1 .+ r[37:48]) - 1
    @test ismissing(val(annualized_return(df; years = 3), "Spread", "3 Year"))
    @test ismissing(val(annualized_return(df; years = 3, annualize = :calendar), "Spread", "3 Year"))
    @test approx(val(annualized_return(df; years = 1), "Spread", "1 Year"), last12)
    @test ismissing(val(annualized_return_common_inception(df), "Spread", "SI"))
    @test ismissing(val(annualized_return_since_inception(df), "Spread", "annualized_return_since_inception"))
    @test ismissing(annualized_return(r; years = 3, periods_per_year = 12))

    table = performance_table(df)
    @test approx(val(table, "Spread", "1M"), r[end])
    @test approx(val(table, "Spread", "3M"), prod(1 .+ r[46:48]) - 1)
    @test approx(val(table, "Spread", "1 Year"), last12)
    @test all(ismissing, collect(table[1, ["3 Year", "5 Year", "10 Year", "SI"]]))

    # A window holding the loss is missing; the windows after it are not.
    rolling = rolling_annualized_return(df; window = 12)
    @test rolling.Date == dates
    @test all(ismissing, rolling.Spread[30:41]) && !ismissing(rolling.Spread[29])
    @test approx(rolling.Spread[end], last12)
    vector = rolling_annualized_return(r; window = 12, periods_per_year = 12)
    @test all(ismissing, vector[30:41]) && !ismissing(vector[29]) && !ismissing(vector[42])
    active = rolling_active_return(df, fill(0.01, 48); window = 12, method = :geometric)
    @test isempty(intersect(active.Date, dates[30:41]))
    @test approx(active.Spread[end], last12 - (1.01^12 - 1))

    r[30] = -1.0
    df = frame(dates, "Spread" => r)
    @test val(annualized_return(df; years = 3), "Spread", "3 Year") == -1.0
    @test val(annualized_return_common_inception(df), "Spread", "SI") == -1.0
    @test val(performance_table(df), "Spread", "SI") == -1.0
end
