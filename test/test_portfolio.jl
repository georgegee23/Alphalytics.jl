# Port of tests/test_portfolio.py: weights, holding period, drift, turnover and costs.

"""A table from rows of numbers (NaN for missing) with one column per letter of `columns`."""
function pframe(rows, idx, columns = "AB")
    M = [isnan(Float64(x)) ? missing : Float64(x) for x in permutedims(reduce(hcat, rows))]
    return matrix_frame(idx, M, string.(collect(columns)))
end

"""A column of a result on one date."""
on(df, date, column) = rowval(df, "Date", date, column)

@testset "portfolio" begin
    idx = month_ends("2020-01-31", 4)

    @testset "quantile_weights" begin
        quantiles = pframe(fill([1, 1, 2], 4), idx, "ABC")
        @test collect(quantile_weights(quantiles, 1)[1, Not("Date")]) == [0.5, 0.5, 0.0]
        caps = pframe(fill([1, 3, 5], 4), idx, "ABC")
        @test collect(quantile_weights(quantiles, 1, caps)[1, Not("Date")]) == [0.25, 0.75, 0.0]

        quantiles = pframe([[1, 1], [2, 2], [1, 1], [1, 1]], idx)
        caps = pframe([[1, NaN], [1, 1], [0, 0], [1, 1]], idx)
        weights = quantile_weights(quantiles, 1, caps)
        @test collect(weights[1, Not("Date")]) == [1.0, 0.0]
        @test collect(weights[2, Not("Date")]) == [0.0, 0.0]
        @test collect(weights[3, Not("Date")]) == [0.0, 0.0]

        @test_throws ArgumentError quantile_weights(pframe(fill([1, 1], 4), idx), 1, pframe(fill([1, -1], 4), idx))
    end

    @testset "portfolio_returns" begin
        quantiles = to_quantiles(factor_df(), 3)
        caps = transform(asset_returns(), ASSETS .=> (c -> abs.(c) .+ 0.01) .=> ASSETS)
        for weight_by in (nothing, caps)
            expected = quantile_returns(quantiles, asset_returns(), weight_by)
            for q in (1, 3)
                book = portfolio_returns(quantile_weights(quantiles, q, weight_by), asset_returns())
                @test book.Date == expected.Date
                @test approx(collect(book.Gross), collect(expected[!, "Q$q"]))
            end
        end

        weights = pframe(fill([0.5, 0.5], 4), idx)
        returns = pframe([[0, 0], [0.10, -0.10], [0, 0], [0, 0]], idx)
        book = portfolio_returns(weights, returns; cost = 0.01)
        @test approx(on(book, idx[2], "Gross"), 0.0)
        # A drifted to 55% and B to 45%: restoring 50/50 trades 5% of the book each way.
        @test approx(on(book, idx[3], "Turnover"), 0.05)
        @test approx(on(book, idx[3], "Cost"), 2 * 0.01 * 0.05)
        @test approx(on(book, idx[3], "Net"), -0.001)
        @test approx(on(book, idx[4], "Turnover"), 0.0)

        # The first formation is not charged.
        book = portfolio_returns(pframe(fill([0.5, 0.5], 4), idx), pframe(fill([0.01, 0.02], 4), idx); cost = 0.01)
        @test !(idx[1] in book.Date)
        @test ismissing(on(book, idx[2], "Turnover"))
        @test on(book, idx[2], "Cost") == 0.0
        @test on(book, idx[2], "Net") == on(book, idx[2], "Gross")

        # Holding lets weights drift.
        returns = pframe([[0, 0], [0.10, -0.10], [0.0, 0.20], [0, 0]], idx)
        book = portfolio_returns(weights, returns; holding = 2)
        # No trade at t1: t2 is earned on the drifted 55/45 book.
        @test approx(on(book, idx[3], "Gross"), 0.45 * 0.20)
        @test on(book, idx[3], "Turnover") == 0.0
        # Rebalanced at t2 from the book drifted again by t2's returns.
        drifted_a = 0.55 / 1.09
        @test approx(on(book, idx[4], "Turnover"), abs(drifted_a - 0.5))
        # Rebalancing every period earns the 50/50 return instead.
        @test approx(on(portfolio_returns(weights, returns), idx[3], "Gross"), 0.10)

        # Turnover is quantile_turnover without drift or resizing.
        flat = matrix_frame(monthly_index(), zeros(36, 10), ASSETS)
        book = portfolio_returns(quantile_weights(quantiles, 3), flat)
        qt = quantile_turnover(quantiles, 3)
        qt_on = Dict(zip(qt.Date, qt.Q3))
        dates = monthly_index()
        position = Dict(zip(dates, eachindex(dates)))
        labels = Matrix(quantiles[:, ASSETS])
        size = [count(isequal(3), view(labels, i, :)) for i in eachindex(dates)]
        # The trade at t (reported at t+1) against quantile_turnover at t.
        expected = [get(qt_on, dates[position[d] - 1], missing) for d in book.Date]
        same_size = [position[d] >= 3 && size[position[d] - 1] == size[position[d] - 2] for d in book.Date]
        @test count(same_size) > 10
        @test approx(collect(book.Turnover[same_size]), collect(expected[same_size]))
        # When the book shrinks or grows, the remaining names are resized too.
        resized = findall(.!same_size)[2:end]
        @test all(book.Turnover[resized] .>= expected[resized] .- 1e-12)

        # A missing return leaves the book.
        returns = pframe([[0, 0], [NaN, 0.04], [0.50, 0.02], [0, 0]], idx)
        book = portfolio_returns(weights, returns; holding = 3)
        @test approx(on(book, idx[2], "Gross"), 0.04)
        # A is gone until the next rebalance, so its +50% is not earned.
        @test approx(on(book, idx[3], "Gross"), 0.02)

        # A rebalance without a target keeps the book.
        targets = pframe([[0.5, 0.5], [0, 0], [0, 0], [0, 0]], idx)
        returns = pframe([[0, 0], [0.10, -0.10], [0.0, 0.20], [0, 0]], idx)
        book = portfolio_returns(targets, returns)
        @test approx(on(book, idx[3], "Gross"), 0.45 * 0.20)
        @test all(==(0), book.Turnover[2:end])

        book = portfolio_returns(pframe(fill([0, 0], 4), idx), pframe(fill([0.01, 0.02], 4), idx))
        @test nrow(book) == 0
        @test names(book) == ["Date", "Gross", "Turnover", "Cost", "Net"]

        returns = pframe(fill([0.01, 0.02], 4), idx)
        @test_throws ArgumentError portfolio_returns(pframe(fill([1.5, -0.5], 4), idx), returns)
        @test_throws ArgumentError portfolio_returns(weights, returns[2:end, :])
        for holding in (0, 1.5, true)
            @test_throws ArgumentError portfolio_returns(weights, returns; holding)
        end
        for cost in (-0.01, NaN, true, "1bp")
            @test_throws ArgumentError portfolio_returns(weights, returns; cost)
        end
    end

    @testset "long_short_returns" begin
        quantiles = to_quantiles(factor_df(), 3)
        spread = long_short_returns(quantiles, asset_returns(); cost = 0.002)
        q_returns = quantile_returns(quantiles, asset_returns())
        q_on = Dict(zip(q_returns.Date, eachrow(q_returns)))
        @test approx(collect(spread.Gross), [q_on[d].Q3 - q_on[d].Q1 for d in spread.Date])
        @test names(spread) == ["Date", "Long", "Short", "Gross", "Cost", "Net", "Long Turnover", "Short Turnover"]
        @test spread.Net == spread.Gross .- spread.Cost
        expected_cost = 2 * 0.002 .* coalesce.(spread[!, "Long Turnover"] .+ spread[!, "Short Turnover"], 0.0)
        @test approx(collect(spread.Cost), expected_cost)

        spread = long_short_returns(quantiles, asset_returns(); long = 1, short = 2)
        @test approx(collect(spread.Long), [q_on[d].Q1 for d in spread.Date])

        @test_throws ArgumentError long_short_returns(quantiles, asset_returns(); long = 2, short = 2)
        @test_throws ArgumentError long_short_returns(quantiles, asset_returns(); long = 7)
        empty = transform(quantiles, ASSETS .=> (c -> fill(missing, length(c))) .=> ASSETS)
        @test_throws ArgumentError long_short_returns(empty, asset_returns())
    end
end

@testset "blank return rows" begin
    idx = month_ends("2020-01-31", 6)
    weights = pframe(fill([0.5, 0.5], 6), idx)
    q = pframe(fill([1, 2], 6), idx)
    inner = pframe([[0.01, 0.02], [NaN, NaN], [0.01, 0.0], [NaN, NaN], [NaN, NaN], [0.02, 0.01]], idx)
    message = "returns has no values on 2020-02-29 (and 2 other dates), between dates that have them; " *
              "drop or fill those rows"
    @test raises(() -> portfolio_returns(weights, inner), ArgumentError, message)
    @test raises(() -> long_short_returns(q, inner), ArgumentError, message)
    @test raises(() -> quantile_returns(q, inner), ArgumentError, message)
    one = pframe([[0.01, 0.02], [NaN, NaN], [0.01, 0.0], [0.0, 0.01], [0.01, 0.01], [0.02, 0.01]], idx)
    @test raises(ArgumentError, "returns has no values on 2020-02-29, between dates") do
        portfolio_returns(weights, one)
    end
    # Without dates, the row.
    @test raises(ArgumentError, "returns has no values on row 2, between rows that have them") do
        portfolio_returns(DataFrame(A = fill(0.5, 3), B = fill(0.5, 3)),
                          DataFrame(A = [0.01, missing, 0.02], B = [0.0, missing, 0.01]))
    end

    # Leading and trailing blank rows are allowed, and so is no return at all.
    edges = pframe([[NaN, NaN], [0.01, 0.02], [0.01, 0.0], [0.0, 0.01], [NaN, NaN], [NaN, NaN]], idx)
    @test portfolio_returns(weights, edges).Date == idx[2:4]
    @test long_short_returns(q, edges).Date == idx[2:4]
    @test quantile_returns(q, edges).Date == idx[2:4]
    blank = pframe(fill([NaN, NaN], 6), idx)
    @test nrow(portfolio_returns(weights, blank)) == 0
    @test nrow(quantile_returns(q, blank)) == 0
end

@testset "a book without returns holds cash" begin
    idx = month_ends("2020-01-31", 7)
    # Only A is held; A has no return on the third date.
    weights = pframe(fill([1.0, 0.0], 7), idx)
    returns = pframe([[0.0, 0.0], [0.10, 0.01], [NaN, 0.02], [0.20, 0.03], [0.05, 0.01], [0.0, 0.02], [0.10, 0.01]], idx)
    book = portfolio_returns(weights, returns; holding = 3, cost = 0.01)
    # Every date after formation is kept.
    @test book.Date == idx[2:7]
    @test approx(on(book, idx[2], "Gross"), 0.10)
    # Cash earns nothing until the rebalance on the fourth date ...
    @test on(book, idx[3], "Gross") == 0.0
    @test on(book, idx[4], "Gross") == 0.0
    @test on(book, idx[3], "Turnover") == 0.0
    # ... which buys the whole book: turnover 0.5, cost 2 × 0.01 × 0.5.
    @test approx(on(book, idx[5], "Turnover"), 0.5)
    @test approx(on(book, idx[5], "Cost"), 0.01)
    @test approx(on(book, idx[5], "Gross"), 0.05)
    @test on(book, idx[7], "Turnover") == 0.0

    # A book wiped out holds cash too.
    returns = pframe([[0.0, 0.0], [-1.0, 0.01], [0.10, 0.02], [0.20, 0.03], [0.05, 0.01], [0.0, 0.02], [0.10, 0.01]], idx)
    book = portfolio_returns(weights, returns; holding = 3)
    @test on(book, idx[2], "Gross") == -1.0
    @test on(book, idx[3], "Gross") == 0.0
    @test approx(on(book, idx[5], "Gross"), 0.05)
    @test approx(on(book, idx[5], "Turnover"), 0.5)
end

@testset "leading blank returns anchor the schedule" begin
    idx = month_ends("2020-01-31", 7)
    weights = pframe(fill([0.5, 0.5], 7), idx)
    returns = pframe([[NaN, NaN], [NaN, NaN], [0.10, -0.10], [0.0, 0.0], [0.05, 0.0], [0.0, 0.03], [0.02, 0.01]], idx)
    book = portfolio_returns(weights, returns; holding = 2)
    # Formed on the second date, the base of the first return, and rebalanced on the fourth and sixth.
    @test book.Date == idx[3:7]
    @test ismissing(on(book, idx[3], "Turnover"))
    @test on(book, idx[4], "Turnover") == 0.0
    # The fourth date's trade restores 50/50 from 55/45.
    @test approx(on(book, idx[5], "Turnover"), 0.05)
    @test on(book, idx[6], "Turnover") == 0.0
end

@testset "portfolio tests added with the cash fix (Python)" begin
    idx = month_ends("2020-01-31", 4)
    weights, returns = pframe(fill([0.5, 0.5], 4), idx), pframe(fill([0.01, 0.02], 4), idx)
    shuffled = [1, 3, 2, 4]
    @test raises(ArgumentError, "weights has dates out of order") do
        portfolio_returns(weights[shuffled, :], returns[shuffled, :])
    end
    repeated = [1, 2, 2, 4]
    @test raises(ArgumentError, "more than one row for 2020-02-29") do
        portfolio_returns(weights[repeated, :], returns[repeated, :])
    end

    # test_internal_blank_row_raises
    returns = pframe([[0.01, 0.02], [NaN, NaN], [0.01, 0.02], [0.01, 0.02]], idx)
    @test raises(ArgumentError, "no values on 2020-02-29, between") do
        portfolio_returns(weights, returns)
    end
    returns = pframe([[0.01, 0.02], [NaN, NaN], [NaN, NaN], [0.01, 0.02]], idx)
    @test raises(ArgumentError, "2020-02-29 (and 1 other dates)") do
        portfolio_returns(weights, returns)
    end

    # test_leading_and_trailing_blank_rows_are_allowed
    idx = month_ends("2020-01-31", 7)
    weights = pframe(fill([0.5, 0.5], 7), idx)
    returns = pframe([[NaN, NaN], [NaN, NaN], [0.01, 0.03], [0.0, 0.0], [0.02, 0.04], [NaN, NaN], [NaN, NaN]], idx)
    book = portfolio_returns(weights, returns; holding = 2)
    # Formed at t1, the day before returns start, and rebalanced at t3: its trade shows at t4.
    @test book.Date == idx[3:5]
    @test ismissing(on(book, idx[3], "Turnover"))
    @test on(book, idx[4], "Turnover") == 0.0
    @test on(book, idx[5], "Turnover") > 0

    # test_a_leg_that_empties_keeps_the_other_legs_dates
    idx = month_ends("2020-01-31", 5)
    quantiles = pframe(fill([1, 2, 2], 5), idx, "ABC")
    returns = pframe([[0, 0, 0], [NaN, 0.02, 0.04], [0.01, 0.02, 0.04], [0.01, 0.02, 0.04], [0.01, 0.02, 0.04]],
                     idx, "ABC")
    spread = long_short_returns(quantiles, returns; holding = 2)
    @test spread.Date == idx[2:5]
    @test approx(on(spread, idx[2], "Long"), 0.03)
    @test [on(spread, idx[2], "Short"), on(spread, idx[3], "Short")] == [0.0, 0.0]
    @test on(spread, idx[5], "Short Turnover") == 0.0
    @test on(spread, idx[4], "Short Turnover") == 0.5

    # TestLongShortReturns.test_internal_blank_row_raises
    quantiles = to_quantiles(factor_df(), 3)
    holed = allowmissing(asset_returns())
    holed[6, ASSETS] .= missing
    @test raises(ArgumentError, "no values on") do
        long_short_returns(quantiles, holed)
    end
end
