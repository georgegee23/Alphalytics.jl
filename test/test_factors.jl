# Port of tests/test_factors.py: forward returns, IC, quantiles and turnover.

using Distributions: TDist, ccdf

"""`df` with every value column moved down `k` rows (up for negative `k`), as pandas `shift(k)`."""
function shift_frame(df::AbstractDataFrame, k::Integer)
    out = DataFrame()
    n = nrow(df)
    for name in names(df)
        col = df[!, name]
        if eltype(col) <: Union{Missing, Dates.TimeType} && name == "Date"
            out[!, name] = col
        else
            out[!, name] = [1 <= i - k <= n ? col[i - k] : missing for i in 1:n]
        end
    end
    return out
end

"""A factor that knows next period's return, plus noise."""
function predictive()
    R = ASSET_RETURNS
    F = [i < 36 ? R[i + 1, j] + PREDICTIVE_NOISE[i, j] : missing for i in 1:36, j in 1:10]
    return matrix_frame(monthly_index(), F, ASSETS), asset_returns()
end

ic_values(df) = collect(skipmissing(df.IC))
ttest_pvalue(x) = 2 * ccdf(TDist(length(x) - 1), abs(mean(x) / (std(x) / sqrt(length(x)))))

@testset "forward_returns" begin
    fwd = forward_returns([0.10, 0.20, -0.10, 0.05, 0.03], 2)
    @test approx(fwd[1], 1.20 * 0.90 - 1)
    @test approx(fwd[3], 1.05 * 1.03 - 1)
    @test all(ismissing, fwd[4:5])

    @test isequal(forward_returns(asset_returns(), 1), shift_frame(asset_returns(), -1))

    fwd = forward_returns([0.01, 0.02, NaN, 0.03, 0.04], 2)
    # Both windows that contain the missing month are missing, not 2% or 3%.
    @test ismissing(fwd[1]) && ismissing(fwd[2])
    # The window after the gap is complete again.
    @test approx(fwd[3], 1.03 * 1.04 - 1)

    fwd = forward_returns([0.01, -1.0, 0.50, 0.20, 0.10], 2)
    @test fwd[1] == -1.0
    # The wiped-out period has left the window.
    @test approx(fwd[2], 1.50 * 1.20 - 1)

    for bad in (0, -1, 1.5, true)
        @test_throws ArgumentError forward_returns(asset_returns(), bad)
    end
end

@testset "information_coefficient" begin
    # The factor at t equals the return at t+1: a perfect one-period IC.
    ic = information_coefficient(shift_frame(asset_returns(), -1), asset_returns())
    @test all(x -> approx(x, 1.0), ic_values(ic))
    @test names(ic) == ["Date", "IC"]

    # A factor equal to the return already earned at t has no edge.
    @test abs(mean(ic_values(information_coefficient(asset_returns(), asset_returns())))) < 0.5

    ic = information_coefficient(factor_df(), asset_returns())
    @test ic.Date == monthly_index()
    @test all(x -> -1 <= x <= 1, ic_values(ic))
    @test ismissing(ic.IC[end])

    @test_throws ArgumentError information_coefficient(factor_df()[2:end, :], asset_returns())
    # An asset missing from one input must not drop out silently.
    @test_throws ArgumentError information_coefficient(select(factor_df(), Not("Asset0")), asset_returns())
    @test_throws ArgumentError time_series_ic(factor_df(), select(asset_returns(), Not("Asset0")))
    @test_throws ArgumentError information_coefficient(factor_df(), asset_returns(); method = :rank)

    result = time_series_ic(factor_df(), asset_returns())
    @test result isa DataFrame
    @test result.asset == ASSETS
end

"""Within each group the factor orders the next returns perfectly, but the group with
the lower factor values earns more, so the pooled IC is negative."""
function two_groups()
    idx = month_ends("2020-01-31", 6)
    cols = string.(collect("ABCDEF"))
    factor = matrix_frame(idx, repeat([1.0 2.0 3.0 11.0 12.0 13.0], 6), cols)
    returns = matrix_frame(idx, repeat([0.11 0.12 0.13 0.01 0.02 0.03], 6), cols)
    groups = Dict(zip(cols, ["x", "x", "x", "y", "y", "y"]))
    return factor, returns, groups
end

@testset "grouped IC" begin
    factor, returns, groups = two_groups()
    @test all(<(0), ic_values(information_coefficient(factor, returns)))
    for method in (:spearman, :pearson)
        ic = information_coefficient(factor, returns; method, groups)
        @test all(x -> approx(x, 1.0), ic_values(ic))
        @test ismissing(ic.IC[end])
    end

    f, r = predictive()
    labels = repeat(["x", "y"], 5)
    by_asset = Dict(zip(ASSETS, labels))
    by_date = matrix_frame(monthly_index(), repeat(permutedims(labels), 36), ASSETS)
    @test isequal(information_coefficient(f, r; groups = by_asset), information_coefficient(f, r; groups = by_date))

    sizes = Dict(zip(ASSETS, [fill("x", 6); fill("y", 4)]))
    pooled = ic_values(information_coefficient(f, r; groups = sizes))
    x_cols, y_cols = ASSETS[1:6], ASSETS[7:10]
    ic_of(cols) = information_coefficient(f[:, ["Date"; cols]], r[:, ["Date"; cols]]).IC
    within = collect(skipmissing((6 .* ic_of(x_cols) .+ 4 .* ic_of(y_cols)) ./ 10))
    @test isapprox(mean(pooled), mean(within); atol = 0.02)

    z = copy(groups)
    z["F"] = "z"
    @test all(x -> approx(x, 1.0), ic_values(information_coefficient(factor, returns; groups = z)))
    alone = Dict(zip(string.(collect("ABCDEF")), string.(collect("uvwxyz"))))
    @test all(ismissing, information_coefficient(factor, returns; groups = alone).IC)

    no_a = copy(groups)
    delete!(no_a, "A")
    @test all(x -> approx(x, 1.0), ic_values(information_coefficient(factor, returns; groups = no_a)))

    @test_throws ArgumentError information_coefficient(factor, returns; method = :kendall, groups)
    @test_throws ArgumentError information_coefficient(factor, returns; groups = fill("x", 6))
    short = matrix_frame(month_ends("2020-02-29", 5), fill("x", 5, 6), string.(collect("ABCDEF")))
    @test_throws ArgumentError information_coefficient(factor, returns; groups = short)

    xy = matrix_frame(monthly_index(), GROUPS_XY, ASSETS)
    ic = ic_values(information_coefficient(f, r; groups = xy))
    @test approx(ic_summary(f, r; groups = xy).Mean[1], mean(ic))
    # A single-period lag keeps the groups of the factor's own date.
    decay = ic_decay(f, r, 3; cumulative = false, groups = xy)
    lag3 = ic_values(information_coefficient(shift_frame(f, 2), r; groups = shift_frame(xy, 2)))
    @test approx(rowval(decay, "Periods", 3, "Mean"), mean(lag3))
end

@testset "ic_summary" begin
    f, r = predictive()
    table = ic_summary(f, r; alternative = :two_sided)
    @test names(table) == ["Periods", "Mean", "Std", "ICIR", "Skew", "Kurtosis", "T P-Value",
                           "Wilcoxon P-Value", "IC > 0", "Sign P-Value", "Observations"]
    @test table.Periods == [1]
    ic = ic_values(information_coefficient(f, r))
    row = table[1, :]
    @test approx(row.Mean, mean(ic))
    @test approx(row.ICIR, mean(ic) / std(ic))
    @test approx(row["T P-Value"], ttest_pvalue(ic))
    @test approx(row["IC > 0"], mean(ic .> 0))
    @test row.Observations == length(ic)
    # The same with the alternative given as a string, as in Python.
    @test isequal(ic_summary(f, r; alternative = "two-sided"), table)

    periods = 4
    row = ic_summary(f, r, periods; alternative = :two_sided)[1, :]
    x = ic_values(information_coefficient(f, r, periods))
    n = length(x)
    # Hansen-Hodrick: autocovariances up to lag periods - 1 in full, n - 1 divisor.
    e = x .- mean(x)
    lr = sum(e .* e)
    for k in 1:3
        lr += 2 * sum(e[t] * e[t - k] for t in (k + 1):n)
    end
    @test lr > 0
    lr /= n - 1
    t_hh = mean(x) / sqrt(lr / n)
    @test approx(row["T P-Value"], 2 * ccdf(TDist(n - 1), abs(t_hh)))
    @test !approx(row["T P-Value"], ttest_pvalue(x))
    # Rank tests on ICs whose forward windows do not overlap.
    sample = x[1:periods:end]
    @test approx(row["Wilcoxon P-Value"], AL._wilcoxon_pvalue(sample, :two_sided))
    @test approx(row["Sign P-Value"], AL._binom_pvalue(count(>(0), sample), length(sample), :two_sided))
    @test row["Wilcoxon P-Value"] != AL._wilcoxon_pvalue(x, :two_sided)
    # Descriptive columns still use every IC.
    @test row.Observations == n
    @test approx(row["IC > 0"], mean(x .> 0))

    row = ic_summary(shift_frame(asset_returns(), -1), asset_returns())[1, :]
    @test approx(row.Mean, 1.0)
    @test row["T P-Value"] == 0.0
    @test ismissing(row.ICIR)

    @test_throws ArgumentError ic_summary(factor_df(), asset_returns(); alternative = :bigger)
    flat = frame(monthly_index(), "A" => fill(1.0, 36))
    @test_throws ArgumentError ic_summary(flat, flat)
end

@testset "ic_summary counts overlap in dates across a gap" begin
    f, r = predictive()
    periods = 3
    f[10:11, Not("Date")] .= missing          # no IC on dates 10 and 11
    row = ic_summary(f, r, periods)[1, :]
    ic = information_coefficient(f, r, periods).IC
    @test all(ismissing, ic[10:11]) && all(ismissing, ic[(end - periods + 1):end])
    @test count(!ismissing, ic) == length(ic) - 5

    # Autocovariances of ICs exactly k dates apart; a pair with a missing side adds nothing.
    x = collect(skipmissing(ic))
    e = [ismissing(v) ? 0.0 : v - mean(x) for v in ic]
    lr = sum(e .* e) + 2 * sum(sum(e[(k + 1):end] .* e[1:(end - k)]) for k in (1, 2))
    lr /= length(x) - 1
    t_hh = mean(x) / sqrt(lr / length(x))
    @test approx(row["T P-Value"], 2 * ccdf(TDist(length(x) - 1), abs(t_hh)))
    # Counting ICs instead of dates would pair dates 9 and 12 as one apart.
    @test !isapprox(row["T P-Value"], AL._overlap_t_pvalue(x, periods, :two_sided); rtol = 1e-6)

    # Rank tests: ICs at least 3 dates apart, in order from the first. After
    # date 7 the next IC is on date 12, not on date 13 (every third IC).
    sample = ic[[1, 4, 7, (12:periods:(length(ic) - periods))...]]
    @test !any(ismissing, sample)
    sample = collect(Float64, sample)
    @test approx(row["Wilcoxon P-Value"], AL._wilcoxon_pvalue(sample, :two_sided))
    @test approx(row["Sign P-Value"], AL._binom_pvalue(count(>(0), sample), length(sample), :two_sided))
    @test row.Observations == length(x)
end

@testset "Hansen-Hodrick falls back to Newey-West" begin
    # ICs that swing sign every period: the autocovariances in full sum to a
    # negative variance, the Bartlett-weighted ones do not.
    x = SWINGING_IC
    n = length(x)
    e = x .- mean(x)
    gamma0, gamma1 = sum(e .* e), sum(e[2:end] .* e[1:(end - 1)])
    @test gamma0 + 2 * gamma1 < 0
    nw = (gamma0 + 2 * 0.5 * gamma1) / (n - 1)
    t_nw = mean(x) / sqrt(nw / n)
    @test approx(AL._overlap_t_pvalue(x, 2, :two_sided), 2 * ccdf(TDist(n - 1), abs(t_nw)))
    @test approx(AL._overlap_t_pvalue(x, 1, :two_sided), ttest_pvalue(x))
end

@testset "ic_decay" begin
    f, r = predictive()
    decay = ic_decay(f, r, 3)
    @test decay.Periods == [1, 2, 3]
    for periods in (1, 3)
        @test isequal(collect(decay[periods, :]), collect(ic_summary(f, r, periods)[1, :]))
    end

    decay = ic_decay(f, r, 3; cumulative = false)
    lag3 = ic_values(information_coefficient(shift_frame(f, 2), r))
    @test approx(decay.Mean[3], mean(lag3))
    @test approx(decay[3, "T P-Value"], ttest_pvalue(lag3))
    # Lag 1 is the same either way.
    @test isequal(collect(decay[1, :]), collect(ic_decay(f, r, 1)[1, :]))
    # The factor only knows next period's return: later single periods have no edge.
    @test decay.Mean[1] > 0.5 > abs(decay.Mean[3])

    returns = matrix_frame(month_ends("2020-01-31", 24), DECAY_RETURNS, string.(collect("ABCDEF")))
    @test approx(ic_decay(shift_frame(returns, -1), returns, 1).Mean[1], 1.0)
end

label_row(df, i) = collect(df[i, Not("Date")])

"""Month-end rows of numbers (NaN for missing), padded with missing to the longest row."""
function rows_frame(rows...)
    width = maximum(length, rows)
    M = [j <= length(row) && !isnan(row[j]) ? Float64(row[j]) : missing for row in rows, j in 1:width]
    return matrix_frame(month_ends("2020-01-31", length(rows)), M, string.(0:(width - 1)))
end

@testset "to_quantiles" begin
    result = to_quantiles(factor_df(), 5; axis = 1)
    @test size(result) == size(factor_df())
    @test issubset(Set(skipmissing(Matrix(result[:, ASSETS]))), Set(1:5))

    @test_throws MethodError to_quantiles("not a df", 3)
    for bad in (-1, 0, 2.0, true)
        @test_throws ArgumentError to_quantiles(factor_df(), bad)
    end
    @test isequal(to_quantiles(factor_df(), Int32(5)), to_quantiles(factor_df(), 5))
    @test_throws ArgumentError to_quantiles(factor_df(), 3; axis = 2)

    small = frame(month_ends("2020-01-31", 3), "A" => [1.0, 3.0, 5.0], "B" => [2.0, 4.0, 6.0])
    @test isequal(to_quantiles(small, 2), to_quantiles(small, 2; axis = 1))

    # Same buckets as qcut: 23 assets in 5 buckets put no value on a boundary.
    qcut = matrix_frame(month_ends("2020-01-31", 6), QCUT_FACTOR, string.(0:22))
    @test Matrix(to_quantiles(qcut, 5)[:, Not("Date")]) == QCUT_LABELS

    # A value on a boundary goes to the lower bucket: the 1/3 and 2/3
    # quantiles of 0 .. 6 are exactly 2 and 4.
    result = to_quantiles(rows_frame([10, 20, 30, 40], 0:6), 3)
    @test label_row(result, 1)[1:4] == [1, 1, 2, 3]
    @test label_row(result, 2) == [1, 1, 1, 2, 2, 3, 3]

    # Ties share the label of their average position: six zeros sit at
    # positions 0-5, on average 2.5 of 9, bucket 2. Q1 and Q3 are empty that
    # date, but no date is dropped.
    result = to_quantiles(rows_frame([0, 0, 0, 0, 0, 0, 1, 2, 3, 4], [fill(0, 5); fill(1, 5)]), 5)
    @test label_row(result, 1) == [2, 2, 2, 2, 2, 2, 4, 4, 5, 5]
    @test label_row(result, 2) == [fill(2, 5); fill(4, 5)]

    # A constant or short slice is missing.
    result = to_quantiles(rows_frame([1, 1, 1, 1], [1, 2, 3, NaN]), 4)
    @test all(ismissing, Matrix(result[:, Not("Date")]))
    @test label_row(to_quantiles(rows_frame([5, 6, NaN, 7]), 3), 1)[1:2] == [1, 2]

    # axis=0 ranks each column, as axis=1 does each row of the transpose.
    by_column = to_quantiles(factor_df(), 4; axis = 0)
    transposed = to_quantiles(DataFrame(permutedims(FACTOR), string.(1:36)), 4)
    @test isequal(Matrix(by_column[:, ASSETS]), permutedims(Matrix(transposed)))
end

@testset "grouped quantiles" begin
    cols = string.(collect("ABCDEFGH"))
    # Group x holds the four lowest values, group y the four highest.
    factor = matrix_frame(month_ends("2020-01-31", 3), repeat([1.0 2.0 3.0 4.0 11.0 12.0 13.0 14.0], 3), cols)

    groups = Dict(zip(cols, string.(collect("xxxxyyyy"))))
    @test label_row(to_quantiles(factor, 2; groups), 1) == [1, 1, 2, 2, 1, 1, 2, 2]
    # Without groups, group x fills the bottom half.
    @test label_row(to_quantiles(factor, 2), 1) == [1, 1, 1, 1, 2, 2, 2, 2]

    changing = matrix_frame(factor.Date, permutedims(hcat(string.(collect("xxxxyyyy")), string.(collect("xyxyxyxy")),
                                                          string.(collect("xxxxyyyy")))), cols)
    result = to_quantiles(factor, 2; groups = changing)
    @test label_row(result, 2) == [1, 1, 1, 1, 2, 2, 2, 2]
    @test label_row(result, 3) == [1, 1, 2, 2, 1, 1, 2, 2]

    partial = Dict(zip(cols[2:end], string.(collect("xxxyyyz"))))
    result = to_quantiles(factor, 2; groups = partial)
    # A has no group, and z has one asset: too few for two bins.
    @test all(ismissing, Matrix(result[:, ["A", "H"]]))
    @test collect(result[1, cols[2:7]]) == [1, 1, 2, 1, 1, 2]

    # One group covering every asset is the whole cross-section.
    F = Matrix{Union{Missing, Float64}}(round.(FACTOR))  # plenty of ties
    F[4, :] .= 1.0                                      # a constant date
    F[6, 1:8] .= missing                                # a date too short to bucket
    tied = matrix_frame(monthly_index(), F, ASSETS)
    @test isequal(to_quantiles(tied, 3; groups = Dict(a => "all" for a in ASSETS)), to_quantiles(tied, 3))

    @test_throws ArgumentError to_quantiles(factor, 2; axis = 0, groups = Dict(c => "x" for c in cols))
end

@testset "quantile_members" begin
    members = quantile_members(DataFrame("A" => [1, 2], "B" => [1, missing]), 1)
    @test Matrix(members) == [true true; false false]
end

@testset "quantile_returns" begin
    quantiles = to_quantiles(factor_df(), 3; axis = 1)
    @test names(quantile_returns(quantiles, asset_returns())) == ["Date", "Q1", "Q2", "Q3"]

    idx = month_ends("2020-01-31", 3)
    q = frame(idx, "A" => [1, 2, 1], "B" => [2, 1, 2])
    r = frame(idx, "A" => [100.0, 1.0, 2.0], "B" => [100.0, 2.0, 1.0])
    result = quantile_returns(q, r)
    # Quantiles from t0 earn the returns at t1: Q1 -> A -> 1, Q2 -> B -> 2.
    @test approx(rowval(result, "Date", idx[2], "Q1"), 1.0)
    @test approx(rowval(result, "Date", idx[2], "Q2"), 2.0)
    @test !(idx[1] in result.Date)

    @test_throws ArgumentError quantile_returns(quantiles, frame(monthly_index(), "X" => zeros(36)))

    idx = month_ends("2020-01-31", 2)
    q = frame(idx, "A" => [1, 1], "B" => [1, 1], "C" => [2, 2])
    r = frame(idx, "A" => [0.0, 0.10], "B" => [0.0, 0.02], "C" => [0.0, 0.05])
    # Weights at t0 size the book that earns t1; the t1 weights come too late.
    w = frame(idx, "A" => [1.0, 3.0], "B" => [3.0, 1.0], "C" => [2.0, missing])
    result = quantile_returns(q, r, w)
    @test approx(rowval(result, "Date", idx[2], "Q1"), (1 * 0.10 + 3 * 0.02) / 4)
    @test approx(rowval(result, "Date", idx[2], "Q2"), 0.05)

    q = frame(idx, "A" => [1, 1], "B" => [1, 1], "C" => [1, 1])
    r = frame(idx, "A" => [0.0, 0.10], "B" => [0.0, 0.02], "C" => [0.0, 0.50])
    w = frame(idx, "A" => [1.0, 1.0], "B" => [1.0, 1.0], "C" => [0.0, 0.0])
    @test approx(rowval(quantile_returns(q, r, w), "Date", idx[2], "Q1"), 0.06)
    w.C = [missing, missing]
    @test approx(rowval(quantile_returns(q, r, w), "Date", idx[2], "Q1"), 0.06)

    negative = transform(asset_returns(), ASSETS .=> (c -> -abs.(c)) .=> ASSETS)
    @test_throws ArgumentError quantile_returns(quantiles, asset_returns(), negative)
    positive = transform(asset_returns(), ASSETS .=> (c -> abs.(c)) .=> ASSETS)
    @test_throws ArgumentError quantile_returns(quantiles, asset_returns(), positive[2:end, :])
end

@testset "quantile_forward_returns" begin
    quantiles = to_quantiles(factor_df(), 3)
    earned = quantile_returns(quantiles, asset_returns())
    formed = quantile_forward_returns(quantiles, asset_returns(), 1)
    next_date = Dict(zip(monthly_index()[1:end-1], monthly_index()[2:end]))
    formed.Date = [next_date[d] for d in formed.Date]
    @test isequal(formed, earned)

    idx = month_ends("2020-01-31", 4)
    q = frame(idx, "A" => fill(1.0, 4), "B" => fill(1.0, 4))
    r = frame(idx, "A" => [0.0, 0.10, 0.10, 0.0], "B" => [0.0, 0.20, missing, 0.0])
    @test approx(rowval(quantile_forward_returns(q, r, 2), "Date", idx[1], "Q1"), 1.10 * 1.10 - 1)

    table = quantile_forward_table(quantiles, asset_returns(), 2)
    by_date = quantile_forward_returns(quantiles, asset_returns(), 2)
    @test names(table) == ["quantile", "Return", "Risk-Adjusted Return"]
    @test table.quantile == ["Q1", "Q2", "Q3"]
    @test approx(collect(table.Return), [mean(skipmissing(by_date[!, q])) for q in ["Q1", "Q2", "Q3"]])

    cols = ["A", "B", "C"]
    returns = matrix_frame(monthly_index(), fill(0.01, 36, 3), cols)
    quantiles = matrix_frame(monthly_index(), repeat([1 2 3], 36), cols)
    risk_adj = quantile_forward_table(quantiles, returns, 1)[!, "Risk-Adjusted Return"]
    @test !any(isinf, skipmissing(risk_adj))
end

@testset "factor autocorrelation" begin
    result = factor_autocorrelation(factor_df(), 1)
    @test result isa DataFrame
    @test nrow(result) == 10

    @test all(ismissing, factor_autocorrelation(frame(monthly_index()[1:2], "A" => [1.0, 2.0]), 1).factor_autocorrelation)

    gapped = frame(monthly_index()[1:5], "A" => [1.0, 2.0, missing, 4.0, 5.0])
    rho = only(factor_autocorrelation(gapped, 1).factor_autocorrelation)
    # Pairs (2, 1) and (5, 4): the lag keeps the calendar gap.
    @test approx(rho, cor([2.0, 5.0], [1.0, 4.0]))
    @test !approx(rho, cor([2.0, 4.0, 5.0], [1.0, 2.0, 4.0]))

    result = factor_autocorrelation(frame(monthly_index(), "Flat" => fill(1.0, 36), "Trend" => collect(0.0:35.0)))
    @test ismissing(val(result, "Flat", "factor_autocorrelation"))
    @test approx(val(result, "Trend", "factor_autocorrelation"), 1.0)

    decay = factor_autocorrelation_decay(factor_df(), 5)
    @test decay.Lag == 1:5
    @test approx(decay[3, 2], mean(skipmissing(factor_autocorrelation(factor_df(), 3).factor_autocorrelation)))

    k = 1:4
    steady = frame(monthly_index()[1:4], "A" => 1.0 .* k, "B" => 2.0 .* k, "C" => 3.0 .* k)  # values change, ranks do not
    result = factor_rank_autocorrelation(steady)
    @test ismissing(result[1, "Rank Autocorrelation"])
    @test all(x -> approx(x, 1.0), result[2:end, "Rank Autocorrelation"])
end

@testset "quantile_turnover" begin
    quantiles = to_quantiles(factor_df(), 3; axis = 1)
    result = quantile_turnover(quantiles, 1)
    @test result isa DataFrame
    @test all(x -> 0 <= x <= 1, skipmissing(result.Q1))

    book = DataFrame("A" => [1, 1], "B" => [2, 1], "C" => [2, 1])
    result = quantile_turnover(book, 1)
    @test ismissing(result.Q1[1])
    @test approx(result.Q1[2], 2 / 3)

    # One of four names replaced: a quarter of the book, not 1 - 3/5.
    book = DataFrame("A" => [1, 1], "B" => [1, 1], "C" => [1, 1], "D" => [1, 2], "E" => [2, 1])
    @test approx(quantile_turnover(book, 1).Q1[2], 0.25)
    @test approx(quantile_turnover(book, 2).Q2[2], 1.0)

    @test all(ismissing, quantile_turnover(matrix_frame(monthly_index()[1:5], fill(2, 5, 3), ["A", "B", "C"]), 1).Q1)

    result = quantile_turnover(quantiles)
    @test names(result) == ["Date", "Q1", "Q2", "Q3"]
    single = quantile_turnover(quantiles, 2)
    lookup = Dict(zip(single.Date, single.Q2))
    @test isequal(result.Q2, [get(lookup, d, missing) for d in result.Date])
end

# The tests behind the p-values, against exact values.
@testset "rank and sign tests" begin
    # Signed-rank, exact: all 8 differences positive is 1 of 2^8 sign patterns.
    @test approx(AL._wilcoxon_pvalue(collect(1.0:8.0), :two_sided), 2 / 256)
    @test approx(AL._wilcoxon_pvalue(collect(1.0:8.0), :greater), 1 / 256)
    @test approx(AL._wilcoxon_pvalue(collect(1.0:8.0), :less), 1.0)
    # Binomial: 7 of 8 is (1 + 8) / 256 in each tail.
    @test approx(AL._binom_pvalue(7, 8, :two_sided), 18 / 256)
    @test approx(AL._binom_pvalue(4, 8, :two_sided), 1.0)
    @test approx(AL._binom_pvalue(1, 8, :less), 9 / 256)
end

@testset "Kendall tau-b counts" begin
    # The O(n log n) count against every pair, on data with ties in x, in y and in both.
    function brute(x, y)
        n = length(x)
        net = xtie = ytie = 0
        for i in 1:(n - 1), j in (i + 1):n
            sx, sy = sign(x[i] - x[j]), sign(y[i] - y[j])
            xtie += sx == 0
            ytie += sy == 0
            net += Int(sx * sy)
        end
        total = n * (n - 1) ÷ 2
        return clamp(net / sqrt(total - xtie) / sqrt(total - ytie), -1.0, 1.0)
    end
    x = round.(FACTOR[:, 1:3][:] .* 2)            # 108 values, many ties
    y = round.(ASSET_RETURNS[:, 1:3][:] .* 50)
    @test AL._kendall(x, y) == brute(x, y)
    @test AL._kendall(vec(FACTOR), vec(ASSET_RETURNS)) == brute(vec(FACTOR), vec(ASSET_RETURNS))
    @test AL._kendall(x, x) == 1.0
    @test AL._kendall(x, -x) == -1.0
    # -0.0 and 0.0 are one value.
    @test AL._kendall([-0.0, 0.0, 1.0, 2.0], [1.0, 2.0, 3.0, 4.0]) == brute([0.0, 0.0, 1.0, 2.0], [1.0, 2.0, 3.0, 4.0])
    @test isnan(AL._kendall([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))
    @test isnan(AL._kendall([1.0, NaN], [1.0, 2.0]))
end

@testset "factor functions check their dates" begin
    # forward_returns
    @test raises(ArgumentError, "out of order") do
        forward_returns(asset_returns()[end:-1:1, :])
    end
    @test raises(ArgumentError, "more than one row") do
        forward_returns(asset_returns()[[1, 2, 2, 3], :])
    end

    # TestDateOrder.test_factor_functions: the factor's dates swapped, the values kept.
    dates = monthly_index()
    shuffled = dates[[2; 1; 3:36]]
    with_dates(df, d) = (out = copy(df); out.Date = d; out)
    bad_factor = with_dates(factor_df(), shuffled)
    bad_returns = with_dates(asset_returns(), shuffled)
    @test raises(ArgumentError, "factor has dates out of order") do
        information_coefficient(bad_factor, bad_returns)
    end
    @test raises(ArgumentError, "factor has dates out of order") do
        to_quantiles(bad_factor, 3)
    end
    @test raises(ArgumentError, "out of order") do
        factor_rank_autocorrelation(bad_factor)
    end
    quantiles = with_dates(to_quantiles(factor_df(), 3), shuffled)
    @test raises(ArgumentError, "quantiles has dates out of order") do
        quantile_returns(quantiles, bad_returns)
    end
    @test raises(ArgumentError, "quantiles has dates out of order") do
        quantile_turnover(quantiles, 1)
    end

    # TestQuantileReturns.test_internal_blank_row_raises
    quantiles = to_quantiles(factor_df(), 3)
    blank = allowmissing(asset_returns())
    for i in (1, 5, 36)
        blank[i, ASSETS] .= missing
    end
    @test raises(ArgumentError, "no values on $(dates[5]), between") do
        quantile_returns(quantiles, blank)
    end
    # Blank rows at the ends are allowed.
    blank[5, ASSETS] .= collect(asset_returns()[5, ASSETS])
    @test quantile_returns(quantiles, blank).Date == dates[2:35]
end
