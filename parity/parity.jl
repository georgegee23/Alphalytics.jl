# Parity check: Alphalytics.jl against the Python alphalytics package.
#
#     julia --project=. parity/parity.jl [OUT_DIR]
#
# Runs parity/parity.py with the Python in ENV["ALPHALYTICS_PYTHON"] (default
# `python`; it must import alphalytics), which writes shared random inputs and
# the Python results. Then runs the same cases here and compares every value:
# numbers to a relative tolerance of 1e-9 (absolute 1e-12), missing against
# NaN, labels and dates exactly. Exits with status 1 if any case disagrees.

using Alphalytics
using DataFrames
using Dates
using Printf

const RTOL = 1e-9
const ATOL = 1e-12

# A Python exception and the Julia exception that stands for it.
const ERROR_TYPES = Dict(
    "ValueError" => ArgumentError,
    "TypeError" => ArgumentError,
    "InsufficientHistoryError" => InsufficientHistoryError,
)

# ------------------------------------------------------------------ inputs

function read_table(path; strings = false)
    lines = filter(!isempty, readlines(path))
    header = split(lines[1], ',')
    rows = [split(l, ','; keepempty = true) for l in lines[2:end]]
    df = DataFrame("Date" => [Date(r[1]) for r in rows])
    for (j, name) in enumerate(header[2:end])
        cells = [r[j + 1] for r in rows]
        df[!, String(name)] = strings ? Union{Missing, String}[isempty(c) ? missing : String(c) for c in cells] :
                                        Union{Missing, Float64}[isempty(c) ? missing : parse(Float64, c) for c in cells]
    end
    return df
end

function read_groups(path)
    lines = filter(!isempty, readlines(path))
    return Dict(String(a) => String(l) for (a, l) in (split(x, ',') for x in lines[2:end]))
end

# ------------------------------------------------------------------ long form

fmtkey(x::Dates.TimeType) = Dates.format(Date(x), "yyyy-mm-dd")
fmtkey(x::Integer) = string(x)
fmtkey(x::AbstractFloat) = isinteger(x) ? string(Int(x)) : string(x)
fmtkey(x::AbstractString) = String(x)

fmtvalue(::Missing) = NaN
fmtvalue(x::Bool) = x ? 1.0 : 0.0
fmtvalue(x::Real) = Float64(x)
fmtvalue(x::Dates.TimeType) = fmtkey(x)
fmtvalue(x::AbstractString) = String(x)

"""Rows (key, column, value) of a result: the first column is the key."""
function long_rows(df::AbstractDataFrame)
    key = names(df)[1]
    return [(fmtkey(df[i, key]), c, fmtvalue(df[i, c])) for c in names(df)[2:end] for i in 1:nrow(df)]
end
long_rows(x::Union{Real, Missing}) = [("", "value", fmtvalue(x))]

"""`top_drawdowns`: keyed by peak date, an ongoing episode's recovery is "N/A"."""
function top_long(df)
    df = copy(df)
    df.Recovery = [ismissing(d) ? "N/A" : fmtkey(d) for d in df.Recovery]
    return long_rows(df)
end

"""`compare_drawdowns`: keyed peak|strategy."""
function compare_long(df)
    rows = Tuple{String, String, Any}[]
    for c in ["Trough", "Depth", "Volatility (Ann)", "Time to Trough", "Time to Recovery", "Periods Underwater"]
        for i in 1:nrow(df)
            push!(rows, ("$(fmtkey(df.Peak[i]))|$(df.asset[i])", c, fmtvalue(df[i, c])))
        end
    end
    return rows
end

# ------------------------------------------------------------------ cases (as in parity.py)

function cases(dir)
    input(name; kw...) = read_table(joinpath(dir, "inputs", "$name.csv"); kw...)
    r = input("returns")
    b = input("bench")
    daily = input("daily")
    f = input("factor")
    ar = input("asset_returns")
    caps = input("caps")
    gs = read_groups(joinpath(dir, "inputs", "groups_series.csv"))
    gf = input("groups_frame"; strings = true)
    q5 = to_quantiles(f, 5)
    q3 = to_quantiles(f, 3)
    c = Dict{String, Function}()

    # performance
    c["trailing_return_12"] = () -> trailing_return(r, 12)
    c["ytd_return"] = () -> ytd_return(r)
    c["calendar_returns"] = () -> calendar_returns(r; ytd_label = "YTD")
    c["calendar_returns_daily"] = () -> calendar_returns(daily; ytd_label = "YTD")
    for y in (1, 3, 5)
        c["annualized_return_$(y)y"] = () -> annualized_return(r; years = y)
    end
    c["annualized_return_daily_calendar_1y"] = () -> annualized_return(daily; years = 1, annualize = :calendar)
    c["annualized_return_daily_calendar_3y"] = () -> annualized_return(daily; years = 3, annualize = :calendar)
    c["annualized_return_daily_periods_2y"] = () -> annualized_return(daily; years = 2)
    c["common_inception"] = () -> annualized_return_common_inception(r)
    c["common_inception_calendar"] = () -> annualized_return_common_inception(r; annualize = :calendar)
    c["common_inception_daily_calendar"] = () ->
        annualized_return_common_inception(daily; annualize = :calendar, start = "2020-12-31")
    c["since_inception"] = () -> annualized_return_since_inception(r)
    c["since_inception_calendar"] = () -> annualized_return_since_inception(r; annualize = :calendar)
    c["cumulative_growth"] = () -> cumulative_growth(r[2:end, :]; init_value = 100)
    c["cumulative_growth_daily"] = () -> cumulative_growth(daily)
    c["average_gain"] = () -> average_gain(r)
    c["average_loss"] = () -> average_loss(r)

    # volatility
    c["annualized_volatility"] = () -> annualized_volatility(r)
    c["vol_of_vol"] = () -> vol_of_vol(r; window = 12)
    c["vol_of_vol_raw"] = () -> vol_of_vol(r; window = 12, normalized = false)
    c["downside_variance"] = () -> downside_variance(r; mar = 0.001)
    c["upside_variance"] = () -> upside_variance(r; ddof = 1)
    c["annualized_downside_deviation"] = () -> annualized_downside_deviation(r)
    c["annualized_upside_deviation"] = () -> annualized_upside_deviation(r)
    c["variance_ratio"] = () -> variance_ratio(r)
    c["deviation_ratio"] = () -> deviation_ratio(r)

    # drawdowns
    c["to_drawdowns"] = () -> to_drawdowns(r)
    c["max_drawdown"] = () -> max_drawdown(r)
    c["top_drawdowns"] = () -> top_long(top_drawdowns(r[:, ["Date", "Gappy"]]; n = 6))
    c["top_drawdowns_late"] = () -> top_long(top_drawdowns(r[:, ["Date", "Late"]]; n = 4))
    c["compare_drawdowns"] = () -> compare_long(compare_drawdowns(r, b; n = 4))
    c["drawdowns_table"] = () -> drawdowns_table(r, b; n = 4)
    c["time_to_recovery_table"] = () -> time_to_recovery_table(r, b; n = 4)
    c["average_drawdown"] = () -> average_drawdown(r)
    c["average_drawdown_duration"] = () -> average_drawdown_duration(r)
    c["ulcer_index"] = () -> ulcer_index(r)

    # distribution
    c["cvar"] = () -> cvar(r)
    c["cvar_99"] = () -> cvar(daily; alpha = 0.99)
    c["anderson_darling_pvalue"] = () -> anderson_darling_pvalue(r)
    c["anderson_darling_pvalue_daily"] = () -> anderson_darling_pvalue(daily)
    c["bowley_skewness"] = () -> bowley_skewness(r)
    c["tail_count_left"] = () -> tail_count(r)
    c["tail_count_right"] = () -> tail_count(daily; tail = :right, quantile = 0.1)
    c["tail_index_left"] = () -> tail_index(daily)
    c["tail_index_right"] = () -> tail_index(daily; tail = :right, k = 40)
    c["tail_dispersion_ratio"] = () -> tail_dispersion_ratio(r)

    # ratios
    c["sharpe_ratio"] = () -> sharpe_ratio(r; rfr = 0.001)
    c["sortino_ratio"] = () -> sortino_ratio(r)
    c["calmar_ratio"] = () -> calmar_ratio(r)
    c["calmar_ratio_calendar"] = () -> calmar_ratio(r; annualize = :calendar)
    c["martin_ratio"] = () -> martin_ratio(r; rfr = 0.001)
    c["martin_ratio_calendar"] = () -> martin_ratio(r; rfr = 0.001, annualize = :calendar)
    c["starr"] = () -> starr(r; rfr = 0.001)
    c["starr_raw"] = () -> starr(r; annualize = false)
    c["rachev_ratio"] = () -> rachev_ratio(r)
    c["tail_ratio"] = () -> tail_ratio(r)
    c["omega_ratio"] = () -> omega_ratio(r; mar = 0.002)
    c["omega_ratio_benchmark"] = () -> omega_ratio(r; mar = b)

    # benchmark
    c["beta"] = () -> beta(r, b)
    c["bull_bear_beta"] = () -> bull_bear_beta(r, b)
    c["capm_table"] = () -> capm_table(r, b)
    c["capm_table_no_benchmark"] = () -> capm_table(r)
    c["treynor_ratio"] = () -> treynor_ratio(r, b; rfr = 0.001)
    c["active_return"] = () -> active_return(r, b)
    c["tracking_error"] = () -> tracking_error(r, b)
    c["information_ratio"] = () -> information_ratio(r, b)

    # capture and consistency
    for name in ["up_capture", "down_capture", "capture_spread", "overall_capture", "tail_capture_ratio",
                 "capture_table", "hit_rate", "bull_hit_rate", "bear_hit_rate", "skill_hit_rate", "hit_rate_table",
                 "win_loss_ratio", "bull_win_loss_ratio", "bear_win_loss_ratio"]
        fn = getfield(Alphalytics, Symbol(name))
        c[name] = () -> fn(r, b)
    end

    # rolling
    c["rolling_volatility"] = () -> rolling_volatility(r; window = 12)
    c["rolling_annualized_return"] = () -> rolling_annualized_return(r; window = 24)
    c["rolling_beta"] = () -> rolling_beta(r, b; window = 12)
    c["rolling_active_return"] = () -> rolling_active_return(r, b; window = 12)
    c["rolling_active_return_geometric"] = () -> rolling_active_return(r, b; window = 12, method = :geometric)
    c["rolling_tracking_error"] = () -> rolling_tracking_error(r, b; window = 12)
    c["rolling_information_ratio"] = () -> rolling_information_ratio(r, b; window = 12)
    c["rolling_hit_rate"] = () -> rolling_hit_rate(r, b; window = 12)
    c["rolling_omega_ratio"] = () -> rolling_omega_ratio(r; mar = 0.0, window = 24)
    c["rolling_up_capture"] = () -> rolling_up_capture(r, b; window = 24)
    c["rolling_down_capture"] = () -> rolling_down_capture(r, b; window = 24)
    c["rolling_capture_spread"] = () -> rolling_capture_spread(r, b; window = 24)

    # tables
    c["performance_table"] = () -> performance_table(r)
    c["performance_table_calendar"] = () -> performance_table(r; annualize = :calendar)
    c["performance_table_daily_calendar"] = () -> performance_table(daily; annualize = :calendar, start = "2020-12-31")
    c["consistency_table"] = () -> consistency_table(r, b)
    c["asymmetry_table"] = () -> asymmetry_table(r, b)
    c["risk_adjusted_return_table"] = () -> risk_adjusted_return_table(r, b; rfr = 0.001)
    c["dispersion_table"] = () -> dispersion_table(r; window = 12)
    c["distribution_table"] = () -> distribution_table(r)

    # factors: forward returns and IC
    c["forward_returns_1"] = () -> forward_returns(ar, 1)
    c["forward_returns_3"] = () -> forward_returns(ar, 3)
    for method in ("spearman", "pearson", "kendall"), periods in (1, 3)
        c["ic_$(method)_$(periods)"] = () -> information_coefficient(f, ar, periods; method)
    end
    for method in ("spearman", "pearson")
        c["ic_groups_series_$method"] = () -> information_coefficient(f, ar, 2; method, groups = gs)
        c["ic_groups_frame_$method"] = () -> information_coefficient(f, ar, 1; method, groups = gf)
        c["time_series_ic_$method"] = () -> time_series_ic(f, ar, 2; method)
    end
    for alternative in ("two-sided", "greater", "less"), periods in (1, 3, 6)
        c["ic_summary_$(alternative)_$(periods)"] = () -> ic_summary(f, ar, periods; alternative)
    end
    c["ic_summary_pearson_groups"] = () -> ic_summary(f, ar, 4; method = :pearson, groups = gs)
    c["ic_summary_kendall"] = () -> ic_summary(f, ar, 2; alternative = :greater, method = :kendall)
    c["ic_decay"] = () -> ic_decay(f, ar, 6)
    c["ic_decay_marginal"] = () -> ic_decay(f, ar, 5; cumulative = false, groups = gf)
    c["ic_decay_step"] = () -> ic_decay(f, ar, 9; step = 4, alternative = :less, method = :pearson)
    c["ic_decay_long"] = () -> ic_decay(f, ar, 24)
    swing = Float64.(input("swinging_ic").IC)
    c["overlap_t_pvalue"] = () -> DataFrame(
        "Overlap" => 1:6,
        (string(a) => [Alphalytics._overlap_t_pvalue(swing, o, Symbol(replace(a, "-" => "_"))) for o in 1:6]
         for a in ("two-sided", "greater", "less"))...)
    # IC series with gaps: dates without an IC still count in the lags and spacing.
    swing_gap = copy(swing)
    swing_gap[[4, 5, 51, 121]] .= NaN
    c["overlap_t_pvalue_gap"] = () -> DataFrame(
        "Overlap" => 1:6,
        (string(a) => [Alphalytics._overlap_t_pvalue(swing_gap, o, Symbol(replace(a, "-" => "_"))) for o in 1:6]
         for a in ("two-sided", "greater", "less"))...)
    g = input("gapped_factor")
    for alternative in ("two-sided", "greater"), periods in (1, 3, 6)
        c["ic_summary_gap_$(alternative)_$(periods)"] = () -> ic_summary(g, ar, periods; alternative)
    end
    c["ic_summary_gap_groups"] = () -> ic_summary(g, ar, 4; method = :pearson, groups = gs)
    c["ic_decay_gap"] = () -> ic_decay(g, ar, 8)
    c["ic_decay_gap_marginal"] = () -> ic_decay(g, ar, 5; cumulative = false, groups = gf)

    # quantiles
    c["to_quantiles_5"] = () -> q5
    c["to_quantiles_3"] = () -> q3
    c["to_quantiles_10"] = () -> to_quantiles(f, 10)
    c["to_quantiles_axis0"] = () -> to_quantiles(f, 4; axis = 0)
    c["to_quantiles_groups_series"] = () -> to_quantiles(f, 3; groups = gs)
    c["to_quantiles_groups_frame"] = () -> to_quantiles(f, 2; groups = gf)
    c["to_quantiles_1"] = () -> to_quantiles(f, 1)
    # Rounded to whole numbers: heavy ties on every date, so some buckets are empty.
    ties = transform(f, names(f, Not("Date")) .=> (x -> round.(x)) .=> names(f, Not("Date")))
    q_ties = to_quantiles(ties, 5)
    c["to_quantiles_ties_5"] = () -> q_ties
    c["to_quantiles_ties_axis0"] = () -> to_quantiles(ties, 4; axis = 0)
    c["to_quantiles_ties_groups_series"] = () -> to_quantiles(ties, 3; groups = gs)
    c["to_quantiles_ties_groups_frame"] = () -> to_quantiles(ties, 4; groups = gf)
    c["ic_groups_ties"] = () -> information_coefficient(ties, ar, 1; groups = gs)
    c["quantile_returns_ties"] = () -> quantile_returns(q_ties, ar)
    c["quantile_turnover_ties"] = () -> quantile_turnover(q_ties)
    c["long_short_returns_ties"] = () -> long_short_returns(q_ties, ar; cost = 0.001)
    c["quantile_returns"] = () -> quantile_returns(q5, ar)
    c["quantile_returns_weighted"] = () -> quantile_returns(q5, ar, caps)
    c["quantile_forward_returns_1"] = () -> quantile_forward_returns(q5, ar, 1)
    c["quantile_forward_returns_3"] = () -> quantile_forward_returns(q5, ar, 3)
    c["quantile_forward_table"] = () -> quantile_forward_table(q5, ar, 3)

    # turnover
    c["factor_autocorrelation_1"] = () -> factor_autocorrelation(f, 1)
    c["factor_autocorrelation_3"] = () -> factor_autocorrelation(f, 3)
    c["factor_autocorrelation_decay"] = () -> factor_autocorrelation_decay(f, 6)
    c["factor_rank_autocorrelation"] = () -> factor_rank_autocorrelation(f, 1)
    c["factor_rank_autocorrelation_2"] = () -> factor_rank_autocorrelation(f, 2)
    c["quantile_turnover"] = () -> quantile_turnover(q5)
    c["quantile_turnover_q1"] = () -> quantile_turnover(q5, 1)

    # portfolio
    c["quantile_weights"] = () -> quantile_weights(q5, 5, caps)
    c["portfolio_returns"] = () -> portfolio_returns(quantile_weights(q5, 5), ar)
    c["portfolio_returns_held"] = () -> portfolio_returns(quantile_weights(q5, 1, caps), ar; holding = 3, cost = 0.0015)
    c["long_short_returns"] = () -> long_short_returns(q5, ar)
    c["long_short_returns_held"] = () -> long_short_returns(q5, ar; long = 4, short = 2, weight_by = caps,
                                                            holding = 2, cost = 0.001)

    # returns below -100%: no annualized return (missing), never an error
    sp = input("spread")
    sp2 = sp[:, ["Date", "LS", "Hedged"]]  # Python's rolling sum turns a -100% window into NaN: leave Wiped out
    for y in (1, 3, 5)
        c["annualized_return_spread_$(y)y"] = () -> annualized_return(sp; years = y)
    end
    c["annualized_return_spread_calendar_3y"] = () -> annualized_return(sp; years = 3, annualize = :calendar)
    c["common_inception_spread"] = () -> annualized_return_common_inception(sp)
    c["common_inception_spread_calendar"] = () -> annualized_return_common_inception(sp; annualize = :calendar)
    c["since_inception_spread"] = () -> annualized_return_since_inception(sp)
    c["since_inception_spread_calendar"] = () -> annualized_return_since_inception(sp; annualize = :calendar)
    c["performance_table_spread"] = () -> performance_table(sp)
    c["performance_table_spread_calendar"] = () -> performance_table(sp; annualize = :calendar)
    c["rolling_annualized_return_spread"] = () -> rolling_annualized_return(sp2; window = 12)
    c["rolling_active_return_geometric_spread"] = () -> rolling_active_return(sp2, b; window = 12,
                                                                              method = :geometric)
    c["cumulative_growth_spread"] = () -> cumulative_growth(sp[2:end, :])
    c["max_drawdown_spread"] = () -> max_drawdown(sp)
    c["calmar_ratio_spread"] = () -> calmar_ratio(sp)

    # A DateTime benchmark against Date returns, and DateTime returns against a
    # Date benchmark: Python's results for the Date versions.
    bdt = DataFrame("Date" => DateTime.(b.Date), "Bench" => b.Bench)
    rdt = transform(r, "Date" => ByRow(DateTime) => "Date")
    c["hit_rate_datetime_bench"] = () -> hit_rate(r, bdt)
    c["up_capture_datetime_bench"] = () -> up_capture(r, bdt)
    c["tracking_error_datetime_bench"] = () -> tracking_error(r, bdt)
    c["beta_datetime_bench"] = () -> beta(r, bdt)
    c["capture_table_datetime_bench"] = () -> capture_table(r, bdt)
    c["rolling_beta_datetime_bench"] = () -> rolling_beta(r, bdt; window = 12)
    c["rolling_active_return_geometric_datetime_bench"] = () -> rolling_active_return(r, bdt; window = 12,
                                                                                      method = :geometric)
    c["compare_drawdowns_datetime_bench"] = () -> compare_long(compare_drawdowns(r, bdt; n = 4))
    c["rolling_beta_datetime_returns"] = () -> rolling_beta(rdt, b; window = 12)

    # Errors: Python's ValueError/TypeError is an ArgumentError here, InsufficientHistoryError the same.
    c["error_common_inception_short"] = () -> annualized_return_common_inception(r[1:8, :])
    c["error_annualized_return_years_0"] = () -> annualized_return(r; years = 0)
    c["error_since_inception_calendar_no_base"] = () -> annualized_return_since_inception(daily; annualize = :calendar)
    c["error_forward_returns_periods_0"] = () -> forward_returns(ar, 0)
    c["error_ic_summary_alternative"] = () -> ic_summary(f, ar; alternative = "bigger")
    c["error_kendall_groups"] = () -> information_coefficient(f, ar; method = :kendall, groups = gs)
    c["error_to_quantiles_groups_axis0"] = () -> to_quantiles(f, 3; axis = 0, groups = gs)
    c["error_long_short_same_label"] = () -> long_short_returns(q5, ar; long = 3, short = 3)
    c["error_portfolio_negative_cost"] = () -> portfolio_returns(quantile_weights(q5, 5), ar; cost = -0.01)

    # Books with blank leading and trailing rows, and a stretch with no return for the held names (cash).
    br, hr = input("book_returns"), input("holed_returns")
    c["portfolio_returns_cash_held"] = () -> portfolio_returns(quantile_weights(q5, 5), br; holding = 3, cost = 0.002)
    c["portfolio_returns_cash"] = () -> portfolio_returns(quantile_weights(q5, 5), br; cost = 0.002)
    c["long_short_returns_cash"] = () -> long_short_returns(q5, br; holding = 3, cost = 0.001)
    c["quantile_returns_blank_edges"] = () -> quantile_returns(q5, br)
    c["error_portfolio_blank_row"] = () -> portfolio_returns(quantile_weights(q5, 5), hr)
    c["error_long_short_blank_row"] = () -> long_short_returns(q5, hr)
    c["error_quantile_returns_blank_row"] = () -> quantile_returns(q5, hr)

    # Dates must be strictly increasing.
    swapped = [2; 1; 3:nrow(r)]
    c["error_unsorted_returns"] = () -> max_drawdown(r[swapped, :])
    c["error_duplicate_returns"] = () -> max_drawdown(r[[1; 2; 2; 3:(nrow(r) - 1)], :])
    c["error_unsorted_benchmark"] = () -> beta(r, b[swapped, :])
    c["error_unsorted_factor"] = () -> information_coefficient(f[[2; 1; 3:nrow(f)], :], ar[[2; 1; 3:nrow(ar)], :])
    return c
end

# ------------------------------------------------------------------ comparison

function read_expected(path)
    rows = Tuple{String, String, String}[]
    for line in readlines(path)[2:end]
        isempty(line) && continue
        k, c, v = split(line, '\t'; keepempty = true)
        push!(rows, (String(k), String(c), String(v)))
    end
    return rows
end

asnumber(x::Real) = Float64(x)
asnumber(x::AbstractString) = something(tryparse(Float64, x), x)

"""Compare two cells: `(agree, absolute difference, relative difference)`."""
function agree(a, b)
    a, b = asnumber(a), asnumber(b)
    if a isa Float64 && b isa Float64
        (isnan(a) && isnan(b)) && return true, 0.0, 0.0
        (isnan(a) || isnan(b)) && return false, Inf, Inf
        a == b && return true, 0.0, 0.0
        (isinf(a) || isinf(b)) && return false, Inf, Inf
        d = abs(a - b)
        rel = d / max(abs(a), abs(b))
        return d <= ATOL + RTOL * max(abs(a), abs(b)), d, rel
    end
    # A label against a missing value: Python writes "nan" for both.
    return string(a) == string(b), 0.0, 0.0
end

function compare_case(name, fn, expected_path)
    expected = read_expected(expected_path)
    if length(expected) == 1 && expected[1][2] == "error"
        python_error = expected[1][3]
        want_type = get(ERROR_TYPES, python_error, nothing)
        try
            fn()
        catch err
            ok = want_type !== nothing && err isa want_type
            note = ok ? "both raise ($python_error / $(nameof(typeof(err))))" :
                   "Python raised $python_error, Julia $(nameof(typeof(err))): " * first(sprint(showerror, err), 120)
            return (; name, n = 0, max_abs = ok ? 0.0 : Inf, max_rel = ok ? 0.0 : Inf, ok, note)
        end
        return (; name, n = 0, max_abs = Inf, max_rel = Inf, ok = false, note = "Python raised $python_error, Julia did not")
    end
    got = try
        result = fn()
        result isa AbstractVector{<:Tuple} ? result : long_rows(result)
    catch err
        return (; name, n = 0, max_abs = Inf, max_rel = Inf, ok = false, note = "Julia raised: " * sprint(showerror, err))
    end
    # A Python Series has one unnamed value column.
    if !isempty(expected) && all(r -> r[2] == "value", expected)
        cols = unique(r[2] for r in got)
        length(cols) == 1 && (got = [(k, "value", v) for (k, _, v) in got])
    end
    want = Dict((k, c) => v for (k, c, v) in expected)
    have = Dict((k, c) => v for (k, c, v) in got)
    max_abs = 0.0
    max_rel = 0.0
    bad = String[]
    for key in union(keys(want), keys(have))
        if !haskey(want, key) || !haskey(have, key)
            side = haskey(want, key) ? "Python only" : "Julia only"
            push!(bad, "$(key[1]) / $(key[2]): $side")
            max_abs = Inf
            max_rel = Inf
            continue
        end
        a, b = want[key], have[key]
        ok, d, rel = agree(a, b)
        max_abs = max(max_abs, d)
        max_rel = max(max_rel, rel)
        ok || push!(bad, "$(key[1]) / $(key[2]): Python $a, Julia $b")
    end
    note = isempty(bad) ? "" : "$(length(bad)) differ, e.g. " * first(bad)
    return (; name, n = length(union(keys(want), keys(have))), max_abs, max_rel, ok = isempty(bad), note)
end

function main()
    dir = isempty(ARGS) ? mktempdir() : mkpath(ARGS[1])
    python = get(ENV, "ALPHALYTICS_PYTHON", "python")
    run(`$python $(joinpath(@__DIR__, "parity.py")) $dir`)
    all_cases = cases(dir)
    names_py = sort([splitext(f)[1] for f in readdir(joinpath(dir, "expected"))])
    missing_here = setdiff(names_py, keys(all_cases))
    isempty(missing_here) || error("cases without a Julia counterpart: $missing_here")
    results = [compare_case(name, all_cases[name], joinpath(dir, "expected", "$name.csv")) for name in names_py]

    @printf("%-40s %7s %11s %11s  %s\n", "case", "values", "max |diff|", "max rel", "")
    for r in results
        @printf("%-40s %7d %11.2e %11.2e  %s%s\n", r.name, r.n, r.max_abs, r.max_rel, r.ok ? "ok" : "FAIL",
                isempty(r.note) ? "" : "  " * r.note)
    end
    failed = count(r -> !r.ok, results)
    total = sum(r -> r.n, results)
    println()
    println("$(length(results) - failed) of $(length(results)) cases agree ($total values; " *
            "tolerance rtol=$RTOL, atol=$ATOL).")
    failed == 0 || exit(1)
end

main()
