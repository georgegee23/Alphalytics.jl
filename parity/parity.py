"""Python half of the parity check: write shared inputs and the Python results.

Usage: python parity.py OUT_DIR

Writes OUT_DIR/inputs/*.csv (random data with gaps, ties, late starts and
-100% returns) and OUT_DIR/expected/<case>.csv, one file per case, in a long
format (key, column, value) that parity.jl compares against Alphalytics.jl.
Run through parity.jl rather than on its own.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import alphalytics as al
from alphalytics.factors.ic import _overlap_t_pvalue

SEED = 20261203


# ------------------------------------------------------------------ inputs

def make_inputs():
    rng = np.random.default_rng(SEED)
    out = {}

    # Monthly strategies: a full history, a late start, internal gaps, a negative drift.
    months = pd.date_range("2012-12-31", periods=121, freq="ME")
    bench = pd.Series(rng.normal(0.006, 0.04, len(months)), index=months, name="Bench")
    strategies = pd.DataFrame({
        "Core": 0.9 * bench + rng.normal(0.002, 0.015, len(months)),
        "Late": 1.3 * bench + rng.normal(0.0, 0.03, len(months)),
        "Gappy": 0.5 * bench + rng.normal(0.003, 0.02, len(months)),
        "Drift": 0.7 * bench + rng.normal(-0.002, 0.025, len(months)),
    }, index=months)
    strategies.iloc[:40, 1] = np.nan
    strategies.iloc[[10, 55, 56, 90], 2] = np.nan
    strategies.iloc[0] = np.nan          # a base row before the first return
    bench.iloc[0] = np.nan
    out["returns"] = strategies
    out["bench"] = bench.to_frame()

    # Business-day strategies for calendar annualization.
    days = pd.bdate_range("2021-01-01", "2024-06-28")
    daily = pd.DataFrame({
        "A": rng.normal(0.0004, 0.01, len(days)),
        "B": rng.normal(0.0002, 0.012, len(days)),
    }, index=days)
    daily.iloc[:150, 1] = np.nan
    out["daily"] = daily

    # A factor panel: 60 months x 30 assets, with gaps, ties and degenerate rows.
    dates = pd.date_range("2018-01-31", periods=60, freq="ME")
    assets = [f"S{i:02d}" for i in range(30)]
    noise = rng.normal(0, 0.06, (len(dates), len(assets)))
    signal = rng.normal(0, 1, (len(dates), len(assets)))
    returns = pd.DataFrame(0.005 + 0.01 * np.roll(signal, 1, axis=0) + noise, index=dates, columns=assets)
    factor = pd.DataFrame(signal + rng.normal(0, 1.5, signal.shape), index=dates, columns=assets)
    factor.iloc[5] = factor.iloc[5].round(0)                # heavy ties
    factor.iloc[12] = factor.iloc[12].round(1)              # light ties
    factor.iloc[20] = 1.0                                   # constant: no buckets that date
    factor.iloc[21, :26] = np.nan                           # too few assets for 5 bins
    factor.iloc[30:, 3] = np.nan                            # an asset that stops reporting
    factor.iloc[:8, 7] = np.nan                             # an asset that starts late
    mask = rng.random(factor.shape) < 0.04
    factor = factor.mask(mask)
    returns = returns.mask(rng.random(returns.shape) < 0.03)
    returns.iloc[33, 11] = -1.0                             # a total loss
    returns.iloc[40, 12] = -1.2                             # worse than total
    returns.iloc[44:, 3] = np.nan                           # delisted
    out["factor"] = factor
    out["asset_returns"] = returns
    caps = pd.DataFrame(rng.lognormal(3, 1, factor.shape), index=dates, columns=assets)
    caps = caps.mask(rng.random(caps.shape) < 0.03)
    caps.iloc[15, :5] = 0.0
    out["caps"] = caps

    sectors = pd.Series(np.array(["Tech", "Energy", "Health"])[np.arange(len(assets)) % 3], index=assets)
    sectors = sectors.drop("S29")                           # an asset without a group
    sectors["S28"] = "Solo"                                 # a group of one
    out["groups_series"] = sectors
    labels = np.where(rng.random(factor.shape) < 0.5, "Left", "Right").astype(object)
    labels[rng.random(factor.shape) < 0.03] = None
    out["groups_frame"] = pd.DataFrame(labels, index=dates, columns=assets)

    # ICs that swing sign every period: at short lags the Hansen-Hodrick
    # variance is negative and the t-test falls back to Newey-West.
    swing = np.empty(200)
    swing[0] = 0.0
    for t in range(1, len(swing)):
        swing[t] = -0.8 * swing[t - 1] + rng.normal()
    out["swinging_ic"] = pd.DataFrame({"IC": 0.02 + 0.05 * swing},
                                      index=pd.date_range("2000-01-31", periods=len(swing), freq="ME"))

    # Long-short spreads: one loses more than everything (-130%), one exactly
    # everything (-100%), one neither.
    spread = pd.DataFrame({
        "LS": rng.normal(0.006, 0.08, len(months)),
        "Hedged": rng.normal(0.004, 0.02, len(months)),
        "Wiped": rng.normal(0.005, 0.03, len(months)),
    }, index=months)
    spread.iloc[0] = np.nan
    spread.iloc[70, 0] = -1.3
    spread.iloc[100, 2] = -1.0
    out["spread"] = spread

    # Returns for books: two blank leading rows and a blank trailing row, and
    # the top quintile of row 10 without returns on rows 11-13, so a book held
    # from row 10 has none of its names (it holds cash). A copy with a blank
    # row in the middle must be refused.
    book = returns.copy()
    book.iloc[:2] = np.nan
    book.iloc[-1] = np.nan
    top = al.to_quantiles(factor, 5).iloc[10] == 5
    book.iloc[11:14, top.to_numpy()] = np.nan
    out["book_returns"] = book
    holed = book.copy()
    holed.iloc[30] = np.nan
    out["holed_returns"] = holed

    # A factor with no values on its first two dates and on dates 25-27, so
    # the IC series has gaps: overlap is counted in dates across them.
    gapped = factor.copy()
    gapped.iloc[:2] = np.nan
    gapped.iloc[25:28] = np.nan
    out["gapped_factor"] = gapped
    return out


def write_table(frame: pd.DataFrame, path: Path) -> None:
    lines = [",".join(["Date", *map(str, frame.columns)])]
    for date, row in frame.iterrows():
        cells = [date.strftime("%Y-%m-%d")]
        for v in row:
            if v is None or (isinstance(v, float) and math.isnan(v)):
                cells.append("")
            elif isinstance(v, str):
                cells.append(v)
            else:
                cells.append(repr(float(v)))
        lines.append(",".join(cells))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ results in long form

def fmt_key(k) -> str:
    if isinstance(k, pd.Timestamp):
        return k.strftime("%Y-%m-%d")
    if isinstance(k, (int, np.integer)):
        return str(int(k))
    if isinstance(k, (float, np.floating)) and float(k).is_integer():
        return str(int(k))
    return str(k)


def fmt_value(v) -> str:
    if v is None:
        return "nan"
    if isinstance(v, str):
        return v
    if isinstance(v, (bool, np.bool_)):
        return "1.0" if v else "0.0"
    v = float(v)
    if math.isnan(v):
        return "nan"
    return repr(v)


def long_rows(result):
    if isinstance(result, pd.DataFrame):
        return [(fmt_key(k), str(c), fmt_value(result.at[k, c])) for c in result.columns for k in result.index]
    if isinstance(result, pd.Series):
        return [(fmt_key(k), "value", fmt_value(v)) for k, v in result.items()]
    return [("", "value", fmt_value(result))]


def write_case(path: Path, rows) -> None:
    text = "\n".join("\t".join(r) for r in rows)
    path.write_text("key\tcolumn\tvalue\n" + text + ("\n" if text else ""), encoding="utf-8")


def compare_long(comparison: dict):
    """compare_drawdowns: a dict of tables by peak date -> long form keyed peak|strategy."""
    rows = []
    for peak, table in comparison.items():
        for strategy, row in table.iterrows():
            for column in ["Trough", "Depth", "Volatility (Ann)", "Time to Trough", "Time to Recovery",
                           "Periods Underwater"]:
                rows.append((f"{peak}|{strategy}", column, fmt_value(row[column])))
    return rows


def top_long(table: pd.DataFrame):
    """top_drawdowns: keyed by peak date."""
    return long_rows(table.set_index("Peak"))


# ------------------------------------------------------------------ cases

def cases(d):
    r, b = d["returns"], d["bench"]["Bench"]
    daily = d["daily"]
    f, ar, caps = d["factor"], d["asset_returns"], d["caps"]
    gs, gf = d["groups_series"], d["groups_frame"]
    q5 = al.to_quantiles(f, 5)
    q3 = al.to_quantiles(f, 3)
    c = {}

    # performance
    c["trailing_return_12"] = lambda: al.trailing_return(r, 12)
    c["ytd_return"] = lambda: al.ytd_return(r)
    c["calendar_returns"] = lambda: al.calendar_returns(r, ytd_label="YTD")
    c["calendar_returns_daily"] = lambda: al.calendar_returns(daily, ytd_label="YTD")
    for y in (1, 3, 5):
        c[f"annualized_return_{y}y"] = lambda y=y: al.annualized_return(r, years=y)
    c["annualized_return_daily_calendar_1y"] = lambda: al.annualized_return(daily, years=1, annualize="calendar")
    c["annualized_return_daily_calendar_3y"] = lambda: al.annualized_return(daily, years=3, annualize="calendar")
    c["annualized_return_daily_periods_2y"] = lambda: al.annualized_return(daily, years=2)
    c["common_inception"] = lambda: al.annualized_return_common_inception(r)
    c["common_inception_calendar"] = lambda: al.annualized_return_common_inception(r, annualize="calendar")
    c["common_inception_daily_calendar"] = lambda: al.annualized_return_common_inception(
        daily, annualize="calendar", start="2020-12-31")
    c["since_inception"] = lambda: al.annualized_return_since_inception(r)
    c["since_inception_calendar"] = lambda: al.annualized_return_since_inception(r, annualize="calendar")
    c["cumulative_growth"] = lambda: al.cumulative_growth(r.iloc[1:], init_value=100)
    c["cumulative_growth_daily"] = lambda: al.cumulative_growth(daily)
    c["average_gain"] = lambda: al.average_gain(r)
    c["average_loss"] = lambda: al.average_loss(r)

    # volatility
    c["annualized_volatility"] = lambda: al.annualized_volatility(r)
    c["vol_of_vol"] = lambda: al.vol_of_vol(r, window=12)
    c["vol_of_vol_raw"] = lambda: al.vol_of_vol(r, window=12, normalized=False)
    c["downside_variance"] = lambda: al.downside_variance(r, mar=0.001)
    c["upside_variance"] = lambda: al.upside_variance(r, ddof=1)
    c["annualized_downside_deviation"] = lambda: al.annualized_downside_deviation(r)
    c["annualized_upside_deviation"] = lambda: al.annualized_upside_deviation(r)
    c["variance_ratio"] = lambda: al.variance_ratio(r)
    c["deviation_ratio"] = lambda: al.deviation_ratio(r)

    # drawdowns
    c["to_drawdowns"] = lambda: al.to_drawdowns(r)
    c["max_drawdown"] = lambda: al.max_drawdown(r)
    c["top_drawdowns"] = lambda: top_long(al.top_drawdowns(r["Gappy"], n=6))
    c["top_drawdowns_late"] = lambda: top_long(al.top_drawdowns(r["Late"], n=4))
    c["compare_drawdowns"] = lambda: compare_long(al.compare_drawdowns(r, b, n=4))
    c["drawdowns_table"] = lambda: al.drawdowns_table(r, b, n=4)
    c["time_to_recovery_table"] = lambda: al.time_to_recovery_table(r, b, n=4)
    c["average_drawdown"] = lambda: al.average_drawdown(r)
    c["average_drawdown_duration"] = lambda: al.average_drawdown_duration(r)
    c["ulcer_index"] = lambda: al.ulcer_index(r)

    # distribution
    c["cvar"] = lambda: al.cvar(r)
    c["cvar_99"] = lambda: al.cvar(daily, alpha=0.99)
    c["anderson_darling_pvalue"] = lambda: al.anderson_darling_pvalue(r)
    c["anderson_darling_pvalue_daily"] = lambda: al.anderson_darling_pvalue(daily)
    c["bowley_skewness"] = lambda: al.bowley_skewness(r)
    c["tail_count_left"] = lambda: al.tail_count(r)
    c["tail_count_right"] = lambda: al.tail_count(daily, tail="right", quantile=0.1)
    c["tail_index_left"] = lambda: al.tail_index(daily)
    c["tail_index_right"] = lambda: al.tail_index(daily, tail="right", k=40)
    c["tail_dispersion_ratio"] = lambda: al.tail_dispersion_ratio(r)

    # ratios
    c["sharpe_ratio"] = lambda: al.sharpe_ratio(r, rfr=0.001)
    c["sortino_ratio"] = lambda: al.sortino_ratio(r)
    c["calmar_ratio"] = lambda: al.calmar_ratio(r)
    c["calmar_ratio_calendar"] = lambda: al.calmar_ratio(r, annualize="calendar")
    c["martin_ratio"] = lambda: al.martin_ratio(r, rfr=0.001)
    c["martin_ratio_calendar"] = lambda: al.martin_ratio(r, rfr=0.001, annualize="calendar")
    c["starr"] = lambda: al.starr(r, rfr=0.001)
    c["starr_raw"] = lambda: al.starr(r, annualize=False)
    c["rachev_ratio"] = lambda: al.rachev_ratio(r)
    c["tail_ratio"] = lambda: al.tail_ratio(r)
    c["omega_ratio"] = lambda: al.omega_ratio(r, 0.002)
    c["omega_ratio_benchmark"] = lambda: al.omega_ratio(r, b)

    # benchmark
    c["beta"] = lambda: al.beta(r, b)
    c["bull_bear_beta"] = lambda: al.bull_bear_beta(r, b)
    c["capm_table"] = lambda: al.capm_table(r, b)
    c["capm_table_no_benchmark"] = lambda: al.capm_table(r)
    c["treynor_ratio"] = lambda: al.treynor_ratio(r, b, rfr=0.001)
    c["active_return"] = lambda: al.active_return(r, b)
    c["tracking_error"] = lambda: al.tracking_error(r, b)
    c["information_ratio"] = lambda: al.information_ratio(r, b)

    # capture and consistency
    c["up_capture"] = lambda: al.up_capture(r, b)
    c["down_capture"] = lambda: al.down_capture(r, b)
    c["capture_spread"] = lambda: al.capture_spread(r, b)
    c["overall_capture"] = lambda: al.overall_capture(r, b)
    c["tail_capture_ratio"] = lambda: al.tail_capture_ratio(r, b)
    c["capture_table"] = lambda: al.capture_table(r, b)
    c["hit_rate"] = lambda: al.hit_rate(r, b)
    c["bull_hit_rate"] = lambda: al.bull_hit_rate(r, b)
    c["bear_hit_rate"] = lambda: al.bear_hit_rate(r, b)
    c["skill_hit_rate"] = lambda: al.skill_hit_rate(r, b)
    c["hit_rate_table"] = lambda: al.hit_rate_table(r, b)
    c["win_loss_ratio"] = lambda: al.win_loss_ratio(r, b)
    c["bull_win_loss_ratio"] = lambda: al.bull_win_loss_ratio(r, b)
    c["bear_win_loss_ratio"] = lambda: al.bear_win_loss_ratio(r, b)

    # rolling
    c["rolling_volatility"] = lambda: al.rolling_volatility(r, window=12)
    c["rolling_annualized_return"] = lambda: al.rolling_annualized_return(r, window=24)
    c["rolling_beta"] = lambda: al.rolling_beta(r, b, window=12)
    c["rolling_active_return"] = lambda: al.rolling_active_return(r, b, window=12)
    c["rolling_active_return_geometric"] = lambda: al.rolling_active_return(r, b, window=12, method="geometric")
    c["rolling_tracking_error"] = lambda: al.rolling_tracking_error(r, b, window=12)
    c["rolling_information_ratio"] = lambda: al.rolling_information_ratio(r, b, window=12)
    c["rolling_hit_rate"] = lambda: al.rolling_hit_rate(r, b, window=12)
    c["rolling_omega_ratio"] = lambda: al.rolling_omega_ratio(r, 0.0, window=24)
    c["rolling_up_capture"] = lambda: al.rolling_up_capture(r, b, window=24)
    c["rolling_down_capture"] = lambda: al.rolling_down_capture(r, b, window=24)
    c["rolling_capture_spread"] = lambda: al.rolling_capture_spread(r, b, window=24)

    # tables
    c["performance_table"] = lambda: al.performance_table(r)
    c["performance_table_calendar"] = lambda: al.performance_table(r, annualize="calendar")
    c["performance_table_daily_calendar"] = lambda: al.performance_table(daily, annualize="calendar",
                                                                         start="2020-12-31")
    c["consistency_table"] = lambda: al.consistency_table(r, b)
    c["asymmetry_table"] = lambda: al.asymmetry_table(r, b)
    c["risk_adjusted_return_table"] = lambda: al.risk_adjusted_return_table(r, b, rfr=0.001)
    c["dispersion_table"] = lambda: al.dispersion_table(r, window=12)
    c["distribution_table"] = lambda: al.distribution_table(r)

    # factors: forward returns and IC
    c["forward_returns_1"] = lambda: al.forward_returns(ar, 1)
    c["forward_returns_3"] = lambda: al.forward_returns(ar, 3)
    for method in ("spearman", "pearson", "kendall"):
        for periods in (1, 3):
            c[f"ic_{method}_{periods}"] = lambda m=method, p=periods: al.information_coefficient(f, ar, p, m)
    for method in ("spearman", "pearson"):
        c[f"ic_groups_series_{method}"] = lambda m=method: al.information_coefficient(f, ar, 2, m, groups=gs)
        c[f"ic_groups_frame_{method}"] = lambda m=method: al.information_coefficient(f, ar, 1, m, groups=gf)
        c[f"time_series_ic_{method}"] = lambda m=method: al.time_series_ic(f, ar, 2, m)
    for alternative in ("two-sided", "greater", "less"):
        for periods in (1, 3, 6):
            c[f"ic_summary_{alternative}_{periods}"] = lambda a=alternative, p=periods: al.ic_summary(
                f, ar, p, alternative=a)
    c["ic_summary_pearson_groups"] = lambda: al.ic_summary(f, ar, 4, method="pearson", groups=gs)
    c["ic_summary_kendall"] = lambda: al.ic_summary(f, ar, 2, alternative="greater", method="kendall")
    c["ic_decay"] = lambda: al.ic_decay(f, ar, max_periods=6)
    c["ic_decay_marginal"] = lambda: al.ic_decay(f, ar, max_periods=5, cumulative=False, groups=gf)
    c["ic_decay_step"] = lambda: al.ic_decay(f, ar, max_periods=9, step=4, alternative="less", method="pearson")
    c["ic_decay_long"] = lambda: al.ic_decay(f, ar, max_periods=24)
    swing = d["swinging_ic"]["IC"]
    c["overlap_t_pvalue"] = lambda: pd.DataFrame(
        {a: [_overlap_t_pvalue(swing, o, a) for o in range(1, 7)] for a in ("two-sided", "greater", "less")},
        index=range(1, 7))
    # IC series with gaps: dates without an IC still count in the lags and spacing.
    swing_gap = swing.copy()
    swing_gap.iloc[[3, 4, 50, 120]] = np.nan
    c["overlap_t_pvalue_gap"] = lambda: pd.DataFrame(
        {a: [_overlap_t_pvalue(swing_gap, o, a) for o in range(1, 7)] for a in ("two-sided", "greater", "less")},
        index=range(1, 7))
    g = d["gapped_factor"]
    for alternative in ("two-sided", "greater"):
        for periods in (1, 3, 6):
            c[f"ic_summary_gap_{alternative}_{periods}"] = lambda a=alternative, p=periods: al.ic_summary(
                g, ar, p, alternative=a)
    c["ic_summary_gap_groups"] = lambda: al.ic_summary(g, ar, 4, method="pearson", groups=gs)
    c["ic_decay_gap"] = lambda: al.ic_decay(g, ar, max_periods=8)
    c["ic_decay_gap_marginal"] = lambda: al.ic_decay(g, ar, max_periods=5, cumulative=False, groups=gf)

    # quantiles
    c["to_quantiles_5"] = lambda: q5
    c["to_quantiles_3"] = lambda: q3
    c["to_quantiles_10"] = lambda: al.to_quantiles(f, 10)
    c["to_quantiles_axis0"] = lambda: al.to_quantiles(f, 4, axis=0)
    c["to_quantiles_groups_series"] = lambda: al.to_quantiles(f, 3, groups=gs)
    c["to_quantiles_groups_frame"] = lambda: al.to_quantiles(f, 2, groups=gf)
    c["to_quantiles_1"] = lambda: al.to_quantiles(f, 1)
    # Rounded to whole numbers: heavy ties on every date, so some buckets are empty.
    ties = f.round(0)
    q_ties = al.to_quantiles(ties, 5)
    c["to_quantiles_ties_5"] = lambda: q_ties
    c["to_quantiles_ties_axis0"] = lambda: al.to_quantiles(ties, 4, axis=0)
    c["to_quantiles_ties_groups_series"] = lambda: al.to_quantiles(ties, 3, groups=gs)
    c["to_quantiles_ties_groups_frame"] = lambda: al.to_quantiles(ties, 4, groups=gf)
    c["ic_groups_ties"] = lambda: al.information_coefficient(ties, ar, 1, groups=gs)
    c["quantile_returns_ties"] = lambda: al.quantile_returns(q_ties, ar)
    c["quantile_turnover_ties"] = lambda: al.quantile_turnover(q_ties)
    c["long_short_returns_ties"] = lambda: al.long_short_returns(q_ties, ar, cost=0.001)
    c["quantile_returns"] = lambda: al.quantile_returns(q5, ar)
    c["quantile_returns_weighted"] = lambda: al.quantile_returns(q5, ar, caps)
    c["quantile_forward_returns_1"] = lambda: al.quantile_forward_returns(q5, ar, 1)
    c["quantile_forward_returns_3"] = lambda: al.quantile_forward_returns(q5, ar, 3)
    c["quantile_forward_table"] = lambda: al.quantile_forward_table(q5, ar, 3)

    # turnover
    c["factor_autocorrelation_1"] = lambda: al.factor_autocorrelation(f, 1)
    c["factor_autocorrelation_3"] = lambda: al.factor_autocorrelation(f, 3)
    c["factor_autocorrelation_decay"] = lambda: al.factor_autocorrelation_decay(f, 6)
    c["factor_rank_autocorrelation"] = lambda: al.factor_rank_autocorrelation(f, 1)
    c["factor_rank_autocorrelation_2"] = lambda: al.factor_rank_autocorrelation(f, 2)
    c["quantile_turnover"] = lambda: al.quantile_turnover(q5)
    c["quantile_turnover_q1"] = lambda: al.quantile_turnover(q5, 1)

    # portfolio
    c["quantile_weights"] = lambda: al.quantile_weights(q5, 5, caps)
    c["portfolio_returns"] = lambda: al.portfolio_returns(al.quantile_weights(q5, 5), ar)
    c["portfolio_returns_held"] = lambda: al.portfolio_returns(al.quantile_weights(q5, 1, caps), ar, holding=3,
                                                               cost=0.0015)
    c["long_short_returns"] = lambda: al.long_short_returns(q5, ar)
    c["long_short_returns_held"] = lambda: al.long_short_returns(q5, ar, long=4, short=2, weight_by=caps,
                                                                 holding=2, cost=0.001)

    # returns below -100%: no annualized return (NaN), never an error
    sp = d["spread"]
    sp2 = sp[["LS", "Hedged"]]  # pandas' rolling sum turns a -100% window into NaN, not -1: leave Wiped out
    for y in (1, 3, 5):
        c[f"annualized_return_spread_{y}y"] = lambda y=y: al.annualized_return(sp, years=y)
    c["annualized_return_spread_calendar_3y"] = lambda: al.annualized_return(sp, years=3, annualize="calendar")
    c["common_inception_spread"] = lambda: al.annualized_return_common_inception(sp)
    c["common_inception_spread_calendar"] = lambda: al.annualized_return_common_inception(sp, annualize="calendar")
    c["since_inception_spread"] = lambda: al.annualized_return_since_inception(sp)
    c["since_inception_spread_calendar"] = lambda: al.annualized_return_since_inception(sp, annualize="calendar")
    c["performance_table_spread"] = lambda: al.performance_table(sp)
    c["performance_table_spread_calendar"] = lambda: al.performance_table(sp, annualize="calendar")
    c["rolling_annualized_return_spread"] = lambda: al.rolling_annualized_return(sp2, window=12)
    c["rolling_active_return_geometric_spread"] = lambda: al.rolling_active_return(sp2, b, window=12,
                                                                                  method="geometric")
    c["cumulative_growth_spread"] = lambda: al.cumulative_growth(sp.iloc[1:])
    c["max_drawdown_spread"] = lambda: al.max_drawdown(sp)
    c["calmar_ratio_spread"] = lambda: al.calmar_ratio(sp)

    # The Julia side passes these a DateTime benchmark (or DateTime returns)
    # against Date returns (or a Date benchmark); the results must not change.
    for name in ("hit_rate", "up_capture", "tracking_error", "beta", "capture_table", "rolling_beta",
                 "rolling_active_return_geometric", "compare_drawdowns"):
        c[f"{name}_datetime_bench"] = c[name]
    c["rolling_beta_datetime_returns"] = c["rolling_beta"]

    # Errors: Julia must raise the counterpart (ArgumentError, InsufficientHistoryError).
    c["error_common_inception_short"] = lambda: al.annualized_return_common_inception(r.iloc[:8])
    c["error_annualized_return_years_0"] = lambda: al.annualized_return(r, years=0)
    c["error_since_inception_calendar_no_base"] = lambda: al.annualized_return_since_inception(
        daily, annualize="calendar")
    c["error_forward_returns_periods_0"] = lambda: al.forward_returns(ar, 0)
    c["error_ic_summary_alternative"] = lambda: al.ic_summary(f, ar, alternative="bigger")
    c["error_kendall_groups"] = lambda: al.information_coefficient(f, ar, method="kendall", groups=gs)
    c["error_to_quantiles_groups_axis0"] = lambda: al.to_quantiles(f, 3, axis=0, groups=gs)
    c["error_long_short_same_label"] = lambda: al.long_short_returns(q5, ar, long=3, short=3)
    c["error_portfolio_negative_cost"] = lambda: al.portfolio_returns(al.quantile_weights(q5, 5), ar, cost=-0.01)

    # Books with blank leading and trailing rows, and a stretch with no return for the held names (cash).
    br, hr = d["book_returns"], d["holed_returns"]
    c["portfolio_returns_cash_held"] = lambda: al.portfolio_returns(al.quantile_weights(q5, 5), br, holding=3,
                                                                    cost=0.002)
    c["portfolio_returns_cash"] = lambda: al.portfolio_returns(al.quantile_weights(q5, 5), br, cost=0.002)
    c["long_short_returns_cash"] = lambda: al.long_short_returns(q5, br, holding=3, cost=0.001)
    c["quantile_returns_blank_edges"] = lambda: al.quantile_returns(q5, br)
    c["error_portfolio_blank_row"] = lambda: al.portfolio_returns(al.quantile_weights(q5, 5), hr)
    c["error_long_short_blank_row"] = lambda: al.long_short_returns(q5, hr)
    c["error_quantile_returns_blank_row"] = lambda: al.quantile_returns(q5, hr)

    # Dates must be strictly increasing.
    swapped = [1, 0, *range(2, len(r))]
    c["error_unsorted_returns"] = lambda: al.max_drawdown(r.iloc[swapped])
    c["error_duplicate_returns"] = lambda: al.max_drawdown(r.iloc[[0, 1, 1, *range(2, len(r) - 1)]])
    c["error_unsorted_benchmark"] = lambda: al.beta(r, b.iloc[swapped])
    c["error_unsorted_factor"] = lambda: al.information_coefficient(f.iloc[[1, 0, *range(2, len(f))]],
                                                                    ar.iloc[[1, 0, *range(2, len(ar))]])
    return c


def main(out_dir: str) -> None:
    out = Path(out_dir)
    (out / "inputs").mkdir(parents=True, exist_ok=True)
    (out / "expected").mkdir(parents=True, exist_ok=True)
    data = make_inputs()
    for name, value in data.items():
        if name == "groups_series":
            lines = ["asset,label", *[f"{k},{v}" for k, v in value.items()]]
            (out / "inputs" / "groups_series.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
        else:
            write_table(value, out / "inputs" / f"{name}.csv")
    failed = []
    for name, case in cases(data).items():
        try:
            result = case()
        except Exception as err:  # noqa: BLE001 - reported, compared as an error case
            failed.append(name)
            write_case(out / "expected" / f"{name}.csv", [("", "error", type(err).__name__)])
            continue
        rows = result if isinstance(result, list) else long_rows(result)
        write_case(out / "expected" / f"{name}.csv", rows)
    print(f"alphalytics {getattr(al, '__version__', '?')}: wrote {len(cases(data))} cases"
          + (f"; Python raised in {failed}" if failed else ""))


if __name__ == "__main__":
    main(sys.argv[1])
