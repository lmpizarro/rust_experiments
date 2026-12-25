use polars::prelude::*;
/// Computes a comprehensive single-pass **risk, return, and CAPM performance summary**
/// for every non-benchmark ticker in `features` relative to `benchmark_symbol`.
///
/// Each ticker's daily return series is aligned with `benchmark_symbol` via an inner join on
/// `ts` (excluding `benchmark_symbol` itself from the output rows) and sorted chronologically
/// before aggregating all metrics in a single Polars pass assuming **252 trading days/year**.
///
/// # Computed Columns
/// - `symbol` (`str`): Ticker symbol, sorted in descending order by `sharpe_ratio`.
/// - `beta` (`f64`): CAPM market sensitivity \(\beta_i = \frac{\text{Cov}(R_i, R_m)}{\text{Var}(R_m)}\).
/// - `alpha_ann` (`f64`): Annualized Jensen's Alpha \(\alpha = \big(\overline{R_i - R_f} - \beta_i \overline{R_m - R_f}\big) \times 252\).
/// - `cagr` (`f64`): Compound Annual Growth Rate \((W_{\text{end}})^{252 / N} - 1\) from a cumulative wealth curve starting at `1.0`.
/// - `ann_volatility` (`f64`): Annualized sample standard deviation of daily returns \(\sigma(R_i) \times \sqrt{252}\) (`ddof = 1`).
/// - `sharpe_ratio` (`f64`): Annualized excess return per unit of total volatility \(\frac{\overline{R_i - R_f}}{\sigma(R_i - R_f)} \times \sqrt{252}\).
/// - `sortino_ratio` (`f64`): Annualized excess return per unit of downside deviation \(\frac{\overline{R_i - R_f}}{\sigma_{\text{down}}} \times \sqrt{252}\), penalizing only returns below `daily_rf`.
/// - `max_drawdown` (`f64`): Worst peak-to-trough decline \(\min\big(\frac{W_t}{\max_{s \le t} W_s} - 1\big)\), expressed as a negative decimal (e.g., `-0.25` = `-25%`).
/// - `trading_days` (`u32`): Number of overlapping trading days aligned with `benchmark_symbol`.
///
/// # Arguments
/// * `features` - A long-format Polars [`DataFrame`] containing `"ts"`, `"symbol"`, and
///   `"daily_return"` (`f64`) columns. Null values in `"daily_return"` are filtered out
///   automatically.
/// * `benchmark_symbol` - Ticker symbol used as the market benchmark (e.g., `"SPY"`).
/// * `annual_rf_rate` - Annualized risk-free rate as a decimal (e.g., `0.045` for `4.5%`),
///   converted internally to a daily rate via `annual_rf_rate / 252.0`.
///
/// # Returns
/// A [`DataFrame`] with one summary row per non-benchmark ticker, sorted from highest to
/// lowest `sharpe_ratio`.
pub fn calculate_risk_metrics(
    features: &DataFrame,
    benchmark_symbol: &str,
    annual_rf_rate: f64, // e.g. 0.045 for 4.5% annual risk-free rate
) -> PolarsResult<DataFrame> {
    let trading_days_per_year = 252.0_f64;
    let daily_rf = annual_rf_rate / trading_days_per_year;

    let lf = features
        .clone()
        .lazy()
        .filter(col("daily_return").is_not_null());

    // 1. Extract the benchmark return series
    let bench = lf
        .clone()
        .filter(col("symbol").eq(lit(benchmark_symbol)))
        .select([col("ts"), col("daily_return").alias("bench_return")]);

    // 2. Reusable expressions
    let asset_ret = col("daily_return");
    let bench_ret = col("bench_return");
    let excess_ret = asset_ret.clone() - lit(daily_rf);

    // Beta = Cov(R_i, R_m) / Var(R_m)
    let beta_expr = ((asset_ret.clone() - asset_ret.clone().mean())
        * (bench_ret.clone() - bench_ret.clone().mean()))
    .mean()
        / bench_ret.clone().var(0);

    // Downside deviation: clamp positive excess returns to 0.0 across all N days
    let downside_sq = when(excess_ret.clone().lt(lit(0.0)))
        .then(excess_ret.clone().pow(lit(2.0)))
        .otherwise(lit(0.0));
    let downside_dev = downside_sq.mean().sqrt();

    // Cumulative wealth curve (starts at 1.0)
    let wealth = (lit(1.0) + asset_ret.clone()).cum_prod(false);

    let summary = lf
        .filter(col("symbol").neq(lit(benchmark_symbol)))
        .join(
            bench,
            [col("ts")],
            [col("ts")],
            JoinArgs::new(JoinType::Inner),
        )
        // Sort chronologically BEFORE group_by so cum_prod / cum_max preserve time order
        .sort(["symbol", "ts"], SortMultipleOptions::default())
        .group_by([col("symbol")])
        .agg([
            // Beta
            beta_expr.clone().alias("beta"),
            // Annualized CAPM Alpha = (mean(R_i - R_f) - Beta * mean(R_m - R_f)) * 252
            ((excess_ret.clone().mean() - beta_expr * (bench_ret - lit(daily_rf)).mean())
                * lit(trading_days_per_year))
            .alias("alpha_ann"),
            // CAGR = (ending_wealth)^(252 / N) - 1.0
            (wealth
                .clone()
                .last()
                .pow(lit(trading_days_per_year) / len().cast(DataType::Float64))
                - lit(1.0))
            .alias("cagr"),
            // Annualized Historical Volatility = std(R_i) * sqrt(252)
            (asset_ret.std(1) * lit(trading_days_per_year.sqrt())).alias("ann_volatility"),
            // Annualized Sharpe Ratio = (mean(R_i - R_f) / std(R_i - R_f)) * sqrt(252)
            ((excess_ret.clone().mean() / excess_ret.clone().std(1))
                * lit(trading_days_per_year.sqrt()))
            .alias("sharpe_ratio"),
            // Annualized Sortino Ratio = (mean(R_i - R_f) / downside_dev) * sqrt(252)
            ((excess_ret.mean() / downside_dev) * lit(trading_days_per_year.sqrt()))
                .alias("sortino_ratio"),
            // Max Drawdown = min(wealth / running_peak - 1.0)
            (wealth.clone() / wealth.cum_max(false) - lit(1.0))
                .min()
                .alias("max_drawdown"),
            len().alias("trading_days"),
        ])
        .sort(
            ["sharpe_ratio"],
            SortMultipleOptions::default().with_order_descending(true),
        )
        .collect()?;

    Ok(summary)
}

