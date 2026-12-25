use polars::prelude::*;
use crate::risk::calculate_risk_metrics;

/// Backtests an **HRP-weighted portfolio** against an **Equal-Weight baseline** and a
/// market benchmark (`benchmark_symbol`, such as `"SPY"`) over the aligned historical window.
///
/// Daily portfolio returns are computed as the weighted sum \(\sum_i w_i R_{i,t}\) on dates
/// where all portfolio constituents traded (daily constant-mix rebalancing), and the
/// resulting synthetic return series are evaluated through [`calculate_risk_metrics`] so
/// all metrics (CAGR, volatility, Sharpe, Sortino, Beta, Alpha, and max drawdown) use the
/// exact same definitions across strategies.
///
/// # Arguments
/// * `features` - Long-format Polars [`DataFrame`] containing `"ts"`, `"symbol"`, and
///   `"daily_return"` for both the investable tickers and `benchmark_symbol`.
/// * `hrp_weights` - Allocation [`DataFrame`] returned by [`calculate_hrp_weights`] containing
///   `"symbol"` and `"hrp_weight"` columns.
/// * `benchmark_symbol` - Market benchmark ticker (e.g., `"SPY"`).
/// * `annual_rf_rate` - Annualized risk-free rate as a decimal (e.g., `0.045` for `4.5%`).
///
/// # Returns
/// A [`DataFrame`] comparing `"HRP Portfolio"`, `"Equal Weight"`, and `benchmark_symbol`
/// across total return, CAGR, annualized volatility, Sharpe ratio, Sortino ratio, Beta,
/// annualized Alpha, max drawdown, and trading days.
pub fn backtest_hrp_vs_benchmark(
    features: &DataFrame,
    hrp_weights: &DataFrame,
    benchmark_symbol: &str,
    annual_rf_rate: f64,
) -> anyhow::Result<DataFrame> {
    let n_assets = hrp_weights.height();
    anyhow::ensure!(n_assets > 0, "hrp_weights DataFrame cannot be empty");

    let equal_weight = 1.0 / (n_assets as f64);

    let weights_lf = hrp_weights
        .clone()
        .lazy()
        .select([col("symbol"), col("hrp_weight")]);

    let clean_features = features
        .clone()
        .lazy()
        .filter(col("daily_return").is_not_null())
        .select([col("ts"), col("symbol"), col("daily_return")]);

    // 1. Join HRP weights onto investable asset returns and aggregate daily portfolio returns
    //    (Filter to dates where all `n_assets` traded so missing bars don't distort weights)
    let port_daily = clean_features
        .clone()
        .join(
            weights_lf,
            [col("symbol")],
            [col("symbol")],
            JoinArgs::new(JoinType::Inner),
        )
        .group_by([col("ts")])
        .agg([
            (col("daily_return") * col("hrp_weight"))
                .sum()
                .alias("hrp_ret"),
            (col("daily_return") * lit(equal_weight))
                .sum()
                .alias("eq_ret"),
            len().alias("asset_count"),
        ])
        .filter(col("asset_count").eq(lit(n_assets as u32)))
        .sort(["ts"], SortMultipleOptions::default())
        .collect()?;

    // 2. Stack HRP, Equal Weight, and Benchmark into a single long DataFrame
    let hrp_series = port_daily
        .clone()
        .lazy()
        .select([
            col("ts"),
            lit("HRP Portfolio").alias("symbol"),
            col("hrp_ret").alias("daily_return"),
        ]);

    let eq_series = port_daily
        .lazy()
        .select([
            col("ts"),
            lit("Equal Weight").alias("symbol"),
            col("eq_ret").alias("daily_return"),
        ]);

    let bench_series = clean_features.filter(col("symbol").eq(lit(benchmark_symbol)));

    let combined_backtest = concat(
        &[hrp_series, eq_series, bench_series.clone()],
        UnionArgs::default(),
    )?
    .collect()?;

    // 3. Reuse `calculate_risk_metrics` for HRP & Equal Weight, then append Benchmark's own row
    let all_with_self = concat(
        &[
            combined_backtest.lazy(),
            bench_series.select([
                col("ts"),
                lit("__BENCH_SELF__").alias("symbol"),
                col("daily_return"),
            ]),
        ],
        UnionArgs::default(),
    )?
    .collect()?;

    // Rename benchmark row back to `benchmark_symbol` after computing its self-aligned stats
    let metrics = calculate_risk_metrics(&all_with_self, benchmark_symbol, annual_rf_rate)?;

    // Also compute cumulative total return = (1 + r).cum_prod().last() - 1
    let total_rets = all_with_self
        .lazy()
        .filter(col("symbol").neq(lit(benchmark_symbol)))
        .sort(["symbol", "ts"], SortMultipleOptions::default())
        .group_by([col("symbol")])
        .agg([
            ((lit(1.0) + col("daily_return")).cum_prod(false).last() - lit(1.0))
                .alias("total_return"),
        ])
        .collect()?;

    let final_summary = metrics
        .lazy()
        .join(
            total_rets.lazy(),
            [col("symbol")],
            [col("symbol")],
            JoinArgs::new(JoinType::Inner),
        )
        .with_columns([
            when(col("symbol").eq(lit("__BENCH_SELF__")))
                .then(lit(benchmark_symbol))
                .otherwise(col("symbol"))
                .alias("symbol"),
        ])
        .select([
            col("symbol").alias("strategy"),
            col("total_return"),
            col("cagr"),
            col("ann_volatility"),
            col("sharpe_ratio"),
            col("sortino_ratio"),
            col("beta"),
            col("alpha_ann"),
            col("max_drawdown"),
            col("trading_days"),
        ])
        .collect()?;

    Ok(final_summary)
}
