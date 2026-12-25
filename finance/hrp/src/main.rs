mod symbols;
use symbols::{load_tickers, download_yf_dfs};

mod hrp_calc;
use hrp_calc::calculate_hrp_weights;

mod mantegna;
use mantegna::{calculate_spearman_mantegna_matrix, calculate_mantegna_distance_matrix, calculate_correlation_matrix};

mod backtest;
mod risk;
use backtest::backtest_hrp_vs_benchmark;


use risk::calculate_risk_metrics;

use polars::prelude::*;
use std::fs::File;
use anyhow::Result;

#[tokio::main]
async fn main() -> Result<()> {
    // Configure retries & caching for reliable pipeline runs

    unsafe {
        std::env::set_var("POLARS_FMT_MAX_COLS", "-1"); // Show all selected columns
        std::env::set_var("POLARS_FMT_MAX_ROWS", "-1"); // Show all rows
    }

    let benchmark = "SPY";

    let mut symbols = load_tickers("src/tickers.txt")?;
    if !symbols.iter().any(|s| s == benchmark) {
        symbols.push(benchmark.to_string());
    }
    

    println!("Loaded {} tickers: {:?}", symbols.len(), symbols.clone());
    let dfs = download_yf_dfs(symbols.clone()).await?;

    // Combine all tickers into a single LazyFrame for feature engineering
    let lazy_frames: Vec<LazyFrame> = dfs.into_iter().map(|df| df.lazy()).collect();
    let combined = concat(&lazy_frames, UnionArgs::default())?;

    let features = combined
        .sort(["symbol", "ts"], SortMultipleOptions::default())
        .with_columns([
            // Daily percentage return per symbol
            (col("close.amount") / col("close.amount").shift(lit(1)).over([col("symbol")])
                - lit(1.0))
            .alias("daily_return"),
            // 20-day simple moving average of close price
            col("close.amount")
                .rolling_mean(RollingOptionsFixedWindow {
                    window_size: 20,
                    min_periods: 20,
                    ..Default::default()
                })
                .over([col("symbol")])
                .alias("sma_20"),
        ])
        .filter(col("daily_return").is_not_null())
        .collect()?;

    let dist_matrix = calculate_mantegna_distance_matrix(&features)?;
    println!("mantegna dist matrix {}", dist_matrix);

    // 1. Filter out the benchmark ticker ("SPY") from `features`
    let investable_features = features
        .clone()
        .lazy()
        .filter(col("symbol").neq(lit("SPY")))
        .collect()?;


    let spearman_dist = calculate_spearman_mantegna_matrix(&investable_features)?;
    println!("spearman mantegna {}", spearman_dist);

    let hrp_weights = calculate_hrp_weights(&investable_features, &spearman_dist)?;
    println!("HRP Portfolio Allocation:\n{}", hrp_weights);

    let backtest_df = backtest_hrp_vs_benchmark(&features, &hrp_weights, "SPY", 0.045)?;
    println!("Backtest Comparison (HRP vs. Equal Weight vs. SPY):\n{}", backtest_df);
 

    Ok(())
}

fn test_other_things( mut features: &mut DataFrame) -> Result<()> {
    println!("{}", features.tail(Some(10)));

    let mut out = File::create("market_ohlcv_features.parquet")?;
    ParquetWriter::new(&mut out).finish(&mut features)?;

    let aapl_df = features
        .clone()
        .lazy()
        .filter(col("symbol").eq(lit("AAPL")))
        .collect()?;

    println!("{}", aapl_df);


    let risk_df = calculate_risk_metrics(&features, "SPY", 0.045)?;
    println!("{}", risk_df);
    println!(
        "{}",
        risk_df.select([
            "symbol",
            "beta",
            "alpha_ann",
            "sharpe_ratio",
            "sortino_ratio"
        ])?
    );

    println!(
        "{}",
        risk_df.select(["symbol", "cagr", "max_drawdown", "ann_volatility",])?
    );

    println!("{:?}", risk_df.get_column_names());

    let corr_matrix = calculate_correlation_matrix(&features)?;
    println!("{}", corr_matrix);

   
    Ok(())
}