use anyhow::{Context, Result, bail};
use std::fs;
use std::path::Path;
use yfinance_rs::{Interval, Range, Ticker, ToDataFrameVec, YfClient};
use polars::prelude::*;

use futures::stream::{self, StreamExt};
use std::sync::Arc;
use std::time::Duration;
use yfinance_rs::core::client::{Backoff, RetryConfig};

pub fn load_tickers<P: AsRef<Path>>(path: P) -> Result<Vec<String>> {
    let path_ref = path.as_ref();
    let content = fs::read_to_string(path_ref)
        .with_context(|| format!("Failed to read tickers file: {}", path_ref.display()))?;

    let tickers: Vec<String> = content
        .lines()
        .map(|line| line.split('#').next().unwrap_or("").trim().to_uppercase())
        .filter(|sym| !sym.is_empty())
        .collect();

    Ok(tickers)
}


pub async fn fetch_symbol_df(client: Arc<YfClient>, symbol: &str) -> Result<DataFrame> {
    let ticker = Ticker::new(&client, symbol);
    let candles = ticker
        .history(Some(Range::Y2), Some(Interval::D1), true)
        .await
        .with_context(|| format!("Yahoo Finance request failed for {symbol}"))?;

    let mut df = candles
        .to_dataframe()
        .with_context(|| format!("Failed to convert candles to DataFrame for {symbol}"))?;

    let sym_col = Column::new("symbol".into(), vec![symbol; df.height()]);
    df.with_column(sym_col)?;

    Ok(df)
}

pub async fn download_yf_dfs(symbols: Vec<String>) -> Result<Vec<DataFrame>> {
    let retry = RetryConfig {
        max_retries: 3,
        backoff: Backoff::Exponential {
            base: Duration::from_millis(500),
            factor: 2.0,
            max: Duration::from_secs(5),
            jitter: true,
        },
        ..Default::default()
    };

    let client = Arc::new(
        YfClient::builder()
            .timeout(Duration::from_secs(15))
            .cache_ttl(Duration::from_secs(300))
            .retry_config(retry)
            .build()
            .context("Failed to initialize YfClient")?,
    );

    let dfs: Vec<DataFrame> = stream::iter(symbols)
        .map(|sym| {
            let c = Arc::clone(&client);
            async move { fetch_symbol_df(c, &sym).await }
        })
        .buffer_unordered(4)
        .filter_map(|res| async move {
            match res {
                Ok(df) => Some(df),
                Err(e) => {
                    // `{:#}` prints the full chain of `.context(...)` causes
                    eprintln!("Skipping symbol: {e:#}");
                    None
                }
            }
        })
        .collect()
        .await;

    if dfs.is_empty() {
        bail!("No ticker data was downloaded; check your tickers file or internet connection");
    }

    Ok(dfs)
}