use polars::prelude::*;
use anyhow;

///! Quantitative risk, correlation, and portfolio allocation analytics built on Polars.
///!
///! This module operates on long-format daily return [`DataFrame`](polars::prelude::DataFrame)s
///! containing `"ts"`, `"symbol"`, and `"daily_return"` columns, providing:
///! - **Single-pass CAPM & risk metrics** via [`calculate_risk_metrics`] (Beta, annualized Alpha,
///!   CAGR, annualized volatility, Sharpe ratio, Sortino ratio, and maximum drawdown).
///! - **Metric correlation distances** via [`calculate_mantegna_distance_matrix`] (Pearson) and
///!   [`calculate_spearman_mantegna_matrix`] (outlier-robust Spearman rank).
///! - **Tree-based portfolio construction** via [`calculate_hrp_weights`] implementing
///!   Marcos López de Prado's Hierarchical Risk Parity (HRP) algorithm without covariance
///!   matrix inversion.
///! 

/// Computes Hierarchical Risk Parity (HRP) portfolio weights from:
/// - `features`: Long DataFrame containing `ts`, `symbol`, and `daily_return`
/// - `dist_matrix`: Square N x N Mantegna distance DataFrame (`symbol` + one column per ticker)

/// Computes **Hierarchical Risk Parity (HRP)** portfolio weights from historical daily returns
/// and a precomputed pairwise Mantegna distance matrix.
///
/// Unlike traditional Mean-Variance Optimization (Markowitz), HRP avoids inverting the
/// covariance matrix—preventing estimation noise from producing extreme, unstable allocations—by
/// executing Marcos López de Prado's three-stage pipeline:
///
/// 1. **Single-Linkage Hierarchical Clustering:** Groups assets bottom-up by merging the
///    closest pairs in `dist_matrix` into a dendrogram.
/// 2. **Quasi-Diagonalization:** Flattens the dendrogram into a linear leaf ordering so
///    strongly correlated assets sit adjacent to one another.
/// 3. **Recursive Bisection:** Splits the sorted asset list top-down into left and right
///    sub-clusters, allocating capital inversely proportional to each sub-cluster's variance:
///    \[\alpha = 1 - \frac{V_{\text{left}}}{V_{\text{left}} + V_{\text{right}}}\]
///
/// # Preconditions
/// Exclude any market benchmark ticker (such as `"SPY"`) from **both** `features` and
/// `dist_matrix` prior to calling this function so the benchmark is not treated as an
/// investable portfolio constituent.
///
/// # Arguments
/// * `features` - A long-format Polars [`DataFrame`] containing `"ts"`, `"symbol"`, and
///   `"daily_return"` (`f64`) columns for the investable asset universe.
/// * `dist_matrix` - A square `N × (N + 1)` symmetric Mantegna distance [`DataFrame`] produced
///   by [`calculate_spearman_mantegna_matrix`] or [`calculate_mantegna_distance_matrix`] for
///   the exact same set of tickers.
///
/// # Returns
/// A [`DataFrame`] sorted from highest to lowest allocation weight with four columns:
/// - `symbol` (`str`): Ticker symbol.
/// - `hrp_weight` (`f64`): Optimal portfolio weight as a decimal in `[0.0, 1.0]` (summing to `~1.0`).
/// - `weight_pct` (`f64`): Portfolio weight expressed as a percentage (`0.0` to `100.0`).
/// - `ann_volatility` (`f64`): Standalone annualized return volatility \(\sqrt{252 \cdot \sigma_i^2}\).
pub fn calculate_hrp_weights(features: &DataFrame, dist_matrix: &DataFrame) -> anyhow::Result<DataFrame>
{
    // 1. Extract sorted ticker names and the N x N distance matrix from `dist_matrix`
    let symbols: Vec<String> = dist_matrix
        .column("symbol")?
        .str()?
        .into_no_null_iter()
        .map(|s| s.to_string())
        .collect();
    let n = symbols.len();

    let mut dist = vec![vec![0.0_f64; n]; n];
    for (j, sym) in symbols.iter().enumerate() {
        let col_vals = dist_matrix.column(sym)?.f64()?;
        for (i, val) in col_vals.into_no_null_iter().enumerate() {
            dist[i][j] = val;
        }
    }

    // 2. Build aligned N x N sample covariance matrix from `features`
    let base = features
        .clone()
        .lazy()
        .filter(col("daily_return").is_not_null())
        .select([col("ts"), col("symbol"), col("daily_return")]);

    let left = base.clone().select([
        col("ts"),
        col("symbol").alias("symbol_a"),
        col("daily_return").alias("ret_a"),
    ]);
    let right = base.select([
        col("ts"),
        col("symbol").alias("symbol_b"),
        col("daily_return").alias("ret_b"),
    ]);

    let ret_a = col("ret_a");
    let ret_b = col("ret_b");
    let cov_expr = ((ret_a.clone() - ret_a.mean()) * (ret_b.clone() - ret_b.mean())).mean();

    let cov_df = left
        .join(
            right,
            [col("ts")],
            [col("ts")],
            JoinArgs::new(JoinType::Inner),
        )
        .group_by([col("symbol_a"), col("symbol_b")])
        .agg([cov_expr.alias("cov")])
        .collect()?;

    let sym_a_col = cov_df.column("symbol_a")?.str()?;
    let sym_b_col = cov_df.column("symbol_b")?.str()?;
    let cov_col = cov_df.column("cov")?.f64()?;

    let mut cov = vec![vec![0.0_f64; n]; n];
    for idx in 0..cov_df.height() {
        if let (Some(sa), Some(sb), Some(c)) =
            (sym_a_col.get(idx), sym_b_col.get(idx), cov_col.get(idx))
        {
            if let (Some(i), Some(j)) = (
                symbols.iter().position(|s| s == sa),
                symbols.iter().position(|s| s == sb),
            ) {
                cov[i][j] = c;
            }
        }
    }

    // 3. Stage 1 & 2: Single-Linkage Hierarchical Clustering -> Quasi-Diagonal Leaf Order
    let sorted_idx = single_linkage_leaf_order(&dist);

    // 4. Stage 3: Recursive Bisection on the Quasi-Diagonalized Covariance Matrix
    let mut weights = vec![1.0_f64; n];
    let mut clusters: Vec<Vec<usize>> = vec![sorted_idx.clone()];

    while let Some(cluster) = clusters.pop() {
        if cluster.len() <= 1 {
            continue;
        }
        let mid = cluster.len() / 2;
        let left_cluster = cluster[..mid].to_vec();
        let right_cluster = cluster[mid..].to_vec();

        let left_var = cluster_variance(&cov, &left_cluster);
        let right_var = cluster_variance(&cov, &right_cluster);

        // Allocate inversely proportional to cluster variance
        let alpha = 1.0 - left_var / (left_var + right_var);

        for &i in &left_cluster {
            weights[i] *= alpha;
        }
        for &i in &right_cluster {
            weights[i] *= 1.0 - alpha;
        }

        if left_cluster.len() > 1 {
            clusters.push(left_cluster);
        }
        if right_cluster.len() > 1 {
            clusters.push(right_cluster);
        }
    }

    // 5. Return a clean Polars DataFrame sorted from largest weight to smallest
    let mut rows: Vec<(String, f64, f64)> = symbols
        .into_iter()
        .enumerate()
        .map(|(i, sym)| {
            let ann_vol = (cov[i][i] * 252.0).sqrt();
            (sym, weights[i], ann_vol)
        })
        .collect();

    rows.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    let out_syms: Vec<String> = rows.iter().map(|r| r.0.clone()).collect();
    let out_weights: Vec<f64> = rows
        .iter()
        .map(|r| (r.1 * 10_000.0).round() / 10_000.0)
        .collect();
    let out_pct: Vec<f64> = rows
        .iter()
        .map(|r| (r.1 * 10_000.0).round() / 100.0)
        .collect();
    let out_vol: Vec<f64> = rows
        .iter()
        .map(|r| (r.2 * 10_000.0).round() / 10_000.0)
        .collect();
 
    Ok(df!(
        "symbol" => out_syms,
        "hrp_weight" => out_weights,
        "weight_pct" => out_pct,
        "ann_volatility" => out_vol
    )?)
    
}

/// Runs single-linkage hierarchical clustering and returns the flattened dendrogram leaf order.
fn single_linkage_leaf_order(dist: &[Vec<f64>]) -> Vec<usize> {
    let n = dist.len();
    // Each active cluster stores its ordered list of original asset indices
    let mut active: Vec<Vec<usize>> = (0..n).map(|i| vec![i]).collect();

    while active.len() > 1 {
        let mut best_i = 0;
        let mut best_j = 1;
        let mut best_d = f64::INFINITY;

        // Single-linkage distance = minimum pairwise distance between any two members
        for i in 0..active.len() {
            for j in (i + 1)..active.len() {
                let mut min_pair = f64::INFINITY;
                for &u in &active[i] {
                    for &v in &active[j] {
                        if dist[u][v] < min_pair {
                            min_pair = dist[u][v];
                        }
                    }
                }
                if min_pair < best_d {
                    best_d = min_pair;
                    best_i = i;
                    best_j = j;
                }
            }
        }

        let right = active.remove(best_j);
        active[best_i].extend(right);
    }

    active.into_iter().next().unwrap_or_default()
}

/// Computes cluster variance w^T * Cov * w using inverse-variance sub-weights within the cluster.
fn cluster_variance(cov: &[Vec<f64>], indices: &[usize]) -> f64 {
    let inv_vars: Vec<f64> = indices
        .iter()
        .map(|&i| 1.0 / cov[i][i].max(1e-12))
        .collect();
    let sum_inv: f64 = inv_vars.iter().sum();
    let w: Vec<f64> = inv_vars.iter().map(|v| v / sum_inv).collect();

    let mut variance = 0.0;
    for (a, &i) in indices.iter().enumerate() {
        for (b, &j) in indices.iter().enumerate() {
            variance += w[a] * w[b] * cov[i][j];
        }
    }
    variance
}

