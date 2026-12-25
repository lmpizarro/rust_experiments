use polars::prelude::*;
use anyhow;

/// Computes a symmetric pairwise **Spearman-Mantegna distance matrix** across all tickers
/// in `features`.
///
/// For every pair of symbols `(i, j)`, overlapping trading dates are aligned via an inner
/// join on `ts`, daily returns are converted into tie-averaged ordinal ranks (`1..N`), and
/// the Spearman rank correlation \(\rho_{ij}\) is transformed into a true Euclidean metric:
///
/// \[d(i, j) = \sqrt{2(1 - \rho_{ij})}\]
///
/// # Distance Scale
/// - `0.0`: Perfect monotonic co-movement (\(\rho = +1.0\)), including self-pairs on the diagonal.
/// - `~1.4142` (\(\sqrt{2}\)): Uncorrelated rank movements (\(\rho = 0.0\)).
/// - `2.0`: Perfect inverse monotonic movement (\(\rho = -1.0\)).
///
/// # Why Spearman-Mantegna?
/// Ranking returns prior to computing correlation protects distances against single-day
/// outliers (such as earnings gaps or flash crashes), while Mantegna's \(\sqrt{2(1 - \rho)}\)
/// transform satisfies the triangle inequality required by hierarchical clustering (HRP) and
/// Minimum Spanning Trees (MST).
///
/// # Arguments
/// * `features` - A long-format Polars [`DataFrame`] containing at least `"ts"`, `"symbol"`,
///   and `"daily_return"` (`f64`) columns. Null values in `"daily_return"` are filtered out
///   automatically.
///
/// # Returns
/// A square `N × (N + 1)` [`DataFrame`] sorted alphabetically by `"symbol"`, with `"symbol"` as
/// the first column followed by one `f64` distance column per ticker (rounded to 4 decimal places).
pub fn calculate_spearman_mantegna_matrix(features: &DataFrame) -> anyhow::Result<DataFrame>{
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

    // 1. Sort by ret_a, materialize row index so the optimizer cannot reorder rows
    let ranked_a = left
        .join(
            right,
            [col("ts")],
            [col("ts")],
            JoinArgs::new(JoinType::Inner),
        )
        .sort(
            ["symbol_a", "symbol_b", "ret_a"],
            SortMultipleOptions::default(),
        )
        .with_row_index("idx_a", None)
        .collect()?
        .lazy()
        .with_columns([(col("idx_a")
            - col("idx_a").min().over([col("symbol_a"), col("symbol_b")])
            + lit(1))
        .cast(DataType::Float64)
        .alias("raw_rank_a")])
        .with_columns([col("raw_rank_a")
            .mean()
            .over([col("symbol_a"), col("symbol_b"), col("ret_a")])
            .alias("rank_a")]);

    // 2. Sort by ret_b and materialize row index for the second asset
    let paired = ranked_a
        .sort(
            ["symbol_a", "symbol_b", "ret_b"],
            SortMultipleOptions::default(),
        )
        .with_row_index("idx_b", None)
        .collect()?
        .lazy()
        .with_columns([(col("idx_b")
            - col("idx_b").min().over([col("symbol_a"), col("symbol_b")])
            + lit(1))
        .cast(DataType::Float64)
        .alias("raw_rank_b")])
        .with_columns([col("raw_rank_b")
            .mean()
            .over([col("symbol_a"), col("symbol_b"), col("ret_b")])
            .alias("rank_b")]);

    let rank_a = col("rank_a");
    let rank_b = col("rank_b");

    // 3. Spearman correlation = Pearson correlation of ranks
    let cov_ab = ((rank_a.clone() - rank_a.clone().mean())
        * (rank_b.clone() - rank_b.clone().mean()))
    .mean();
    let raw_spearman = cov_ab / (rank_a.std(0) * rank_b.std(0));

    let spearman_expr = when(raw_spearman.clone().gt(lit(1.0)))
        .then(lit(1.0))
        .when(raw_spearman.clone().lt(lit(-1.0)))
        .then(lit(-1.0))
        .otherwise(raw_spearman);

    // 4. Spearman-Mantegna distance: sqrt(2 * (1 - rho_spearman)), rounded to 4 decimals
    let dist_expr = (((lit(2.0) * (lit(1.0) - spearman_expr)).sqrt()) * lit(10_000.0))
        .cast(DataType::Int64)
        .cast(DataType::Float64)
        / lit(10_000.0);

    // 5. Aggregate distance per pair
    let long_dist = paired
        .group_by([col("symbol_a"), col("symbol_b")])
        .agg([dist_expr.alias("dist")])
        .sort(["symbol_a", "symbol_b"], SortMultipleOptions::default())
        .collect()?;

    // 6. Pivot into a square N x N distance matrix
    let mut symbols: Vec<String> = features
        .column("symbol")?
        .unique()?
        .str()?
        .into_no_null_iter()
        .map(|s| s.to_string())
        .collect();
    symbols.sort();

    let pivot_exprs: Vec<Expr> = symbols
        .iter()
        .map(|sym| {
            col("dist")
                .filter(col("symbol_b").eq(lit(sym.as_str())))
                .first()
                .alias(sym.as_str())
        })
        .collect();

    let matrix = long_dist
        .lazy()
        .group_by([col("symbol_a").alias("symbol")])
        .agg(pivot_exprs)
        .sort(["symbol"], SortMultipleOptions::default())
        .collect()?;

    Ok(matrix)
}

/// Computes a symmetric pairwise **Mantegna correlation distance matrix** across all tickers
/// in `features` using linear Pearson correlation.
///
/// For every pair of symbols `(i, j)`, overlapping trading dates are aligned via an inner
/// join on `ts`, and the Pearson correlation coefficient \(\rho_{ij}\) of raw daily returns
/// is transformed into a true Euclidean metric:
///
/// \[d(i, j) = \sqrt{2(1 - \rho_{ij})}\]
///
/// # Distance Scale
/// - `0.0`: Perfect linear co-movement (\(\rho = +1.0\)), including self-pairs on the diagonal.
/// - `~1.4142` (\(\sqrt{2}\)): Uncorrelated linear movements (\(\rho = 0.0\)).
/// - `2.0`: Perfect inverse linear movement (\(\rho = -1.0\)).
///
/// # Pearson vs. Spearman-Mantegna
/// Unlike [`calculate_spearman_mantegna_matrix`], this function operates directly on raw
/// percentage returns rather than ordinal ranks. It runs faster and preserves return magnitude
/// sensitivity, making it useful when large joint market moves carry meaningful signal, though
/// it is more sensitive to single-day outliers than the rank-based variant.
///
/// # Arguments
/// * `features` - A long-format Polars [`DataFrame`] containing at least `"ts"`, `"symbol"`,
///   and `"daily_return"` (`f64`) columns. Null values in `"daily_return"` are filtered out
///   automatically.
///
/// # Returns
/// A square `N × (N + 1)` [`DataFrame`] sorted alphabetically by `"symbol"`, with `"symbol"` as
/// the first column followed by one `f64` distance column per ticker (rounded to 4 decimal places).
pub fn calculate_mantegna_distance_matrix(features: &DataFrame) -> anyhow::Result<DataFrame>
{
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

    // 1. Pearson correlation clamped to [-1.0, 1.0] to prevent floating-point NaN on self-pairs
    let cov_ab =
        ((ret_a.clone() - ret_a.clone().mean()) * (ret_b.clone() - ret_b.clone().mean())).mean();
    let raw_corr = cov_ab / (ret_a.std(0) * ret_b.std(0));

    // 2. Clamp to [-1.0, 1.0] using standard `when` expressions (no extra feature flags)
    let corr_expr = when(raw_corr.clone().gt(lit(1.0)))
        .then(lit(1.0))
        .when(raw_corr.clone().lt(lit(-1.0)))
        .then(lit(-1.0))
        .otherwise(raw_corr);

    // 2. Mantegna distance: sqrt(2 * (1 - corr)), rounded to 4 decimals
    let dist_expr = (((lit(2.0) * (lit(1.0) - corr_expr)).sqrt()) * lit(10_000.0))
        .cast(DataType::Int64)
        .cast(DataType::Float64)
        / lit(10_000.0);

    // 3. Compute pairwise distance for every (symbol_a, symbol_b) pair
    let long_dist = left
        .join(
            right,
            [col("ts")],
            [col("ts")],
            JoinArgs::new(JoinType::Inner),
        )
        .group_by([col("symbol_a"), col("symbol_b")])
        .agg([dist_expr.alias("dist")])
        .sort(["symbol_a", "symbol_b"], SortMultipleOptions::default())
        .collect()?;

    // 4. Collect sorted unique ticker names to build wide columns dynamically
    let mut symbols: Vec<String> = features
        .column("symbol")?
        .unique()?
        .str()?
        .into_no_null_iter()
        .map(|s| s.to_string())
        .collect();
    symbols.sort();

    // 5. Pivot into a square N x N distance matrix
    let pivot_exprs: Vec<Expr> = symbols
        .iter()
        .map(|sym| {
            col("dist")
                .filter(col("symbol_b").eq(lit(sym.as_str())))
                .first()
                .alias(sym.as_str())
        })
        .collect();

    let matrix = long_dist
        .lazy()
        .group_by([col("symbol_a").alias("symbol")])
        .agg(pivot_exprs)
        .sort(["symbol"], SortMultipleOptions::default())
        .collect()?;

    Ok(matrix)
}

pub fn calculate_correlation_matrix(features: &DataFrame) -> PolarsResult<DataFrame> {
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

    // Pearson correlation rounded to 4 decimals without needing the `round_series` feature
    let cov_ab =
        ((ret_a.clone() - ret_a.clone().mean()) * (ret_b.clone() - ret_b.clone().mean())).mean();
    let corr_expr = ((cov_ab / (ret_a.std(0) * ret_b.std(0))) * lit(10_000.0))
        .cast(DataType::Int64)
        .cast(DataType::Float64)
        / lit(10_000.0);

    // 1. Compute pairwise correlation for every (symbol_a, symbol_b) pair
    let long_corr = left
        .join(
            right,
            [col("ts")],
            [col("ts")],
            JoinArgs::new(JoinType::Inner),
        )
        .group_by([col("symbol_a"), col("symbol_b")])
        .agg([corr_expr.alias("corr")])
        .sort(["symbol_a", "symbol_b"], SortMultipleOptions::default())
        .collect()?;

    // 2. Collect sorted unique ticker names to build columns dynamically
    let mut symbols: Vec<String> = features
        .column("symbol")?
        .unique()?
        .str()?
        .into_no_null_iter()
        .map(|s| s.to_string())
        .collect();
    symbols.sort();

    // 3. Pivot into a square N x N matrix using standard group_by + agg
    let pivot_exprs: Vec<Expr> = symbols
        .iter()
        .map(|sym| {
            col("corr")
                .filter(col("symbol_b").eq(lit(sym.as_str())))
                .first()
                .alias(sym.as_str())
        })
        .collect();

    let matrix = long_corr
        .lazy()
        .group_by([col("symbol_a").alias("symbol")])
        .agg(pivot_exprs)
        .sort(["symbol"], SortMultipleOptions::default())
        .collect()?;

    Ok(matrix)
}

