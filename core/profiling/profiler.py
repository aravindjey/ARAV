"""System A: Data Intelligence Engine — out-of-core dataset profiling, schema inference, and quality scoring."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import polars as pl
from scipy import stats

from core.ingestion.loader import load_bounded_pandas
from core.schemas.models import (
    ColumnProfile,
    ColumnSemanticType,
    CorrelationPair,
    DataQualityScore,
    DatasetProfile,
    LeakageWarning,
)

ID_NAME_RE = re.compile(r"(^id$|_id$|^uuid$|^guid$|_key$|^index$|^row_num$)", re.IGNORECASE)
TARGET_NAME_RE = re.compile(
    r"(target|label|outcome|churn|repeat|convert|conversion|purchase|default|fraud|price|revenue|sales|value|score|satisfaction|survival|status|class|y$)",
    re.IGNORECASE,
)
LEAKAGE_NAME_RE = re.compile(
    r"(post_|after_|future_|leak|next_|target_|ground_truth|actual_outcome|retention_score)",
    re.IGNORECASE,
)

NUMERIC_POLARS_TYPES = {
    pl.Int8,
    pl.Int16,
    pl.Int32,
    pl.Int64,
    pl.UInt8,
    pl.UInt16,
    pl.UInt32,
    pl.UInt64,
    pl.Float32,
    pl.Float64,
    pl.Decimal,
}
INTEGER_POLARS_TYPES = {
    pl.Int8,
    pl.Int16,
    pl.Int32,
    pl.Int64,
    pl.UInt8,
    pl.UInt16,
    pl.UInt32,
    pl.UInt64,
}
DATETIME_POLARS_TYPES = {pl.Date, pl.Datetime, pl.Time}


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if (np.isnan(f) or np.isinf(f)) else round(f, 6)
    except (TypeError, ValueError):
        return None


def _is_numeric_dtype(dtype: pl.DataType) -> bool:
    return type(dtype) in NUMERIC_POLARS_TYPES or dtype in NUMERIC_POLARS_TYPES


def _is_integer_dtype(dtype: pl.DataType) -> bool:
    return type(dtype) in INTEGER_POLARS_TYPES or dtype in INTEGER_POLARS_TYPES


def _is_datetime_dtype(dtype: pl.DataType) -> bool:
    return type(dtype) in DATETIME_POLARS_TYPES or dtype in DATETIME_POLARS_TYPES


def _count_exact_duplicates_duckdb(parquet_path: str) -> int:
    """Count exact duplicate rows out-of-core using DuckDB."""
    con = duckdb.connect(":memory:")
    try:
        total_row = con.execute("SELECT COUNT(*) FROM read_parquet(?)", [parquet_path]).fetchone()
        distinct_row = con.execute(
            "SELECT COUNT(*) FROM (SELECT DISTINCT * FROM read_parquet(?))", [parquet_path]
        ).fetchone()
        total = int(total_row[0]) if total_row else 0
        distinct = int(distinct_row[0]) if distinct_row else 0
        return max(0, total - distinct)
    finally:
        con.close()


def _infer_semantic_type(
    name: str,
    dtype: pl.DataType,
    row_count: int,
    non_null_count: int,
    distinct_count: int,
    sample_values: list[Any],
) -> tuple[ColumnSemanticType, bool, bool, bool]:
    """Classify semantic column role and return (semantic_type, is_constant, is_id, is_high_card)."""
    is_constant = distinct_count <= 1
    if is_constant:
        return ColumnSemanticType.CONSTANT, True, False, False

    cardinality_ratio = distinct_count / max(1, non_null_count)

    if dtype == pl.Boolean:
        return ColumnSemanticType.BOOLEAN, False, False, False

    if _is_datetime_dtype(dtype):
        return ColumnSemanticType.DATETIME, False, False, False

    # Detect identifier columns
    is_id_name = bool(ID_NAME_RE.search(name))
    if (
        (is_id_name and cardinality_ratio >= 0.85 and not isinstance(dtype, pl.Float64 | pl.Float32))
        or (
            (dtype == pl.String or _is_integer_dtype(dtype))
            and row_count >= 20
            and cardinality_ratio >= 0.995
            and is_id_name
        )
    ):
        return ColumnSemanticType.IDENTIFIER, False, True, cardinality_ratio > 0.2

    if _is_numeric_dtype(dtype):
        if distinct_count == 2:
            # Binary 0/1 numeric target/indicator stays numerical_discrete so stats & ML handle it cleanly
            return ColumnSemanticType.NUMERICAL_DISCRETE, False, False, False
        if _is_integer_dtype(dtype) and distinct_count <= 20:
            return ColumnSemanticType.NUMERICAL_DISCRETE, False, False, False
        return ColumnSemanticType.NUMERICAL_CONTINUOUS, False, False, False

    # String / categorical columns
    if dtype in {pl.String, pl.Categorical}:
        # Check if string looks like free text (long average length)
        str_samples = [str(v) for v in sample_values if v is not None]
        avg_len = float(np.mean([len(s) for s in str_samples])) if str_samples else 0.0
        if cardinality_ratio >= 0.98 and row_count >= 20 and avg_len <= 40:
            return ColumnSemanticType.IDENTIFIER, False, True, True
        if avg_len > 60 and cardinality_ratio > 0.5:
            return ColumnSemanticType.TEXT, False, False, True
        if distinct_count > 50 or (distinct_count > 20 and cardinality_ratio > 0.25):
            return ColumnSemanticType.CATEGORICAL_HIGH_CARD, False, False, True
        return ColumnSemanticType.CATEGORICAL_LOW_CARD, False, False, False

    return ColumnSemanticType.CATEGORICAL_LOW_CARD, False, False, False


def _score_target_candidate(col: ColumnProfile) -> float:
    """Heuristically score how plausible a column is as a primary target/outcome variable."""
    if col.is_constant or col.is_identifier_candidate:
        return 0.0
    if col.semantic_type in {
        ColumnSemanticType.DATETIME,
        ColumnSemanticType.TEXT,
        ColumnSemanticType.CATEGORICAL_HIGH_CARD,
    }:
        return 0.0
    if LEAKAGE_NAME_RE.search(col.name):
        return 0.05  # Suspicious leakage columns should not be prioritized as primary target
    if col.null_ratio > 0.35:
        return 0.1

    score = 0.25
    if TARGET_NAME_RE.search(col.name):
        score += 0.45
    if col.distinct_count == 2:
        score += 0.2
    elif col.semantic_type in {
        ColumnSemanticType.NUMERICAL_CONTINUOUS,
        ColumnSemanticType.NUMERICAL_DISCRETE,
    }:
        score += 0.15
    elif col.semantic_type == ColumnSemanticType.CATEGORICAL_LOW_CARD and col.distinct_count <= 10:
        score += 0.10
    score -= col.null_ratio * 0.25
    return round(max(0.0, min(1.0, score)), 4)


def profile_dataset(
    dataset_id: str,
    parquet_path: str | Path,
    max_corr_sample: int = 50_000,
    seed: int = 42,
) -> DatasetProfile:
    """Run System A out-of-core profiling on a Parquet dataset."""
    path_str = str(Path(parquet_path).resolve())
    lf = pl.scan_parquet(path_str)
    schema = lf.collect_schema()
    col_names = schema.names()
    row_count = int(lf.select(pl.len()).collect().item())
    col_count = len(col_names)

    # Single-pass lazy null count and approximate/exact distinct counts
    null_exprs = [pl.col(c).null_count().alias(f"__null_{i}") for i, c in enumerate(col_names)]
    distinct_exprs = [
        pl.col(c).drop_nulls().n_unique().alias(f"__uniq_{i}") for i, c in enumerate(col_names)
    ]
    summary_df = lf.select(null_exprs + distinct_exprs).collect()

    duplicate_row_count = _count_exact_duplicates_duckdb(path_str)
    duplicate_row_ratio = duplicate_row_count / max(1, row_count)

    # Estimate uncompressed memory footprint using a small head slice
    head_df = lf.head(min(1000, row_count)).collect()
    mem_per_row = head_df.estimated_size() / max(1, len(head_df))
    memory_estimate_bytes = int(mem_per_row * row_count)

    columns: list[ColumnProfile] = []
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []
    datetime_cols: list[str] = []
    identifier_cols: list[str] = []
    constant_cols: list[str] = []
    high_card_cols: list[str] = []

    for i, col_name in enumerate(col_names):
        dtype = schema[col_name]
        null_count = int(summary_df[f"__null_{i}"].item())
        non_null_count = row_count - null_count
        null_ratio = round(null_count / max(1, row_count), 6)
        distinct_count = int(summary_df[f"__uniq_{i}"].item())
        cardinality_ratio = round(distinct_count / max(1, non_null_count), 6)

        sample_vals = head_df[col_name].drop_nulls().head(50).to_list()
        semantic_type, is_const, is_id, is_high_card = _infer_semantic_type(
            col_name, dtype, row_count, non_null_count, distinct_count, sample_vals
        )

        cp = ColumnProfile(
            name=col_name,
            raw_dtype=str(dtype),
            semantic_type=semantic_type,
            non_null_count=non_null_count,
            null_count=null_count,
            null_ratio=null_ratio,
            distinct_count=distinct_count,
            cardinality_ratio=cardinality_ratio,
            is_constant=is_const,
            is_identifier_candidate=is_id,
            is_high_cardinality=is_high_card,
        )

        if _is_numeric_dtype(dtype) and non_null_count > 0:
            stats_df = (
                lf.select(
                    pl.col(col_name).cast(pl.Float64).mean().alias("mean"),
                    pl.col(col_name).cast(pl.Float64).std().alias("std"),
                    pl.col(col_name).cast(pl.Float64).min().alias("min"),
                    pl.col(col_name).cast(pl.Float64).quantile(0.25).alias("q25"),
                    pl.col(col_name).cast(pl.Float64).median().alias("median"),
                    pl.col(col_name).cast(pl.Float64).quantile(0.75).alias("q75"),
                    pl.col(col_name).cast(pl.Float64).max().alias("max"),
                    pl.col(col_name).cast(pl.Float64).skew().alias("skew"),
                    pl.col(col_name).cast(pl.Float64).kurtosis().alias("kurt"),
                ).collect()
            )
            cp.mean = _safe_float(stats_df["mean"].item())
            cp.std = _safe_float(stats_df["std"].item())
            cp.min_value = _safe_float(stats_df["min"].item())
            cp.q25 = _safe_float(stats_df["q25"].item())
            cp.median = _safe_float(stats_df["median"].item())
            cp.q75 = _safe_float(stats_df["q75"].item())
            cp.max_value = _safe_float(stats_df["max"].item())
            cp.skewness = _safe_float(stats_df["skew"].item())
            cp.kurtosis = _safe_float(stats_df["kurt"].item())

            # Lazy IQR and MAD outlier counts
            if cp.q25 is not None and cp.q75 is not None and cp.median is not None:
                iqr = cp.q75 - cp.q25
                if iqr > 0:
                    low_fence = cp.q25 - 1.5 * iqr
                    high_fence = cp.q75 + 1.5 * iqr
                    out_iqr = int(
                        lf.filter(
                            (pl.col(col_name).cast(pl.Float64) < low_fence)
                            | (pl.col(col_name).cast(pl.Float64) > high_fence)
                        )
                        .select(pl.len())
                        .collect()
                        .item()
                    )
                    cp.outlier_count_iqr = out_iqr
                    cp.outlier_ratio_iqr = round(out_iqr / max(1, non_null_count), 6)

                mad_val = _safe_float(
                    lf.select(
                        (pl.col(col_name).cast(pl.Float64) - cp.median).abs().median()
                    )
                    .collect()
                    .item()
                )
                if mad_val is not None and mad_val > 0:
                    out_mad = int(
                        lf.filter(
                            (
                                0.6745
                                * (pl.col(col_name).cast(pl.Float64) - cp.median).abs()
                                / mad_val
                            )
                            > 3.5
                        )
                        .select(pl.len())
                        .collect()
                        .item()
                    )
                    cp.outlier_count_mad = out_mad

        elif _is_datetime_dtype(dtype) and non_null_count > 0:
            ts_df = lf.select(
                pl.col(col_name).min().alias("min_ts"),
                pl.col(col_name).max().alias("max_ts"),
            ).collect()
            min_ts = ts_df["min_ts"].item()
            max_ts = ts_df["max_ts"].item()
            cp.min_timestamp = min_ts.isoformat() if hasattr(min_ts, "isoformat") else str(min_ts)
            cp.max_timestamp = max_ts.isoformat() if hasattr(max_ts, "isoformat") else str(max_ts)

        # Top values for categorical/boolean/discrete columns
        if semantic_type in {
            ColumnSemanticType.CATEGORICAL_LOW_CARD,
            ColumnSemanticType.CATEGORICAL_HIGH_CARD,
            ColumnSemanticType.BOOLEAN,
            ColumnSemanticType.NUMERICAL_DISCRETE,
            ColumnSemanticType.CONSTANT,
        } and non_null_count > 0:
            vc = (
                lf.select(pl.col(col_name))
                .drop_nulls()
                .group_by(col_name)
                .len()
                .sort("len", descending=True)
                .head(8)
                .collect()
            )
            cp.top_values = [
                {
                    "value": str(r[col_name]),
                    "count": int(r["len"]),
                    "ratio": round(int(r["len"]) / max(1, non_null_count), 4),
                }
                for r in vc.to_dicts()
            ]

        cp.target_candidate_score = _score_target_candidate(cp)
        cp.is_target_candidate = cp.target_candidate_score >= 0.45

        columns.append(cp)

        if semantic_type in {
            ColumnSemanticType.NUMERICAL_CONTINUOUS,
            ColumnSemanticType.NUMERICAL_DISCRETE,
        }:
            numeric_cols.append(col_name)
        elif semantic_type in {
            ColumnSemanticType.CATEGORICAL_LOW_CARD,
            ColumnSemanticType.CATEGORICAL_HIGH_CARD,
            ColumnSemanticType.BOOLEAN,
        }:
            categorical_cols.append(col_name)
        elif semantic_type == ColumnSemanticType.DATETIME:
            datetime_cols.append(col_name)

        if is_id:
            identifier_cols.append(col_name)
        if is_const:
            constant_cols.append(col_name)
        if is_high_card:
            high_card_cols.append(col_name)

    target_candidates = [
        c.name
        for c in sorted(columns, key=lambda x: x.target_candidate_score, reverse=True)
        if c.target_candidate_score >= 0.35
    ][:5]

    # Bounded sample for pairwise correlation, missingness correlation, and leakage scanning
    sample_pdf, _, _ = load_bounded_pandas(path_str, max_rows=max_corr_sample, seed=seed)

    # Pairwise Pearson & Spearman correlations across numeric columns (excluding IDs & constants)
    active_num = [c for c in numeric_cols if c not in identifier_cols and c not in constant_cols]
    corr_pairs: list[CorrelationPair] = []
    if len(active_num) >= 2:
        num_df = sample_pdf[active_num].apply(pd.to_numeric, errors="coerce")
        pearson_mat = num_df.corr(method="pearson")
        spearman_mat = num_df.corr(method="spearman")
        for idx_a in range(len(active_num)):
            for idx_b in range(idx_a + 1, len(active_num)):
                ca, cb = active_num[idx_a], active_num[idx_b]
                pr = _safe_float(pearson_mat.loc[ca, cb])
                sr = _safe_float(spearman_mat.loc[ca, cb])
                valid_n = int(num_df[[ca, cb]].dropna().shape[0])
                if pr is not None or sr is not None:
                    corr_pairs.append(
                        CorrelationPair(
                            column_a=ca,
                            column_b=cb,
                            pearson_r=pr,
                            spearman_rho=sr,
                            sample_size=valid_n,
                        )
                    )
        corr_pairs.sort(
            key=lambda p: max(abs(p.pearson_r or 0.0), abs(p.spearman_rho or 0.0)),
            reverse=True,
        )

    # Missingness correlations (MAR / structural missingness diagnostics)
    missing_cols = [c.name for c in columns if 0.005 <= c.null_ratio < 0.995]
    missing_corrs: list[dict[str, Any]] = []
    if len(missing_cols) >= 2:
        miss_df = sample_pdf[missing_cols].isna().astype(float)
        m_mat = miss_df.corr()
        for i in range(len(missing_cols)):
            for j in range(i + 1, len(missing_cols)):
                r_val = _safe_float(m_mat.iloc[i, j])
                if r_val is not None and abs(r_val) >= 0.15:
                    missing_corrs.append(
                        {
                            "column_a": missing_cols[i],
                            "column_b": missing_cols[j],
                            "missingness_r": r_val,
                        }
                    )
        missing_corrs.sort(key=lambda x: abs(x["missingness_r"]), reverse=True)

    # Suspicious leakage detection relative to top candidate targets
    leakage_warnings: list[LeakageWarning] = []
    checked_pairs: set[tuple[str, str]] = set()
    primary_targets = target_candidates[:3]
    for target in primary_targets:
        if target not in sample_pdf.columns:
            continue
        target_series = pd.to_numeric(sample_pdf[target], errors="coerce")
        if target_series.dropna().nunique() < 2:
            continue
        for feat in active_num:
            if feat == target or (feat, target) in checked_pairs:
                continue
            checked_pairs.add((feat, target))
            feat_series = pd.to_numeric(sample_pdf[feat], errors="coerce")
            paired = pd.concat([feat_series, target_series], axis=1).dropna()
            if len(paired) < 20:
                continue
            r_val, _ = stats.pearsonr(paired.iloc[:, 0], paired.iloc[:, 1])
            rho_val, _ = stats.spearmanr(paired.iloc[:, 0], paired.iloc[:, 1])
            max_assoc = max(abs(float(r_val)), abs(float(rho_val)))
            suspicious_name = bool(LEAKAGE_NAME_RE.search(feat))

            if max_assoc >= 0.95 or (suspicious_name and max_assoc >= 0.75):
                severity = "high" if (max_assoc >= 0.985 or suspicious_name) else "medium"
                reason = (
                    f"Feature '{feat}' exhibits near-deterministic association (max |r|,|rho|={max_assoc:.3f}) "
                    f"with candidate target '{target}'"
                    + (" and matches a post-outcome naming pattern." if suspicious_name else ".")
                )
                leakage_warnings.append(
                    LeakageWarning(
                        feature=feat,
                        target=target,
                        severity=severity,
                        reason=reason,
                        metric_value=round(max_assoc, 4),
                    )
                )

    # Composite Data Quality Scoring (0-100)
    avg_null_ratio = float(np.mean([c.null_ratio for c in columns])) if columns else 0.0
    completeness_score = round(max(0.0, 100.0 * (1.0 - avg_null_ratio * 2.0)), 2)
    uniqueness_score = round(max(0.0, 100.0 * (1.0 - duplicate_row_ratio * 4.0)), 2)

    avg_outlier_ratio = (
        float(np.mean([c.outlier_ratio_iqr for c in columns if c.name in active_num]))
        if active_num
        else 0.0
    )
    validity_score = round(max(0.0, 100.0 * (1.0 - avg_outlier_ratio * 2.5)), 2)

    const_ratio = len(constant_cols) / max(1, col_count)
    consistency_score = round(max(0.0, 100.0 * (1.0 - const_ratio * 1.5)), 2)

    high_leaks = sum(1 for lw in leakage_warnings if lw.severity == "high")
    med_leaks = sum(1 for lw in leakage_warnings if lw.severity == "medium")
    leakage_penalty = min(20.0, high_leaks * 8.0 + med_leaks * 4.0)

    overall_score = round(
        max(
            0.0,
            min(
                100.0,
                0.35 * completeness_score
                + 0.25 * uniqueness_score
                + 0.20 * validity_score
                + 0.20 * consistency_score
                - leakage_penalty,
            ),
        ),
        2,
    )

    issues: list[str] = []
    if duplicate_row_count > 0:
        issues.append(
            f"Detected {duplicate_row_count} exact duplicate rows ({duplicate_row_ratio * 100:.2f}%)."
        )
    for c in columns:
        if c.null_ratio >= 0.05:
            issues.append(f"Column '{c.name}' has {c.null_ratio * 100:.1f}% missing values.")
        if c.is_constant:
            issues.append(f"Column '{c.name}' is constant (zero information variance).")
        if c.outlier_ratio_iqr >= 0.05:
            issues.append(
                f"Column '{c.name}' has {c.outlier_count_iqr} IQR outliers ({c.outlier_ratio_iqr * 100:.1f}%)."
            )
    for lw in leakage_warnings:
        issues.append(f"[LEAKAGE RISK - {lw.severity.upper()}] {lw.reason}")

    quality = DataQualityScore(
        overall_score=overall_score,
        completeness_score=completeness_score,
        uniqueness_score=uniqueness_score,
        validity_score=validity_score,
        consistency_score=consistency_score,
        leakage_risk_penalty=leakage_penalty,
        issues=issues,
    )

    return DatasetProfile(
        dataset_id=dataset_id,
        row_count=row_count,
        column_count=col_count,
        duplicate_row_count=duplicate_row_count,
        duplicate_row_ratio=round(duplicate_row_ratio, 6),
        memory_estimate_bytes=memory_estimate_bytes,
        columns=columns,
        numerical_columns=numeric_cols,
        categorical_columns=categorical_cols,
        datetime_columns=datetime_cols,
        identifier_columns=identifier_cols,
        constant_columns=constant_cols,
        high_cardinality_columns=high_card_cols,
        target_candidates=target_candidates,
        top_correlations=corr_pairs[:25],
        missingness_correlations=missing_corrs[:15],
        leakage_warnings=leakage_warnings,
        quality=quality,
    )
