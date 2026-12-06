"""Phase 1 Unit & Integration Tests: Ingestion, System A Profiling, System B EDA, System D Statistics."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from core.config import AravSettings
from core.eda.engine import run_autonomous_eda
from core.ingestion.loader import (
    IngestionError,
    ingest_dataset_file,
    load_bounded_pandas,
    preview_parquet_rows,
)
from core.profiling.profiler import profile_dataset
from core.statistics.engine import (
    apply_multiple_testing_correction,
    auto_test_relationship,
    compare_multiple_groups,
    compare_two_groups,
    run_bayesian_proportion_or_mean,
    run_regression_analysis,
    test_categorical_association,
    test_correlation,
)
from core.storage.database import DatabaseManager
from scripts.generate_sample_datasets import generate_ecommerce_customer_behavior


@pytest.fixture(scope="module")
def sample_env(tmp_path_factory: pytest.TempPathFactory):
    tmp = tmp_path_factory.mktemp("arav_p1")
    csv_path = generate_ecommerce_customer_behavior(tmp / "ecommerce.csv", n_rows=600, seed=42)
    settings = AravSettings(
        data_dir=tmp / "data",
        database_url=f"sqlite:///{tmp / 'test.db'}",
        rust_kernel_path=Path("/Users/arav/Desktop/ARAV/rust/arav_kernel/target/release/arav_kernel"),
    )
    settings.ensure_directories()
    meta = ingest_dataset_file(csv_path, settings=settings)
    profile = profile_dataset(meta.dataset_id, meta.parquet_path)
    return {"tmp": tmp, "settings": settings, "meta": meta, "profile": profile}


def test_ingestion_security_and_formats(tmp_path: Path):
    settings = AravSettings(data_dir=tmp_path / "data")
    # Unsupported extension rejected
    bad = tmp_path / "payload.exe"
    bad.write_bytes(b"MZ12345")
    with pytest.raises(IngestionError):
        ingest_dataset_file(bad, settings=settings)

    # Empty file rejected
    empty = tmp_path / "empty.csv"
    empty.write_bytes(b"")
    with pytest.raises(IngestionError):
        ingest_dataset_file(empty, settings=settings)

    # Excel ingestion works
    xlsx_path = tmp_path / "mini.xlsx"
    pd.DataFrame({"a": [1, 2, 3, 4], "b": ["x", "y", "x", "y"]}).to_excel(xlsx_path, index=False)
    meta_x = ingest_dataset_file(xlsx_path, settings=settings)
    assert meta_x.row_count == 4
    assert meta_x.column_count == 2

    # Parquet ingestion works
    pq_path = tmp_path / "mini.parquet"
    pd.DataFrame({"u": [10.0, 20.0, 30.0], "v": [1, 0, 1]}).to_parquet(pq_path, index=False)
    meta_p = ingest_dataset_file(pq_path, settings=settings)
    assert meta_p.row_count == 3


def test_ingestion_fingerprint_and_preview(sample_env):
    meta = sample_env["meta"]
    assert meta.row_count == 608  # 600 + 8 injected duplicates
    assert meta.column_count == 14
    assert len(meta.sha256) == 64
    assert meta.fingerprint_engine in {"rust_arav_kernel", "python_hashlib"}

    preview = preview_parquet_rows(meta.parquet_path, limit=10, offset=0)
    assert len(preview["rows"]) == 10
    assert preview["total_rows"] == 608

    # Database persistence round-trip
    db = DatabaseManager(sample_env["settings"].database_url)
    db.save_dataset(meta.model_dump())
    loaded = db.get_dataset(meta.dataset_id)
    assert loaded is not None
    assert loaded.sha256 == meta.sha256


def test_system_a_data_intelligence_profile(sample_env):
    profile = sample_env["profile"]
    assert profile.row_count == 608
    assert profile.duplicate_row_count == 8
    assert "currency" in profile.constant_columns
    assert "customer_id" in profile.identifier_columns
    assert "order_date" in profile.datetime_columns
    assert "repeat_purchase" in profile.target_candidates

    # Must detect injected leakage column post_order_retention_score
    leak_features = {lw.feature for lw in profile.leakage_warnings}
    assert "post_order_retention_score" in leak_features

    # Must detect delivery_days outliers
    deliv_col = next(c for c in profile.columns if c.name == "delivery_days")
    assert deliv_col.outlier_count_iqr > 0
    assert 0.0 <= profile.quality.overall_score <= 100.0


def test_system_b_autonomous_eda(sample_env):
    meta = sample_env["meta"]
    profile = sample_env["profile"]
    eda = run_autonomous_eda(meta.dataset_id, meta.parquet_path, profile)

    assert len(eda.univariate_findings) >= 2
    assert len(eda.bivariate_findings) >= 2
    assert len(eda.multivariate_findings) >= 1
    assert len(eda.segment_findings) >= 1
    assert eda.anomaly_summary is not None
    assert eda.anomaly_summary.anomaly_count > 0
    assert len(eda.charts) >= 4

    # Every chart must explain what it shows AND what it does not establish
    for chart in eda.charts:
        assert len(chart.what_it_shows) > 15
        assert len(chart.what_it_does_not_establish) > 15
        assert chart.echarts_option

    # Temporal change-point detection should pick up delivery_days regime shift
    deliv_ts = [tp for tp in eda.temporal_patterns if tp.metric_column == "delivery_days"]
    assert len(deliv_ts) == 1
    assert len(deliv_ts[0].change_points) >= 1


def test_system_d_statistical_research_engine(sample_env):
    meta = sample_env["meta"]
    df, _, _ = load_bounded_pandas(meta.parquet_path)

    # Correlation test
    corr_exp = test_correlation(df, "delivery_days", "customer_satisfaction", meta.dataset_id)
    assert corr_exp.p_value is not None and corr_exp.p_value < 0.001
    assert corr_exp.effect_size is not None and corr_exp.effect_size < -0.25
    assert corr_exp.confidence_interval is not None
    assert corr_exp.bootstrap_ci is not None
    assert corr_exp.statistical_power is not None and corr_exp.statistical_power > 0.9

    # Multi-group comparison (ANOVA / Kruskal-Wallis)
    seg_exp = compare_multiple_groups(df, "customer_segment", "order_value", meta.dataset_id)
    assert seg_exp.p_value is not None and seg_exp.p_value < 0.001
    assert len(seg_exp.assumptions) >= 1

    # Two-group comparison
    bin_exp = compare_two_groups(df, "repeat_purchase", "delivery_days", meta.dataset_id)
    assert bin_exp.p_value is not None and bin_exp.p_value < 0.001

    # Categorical association
    cat_exp = test_categorical_association(df, "customer_segment", "repeat_purchase", meta.dataset_id)
    assert cat_exp.effect_size_name == "Cramér's V"
    assert cat_exp.p_value is not None

    # Logistic regression (binary outcome) & OLS regression (continuous outcome)
    logit_exp = run_regression_analysis(
        df, "repeat_purchase", ["delivery_days", "discount_pct", "purchase_frequency"], meta.dataset_id
    )
    assert "Logistic" in logit_exp.method_name
    assert logit_exp.regression_summary is not None

    ols_exp = run_regression_analysis(
        df, "customer_satisfaction", ["delivery_days", "discount_pct"], meta.dataset_id
    )
    assert "OLS" in ols_exp.method_name
    assert ols_exp.regression_summary is not None
    assert ols_exp.regression_summary["r_squared"] > 0.15

    # Bayesian Beta-Binomial
    bayes_exp = run_bayesian_proportion_or_mean(
        df, "repeat_purchase", meta.dataset_id, group_col="customer_segment"
    )
    assert bayes_exp.posterior_summary is not None
    assert "credible_interval_95" in bayes_exp.posterior_summary

    # Moderation / interaction auto-dispatch
    mod_exp = auto_test_relationship(
        df, "discount_pct", "repeat_purchase", meta.dataset_id, moderator="customer_segment"
    )
    assert mod_exp.regression_summary is not None

    # Multiple testing correction (Benjamini-Hochberg)
    raw_ps = [0.001, 0.02, 0.04, 0.50, 0.80]
    rejected, adj_ps = apply_multiple_testing_correction(raw_ps, method="fdr_bh")
    assert len(rejected) == 5
    assert all(a >= r - 1e-12 for a, r in zip(adj_ps, raw_ps, strict=True))
    assert adj_ps[0] < 0.05
    assert not rejected[-1]
