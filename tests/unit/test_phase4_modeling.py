"""Phase 4 Unit Tests: System F Predictive Modeling Engine across all 5 tasks and leakage guards."""

from __future__ import annotations

from pathlib import Path

from core.config import AravSettings
from core.ingestion.loader import ingest_dataset_file, load_bounded_pandas
from core.modeling.engine import run_predictive_modeling
from core.profiling.profiler import profile_dataset
from scripts.generate_sample_datasets import generate_ecommerce_customer_behavior


def test_modeling_classification_regression_unsupervised_forecasting(tmp_path: Path):
    csv_path = generate_ecommerce_customer_behavior(tmp_path / "ecom.csv", n_rows=650, seed=42)
    settings = AravSettings(data_dir=tmp_path / "data")
    meta = ingest_dataset_file(csv_path, settings=settings)
    profile = profile_dataset(meta.dataset_id, meta.parquet_path)
    df, _, _ = load_bounded_pandas(meta.parquet_path)

    # 1. Classification with leakage exclusion
    cls_res = run_predictive_modeling(
        meta.dataset_id, df, profile, target_column="repeat_purchase", exclude_leakage=True, seed=42
    )
    assert cls_res.task_type == "classification"
    assert "post_order_retention_score" in cls_res.excluded_leakage_columns
    assert "post_order_retention_score" not in cls_res.feature_columns
    assert cls_res.best_model_name is not None
    assert cls_res.final_test_metrics.get("roc_auc", 0.0) > 0.70
    # Exactly one selected model should carry held-out test metrics
    selected = [m for m in cls_res.models if m.is_selected]
    assert len(selected) == 1
    assert selected[0].test_metrics
    assert all(not m.test_metrics for m in cls_res.models if not m.is_selected)

    # 2. Regression
    reg_res = run_predictive_modeling(
        meta.dataset_id, df, profile, target_column="order_value", task_type="regression", seed=42
    )
    assert reg_res.task_type == "regression"
    assert reg_res.final_test_metrics["rmse"] > 0
    assert "r2" in reg_res.final_test_metrics

    # 3. Clustering
    clu_res = run_predictive_modeling(meta.dataset_id, df, profile, task_type="clustering", seed=42)
    assert clu_res.task_type == "clustering"
    assert len(clu_res.models) == 3

    # 4. Anomaly Detection
    ano_res = run_predictive_modeling(meta.dataset_id, df, profile, task_type="anomaly_detection", seed=42)
    assert ano_res.task_type == "anomaly_detection"
    assert len(ano_res.models) == 2

    # 5. Time-Series Forecasting
    fc_res = run_predictive_modeling(
        meta.dataset_id, df, profile, target_column="delivery_days", task_type="forecasting", time_column="order_date", seed=42
    )
    assert fc_res.task_type == "forecasting"
    assert "wape" in fc_res.final_test_metrics
    assert len(fc_res.models) == 3
