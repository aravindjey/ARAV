"""Phase 2 Unit Tests: System C Hypothesis Discovery Engine."""

from __future__ import annotations

from pathlib import Path

from core.config import AravSettings
from core.eda.engine import run_autonomous_eda
from core.hypothesis.engine import discover_hypotheses
from core.ingestion.loader import ingest_dataset_file
from core.profiling.profiler import profile_dataset
from scripts.generate_sample_datasets import generate_ecommerce_customer_behavior


def test_hypothesis_discovery_ranking_and_fdr(tmp_path: Path):
    csv_path = generate_ecommerce_customer_behavior(tmp_path / "ecom.csv", n_rows=700, seed=7)
    settings = AravSettings(data_dir=tmp_path / "data")
    meta = ingest_dataset_file(csv_path, settings=settings)
    profile = profile_dataset(meta.dataset_id, meta.parquet_path)
    eda = run_autonomous_eda(meta.dataset_id, meta.parquet_path, profile)

    discovery, experiments = discover_hypotheses(
        dataset_id=meta.dataset_id,
        parquet_path=meta.parquet_path,
        profile=profile,
        eda=eda,
        objective="Explain changes in customer repeat purchase behavior and delivery time impact.",
        max_hypotheses=10,
        seed=7,
    )

    assert len(discovery.hypotheses) >= 4
    assert len(experiments) == len(discovery.hypotheses)
    assert discovery.multiple_testing_correction == "benjamini_hochberg"

    # Must be sorted descending by composite ranking score
    scores = [h.ranking.composite_score for h in discovery.hypotheses]
    assert scores == sorted(scores, reverse=True)

    # Every hypothesis must have FDR-adjusted p-value >= raw p-value and never include leakage feature
    for h in discovery.hypotheses:
        assert "post_order_retention_score" not in h.variables
        assert h.p_value is not None
        assert h.adjusted_p_value is not None
        assert h.adjusted_p_value >= h.p_value - 1e-7
        assert len(h.required_assumptions) >= 1
        assert len(h.experiment_ids) == 1

    # Should discover the true strong relationship involving delivery_days
    vars_found = [set(h.variables) for h in discovery.hypotheses]
    assert any("delivery_days" in s for s in vars_found)
