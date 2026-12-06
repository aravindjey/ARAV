"""Phase 5 Unit Tests: System G Scientific Verification Engine (reproduction, leakage rejection, Simpson's paradox rejection, abstention)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from core.causal.engine import run_causal_analysis
from core.config import AravSettings
from core.ingestion.loader import ingest_dataset_file, load_bounded_pandas
from core.profiling.profiler import profile_dataset
from core.schemas.models import (
    EpistemicLevel,
    HypothesisRankingBreakdown,
    HypothesisRecord,
    VerificationStatus,
)
from core.statistics.engine import auto_test_relationship
from core.verification.engine import verify_causal_claim, verify_hypothesis
from scripts.generate_sample_datasets import generate_ecommerce_customer_behavior


def _make_hyp(dataset_id: str, pred: str, out: str, exp, adj_p: float | None = None) -> HypothesisRecord:
    return HypothesisRecord(
        hypothesis_id=f"hyp_test_{pred}_{out}",
        dataset_id=dataset_id,
        title=f"{pred} is associated with {out}",
        description=f"Testing relationship between {pred} and {out}.",
        hypothesis_type="association",
        variables=[pred, out],
        treatment_or_predictor=pred,
        outcome=out,
        scientific_rationale="Controlled verification test.",
        required_assumptions=["No severe confounding or leakage."],
        proposed_methodology=exp.method_name,
        p_value=exp.p_value,
        adjusted_p_value=adj_p if adj_p is not None else exp.p_value,
        effect_size=exp.effect_size,
        effect_size_metric=exp.effect_size_name,
        ranking=HypothesisRankingBreakdown(
            data_support=0.8,
            testability=0.8,
            potential_impact=0.8,
            novelty=0.8,
            statistical_plausibility=0.8,
            composite_score=0.8,
        ),
        epistemic_level=EpistemicLevel.OBSERVATIONAL_ASSOCIATION,
        experiment_ids=[exp.experiment_id],
    )


def test_verification_supports_true_signal_and_rejects_leakage(tmp_path: Path):
    csv_path = generate_ecommerce_customer_behavior(tmp_path / "ecom.csv", n_rows=700, seed=42)
    settings = AravSettings(data_dir=tmp_path / "data")
    meta = ingest_dataset_file(csv_path, settings=settings)
    profile = profile_dataset(meta.dataset_id, meta.parquet_path)
    df, _, _ = load_bounded_pandas(meta.parquet_path)

    # 1. Genuine strong signal: delivery_days -> customer_satisfaction
    exp_true = auto_test_relationship(df, "delivery_days", "customer_satisfaction", meta.dataset_id)
    hyp_true = _make_hyp(meta.dataset_id, "delivery_days", "customer_satisfaction", exp_true)
    ver_true = verify_hypothesis(df, profile, hyp_true, exp_true)
    assert ver_true.status in {VerificationStatus.SUPPORTED, VerificationStatus.PARTIALLY_SUPPORTED}
    assert ver_true.evidence_score >= 0.65

    # 2. Target leakage claim MUST BE REJECTED despite extreme p-value
    exp_leak = auto_test_relationship(df, "post_order_retention_score", "repeat_purchase", meta.dataset_id)
    hyp_leak = _make_hyp(meta.dataset_id, "post_order_retention_score", "repeat_purchase", exp_leak)
    ver_leak = verify_hypothesis(df, profile, hyp_leak, exp_leak)
    assert ver_leak.status == VerificationStatus.REJECTED
    assert "leakage" in ver_leak.decision_rationale.lower()


def test_verification_catches_simpsons_paradox_and_rejects(tmp_path: Path):
    """Construct classic Simpson's Paradox:
    Confounder Z strongly drives both X (+) and Y (+), while X's true effect on Y is NEGATIVE (-0.8).
    Marginally, corr(X, Y) > +0.55 (p < 1e-30), so naive stats claim positive effect.
    System G MUST detect sign reversal under confounding control and REJECT the naive claim!
    """
    rng = np.random.default_rng(77)
    n = 900
    z = rng.normal(0, 1.5, size=n)
    x = 1.6 * z + rng.normal(0, 0.7, size=n)
    y = -0.7 * x + 2.8 * z + rng.normal(0, 0.8, size=n)
    raw_csv = tmp_path / "simpson.csv"
    pd.DataFrame({"confounder_z": z, "exposure_x": x, "outcome_y": y}).to_csv(raw_csv, index=False)

    settings = AravSettings(data_dir=tmp_path / "data")
    meta = ingest_dataset_file(raw_csv, settings=settings)
    profile = profile_dataset(meta.dataset_id, meta.parquet_path)
    df, _, _ = load_bounded_pandas(meta.parquet_path)

    exp_naive = auto_test_relationship(df, "exposure_x", "outcome_y", meta.dataset_id)
    assert exp_naive.effect_size is not None and exp_naive.effect_size > 0.4  # naive positive illusion
    hyp_naive = _make_hyp(meta.dataset_id, "exposure_x", "outcome_y", exp_naive)

    ver = verify_hypothesis(df, profile, hyp_naive, exp_naive)
    assert ver.status == VerificationStatus.REJECTED
    conf_check = next(c for c in ver.checks if c.category == "confounding")
    assert conf_check.passed is False
    assert "SIMPSON" in conf_check.detail.upper()


def test_verification_abstains_on_underpowered_small_sample(tmp_path: Path):
    rng = np.random.default_rng(55)
    n = 38
    x = rng.normal(0, 1, size=n)
    y = 0.20 * x + rng.normal(0, 1, size=n)
    csv_p = tmp_path / "tiny.csv"
    pd.DataFrame({"feat_x": x, "target_y": y}).to_csv(csv_p, index=False)

    settings = AravSettings(data_dir=tmp_path / "data")
    meta = ingest_dataset_file(csv_p, settings=settings)
    profile = profile_dataset(meta.dataset_id, meta.parquet_path)
    df, _, _ = load_bounded_pandas(meta.parquet_path)

    exp = auto_test_relationship(df, "feat_x", "target_y", meta.dataset_id)
    hyp = _make_hyp(meta.dataset_id, "feat_x", "target_y", exp, adj_p=0.18)
    ver = verify_hypothesis(df, profile, hyp, exp)
    assert ver.status in {
        VerificationStatus.REQUIRES_ADDITIONAL_EVIDENCE,
        VerificationStatus.INCONCLUSIVE,
    }


def test_verify_causal_claim():
    rng = np.random.default_rng(42)
    n = 1000
    z = rng.normal(0, 1, size=n)
    t = rng.binomial(1, 1.0 / (1.0 + np.exp(-1.2 * z))).astype(float)
    y = 2.0 * t + 2.5 * z + rng.normal(0, 0.9, size=n)
    df = pd.DataFrame({"z": z, "t": t, "y": y})
    causal = run_causal_analysis("ds_vc", df, "t", "y", seed=42)
    ver = verify_causal_claim(causal)
    assert ver.status == VerificationStatus.SUPPORTED
    assert ver.evidence_score >= 0.75
