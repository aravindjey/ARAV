"""Phase 7 Integration Test: ARAV-Bench evaluation suite across controlled synthetic and real-world scenarios."""

from __future__ import annotations

from core.benchmarking.suite import run_arav_benchmark


def test_arav_bench_held_out_eval_beats_naive_baseline():
    report = run_arav_benchmark(split="held_out_eval", seed_offset=0)
    assert report.split == "held_out_eval"
    assert len(report.scenarios) == 7
    assert any(not s.is_synthetic for s in report.scenarios)  # real-world validation included
    assert any(s.is_synthetic for s in report.scenarios)

    # ARAV must materially outperform naive baseline on scientific quality (confounding, leakage, Simpson's, abstention)
    assert report.overall_arav_score > report.overall_baseline_score
    assert report.overall_arav_score >= 0.75
    assert "ARAV-Bench Evaluation Report" in report.markdown_report

    # Check key dimensions exist with bootstrap CIs
    for dim in [
        "causal_estimation_accuracy",
        "abstention_quality",
        "robustness",
        "data_understanding_accuracy",
    ]:
        assert dim in report.dimension_summary
        assert len(report.dimension_summary[dim]["arav_ci_95"]) == 2
