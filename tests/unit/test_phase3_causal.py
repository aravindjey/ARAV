"""Phase 3 Unit Tests: System E Causal Intelligence Engine verified against known synthetic SCM ground truth."""

from __future__ import annotations

import numpy as np
import pandas as pd

from core.causal.engine import estimate_difference_in_differences, run_causal_analysis
from core.schemas.models import EpistemicLevel


def test_causal_recovers_true_ate_under_confounding():
    """Known linear SCM with strong confounder Z:
    Z ~ N(0, 1)
    T ~ Bernoulli(sigmoid(1.5 * Z))
    Y = 2.5 * T + 3.0 * Z + eps, eps ~ N(0, 0.8)
    Naive difference in means severely overestimates ATE (~5.0), whereas DML & Backdoor/AIPW recover ~2.5!
    """
    rng = np.random.default_rng(42)
    n = 1500
    z = rng.normal(0, 1, size=n)
    p_t = 1.0 / (1.0 + np.exp(-1.5 * z))
    t = rng.binomial(1, p_t).astype(float)
    y = 2.5 * t + 3.0 * z + rng.normal(0, 0.8, size=n)
    df = pd.DataFrame({"confounder_z": z, "treatment": t, "outcome": y})

    naive_diff = float(df.loc[df["treatment"] == 1, "outcome"].mean() - df.loc[df["treatment"] == 0, "outcome"].mean())
    assert naive_diff > 4.0  # confirm strong confounding bias exists

    res = run_causal_analysis(
        dataset_id="ds_scm_1",
        df=df,
        treatment="treatment",
        outcome="outcome",
        seed=42,
    )
    assert res.identifiable is True
    assert "confounder_z" in res.causal_graph.confounders
    assert res.epistemic_level == EpistemicLevel.IDENTIFIED_CAUSAL_EFFECT
    assert res.e_value is not None and res.e_value > 3.0
    assert res.counterfactual_summary is not None

    # Verify Backdoor OLS, DML, and AIPW all accurately recover true ATE = 2.5 (+/- 0.25)
    by_method = {e.method: e.estimate for e in res.estimates}
    ols_est = next(v for k, v in by_method.items() if "Backdoor Adjusted" in k)
    dml_est = next(v for k, v in by_method.items() if "Double Machine Learning" in k)
    aipw_est = next(v for k, v in by_method.items() if "Augmented IPW" in k)
    assert abs(ols_est - 2.5) < 0.20
    assert abs(dml_est - 2.5) < 0.25
    assert abs(aipw_est - 2.5) < 0.25
    assert all(r.passed for r in res.refutations)


def test_causal_null_effect_under_spurious_confounding():
    """True causal effect is ZERO (0.0), while strong confounder Z creates huge observational correlation!"""
    rng = np.random.default_rng(123)
    n = 1200
    z = rng.normal(0, 1, size=n)
    t = 1.8 * z + rng.normal(0, 0.8, size=n)
    y = 0.0 * t + 2.2 * z + rng.normal(0, 1.0, size=n)
    df = pd.DataFrame({"confounder_z": z, "treatment": t, "outcome": y})

    res = run_causal_analysis(
        dataset_id="ds_scm_null",
        df=df,
        treatment="treatment",
        outcome="outcome",
        seed=123,
    )
    dml = next(e for e in res.estimates if "Double Machine Learning" in e.method)
    assert abs(dml.estimate) < 0.15
    assert dml.p_value is not None and dml.p_value > 0.05
    # Must NOT falsely claim IDENTIFIED_CAUSAL_EFFECT when effect is null
    assert res.epistemic_level != EpistemicLevel.IDENTIFIED_CAUSAL_EFFECT


def test_causal_refuses_cyclic_graph():
    df = pd.DataFrame({"a": np.arange(100, dtype=float), "b": np.arange(100, dtype=float)})
    res = run_causal_analysis(
        dataset_id="ds_cycle",
        df=df,
        treatment="a",
        outcome="b",
        edges=[("a", "b"), ("b", "a")],
    )
    assert res.identifiable is False
    assert res.epistemic_level == EpistemicLevel.UNSUPPORTED_CAUSAL_CLAIM
    assert res.refusal_reason is not None


def test_difference_in_differences_recovers_att():
    """True DiD ATT = +3.5 after period >= 5."""
    rng = np.random.default_rng(99)
    rows = []
    for t in range(10):
        for grp in [0, 1]:
            post = 1.0 if t >= 5 else 0.0
            y = 10.0 + 2.0 * grp + 0.5 * t + 3.5 * grp * post + rng.normal(0, 0.5, size=40)
            for val in y:
                rows.append({"time_period": t, "treated_group": grp, "outcome": val})
    df = pd.DataFrame(rows)
    did = estimate_difference_in_differences(df, "treated_group", "time_period", "outcome", post_cutoff=5)
    assert abs(did.estimate - 3.5) < 0.25
    assert did.p_value is not None and did.p_value < 0.001
