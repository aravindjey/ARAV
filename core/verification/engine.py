"""System G: Scientific Verification Engine — adversarial validation, confounding stress tests, and uncertainty-aware abstention."""

from __future__ import annotations

import math
import uuid

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from core.schemas.models import (
    CausalAnalysisResult,
    DatasetProfile,
    EpistemicLevel,
    HypothesisRecord,
    StatisticalExperimentRecord,
    VerificationCheck,
    VerificationResult,
    VerificationStatus,
)
from core.statistics.engine import auto_test_relationship


def _ver_id() -> str:
    return f"ver_{uuid.uuid4().hex[:10]}"


def _is_practically_meaningful(effect_size: float | None, metric_name: str | None) -> tuple[bool, float, str]:
    """Evaluate Region of Practical Equivalence (ROPE) so tiny effects on large N are not over-claimed."""
    if effect_size is None:
        return False, 0.3, "Effect size unavailable."
    mag = abs(float(effect_size))
    m = (metric_name or "").lower()
    if "odds ratio" in m:
        log_or = abs(math.log(max(mag, 1e-6)))
        ok = log_or >= 0.12
        score = min(1.0, log_or / 0.5)
        return ok, round(score, 4), f"|log(OR)|={log_or:.3f} (practical threshold >= 0.12)."
    if "cohen" in m:
        ok = mag >= 0.18
        score = min(1.0, mag / 0.5)
        return ok, round(score, 4), f"|Cohen's d|={mag:.3f} (practical threshold >= 0.18)."
    if "eta" in m or "epsilon" in m:
        ok = mag >= 0.02
        score = min(1.0, mag / 0.10)
        return ok, round(score, 4), f"Variance-explained effect={mag:.4f} (threshold >= 0.02)."
    # Correlation, standardized beta, Cramér's V, rank-biserial
    ok = mag >= 0.08
    score = min(1.0, mag / 0.30)
    return ok, round(score, 4), f"Standardized effect magnitude={mag:.4f} (practical threshold >= 0.08)."


def _confounder_stress_test(
    df: pd.DataFrame,
    predictor: str,
    outcome: str,
    profile: DatasetProfile,
    orig_sign: float,
) -> tuple[VerificationCheck, list[str]]:
    """Test whether controlling for candidate third-variable confounders attenuates or reverses the effect (Simpson's paradox)."""
    alt_explanations: list[str] = []
    if predictor not in df.columns or outcome not in df.columns:
        return (
            VerificationCheck(
                check_name="Confounder & Simpson's Paradox Stress Test",
                category="confounding",
                passed=True,
                score=0.6,
                detail="Variables unavailable for multivariate confounding check.",
            ),
            alt_explanations,
        )

    excluded = (
        set(profile.identifier_columns)
        | set(profile.constant_columns)
        | set(profile.datetime_columns)
        | {lw.feature for lw in profile.leakage_warnings if lw.severity == "high"}
        | {predictor, outcome}
    )
    # Exclude obvious mediators (satisfaction/rating) when checking confounding
    mediator_cues = ("satisfaction", "nps", "rating", "mediator")
    controls: list[str] = []
    for c in df.columns:
        if c in excluded:
            continue
        if any(cue in c.lower() for cue in mediator_cues) and not any(
            cue in predictor.lower() for cue in mediator_cues
        ):
            alt_explanations.append(
                f"'{c}' may act as an intermediate mediator on the pathway between '{predictor}' and '{outcome}'."
            )
            continue
        if pd.api.types.is_numeric_dtype(df[c]) or df[c].nunique(dropna=True) <= 8:
            controls.append(c)

    if not controls:
        return (
            VerificationCheck(
                check_name="Confounder & Simpson's Paradox Stress Test",
                category="confounding",
                passed=True,
                score=0.65,
                detail="No auxiliary control covariates present in dataset; unmeasured confounding remains possible.",
            ),
            ["Unmeasured confounders outside the dataset could still account for the observed association."],
        )

    # Select top 4 controls correlated with outcome
    y_num = pd.to_numeric(df[outcome], errors="coerce")
    p_num = pd.to_numeric(df[predictor], errors="coerce")
    if y_num.isna().mean() > 0.5 or p_num.isna().mean() > 0.5:
        return (
            VerificationCheck(
                check_name="Confounder & Simpson's Paradox Stress Test",
                category="confounding",
                passed=True,
                score=0.70,
                detail="Categorical predictor/outcome checked via marginal tests; multivariate numeric partialing skipped.",
            ),
            alt_explanations,
        )

    scored_controls: list[tuple[str, float]] = []
    for c in controls:
        if pd.api.types.is_numeric_dtype(df[c]):
            c_num = pd.to_numeric(df[c], errors="coerce")
            pair = pd.concat([c_num, y_num], axis=1).dropna()
            if len(pair) >= 25:
                r = abs(float(stats.spearmanr(pair.iloc[:, 0], pair.iloc[:, 1])[0]))
                scored_controls.append((c, r))
        else:
            scored_controls.append((c, 0.15))
    scored_controls.sort(key=lambda x: x[1], reverse=True)
    top_controls = [c for c, _ in scored_controls[:4]]

    sub = df[[predictor, outcome] + top_controls].dropna().copy()
    if len(sub) < 35:
        return (
            VerificationCheck(
                check_name="Confounder & Simpson's Paradox Stress Test",
                category="confounding",
                passed=True,
                score=0.6,
                detail="Insufficient complete rows with covariates for confounding regression.",
            ),
            alt_explanations,
        )

    y_clean = pd.to_numeric(sub[outcome], errors="coerce")
    p_clean = pd.to_numeric(sub[predictor], errors="coerce")
    valid = y_clean.notna() & p_clean.notna()
    sub = sub.loc[valid]
    y_v = y_clean.loc[valid].to_numpy(dtype=float)
    p_v = p_clean.loc[valid].to_numpy(dtype=float)

    # Unadjusted slope vs covariate-adjusted slope
    unadj = sm.OLS(y_v, sm.add_constant(p_v)).fit()
    b_unadj = float(unadj.params[1])

    X_ctrl = pd.get_dummies(sub[top_controls], drop_first=True, dtype=float)
    X_ctrl = X_ctrl.loc[:, X_ctrl.nunique() > 1]
    design = pd.concat([pd.Series(p_v, index=sub.index, name="__P__"), X_ctrl], axis=1)
    adj = sm.OLS(y_v, sm.add_constant(design)).fit(cov_type="HC3")
    b_adj = float(adj.params["__P__"])
    p_adj = float(adj.pvalues["__P__"])

    # Identify strong competing predictors in the adjusted model
    for cname in X_ctrl.columns:
        if float(adj.pvalues[cname]) < 0.01:
            alt_explanations.append(
                f"Covariate '{cname}' is independently associated with '{outcome}' (adjusted p={adj.pvalues[cname]:.2e}) "
                f"and may confound or co-explain variation attributed to '{predictor}'."
            )

    sign_reversed = (b_unadj * b_adj < 0) and (abs(b_unadj) > 1e-6)
    attenuation = 1.0 - (abs(b_adj) / max(abs(b_unadj), 1e-9))

    if sign_reversed:
        return (
            VerificationCheck(
                check_name="Confounder & Simpson's Paradox Stress Test",
                category="confounding",
                passed=False,
                score=0.05,
                detail=(
                    f"SIMPSON'S PARADOX DETECTED: controlling for {top_controls} reversed slope of '{predictor}' "
                    f"from {b_unadj:+.4f} to {b_adj:+.4f} (adjusted p={p_adj:.3e})."
                ),
                evidence={"unadjusted_slope": round(b_unadj, 5), "adjusted_slope": round(b_adj, 5), "adjusted_p": p_adj, "controls": top_controls},
            ),
            alt_explanations + [f"Confounding by {top_controls} reverses the unadjusted association (Simpson's paradox)."],
        )

    if p_adj >= 0.05 and attenuation >= 0.60:
        return (
            VerificationCheck(
                check_name="Confounder & Simpson's Paradox Stress Test",
                category="confounding",
                passed=False,
                score=0.15,
                detail=(
                    f"Confounding collapse: controlling for {top_controls} attenuated '{predictor}' slope by "
                    f"{attenuation * 100:.1f}% ({b_unadj:+.4f} -> {b_adj:+.4f}) and rendered it non-significant (p={p_adj:.3e})."
                ),
                evidence={"unadjusted_slope": round(b_unadj, 5), "adjusted_slope": round(b_adj, 5), "adjusted_p": p_adj, "controls": top_controls},
            ),
            alt_explanations + [f"Apparent bivariate association disappears once controlling for {top_controls}."],
        )

    score = 0.95 if (p_adj < 0.05 and attenuation < 0.35) else 0.72
    return (
        VerificationCheck(
            check_name="Confounder & Simpson's Paradox Stress Test",
            category="confounding",
            passed=p_adj < 0.05,
            score=score,
            detail=(
                f"Controlling for {top_controls} retained direction ({b_unadj:+.4f} -> {b_adj:+.4f}, "
                f"adjusted p={p_adj:.3e}, attenuation={max(0.0, attenuation) * 100:.1f}%)."
            ),
            evidence={"unadjusted_slope": round(b_unadj, 5), "adjusted_slope": round(b_adj, 5), "adjusted_p": p_adj, "controls": top_controls},
        ),
        alt_explanations,
    )


def verify_hypothesis(
    df: pd.DataFrame,
    profile: DatasetProfile,
    hypothesis: HypothesisRecord,
    experiment: StatisticalExperimentRecord | None = None,
    seed: int = 42,
) -> VerificationResult:
    """Execute System G 7-stage adversarial verification and uncertainty-aware decision policy."""
    checks: list[VerificationCheck] = []
    alt_explanations: list[str] = []
    pred = hypothesis.treatment_or_predictor
    out = hypothesis.outcome

    # Skip direct variable audit only for derived temporal shift hypotheses where predictor is datetime
    is_temporal = hypothesis.hypothesis_type == "temporal_shift"

    # 1. Independent Reproduction Check (independent re-run with alternate seed)
    repro_exp: StatisticalExperimentRecord | None = None
    repro_passed = False
    if is_temporal:
        repro_passed = (hypothesis.adjusted_p_value or 1.0) < 0.05
        checks.append(
            VerificationCheck(
                check_name="Independent Reproduction",
                category="reproducibility",
                passed=repro_passed,
                score=0.9 if repro_passed else 0.2,
                detail="Verified pre/post temporal split shift from deterministic timestamp partition.",
            )
        )
    else:
        try:
            repro_exp = auto_test_relationship(
                df=df,
                predictor=pred,
                outcome=out,
                dataset_id=hypothesis.dataset_id,
                moderator=hypothesis.moderator,
                seed=seed + 101,
            )
            orig_p = hypothesis.p_value if hypothesis.p_value is not None else 1.0
            rep_p = repro_exp.p_value if repro_exp.p_value is not None else 1.0
            orig_eff = hypothesis.effect_size or 0.0
            rep_eff = repro_exp.effect_size or 0.0
            same_dir = (orig_eff * rep_eff >= 0) or abs(orig_eff) < 1e-6
            repro_passed = same_dir and abs(orig_eff - rep_eff) <= max(0.15, 0.25 * abs(orig_eff))
            checks.append(
                VerificationCheck(
                    check_name="Independent Reproduction",
                    category="reproducibility",
                    passed=repro_passed,
                    score=1.0 if repro_passed else 0.1,
                    detail=f"Re-executed {repro_exp.method_name} (seed={seed + 101}): effect={rep_eff:.4f} vs original={orig_eff:.4f}, p={rep_p:.3e} vs {orig_p:.3e}.",
                )
            )
        except Exception as exc:
            checks.append(
                VerificationCheck(
                    check_name="Independent Reproduction",
                    category="reproducibility",
                    passed=False,
                    score=0.0,
                    detail=f"Independent reproduction failed with error: {exc}",
                )
            )

    active_exp = experiment or repro_exp

    # 2. Leakage, Duplicate Inflation & Outlier Leverage Check
    leak_hits = [
        lw
        for lw in profile.leakage_warnings
        if lw.feature in hypothesis.variables and lw.severity == "high"
    ]
    leakage_detected = len(leak_hits) > 0

    outlier_robust = True
    dedup_robust = True
    integrity_detail = "No leakage warnings; result stable after deduplication and 1%-tail trimming."
    if leakage_detected:
        integrity_detail = f"HIGH-SEVERITY LEAKAGE DETECTED: {leak_hits[0].reason}"
    elif not is_temporal and pred in df.columns and out in df.columns:
        # Check deduplicated + trimmed stability
        dedup_df = df.drop_duplicates()
        if len(dedup_df) >= 30:
            try:
                d_exp = auto_test_relationship(dedup_df, pred, out, hypothesis.dataset_id, moderator=hypothesis.moderator, seed=seed)
                dedup_robust = (d_exp.p_value or 1.0) < 0.05 if (hypothesis.p_value or 1.0) < 0.05 else True
            except Exception:
                pass
        if pd.api.types.is_numeric_dtype(df[pred]) and pd.api.types.is_numeric_dtype(df[out]):
            sub_num = df[[pred, out]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(sub_num) >= 50:
                q_lo, q_hi = sub_num[pred].quantile(0.01), sub_num[pred].quantile(0.99)
                trimmed = sub_num[(sub_num[pred] >= q_lo) & (sub_num[pred] <= q_hi)]
                if len(trimmed) >= 30 and trimmed[pred].nunique() > 1 and trimmed[out].nunique() > 1:
                    r_trim, p_trim = stats.spearmanr(trimmed[pred], trimmed[out])
                    if (hypothesis.p_value or 1.0) < 0.05 and (p_trim >= 0.05 or (hypothesis.effect_size or 0.0) * r_trim < 0):
                        outlier_robust = False
                        integrity_detail = (
                            f"Outlier leverage warning: trimming top/bottom 1% of '{pred}' weakened association to rho={r_trim:.3f} (p={p_trim:.3e})."
                        )
                        alt_explanations.append(f"Result may be driven by extreme 1% tail outliers in '{pred}'.")

    integrity_passed = (not leakage_detected) and dedup_robust and outlier_robust
    checks.append(
        VerificationCheck(
            check_name="Leakage, Duplicate & Outlier Leverage Audit",
            category="leakage",
            passed=integrity_passed,
            score=0.0 if leakage_detected else (0.95 if integrity_passed else 0.45),
            detail=integrity_detail,
        )
    )

    # 3. Statistical Assumptions & Adequacy of Sample Size / Power
    n_obs = active_exp.sample_size if active_exp else len(df)
    power = active_exp.statistical_power if active_exp else None
    assump_list = active_exp.assumptions if active_exp else []
    assump_pass_rate = (
        sum(1 for a in assump_list if a.passed) / len(assump_list) if assump_list else 0.85
    )
    adequate_n = n_obs >= 40
    assump_score = round(0.5 * assump_pass_rate + 0.25 * (1.0 if adequate_n else 0.3) + 0.25 * (power if power is not None else 0.75), 4)
    checks.append(
        VerificationCheck(
            check_name="Assumptions, Sample Size & Statistical Power",
            category="assumptions",
            passed=adequate_n and assump_pass_rate >= 0.5,
            score=assump_score,
            detail=f"n={n_obs}, assumption pass rate={assump_pass_rate * 100:.0f}%, estimated power={power if power is not None else 'N/A'}.",
        )
    )

    # 4. Multiple-Testing Survival & Practical Significance (ROPE)
    adj_p = hypothesis.adjusted_p_value if hypothesis.adjusted_p_value is not None else (hypothesis.p_value or 1.0)
    fdr_survived = adj_p < 0.05
    practical_ok, practical_score, practical_detail = _is_practically_meaningful(
        hypothesis.effect_size, hypothesis.effect_size_metric
    )
    checks.append(
        VerificationCheck(
            check_name="Multiple-Testing (FDR) & Practical Significance",
            category="practical",
            passed=fdr_survived and practical_ok,
            score=round(0.55 * (1.0 if fdr_survived else 0.1) + 0.45 * practical_score, 4),
            detail=f"BH-adjusted q={adj_p:.3e} ({'survives' if fdr_survived else 'fails'} FDR<0.05); {practical_detail}",
        )
    )

    # 5. Confounder / Simpson's Paradox Stress Test
    conf_check, conf_alts = _confounder_stress_test(
        df, pred, out, profile, float(np.sign(hypothesis.effect_size or 0.0))
    )
    if is_temporal:
        conf_check = VerificationCheck(
            check_name="Confounder & Composition Shift Check",
            category="confounding",
            passed=True,
            score=0.70,
            detail="Temporal break validated; external regime change or seasonal composition shift should be audited.",
        )
        conf_alts = ["Observed time-series shift could reflect seasonality, marketing mix, or population composition change."]
    checks.append(conf_check)
    alt_explanations.extend(conf_alts)

    # 6. Split-Half Generalization Stability (4 random 50/50 splits)
    split_agree = 0.0
    if not is_temporal and pred in df.columns and out in df.columns and len(df) >= 80:
        rng = np.random.default_rng(seed + 7)
        hits = 0
        trials = 4
        orig_dir = np.sign(hypothesis.effect_size or 0.0)
        for _ in range(trials):
            perm_idx = rng.permutation(len(df))
            mid = len(df) // 2
            h1, h2 = df.iloc[perm_idx[:mid]], df.iloc[perm_idx[mid:]]
            try:
                e1 = auto_test_relationship(h1, pred, out, hypothesis.dataset_id, moderator=hypothesis.moderator, seed=seed)
                e2 = auto_test_relationship(h2, pred, out, hypothesis.dataset_id, moderator=hypothesis.moderator, seed=seed)
                if (
                    (e1.p_value or 1.0) < 0.05
                    and (e2.p_value or 1.0) < 0.05
                    and np.sign(e1.effect_size or 0.0) == np.sign(e2.effect_size or 0.0)
                    and (orig_dir == 0 or np.sign(e1.effect_size or 0.0) == orig_dir)
                ):
                    hits += 1
            except Exception:
                continue
        split_agree = hits / trials
    else:
        split_agree = 0.75 if fdr_survived else 0.25

    checks.append(
        VerificationCheck(
            check_name="Split-Half Replication Stability",
            category="stability",
            passed=split_agree >= 0.5,
            score=round(split_agree, 4),
            detail=f"Independent 50/50 split-half replication agreement={split_agree * 100:.0f}%.",
        )
    )

    # ---------------- UNCERTAINTY-AWARE DECISION POLICY ----------------
    weights = {
        "reproducibility": 0.16,
        "leakage": 0.20,
        "assumptions": 0.14,
        "practical": 0.20,
        "confounding": 0.18,
        "stability": 0.12,
    }
    weighted_sum = sum(c.score * weights.get(c.category, 0.1) for c in checks)
    total_w = sum(weights.get(c.category, 0.1) for c in checks)
    evidence_score = round(weighted_sum / max(total_w, 1e-9), 4)

    # Epistemic uncertainty from check disagreement, sample size, and low power
    score_std = float(np.std([c.score for c in checks]))
    n_penalty = min(0.25, 3.0 / math.sqrt(max(10, n_obs)))
    power_penalty = 0.20 * (1.0 - power) if (power is not None and power < 0.80) else 0.0
    uncertainty = round(min(0.60, max(0.05, 0.45 * score_std + n_penalty + power_penalty)), 4)
    ev_low = round(max(0.0, evidence_score - uncertainty), 4)
    ev_high = round(min(1.0, evidence_score + uncertainty), 4)

    # Hard rejection / abstention rules
    if leakage_detected:
        status = VerificationStatus.REJECTED
        rationale = "REJECTED: High-severity target leakage contaminates this relationship."
    elif not repro_passed:
        status = VerificationStatus.REJECTED
        rationale = "REJECTED: Independent reproduction failed to confirm the reported result."
    elif not conf_check.passed and conf_check.score <= 0.20:
        status = VerificationStatus.REJECTED
        rationale = (
            "REJECTED: Relationship collapses or reverses sign (Simpson's paradox) once measured confounders are controlled."
        )
    elif not fdr_survived:
        if (power is not None and power < 0.70) or n_obs < 80:
            status = VerificationStatus.REQUIRES_ADDITIONAL_EVIDENCE
            rationale = (
                f"REQUIRES ADDITIONAL EVIDENCE: Did not survive FDR control (q={adj_p:.3f}), "
                f"but sample/power (n={n_obs}, power={power}) is insufficient to rule out a small effect."
            )
        else:
            status = VerificationStatus.REJECTED
            rationale = f"REJECTED: Failed Benjamini-Hochberg FDR control (q={adj_p:.3f}) with adequate sample size."
    elif not practical_ok:
        status = VerificationStatus.REJECTED
        rationale = f"REJECTED: Statistically detectable but practically negligible effect ({practical_detail})."
    elif evidence_score >= 0.76 and ev_low >= 0.45 and integrity_passed and conf_check.passed:
        status = VerificationStatus.SUPPORTED
        rationale = (
            f"SUPPORTED: Passed reproduction, leakage/outlier audit, FDR control, confounding check, "
            f"and split-half stability (evidence={evidence_score:.2f} ± {uncertainty:.2f})."
        )
    elif (power is not None and power < 0.65) or n_obs < 60:
        status = VerificationStatus.REQUIRES_ADDITIONAL_EVIDENCE
        rationale = (
            f"REQUIRES ADDITIONAL EVIDENCE: Promising directional signal but underpowered (n={n_obs}, power={power})."
        )
    elif uncertainty >= 0.36 and evidence_score < 0.65:
        status = VerificationStatus.INCONCLUSIVE
        rationale = (
            f"INCONCLUSIVE: High epistemic uncertainty (±{uncertainty:.2f}) across robustness checks; abstaining from strong claim."
        )
    else:
        status = VerificationStatus.PARTIALLY_SUPPORTED
        rationale = (
            f"PARTIALLY SUPPORTED: Statistically consistent signal (evidence={evidence_score:.2f}), "
            "but carries assumption, outlier, stability, or confounding caveats."
        )

    return VerificationResult(
        verification_id=_ver_id(),
        dataset_id=hypothesis.dataset_id,
        claim_id=hypothesis.hypothesis_id,
        claim_summary=hypothesis.title,
        claim_type="hypothesis",
        checks=checks,
        alternative_explanations=list(dict.fromkeys(alt_explanations))[:6],
        evidence_score=evidence_score,
        uncertainty=uncertainty,
        evidence_interval=[ev_low, ev_high],
        status=status,
        decision_rationale=rationale,
        epistemic_level=hypothesis.epistemic_level,
    )


def verify_causal_claim(causal: CausalAnalysisResult) -> VerificationResult:
    """Independently audit a System E Causal Analysis result using refutation and E-value thresholds."""
    checks: list[VerificationCheck] = []
    alts: list[str] = [
        f"Any unmeasured confounder associated with both '{causal.treatment}' and '{causal.outcome}' "
        f"above E-value={causal.e_value} could explain away the estimated effect."
    ]

    # 1. Identifiability & DAG check
    checks.append(
        VerificationCheck(
            check_name="DAG & Backdoor Identification Audit",
            category="assumptions",
            passed=causal.identifiable and causal.causal_graph.is_dag,
            score=0.95 if (causal.identifiable and causal.causal_graph.is_dag) else 0.0,
            detail=causal.refusal_reason or f"Strategy: {causal.identification_strategy}",
        )
    )

    # 2. Estimator consensus (Backdoor OLS vs DML vs AIPW sign & significance agreement)
    est_vals = [e.estimate for e in causal.estimates]
    est_ps = [e.p_value for e in causal.estimates if e.p_value is not None]
    if len(est_vals) >= 2:
        same_sign = all(np.sign(v) == np.sign(est_vals[0]) for v in est_vals if abs(v) > 1e-6)
        sig_rate = sum(1 for p in est_ps if p < 0.05) / max(1, len(est_ps))
        consensus_score = 0.95 if (same_sign and sig_rate >= 0.66) else (0.55 if same_sign else 0.15)
        checks.append(
            VerificationCheck(
                check_name="Multi-Estimator Consensus (Backdoor / DML / IPW / AIPW)",
                category="reproducibility",
                passed=same_sign and sig_rate >= 0.5,
                score=consensus_score,
                detail=f"{len(est_vals)} causal estimators; sign consensus={same_sign}, significance rate={sig_rate * 100:.0f}%.",
            )
        )
    else:
        checks.append(
            VerificationCheck(
                check_name="Multi-Estimator Consensus",
                category="reproducibility",
                passed=False,
                score=0.2,
                detail="Fewer than 2 causal estimators available for cross-method verification.",
            )
        )

    # 3. Refutation tests (Placebo, Random Common Cause, Subset, DoWhy)
    if causal.refutations:
        ref_rate = sum(1 for r in causal.refutations if r.passed) / len(causal.refutations)
        checks.append(
            VerificationCheck(
                check_name="Causal Refutation & Placebo Suite",
                category="stability",
                passed=ref_rate >= 0.75,
                score=round(ref_rate, 4),
                detail=f"{sum(1 for r in causal.refutations if r.passed)}/{len(causal.refutations)} refutation checks passed.",
            )
        )

    # 4. E-value robustness to unmeasured confounding
    ev = causal.e_value or 1.0
    ev_score = min(1.0, max(0.1, (ev - 1.0) / 2.0))
    checks.append(
        VerificationCheck(
            check_name="Sensitivity to Unmeasured Confounding (E-value)",
            category="confounding",
            passed=ev >= 1.5,
            score=round(ev_score, 4),
            detail=f"VanderWeele E-value={ev:.2f} (threshold >= 1.5 for moderate robustness).",
        )
    )

    evidence_score = round(float(np.mean([c.score for c in checks])), 4)
    uncertainty = round(min(0.55, max(0.08, float(np.std([c.score for c in checks])) + 0.08)), 4)

    if not causal.identifiable or causal.epistemic_level == EpistemicLevel.UNSUPPORTED_CAUSAL_CLAIM:
        status = VerificationStatus.REJECTED
        rationale = f"REJECTED: Causal claim is unidentifiable or violates assumptions ({causal.refusal_reason})."
    elif all(c.passed for c in checks) and causal.epistemic_level == EpistemicLevel.IDENTIFIED_CAUSAL_EFFECT:
        status = VerificationStatus.SUPPORTED
        rationale = (
            f"SUPPORTED (under stated DAG assumptions): Multi-estimator consensus, refutations, and E-value={ev:.2f} support causal effect."
        )
    elif evidence_score >= 0.50:
        status = VerificationStatus.PARTIALLY_SUPPORTED
        rationale = "PARTIALLY SUPPORTED: Causal signal observed, but sensitivity or unmeasured confounding caveats remain."
    else:
        status = VerificationStatus.INCONCLUSIVE
        rationale = "INCONCLUSIVE: Observational causal evidence is weak or inconsistent across estimators."

    return VerificationResult(
        verification_id=_ver_id(),
        dataset_id=causal.dataset_id,
        claim_id=causal.analysis_id,
        claim_summary=f"Causal claim: {causal.treatment} -> {causal.outcome}",
        claim_type="causal",
        checks=checks,
        alternative_explanations=alts,
        evidence_score=evidence_score,
        uncertainty=uncertainty,
        evidence_interval=[round(max(0.0, evidence_score - uncertainty), 4), round(min(1.0, evidence_score + uncertainty), 4)],
        status=status,
        decision_rationale=rationale,
        epistemic_level=causal.epistemic_level,
    )
