"""System C: Hypothesis Discovery Engine — automated hypothesis generation, multi-criteria ranking, and FDR control."""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.ingestion.loader import load_bounded_pandas
from core.schemas.models import (
    DatasetProfile,
    EDAReport,
    EpistemicLevel,
    HypothesisDiscoveryResult,
    HypothesisRankingBreakdown,
    HypothesisRecord,
    StatisticalExperimentRecord,
    VerificationStatus,
)
from core.statistics.engine import (
    apply_multiple_testing_correction,
    auto_test_relationship,
    compare_two_groups,
)


def _hyp_id() -> str:
    return f"hyp_{uuid.uuid4().hex[:10]}"


def _tokenize_objective(objective: str) -> set[str]:
    return {t for t in re.findall(r"[a-zA-Z0-9_]+", objective.lower()) if len(t) >= 3}


def _objective_relevance(cols: list[str], obj_tokens: set[str]) -> float:
    if not obj_tokens:
        return 0.5
    hits = 0
    for c in cols:
        parts = set(re.findall(r"[a-zA-Z0-9]+", c.lower()))
        if parts & obj_tokens:
            hits += 1
    return min(1.0, 0.4 + 0.35 * hits)


def _rank_hypothesis(
    df: pd.DataFrame,
    variables: list[str],
    exp: StatisticalExperimentRecord,
    seen_pairs: set[frozenset[str]],
    obj_tokens: set[str],
) -> HypothesisRankingBreakdown:
    """Multi-factor scientific ranking (explicitly avoiding p-value-only optimization)."""
    # 1. Data support: non-missing coverage and sample adequacy
    valid_n = exp.sample_size
    coverage = valid_n / max(1, len(df))
    size_factor = min(1.0, np.log10(max(10, valid_n)) / 3.0)
    data_support = round(0.5 * coverage + 0.5 * size_factor, 4)

    # 2. Testability: assumptions met + statistical power
    if exp.assumptions:
        assump_ratio = sum(1 for a in exp.assumptions if a.passed) / len(exp.assumptions)
    else:
        assump_ratio = 0.75
    power_score = exp.statistical_power if exp.statistical_power is not None else 0.7
    testability = round(0.55 * assump_ratio + 0.45 * power_score, 4)

    # 3. Potential impact: normalized standardized effect size + objective relevance
    raw_eff = abs(exp.effect_size) if exp.effect_size is not None else 0.0
    if exp.effect_size_name and "Odds Ratio" in exp.effect_size_name:
        eff_norm = min(1.0, abs(np.log(max(raw_eff, 1e-4))) / 1.5)
    elif exp.effect_size_name and "Cohen" in exp.effect_size_name:
        eff_norm = min(1.0, raw_eff / 1.0)
    else:
        eff_norm = min(1.0, raw_eff / 0.6)
    rel = _objective_relevance(variables, obj_tokens)
    potential_impact = round(0.65 * eff_norm + 0.35 * rel, 4)

    # 4. Novelty: penalize already-covered variable pairs
    pair_key = frozenset(variables[:2])
    novelty = 0.95 if pair_key not in seen_pairs else 0.55
    if len(variables) >= 3:  # Moderation / multi-variable hypotheses carry higher structural novelty
        novelty = min(1.0, novelty + 0.08)
    novelty = round(novelty, 4)

    # 5. Statistical plausibility: bounded effect (not suspiciously 1.0 leakage) + BF_10 consistency
    plaus = 0.75
    if exp.effect_size_name and ("Pearson" in exp.effect_size_name or "Spearman" in exp.effect_size_name):
        if raw_eff > 0.96:
            plaus = 0.25  # suspiciously deterministic
        elif 0.12 <= raw_eff <= 0.85:
            plaus = 0.90
    if exp.bayes_factor_10 is not None:
        if exp.bayes_factor_10 >= 10.0:
            plaus = min(1.0, plaus + 0.1)
        elif exp.bayes_factor_10 < 1.0:
            plaus = max(0.2, plaus - 0.25)
    statistical_plausibility = round(plaus, 4)

    composite = round(
        0.22 * data_support
        + 0.20 * testability
        + 0.28 * potential_impact
        + 0.15 * novelty
        + 0.15 * statistical_plausibility,
        4,
    )
    return HypothesisRankingBreakdown(
        data_support=data_support,
        testability=testability,
        potential_impact=potential_impact,
        novelty=novelty,
        statistical_plausibility=statistical_plausibility,
        composite_score=composite,
    )


def discover_hypotheses(
    dataset_id: str,
    parquet_path: str | Path,
    profile: DatasetProfile,
    eda: EDAReport,
    objective: str = "Investigate dataset for statistically meaningful patterns and drivers.",
    target_column: str | None = None,
    investigation_id: str | None = None,
    max_hypotheses: int = 10,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[HypothesisDiscoveryResult, list[StatisticalExperimentRecord]]:
    """Generate, statistically test, FDR-correct, and rank research hypotheses."""
    df, _, _ = load_bounded_pandas(parquet_path, max_rows=25_000, seed=seed)
    obj_tokens = _tokenize_objective(objective)

    leak_cols = {lw.feature for lw in profile.leakage_warnings if lw.severity == "high"}
    excluded = set(profile.identifier_columns) | set(profile.constant_columns) | leak_cols

    primary_target = target_column
    if not primary_target or primary_target not in df.columns:
        valid_targets = [c for c in profile.target_candidates if c not in excluded]
        primary_target = valid_targets[0] if valid_targets else (
            profile.numerical_columns[0] if profile.numerical_columns else None
        )

    candidates: list[dict[str, Any]] = []
    seen_specs: set[tuple[str, str, str, str | None]] = set()

    def _add_candidate(
        h_type: str,
        pred: str,
        out: str,
        mod: str | None,
        title: str,
        desc: str,
        rationale: str,
        assumptions: list[str],
        methodology: str,
    ) -> None:
        key = (h_type, pred, out, mod)
        if key in seen_specs or pred == out or pred in excluded or out in excluded:
            return
        if pred not in df.columns or out not in df.columns:
            return
        if mod is not None and (mod not in df.columns or mod in {pred, out} or mod in excluded):
            return
        seen_specs.add(key)
        candidates.append(
            {
                "type": h_type,
                "predictor": pred,
                "outcome": out,
                "moderator": mod,
                "title": title,
                "description": desc,
                "rationale": rationale,
                "assumptions": assumptions,
                "methodology": methodology,
            }
        )

    # 1. Target-focused numeric & categorical predictors
    if primary_target:
        for pair in profile.top_correlations:
            if primary_target in {pair.column_a, pair.column_b}:
                other = pair.column_b if pair.column_a == primary_target else pair.column_a
                mag = max(abs(pair.pearson_r or 0.0), abs(pair.spearman_rho or 0.0))
                if mag < 0.08:
                    continue
                direction = "positively" if (pair.pearson_r or 0.0) >= 0 else "negatively"
                _add_candidate(
                    "association",
                    other,
                    primary_target,
                    None,
                    f"{other} is {direction} associated with {primary_target}",
                    f"Variation in '{other}' is {direction} associated with '{primary_target}' in observational records.",
                    f"EDA screening detected bivariate association (r={pair.pearson_r}, rho={pair.spearman_rho}) linked to target '{primary_target}'.",
                    [
                        "Observations are independently sampled without severe selection bias.",
                        "No unmeasured common cause fully explains the bivariate association.",
                    ],
                    "Assumption-checked correlation or generalized linear regression with bootstrap confidence intervals and FDR adjustment.",
                )

    # 2. General strong bivariate associations from EDA
    for bf in eda.bivariate_findings[:5]:
        ca, cb = bf["column_a"], bf["column_b"]
        # Orient so target-like column is outcome
        out, pred = (ca, cb) if ca in profile.target_candidates else (cb, ca)
        direction = "positively" if bf["pearson_r"] >= 0 else "negatively"
        _add_candidate(
            "association",
            pred,
            out,
            None,
            f"Higher {pred} is {direction} associated with {out}",
            f"Across observed records, '{pred}' exhibits a {direction} association with '{out}'.",
            f"Exploratory correlation analysis observed Pearson r={bf['pearson_r']:.3f}, Spearman rho={bf['spearman_rho']:.3f}.",
            [
                "Monotonic or linear functional relationship within observed support.",
                "Absence of severe target leakage or duplicate-row inflation.",
            ],
            "Assumption-audited correlation test (Pearson/Spearman) plus robustness verification.",
        )

    # 3. Segment-level group difference hypotheses
    for sf in eda.segment_findings[:4]:
        if sf.p_value < 0.15:
            _add_candidate(
                "group_difference",
                sf.segment_column,
                sf.metric_column,
                None,
                f"{sf.metric_column} differs across {sf.segment_column} segments",
                f"Mean/median '{sf.metric_column}' varies meaningfully across categories of '{sf.segment_column}'.",
                f"Segment screening found Kruskal-Wallis H={sf.statistic:.2f} (epsilon^2={sf.effect_size:.3f}).",
                [
                    "Subgroups contain adequate sample sizes for reliable location estimation.",
                    "Differences are evaluated as descriptive segment heterogeneity unless confounded covariates are controlled.",
                ],
                "Assumption-audited two-group/multi-group hypothesis test (t-test/Welch/ANOVA/Kruskal-Wallis).",
            )

    # 4. Moderation / heterogeneous interaction hypotheses
    low_card_cats = [
        c.name
        for c in profile.columns
        if c.name in profile.categorical_columns
        and not c.is_high_cardinality
        and not c.is_constant
        and c.name not in excluded
        and 2 <= c.distinct_count <= 6
    ]
    if primary_target and low_card_cats:
        num_preds = [
            c
            for c in profile.numerical_columns
            if c not in excluded and c != primary_target
        ]
        # Prefer predictors with non-trivial variance & objective relevance
        num_preds.sort(key=lambda c: _objective_relevance([c], obj_tokens), reverse=True)
        for pred in num_preds[:2]:
            mod = low_card_cats[0]
            _add_candidate(
                "moderation",
                pred,
                primary_target,
                mod,
                f"Relationship between {pred} and {primary_target} varies across {mod}",
                f"The association between '{pred}' and '{primary_target}' is moderated by '{mod}' segment membership.",
                f"Testing whether heterogeneous behavior across '{mod}' alters the slope of '{pred}' on '{primary_target}'.",
                [
                    "Sufficient observations exist in each moderator stratum.",
                    "Interaction term captures linear/log-odds slope heterogeneity.",
                ],
                "Regression model with interaction term (predictor x moderator) and heteroscedasticity-robust inference.",
            )

    # 5. Temporal regime-shift hypotheses
    temporal_candidates: list[dict[str, Any]] = []
    for tp in eda.temporal_patterns:
        if tp.change_points and tp.metric_column not in excluded:
            cp = tp.change_points[0]
            temporal_candidates.append(
                {
                    "time_col": tp.time_column,
                    "metric_col": tp.metric_column,
                    "period": cp["period"],
                    "shift_delta": cp["shift_delta"],
                }
            )

    # Execute statistical tests for each candidate hypothesis
    tested_items: list[tuple[dict[str, Any], StatisticalExperimentRecord]] = []
    experiments: list[StatisticalExperimentRecord] = []

    for cand in candidates[:max_hypotheses]:
        try:
            exp = auto_test_relationship(
                df=df,
                predictor=cand["predictor"],
                outcome=cand["outcome"],
                dataset_id=dataset_id,
                moderator=cand["moderator"],
                seed=seed,
            )
            tested_items.append((cand, exp))
            experiments.append(exp)
        except Exception:
            continue

    # Test temporal regime shift hypotheses via pre/post Welch/Mann-Whitney comparison
    for tc in temporal_candidates[:2]:
        try:
            ts = pd.to_datetime(df[tc["time_col"]], errors="coerce")
            cutoff = pd.Timestamp(tc["period"])
            tmp_df = pd.DataFrame(
                {
                    "regime": np.where(ts >= cutoff, "post_shift", "pre_shift"),
                    tc["metric_col"]: pd.to_numeric(df[tc["metric_col"]], errors="coerce"),
                }
            ).dropna()
            exp = compare_two_groups(tmp_df, "regime", tc["metric_col"], dataset_id, seed=seed)
            cand = {
                "type": "temporal_shift",
                "predictor": tc["time_col"],
                "outcome": tc["metric_col"],
                "moderator": None,
                "title": f"Structural shift in {tc['metric_col']} after {tc['period']}",
                "description": (
                    f"Average '{tc['metric_col']}' shifted substantially after {tc['period']} "
                    f"(estimated delta={tc['shift_delta']:+.2f})."
                ),
                "rationale": f"CUSUM temporal change-point detection flagged a break in '{tc['metric_col']}' at {tc['period']}.",
                "assumptions": [
                    "Timestamp ordering accurately reflects event time.",
                    "Post-shift change is not merely an artifact of reporting gaps or seasonal cycles.",
                ],
                "methodology": "Pre- vs. post-change-point two-sample comparison with bootstrap CI.",
            }
            tested_items.append((cand, exp))
            experiments.append(exp)
        except Exception:
            continue

    # Apply Benjamini-Hochberg FDR accounting for the full EDA screening pool (post-selection multiplicity control)
    raw_pvals = [
        exp.p_value if (exp.p_value is not None and np.isfinite(exp.p_value)) else 1.0
        for _, exp in tested_items
    ]
    n_active_cols = len(
        [
            c
            for c in profile.numerical_columns + profile.categorical_columns
            if c not in excluded
        ]
    )
    total_screened_tests = max(
        len(raw_pvals),
        len(profile.top_correlations),
        (n_active_cols * max(0, n_active_cols - 1)) // 2,
    )
    if raw_pvals:
        # Exact BH step-up adjustment over the full screened family size M = total_screened_tests
        m_total = float(total_screened_tests)
        order = np.argsort(raw_pvals)
        sorted_p = np.asarray(raw_pvals, dtype=float)[order]
        bh_vals = np.empty(len(sorted_p), dtype=float)
        running_min = 1.0
        for rank_idx in range(len(sorted_p) - 1, -1, -1):
            rank = float(rank_idx + 1)
            val = min(1.0, (m_total / rank) * float(sorted_p[rank_idx]))
            running_min = min(running_min, val)
            bh_vals[rank_idx] = running_min
        adj_pvals_arr = np.empty(len(sorted_p), dtype=float)
        adj_pvals_arr[order] = bh_vals
        adj_pvals = [float(p) for p in adj_pvals_arr]
        rejected_flags = [bool(p < alpha) for p in adj_pvals]
    else:
        rejected_flags, adj_pvals = apply_multiple_testing_correction(
            raw_pvals, method="fdr_bh", alpha=alpha
        )

    seen_pairs: set[frozenset[str]] = set()
    hypotheses: list[HypothesisRecord] = []

    for (cand, exp), is_sig, adj_p in zip(tested_items, rejected_flags, adj_pvals, strict=True):
        hid = _hyp_id()
        exp.hypothesis_id = hid
        exp.adjusted_p_value = round(float(adj_p), 8)

        variables = [v for v in [cand["predictor"], cand["outcome"], cand["moderator"]] if v]
        ranking = _rank_hypothesis(df, variables, exp, seen_pairs, obj_tokens)
        seen_pairs.add(frozenset(variables[:2]))

        supporting: list[str] = []
        contradictory: list[str] = []

        if is_sig:
            supporting.append(
                f"{exp.method_name}: raw p={exp.p_value:.3e}, BH-adjusted q={adj_p:.3e} (< {alpha}), "
                f"{exp.effect_size_name}={exp.effect_size}."
            )
        else:
            contradictory.append(
                f"Did not survive Benjamini-Hochberg FDR control at alpha={alpha} "
                f"(raw p={exp.p_value:.3e}, adjusted q={adj_p:.3e})."
            )

        if exp.bayes_factor_10 is not None:
            if exp.bayes_factor_10 >= 10.0:
                supporting.append(f"Strong Bayesian evidence (BIC BF_10={exp.bayes_factor_10:.2f}).")
            elif exp.bayes_factor_10 < 1.0:
                contradictory.append(
                    f"Bayesian BIC approximation favors null hypothesis (BF_10={exp.bayes_factor_10:.3f})."
                )

        failed_assumptions = [a.name for a in exp.assumptions if not a.passed]
        if failed_assumptions:
            contradictory.append(f"Statistical assumption caveats: {', '.join(failed_assumptions)}.")

        initial_status = (
            VerificationStatus.REQUIRES_ADDITIONAL_EVIDENCE
            if is_sig
            else VerificationStatus.REJECTED
        )

        hypotheses.append(
            HypothesisRecord(
                hypothesis_id=hid,
                dataset_id=dataset_id,
                investigation_id=investigation_id,
                title=cand["title"],
                description=cand["description"],
                hypothesis_type=cand["type"],
                variables=variables,
                treatment_or_predictor=cand["predictor"],
                outcome=cand["outcome"],
                moderator=cand["moderator"],
                scientific_rationale=cand["rationale"],
                required_assumptions=cand["assumptions"],
                proposed_methodology=cand["methodology"],
                supporting_evidence=supporting,
                contradictory_evidence=contradictory,
                p_value=exp.p_value,
                adjusted_p_value=round(float(adj_p), 8),
                multiple_testing_method="benjamini_hochberg",
                effect_size=exp.effect_size,
                effect_size_metric=exp.effect_size_name,
                confidence_interval=exp.confidence_interval,
                limitations=exp.limitations
                + ["Requires independent causal and adversarial verification before claiming mechanism."],
                ranking=ranking,
                epistemic_level=EpistemicLevel.OBSERVATIONAL_ASSOCIATION,
                validation_status=initial_status,
                experiment_ids=[exp.experiment_id],
            )
        )

    hypotheses.sort(key=lambda h: h.ranking.composite_score, reverse=True)
    result = HypothesisDiscoveryResult(
        dataset_id=dataset_id,
        investigation_id=investigation_id,
        objective=objective,
        multiple_testing_correction="benjamini_hochberg",
        alpha=alpha,
        hypotheses=hypotheses,
    )
    return result, experiments
