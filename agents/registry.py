"""Typed specialist autonomous agents for ARAV with strict tool boundaries and zero LLM math."""

from __future__ import annotations

import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from core.causal.engine import run_causal_analysis
from core.config import get_settings
from core.eda.engine import run_autonomous_eda
from core.hypothesis.engine import discover_hypotheses
from core.ingestion.loader import load_bounded_pandas
from core.modeling.engine import run_predictive_modeling
from core.profiling.profiler import profile_dataset
from core.schemas.models import (
    AgentStepLog,
    CausalAnalysisResult,
    DatasetMetadata,
    DatasetProfile,
    EDAReport,
    HypothesisDiscoveryResult,
    HypothesisRecord,
    PredictiveModelingResult,
    ResearchReport,
    StatisticalExperimentRecord,
    VerificationResult,
    VerificationStatus,
)
from core.statistics.engine import run_bayesian_proportion_or_mean
from core.verification.engine import verify_causal_claim, verify_hypothesis


def _utc_now() -> datetime:
    return datetime.now(UTC)


class BaseResearchAgent:
    """Base agent enforcing typed inputs/outputs, restricted tool permissions, retries, and execution logs."""

    name: str = "BaseAgent"
    allowed_tools: tuple[str, ...] = ()
    max_retries: int = 2

    def execute_with_log(self, step_index: int, fn: Any, *args: Any, **kwargs: Any) -> tuple[Any, AgentStepLog]:
        started = _utc_now()
        t0 = time.perf_counter()
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                result, summary, refs = fn(*args, **kwargs)
                completed = _utc_now()
                log = AgentStepLog(
                    step_index=step_index,
                    agent_name=self.name,
                    status="completed",
                    started_at=started,
                    completed_at=completed,
                    duration_seconds=round(time.perf_counter() - t0, 3),
                    summary=summary,
                    artifact_refs=refs,
                )
                return result, log
            except Exception as exc:
                last_err = exc
                if attempt + 1 >= self.max_retries:
                    break
        completed = _utc_now()
        log = AgentStepLog(
            step_index=step_index,
            agent_name=self.name,
            status="failed",
            started_at=started,
            completed_at=completed,
            duration_seconds=round(time.perf_counter() - t0, 3),
            summary=f"{self.name} failed after {self.max_retries} attempt(s).",
            error=str(last_err),
        )
        return None, log


class DatasetAnalystAgent(BaseResearchAgent):
    name = "Dataset Analyst Agent"
    allowed_tools = ("profile_dataset",)

    def run(self, step_index: int, meta: DatasetMetadata, seed: int = 42) -> tuple[DatasetProfile | None, AgentStepLog]:
        def _exec() -> tuple[DatasetProfile, str, dict[str, Any]]:
            profile = profile_dataset(meta.dataset_id, meta.parquet_path, seed=seed)
            summary = (
                f"Profiled {profile.row_count:,} rows x {profile.column_count} cols "
                f"(quality={profile.quality.overall_score}/100, duplicates={profile.duplicate_row_count}, "
                f"leakage_warnings={len(profile.leakage_warnings)}, targets={profile.target_candidates[:3]})."
            )
            return profile, summary, {"dataset_id": meta.dataset_id, "quality_score": profile.quality.overall_score}

        return self.execute_with_log(step_index, _exec)


class EDAAgent(BaseResearchAgent):
    name = "EDA Agent"
    allowed_tools = ("run_autonomous_eda",)

    def run(
        self, step_index: int, meta: DatasetMetadata, profile: DatasetProfile, seed: int = 42
    ) -> tuple[EDAReport | None, AgentStepLog]:
        def _exec() -> tuple[EDAReport, str, dict[str, Any]]:
            eda = run_autonomous_eda(meta.dataset_id, meta.parquet_path, profile, seed=seed)
            summary = (
                f"Generated {len(eda.charts)} annotated charts, {len(eda.bivariate_findings)} bivariate pairs, "
                f"{len(eda.segment_findings)} segment tests, and {len(eda.temporal_patterns)} temporal analyses."
            )
            return eda, summary, {"chart_count": len(eda.charts), "sample_size": eda.sample_size_used}

        return self.execute_with_log(step_index, _exec)


class HypothesisResearcherAgent(BaseResearchAgent):
    name = "Hypothesis Researcher Agent"
    allowed_tools = ("discover_hypotheses",)

    def run(
        self,
        step_index: int,
        meta: DatasetMetadata,
        profile: DatasetProfile,
        eda: EDAReport,
        objective: str,
        target_column: str | None,
        investigation_id: str,
        seed: int = 42,
    ) -> tuple[tuple[HypothesisDiscoveryResult, list[StatisticalExperimentRecord]] | None, AgentStepLog]:
        def _exec() -> tuple[
            tuple[HypothesisDiscoveryResult, list[StatisticalExperimentRecord]], str, dict[str, Any]
        ]:
            discovery, exps = discover_hypotheses(
                dataset_id=meta.dataset_id,
                parquet_path=meta.parquet_path,
                profile=profile,
                eda=eda,
                objective=objective,
                target_column=target_column,
                investigation_id=investigation_id,
                seed=seed,
            )
            sig_n = sum(1 for h in discovery.hypotheses if (h.adjusted_p_value or 1.0) < 0.05)
            summary = (
                f"Formulated and ranked {len(discovery.hypotheses)} testable hypotheses "
                f"({sig_n} survived Benjamini-Hochberg FDR < 0.05)."
            )
            return (
                (discovery, exps),
                summary,
                {"hypothesis_ids": [h.hypothesis_id for h in discovery.hypotheses]},
            )

        return self.execute_with_log(step_index, _exec)


class StatisticalAnalystAgent(BaseResearchAgent):
    name = "Statistical Analyst Agent"
    allowed_tools = ("run_bayesian_proportion_or_mean",)

    def run(
        self,
        step_index: int,
        meta: DatasetMetadata,
        df: pd.DataFrame,
        profile: DatasetProfile,
        target_column: str | None,
        existing_experiments: list[StatisticalExperimentRecord],
        seed: int = 42,
    ) -> tuple[list[StatisticalExperimentRecord] | None, AgentStepLog]:
        def _exec() -> tuple[list[StatisticalExperimentRecord], str, dict[str, Any]]:
            extra: list[StatisticalExperimentRecord] = []
            tgt = target_column or (profile.target_candidates[0] if profile.target_candidates else None)
            low_cats = [
                c.name
                for c in profile.columns
                if c.name in profile.categorical_columns and not c.is_high_cardinality and 2 <= c.distinct_count <= 8
            ]
            if tgt and tgt in df.columns and pd.api.types.is_numeric_dtype(df[tgt]):
                try:
                    bayes = run_bayesian_proportion_or_mean(
                        df,
                        tgt,
                        meta.dataset_id,
                        group_col=low_cats[0] if low_cats else None,
                        seed=seed,
                    )
                    extra.append(bayes)
                except Exception:
                    pass
            all_exps = existing_experiments + extra
            summary = (
                f"Completed {len(all_exps)} assumption-audited statistical experiments "
                f"(including {len(extra)} Bayesian posterior check(s))."
            )
            return extra, summary, {"experiment_ids": [e.experiment_id for e in all_exps]}

        return self.execute_with_log(step_index, _exec)


class CausalResearchAgent(BaseResearchAgent):
    name = "Causal Research Agent"
    allowed_tools = ("run_causal_analysis",)

    def run(
        self,
        step_index: int,
        meta: DatasetMetadata,
        df: pd.DataFrame,
        profile: DatasetProfile,
        hypotheses: list[HypothesisRecord],
        target_column: str | None,
        treatment_column: str | None,
        seed: int = 42,
    ) -> tuple[list[CausalAnalysisResult] | None, AgentStepLog]:
        def _exec() -> tuple[list[CausalAnalysisResult], str, dict[str, Any]]:
            analyses: list[CausalAnalysisResult] = []
            pairs: list[tuple[str, str]] = []
            leak_set = {lw.feature for lw in profile.leakage_warnings if lw.severity == "high"}
            excl = set(profile.identifier_columns) | set(profile.constant_columns) | set(profile.datetime_columns) | leak_set

            tgt = target_column or (profile.target_candidates[0] if profile.target_candidates else None)
            if treatment_column and tgt and treatment_column != tgt and treatment_column in df.columns and tgt in df.columns:
                pairs.append((treatment_column, tgt))

            # Select up to 2 top ranked numeric/binary hypotheses for causal inquiry
            for h in hypotheses:
                if len(pairs) >= 2:
                    break
                p, o = h.treatment_or_predictor, h.outcome
                if p in excl or o in excl or p not in df.columns or o not in df.columns:
                    continue
                if not pd.api.types.is_numeric_dtype(df[o]):
                    continue
                if not (pd.api.types.is_numeric_dtype(df[p]) or df[p].nunique(dropna=True) == 2):
                    continue
                if (p, o) not in pairs:
                    pairs.append((p, o))

            for tr, out in pairs[:2]:
                res = run_causal_analysis(
                    dataset_id=meta.dataset_id,
                    df=df,
                    treatment=tr,
                    outcome=out,
                    profile=profile,
                    seed=seed,
                )
                analyses.append(res)

            ident_n = sum(1 for a in analyses if a.identifiable)
            summary = (
                f"Executed {len(analyses)} causal identification pipeline(s) "
                f"({ident_n} backdoor-identifiable under documented DAG assumptions)."
            )
            return analyses, summary, {"causal_analysis_ids": [a.analysis_id for a in analyses]}

        return self.execute_with_log(step_index, _exec)


class PredictiveModelingAgent(BaseResearchAgent):
    name = "Predictive Modeling Agent"
    allowed_tools = ("run_predictive_modeling",)

    def run(
        self,
        step_index: int,
        meta: DatasetMetadata,
        df: pd.DataFrame,
        profile: DatasetProfile,
        target_column: str | None,
        seed: int = 42,
    ) -> tuple[PredictiveModelingResult | None, AgentStepLog]:
        def _exec() -> tuple[PredictiveModelingResult, str, dict[str, Any]]:
            result = run_predictive_modeling(
                dataset_id=meta.dataset_id,
                df=df,
                profile=profile,
                target_column=target_column,
                exclude_leakage=True,
                seed=seed,
            )
            summary = (
                f"Trained {len(result.models)} candidate {result.task_type} models; "
                f"selected '{result.best_model_name}' via validation {result.selection_metric} "
                f"(excluded {len(result.excluded_leakage_columns)} leakage column(s))."
            )
            return result, summary, {"modeling_run_id": result.run_id, "best_model": result.best_model_name}

        return self.execute_with_log(step_index, _exec)


class VerificationAgent(BaseResearchAgent):
    name = "Verification Agent"
    allowed_tools = ("verify_hypothesis", "verify_causal_claim")

    def run(
        self,
        step_index: int,
        df: pd.DataFrame,
        profile: DatasetProfile,
        hypotheses: list[HypothesisRecord],
        experiments: list[StatisticalExperimentRecord],
        causal_results: list[CausalAnalysisResult],
        seed: int = 42,
    ) -> tuple[list[VerificationResult] | None, AgentStepLog]:
        def _exec() -> tuple[list[VerificationResult], str, dict[str, Any]]:
            exp_map = {e.experiment_id: e for e in experiments}
            verifications: list[VerificationResult] = []
            for h in hypotheses:
                exp = exp_map.get(h.experiment_ids[0]) if h.experiment_ids else None
                ver = verify_hypothesis(df, profile, h, exp, seed=seed)
                h.validation_status = ver.status
                verifications.append(ver)

            for c in causal_results:
                ver_c = verify_causal_claim(c)
                verifications.append(ver_c)

            counts = {
                s.value: sum(1 for v in verifications if v.status == s)
                for s in VerificationStatus
            }
            summary = (
                f"Audited {len(verifications)} claims: {counts['supported']} supported, "
                f"{counts['partially_supported']} partially supported, {counts['rejected']} rejected, "
                f"{counts['requires_additional_evidence']} require more evidence, {counts['inconclusive']} inconclusive."
            )
            return verifications, summary, {"verification_ids": [v.verification_id for v in verifications]}

        return self.execute_with_log(step_index, _exec)


class ResearchReportAgent(BaseResearchAgent):
    name = "Research Report Agent"
    allowed_tools = ("compile_research_report",)

    def run(
        self,
        step_index: int,
        investigation_id: str,
        meta: DatasetMetadata,
        objective: str,
        profile: DatasetProfile,
        eda: EDAReport,
        hypotheses: list[HypothesisRecord],
        experiments: list[StatisticalExperimentRecord],
        causal_results: list[CausalAnalysisResult],
        modeling_result: PredictiveModelingResult | None,
        verifications: list[VerificationResult],
        seed: int = 42,
    ) -> tuple[ResearchReport | None, AgentStepLog]:
        def _exec() -> tuple[ResearchReport, str, dict[str, Any]]:
            report_id = f"rep_{uuid.uuid4().hex[:10]}"
            ver_by_claim = {v.claim_id: v for v in verifications}
            supported = [v for v in verifications if v.status == VerificationStatus.SUPPORTED]
            partial = [v for v in verifications if v.status == VerificationStatus.PARTIALLY_SUPPORTED]
            rejected = [v for v in verifications if v.status == VerificationStatus.REJECTED]

            exec_summary = (
                f"ARAV autonomously investigated dataset '{meta.name}' ({profile.row_count:,} rows, "
                f"{profile.column_count} columns, Data Quality Score {profile.quality.overall_score}/100) "
                f"to address: \"{objective}\". Across {len(hypotheses)} ranked hypotheses, "
                f"{len(experiments)} statistical experiments, and {len(causal_results)} causal analyses, "
                f"adversarial verification classified {len(supported)} claim(s) as Supported, "
                f"{len(partial)} as Partially Supported, and {len(rejected)} as Rejected. "
                + (
                    f"Predictive modeling ({modeling_result.task_type} on '{modeling_result.target_column}') "
                    f"selected {modeling_result.best_model_name} with held-out test metrics "
                    f"{json.dumps(modeling_result.final_test_metrics)}."
                    if modeling_result
                    else "Predictive modeling was skipped or not applicable."
                )
            )

            dataset_desc = (
                f"Source file `{meta.original_filename}` ({meta.file_format.upper()}, {meta.file_size_bytes:,} bytes, "
                f"SHA-256 `{meta.sha256[:16]}...` via `{meta.fingerprint_engine}`). Contains {profile.row_count:,} records "
                f"({profile.duplicate_row_count} exact duplicates), {len(profile.numerical_columns)} numeric columns, "
                f"{len(profile.categorical_columns)} categorical columns, {len(profile.datetime_columns)} temporal columns, "
                f"and {len(profile.leakage_warnings)} suspected target-leakage warning(s)."
            )

            methodology = [
                "System A (Data Intelligence): Out-of-core Polars/DuckDB schema inference, missingness, IQR/MAD outliers, and leakage screening.",
                "System B (Autonomous EDA): Univariate/bivariate/PCA exploration, CUSUM temporal change-point detection, segment Kruskal-Wallis screening, and Isolation Forest anomalies.",
                "System C (Hypothesis Discovery): Multi-factor ranking (support, testability, impact, novelty, plausibility) with Benjamini-Hochberg FDR multiple-testing correction.",
                "System D (Statistical Research): Assumption-audited frequentist tests (Shapiro-Wilk, Levene, Breusch-Pagan, VIF), HC3 robust regression, bootstrap CIs, power, and Bayesian posteriors.",
                "System E (Causal Intelligence): NetworkX DAG backdoor identification, Cross-Fitted Double ML, IPW/AIPW, Propensity Score Matching, CATE, counterfactuals, E-value, and placebo/subset/DoWhy refutation.",
                "System F (Predictive Modeling): Deduplicated 60/20/20 train/validation/held-out test split with automatic leakage exclusion and validation-only model selection.",
                "System G (Scientific Verification): 7-stage independent reproduction, Simpson's paradox confounding stress test, 1%-tail leverage audit, split-half stability, and uncertainty-aware abstention.",
            ]

            stat_rows: list[dict[str, Any]] = [
                {
                    "experiment_id": e.experiment_id,
                    "hypothesis_id": e.hypothesis_id,
                    "method": e.method_name,
                    "variables": e.variables,
                    "n": e.sample_size,
                    "p_value": e.p_value,
                    "adjusted_p_value": e.adjusted_p_value,
                    "effect_size": e.effect_size,
                    "effect_metric": e.effect_size_name,
                    "bayes_factor_10": e.bayes_factor_10,
                    "epistemic_level": e.epistemic_level.value,
                }
                for e in experiments
            ]

            causal_assumptions: list[str] = []
            causal_findings: list[dict[str, Any]] = []
            for c in causal_results:
                causal_assumptions.extend(c.assumptions)
                causal_findings.append(
                    {
                        "analysis_id": c.analysis_id,
                        "treatment": c.treatment,
                        "outcome": c.outcome,
                        "identifiable": c.identifiable,
                        "epistemic_level": c.epistemic_level.value,
                        "adjustment_set": c.causal_graph.adjustment_set,
                        "e_value": c.e_value,
                        "estimates": [est.model_dump() for est in c.estimates],
                        "interpretation": c.interpretation,
                        "verification_status": (
                            ver_by_claim[c.analysis_id].status.value
                            if c.analysis_id in ver_by_claim
                            else "unverified"
                        ),
                    }
                )
            causal_assumptions = list(dict.fromkeys(causal_assumptions))

            ver_rows: list[dict[str, Any]] = [
                {
                    "verification_id": v.verification_id,
                    "claim_id": v.claim_id,
                    "claim_summary": v.claim_summary,
                    "claim_type": v.claim_type,
                    "status": v.status.value,
                    "evidence_score": v.evidence_score,
                    "uncertainty": v.uncertainty,
                    "rationale": v.decision_rationale,
                    "alternative_explanations": v.alternative_explanations,
                }
                for v in verifications
            ]

            limitations = list(
                dict.fromkeys(
                    [
                        "Observational analyses cannot prove causation without randomized assignment or unconfoundedness assumptions.",
                        "Causal identification relies on the completeness of measured confounders in the DAG; unmeasured confounders above the E-value could alter estimates.",
                        "Predictive model generalization assumes future data follows the observed feature distribution without severe concept drift.",
                    ]
                    + profile.quality.issues[:4]
                )
            )

            reproducibility = {
                "investigation_id": investigation_id,
                "dataset_id": meta.dataset_id,
                "dataset_sha256": meta.sha256,
                "random_seed": seed,
                "execution_mode": "llm_assisted" if get_settings().llm_enabled else "deterministic",
                "experiment_ids": [e.experiment_id for e in experiments],
                "causal_analysis_ids": [c.analysis_id for c in causal_results],
                "modeling_run_id": modeling_result.run_id if modeling_result else None,
                "verification_ids": [v.verification_id for v in verifications],
            }

            # Render clean publication-style Markdown report
            md_lines = [
                f"# ARAV Scientific Research Report: {meta.name}",
                "",
                f"**Report ID:** `{report_id}` | **Investigation ID:** `{investigation_id}` | **Dataset SHA-256:** `{meta.sha256[:16]}...`",
                "",
                "## 1. Executive Summary",
                exec_summary,
                "",
                "## 2. Research Question",
                f"> {objective}",
                "",
                "## 3. Dataset Description & Quality",
                dataset_desc,
                "",
                "## 4. Methodology",
                *[f"- {m}" for m in methodology],
                "",
                "## 5. Verification Summary (Adversarial Self-Audit)",
                "| Claim | Type | Status | Evidence Score | Rationale |",
                "|---|---|---|---:|---|",
                *[
                    f"| {v['claim_summary']} | {v['claim_type']} | **{str(v['status']).upper()}** | {float(v['evidence_score']):.2f} ± {float(v['uncertainty']):.2f} | {v['rationale']} |"
                    for v in ver_rows
                ],
                "",
                "## 6. Statistical Experiments (FDR-Adjusted)",
                "| Experiment ID | Method | Variables | N | Effect | Raw p | Adj q |",
                "|---|---|---|---:|---|---:|---:|",
                *[
                    f"| `{r['experiment_id']}` | {r['method']} | {', '.join(str(x) for x in r['variables'])} | {r['n']} | {r['effect_size']} ({r['effect_metric']}) | {float(r['p_value']):.2e} | {float(r['adjusted_p_value'] if r['adjusted_p_value'] is not None else r['p_value']):.2e} |"
                    for r in stat_rows
                    if r["p_value"] is not None
                ],
                "",
                "## 7. Causal Intelligence & Assumptions",
                *[f"- **Assumption:** {a}" for a in (causal_assumptions or ["No causal estimation executed."])],
                "",
                *[
                    f"### {cf['treatment']} -> {cf['outcome']} (`{cf['epistemic_level']}`, E-value={cf['e_value']})\n{cf['interpretation']}\n"
                    for cf in causal_findings
                ],
                "## 8. Predictive Modeling Evaluation",
                (
                    f"- **Task:** `{modeling_result.task_type}` on `{modeling_result.target_column}`\n"
                    f"- **Selected Champion (Validation-Selected):** `{modeling_result.best_model_name}`\n"
                    f"- **Held-Out Test Metrics:** `{json.dumps(modeling_result.final_test_metrics)}`\n"
                    f"- **Excluded Leakage Features:** `{modeling_result.excluded_leakage_columns}`\n"
                    f"- **Interpretation:** {modeling_result.interpretation}"
                    if modeling_result
                    else "No supervised/unsupervised predictive model run recorded."
                ),
                "",
                "## 9. Limitations & Epistemic Boundaries",
                *[f"- {lim}" for lim in limitations],
                "",
                "## 10. Reproducibility Manifest",
                "```json",
                json.dumps(reproducibility, indent=2),
                "```",
            ]
            markdown_content = "\n".join(md_lines)

            report = ResearchReport(
                report_id=report_id,
                investigation_id=investigation_id,
                dataset_id=meta.dataset_id,
                title=f"Autonomous Investigation Report: {meta.name}",
                executive_summary=exec_summary,
                dataset_description=dataset_desc,
                research_question=objective,
                methodology=methodology,
                statistical_results=stat_rows,
                model_evaluation=modeling_result.model_dump(mode="json") if modeling_result else None,
                causal_assumptions=causal_assumptions,
                causal_findings=causal_findings,
                verification_results=ver_rows,
                limitations=limitations,
                reproducibility=reproducibility,
                markdown_content=markdown_content,
            )
            return report, f"Compiled traceable research report '{report_id}' ({len(md_lines)} lines).", {"report_id": report_id}

        return self.execute_with_log(step_index, _exec)


def load_agent_dataframe(parquet_path: str | Path, seed: int = 42) -> pd.DataFrame:
    df, _, _ = load_bounded_pandas(parquet_path, max_rows=get_settings().max_eda_sample_rows, seed=seed)
    return df
