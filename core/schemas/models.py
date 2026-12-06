"""Shared Pydantic v2 domain models for ARAV across all 7 engines, agents, and API."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(UTC)


# ---------------------------------------------------------------------------
# Epistemological & Verification Enums
# ---------------------------------------------------------------------------


class EpistemicLevel(StrEnum):
    OBSERVATIONAL_ASSOCIATION = "observational_association"
    PREDICTIVE_RELATIONSHIP = "predictive_relationship"
    IDENTIFIED_CAUSAL_EFFECT = "identified_causal_effect"
    EXPERIMENTAL_EVIDENCE = "experimental_evidence"
    UNSUPPORTED_CAUSAL_CLAIM = "unsupported_causal_claim"


class VerificationStatus(StrEnum):
    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    REJECTED = "rejected"
    REQUIRES_ADDITIONAL_EVIDENCE = "requires_additional_evidence"
    INCONCLUSIVE = "inconclusive"


class ColumnSemanticType(StrEnum):
    NUMERICAL_CONTINUOUS = "numerical_continuous"
    NUMERICAL_DISCRETE = "numerical_discrete"
    CATEGORICAL_LOW_CARD = "categorical_low_card"
    CATEGORICAL_HIGH_CARD = "categorical_high_card"
    DATETIME = "datetime"
    BOOLEAN = "boolean"
    IDENTIFIER = "identifier"
    CONSTANT = "constant"
    TEXT = "text"


# ---------------------------------------------------------------------------
# System A: Data Intelligence Schemas
# ---------------------------------------------------------------------------


class DatasetMetadata(BaseModel):
    dataset_id: str
    name: str
    original_filename: str
    file_format: str
    file_size_bytes: int
    sha256: str
    fingerprint_engine: str = "python_hashlib"
    parquet_path: str
    row_count: int
    column_count: int
    created_at: datetime = Field(default_factory=utc_now)
    description: str | None = None


class ColumnProfile(BaseModel):
    name: str
    raw_dtype: str
    semantic_type: ColumnSemanticType
    non_null_count: int
    null_count: int
    null_ratio: float
    distinct_count: int
    cardinality_ratio: float
    is_constant: bool = False
    is_identifier_candidate: bool = False
    is_high_cardinality: bool = False
    is_target_candidate: bool = False
    target_candidate_score: float = 0.0
    # Numeric stats
    mean: float | None = None
    std: float | None = None
    min_value: float | None = None
    q25: float | None = None
    median: float | None = None
    q75: float | None = None
    max_value: float | None = None
    skewness: float | None = None
    kurtosis: float | None = None
    outlier_count_iqr: int = 0
    outlier_ratio_iqr: float = 0.0
    outlier_count_mad: int = 0
    # Categorical / sample values
    top_values: list[dict[str, Any]] = Field(default_factory=list)
    min_timestamp: str | None = None
    max_timestamp: str | None = None


class CorrelationPair(BaseModel):
    column_a: str
    column_b: str
    pearson_r: float | None = None
    spearman_rho: float | None = None
    sample_size: int = 0


class LeakageWarning(BaseModel):
    feature: str
    target: str
    severity: str  # "high" | "medium" | "low"
    reason: str
    metric_value: float | None = None


class DataQualityScore(BaseModel):
    overall_score: float  # 0 to 100
    completeness_score: float
    uniqueness_score: float
    validity_score: float
    consistency_score: float
    leakage_risk_penalty: float
    issues: list[str] = Field(default_factory=list)


class DatasetProfile(BaseModel):
    dataset_id: str
    row_count: int
    column_count: int
    duplicate_row_count: int
    duplicate_row_ratio: float
    memory_estimate_bytes: int
    profiled_at: datetime = Field(default_factory=utc_now)
    columns: list[ColumnProfile]
    numerical_columns: list[str] = Field(default_factory=list)
    categorical_columns: list[str] = Field(default_factory=list)
    datetime_columns: list[str] = Field(default_factory=list)
    identifier_columns: list[str] = Field(default_factory=list)
    constant_columns: list[str] = Field(default_factory=list)
    high_cardinality_columns: list[str] = Field(default_factory=list)
    target_candidates: list[str] = Field(default_factory=list)
    top_correlations: list[CorrelationPair] = Field(default_factory=list)
    missingness_correlations: list[dict[str, Any]] = Field(default_factory=list)
    leakage_warnings: list[LeakageWarning] = Field(default_factory=list)
    quality: DataQualityScore


# ---------------------------------------------------------------------------
# System B: Autonomous EDA Schemas
# ---------------------------------------------------------------------------


class ChartArtifact(BaseModel):
    chart_id: str
    title: str
    chart_type: str  # histogram, scatter, bar, heatmap, line, boxplot
    variables: list[str]
    echarts_option: dict[str, Any]
    what_it_shows: str
    what_it_does_not_establish: str
    epistemic_level: EpistemicLevel = EpistemicLevel.OBSERVATIONAL_ASSOCIATION


class TemporalPattern(BaseModel):
    time_column: str
    metric_column: str
    frequency: str
    trend_slope: float
    trend_p_value: float
    trend_direction: str
    change_points: list[dict[str, Any]] = Field(default_factory=list)
    period_count: int


class SegmentFinding(BaseModel):
    segment_column: str
    metric_column: str
    test_used: str
    statistic: float
    p_value: float
    effect_size: float
    group_summaries: list[dict[str, Any]] = Field(default_factory=list)
    interpretation: str


class AnomalySummary(BaseModel):
    method: str
    features_used: list[str]
    sample_size: int
    anomaly_count: int
    anomaly_ratio: float
    top_anomaly_indices: list[int] = Field(default_factory=list)
    feature_deviations: dict[str, float] = Field(default_factory=dict)


class EDAReport(BaseModel):
    dataset_id: str
    generated_at: datetime = Field(default_factory=utc_now)
    sample_size_used: int
    univariate_findings: list[dict[str, Any]] = Field(default_factory=list)
    bivariate_findings: list[dict[str, Any]] = Field(default_factory=list)
    multivariate_findings: list[dict[str, Any]] = Field(default_factory=list)
    temporal_patterns: list[TemporalPattern] = Field(default_factory=list)
    segment_findings: list[SegmentFinding] = Field(default_factory=list)
    anomaly_summary: AnomalySummary | None = None
    charts: list[ChartArtifact] = Field(default_factory=list)
    key_observations: list[str] = Field(default_factory=list)
    epistemic_caveat: str = (
        "Exploratory data analysis reveals empirical distributions and observational associations only; "
        "it does not establish causal relationships."
    )


# ---------------------------------------------------------------------------
# System C: Hypothesis Discovery Schemas
# ---------------------------------------------------------------------------


class HypothesisRankingBreakdown(BaseModel):
    data_support: float
    testability: float
    potential_impact: float
    novelty: float
    statistical_plausibility: float
    composite_score: float


class HypothesisRecord(BaseModel):
    hypothesis_id: str
    dataset_id: str
    investigation_id: str | None = None
    title: str
    description: str
    hypothesis_type: str  # association | group_difference | moderation | temporal_shift
    variables: list[str]
    treatment_or_predictor: str
    outcome: str
    moderator: str | None = None
    scientific_rationale: str
    required_assumptions: list[str] = Field(default_factory=list)
    proposed_methodology: str
    supporting_evidence: list[str] = Field(default_factory=list)
    contradictory_evidence: list[str] = Field(default_factory=list)
    p_value: float | None = None
    adjusted_p_value: float | None = None
    multiple_testing_method: str | None = None
    effect_size: float | None = None
    effect_size_metric: str | None = None
    confidence_interval: list[float] | None = None
    limitations: list[str] = Field(default_factory=list)
    ranking: HypothesisRankingBreakdown
    epistemic_level: EpistemicLevel = EpistemicLevel.OBSERVATIONAL_ASSOCIATION
    validation_status: VerificationStatus = VerificationStatus.REQUIRES_ADDITIONAL_EVIDENCE
    experiment_ids: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


class HypothesisDiscoveryResult(BaseModel):
    dataset_id: str
    investigation_id: str | None = None
    objective: str
    multiple_testing_correction: str = "benjamini_hochberg"
    alpha: float = 0.05
    hypotheses: list[HypothesisRecord] = Field(default_factory=list)
    generated_at: datetime = Field(default_factory=utc_now)


# ---------------------------------------------------------------------------
# System D: Statistical Research Schemas
# ---------------------------------------------------------------------------


class AssumptionCheck(BaseModel):
    name: str
    passed: bool
    statistic: float | None = None
    p_value: float | None = None
    detail: str


class StatisticalExperimentRecord(BaseModel):
    experiment_id: str
    dataset_id: str
    hypothesis_id: str | None = None
    method_name: str
    method_category: str  # hypothesis_test | correlation | regression | bayesian
    selection_rationale: str
    variables: list[str]
    sample_size: int
    random_seed: int = 42
    assumptions: list[AssumptionCheck] = Field(default_factory=list)
    test_statistic: float | None = None
    p_value: float | None = None
    adjusted_p_value: float | None = None
    effect_size: float | None = None
    effect_size_name: str | None = None
    confidence_interval: list[float] | None = None
    bootstrap_ci: list[float] | None = None
    statistical_power: float | None = None
    bayes_factor_10: float | None = None
    posterior_summary: dict[str, Any] | None = None
    regression_summary: dict[str, Any] | None = None
    interpretation: str
    limitations: list[str] = Field(default_factory=list)
    epistemic_level: EpistemicLevel = EpistemicLevel.OBSERVATIONAL_ASSOCIATION
    created_at: datetime = Field(default_factory=utc_now)


# ---------------------------------------------------------------------------
# System E: Causal Intelligence Schemas
# ---------------------------------------------------------------------------


class CausalGraphSpec(BaseModel):
    nodes: list[str]
    edges: list[tuple[str, str]]
    treatment: str
    outcome: str
    confounders: list[str] = Field(default_factory=list)
    mediators: list[str] = Field(default_factory=list)
    colliders: list[str] = Field(default_factory=list)
    instruments: list[str] = Field(default_factory=list)
    adjustment_set: list[str] = Field(default_factory=list)
    is_dag: bool = True
    backdoor_identifiable: bool = False


class CausalEstimate(BaseModel):
    method: str
    estimand: str  # ATE | ATT | CATE | DiD
    estimate: float
    std_error: float | None = None
    confidence_interval: list[float] | None = None
    p_value: float | None = None
    diagnostics: dict[str, Any] = Field(default_factory=dict)


class RefutationResult(BaseModel):
    refuter_name: str
    passed: bool
    original_effect: float
    refuted_effect: float
    p_value: float | None = None
    detail: str


class CausalAnalysisResult(BaseModel):
    analysis_id: str
    dataset_id: str
    research_question: str
    treatment: str
    outcome: str
    causal_graph: CausalGraphSpec
    assumptions: list[str] = Field(default_factory=list)
    identification_strategy: str
    identifiable: bool
    refusal_reason: str | None = None
    estimates: list[CausalEstimate] = Field(default_factory=list)
    heterogeneous_effects: list[dict[str, Any]] = Field(default_factory=list)
    counterfactual_summary: dict[str, Any] | None = None
    refutations: list[RefutationResult] = Field(default_factory=list)
    e_value: float | None = None
    epistemic_level: EpistemicLevel
    interpretation: str
    limitations: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


# ---------------------------------------------------------------------------
# System F: Predictive Modeling Schemas
# ---------------------------------------------------------------------------


class ModelEvaluationRecord(BaseModel):
    model_name: str
    task_type: str
    hyperparameters: dict[str, Any] = Field(default_factory=dict)
    cv_metrics: dict[str, float] = Field(default_factory=dict)
    validation_metrics: dict[str, float] = Field(default_factory=dict)
    test_metrics: dict[str, float] = Field(default_factory=dict)
    calibration_brier: float | None = None
    feature_importance: list[dict[str, Any]] = Field(default_factory=list)
    training_time_seconds: float = 0.0
    is_selected: bool = False


class PredictiveModelingResult(BaseModel):
    run_id: str
    dataset_id: str
    task_type: str  # classification | regression | clustering | anomaly_detection | forecasting
    target_column: str | None = None
    feature_columns: list[str] = Field(default_factory=list)
    selection_metric: str
    split_strategy: str
    train_size: int
    validation_size: int
    test_size: int
    class_imbalance_ratio: float | None = None
    leakage_warnings: list[LeakageWarning] = Field(default_factory=list)
    excluded_leakage_columns: list[str] = Field(default_factory=list)
    models: list[ModelEvaluationRecord] = Field(default_factory=list)
    best_model_name: str | None = None
    final_test_metrics: dict[str, float] = Field(default_factory=dict)
    random_seed: int = 42
    epistemic_level: EpistemicLevel = EpistemicLevel.PREDICTIVE_RELATIONSHIP
    interpretation: str
    limitations: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=utc_now)


# ---------------------------------------------------------------------------
# System G: Scientific Verification Schemas
# ---------------------------------------------------------------------------


class VerificationCheck(BaseModel):
    check_name: str
    category: str  # reproducibility | assumptions | leakage | confounding | stability | practical | alternatives
    passed: bool
    score: float  # 0 to 1
    detail: str
    evidence: dict[str, Any] = Field(default_factory=dict)


class VerificationResult(BaseModel):
    verification_id: str
    dataset_id: str
    claim_id: str
    claim_summary: str
    claim_type: str  # hypothesis | causal | predictive
    checks: list[VerificationCheck] = Field(default_factory=list)
    alternative_explanations: list[str] = Field(default_factory=list)
    evidence_score: float  # 0 to 1
    uncertainty: float  # 0 to 1
    evidence_interval: list[float]  # [low, high]
    status: VerificationStatus
    decision_rationale: str
    epistemic_level: EpistemicLevel
    created_at: datetime = Field(default_factory=utc_now)


# ---------------------------------------------------------------------------
# Autonomous Orchestration & Research Reports
# ---------------------------------------------------------------------------


class AgentStepLog(BaseModel):
    step_index: int
    agent_name: str
    status: str  # completed | skipped | failed | awaiting_approval
    started_at: datetime
    completed_at: datetime
    duration_seconds: float
    summary: str
    artifact_refs: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


class ResearchReport(BaseModel):
    report_id: str
    investigation_id: str
    dataset_id: str
    title: str
    executive_summary: str
    dataset_description: str
    research_question: str
    methodology: list[str]
    statistical_results: list[dict[str, Any]]
    model_evaluation: dict[str, Any] | None = None
    causal_assumptions: list[str]
    causal_findings: list[dict[str, Any]]
    verification_results: list[dict[str, Any]]
    limitations: list[str]
    reproducibility: dict[str, Any]
    markdown_content: str
    created_at: datetime = Field(default_factory=utc_now)


class InvestigationRecord(BaseModel):
    investigation_id: str
    dataset_id: str
    objective: str
    target_column: str | None = None
    treatment_column: str | None = None
    status: str  # queued | running | completed | failed
    mode: str = "deterministic"  # deterministic | llm_assisted
    started_at: datetime = Field(default_factory=utc_now)
    completed_at: datetime | None = None
    step_logs: list[AgentStepLog] = Field(default_factory=list)
    profile_summary: dict[str, Any] | None = None
    eda_summary: dict[str, Any] | None = None
    hypothesis_ids: list[str] = Field(default_factory=list)
    experiment_ids: list[str] = Field(default_factory=list)
    causal_analysis_ids: list[str] = Field(default_factory=list)
    modeling_run_id: str | None = None
    verification_ids: list[str] = Field(default_factory=list)
    report_id: str | None = None
    error: str | None = None


# ---------------------------------------------------------------------------
# ARAV-Bench Schemas
# ---------------------------------------------------------------------------


class BenchmarkScenarioResult(BaseModel):
    scenario_id: str
    scenario_name: str
    split: str  # train | dev | held_out_eval
    category: str
    is_synthetic: bool
    ground_truth: dict[str, Any]
    arav_metrics: dict[str, float]
    baseline_metrics: dict[str, float]
    arav_runtime_seconds: float
    baseline_runtime_seconds: float
    arav_decision: str | None = None
    failure_notes: list[str] = Field(default_factory=list)


class BenchmarkReport(BaseModel):
    benchmark_run_id: str
    split: str
    seed: int
    scenarios: list[BenchmarkScenarioResult]
    dimension_summary: dict[str, dict[str, Any]]
    overall_arav_score: float
    overall_baseline_score: float
    total_runtime_seconds: float
    created_at: datetime = Field(default_factory=utc_now)
    markdown_report: str
