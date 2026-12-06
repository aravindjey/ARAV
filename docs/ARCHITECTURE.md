# ARAV — Technical Architecture Specification

**Project:** ARAV (Autonomous Research & Analytical Vision)
**Version:** 0.1.0
**Status:** Active Implementation

---

## 1. Architectural Philosophy

ARAV is an autonomous scientific investigation platform built on four foundational invariants:

1. **Deterministic Computation, Structured Reasoning:** Statistical tests, causal estimators, ML pipelines, and verification audits are *always* executed by deterministic scientific Python/Rust libraries (`polars`, `duckdb`, `scipy`, `statsmodels`, `scikit-learn`, `dowhy`, `econml`, `networkx`). LLMs never perform numerical computation in free-form text; when enabled, an LLM only coordinates tool selection, proposes candidate research hypotheses, and synthesizes narratives grounded strictly in typed JSON artifacts. Every workflow also executes completely in deterministic non-LLM mode when no API key is configured.
2. **Epistemological Discipline:** Every claim carries an explicit epistemic level:
   - `OBSERVATIONAL_ASSOCIATION`
   - `PREDICTIVE_RELATIONSHIP`
   - `IDENTIFIED_CAUSAL_EFFECT`
   - `EXPERIMENTAL_EVIDENCE`
   - `UNSUPPORTED_CAUSAL_CLAIM`
   No visualization, hypothesis, or report may conflate correlation with causation.
3. **Out-of-Core Data Safety:** Uploaded datasets are treated as untrusted inputs. Ingestion validates file size, extension, magic bytes, and path containment, converts raw files into normalized Apache Parquet in an isolated per-dataset storage directory, and profiles datasets via Polars lazy frames (`scan_parquet` / `scan_csv`) and DuckDB out-of-core SQL so arbitrarily large tables are never blindly materialized into RAM.
4. **Adversarial Self-Verification & Abstention:** No discovery enters a final report unchallenged. The Scientific Verification Engine independently reproduces results, audits assumptions, tests for leakage and confounding, checks subsample stability, evaluates practical significance, and assigns a calibrated decision (`SUPPORTED`, `PARTIALLY_SUPPORTED`, `REJECTED`, `REQUIRES_ADDITIONAL_EVIDENCE`, or `INCONCLUSIVE`).

---

## 2. System Topology

```mermaid
flowchart TB
    subgraph Client["Frontend Workstation (Next.js + TypeScript + Tailwind + ECharts)"]
        UI[12 Research Views: Overview, Datasets, Discovery Lab, Hypotheses, Stats, Causal, Modeling, Verification, Experiments, ARAV-Bench, Reports, Settings]
    end

    subgraph API["Backend Service (FastAPI + Uvicorn)"]
        REST[Typed REST API /api/v1/*]
        AUTH[Auth-Ready Middleware + Rate Limiter + Upload Validator]
        JOBS[Async Investigation Runner + Audit Logger]
    end

    subgraph Orchestration["Autonomous Agent Orchestration (LangGraph / Deterministic StateGraph)"]
        STATE[Typed ResearchState + SQLite/Postgres Checkpointer]
        A1[Dataset Analyst Agent]
        A2[EDA Agent]
        A3[Hypothesis Researcher Agent]
        A4[Statistical Analyst Agent]
        A5[Causal Research Agent]
        A6[Predictive Modeling Agent]
        A7[Verification Agent]
        A8[Research Report Agent]
    end

    subgraph Engines["Deterministic Scientific Core (Python 3.12 + Rust Kernel)"]
        S_A[System A: Data Intelligence]
        S_B[System B: Autonomous EDA]
        S_C[System C: Hypothesis Discovery]
        S_D[System D: Statistical Research]
        S_E[System E: Causal Intelligence]
        S_F[System F: Predictive Modeling]
        S_G[System G: Scientific Verification]
        BENCH[ARAV-Bench Evaluation Suite]
        RUST[Rust Kernel: Streaming Fingerprinting & Online Moments]
    end

    subgraph DataLayer["Storage & Experiment Tracking"]
        META[(PostgreSQL / SQLite Metadata Store)]
        ANALYTICAL[(DuckDB + Isolated Parquet Lake)]
        MLF[(Experiment Registry & Artifact Store)]
    end

    UI --> REST
    REST --> AUTH --> JOBS
    JOBS --> STATE
    STATE --> A1 & A2 & A3 & A4 & A5 & A6 & A7 & A8
    A1 --> S_A
    A2 --> S_B
    A3 --> S_C
    A4 --> S_D
    A5 --> S_E
    A6 --> S_F
    A7 --> S_G
    S_A --> RUST
    S_A & S_B & S_C & S_D & S_E & S_F & S_G & BENCH --> ANALYTICAL
    JOBS & STATE & S_F --> META & MLF
```

---

## 3. Subsystem Specifications

### 3.1 System A — Data Intelligence Engine (`core/ingestion`, `core/profiling`)
- **Ingestion:** Accepts `.csv`, `.parquet`, `.xlsx`/`.xls` with configurable size limit (`ARAV_MAX_UPLOAD_MB`), sanitized filenames, SHA-256 content fingerprinting (via Rust kernel with Python fallback), and atomic conversion to ZSTD-compressed Parquet.
- **Lazy/Streaming Profiling:** Uses Polars `LazyFrame` aggregations and DuckDB SQL queries (`SUMMARIZE`, `APPROX_QUANTILE`, `APPROX_COUNT_DISTINCT`) to compute:
  - Semantic column types: `numerical_continuous`, `numerical_discrete`, `categorical_low_card`, `categorical_high_card`, `datetime`, `boolean`, `identifier`, `constant`, `text`.
  - Missingness rates and missingness-correlation matrix (MCAR/MAR diagnostics).
  - Exact duplicate row count via streaming hash aggregation.
  - Outlier detection using both IQR fences (`1.5 * IQR`) and robust Modified Z-score (MAD).
  - Distribution metrics (mean, std, median, quantiles, skewness, kurtosis, normality diagnostic).
  - Pairwise correlation (Pearson & Spearman) on bounded sample or exact streaming covariance.
  - Target candidate ranking & **suspicious leakage detector** (flags near-deterministic predictors `|r| > 0.98`, post-outcome timestamp proxies, ID-correlated columns, and exact target transformations).
  - Composite 0–100 Data Quality Score decomposed into completeness, uniqueness, validity, consistency, and leakage risk.

### 3.2 System B — Autonomous EDA Engine (`core/eda`)
- **Univariate, Bivariate, Multivariate:** Automatically selects informative pairs/groups based on effect magnitude, variance, and mutual information.
- **Temporal & Change-Point Detection:** Detects datetime columns, aggregates periodic series, computes trend slopes (Mann-Kendall / OLS) and mean-shift change points via binary segmentation / CUSUM.
- **Segment Analysis:** Compares key metrics across top categorical segments with Kruskal-Wallis / ANOVA screening.
- **Anomaly Detection:** Multivariate Isolation Forest / robust Z-score anomaly flagging.
- **Chart Artifacts:** Emits structured Apache ECharts-compatible chart specifications (`ChartArtifact`) paired with mandatory `what_it_shows` and `what_it_does_not_establish` annotations.

### 3.3 System C — Hypothesis Discovery Engine (`core/hypothesis`)
- Generates structured, testable `HypothesisRecord` objects from EDA patterns, user objectives, and domain heuristics:
  - Association hypotheses (numeric–numeric, categorical–numeric, categorical–categorical).
  - Moderation / heterogeneous segment hypotheses (interaction effects across segments).
  - Temporal shift / regime-change hypotheses.
- Ranks hypotheses using a weighted transparent rubric (never p-value alone):
  - `data_support` (sample coverage, non-missingness)
  - `testability` (identifiable statistical test & sufficient power)
  - `potential_impact` (standardized effect size magnitude)
  - `novelty` (non-redundancy relative to existing variable pairs)
  - `statistical_plausibility` (robustness to outliers & non-trivial variance)
- Applies **Benjamini-Hochberg FDR** (and optionally Holm-Bonferroni) across all tested hypotheses in an investigation, storing both raw `p_value` and `adjusted_p_value`.

### 3.4 System D — Statistical Research Engine (`core/statistics`)
- **Automated Method Selection with Assumption Audits:**
  - Two-group comparison: checks Shapiro-Wilk normality & Levene homoscedasticity → chooses Student's t-test, Welch's t-test, or Mann-Whitney U test.
  - Multi-group comparison: checks normality/variance → one-way ANOVA or Kruskal-Wallis H test.
  - Categorical association: checks expected cell counts (`>= 5`) → Pearson Chi-square (with Cramér's V) or Fisher's exact test (for 2×2).
  - Continuous association: Pearson r vs Spearman rho (based on skewness/outliers).
  - Regression: OLS (with heteroscedasticity-robust HC3 SEs, VIF check, Breusch-Pagan test) and Logistic Regression (odds ratios, McFadden pseudo-R²).
  - Bayesian Inference: analytical conjugate Normal-Normal / Beta-Binomial posterior intervals and Bayes Factor ($BF_{10}$ via BIC approximation) for direct comparison with frequentist p-values.
  - Bootstrap Confidence Intervals (BCa / percentile) and statistical power / minimum detectable effect (MDE) analysis.
- Every execution produces an immutable, reproducible `StatisticalExperimentRecord` with random seed, method justification, assumption check results, effect size, CI, and limitations.

### 3.5 System E — Causal Intelligence Engine (`core/causal`)
- **Causal Graph Construction:** Builds explicit directed acyclic graphs (DAGs) using `networkx` from domain/temporal ordering, conditional independence hints, and user/agent specifications. Validates acyclicity.
- **Confounder Identification:** Backdoor criterion solver identifying minimal valid adjustment sets, colliders (explicitly excluded from adjustment), and mediators (flagged to prevent overcontrol bias).
- **Estimation Methods:**
  - Backdoor Linear/AIPW (Doubly Robust) Estimator.
  - Inverse Probability of Treatment Weighting (IPW) with overlap/positivity diagnostics (propensity score clipping & common support check).
  - Propensity Score Matching (nearest-neighbor caliper matching with standardized mean difference balance table).
  - Double Machine Learning (DML / Robinson partialing-out via cross-fitting, backed by `econml` when available + deterministic cross-fitted sklearn implementation).
  - Difference-in-Differences (DiD) when panel/time + treatment group structure exists, with parallel-trends diagnostic.
  - Heterogeneous Treatment Effects (CATE) via Causal Forest / T-Learner / X-Learner across subgroups.
  - Counterfactual estimation (`E[Y(1) - Y(0) | X]`).
  - DoWhy `CausalModel` integration for formal identification & refutation (`placebo_treatment_refuter`, `random_common_cause`, `data_subset_refuter`) plus analytical E-value calculation for unmeasured confounding sensitivity.
- **Refusal / Abstention Guard:** If positivity is violated, no valid adjustment set exists, or temporal ordering is reversed/ambiguous, the engine explicitly classifies the claim as `UNSUPPORTED_CAUSAL_CLAIM` and documents why.

### 3.6 System F — Predictive Modeling Engine (`core/modeling`)
- **Task Auto-Detection:** Classification (binary/multiclass, with imbalance ratio check), Regression, Clustering, Anomaly Detection, Time-Series Forecasting.
- **Anti-Leakage Split Discipline:** Strict 3-way split (`train` / `validation` / `test`) or temporal split for time series. Model selection and hyperparameter tuning use **only** training CV / validation set; the held-out test set is evaluated *once* on the selected finalist and reported separately.
- **Leakage Guard:** Pre-training check flags suspiciously perfect single-feature predictors, duplicate rows spanning splits, and post-outcome columns.
- **Model Families:**
  - Classification: Logistic Regression, Random Forest, Gradient Boosting / XGBoost, LightGBM (with probability calibration & Brier score, ROC-AUC, PR-AUC, F1, Precision, Recall).
  - Regression: Ridge/Linear Regression, Random Forest Regressor, Gradient Boosting, XGBoost (MAE, RMSE, R²).
  - Clustering: K-Means, DBSCAN, Agglomerative Clustering (Silhouette, Davies-Bouldin).
  - Anomaly Detection: Isolation Forest, Local Outlier Factor.
  - Forecasting: Seasonal Naive / Exponential Smoothing baseline + Lagged Tree Regressor with expanding-window time-series CV (MAE, RMSE, WAPE).
- **Reproducibility:** Fixed seeds, permutation feature importance, serialized model metadata, and experiment tracking records.

### 3.7 System G — Scientific Verification Engine (`core/verification`)
- **7-Stage Verification Pipeline** applied to every candidate finding:
  1. *Independent Reproduction:* Re-executes the test/estimator from raw Parquet source with an independent code path / seed.
  2. *Assumption Audit:* Penalizes violated normality, homoscedasticity, positivity, or sample-size power thresholds.
  3. *Leakage & Data Integrity Audit:* Checks target leakage flags, duplicate inflation, and extreme outlier leverage (leave-top-1%-out sensitivity).
  4. *Confounder Stress Test:* Evaluates whether controlling for third variables attenuates or reverses the effect (Simpson's paradox check).
  5. *Stability & Generalization:* Bootstrap / split-half replication consistency (sign & significance agreement across splits).
  6. *Alternative Explanation Search:* Tests competing predictors, missingness mechanisms, and subgroup heterogeneity.
  7. *Practical Significance & Calibrated Evidence Scoring:* Combines statistical validity, effect magnitude, robustness, and multiple-testing survival into a calibrated `[0, 1]` evidence score and uncertainty interval.
- **Uncertainty-Aware Decision Policy:**
  - `SUPPORTED`: High evidence score, assumptions met, survives multiple testing & sensitivity checks, practically meaningful effect.
  - `PARTIALLY_SUPPORTED`: Real signal detected, but moderated by subgroup dependence, mild assumption violation, or modest sensitivity attenuation.
  - `REJECTED`: Fails reproduction, vanishes under confounding control/FDR, driven by leakage/outliers, or null effect with adequate power.
  - `REQUIRES_ADDITIONAL_EVIDENCE`: Promising directional effect but underpowered (`power < 0.80`) or missing key confounders.
  - `INCONCLUSIVE`: High epistemic uncertainty, conflicting robustness checks, or severe data quality defects.

### 3.8 Autonomous Agent & Orchestration Layer (`agents/`, `orchestration/`)
- **8 Specialized Typed Agents:**
  1. `DatasetAnalystAgent`
  2. `EDAAgent`
  3. `HypothesisResearcherAgent`
  4. `StatisticalAnalystAgent`
  5. `CausalResearchAgent`
  6. `PredictiveModelingAgent`
  7. `VerificationAgent`
  8. `ResearchReportAgent`
- **Orchestrator:** Implemented as a LangGraph `StateGraph` (with typed Pydantic `InvestigationState`, per-step checkpoint persistence to DB, retry policies, step budget limits, structured audit log, and configurable human-approval gate before external actions).
- **Dual Mode:**
  - *Deterministic Mode (Default without API key):* Fully autonomous rule- and metric-driven coordination + grounded scientific narrative generation.
  - *LLM-Augmented Mode (when `ARAV_LLM_API_KEY` is configured):* LLM assists in natural-language objective parsing, domain hypothesis framing, and executive synthesis — strictly forbidden from executing arbitrary code or computing statistics.

### 3.9 ARAV-Bench (`core/benchmarking`)
- Controlled synthetic SCM benchmark generator with known ground truth across **3 disjoint splits** (`train`, `dev`, `held_out_eval`) to prevent benchmark overfitting/leakage:
  - Scenario families: Linear & nonlinear confounding, Simpson's paradox, collider/selection bias, MNAR missingness, covariate shift, target leakage trap, spurious correlations (multiple-testing trap), weak underpowered effects, heterogeneous treatment effects (CATE), and pure null noise (abstention test).
- Plus real-world public-style tabular validation scenarios (e.g., Iris/Diabetes/Breast Cancer from `scikit-learn` datasets for external non-synthetic predictive/statistical validation).
- Compares **ARAV Full Pipeline** against a **Naive Baseline** (uncorrected pairwise correlations + naive OLS without confounding control or verification) across all 10 benchmark dimensions with bootstrap confidence intervals and runtime/cost tracking.

---

## 4. Security & Operational Controls

- **Untrusted Uploads:** Max file size enforcement, strict extension allowlist (`.csv`, `.parquet`, `.xlsx`, `.xls`), UUID-isolated storage paths (immune to path traversal), safe CSV/Excel parsing without macro execution.
- **Read-Only Analytical SQL Guard:** DuckDB queries are parameterized and restricted to read-only analytical views; no DDL/DML or external file reads from user input.
- **No Arbitrary Code Execution:** Agents invoke only registered, schema-validated Python tool functions.
- **Privacy Boundary:** Raw dataset rows are never sent to external LLM endpoints; only aggregated metadata/statistics schemas are shared if LLM mode is explicitly enabled.
- **Authentication-Ready API:** Supports optional Bearer API key (`ARAV_API_KEY`) middleware and request rate limiting, cleanly extensible to OAuth2/JWT.
