# ARAV — Final Engineering Report

**Project:** ARAV (Autonomous Research & Analytical Vision)
**Version:** 0.1.0
**Date:** 2026-12-06

---

## 1. Executive Summary

ARAV has been designed, implemented, tested, and documented as a modular autonomous data science, causal inference, and scientific verification platform. A user can upload an untrusted `.csv`, `.parquet`, or `.xlsx` dataset (or load the documented synthetic e-commerce DGP), inspect out-of-core data quality and leakage alerts, launch a full 8-agent autonomous investigation orchestrated by LangGraph, audit every statistical and causal claim through adversarial scientific verification, benchmark ARAV against a naive baseline via `ARAV-Bench`, and export reproducible Markdown research reports—all without requiring an external LLM API key.

---

## 2. Implemented Components

| Component | Location | Status | Key Capabilities |
|---|---|---|---|
| **Rust Streaming Kernel** | `rust/arav_kernel/` | Implemented & Tested | Zero-dependency RFC 6234 SHA-256 streaming file fingerprinting and single-pass Pebay/Welford online moments (`count`, `mean`, `variance`, `skewness`, `kurtosis`, `min`, `max`). |
| **System A: Data Intelligence** | `core/ingestion/loader.py`, `core/profiling/profiler.py` | Implemented & Tested | Untrusted upload validation (extension allowlist, byte limit, UUID isolation), lazy Polars `scan_csv`/`sink_parquet`, DuckDB out-of-core duplicate counting & reservoir sampling, semantic type inference, IQR/MAD outlier counts, missingness correlations, target candidate ranking, suspicious target-leakage detector, 0–100 Data Quality Score. |
| **System B: Autonomous EDA** | `core/eda/engine.py` | Implemented & Tested | Univariate distributions, bivariate Pearson/Spearman pairs, multivariate PCA & correlation heatmap, CUSUM + Welch t-test temporal change-point detection, Kruskal-Wallis segment screening, Isolation Forest multivariate anomalies, ECharts specs with mandatory `what_it_shows` and `what_it_does_not_establish` caveats. |
| **System C: Hypothesis Discovery** | `core/hypothesis/engine.py` | Implemented & Tested | Automated generation of association, group-difference, moderation/interaction, and temporal shift hypotheses; 5-factor ranking (`data_support`, `testability`, `potential_impact`, `novelty`, `statistical_plausibility`); Benjamini-Hochberg FDR multiple-testing correction. |
| **System D: Statistical Research** | `core/statistics/engine.py` | Implemented & Tested | Assumption-audited method selector (Shapiro-Wilk, Levene, Breusch-Pagan, VIF, min cell counts), Student/Welch t-test, Mann-Whitney U, One-way ANOVA, Kruskal-Wallis, Chi-square/Fisher exact, Pearson/Spearman, OLS (HC3 robust SE), Logistic Regression, conjugate Bayesian posteriors & BIC Bayes Factor $BF_{10}$, bootstrap CIs, statistical power. |
| **System E: Causal Intelligence** | `core/causal/engine.py` | Implemented & Tested | NetworkX DAG validation, confounder/mediator/collider separation, backdoor OLS (HC3), Cross-Fitted Double Machine Learning (Robinson partialing-out), IPW (Hajek), AIPW (Doubly Robust) with positivity checks, Propensity Score Matching (1:1 caliper NN with SMD balance), Difference-in-Differences, CATE subgroup estimation, counterfactual lifts, VanderWeele E-value, placebo/random-common-cause/subset/DoWhy refutations, explicit epistemic labeling & causal refusal. |
| **System F: Predictive Modeling** | `core/modeling/engine.py` | Implemented & Tested | Automated task detection across Classification, Regression, Clustering (K-Means/Agglomerative/DBSCAN), Anomaly Detection (Isolation Forest/LOF), and Forecasting (Persistence/MA/Lagged RF with `TimeSeriesSplit`). Deduplicated 60/20/20 split, validation-only selection, automatic leakage exclusion, Brier calibration, validation permutation feature importance. |
| **System G: Scientific Verification** | `core/verification/engine.py` | Implemented & Tested | 7-stage adversarial verification: independent reproduction, leakage/deduplication/1%-tail outlier leverage audit, assumption & power check, FDR & ROPE practical significance, Simpson's paradox confounding stress test, 50/50 split-half stability, alternative explanation search, and 5-state uncertainty-aware abstention policy (`SUPPORTED`, `PARTIALLY_SUPPORTED`, `REJECTED`, `REQUIRES_ADDITIONAL_EVIDENCE`, `INCONCLUSIVE`). |
| **8 Specialist Agents & LangGraph Orchestrator** | `agents/registry.py`, `orchestration/workflow.py` | Implemented & Tested | Typed `BaseResearchAgent` tool boundaries, 8 logical agents sharing Pydantic artifacts, LangGraph `StateGraph` with persistent SQLite/PostgreSQL checkpointing, audit logging, and deterministic non-LLM execution. |
| **ARAV-Bench Suite** | `core/benchmarking/suite.py`, `scripts/run_benchmark.py` | Implemented & Tested | Disjoint `train` / `dev` / `held_out_eval` partitions combining controlled synthetic SCMs (confounding, Simpson's paradox, multiple-testing null, leakage, underpowered abstention) and external real-world validation (UCI Breast Cancer & Diabetes), comparing ARAV vs. Naive Baseline across 10 dimensions with 95% bootstrap CIs. |
| **FastAPI Backend & Metadata DB** | `apps/api/main.py`, `core/storage/database.py` | Implemented & Tested | 27 typed REST endpoints covering all 12 workstation domains, SQLAlchemy 2.0 ORM (SQLite local default / PostgreSQL production), optional Bearer API-key auth, sliding-window rate limiter, Markdown report export. |
| **Next.js Research Workstation** | `apps/web/` | Implemented & Built | Dark scientific workstation UI (Next.js 14, React 18, TypeScript, Tailwind CSS, Apache ECharts) with all 12 navigation views wired directly to live FastAPI endpoints (interactive EDA charts, ECharts causal DAG, feature importance, ARAV-Bench grouped bar chart, report exporter). |
| **Docker, SQL Schema & CI** | `docker-compose.yml`, `infrastructure/`, `.github/workflows/ci.yml` | Authored | Multi-stage Dockerfiles (`api`, `web`), Compose stack (PostgreSQL 16, MinIO, API, Web), canonical `schema.sql`, GitHub Actions workflow testing Python, Rust, and Next.js. |

---

## 3. Verification & Test Results

All quality gates were executed locally on macOS ARM64 (Apple Silicon, 8 cores, 16 GB RAM, Python 3.12.16 via `uv`, Rust 1.98.0, Node.js v20.19.5):

| Check | Command | Result | Duration |
|---|---|---|---|
| **Python Unit, Integration & E2E Suite** | `.venv/bin/pytest` | **17 passed, 0 failed** | `70.04s` |
| **Rust Streaming Kernel Tests** | `cargo test --manifest-path rust/arav_kernel/Cargo.toml` | **2 passed, 0 failed** | `0.00s` |
| **Python Linting (Ruff)** | `.venv/bin/ruff check core agents orchestration apps tests scripts` | **0 errors (All checks passed)** | `< 1s` |
| **Python Static Typing (MyPy)** | `.venv/bin/mypy core agents orchestration apps` | **0 issues in 32 source files** | `~2s` |
| **Frontend Production Build & Typecheck** | `npm run build --prefix apps/web` | **Compiled & type-checked (0 errors)** | `~18s` |

---

## 4. ARAV-Bench Held-Out Evaluation Results

Measured directly via `uv run python -m scripts.run_benchmark --split held_out_eval` (Run ID: `bench_held_out_eval_2393b313`, Seed: `3000`, Total Runtime: `21.523s`, artifact saved in `datasets/benchmarks/bench_held_out_eval_2393b313.md`):

- **Overall Scientific Quality Score (excluding computational speed):**
  - **ARAV:** `0.902`
  - **Naive Baseline:** `0.440`
  - **Measured Delta:** `+0.462`

| Dimension | ARAV Mean [95% CI] | Naive Baseline [95% CI] | Delta |
|---|---:|---:|---:|
| `data_understanding_accuracy` | `0.917` [0.75, 1.00] | `0.250` [0.00, 0.50] | `+0.667` |
| `hypothesis_quality` | `0.900` [0.90, 0.90] | `1.000` [1.00, 1.00] | `-0.100` |
| `statistical_validity` | `0.725` [0.25, 1.00] | `0.375` [0.00, 0.88] | `+0.350` |
| `causal_estimation_accuracy` | `0.965` [0.96, 0.96] | `0.000` [0.00, 0.00] | `+0.965` |
| `prediction_performance` | `0.752` [0.47, 0.98] | `0.462` [0.00, 0.95] | `+0.290` |
| `robustness` | `1.000` [1.00, 1.00] | `0.200` [0.00, 0.40] | `+0.800` |
| `reproducibility` | `1.000` [1.00, 1.00] | `1.000` [1.00, 1.00] | `0.000` |
| `abstention_quality` | `0.967` [0.90, 1.00] | `0.333` [0.00, 1.00] | `+0.633` |
| `decision_utility` | `0.891` [0.73, 0.98] | `0.341` [0.06, 0.66] | `+0.550` |
| `computational_efficiency` | `0.529` [0.38, 0.68] | `0.993` [0.99, 1.00] | `-0.464` |

### Honest Failure Analysis from `held_out_eval`
On the **Multiple-Testing Pure Null Noise Trap** (14 independent Gaussian noise predictors vs. a pure noise target), ARAV falsely supported **1** null hypothesis (yielding `hypothesis_quality = 0.900` instead of `1.000`). Root cause: `discover_hypotheses` runs Benjamini-Hochberg FDR across the *pre-screened top EDA candidates* rather than dividing by the full combinatorial screening pool $\binom{p}{2}$ (**post-selection / selective inference bias**). This is a genuine, scientifically instructive failure mode rather than a synthetic flaw, and is prioritized in Remaining Work below.

---

## 5. Known Limitations & Honest Disclosure of Incomplete Components

1. **Docker Daemon Not Installed Locally:** `docker` is not installed on the local development host, so `docker-compose.yml` and `infrastructure/docker/Dockerfile.{api,web}` could not be container-built or container-tested locally (though the exact underlying `uv` Python 3.12 backend and `next build` frontend were built and tested natively).
2. **macOS OpenMP Runtime (`libomp.dylib`):** `xgboost` and `lightgbm` are installed in `.venv`, and Docker (`libgomp1`) supports them out of the box, but local Homebrew `libomp` download failed due to a host SSL certificate issuer error (`curl: 60`). System F cleanly detects this at runtime and uses scikit-learn's `HistGradientBoosting` + `RandomForest` + `GradientBoosting` without failing.
3. **Optional Heavy Data-Infrastructure Services Deferred:** Apache Iceberg, Redpanda streaming ingestion, Dagster scheduling, MLflow server integration, PyMC MCMC sampling, and EconML Cython extensions were deliberately kept optional/deferred per Rule 11 (*"Do not overengineer infrastructure before establishing a working data science core"*). Analytical workloads currently run on Parquet + Polars + DuckDB, metadata on SQLAlchemy (SQLite/PostgreSQL), Bayesian inference via analytical conjugate/BIC posteriors, and DML via cross-fitted Robinson partialing-out + DoWhy.
4. **Optional LLM Provider Adapter:** While `ARAV_LLM_API_KEY` configuration hooks and privacy boundaries (zero raw row leakage) are built in, live third-party LLM API calls were not exercised because no external API key is configured; all autonomous investigations run in verified deterministic mode.
5. **Next.js Advisory Note:** `apps/web` uses `next@14.2.25` for Node 20 compatibility; upgrading to a patched Next.js 15/16 release on Node 22+ is recommended before internet-facing production deployment.
6. **Human-in-the-Loop External Action Pause:** Execution checkpoints and audit logs are persisted, and no external side-effect tools exist yet; an interactive UI pause/resume approval modal will be needed once external connectors (e.g., warehouse write-back or email alerts) are added.

---

## 6. Research Opportunities (Without Unverified Novelty Claims)

*Consistent with Rule 14, we do not claim novelty without formal literature comparison against existing selective inference, automated statistician (e.g., Automatic Statistician, AutoML-Zero, Data-to-Discovery agents), and conformal/abstention frameworks.*

1. **Post-Selection Inference for Autonomous Hypothesis Discovery:** Accounting for the full EDA screening multiplicity (e.g., data splitting between EDA hypothesis generation and confirmatory hypothesis testing, or Knockoff/Selective-Inference adjusted p-values) to eliminate the 1/14 null false-positive observed in ARAV-Bench.
2. **Calibrated Epistemic Abstention Evaluation:** Empirically calibrating System G's uncertainty-aware abstention thresholds against risk-coverage curves (AURC) across broader semi-synthetic benchmarks (IHDP, ACIC, Twins) and comparing directly against conformal prediction and Bayesian ROPE baselines.
3. **Causal Discovery Under Latent Confounding:** Integrating constraint-based PAG discovery (FCI via `causal-learn`, already installed in `.venv`) to explicitly detect bidirected edges indicative of unmeasured confounders rather than assuming causal sufficiency.

---

## 7. Remaining Work for Production Hardening

1. Implement strict **data-splitting between EDA screening and confirmatory hypothesis testing** (or Benjamini-Yekutieli / total-pair screening count adjustment) to close the post-selection inference gap.
2. Validate `docker compose up --build` on a host with Docker Engine and verify PostgreSQL 16 Alembic migrations end-to-end.
3. Upgrade `apps/web` to a security-patched Next.js version under Node 22+ and add Playwright browser E2E tests.
4. Wire optional `MLflow` tracking URI export and `PyMC` NUTS sampling behind explicit async worker queues (e.g., Dagster or Celery) for long-running Bayesian hierarchical models.
5. Expand `ARAV-Bench` with selection-bias / collider-bias and covariate-shift degradation scenarios and add multi-seed confidence bounds across 10+ seeds per split.
