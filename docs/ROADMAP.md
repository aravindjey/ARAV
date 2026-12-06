# ARAV — Phased Implementation Roadmap & Milestones

## Phase 0: Repository, Architecture & Tooling — COMPLETE
- [x] Inspect local hardware, Python/Node/Rust toolchains, and database engines.
- [x] Author `docs/ARCHITECTURE.md`, `docs/RISK_REGISTER.md`, `docs/ROADMAP.md`.
- [x] Initialize monorepo structure, `uv` Python 3.12 environment, `pyproject.toml`, Ruff/MyPy/Pytest config, GitHub Actions CI, `.env.example`, `LICENSE`, `CONTRIBUTING.md`, `README.md`.
- [x] Build Rust streaming kernel (`rust/arav_kernel`) for dataset SHA-256 fingerprinting and Welford online moments with `cargo test`.
- [x] Create realistic sample dataset generator (`datasets/samples/`) with documented ground-truth DGP for local testing.

## Phase 1: Functional Data Science Core (Systems A, B, D) — COMPLETE
- [x] Shared Pydantic schemas (`core/schemas/`) & storage layer (`core/storage/`: SQLAlchemy metadata DB + isolated Parquet/DuckDB lake).
- [x] System A: Untrusted upload validation, CSV/Parquet/Excel ingestion, lazy Polars/DuckDB Data Intelligence profiler, leakage & data-quality scoring.
- [x] System B: Autonomous EDA engine (univariate, bivariate, multivariate, temporal/change-point, segments, anomalies, ECharts specs with epistemic caveats).
- [x] System D: Statistical Research engine (method auto-selection, assumption audits, parametric/non-parametric tests, regression, Bayesian inference, bootstrap CIs, power analysis, reproducible experiment logs).
- [x] Unit & integration tests for Phase 1.

## Phase 2: Hypothesis Discovery Engine (System C) — COMPLETE
- [x] Automated hypothesis generator from dataset profile + EDA + user research objective.
- [x] Multi-criteria hypothesis ranking (data support, testability, impact, novelty, plausibility).
- [x] Multiple-testing correction (Benjamini-Hochberg FDR + Holm-Bonferroni).
- [x] Persistent hypothesis tracking & validation lifecycle tests.

## Phase 3: Causal Intelligence Engine (System E) — COMPLETE
- [x] Causal DAG representation & backdoor/collider/mediator analysis (`networkx`).
- [x] Estimators: Backdoor OLS/AIPW (Doubly Robust), IPW with positivity checks, Propensity Score Matching, Double Machine Learning (cross-fitted Robinson partialing-out), Difference-in-Differences, CATE heterogeneous effects, counterfactuals.
- [x] Robustness & sensitivity refutation (DoWhy formal check, placebo treatment, random common cause, subset stability, E-value).
- [x] Explicit epistemic classification and causal refusal when assumptions fail.
- [x] Unit tests against known synthetic causal ground truth.

## Phase 4: Predictive Modeling Engine (System F) — COMPLETE
- [x] Automatic task detection (classification, regression, clustering, anomaly detection, forecasting).
- [x] Strict train/validation/test split discipline + pre-training leakage detection.
- [x] Candidate model suites (LogReg/RF/HistGB/XGBoost/LightGBM, Ridge/RF/GBR/HistGB/XGBoost, KMeans/DBSCAN/Agglomerative, IsolationForest/LOF, Statistical + Lagged-Tree forecasting).
- [x] Calibration (Brier score), permutation feature importance on validation fold, reproducible experiment tracking.
- [x] Unit & leakage-guard tests.

## Phase 5: Scientific Verification Engine (System G) — COMPLETE
- [x] 7-stage independent verification workflow (reproduction, assumptions, leakage/duplicates/1%-tail outliers, Simpson's paradox confounding stress test, split-half stability, alternative explanations, practical significance ROPE).
- [x] Uncertainty-aware 5-state abstention policy (`SUPPORTED`, `PARTIALLY_SUPPORTED`, `REJECTED`, `REQUIRES_ADDITIONAL_EVIDENCE`, `INCONCLUSIVE`).
- [x] Verification tests proving rejection of spurious, leaked, and confounded findings.

## Phase 6: Autonomous Agent Orchestration & FastAPI Backend — COMPLETE
- [x] 8 typed logical agents with restricted deterministic tools & deterministic non-LLM fallback.
- [x] LangGraph orchestration engine with checkpointing, audit log, retries, execution limits.
- [x] Complete FastAPI backend (`apps/api/`) exposing all endpoints for all 12 workstation views.
- [x] API integration & end-to-end investigation tests.

## Phase 7: ARAV-Bench Evaluation Suite — COMPLETE
- [x] Synthetic SCM scenario suite across disjoint `train`, `dev`, and `held_out_eval` splits + external real-data validation scenarios.
- [x] 10-dimension benchmark evaluator comparing ARAV vs naive baseline with bootstrap CIs & cost metrics.
- [x] Reproducible benchmark CLI & API runner + generated held-out evaluation report artifact.

## Phase 8: Next.js Research Workstation, Docker, QA & Final Engineering Report — COMPLETE
- [x] Full Next.js + TypeScript + Tailwind CSS + Apache ECharts frontend covering all 12 navigation views connected to live FastAPI endpoints.
- [x] Dockerfiles (`api`, `web`), `docker-compose.yml` (API, Web, Postgres, MinIO), SQL schema, CI pipeline.
- [x] Full verification suite (`pytest`, `ruff`, `mypy`, `cargo test`, `next build`).
- [x] Honest Final Engineering Report (`docs/ENGINEERING_REPORT.md`).
