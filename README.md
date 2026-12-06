# ARAV — Autonomous Research & Analytical Vision

> *"An AI system should not simply generate analytical answers. It should investigate, question, validate, and provide evidence for its conclusions."*

**ARAV** is an open-source autonomous data science and scientific verification platform. Upload an unfamiliar tabular dataset and launch an end-to-end investigation that profiles data quality, performs exploratory analysis, formulates and ranks testable hypotheses with multiple-testing correction, runs assumption-checked statistical tests, investigates causal identifiability and confounding, trains leakage-guarded predictive models, challenges every conclusion through adversarial scientific verification, and produces a reproducible research report.

---

## Core Architecture

| Subsystem | Module | Role |
|---|---|---|
| **System A** | `core/ingestion`, `core/profiling`, `rust/arav_kernel` | Out-of-core CSV/Parquet/Excel ingestion, SHA-256 fingerprinting, lazy Polars/DuckDB profiling, leakage & quality scoring |
| **System B** | `core/eda` | Univariate, bivariate, multivariate, temporal/change-point, segment, anomaly analysis & Apache ECharts specs with epistemic caveats |
| **System C** | `core/hypothesis` | Hypothesis generation, multi-criteria ranking (support, testability, impact, novelty, plausibility), Benjamini-Hochberg FDR control |
| **System D** | `core/statistics` | Assumption-audited method selection, parametric/non-parametric tests, OLS/Logit regression, Bayesian posteriors/Bayes factors, bootstrap CIs, power |
| **System E** | `core/causal` | NetworkX causal DAGs, backdoor identification, IPW, AIPW (Doubly Robust), PSM, cross-fitted DML, DiD, CATE, counterfactuals, E-value & DoWhy refutation |
| **System F** | `core/modeling` | Auto-task detection, strict train/val/test isolation, leakage guards, Classification/Regression/Clustering/Anomaly/Forecasting, calibration, feature importance |
| **System G** | `core/verification` | 7-stage independent verification, Simpson's paradox confounding checks, subsample stability, uncertainty-aware 5-state abstention policy |
| **Agents & Orchestration** | `agents/`, `orchestration/` | 8 typed specialist agents coordinated by LangGraph with checkpointing, audit logs, and full deterministic non-LLM mode |
| **ARAV-Bench** | `core/benchmarking` | Controlled synthetic SCM + real-data benchmark across disjoint `train`/`dev`/`held_out_eval` splits comparing ARAV vs. naive baselines |
| **Web Workstation & API** | `apps/api`, `apps/web` | FastAPI REST service + Next.js, TypeScript, Tailwind CSS & Apache ECharts scientific research workstation |

---

## Quick Start (Local Development)

### Prerequisites
- Python 3.12+ (`uv`)
- Node.js 20+ (`npm`)
- Rust 1.80+ (`cargo`, optional — Python fallback is automatic)

### 1. Install Backend & Core Dependencies
```bash
uv sync --extra dev --python 3.12
cargo build --release --manifest-path rust/arav_kernel/Cargo.toml
```

### 2. Generate Sample Dataset & Run Test Suite
```bash
uv run python scripts/generate_sample_datasets.py
uv run pytest
```

### 3. Start Backend API (port 8000)
```bash
uv run uvicorn apps.api.main:app --reload --port 8000
```

### 4. Start Frontend Workstation (port 3000)
```bash
cd apps/web
npm install
npm run dev
```

### 5. Run ARAV-Bench
```bash
uv run python scripts/run_benchmark.py --split held_out_eval
```

### Docker Compose Deployment
```bash
docker compose up --build
```

---

## Documentation
- [Technical Architecture](docs/ARCHITECTURE.md)
- [Architectural Risk Register](docs/RISK_REGISTER.md)
- [Development Roadmap](docs/ROADMAP.md)
- [Contributing Guidelines](CONTRIBUTING.md)
