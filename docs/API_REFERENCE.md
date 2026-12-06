# ARAV REST API Reference (`/api/v1`)

Interactive OpenAPI/Swagger documentation is automatically served at `/docs` and `/redoc` when the FastAPI server is running (`http://localhost:8000/docs`).

## Authentication & Rate Limiting
- When `ARAV_API_KEY` is configured, send `Authorization: Bearer <ARAV_API_KEY>` on all endpoints except `/api/v1/health`.
- Sliding-window per-IP rate limiting defaults to `120 requests/minute` (`ARAV_RATE_LIMIT_PER_MINUTE`).

## Endpoint Summary

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/health` | Service health, execution mode, Rust/DoWhy/XGBoost/LightGBM availability |
| `GET` | `/api/v1/overview` | Live counts (datasets, investigations, hypotheses, verified/rejected claims, experiments) + recent audit log |
| `POST` | `/api/v1/datasets/upload` | Untrusted multipart upload (`.csv`, `.parquet`, `.xlsx`, `.xls`), SHA-256 fingerprint, streaming Parquet conversion, System A profiling |
| `POST` | `/api/v1/datasets/load-sample` | Loads clearly labelled synthetic e-commerce demonstration DGP dataset |
| `GET` | `/api/v1/datasets` | Lists persisted datasets with quality score and leakage warning counts |
| `GET` | `/api/v1/datasets/{dataset_id}` | Full dataset metadata, System A profile, and latest EDA report |
| `GET` | `/api/v1/datasets/{dataset_id}/preview` | Lazy paginated Parquet row preview (`limit`, `offset`) |
| `POST` | `/api/v1/datasets/{dataset_id}/eda` | Runs System B Autonomous EDA (charts with `what_it_shows` and `what_it_does_not_establish`) |
| `GET` | `/api/v1/datasets/{dataset_id}/eda` | Retrieves latest persisted EDA report |
| `POST` | `/api/v1/investigations` | Starts 8-agent LangGraph autonomous investigation (`run_sync=true` or background task) |
| `GET` | `/api/v1/investigations` | Lists autonomous investigations |
| `GET` | `/api/v1/investigations/{investigation_id}` | Full investigation status, 8-agent step logs, and linked artifact IDs |
| `GET` | `/api/v1/hypotheses` | Lists ranked, Benjamini-Hochberg FDR-corrected hypotheses |
| `POST` | `/api/v1/datasets/{dataset_id}/hypotheses` | Triggers System C Hypothesis Discovery on a dataset |
| `GET` | `/api/v1/statistics/experiments` | Lists reproducible System D statistical experiment records |
| `POST` | `/api/v1/statistics/run` | Runs an explicit assumption-audited statistical test (`auto`, `correlation`, `two_group`, `multi_group`, `categorical`, `regression`, `bayesian`) |
| `GET` | `/api/v1/causal/analyses` | Lists System E causal inference analyses |
| `POST` | `/api/v1/causal/analyze` | Runs causal DAG backdoor identification, DML, IPW/AIPW, PSM, DiD, CATE, counterfactuals, E-value, and refutations |
| `GET` | `/api/v1/modeling/runs` | Lists System F predictive modeling runs |
| `POST` | `/api/v1/modeling/train` | Trains and compares candidate models with validation-only selection and automatic leakage exclusion |
| `GET` | `/api/v1/verifications` | Lists System G adversarial verification results and uncertainty-aware abstention decisions |
| `POST` | `/api/v1/verifications/hypothesis/{hypothesis_id}` | Re-runs independent 7-stage verification on a hypothesis |
| `GET` | `/api/v1/experiments` | Unified registry of statistical experiments, causal analyses, and predictive modeling runs |
| `GET` | `/api/v1/benchmarks` | Lists persisted ARAV-Bench runs |
| `POST` | `/api/v1/benchmarks/run` | Runs ARAV-Bench (`train`, `dev`, or `held_out_eval`) |
| `GET` | `/api/v1/reports` | Lists compiled research reports |
| `GET` | `/api/v1/reports/{report_id}` | Full JSON research report |
| `GET` | `/api/v1/reports/{report_id}/markdown` | Downloads formatted publication Markdown report |
| `GET` | `/api/v1/settings` | Non-secret runtime configuration and security controls |
