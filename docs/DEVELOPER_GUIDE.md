# ARAV Developer & Operations Guide

## 1. Local Installation (Zero Docker Required)

### Prerequisites
- macOS or Linux (Python 3.12+ managed via `uv`, Node.js 20+, Rust 1.80+ optional)

### Install & Build
```bash
# 1. Install Python 3.12 dependencies
uv sync --extra dev --python 3.12

# 2. (Optional) Compile Rust streaming kernel for SHA-256 & online moments
cargo build --release --manifest-path rust/arav_kernel/Cargo.toml

# 3. Install Frontend dependencies & verify production build
npm install --prefix apps/web
npm run build --prefix apps/web
```

### Generate Sample Data & Run All Tests
```bash
uv run python scripts/generate_sample_datasets.py
uv run pytest
uv run ruff check core agents orchestration apps tests scripts
uv run mypy core agents orchestration apps
cargo test --manifest-path rust/arav_kernel/Cargo.toml
```

---

## 2. Running ARAV Locally

### Option A: One-Command Dev Startup
```bash
./scripts/dev_start.sh
```
- FastAPI Backend & OpenAPI docs: `http://localhost:8000/docs`
- Next.js Scientific Workstation: `http://localhost:3000`

### Option B: Separate Terminals
```bash
# Terminal 1 — Backend API
uv run uvicorn apps.api.main:app --reload --port 8000

# Terminal 2 — Frontend Workstation
cd apps/web && npm run dev
```

### Option C: Docker Compose (PostgreSQL + MinIO + API + Web)
```bash
docker compose up --build
```

---

## 3. Running ARAV-Bench
```bash
# Held-out evaluation partition (default)
uv run python -m scripts.run_benchmark --split held_out_eval

# Development or training partitions
uv run python -m scripts.run_benchmark --split dev
uv run python -m scripts.run_benchmark --split train
```
Reports are written in both JSON and Markdown to `datasets/benchmarks/`.

---

## 4. Configuration Reference (`.env`)
See `.env.example`:
- `ARAV_DATABASE_URL`: defaults to `sqlite:///./data/arav.db`; set `postgresql+psycopg://...` for PostgreSQL.
- `ARAV_MAX_UPLOAD_MB`: upload byte limit (default `250`).
- `ARAV_API_KEY`: optional Bearer token for API authentication; leave empty for open local development.
- `ARAV_RATE_LIMIT_PER_MINUTE`: per-IP sliding-window limit (default `120`).
- `ARAV_LLM_PROVIDER` / `ARAV_LLM_API_KEY`: optional; ARAV operates 100% deterministically when unset.

---

## 5. Adding a New Scientific Engine or Agent
1. Define typed input/output schemas in `core/schemas/models.py`.
2. Implement deterministic computation in `core/<subsystem>/engine.py` with explicit random seeds.
3. Add a specialist agent subclass of `BaseResearchAgent` in `agents/registry.py` with restricted `allowed_tools`.
4. Register the node in `orchestration/workflow.py` (`AutonomousOrchestrator._build_graph`).
5. Expose typed FastAPI routes in `apps/api/main.py` and add tests in `tests/`.
