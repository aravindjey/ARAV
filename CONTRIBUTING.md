# Contributing to ARAV

Thank you for contributing to **ARAV (Autonomous Research & Analytical Vision)**.

## Engineering & Scientific Standards

1. **Deterministic Calculations:** All statistical, machine learning, causal, and verification computations must be executed by deterministic libraries with explicit random seeds. Never compute numbers through LLM text generation.
2. **Epistemic Rigor:** Clearly separate observational association, predictive power, and identified causal effects. Never present spurious correlations or untested assumptions as causal truth.
3. **Test-Driven Verification:** Every core module, API endpoint, and agent workflow must include unit or integration tests in `tests/`. Never weaken assertions to hide a failure.
4. **No Mock Data in Production Paths:** Synthetic data is strictly for tests, clearly labelled demos, and controlled `ARAV-Bench` scenarios with known data-generating processes.

## Development Workflow

```bash
# 1. Install Python dependencies (Python 3.12+)
uv sync --extra dev

# 2. Run linters, type checks, and tests
uv run ruff check .
uv run mypy core agents orchestration apps
uv run pytest

# 3. Build and test Rust kernel
cargo test --manifest-path rust/arav_kernel/Cargo.toml

# 4. Run frontend checks
cd apps/web && npm install && npm run build
```
