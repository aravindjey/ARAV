"""End-to-end integration tests for FastAPI backend + LangGraph 8-agent autonomous investigation."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from apps.api.main import create_app
from core.config import AravSettings
from core.storage.database import DatabaseManager
from scripts.generate_sample_datasets import generate_ecommerce_customer_behavior


def test_full_api_and_autonomous_investigation_e2e(tmp_path: Path):
    settings = AravSettings(
        env="test",
        data_dir=tmp_path / "data",
        database_url=f"sqlite:///{tmp_path / 'e2e.db'}",
        rust_kernel_path=Path("/Users/arav/Desktop/ARAV/rust/arav_kernel/target/release/arav_kernel"),
    )
    db = DatabaseManager(settings.database_url)
    app = create_app(settings_override=settings, db_override=db)
    client = TestClient(app)

    # 1. Health & settings
    h = client.get("/api/v1/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    # 2. Upload real CSV file
    csv_path = generate_ecommerce_customer_behavior(tmp_path / "ecom.csv", n_rows=450, seed=42)
    with csv_path.open("rb") as f:
        up = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("ecom.csv", f, "text/csv")},
            data={"name": "E2E Customer Study"},
        )
    assert up.status_code == 200, up.text
    payload = up.json()
    ds_id = payload["dataset"]["dataset_id"]
    assert payload["profile"]["duplicate_row_count"] == 8
    assert any(lw["feature"] == "post_order_retention_score" for lw in payload["profile"]["leakage_warnings"])

    # 3. Preview endpoint
    prev = client.get(f"/api/v1/datasets/{ds_id}/preview?limit=5")
    assert prev.status_code == 200
    assert len(prev.json()["rows"]) == 5

    # 4. Run full 8-agent autonomous investigation end-to-end
    inv_resp = client.post(
        "/api/v1/investigations",
        json={
            "dataset_id": ds_id,
            "objective": "Investigate drivers of repeat_purchase and impact of delivery_days.",
            "target_column": "repeat_purchase",
            "treatment_column": "delivery_days",
            "run_sync": True,
            "seed": 42,
        },
    )
    assert inv_resp.status_code == 200, inv_resp.text
    inv = inv_resp.json()
    assert inv["status"] == "completed"
    assert len(inv["step_logs"]) == 8
    assert all(s["status"] == "completed" for s in inv["step_logs"])
    assert len(inv["hypothesis_ids"]) >= 3
    assert len(inv["experiment_ids"]) >= 3
    assert len(inv["causal_analysis_ids"]) >= 1
    assert inv["modeling_run_id"] is not None
    assert len(inv["verification_ids"]) >= 3
    assert inv["report_id"] is not None

    # 5. Verify overview, hypotheses, causal, modeling, verifications, experiments, and markdown report endpoints
    ov = client.get("/api/v1/overview").json()
    assert ov["metrics"]["total_datasets"] == 1
    assert ov["metrics"]["completed_investigations"] == 1
    assert ov["metrics"]["discovered_hypotheses"] >= 3

    rep_md = client.get(f"/api/v1/reports/{inv['report_id']}/markdown")
    assert rep_md.status_code == 200
    assert "# ARAV Scientific Research Report" in rep_md.text
    assert "Reproducibility Manifest" in rep_md.text

    # 6. Explicit statistical test endpoint
    st = client.post(
        "/api/v1/statistics/run",
        json={
            "dataset_id": ds_id,
            "test_type": "correlation",
            "predictor": "delivery_days",
            "outcome": "customer_satisfaction",
        },
    )
    assert st.status_code == 200
    assert st.json()["p_value"] < 0.001
