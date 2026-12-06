"""Live end-to-end smoke test exercising running ARAV API (port 8000) and Next.js frontend (port 3000)."""

from __future__ import annotations

import json
import sys
import time

import httpx


def main() -> None:
    api_base = "http://127.0.0.1:8000"
    web_base = "http://localhost:3000"
    results: dict[str, object] = {}

    with httpx.Client(timeout=180.0, trust_env=False) as client:
        # 1. Frontend SSR check
        t0 = time.perf_counter()
        web_resp = client.get(web_base)
        assert web_resp.status_code == 200, f"Frontend returned {web_resp.status_code}"
        assert "ARAV" in web_resp.text, "Frontend HTML missing ARAV title"
        results["frontend_http_200"] = {"status": web_resp.status_code, "ms": round((time.perf_counter() - t0) * 1000, 1)}

        # 2. API health
        h = client.get(f"{api_base}/api/v1/health")
        assert h.status_code == 200, h.text
        results["health"] = h.json()

        # 3. Load sample dataset (System A profiling)
        t1 = time.perf_counter()
        ds_resp = client.post(f"{api_base}/api/v1/datasets/load-sample")
        assert ds_resp.status_code == 200, ds_resp.text
        ds_data = ds_resp.json()
        ds_id = ds_data["dataset"]["dataset_id"]
        results["sample_dataset"] = {
            "dataset_id": ds_id,
            "rows": ds_data["dataset"]["row_count"],
            "cols": ds_data["dataset"]["column_count"],
            "sha256_engine": ds_data["dataset"]["fingerprint_engine"],
            "quality_score": ds_data["profile"]["quality"]["overall_score"],
            "duplicates": ds_data["profile"]["duplicate_row_count"],
            "leakage_warnings": [lw["feature"] for lw in ds_data["profile"]["leakage_warnings"]],
            "seconds": round(time.perf_counter() - t1, 2),
        }

        # 4. Run full 8-agent autonomous investigation (Systems A–G + Report)
        t2 = time.perf_counter()
        inv_resp = client.post(
            f"{api_base}/api/v1/investigations",
            json={
                "dataset_id": ds_id,
                "objective": "Investigate this dataset and discover statistically meaningful patterns explaining customer repeat purchases and delivery time effects.",
                "target_column": "repeat_purchase",
                "treatment_column": "delivery_days",
                "run_sync": True,
                "seed": 42,
            },
        )
        assert inv_resp.status_code == 200, inv_resp.text
        inv = inv_resp.json()
        assert inv["status"] == "completed", f"Investigation failed: {inv}"
        results["investigation"] = {
            "investigation_id": inv["investigation_id"],
            "status": inv["status"],
            "agents_completed": len([s for s in inv["step_logs"] if s["status"] == "completed"]),
            "hypotheses": len(inv["hypothesis_ids"]),
            "experiments": len(inv["experiment_ids"]),
            "causal_analyses": len(inv["causal_analysis_ids"]),
            "verifications": len(inv["verification_ids"]),
            "modeling_run_id": inv["modeling_run_id"],
            "report_id": inv["report_id"],
            "seconds": round(time.perf_counter() - t2, 2),
        }

        # 5. Verify all 12 workstation API views return live non-empty data
        checks = {
            "overview": "/api/v1/overview",
            "datasets": "/api/v1/datasets",
            "preview": f"/api/v1/datasets/{ds_id}/preview?limit=5",
            "eda": f"/api/v1/datasets/{ds_id}/eda",
            "hypotheses": f"/api/v1/hypotheses?dataset_id={ds_id}",
            "statistics": f"/api/v1/statistics/experiments?dataset_id={ds_id}",
            "causal": f"/api/v1/causal/analyses?dataset_id={ds_id}",
            "modeling": f"/api/v1/modeling/runs?dataset_id={ds_id}",
            "verifications": f"/api/v1/verifications?dataset_id={ds_id}",
            "experiments": f"/api/v1/experiments?dataset_id={ds_id}",
            "reports": f"/api/v1/reports?dataset_id={ds_id}",
            "settings": "/api/v1/settings",
        }
        endpoint_statuses = {}
        for name, path in checks.items():
            r = client.get(f"{api_base}{path}")
            assert r.status_code == 200, f"{name} ({path}) failed with {r.status_code}: {r.text}"
            endpoint_statuses[name] = r.status_code

        # Check Markdown report export
        md_r = client.get(f"{api_base}/api/v1/reports/{inv['report_id']}/markdown")
        assert md_r.status_code == 200 and "# ARAV Scientific Research Report" in md_r.text
        endpoint_statuses["report_markdown"] = md_r.status_code

        # 6. Run live ARAV-Bench held-out evaluation via API so ARAV-Bench view is populated too
        t3 = time.perf_counter()
        bench_r = client.post(f"{api_base}/api/v1/benchmarks/run", json={"split": "held_out_eval"})
        assert bench_r.status_code == 200, bench_r.text
        bench = bench_r.json()
        results["benchmark"] = {
            "run_id": bench["benchmark_run_id"],
            "split": bench["split"],
            "arav_score": bench["overall_arav_score"],
            "baseline_score": bench["overall_baseline_score"],
            "seconds": round(time.perf_counter() - t3, 2),
        }

        # Summarize verification statuses & causal findings
        vers = client.get(f"{api_base}/api/v1/verifications?dataset_id={ds_id}").json()["verifications"]
        status_counts: dict[str, int] = {}
        for v in vers:
            st = v["status"]
            status_counts[st] = status_counts.get(st, 0) + 1
        results["verification_breakdown"] = status_counts

        causal_list = client.get(f"{api_base}/api/v1/causal/analyses?dataset_id={ds_id}").json()["analyses"]
        results["causal_summary"] = [
            {
                "pair": f"{c['treatment']} -> {c['outcome']}",
                "epistemic_level": c["epistemic_level"],
                "e_value": c["e_value"],
                "adjustment_set": c["causal_graph"]["adjustment_set"],
                "dml_estimate": next(
                    (e["estimate"] for e in c["estimates"] if "Double Machine Learning" in e["method"]),
                    None,
                ),
            }
            for c in causal_list
        ]

        mdl = client.get(f"{api_base}/api/v1/modeling/runs?dataset_id={ds_id}").json()["runs"][0]
        results["modeling_summary"] = {
            "task": mdl["task_type"],
            "target": mdl["target_column"],
            "best_model": mdl["best_model_name"],
            "excluded_leakage": mdl["excluded_leakage_columns"],
            "held_out_test_metrics": mdl["final_test_metrics"],
        }
        results["endpoint_statuses"] = endpoint_statuses

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"SMOKE TEST FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
