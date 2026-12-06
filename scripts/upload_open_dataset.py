"""Export a genuine open public dataset (UCI Breast Cancer Wisconsin Diagnostic) and upload it to live ARAV API."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
from sklearn.datasets import load_breast_cancer


def main() -> None:
    raw = load_breast_cancer(as_frame=True)
    df = raw.frame.copy()
    # Rename columns cleanly and make target explicit (1 = malignant, 0 = benign)
    df["malignant_diagnosis"] = (df["target"] == 0).astype(int)
    # Keep the 10 mean + 5 worst key morphological features + diagnosis for clean readability
    keep_cols = [
        "mean radius",
        "mean texture",
        "mean perimeter",
        "mean area",
        "mean smoothness",
        "mean compactness",
        "mean concavity",
        "mean concave points",
        "mean symmetry",
        "mean fractal dimension",
        "worst radius",
        "worst area",
        "worst concavity",
        "worst concave points",
        "malignant_diagnosis",
    ]
    out_df = df[keep_cols].copy()
    out_df.columns = [c.replace(" ", "_") for c in out_df.columns]

    out_path = Path("datasets/samples/uci_breast_cancer_diagnostic.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    api_base = "http://127.0.0.1:8000"
    with httpx.Client(timeout=180.0, trust_env=False) as client:
        with out_path.open("rb") as f:
            up = client.post(
                f"{api_base}/api/v1/datasets/upload",
                files={"file": (out_path.name, f, "text/csv")},
                data={
                    "name": "UCI Breast Cancer Wisconsin (Real Open Clinical Dataset)",
                    "description": (
                        "Real-world open clinical dataset (Street et al., 1993; UCI ML Repository) "
                        "containing digitized FNA cell nuclei morphology measurements across 569 breast mass biopsies."
                    ),
                },
            )
        up.raise_for_status()
        up_json = up.json()
        ds_id = up_json["dataset"]["dataset_id"]

        inv = client.post(
            f"{api_base}/api/v1/investigations",
            json={
                "dataset_id": ds_id,
                "objective": "Investigate which cell nucleus morphological characteristics most strongly explain malignant breast tumor diagnoses.",
                "target_column": "malignant_diagnosis",
                "treatment_column": "mean_concavity",
                "run_sync": True,
                "seed": 42,
            },
        )
        inv.raise_for_status()
        inv_json = inv.json()

        mdl = client.get(f"{api_base}/api/v1/modeling/runs?dataset_id={ds_id}").json()["runs"][0]
        vers = client.get(f"{api_base}/api/v1/verifications?dataset_id={ds_id}").json()["verifications"]
        v_counts: dict[str, int] = {}
        for v in vers:
            v_counts[v["status"]] = v_counts.get(v["status"], 0) + 1

        print(
            json.dumps(
                {
                    "csv_saved": str(out_path.resolve()),
                    "dataset_id": ds_id,
                    "rows": up_json["dataset"]["row_count"],
                    "columns": up_json["dataset"]["column_count"],
                    "quality_score": up_json["profile"]["quality"]["overall_score"],
                    "investigation_id": inv_json["investigation_id"],
                    "report_id": inv_json["report_id"],
                    "hypotheses": len(inv_json["hypothesis_ids"]),
                    "verifications": v_counts,
                    "best_model": mdl["best_model_name"],
                    "held_out_test_metrics": mdl["final_test_metrics"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
