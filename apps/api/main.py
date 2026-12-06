"""ARAV FastAPI Backend — REST API for all 7 scientific engines, autonomous investigations, and ARAV-Bench."""

from __future__ import annotations

import json
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from core.benchmarking.suite import run_arav_benchmark
from core.causal.engine import HAS_DOWHY, run_causal_analysis
from core.config import AravSettings, get_settings
from core.eda.engine import run_autonomous_eda
from core.hypothesis.engine import discover_hypotheses
from core.ingestion.loader import (
    IngestionError,
    ingest_dataset_file,
    ingest_uploaded_bytes,
    load_bounded_pandas,
    preview_parquet_rows,
)
from core.logging import configure_logging
from core.modeling.engine import HAS_LGBM, HAS_XGB, run_predictive_modeling
from core.profiling.profiler import profile_dataset
from core.schemas.models import (
    BenchmarkReport,
    DatasetMetadata,
    DatasetProfile,
    EDAReport,
    HypothesisRecord,
    InvestigationRecord,
    ResearchReport,
    StatisticalExperimentRecord,
)
from core.statistics.engine import (
    auto_test_relationship,
    compare_multiple_groups,
    compare_two_groups,
    run_bayesian_proportion_or_mean,
    run_regression_analysis,
    test_categorical_association,
    test_correlation,
)
from core.storage.database import DatabaseManager, get_db
from core.verification.engine import verify_hypothesis
from orchestration.workflow import AutonomousOrchestrator
from scripts.generate_sample_datasets import generate_ecommerce_customer_behavior

# ---------------- Request DTOs ----------------


class InvestigationRequest(BaseModel):
    dataset_id: str
    objective: str = Field(
        default="Investigate this dataset and discover statistically meaningful patterns explaining key outcomes.",
        min_length=5,
        max_length=1000,
    )
    target_column: str | None = None
    treatment_column: str | None = None
    seed: int = 42
    run_sync: bool = True


class HypothesisRunRequest(BaseModel):
    objective: str = "Discover statistically meaningful patterns and segment relationships."
    target_column: str | None = None
    max_hypotheses: int = Field(default=10, ge=1, le=20)
    alpha: float = Field(default=0.05, gt=0.0001, lt=0.5)
    seed: int = 42


class StatisticalTestRequest(BaseModel):
    dataset_id: str
    test_type: str = Field(
        default="auto",
        description="auto | correlation | two_group | multi_group | categorical | regression | bayesian",
    )
    predictor: str
    outcome: str
    moderator: str | None = None
    covariates: list[str] = Field(default_factory=list)
    seed: int = 42


class CausalRequest(BaseModel):
    dataset_id: str
    treatment: str
    outcome: str
    research_question: str | None = None
    confounders: list[str] | None = None
    mediators: list[str] | None = None
    colliders: list[str] | None = None
    time_column: str | None = None
    post_cutoff: str | float | int | None = None
    seed: int = 42


class ModelingRequest(BaseModel):
    dataset_id: str
    target_column: str | None = None
    task_type: str | None = None  # classification | regression | clustering | anomaly_detection | forecasting
    time_column: str | None = None
    exclude_leakage: bool = True
    seed: int = 42


class BenchmarkRunRequest(BaseModel):
    split: str = Field(default="held_out_eval", pattern="^(train|dev|held_out_eval)$")
    seed_offset: int = 0


# ---------------- App Factory ----------------


def create_app(
    settings_override: AravSettings | None = None,
    db_override: DatabaseManager | None = None,
) -> FastAPI:
    cfg = settings_override or get_settings()
    cfg.ensure_directories()
    configure_logging(cfg.log_level)
    db = db_override or get_db(cfg.database_url)
    orchestrator = AutonomousOrchestrator(db=db)

    app = FastAPI(
        title="ARAV — Autonomous Research & Analytical Vision API",
        version="0.1.0",
        description="Autonomous Data Science, Statistical Discovery, Causal Inference & Scientific Verification Platform.",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Sliding-window in-memory rate limiter + optional API-key authentication
    rate_buckets: dict[str, deque[float]] = defaultdict(deque)

    async def security_guard(request: Request) -> None:
        if cfg.api_key:
            auth = request.headers.get("Authorization", "")
            token = auth.removeprefix("Bearer ").strip() if auth.startswith("Bearer ") else ""
            if token != cfg.api_key:
                raise HTTPException(status_code=401, detail="Invalid or missing API key.")
        client_ip = request.client.host if request.client else "local"
        now = time.monotonic()
        bucket = rate_buckets[client_ip]
        while bucket and now - bucket[0] > 60.0:
            bucket.popleft()
        if len(bucket) >= cfg.rate_limit_per_minute:
            raise HTTPException(status_code=429, detail="Rate limit exceeded. Retry shortly.")
        bucket.append(now)

    def _require_dataset(dataset_id: str) -> DatasetMetadata:
        row = db.get_dataset(dataset_id)
        if not row:
            raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
        return DatasetMetadata(
            dataset_id=row.dataset_id,
            name=row.name,
            original_filename=row.original_filename,
            file_format=row.file_format,
            file_size_bytes=row.file_size_bytes,
            sha256=row.sha256,
            fingerprint_engine=row.fingerprint_engine,
            parquet_path=row.parquet_path,
            row_count=row.row_count,
            column_count=row.column_count,
            created_at=row.created_at,
            description=row.description,
        )

    def _get_or_compute_profile(meta: DatasetMetadata) -> DatasetProfile:
        art = db.get_latest_artifact("profile", dataset_id=meta.dataset_id)
        if art:
            return DatasetProfile.model_validate_json(art.payload_json)
        prof = profile_dataset(meta.dataset_id, meta.parquet_path)
        db.save_artifact(
            artifact_id=f"prof_{meta.dataset_id}",
            artifact_type="profile",
            dataset_id=meta.dataset_id,
            status="completed",
            payload_json=prof.model_dump_json(),
        )
        return prof

    # ---------------- 1. Health & Overview ----------------

    @app.get("/api/v1/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "ARAV",
            "version": "0.1.0",
            "mode": "llm_assisted" if cfg.llm_enabled else "deterministic",
            "engines": {
                "rust_kernel_available": cfg.rust_kernel_path.exists(),
                "dowhy_available": HAS_DOWHY,
                "xgboost_available": HAS_XGB,
                "lightgbm_available": HAS_LGBM,
                "database": "postgresql" if cfg.database_url.startswith("postgresql") else "sqlite",
            },
        }

    @app.get("/api/v1/overview", dependencies=[Depends(security_guard)])
    def overview() -> dict[str, Any]:
        counts = db.get_overview_counts()
        recent_audit = [
            {
                "id": a.id,
                "event_type": a.event_type,
                "actor": a.actor,
                "entity_id": a.entity_id,
                "detail": json.loads(a.detail_json),
                "created_at": a.created_at.isoformat(),
            }
            for a in db.list_audit_logs(limit=15)
        ]
        recent_invs = [
            json.loads(r.payload_json) for r in db.list_artifacts("investigation", limit=6)
        ]
        return {
            "metrics": counts,
            "recent_activity": recent_audit,
            "recent_investigations": recent_invs,
        }

    # ---------------- 2. Datasets & System A/B ----------------

    @app.post("/api/v1/datasets/upload", dependencies=[Depends(security_guard)])
    async def upload_dataset(
        file: UploadFile = File(...),
        name: str | None = Form(default=None),
        description: str | None = Form(default=None),
    ) -> dict[str, Any]:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Missing uploaded filename.")
        content = await file.read()
        try:
            meta = ingest_uploaded_bytes(
                content, file.filename, name=name, description=description, settings=cfg
            )
        except IngestionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        db.save_dataset(meta.model_dump())
        prof = profile_dataset(meta.dataset_id, meta.parquet_path)
        db.save_artifact(
            artifact_id=f"prof_{meta.dataset_id}",
            artifact_type="profile",
            dataset_id=meta.dataset_id,
            status="completed",
            payload_json=prof.model_dump_json(),
        )
        db.log_audit(
            event_type="dataset_uploaded",
            actor="api_user",
            entity_id=meta.dataset_id,
            detail_json=json.dumps(
                {
                    "name": meta.name,
                    "rows": meta.row_count,
                    "columns": meta.column_count,
                    "quality_score": prof.quality.overall_score,
                }
            ),
        )
        return {"dataset": meta.model_dump(mode="json"), "profile": prof.model_dump(mode="json")}

    @app.post("/api/v1/datasets/load-sample", dependencies=[Depends(security_guard)])
    def load_sample_dataset() -> dict[str, Any]:
        sample_path = Path("datasets/samples/ecommerce_customer_behavior.csv")
        if not sample_path.exists():
            generate_ecommerce_customer_behavior(sample_path)
        meta = ingest_dataset_file(
            sample_path,
            original_filename="ecommerce_customer_behavior.csv",
            name="E-Commerce Customer Behavior (Synthetic Demo DGP)",
            description=(
                "Synthetic demonstration dataset with documented structural causal DGP, regime shift, "
                "heterogeneous discount moderation, duplicates, outliers, and a deliberate target-leakage test column."
            ),
            settings=cfg,
        )
        db.save_dataset(meta.model_dump())
        prof = profile_dataset(meta.dataset_id, meta.parquet_path)
        db.save_artifact(
            artifact_id=f"prof_{meta.dataset_id}",
            artifact_type="profile",
            dataset_id=meta.dataset_id,
            status="completed",
            payload_json=prof.model_dump_json(),
        )
        db.log_audit(
            event_type="sample_dataset_loaded",
            actor="api_user",
            entity_id=meta.dataset_id,
            detail_json=json.dumps({"name": meta.name, "rows": meta.row_count}),
        )
        return {"dataset": meta.model_dump(mode="json"), "profile": prof.model_dump(mode="json")}

    @app.get("/api/v1/datasets", dependencies=[Depends(security_guard)])
    def list_datasets() -> dict[str, Any]:
        rows = db.list_datasets()
        items = []
        for r in rows:
            prof_art = db.get_latest_artifact("profile", dataset_id=r.dataset_id)
            quality_score = None
            leakage_count = 0
            if prof_art:
                p_dict = json.loads(prof_art.payload_json)
                quality_score = p_dict.get("quality", {}).get("overall_score")
                leakage_count = len(p_dict.get("leakage_warnings", []))
            items.append(
                {
                    "dataset_id": r.dataset_id,
                    "name": r.name,
                    "original_filename": r.original_filename,
                    "file_format": r.file_format,
                    "file_size_bytes": r.file_size_bytes,
                    "sha256": r.sha256,
                    "fingerprint_engine": r.fingerprint_engine,
                    "row_count": r.row_count,
                    "column_count": r.column_count,
                    "description": r.description,
                    "created_at": r.created_at.isoformat(),
                    "quality_score": quality_score,
                    "leakage_warnings": leakage_count,
                }
            )
        return {"datasets": items}

    @app.get("/api/v1/datasets/{dataset_id}", dependencies=[Depends(security_guard)])
    def get_dataset_detail(dataset_id: str) -> dict[str, Any]:
        meta = _require_dataset(dataset_id)
        prof = _get_or_compute_profile(meta)
        eda_art = db.get_latest_artifact("eda", dataset_id=dataset_id)
        return {
            "dataset": meta.model_dump(mode="json"),
            "profile": prof.model_dump(mode="json"),
            "eda": json.loads(eda_art.payload_json) if eda_art else None,
        }

    @app.get("/api/v1/datasets/{dataset_id}/preview", dependencies=[Depends(security_guard)])
    def preview_dataset(
        dataset_id: str,
        limit: int = Query(default=25, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> dict[str, Any]:
        meta = _require_dataset(dataset_id)
        return preview_parquet_rows(meta.parquet_path, limit=limit, offset=offset)

    @app.post("/api/v1/datasets/{dataset_id}/eda", dependencies=[Depends(security_guard)])
    def trigger_eda(dataset_id: str, seed: int = 42) -> dict[str, Any]:
        meta = _require_dataset(dataset_id)
        prof = _get_or_compute_profile(meta)
        eda = run_autonomous_eda(dataset_id, meta.parquet_path, prof, seed=seed)
        db.save_artifact(
            artifact_id=f"eda_{dataset_id}",
            artifact_type="eda",
            dataset_id=dataset_id,
            status="completed",
            payload_json=eda.model_dump_json(),
        )
        return eda.model_dump(mode="json")

    @app.get("/api/v1/datasets/{dataset_id}/eda", dependencies=[Depends(security_guard)])
    def get_eda(dataset_id: str) -> dict[str, Any]:
        _require_dataset(dataset_id)
        art = db.get_latest_artifact("eda", dataset_id=dataset_id)
        if not art:
            raise HTTPException(status_code=404, detail="EDA has not been executed for this dataset yet.")
        return json.loads(art.payload_json)

    # ---------------- 3. Autonomous Investigations (Discovery Lab) ----------------

    @app.post("/api/v1/investigations", dependencies=[Depends(security_guard)])
    def start_investigation(
        req: InvestigationRequest, background_tasks: BackgroundTasks
    ) -> dict[str, Any]:
        meta = _require_dataset(req.dataset_id)
        inv_id = f"inv_{uuid.uuid4().hex[:10]}"
        if req.run_sync:
            rec = orchestrator.run_investigation(
                dataset_meta=meta,
                objective=req.objective,
                target_column=req.target_column,
                treatment_column=req.treatment_column,
                seed=req.seed,
                investigation_id=inv_id,
            )
            return rec.model_dump(mode="json")

        queued = InvestigationRecord(
            investigation_id=inv_id,
            dataset_id=meta.dataset_id,
            objective=req.objective,
            target_column=req.target_column,
            treatment_column=req.treatment_column,
            status="queued",
            mode="llm_assisted" if cfg.llm_enabled else "deterministic",
        )
        db.save_artifact(
            artifact_id=inv_id,
            artifact_type="investigation",
            dataset_id=meta.dataset_id,
            investigation_id=inv_id,
            status="queued",
            payload_json=queued.model_dump_json(),
        )
        background_tasks.add_task(
            orchestrator.run_investigation,
            meta,
            req.objective,
            req.target_column,
            req.treatment_column,
            req.seed,
            inv_id,
        )
        return queued.model_dump(mode="json")

    @app.get("/api/v1/investigations", dependencies=[Depends(security_guard)])
    def list_investigations(dataset_id: str | None = None) -> dict[str, Any]:
        rows = db.list_artifacts("investigation", dataset_id=dataset_id, limit=50)
        return {"investigations": [json.loads(r.payload_json) for r in rows]}

    @app.get("/api/v1/investigations/{investigation_id}", dependencies=[Depends(security_guard)])
    def get_investigation(investigation_id: str) -> dict[str, Any]:
        row = db.get_artifact(investigation_id)
        if not row or row.artifact_type != "investigation":
            raise HTTPException(status_code=404, detail="Investigation not found.")
        return json.loads(row.payload_json)

    # ---------------- 4. Hypotheses (System C) ----------------

    @app.get("/api/v1/hypotheses", dependencies=[Depends(security_guard)])
    def list_hypotheses(
        dataset_id: str | None = None, investigation_id: str | None = None
    ) -> dict[str, Any]:
        rows = db.list_artifacts(
            "hypothesis", dataset_id=dataset_id, investigation_id=investigation_id, limit=100
        )
        hyps = [json.loads(r.payload_json) for r in rows]
        hyps.sort(key=lambda h: h.get("ranking", {}).get("composite_score", 0.0), reverse=True)
        return {"hypotheses": hyps}

    @app.post("/api/v1/datasets/{dataset_id}/hypotheses", dependencies=[Depends(security_guard)])
    def run_hypothesis_discovery(dataset_id: str, req: HypothesisRunRequest) -> dict[str, Any]:
        meta = _require_dataset(dataset_id)
        prof = _get_or_compute_profile(meta)
        eda_art = db.get_latest_artifact("eda", dataset_id=dataset_id)
        eda = (
            EDAReport.model_validate_json(eda_art.payload_json)
            if eda_art
            else run_autonomous_eda(dataset_id, meta.parquet_path, prof, seed=req.seed)
        )
        disc, exps = discover_hypotheses(
            dataset_id=dataset_id,
            parquet_path=meta.parquet_path,
            profile=prof,
            eda=eda,
            objective=req.objective,
            target_column=req.target_column,
            max_hypotheses=req.max_hypotheses,
            alpha=req.alpha,
            seed=req.seed,
        )
        for e in exps:
            db.save_artifact(
                e.experiment_id, "statistical_experiment", e.model_dump_json(), dataset_id=dataset_id, status="completed"
            )
        for h in disc.hypotheses:
            db.save_artifact(
                h.hypothesis_id,
                "hypothesis",
                h.model_dump_json(),
                dataset_id=dataset_id,
                status=h.validation_status.value,
            )
        return disc.model_dump(mode="json")

    # ---------------- 5. Statistical Research (System D) ----------------

    @app.get("/api/v1/statistics/experiments", dependencies=[Depends(security_guard)])
    def list_stat_experiments(dataset_id: str | None = None) -> dict[str, Any]:
        rows = db.list_artifacts("statistical_experiment", dataset_id=dataset_id, limit=100)
        return {"experiments": [json.loads(r.payload_json) for r in rows]}

    @app.post("/api/v1/statistics/run", dependencies=[Depends(security_guard)])
    def run_statistical_test(req: StatisticalTestRequest) -> dict[str, Any]:
        meta = _require_dataset(req.dataset_id)
        df, _, _ = load_bounded_pandas(meta.parquet_path, max_rows=cfg.max_eda_sample_rows, seed=req.seed)
        for col in [req.predictor, req.outcome]:
            if col not in df.columns:
                raise HTTPException(status_code=400, detail=f"Column '{col}' not found in dataset.")
        try:
            t = req.test_type.lower()
            if t == "correlation":
                exp = test_correlation(df, req.predictor, req.outcome, meta.dataset_id, seed=req.seed)
            elif t == "two_group":
                exp = compare_two_groups(df, req.predictor, req.outcome, meta.dataset_id, seed=req.seed)
            elif t == "multi_group":
                exp = compare_multiple_groups(df, req.predictor, req.outcome, meta.dataset_id, seed=req.seed)
            elif t == "categorical":
                exp = test_categorical_association(df, req.predictor, req.outcome, meta.dataset_id, seed=req.seed)
            elif t == "regression":
                preds = [req.predictor] + [c for c in req.covariates if c in df.columns and c != req.outcome]
                exp = run_regression_analysis(df, req.outcome, preds, meta.dataset_id, seed=req.seed)
            elif t == "bayesian":
                exp = run_bayesian_proportion_or_mean(
                    df, req.outcome, meta.dataset_id, group_col=req.predictor, seed=req.seed
                )
            else:
                exp = auto_test_relationship(
                    df,
                    req.predictor,
                    req.outcome,
                    meta.dataset_id,
                    moderator=req.moderator,
                    covariates=req.covariates or None,
                    seed=req.seed,
                )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        db.save_artifact(
            exp.experiment_id,
            "statistical_experiment",
            exp.model_dump_json(),
            dataset_id=meta.dataset_id,
            status="completed",
        )
        return exp.model_dump(mode="json")

    # ---------------- 6. Causal Intelligence (System E) ----------------

    @app.get("/api/v1/causal/analyses", dependencies=[Depends(security_guard)])
    def list_causal_analyses(dataset_id: str | None = None) -> dict[str, Any]:
        rows = db.list_artifacts("causal_analysis", dataset_id=dataset_id, limit=100)
        return {"analyses": [json.loads(r.payload_json) for r in rows]}

    @app.post("/api/v1/causal/analyze", dependencies=[Depends(security_guard)])
    def run_causal_endpoint(req: CausalRequest) -> dict[str, Any]:
        meta = _require_dataset(req.dataset_id)
        prof = _get_or_compute_profile(meta)
        df, _, _ = load_bounded_pandas(meta.parquet_path, max_rows=cfg.max_eda_sample_rows, seed=req.seed)
        if req.treatment not in df.columns or req.outcome not in df.columns:
            raise HTTPException(status_code=400, detail="Treatment or outcome column not found in dataset.")
        res = run_causal_analysis(
            dataset_id=meta.dataset_id,
            df=df,
            treatment=req.treatment,
            outcome=req.outcome,
            profile=prof,
            research_question=req.research_question,
            confounders=req.confounders,
            mediators=req.mediators,
            colliders=req.colliders,
            time_col=req.time_column,
            post_cutoff=req.post_cutoff,
            seed=req.seed,
        )
        db.save_artifact(
            res.analysis_id,
            "causal_analysis",
            res.model_dump_json(),
            dataset_id=meta.dataset_id,
            status=res.epistemic_level.value,
        )
        return res.model_dump(mode="json")

    # ---------------- 7. Predictive Modeling (System F) ----------------

    @app.get("/api/v1/modeling/runs", dependencies=[Depends(security_guard)])
    def list_modeling_runs(dataset_id: str | None = None) -> dict[str, Any]:
        rows = db.list_artifacts("modeling_run", dataset_id=dataset_id, limit=100)
        return {"runs": [json.loads(r.payload_json) for r in rows]}

    @app.post("/api/v1/modeling/train", dependencies=[Depends(security_guard)])
    def train_models_endpoint(req: ModelingRequest) -> dict[str, Any]:
        meta = _require_dataset(req.dataset_id)
        prof = _get_or_compute_profile(meta)
        df, _, _ = load_bounded_pandas(meta.parquet_path, max_rows=cfg.max_modeling_sample_rows, seed=req.seed)
        try:
            res = run_predictive_modeling(
                dataset_id=meta.dataset_id,
                df=df,
                profile=prof,
                target_column=req.target_column,
                task_type=req.task_type,
                time_column=req.time_column,
                exclude_leakage=req.exclude_leakage,
                seed=req.seed,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        db.save_artifact(
            res.run_id, "modeling_run", res.model_dump_json(), dataset_id=meta.dataset_id, status="completed"
        )
        return res.model_dump(mode="json")

    # ---------------- 8. Verification Center (System G) ----------------

    @app.get("/api/v1/verifications", dependencies=[Depends(security_guard)])
    def list_verifications(
        dataset_id: str | None = None,
        investigation_id: str | None = None,
        limit: int = Query(default=50, ge=1, le=200),
    ) -> dict[str, Any]:
        rows = db.list_artifacts(
            "verification", dataset_id=dataset_id, investigation_id=investigation_id, limit=limit
        )
        return {"verifications": [json.loads(r.payload_json) for r in rows]}

    @app.post("/api/v1/verifications/hypothesis/{hypothesis_id}", dependencies=[Depends(security_guard)])
    def verify_hypothesis_endpoint(hypothesis_id: str, seed: int = 42) -> dict[str, Any]:
        h_art = db.get_artifact(hypothesis_id)
        if not h_art or h_art.artifact_type != "hypothesis":
            raise HTTPException(status_code=404, detail="Hypothesis not found.")
        hyp = HypothesisRecord.model_validate_json(h_art.payload_json)
        meta = _require_dataset(hyp.dataset_id)
        prof = _get_or_compute_profile(meta)
        df, _, _ = load_bounded_pandas(meta.parquet_path, max_rows=cfg.max_eda_sample_rows, seed=seed)

        exp = None
        if hyp.experiment_ids:
            e_art = db.get_artifact(hyp.experiment_ids[0])
            if e_art:
                exp = StatisticalExperimentRecord.model_validate_json(e_art.payload_json)

        ver = verify_hypothesis(df, prof, hyp, exp, seed=seed)
        hyp.validation_status = ver.status
        db.save_artifact(
            hyp.hypothesis_id,
            "hypothesis",
            hyp.model_dump_json(),
            dataset_id=hyp.dataset_id,
            investigation_id=hyp.investigation_id,
            status=hyp.validation_status.value,
        )
        db.save_artifact(
            ver.verification_id,
            "verification",
            ver.model_dump_json(),
            dataset_id=hyp.dataset_id,
            investigation_id=hyp.investigation_id,
            status=ver.status.value,
        )
        return ver.model_dump(mode="json")

    # ---------------- 9. Unified Experiments Registry ----------------

    @app.get("/api/v1/experiments", dependencies=[Depends(security_guard)])
    def list_all_experiments(dataset_id: str | None = None) -> dict[str, Any]:
        stats_rows = db.list_artifacts("statistical_experiment", dataset_id=dataset_id, limit=50)
        mdl_rows = db.list_artifacts("modeling_run", dataset_id=dataset_id, limit=50)
        causal_rows = db.list_artifacts("causal_analysis", dataset_id=dataset_id, limit=50)
        return {
            "statistical_experiments": [json.loads(r.payload_json) for r in stats_rows],
            "modeling_runs": [json.loads(r.payload_json) for r in mdl_rows],
            "causal_analyses": [json.loads(r.payload_json) for r in causal_rows],
        }

    # ---------------- 10. ARAV-Bench ----------------

    @app.get("/api/v1/benchmarks", dependencies=[Depends(security_guard)])
    def list_benchmarks() -> dict[str, Any]:
        rows = db.list_artifacts("benchmark", limit=20)
        return {"benchmarks": [json.loads(r.payload_json) for r in rows]}

    @app.post("/api/v1/benchmarks/run", dependencies=[Depends(security_guard)])
    def run_benchmark_endpoint(req: BenchmarkRunRequest) -> dict[str, Any]:
        report: BenchmarkReport = run_arav_benchmark(split=req.split, seed_offset=req.seed_offset)
        db.save_artifact(
            artifact_id=report.benchmark_run_id,
            artifact_type="benchmark",
            status="completed",
            payload_json=report.model_dump_json(),
        )
        db.log_audit(
            event_type="benchmark_completed",
            actor="ARAV-Bench",
            entity_id=report.benchmark_run_id,
            detail_json=json.dumps(
                {
                    "split": req.split,
                    "arav_score": report.overall_arav_score,
                    "baseline_score": report.overall_baseline_score,
                }
            ),
        )
        return report.model_dump(mode="json")

    # ---------------- 11. Research Reports ----------------

    @app.get("/api/v1/reports", dependencies=[Depends(security_guard)])
    def list_reports(
        dataset_id: str | None = None,
        limit: int = Query(default=25, ge=1, le=100),
        include_markdown: bool = Query(default=False),
    ) -> dict[str, Any]:
        rows = db.list_artifacts("research_report", dataset_id=dataset_id, limit=limit)
        reports = []
        for r in rows:
            item = json.loads(r.payload_json)
            if not include_markdown:
                item.pop("markdown_content", None)
                item.pop("model_evaluation", None)
                item.pop("statistical_results", None)
            reports.append(item)
        return {"reports": reports}

    @app.get("/api/v1/reports/{report_id}", dependencies=[Depends(security_guard)])
    def get_report(report_id: str) -> dict[str, Any]:
        row = db.get_artifact(report_id)
        if not row or row.artifact_type != "research_report":
            raise HTTPException(status_code=404, detail="Report not found.")
        return json.loads(row.payload_json)

    @app.get("/api/v1/reports/{report_id}/markdown", dependencies=[Depends(security_guard)])
    def download_report_markdown(report_id: str) -> PlainTextResponse:
        row = db.get_artifact(report_id)
        if not row or row.artifact_type != "research_report":
            raise HTTPException(status_code=404, detail="Report not found.")
        rep = ResearchReport.model_validate_json(row.payload_json)
        return PlainTextResponse(content=rep.markdown_content, media_type="text/markdown")

    # ---------------- 12. System Settings ----------------

    @app.get("/api/v1/settings", dependencies=[Depends(security_guard)])
    def get_system_settings() -> dict[str, Any]:
        return {
            "environment": cfg.env,
            "execution_mode": "llm_assisted" if cfg.llm_enabled else "deterministic_non_llm",
            "llm_provider": cfg.llm_provider if cfg.llm_enabled else "none",
            "llm_model": cfg.llm_model if cfg.llm_enabled else None,
            "max_upload_mb": cfg.max_upload_mb,
            "rate_limit_per_minute": cfg.rate_limit_per_minute,
            "auth_required": bool(cfg.api_key),
            "default_random_seed": cfg.default_random_seed,
            "max_eda_sample_rows": cfg.max_eda_sample_rows,
            "max_modeling_sample_rows": cfg.max_modeling_sample_rows,
            "database_backend": "postgresql" if cfg.database_url.startswith("postgresql") else "sqlite",
            "rust_kernel_available": cfg.rust_kernel_path.exists(),
            "dowhy_available": HAS_DOWHY,
            "xgboost_available": HAS_XGB,
            "lightgbm_available": HAS_LGBM,
            "security_controls": [
                "Untrusted upload extension allowlist (.csv, .parquet, .xlsx, .xls) & size enforcement",
                "UUID-isolated storage directories & SHA-256 fingerprinting",
                "Zero arbitrary code or unrestricted SQL execution by agents",
                "Raw dataset rows excluded from external LLM prompts",
                "Validation-only model selection & pre-training leakage guard",
            ],
        }

    return app


app = create_app()


def run_cli() -> None:
    import uvicorn

    uvicorn.run("apps.api.main:app", host="0.0.0.0", port=8000, reload=False)
