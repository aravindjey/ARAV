"""Autonomous Investigation Orchestrator built with LangGraph StateGraph + per-step live checkpointing & parallel execution."""

from __future__ import annotations

import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agents.registry import (
    CausalResearchAgent,
    DatasetAnalystAgent,
    EDAAgent,
    HypothesisResearcherAgent,
    PredictiveModelingAgent,
    ResearchReportAgent,
    StatisticalAnalystAgent,
    VerificationAgent,
    load_agent_dataframe,
)
from core.config import get_settings
from core.schemas.models import (
    AgentStepLog,
    CausalAnalysisResult,
    DatasetMetadata,
    DatasetProfile,
    EDAReport,
    HypothesisDiscoveryResult,
    InvestigationRecord,
    PredictiveModelingResult,
    ResearchReport,
    StatisticalExperimentRecord,
    VerificationResult,
)
from core.storage.database import DatabaseManager, get_db


class InvestigationGraphState(TypedDict, total=False):
    investigation_id: str
    record: InvestigationRecord
    dataset_meta: DatasetMetadata
    objective: str
    target_column: str | None
    treatment_column: str | None
    seed: int
    df: Any
    profile: DatasetProfile | None
    eda: EDAReport | None
    hypothesis_result: HypothesisDiscoveryResult | None
    experiments: list[StatisticalExperimentRecord]
    causal_results: list[CausalAnalysisResult]
    modeling_result: PredictiveModelingResult | None
    verifications: list[VerificationResult]
    report: ResearchReport | None
    step_logs: list[AgentStepLog]
    error: str | None


class AutonomousOrchestrator:
    """Central LangGraph orchestration engine executing ARAV's 8-agent scientific pipeline."""

    def __init__(self, db: DatabaseManager | None = None) -> None:
        self.db = db or get_db()
        self.dataset_agent = DatasetAnalystAgent()
        self.eda_agent = EDAAgent()
        self.hyp_agent = HypothesisResearcherAgent()
        self.stat_agent = StatisticalAnalystAgent()
        self.causal_agent = CausalResearchAgent()
        self.model_agent = PredictiveModelingAgent()
        self.verify_agent = VerificationAgent()
        self.report_agent = ResearchReportAgent()
        self._graph = self._build_graph()

    def _checkpoint(self, record: InvestigationRecord) -> None:
        self.db.save_artifact(
            artifact_id=record.investigation_id,
            artifact_type="investigation",
            dataset_id=record.dataset_id,
            investigation_id=record.investigation_id,
            status=record.status,
            payload_json=record.model_dump_json(),
        )

    def _checkpoint_progress(
        self, state: InvestigationGraphState, logs: list[AgentStepLog]
    ) -> None:
        rec = state.get("record")
        if rec is not None:
            rec.step_logs = logs
            self._checkpoint(rec)

    def _build_graph(self) -> Any:
        builder = StateGraph(InvestigationGraphState)

        def node_profile(state: InvestigationGraphState) -> InvestigationGraphState:
            meta = state["dataset_meta"]
            profile, log = self.dataset_agent.run(1, meta, seed=state["seed"])
            logs = list(state.get("step_logs", [])) + [log]
            if profile:
                self.db.save_artifact(
                    artifact_id=f"prof_{meta.dataset_id}",
                    artifact_type="profile",
                    dataset_id=meta.dataset_id,
                    investigation_id=state["investigation_id"],
                    status="completed",
                    payload_json=profile.model_dump_json(),
                )
            self._checkpoint_progress(state, logs)
            df = load_agent_dataframe(meta.parquet_path, seed=state["seed"])
            return {"profile": profile, "df": df, "step_logs": logs}

        def node_eda(state: InvestigationGraphState) -> InvestigationGraphState:
            meta = state["dataset_meta"]
            profile = state.get("profile")
            if not profile:
                return {"error": "Profiling failed; cannot run EDA."}
            eda, log = self.eda_agent.run(2, meta, profile, seed=state["seed"])
            logs = list(state.get("step_logs", [])) + [log]
            if eda:
                self.db.save_artifact(
                    artifact_id=f"eda_{meta.dataset_id}",
                    artifact_type="eda",
                    dataset_id=meta.dataset_id,
                    investigation_id=state["investigation_id"],
                    status="completed",
                    payload_json=eda.model_dump_json(),
                )
            self._checkpoint_progress(state, logs)
            return {"eda": eda, "step_logs": logs}

        def node_hypotheses(state: InvestigationGraphState) -> InvestigationGraphState:
            meta = state["dataset_meta"]
            profile, eda = state.get("profile"), state.get("eda")
            if not profile or not eda:
                return {"error": "Missing profile or EDA for hypothesis discovery."}
            out, log = self.hyp_agent.run(
                3,
                meta,
                profile,
                eda,
                state["objective"],
                state.get("target_column"),
                state["investigation_id"],
                seed=state["seed"],
            )
            logs = list(state.get("step_logs", [])) + [log]
            self._checkpoint_progress(state, logs)
            if not out:
                return {"hypothesis_result": None, "experiments": [], "step_logs": logs}
            disc, exps = out
            return {"hypothesis_result": disc, "experiments": exps, "step_logs": logs}

        def node_statistics(state: InvestigationGraphState) -> InvestigationGraphState:
            meta = state["dataset_meta"]
            profile = state.get("profile")
            if not profile:
                return {}
            existing = list(state.get("experiments", []))
            extra, log = self.stat_agent.run(
                4, meta, state["df"], profile, state.get("target_column"), existing, seed=state["seed"]
            )
            logs = list(state.get("step_logs", [])) + [log]
            all_exps = existing + (extra or [])
            for exp in all_exps:
                self.db.save_artifact(
                    artifact_id=exp.experiment_id,
                    artifact_type="statistical_experiment",
                    dataset_id=meta.dataset_id,
                    investigation_id=state["investigation_id"],
                    status="completed",
                    payload_json=exp.model_dump_json(),
                )
            self._checkpoint_progress(state, logs)
            return {"experiments": all_exps, "step_logs": logs}

        def node_causal_and_modeling(state: InvestigationGraphState) -> InvestigationGraphState:
            """Execute independent Causal Research (Step 5) and Predictive Modeling (Step 6) concurrently."""
            meta = state["dataset_meta"]
            profile = state.get("profile")
            hyp_res = state.get("hypothesis_result")
            if not profile:
                return {}
            hyps = hyp_res.hypotheses if hyp_res else []
            df = state["df"]
            target_col = state.get("target_column")
            treat_col = state.get("treatment_column")
            seed = state["seed"]

            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_causal = pool.submit(
                    self.causal_agent.run, 5, meta, df, profile, hyps, target_col, treat_col, seed
                )
                fut_model = pool.submit(
                    self.model_agent.run, 6, meta, df, profile, target_col, seed
                )
                causal_list, causal_log = fut_causal.result()
                mdl, mdl_log = fut_model.result()

            logs = list(state.get("step_logs", [])) + [causal_log, mdl_log]
            results = causal_list or []
            for c in results:
                self.db.save_artifact(
                    artifact_id=c.analysis_id,
                    artifact_type="causal_analysis",
                    dataset_id=meta.dataset_id,
                    investigation_id=state["investigation_id"],
                    status=c.epistemic_level.value,
                    payload_json=c.model_dump_json(),
                )
            if mdl:
                self.db.save_artifact(
                    artifact_id=mdl.run_id,
                    artifact_type="modeling_run",
                    dataset_id=meta.dataset_id,
                    investigation_id=state["investigation_id"],
                    status="completed",
                    payload_json=mdl.model_dump_json(),
                )
            self._checkpoint_progress(state, logs)
            return {"causal_results": results, "modeling_result": mdl, "step_logs": logs}

        def node_verification(state: InvestigationGraphState) -> InvestigationGraphState:
            meta = state["dataset_meta"]
            profile = state.get("profile")
            hyp_res = state.get("hypothesis_result")
            if not profile:
                return {}
            hyps = hyp_res.hypotheses if hyp_res else []
            vers, log = self.verify_agent.run(
                7,
                state["df"],
                profile,
                hyps,
                state.get("experiments", []),
                state.get("causal_results", []),
                seed=state["seed"],
            )
            logs = list(state.get("step_logs", [])) + [log]
            ver_list = vers or []
            for h in hyps:
                self.db.save_artifact(
                    artifact_id=h.hypothesis_id,
                    artifact_type="hypothesis",
                    dataset_id=meta.dataset_id,
                    investigation_id=state["investigation_id"],
                    status=h.validation_status.value,
                    payload_json=h.model_dump_json(),
                )
            for v in ver_list:
                self.db.save_artifact(
                    artifact_id=v.verification_id,
                    artifact_type="verification",
                    dataset_id=meta.dataset_id,
                    investigation_id=state["investigation_id"],
                    status=v.status.value,
                    payload_json=v.model_dump_json(),
                )
            self._checkpoint_progress(state, logs)
            return {"verifications": ver_list, "step_logs": logs}

        def node_report(state: InvestigationGraphState) -> InvestigationGraphState:
            meta = state["dataset_meta"]
            profile, eda = state.get("profile"), state.get("eda")
            if not profile or not eda:
                return {}
            hyp_res = state.get("hypothesis_result")
            hyps = hyp_res.hypotheses if hyp_res else []
            report, log = self.report_agent.run(
                8,
                state["investigation_id"],
                meta,
                state["objective"],
                profile,
                eda,
                hyps,
                state.get("experiments", []),
                state.get("causal_results", []),
                state.get("modeling_result"),
                state.get("verifications", []),
                seed=state["seed"],
            )
            logs = list(state.get("step_logs", [])) + [log]
            if report:
                self.db.save_artifact(
                    artifact_id=report.report_id,
                    artifact_type="research_report",
                    dataset_id=meta.dataset_id,
                    investigation_id=state["investigation_id"],
                    status="completed",
                    payload_json=report.model_dump_json(),
                )
            self._checkpoint_progress(state, logs)
            return {"report": report, "step_logs": logs}

        builder.add_node("profile", node_profile)
        builder.add_node("eda", node_eda)
        builder.add_node("hypotheses", node_hypotheses)
        builder.add_node("statistics", node_statistics)
        builder.add_node("causal_and_modeling", node_causal_and_modeling)
        builder.add_node("verification", node_verification)
        builder.add_node("report", node_report)

        builder.add_edge(START, "profile")
        builder.add_edge("profile", "eda")
        builder.add_edge("eda", "hypotheses")
        builder.add_edge("hypotheses", "statistics")
        builder.add_edge("statistics", "causal_and_modeling")
        builder.add_edge("causal_and_modeling", "verification")
        builder.add_edge("verification", "report")
        builder.add_edge("report", END)
        return builder.compile()

    def run_investigation(
        self,
        dataset_meta: DatasetMetadata,
        objective: str,
        target_column: str | None = None,
        treatment_column: str | None = None,
        seed: int = 42,
        investigation_id: str | None = None,
    ) -> InvestigationRecord:
        inv_id = investigation_id or f"inv_{uuid.uuid4().hex[:10]}"
        mode = "llm_assisted" if get_settings().llm_enabled else "deterministic"
        record = InvestigationRecord(
            investigation_id=inv_id,
            dataset_id=dataset_meta.dataset_id,
            objective=objective,
            target_column=target_column,
            treatment_column=treatment_column,
            status="running",
            mode=mode,
        )
        self._checkpoint(record)
        self.db.log_audit(
            event_type="investigation_started",
            actor="AutonomousOrchestrator",
            entity_id=inv_id,
            detail_json=json.dumps({"dataset_id": dataset_meta.dataset_id, "objective": objective, "mode": mode}),
        )

        try:
            final_state: InvestigationGraphState = self._graph.invoke(
                {
                    "investigation_id": inv_id,
                    "record": record,
                    "dataset_meta": dataset_meta,
                    "objective": objective,
                    "target_column": target_column,
                    "treatment_column": treatment_column,
                    "seed": seed,
                    "step_logs": [],
                    "experiments": [],
                    "causal_results": [],
                    "verifications": [],
                }
            )
            profile = final_state.get("profile")
            eda = final_state.get("eda")
            hyp_res = final_state.get("hypothesis_result")
            exps = final_state.get("experiments", [])
            causal = final_state.get("causal_results", [])
            mdl = final_state.get("modeling_result")
            vers = final_state.get("verifications", [])
            rep = final_state.get("report")

            record.status = "failed" if final_state.get("error") else "completed"
            record.completed_at = datetime.now(UTC)
            record.step_logs = final_state.get("step_logs", [])
            record.error = final_state.get("error")
            record.profile_summary = (
                {
                    "row_count": profile.row_count,
                    "column_count": profile.column_count,
                    "quality_score": profile.quality.overall_score,
                    "leakage_warnings": len(profile.leakage_warnings),
                }
                if profile
                else None
            )
            record.eda_summary = (
                {
                    "chart_count": len(eda.charts),
                    "key_observations": eda.key_observations[:4],
                }
                if eda
                else None
            )
            record.hypothesis_ids = [h.hypothesis_id for h in hyp_res.hypotheses] if hyp_res else []
            record.experiment_ids = [e.experiment_id for e in exps]
            record.causal_analysis_ids = [c.analysis_id for c in causal]
            record.modeling_run_id = mdl.run_id if mdl else None
            record.verification_ids = [v.verification_id for v in vers]
            record.report_id = rep.report_id if rep else None
            self._checkpoint(record)

            self.db.log_audit(
                event_type="investigation_completed",
                actor="AutonomousOrchestrator",
                entity_id=inv_id,
                detail_json=json.dumps(
                    {
                        "status": record.status,
                        "hypotheses": len(record.hypothesis_ids),
                        "verifications": len(record.verification_ids),
                        "report_id": record.report_id,
                    }
                ),
            )
            return record
        except Exception as exc:
            record.status = "failed"
            record.completed_at = datetime.now(UTC)
            record.error = str(exc)
            self._checkpoint(record)
            self.db.log_audit(
                event_type="investigation_failed",
                actor="AutonomousOrchestrator",
                entity_id=inv_id,
                detail_json=json.dumps({"error": str(exc)}),
            )
            return record
