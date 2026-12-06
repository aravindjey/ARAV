/* eslint-disable @typescript-eslint/no-explicit-any */
"use client";

import React, { useEffect, useState } from "react";
import {
  AlertTriangle,
  Database,
  FlaskConical,
  GitBranch,
  Play,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Upload,
} from "lucide-react";
import { api } from "@/lib/api";
import { EChartBox } from "@/components/EChartBox";
import { EmptyState, EpistemicBadge, SectionHeader, VerificationBadge } from "@/components/Badges";
import { PlainEnglishDigest } from "@/components/PlainEnglishDigest";
import {
  explainCausalFinding,
  explainQualityScore,
  humanizeColumn,
  plainAgentName,
  plainChanceOfFluke,
  plainSemanticType,
  plainStrength,
} from "@/lib/plainEnglish";

export interface SharedViewProps {
  datasets: any[];
  activeDatasetId: string | null;
  setActiveDatasetId: (id: string) => void;
  onRefreshAll: () => Promise<void>;
  onNavigate: (tab: string) => void;
  plainMode: boolean;
}

/* ============================================================================
 * 1. OVERVIEW / SUMMARY
 * ============================================================================ */
export function OverviewView({
  datasets,
  activeDatasetId,
  setActiveDatasetId,
  onRefreshAll,
  onNavigate,
  plainMode,
}: SharedViewProps) {
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      const ov = await api.overview();
      setData(ov);
    } catch (e: any) {
      setError(e.message || "Failed to connect to ARAV API.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
  }, [datasets.length]);

  const handleLoadSample = async () => {
    setBusy(true);
    setError(null);
    try {
      const res = await api.loadSampleDataset();
      setActiveDatasetId(res.dataset.dataset_id);
      await onRefreshAll();
      await load();
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const m = data?.metrics || {};
  const statCards = plainMode
    ? [
        { label: "Datasets Loaded", value: m.total_datasets ?? 0, accent: "text-sky-400" },
        { label: "Investigations Done", value: m.completed_investigations ?? 0, accent: "text-indigo-400" },
        { label: "Questions Tested", value: m.discovered_hypotheses ?? 0, accent: "text-slate-100" },
        { label: "Verified Findings", value: m.verified_findings ?? 0, accent: "text-emerald-400" },
        { label: "False Patterns Blocked", value: m.rejected_hypotheses ?? 0, accent: "text-rose-400" },
        { label: "Total Checks Run", value: m.active_experiments ?? 0, accent: "text-amber-400" },
      ]
    : [
        { label: "Total Datasets", value: m.total_datasets ?? 0, accent: "text-sky-400" },
        { label: "Completed Investigations", value: m.completed_investigations ?? 0, accent: "text-indigo-400" },
        { label: "Discovered Hypotheses", value: m.discovered_hypotheses ?? 0, accent: "text-slate-100" },
        { label: "Verified Findings", value: m.verified_findings ?? 0, accent: "text-emerald-400" },
        { label: "Rejected Claims", value: m.rejected_hypotheses ?? 0, accent: "text-rose-400" },
        { label: "Recorded Experiments", value: m.active_experiments ?? 0, accent: "text-amber-400" },
      ];

  return (
    <div>
      <SectionHeader
        title={plainMode ? "Research Summary" : "Research Overview"}
        subtitle={
          plainMode
            ? "Plain-English view of what ARAV discovered in your data, what passed fact-checking, and how accurate the predictions are."
            : "Autonomous Research & Analytical Vision — Evidence-first investigation telemetry, verification ledger, and live laboratory status."
        }
        action={
          <>
            <button
              onClick={handleLoadSample}
              disabled={busy}
              className="px-3 py-1.5 rounded bg-lab-elevated hover:bg-slate-800 border border-lab-border text-xs font-medium text-slate-200 flex items-center gap-1.5 disabled:opacity-50"
            >
              <Database className="w-3.5 h-3.5 text-sky-400" />
              {busy ? "Loading Demo..." : plainMode ? "Try Demo Dataset" : "Load Synthetic Demo Dataset"}
            </button>
            <button
              onClick={() => onNavigate("discovery")}
              className="px-3 py-1.5 rounded bg-sky-500/20 hover:bg-sky-500/30 border border-sky-500/40 text-xs font-medium text-sky-200 flex items-center gap-1.5"
            >
              <Sparkles className="w-3.5 h-3.5" />
              {plainMode ? "Ask a New Question" : "New Investigation"}
            </button>
          </>
        }
      />

      {error && (
        <div className="mb-4 p-3 rounded border border-rose-500/40 bg-rose-500/10 text-xs text-rose-200">
          {error}
        </div>
      )}

      {plainMode && <PlainEnglishDigest activeDatasetId={activeDatasetId} onNavigate={onNavigate} />}

      <div className="grid grid-cols-2 md:grid-cols-3 lg:grid-cols-6 gap-3 mb-6">
        {statCards.map((c) => (
          <div key={c.label} className="rounded-lg border border-lab-border bg-lab-surface p-4">
            <div className="text-[11px] uppercase tracking-wider text-slate-400">{c.label}</div>
            <div className={`text-2xl font-mono font-semibold tabular-nums mt-1.5 ${c.accent}`}>
              {loading ? "—" : c.value}
            </div>
          </div>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-lg border border-lab-border bg-lab-surface p-5">
          <div className="flex items-center justify-between mb-3">
            <h2 className="text-sm font-semibold text-slate-100">
              {plainMode ? "Recent Completed Investigations" : "Recent Autonomous Investigations"}
            </h2>
            <button onClick={() => onNavigate("discovery")} className="text-xs text-sky-400 hover:underline">
              {plainMode ? "Open Auto-Investigate" : "Open Discovery Lab"}
            </button>
          </div>
          {!data?.recent_investigations?.length ? (
            <EmptyState
              title="No investigations completed yet"
              detail="Upload a dataset or load the demo dataset to run ARAV's 8-step automated research pipeline."
            />
          ) : (
            <div className="space-y-2.5">
              {data.recent_investigations.map((inv: any) => (
                <div
                  key={inv.investigation_id}
                  className="p-3 rounded border border-lab-border bg-lab-bg/70 flex items-start justify-between gap-3"
                >
                  <div>
                    <div className="text-xs font-medium text-slate-100">{inv.objective}</div>
                    <div className="text-[11px] font-mono text-slate-400 mt-1">
                      {plainMode
                        ? `Tested ${inv.hypothesis_ids?.length || 0} questions · Fact-checked ${inv.verification_ids?.length || 0} claims`
                        : `${inv.investigation_id} · ${inv.hypothesis_ids?.length || 0} hypotheses · ${inv.verification_ids?.length || 0} verifications · mode=${inv.mode}`}
                    </div>
                  </div>
                  <VerificationBadge status={inv.status} plainMode={plainMode} />
                </div>
              ))}
            </div>
          )}
        </div>

        <div className="rounded-lg border border-lab-border bg-lab-surface p-5">
          <h2 className="text-sm font-semibold text-slate-100 mb-3">
            {plainMode ? "Recent Activity Log" : "Reproducibility & Audit Activity"}
          </h2>
          {!data?.recent_activity?.length ? (
            <EmptyState
              title="Activity log is empty"
              detail="Every upload, investigation, and benchmark run is automatically recorded here."
            />
          ) : (
            <div className="space-y-2 max-h-80 overflow-y-auto pr-1">
              {data.recent_activity.map((ev: any) => (
                <div
                  key={ev.id}
                  className="p-2.5 rounded border border-lab-border/70 bg-lab-bg/50 text-xs flex items-start justify-between gap-2"
                >
                  <div>
                    <span className="font-mono text-sky-300">
                      {plainMode ? humanizeColumn(ev.event_type) : ev.event_type}
                    </span>
                    {!plainMode && <span className="text-slate-500"> · {ev.actor}</span>}
                    {!plainMode && ev.entity_id && (
                      <span className="font-mono text-slate-400"> ({ev.entity_id})</span>
                    )}
                    <div className="text-[11px] text-slate-400 mt-0.5 truncate max-w-md">
                      {plainMode
                        ? Object.entries(ev.detail || {})
                            .map(([k, v]) => `${humanizeColumn(k)}: ${v}`)
                            .join(" · ")
                        : JSON.stringify(ev.detail)}
                    </div>
                  </div>
                  <span className="text-[10px] font-mono text-slate-500 shrink-0">
                    {new Date(ev.created_at).toLocaleTimeString()}
                  </span>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

/* ============================================================================
 * 2. DATASETS / YOUR DATA
 * ============================================================================ */
export function DatasetsView({
  datasets,
  activeDatasetId,
  setActiveDatasetId,
  onRefreshAll,
  plainMode,
}: SharedViewProps) {
  const [detail, setDetail] = useState<any>(null);
  const [preview, setPreview] = useState<any>(null);
  const [uploading, setUploading] = useState(false);
  const [edaBusy, setEdaBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadDetail = async (id: string) => {
    setError(null);
    try {
      const [d, p] = await Promise.all([api.getDataset(id), api.previewDataset(id, 15, 0)]);
      setDetail(d);
      setPreview(p);
    } catch (e: any) {
      setError(e.message);
    }
  };

  useEffect(() => {
    if (activeDatasetId) loadDetail(activeDatasetId);
  }, [activeDatasetId]);

  const handleFileChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setError(null);
    try {
      const res = await api.uploadDataset(file);
      setActiveDatasetId(res.dataset.dataset_id);
      await onRefreshAll();
      await loadDetail(res.dataset.dataset_id);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setUploading(false);
      e.target.value = "";
    }
  };

  const handleLoadSample = async () => {
    setUploading(true);
    setError(null);
    try {
      const res = await api.loadSampleDataset();
      setActiveDatasetId(res.dataset.dataset_id);
      await onRefreshAll();
      await loadDetail(res.dataset.dataset_id);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setUploading(false);
    }
  };

  const handleRunEda = async () => {
    if (!activeDatasetId) return;
    setEdaBusy(true);
    setError(null);
    try {
      const eda = await api.runEda(activeDatasetId);
      setDetail((prev: any) => (prev ? { ...prev, eda } : prev));
    } catch (err: any) {
      setError(err.message);
    } finally {
      setEdaBusy(false);
    }
  };

  const profile = detail?.profile;
  const eda = detail?.eda;
  const leakNames = (profile?.leakage_warnings || []).map((l: any) => l.feature);

  return (
    <div>
      <SectionHeader
        title={plainMode ? "Your Data — Health Check & Visual Explorer" : "Dataset Intelligence Workspace"}
        subtitle={
          plainMode
            ? "Upload any spreadsheet or CSV file. ARAV automatically checks data cleanliness, spots spoiler columns, and builds charts explaining your data."
            : "System A (Out-of-Core Polars/DuckDB Profiling & Leakage Screening) + System B (Autonomous EDA with Epistemic Caveats)."
        }
        action={
          <>
            <label className="cursor-pointer px-3 py-1.5 rounded bg-sky-500/20 hover:bg-sky-500/30 border border-sky-500/40 text-xs font-medium text-sky-200 flex items-center gap-1.5">
              <Upload className="w-3.5 h-3.5" />
              {uploading ? "Uploading..." : plainMode ? "Upload Spreadsheet / CSV" : "Upload CSV / Parquet / Excel"}
              <input
                type="file"
                accept=".csv,.parquet,.xlsx,.xls"
                onChange={handleFileChange}
                className="hidden"
                disabled={uploading}
              />
            </label>
            <button
              onClick={handleLoadSample}
              disabled={uploading}
              className="px-3 py-1.5 rounded bg-lab-elevated hover:bg-slate-800 border border-lab-border text-xs text-slate-200"
            >
              {plainMode ? "Load Demo Data" : "Load Sample DGP"}
            </button>
          </>
        }
      />

      {error && (
        <div className="mb-4 p-3 rounded border border-rose-500/40 bg-rose-500/10 text-xs text-rose-200">
          {error}
        </div>
      )}

      {datasets.length === 0 ? (
        <EmptyState
          title="No datasets uploaded"
          detail="Upload a .csv, .parquet, or .xlsx file (or load the demo dataset) to inspect cleanliness, charts, and patterns."
        />
      ) : (
        <div className="space-y-6">
          <div className="flex flex-wrap items-center gap-2">
            {datasets.map((ds) => (
              <button
                key={ds.dataset_id}
                onClick={() => setActiveDatasetId(ds.dataset_id)}
                className={`px-3 py-2 rounded-lg border text-left transition ${
                  activeDatasetId === ds.dataset_id
                    ? "bg-sky-500/15 border-sky-500/50 text-slate-100"
                    : "bg-lab-surface border-lab-border text-slate-400 hover:text-slate-200"
                }`}
              >
                <div className="text-xs font-medium">{ds.name}</div>
                <div className="text-[10px] font-mono text-slate-400">
                  {ds.row_count.toLocaleString()} rows · {ds.column_count} columns · Health{" "}
                  {ds.quality_score ?? "—"}/100
                </div>
              </button>
            ))}
          </div>

          {profile && (
            <>
              {plainMode && (
                <div className="p-4 rounded-lg border border-sky-500/35 bg-sky-500/10 text-xs text-sky-100 leading-relaxed">
                  <strong className="text-sky-300">Data Health Verdict: </strong>
                  {explainQualityScore(profile.quality.overall_score, profile.duplicate_row_count, leakNames)}
                </div>
              )}

              <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
                <div className="p-3.5 rounded-lg border border-lab-border bg-lab-surface">
                  <div className="text-[10px] uppercase text-slate-400">
                    {plainMode ? "Data Health" : "Data Quality Score"}
                  </div>
                  <div className="text-xl font-mono font-semibold text-emerald-400 tabular-nums mt-1">
                    {profile.quality.overall_score} / 100
                  </div>
                </div>
                <div className="p-3.5 rounded-lg border border-lab-border bg-lab-surface">
                  <div className="text-[10px] uppercase text-slate-400">
                    {plainMode ? "Data Filled In" : "Completeness"}
                  </div>
                  <div className="text-xl font-mono font-semibold text-slate-100 tabular-nums mt-1">
                    {profile.quality.completeness_score}%
                  </div>
                </div>
                <div className="p-3.5 rounded-lg border border-lab-border bg-lab-surface">
                  <div className="text-[10px] uppercase text-slate-400">
                    {plainMode ? "Repeated Rows" : "Exact Duplicates"}
                  </div>
                  <div className="text-xl font-mono font-semibold text-amber-300 tabular-nums mt-1">
                    {profile.duplicate_row_count}
                  </div>
                </div>
                <div className="p-3.5 rounded-lg border border-lab-border bg-lab-surface">
                  <div className="text-[10px] uppercase text-slate-400">
                    {plainMode ? "Spoiler Columns" : "Leakage Alerts"}
                  </div>
                  <div className="text-xl font-mono font-semibold text-rose-400 tabular-nums mt-1">
                    {profile.leakage_warnings.length}
                  </div>
                </div>
                <div className="p-3.5 rounded-lg border border-lab-border bg-lab-surface">
                  <div className="text-[10px] uppercase text-slate-400">
                    {plainMode ? "File Tamper-Check ID" : "SHA-256 Fingerprint"}
                  </div>
                  <div className="text-xs font-mono text-sky-300 mt-2 truncate" title={detail.dataset.sha256}>
                    {detail.dataset.sha256.slice(0, 14)}…
                  </div>
                  <div className="text-[10px] text-slate-500 font-mono">
                    {plainMode ? "Verified intact" : detail.dataset.fingerprint_engine}
                  </div>
                </div>
              </div>

              {profile.leakage_warnings.length > 0 && (
                <div className="p-4 rounded-lg border border-rose-500/40 bg-rose-500/10">
                  <div className="flex items-center gap-2 text-xs font-semibold text-rose-300 mb-2">
                    <ShieldAlert className="w-4 h-4" />
                    {plainMode
                      ? "Spoiler Column Detected — Automatically Blocked From AI Models"
                      : "Suspicious Target Leakage Detected"}
                  </div>
                  <ul className="space-y-1 text-xs text-rose-200/90">
                    {profile.leakage_warnings.map((lw: any, i: number) => (
                      <li key={i} className={plainMode ? "text-xs" : "font-mono text-[11px]"}>
                        {plainMode
                          ? `• "${humanizeColumn(lw.feature)}" almost perfectly mirrors "${humanizeColumn(lw.target)}" after the fact — ARAV automatically excludes it so predictions stay honest.`
                          : `[${lw.severity.toUpperCase()}] ${lw.reason}`}
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {/* Schema Table */}
              <div className="rounded-lg border border-lab-border bg-lab-surface overflow-hidden">
                <div className="px-4 py-3 border-b border-lab-border flex items-center justify-between">
                  <h2 className="text-sm font-semibold text-slate-100">
                    {plainMode ? "What's Inside Your Columns" : "Schema & Statistical Profile"}
                  </h2>
                  <span className="text-[11px] font-mono text-slate-400">
                    {plainMode
                      ? `Main outcomes detected: ${profile.target_candidates.map(humanizeColumn).join(", ") || "None"}`
                      : `Targets: ${profile.target_candidates.join(", ") || "None"}`}
                  </span>
                </div>
                <div className="overflow-x-auto">
                  <table className="w-full text-xs">
                    <thead className="bg-lab-bg text-[10px] uppercase tracking-wider text-slate-400">
                      <tr>
                        <th className="text-left px-3 py-2">{plainMode ? "Column Name" : "Column"}</th>
                        <th className="text-left px-3 py-2">{plainMode ? "Kind of Data" : "Semantic Role"}</th>
                        <th className="text-right px-3 py-2">{plainMode ? "Missing" : "Null %"}</th>
                        <th className="text-right px-3 py-2">{plainMode ? "Unique Values" : "Distinct"}</th>
                        <th className="text-right px-3 py-2">
                          {plainMode ? "Average / Middle" : "Mean / Median"}
                        </th>
                        <th className="text-right px-3 py-2">
                          {plainMode ? "Unusual Values" : "IQR Outliers"}
                        </th>
                        <th className="text-left px-3 py-2">{plainMode ? "Notes" : "Flags"}</th>
                      </tr>
                    </thead>
                    <tbody className={`divide-y divide-lab-border/60 ${plainMode ? "" : "font-mono"}`}>
                      {profile.columns.map((c: any) => (
                        <tr key={c.name} className="hover:bg-lab-elevated/40">
                          <td className="px-3 py-2 text-slate-100 font-medium">
                            {plainMode ? humanizeColumn(c.name) : c.name}
                          </td>
                          <td className="px-3 py-2 text-sky-300">
                            {plainMode ? plainSemanticType(c.semantic_type) : c.semantic_type}
                          </td>
                          <td className="px-3 py-2 text-right tabular-nums">
                            {(c.null_ratio * 100).toFixed(1)}%
                          </td>
                          <td className="px-3 py-2 text-right tabular-nums">{c.distinct_count}</td>
                          <td className="px-3 py-2 text-right tabular-nums text-slate-300">
                            {c.mean !== null ? `${c.mean.toFixed(2)} / ${c.median?.toFixed(2) ?? "—"}` : "—"}
                          </td>
                          <td className="px-3 py-2 text-right tabular-nums">{c.outlier_count_iqr}</td>
                          <td className="px-3 py-2">
                            <div className="flex flex-wrap gap-1">
                              {c.is_target_candidate && (
                                <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 text-[10px]">
                                  {plainMode ? "Key Outcome" : "TARGET"}
                                </span>
                              )}
                              {c.is_identifier_candidate && (
                                <span className="px-1.5 py-0.5 rounded bg-slate-600/30 text-slate-300 text-[10px]">
                                  {plainMode ? "ID Only" : "ID"}
                                </span>
                              )}
                              {c.is_constant && (
                                <span className="px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-300 text-[10px]">
                                  {plainMode ? "Always Same" : "CONST"}
                                </span>
                              )}
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>

              {/* EDA Charts */}
              <div className="rounded-lg border border-lab-border bg-lab-surface p-5">
                <div className="flex items-center justify-between mb-4">
                  <div>
                    <h2 className="text-sm font-semibold text-slate-100">
                      {plainMode ? "Visual Patterns & Charts" : "Autonomous Exploratory Data Analysis (System B)"}
                    </h2>
                    <p className="text-[11px] text-slate-400">
                      {plainMode
                        ? "Each chart tells you what stands out — and clearly warns you what it does NOT prove."
                        : "Every chart explicitly separates empirical observation from causal claims."}
                    </p>
                  </div>
                  <button
                    onClick={handleRunEda}
                    disabled={edaBusy}
                    className="px-3 py-1.5 rounded bg-indigo-500/20 hover:bg-indigo-500/30 border border-indigo-500/40 text-xs font-medium text-indigo-200 flex items-center gap-1.5"
                  >
                    <RefreshCw className={`w-3.5 h-3.5 ${edaBusy ? "animate-spin" : ""}`} />
                    {edaBusy ? "Building Charts..." : eda ? "Refresh Charts" : "Build Charts"}
                  </button>
                </div>

                {!eda ? (
                  <EmptyState
                    title="No charts generated yet"
                    detail="Click 'Build Charts' above to automatically visualize your distributions, relationships, and time trends."
                  />
                ) : (
                  <div className="space-y-4">
                    {eda.key_observations?.length > 0 && (
                      <div className="p-3 rounded bg-lab-bg border border-lab-border text-xs space-y-1">
                        <div className="font-semibold text-slate-200 mb-1">
                          {plainMode ? "Quick Highlights" : "Key Exploratory Observations"}
                        </div>
                        {eda.key_observations.map((obs: string, idx: number) => (
                          <div key={idx} className="text-slate-300">
                            • {obs}
                          </div>
                        ))}
                      </div>
                    )}
                    <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
                      {eda.charts.map((chart: any) => (
                        <div key={chart.chart_id} className="p-4 rounded-lg border border-lab-border bg-lab-bg/70">
                          <div className="flex items-center justify-between gap-2 mb-2">
                            <h3 className="text-xs font-semibold text-slate-100">
                              {plainMode ? humanizeColumn(chart.title) : chart.title}
                            </h3>
                            <EpistemicBadge level={chart.epistemic_level} plainMode={plainMode} />
                          </div>
                          <EChartBox option={chart.echarts_option} height={240} />
                          <div className="mt-3 pt-2.5 border-t border-lab-border/70 space-y-1.5 text-[11px]">
                            <p className="text-slate-300">
                              <span className="font-semibold text-sky-300">
                                {plainMode ? "What this shows:" : "Shows:"}
                              </span>{" "}
                              {chart.what_it_shows}
                            </p>
                            <p className="text-slate-400">
                              <span className="font-semibold text-amber-300">
                                {plainMode ? "Important caution:" : "Does NOT establish:"}
                              </span>{" "}
                              {chart.what_it_does_not_establish}
                            </p>
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>

              {preview && (
                <div className="rounded-lg border border-lab-border bg-lab-surface overflow-hidden">
                  <div className="px-4 py-2.5 border-b border-lab-border text-xs font-semibold text-slate-200">
                    {plainMode
                      ? `Sample Rows (Showing first ${preview.rows.length} of ${preview.total_rows.toLocaleString()})`
                      : `Record Preview (Showing ${preview.rows.length} of ${preview.total_rows.toLocaleString()} rows)`}
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-[11px] font-mono">
                      <thead className="bg-lab-bg text-slate-400">
                        <tr>
                          {preview.columns.map((c: string) => (
                            <th key={c} className="text-left px-2.5 py-2 whitespace-nowrap">
                              {plainMode ? humanizeColumn(c) : c}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-lab-border/50">
                        {preview.rows.map((r: any, idx: number) => (
                          <tr key={idx} className="hover:bg-lab-elevated/30">
                            {preview.columns.map((c: string) => (
                              <td key={c} className="px-2.5 py-1.5 whitespace-nowrap text-slate-300">
                                {r[c] === null || r[c] === undefined ? (
                                  <span className="text-slate-600">—</span>
                                ) : (
                                  String(r[c])
                                )}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
}

/* ============================================================================
 * 3. DISCOVERY LAB / AUTO-INVESTIGATE
 * ============================================================================ */
export function DiscoveryLabView({
  datasets,
  activeDatasetId,
  setActiveDatasetId,
  onRefreshAll,
  onNavigate,
  plainMode,
}: SharedViewProps) {
  const [objective, setObjective] = useState(
    "Investigate this dataset and discover statistically meaningful patterns explaining changes in customer behavior and repeat purchases."
  );
  const [targetCol, setTargetCol] = useState("");
  const [treatmentCol, setTreatmentCol] = useState("");
  const [columns, setColumns] = useState<string[]>([]);
  const [investigations, setInvestigations] = useState<any[]>([]);
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadList = async () => {
    try {
      const res = await api.listInvestigations();
      setInvestigations(res.investigations || []);
    } catch {
      /* ignore */
    }
  };

  useEffect(() => {
    loadList();
  }, []);

  useEffect(() => {
    if (!activeDatasetId) return;
    api
      .getDataset(activeDatasetId)
      .then((d) => {
        const cols = d.profile?.columns?.map((c: any) => c.name) || [];
        setColumns(cols);
        if (d.profile?.target_candidates?.[0]) setTargetCol(d.profile.target_candidates[0]);
      })
      .catch(() => {});
  }, [activeDatasetId]);

  const [activePollId, setActivePollId] = useState<string | null>(null);

  useEffect(() => {
    if (!activePollId) return;
    const timer = setInterval(async () => {
      try {
        const latest = await api.getInvestigation(activePollId);
        setInvestigations((prev) => {
          const exists = prev.some((i) => i.investigation_id === latest.investigation_id);
          return exists
            ? prev.map((i) => (i.investigation_id === latest.investigation_id ? latest : i))
            : [latest, ...prev];
        });
        if (latest.status === "completed" || latest.status === "failed") {
          setActivePollId(null);
          setRunning(false);
          await onRefreshAll();
          await loadList();
        }
      } catch {
        setActivePollId(null);
        setRunning(false);
      }
    }, 800);
    return () => clearInterval(timer);
  }, [activePollId, onRefreshAll]);

  const handleLaunch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeDatasetId) return;
    setRunning(true);
    setError(null);
    try {
      const queued = await api.startInvestigation({
        dataset_id: activeDatasetId,
        objective,
        target_column: targetCol || null,
        treatment_column: treatmentCol || null,
        run_sync: false,
        seed: 42,
      });
      setInvestigations((prev) => [queued, ...prev]);
      setActivePollId(queued.investigation_id);
    } catch (err: any) {
      setError(err.message);
      setRunning(false);
    }
  };

  return (
    <div>
      <SectionHeader
        title={
          plainMode
            ? "Auto-Investigate — Ask a Question in Plain English"
            : "Discovery Lab — Autonomous Investigation Orchestrator"
        }
        subtitle={
          plainMode
            ? "Pick your dataset, describe what you want to understand, and ARAV runs an 8-step research checklist automatically (data health → charts → questions → math → cause & effect → prediction AI → fact-check → report)."
            : "Launch ARAV's LangGraph 8-Agent Pipeline (Dataset Analyst → EDA → Hypothesis Researcher → Statistician → Causal Researcher → Predictive Modeler → Adversarial Verifier → Report Compiler)."
        }
      />

      {error && (
        <div className="mb-4 p-3 rounded border border-rose-500/40 bg-rose-500/10 text-xs text-rose-200">
          {error}
        </div>
      )}

      <form onSubmit={handleLaunch} className="rounded-lg border border-lab-border bg-lab-surface p-5 mb-6 space-y-4">
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
          <div>
            <label className="block text-[11px] uppercase text-slate-400 mb-1">
              {plainMode ? "Which Dataset?" : "Dataset"}
            </label>
            <select
              value={activeDatasetId || ""}
              onChange={(e) => setActiveDatasetId(e.target.value)}
              className="w-full rounded bg-lab-bg border border-lab-border px-3 py-2 text-xs text-slate-100"
            >
              <option value="" disabled>
                Select dataset...
              </option>
              {datasets.map((ds) => (
                <option key={ds.dataset_id} value={ds.dataset_id}>
                  {ds.name} ({ds.row_count} rows)
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-[11px] uppercase text-slate-400 mb-1">
              {plainMode ? "Main Result to Explain (Optional)" : "Focus Outcome / Target (Optional)"}
            </label>
            <select
              value={targetCol}
              onChange={(e) => setTargetCol(e.target.value)}
              className="w-full rounded bg-lab-bg border border-lab-border px-3 py-2 text-xs text-slate-100"
            >
              <option value="">{plainMode ? "Let ARAV pick automatically" : "Auto-detect target"}</option>
              {columns.map((c) => (
                <option key={c} value={c}>
                  {plainMode ? humanizeColumn(c) : c}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-[11px] uppercase text-slate-400 mb-1">
              {plainMode ? "Possible Cause to Check (Optional)" : "Causal Treatment Variable (Optional)"}
            </label>
            <select
              value={treatmentCol}
              onChange={(e) => setTreatmentCol(e.target.value)}
              className="w-full rounded bg-lab-bg border border-lab-border px-3 py-2 text-xs text-slate-100"
            >
              <option value="">{plainMode ? "Let ARAV pick top drivers" : "Auto-select from top hypotheses"}</option>
              {columns.map((c) => (
                <option key={c} value={c}>
                  {plainMode ? humanizeColumn(c) : c}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div>
          <label className="block text-[11px] uppercase text-slate-400 mb-1">
            {plainMode ? "What do you want to find out?" : "Research Objective"}
          </label>
          <textarea
            value={objective}
            onChange={(e) => setObjective(e.target.value)}
            rows={2}
            className="w-full rounded bg-lab-bg border border-lab-border px-3 py-2 text-xs text-slate-100"
            required
          />
        </div>

        <div className="flex items-center justify-between">
          <span className="text-[11px] text-slate-400">
            {plainMode
              ? "Every number is computed directly from your data — zero AI guessing."
              : "All statistical, causal, ML, and verification calculations run deterministically (seed=42)."}
          </span>
          <button
            type="submit"
            disabled={running || !activeDatasetId}
            className="px-4 py-2 rounded bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold text-xs flex items-center gap-1.5 disabled:opacity-50"
          >
            <Play className="w-3.5 h-3.5" />
            {running
              ? "Investigating (takes ~10s)..."
              : plainMode
                ? "Run Full Auto-Investigation"
                : "Start Autonomous Investigation"}
          </button>
        </div>
      </form>

      <div className="space-y-4">
        {investigations.length === 0 ? (
          <EmptyState
            title="No investigations run yet"
            detail="Click the button above to run all 8 research steps automatically."
          />
        ) : (
          investigations.map((inv) => (
            <div key={inv.investigation_id} className="rounded-lg border border-lab-border bg-lab-surface p-5">
              <div className="flex flex-wrap items-start justify-between gap-2 pb-3 border-b border-lab-border">
                <div>
                  <div className="text-sm font-semibold text-slate-100">{inv.objective}</div>
                  {!plainMode && (
                    <div className="text-[11px] font-mono text-slate-400 mt-0.5">
                      {inv.investigation_id} · dataset={inv.dataset_id} · mode={inv.mode}
                    </div>
                  )}
                </div>
                <div className="flex items-center gap-2">
                  <VerificationBadge status={inv.status} plainMode={plainMode} />
                  {inv.report_id && (
                    <button
                      onClick={() => onNavigate("reports")}
                      className="px-2.5 py-1 rounded bg-emerald-500/15 border border-emerald-500/40 text-[11px] text-emerald-300 hover:bg-emerald-500/25"
                    >
                      {plainMode ? "Read Final Report" : "View Report"}
                    </button>
                  )}
                </div>
              </div>

              <div className="mt-4 grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-2.5">
                {(inv.step_logs || []).map((step: any) => (
                  <div key={step.step_index} className="p-3 rounded border border-lab-border/80 bg-lab-bg/70">
                    <div className="flex items-center justify-between text-[11px]">
                      <span className="font-semibold text-sky-300">
                        {plainMode
                          ? `${step.step_index}. ${plainAgentName(step.agent_name)}`
                          : `0${step.step_index}. ${step.agent_name}`}
                      </span>
                      <span className="font-mono text-slate-500">{step.duration_seconds}s</span>
                    </div>
                    <p className="text-[11px] text-slate-300 mt-1.5 leading-relaxed">{step.summary}</p>
                    {step.error && <p className="text-[10px] text-rose-400 mt-1 font-mono">{step.error}</p>}
                  </div>
                ))}
              </div>
            </div>
          ))
        )}
      </div>
    </div>
  );
}

/* ============================================================================
 * 4. HYPOTHESES / KEY QUESTIONS
 * ============================================================================ */
export function HypothesesView({ activeDatasetId, plainMode }: SharedViewProps) {
  const [hypotheses, setHypotheses] = useState<any[]>([]);
  const [busyId, setBusyId] = useState<string | null>(null);
  const [generating, setGenerating] = useState(false);

  const load = async () => {
    const res = await api.listHypotheses(activeDatasetId || undefined);
    setHypotheses(res.hypotheses || []);
  };

  useEffect(() => {
    load();
  }, [activeDatasetId]);

  const handleGenerate = async () => {
    if (!activeDatasetId) return;
    setGenerating(true);
    try {
      await api.runHypotheses(
        activeDatasetId,
        "Discover ranked, testable hypotheses explaining key outcomes and segment heterogeneity."
      );
      await load();
    } finally {
      setGenerating(false);
    }
  };

  const handleReverify = async (hid: string) => {
    setBusyId(hid);
    try {
      await api.reverifyHypothesis(hid);
      await load();
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div>
      <SectionHeader
        title={plainMode ? "Key Questions & Tested Patterns" : "Hypothesis Discovery Ledger (System C)"}
        subtitle={
          plainMode
            ? "Questions ARAV automatically tested on your data, ranked from strongest to weakest, with built-in protection against false alarms."
            : "Multi-criteria scientific ranking (Data Support, Testability, Impact, Novelty, Plausibility) with Benjamini-Hochberg FDR multiple-testing correction."
        }
        action={
          <button
            onClick={handleGenerate}
            disabled={!activeDatasetId || generating}
            className="px-3 py-1.5 rounded bg-sky-500/20 hover:bg-sky-500/30 border border-sky-500/40 text-xs font-medium text-sky-200 flex items-center gap-1.5 disabled:opacity-50"
          >
            <FlaskConical className="w-3.5 h-3.5" />
            {generating ? "Testing..." : plainMode ? "Find More Patterns" : "Generate & Rank Hypotheses"}
          </button>
        }
      />

      {hypotheses.length === 0 ? (
        <EmptyState
          title="No questions tested yet"
          detail="Run an investigation in Auto-Investigate or click the button above."
        />
      ) : (
        <div className="space-y-3">
          {hypotheses.map((h) => {
            const fluke = plainChanceOfFluke(h.adjusted_p_value ?? h.p_value);
            return (
              <div key={h.hypothesis_id} className="rounded-lg border border-lab-border bg-lab-surface p-4">
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <div className="flex items-center gap-2 flex-wrap">
                      {!plainMode && <span className="font-mono text-[11px] text-sky-400">{h.hypothesis_id}</span>}
                      <span className="text-sm font-semibold text-slate-100">
                        {plainMode ? humanizeColumn(h.title) : h.title}
                      </span>
                    </div>
                    <p className="text-xs text-slate-400 mt-1">{h.description}</p>
                  </div>
                  <div className="flex items-center gap-2">
                    <VerificationBadge status={h.validation_status} plainMode={plainMode} />
                    <EpistemicBadge level={h.epistemic_level} plainMode={plainMode} />
                    <button
                      onClick={() => handleReverify(h.hypothesis_id)}
                      disabled={busyId === h.hypothesis_id}
                      className="px-2 py-1 rounded border border-lab-border bg-lab-bg text-[11px] text-slate-300 hover:text-white"
                    >
                      {busyId === h.hypothesis_id ? "Checking..." : plainMode ? "Fact-Check" : "Verify"}
                    </button>
                  </div>
                </div>

                {plainMode ? (
                  <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mt-3 pt-3 border-t border-lab-border/70 text-xs">
                    <div className="p-2.5 rounded bg-lab-bg border border-lab-border/60">
                      <span className="text-[10px] uppercase text-slate-500 block">Strength of Pattern</span>
                      <span className="text-sky-300 font-semibold">
                        {plainStrength(h.effect_size, h.effect_size_metric)}
                      </span>
                    </div>
                    <div className="p-2.5 rounded bg-lab-bg border border-lab-border/60">
                      <span className="text-[10px] uppercase text-slate-500 block">Chance It&apos;s Just Luck</span>
                      <span className={fluke.good ? "text-emerald-300 font-medium" : "text-rose-300 font-medium"}>
                        {fluke.label}
                      </span>
                    </div>
                    <div className="p-2.5 rounded bg-lab-bg border border-lab-border/60">
                      <span className="text-[10px] uppercase text-slate-500 block">Overall Priority Score</span>
                      <span className="text-slate-100 font-semibold">
                        {Math.round((h.ranking?.composite_score || 0) * 100)} / 100
                      </span>
                    </div>
                  </div>
                ) : (
                  <div className="grid grid-cols-2 md:grid-cols-6 gap-2 mt-3 pt-3 border-t border-lab-border/70 text-[11px] font-mono">
                    <div>
                      <span className="text-slate-500 block">Composite Rank</span>
                      <span className="text-sky-300 font-semibold">{h.ranking?.composite_score?.toFixed(3)}</span>
                    </div>
                    <div>
                      <span className="text-slate-500 block">Effect Size</span>
                      <span className="text-slate-200">
                        {h.effect_size ?? "—"}{" "}
                        <span className="text-[10px] text-slate-500">{h.effect_size_metric}</span>
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-500 block">Raw p-value</span>
                      <span className="text-slate-200">
                        {h.p_value !== null ? Number(h.p_value).toExponential(2) : "—"}
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-500 block">BH-FDR Adj q</span>
                      <span className={h.adjusted_p_value < 0.05 ? "text-emerald-300" : "text-rose-300"}>
                        {h.adjusted_p_value !== null ? Number(h.adjusted_p_value).toExponential(2) : "—"}
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-500 block">Support / Impact</span>
                      <span className="text-slate-300">
                        {h.ranking?.data_support?.toFixed(2)} / {h.ranking?.potential_impact?.toFixed(2)}
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-500 block">Novelty / Plaus.</span>
                      <span className="text-slate-300">
                        {h.ranking?.novelty?.toFixed(2)} / {h.ranking?.statistical_plausibility?.toFixed(2)}
                      </span>
                    </div>
                  </div>
                )}

                {!plainMode && (h.supporting_evidence?.length > 0 || h.contradictory_evidence?.length > 0) && (
                  <div className="grid grid-cols-1 md:grid-cols-2 gap-3 mt-3 text-[11px]">
                    <div className="p-2.5 rounded bg-emerald-500/5 border border-emerald-500/20">
                      <div className="font-semibold text-emerald-300 mb-1">Supporting Evidence</div>
                      {h.supporting_evidence.length ? (
                        h.supporting_evidence.map((s: string, i: number) => (
                          <div key={i} className="text-slate-300">• {s}</div>
                        ))
                      ) : (
                        <div className="text-slate-500">None recorded.</div>
                      )}
                    </div>
                    <div className="p-2.5 rounded bg-rose-500/5 border border-rose-500/20">
                      <div className="font-semibold text-rose-300 mb-1">Contradictory Evidence & Caveats</div>
                      {h.contradictory_evidence.length ? (
                        h.contradictory_evidence.map((s: string, i: number) => (
                          <div key={i} className="text-slate-300">• {s}</div>
                        ))
                      ) : (
                        <div className="text-slate-500">No direct contradictions flagged during initial test.</div>
                      )}
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

/* ============================================================================
 * 5. STATISTICAL RESEARCH / MATH CHECKS
 * ============================================================================ */
export function StatisticalResearchView({ activeDatasetId, plainMode }: SharedViewProps) {
  const [experiments, setExperiments] = useState<any[]>([]);
  const [columns, setColumns] = useState<string[]>([]);
  const [testType, setTestType] = useState("auto");
  const [predictor, setPredictor] = useState("");
  const [outcome, setOutcome] = useState("");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    const res = await api.listStatExperiments(activeDatasetId || undefined);
    setExperiments(res.experiments || []);
  };

  useEffect(() => {
    load();
    if (!activeDatasetId) return;
    api
      .getDataset(activeDatasetId)
      .then((d) => {
        const cols = d.profile?.columns?.map((c: any) => c.name) || [];
        setColumns(cols);
        if (cols.length >= 2) {
          setPredictor(cols[0]);
          setOutcome(d.profile?.target_candidates?.[0] || cols[1]);
        }
      })
      .catch(() => {});
  }, [activeDatasetId]);

  const handleRun = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeDatasetId || !predictor || !outcome) return;
    setRunning(true);
    setError(null);
    try {
      await api.runStatTest({
        dataset_id: activeDatasetId,
        test_type: testType,
        predictor,
        outcome,
      });
      await load();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setRunning(false);
    }
  };

  return (
    <div>
      <SectionHeader
        title={plainMode ? "Math Checks — Testing Connections Between Columns" : "Statistical Research Workbench (System D)"}
        subtitle={
          plainMode
            ? "Pick any two columns to check whether they truly move together or whether any difference is just random noise."
            : "Assumption-audited frequentist tests, HC3 robust regression, bootstrap CIs, power analysis, and Bayesian conjugate inference."
        }
      />

      {error && (
        <div className="mb-4 p-3 rounded border border-rose-500/40 bg-rose-500/10 text-xs text-rose-200">{error}</div>
      )}

      <form onSubmit={handleRun} className="rounded-lg border border-lab-border bg-lab-surface p-4 mb-6 grid grid-cols-1 md:grid-cols-5 gap-3 items-end">
        <div>
          <label className="block text-[10px] uppercase text-slate-400 mb-1">
            {plainMode ? "Type of Check" : "Method Family"}
          </label>
          <select value={testType} onChange={(e) => setTestType(e.target.value)} className="w-full rounded bg-lab-bg border border-lab-border px-2.5 py-1.5 text-xs">
            <option value="auto">{plainMode ? "Pick Best Check Automatically" : "Auto-Select (Assumption Audited)"}</option>
            <option value="correlation">{plainMode ? "Do Two Numbers Move Together?" : "Pearson / Spearman Correlation"}</option>
            <option value="two_group">{plainMode ? "Compare Two Groups" : "Two-Group (t-test / Welch / Mann-Whitney)"}</option>
            <option value="multi_group">{plainMode ? "Compare Multiple Groups" : "Multi-Group (ANOVA / Kruskal-Wallis)"}</option>
            <option value="categorical">{plainMode ? "Compare Categories" : "Categorical (Chi-Square / Fisher)"}</option>
            <option value="regression">{plainMode ? "Predict One From Another" : "OLS (HC3) / Logistic Regression"}</option>
            <option value="bayesian">{plainMode ? "Estimate Uncertainty Range" : "Bayesian Posterior Estimation"}</option>
          </select>
        </div>
        <div>
          <label className="block text-[10px] uppercase text-slate-400 mb-1">
            {plainMode ? "First Column" : "Predictor / Group"}
          </label>
          <select value={predictor} onChange={(e) => setPredictor(e.target.value)} className="w-full rounded bg-lab-bg border border-lab-border px-2.5 py-1.5 text-xs">
            {columns.map((c) => <option key={c} value={c}>{plainMode ? humanizeColumn(c) : c}</option>)}
          </select>
        </div>
        <div>
          <label className="block text-[10px] uppercase text-slate-400 mb-1">
            {plainMode ? "Second Column (Outcome)" : "Outcome / Metric"}
          </label>
          <select value={outcome} onChange={(e) => setOutcome(e.target.value)} className="w-full rounded bg-lab-bg border border-lab-border px-2.5 py-1.5 text-xs">
            {columns.map((c) => <option key={c} value={c}>{plainMode ? humanizeColumn(c) : c}</option>)}
          </select>
        </div>
        <div className="md:col-span-2 flex justify-end">
          <button
            type="submit"
            disabled={running || !activeDatasetId}
            className="px-4 py-1.5 rounded bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold text-xs disabled:opacity-50"
          >
            {running ? "Checking..." : plainMode ? "Run Check" : "Execute Reproducible Test"}
          </button>
        </div>
      </form>

      {experiments.length === 0 ? (
        <EmptyState title="No checks recorded yet" detail="Run a check above or run an Auto-Investigation." />
      ) : (
        <div className="space-y-3">
          {experiments.map((exp) => {
            const fluke = plainChanceOfFluke(exp.p_value);
            const passedAll = (exp.assumptions || []).every((a: any) => a.passed);
            return (
              <div key={exp.experiment_id} className="rounded-lg border border-lab-border bg-lab-surface p-4">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    {!plainMode && <span className="font-mono text-[11px] text-sky-400 mr-2">{exp.experiment_id}</span>}
                    <span className="text-sm font-semibold text-slate-100">
                      {plainMode
                        ? `${(exp.variables || []).map(humanizeColumn).join(" vs. ")}`
                        : exp.method_name}
                    </span>
                    {!plainMode && (
                      <span className="ml-2 text-xs font-mono text-slate-400">({exp.variables?.join(" vs ")})</span>
                    )}
                  </div>
                  <EpistemicBadge level={exp.epistemic_level} plainMode={plainMode} />
                </div>

                {plainMode ? (
                  <div className="grid grid-cols-1 md:grid-cols-4 gap-2.5 mt-3 text-xs">
                    <div className="p-2.5 rounded bg-lab-bg border border-lab-border/60">
                      <span className="text-[10px] uppercase text-slate-500 block">Chance It&apos;s Random</span>
                      <span className={fluke.good ? "text-emerald-300 font-medium" : "text-amber-300 font-medium"}>
                        {fluke.label}
                      </span>
                    </div>
                    <div className="p-2.5 rounded bg-lab-bg border border-lab-border/60">
                      <span className="text-[10px] uppercase text-slate-500 block">How Strong</span>
                      <span className="text-sky-300 font-medium">
                        {plainStrength(exp.effect_size, exp.effect_size_name)}
                      </span>
                    </div>
                    <div className="p-2.5 rounded bg-lab-bg border border-lab-border/60">
                      <span className="text-[10px] uppercase text-slate-500 block">Records Checked</span>
                      <span className="text-slate-100 font-semibold">{exp.sample_size.toLocaleString()} rows</span>
                    </div>
                    <div className="p-2.5 rounded bg-lab-bg border border-lab-border/60">
                      <span className="text-[10px] uppercase text-slate-500 block">Math Rule Check</span>
                      <span className={passedAll ? "text-emerald-300" : "text-amber-300"}>
                        {passedAll ? "✓ All rules satisfied" : "! Minor rule caution (adjusted)"}
                      </span>
                    </div>
                  </div>
                ) : (
                  <>
                    <p className="text-xs text-slate-300 mt-1.5">{exp.interpretation}</p>
                    <p className="text-[11px] text-slate-400 mt-1">
                      <span className="text-slate-300 font-medium">Selection rationale:</span> {exp.selection_rationale}
                    </p>

                    <div className="grid grid-cols-2 md:grid-cols-6 gap-2 mt-3 pt-2.5 border-t border-lab-border/70 text-[11px] font-mono">
                      <div><span className="text-slate-500 block">N</span>{exp.sample_size}</div>
                      <div><span className="text-slate-500 block">Effect</span>{exp.effect_size} ({exp.effect_size_name})</div>
                      <div><span className="text-slate-500 block">p-value</span>{exp.p_value !== null ? Number(exp.p_value).toExponential(2) : "—"}</div>
                      <div><span className="text-slate-500 block">95% CI</span>{exp.confidence_interval ? `[${exp.confidence_interval[0]}, ${exp.confidence_interval[1]}]` : "—"}</div>
                      <div><span className="text-slate-500 block">Power</span>{exp.statistical_power ?? "—"}</div>
                      <div><span className="text-slate-500 block">Bayes Factor BF10</span>{exp.bayes_factor_10 ?? "—"}</div>
                    </div>

                    {exp.assumptions?.length > 0 && (
                      <div className="flex flex-wrap gap-1.5 mt-3">
                        {exp.assumptions.map((a: any, i: number) => (
                          <span
                            key={i}
                            title={a.detail}
                            className={`px-2 py-0.5 rounded border text-[10px] font-mono ${
                              a.passed
                                ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-300"
                                : "bg-amber-500/10 border-amber-500/30 text-amber-300"
                            }`}
                          >
                            {a.passed ? "✓" : "!"} {a.name}
                          </span>
                        ))}
                      </div>
                    )}
                  </>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}

/* ============================================================================
 * 6. CAUSAL INTELLIGENCE / CAUSE & EFFECT
 * ============================================================================ */
export function CausalIntelligenceView({ activeDatasetId, plainMode }: SharedViewProps) {
  const [analyses, setAnalyses] = useState<any[]>([]);
  const [columns, setColumns] = useState<string[]>([]);
  const [treatment, setTreatment] = useState("");
  const [outcome, setOutcome] = useState("");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    const res = await api.listCausalAnalyses(activeDatasetId || undefined);
    setAnalyses(res.analyses || []);
  };

  useEffect(() => {
    load();
    if (!activeDatasetId) return;
    api
      .getDataset(activeDatasetId)
      .then((d) => {
        const cols = d.profile?.columns?.map((c: any) => c.name) || [];
        setColumns(cols);
        const numCols = d.profile?.numerical_columns || cols;
        setTreatment(numCols.find((c: string) => c.includes("delivery") || c.includes("discount")) || numCols[0] || "");
        setOutcome(d.profile?.target_candidates?.[0] || numCols[1] || "");
      })
      .catch(() => {});
  }, [activeDatasetId]);

  const handleRun = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeDatasetId || !treatment || !outcome) return;
    setRunning(true);
    setError(null);
    try {
      await api.runCausal({ dataset_id: activeDatasetId, treatment, outcome });
      await load();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setRunning(false);
    }
  };

  const buildDagOption = (graph: any) => {
    const nodes = (graph.nodes || []).map((n: string) => {
      let color = "#64748B";
      if (n === graph.treatment) color = "#38BDF8";
      else if (n === graph.outcome) color = "#10B981";
      else if (graph.confounders?.includes(n)) color = "#F59E0B";
      else if (graph.mediators?.includes(n)) color = "#A78BFA";
      else if (graph.colliders?.includes(n)) color = "#F43F5E";
      return {
        name: plainMode ? humanizeColumn(n) : n,
        symbolSize: n === graph.treatment || n === graph.outcome ? 42 : 30,
        itemStyle: { color },
        label: { show: true, color: "#F8FAFC", fontSize: 10 },
      };
    });
    const links = (graph.edges || []).map(([s, t]: [string, string]) => ({
      source: plainMode ? humanizeColumn(s) : s,
      target: plainMode ? humanizeColumn(t) : t,
      lineStyle: { curveness: 0.12, color: "#64748B", width: 1.5 },
    }));
    return {
      tooltip: {},
      series: [
        {
          type: "graph",
          layout: "circular",
          roam: true,
          edgeSymbol: ["circle", "arrow"],
          edgeSymbolSize: [4, 9],
          data: nodes,
          links,
        },
      ],
    };
  };

  return (
    <div>
      <SectionHeader
        title={plainMode ? "Cause & Effect — Real Drivers vs. Coincidence" : "Causal Intelligence Studio (System E)"}
        subtitle={
          plainMode
            ? "Tests whether changing one thing actually changes the outcome — or if a hidden third factor is behind both."
            : "Structural Causal DAG identification, Cross-Fitted Double Machine Learning, IPW/AIPW Doubly Robust, Propensity Score Matching, CATE, Counterfactuals, E-Value & Refutation Suite."
        }
      />

      {error && (
        <div className="mb-4 p-3 rounded border border-rose-500/40 bg-rose-500/10 text-xs text-rose-200">{error}</div>
      )}

      <form onSubmit={handleRun} className="rounded-lg border border-lab-border bg-lab-surface p-4 mb-6 grid grid-cols-1 md:grid-cols-4 gap-3 items-end">
        <div>
          <label className="block text-[10px] uppercase text-slate-400 mb-1">
            {plainMode ? "Possible Cause" : "Treatment (T)"}
          </label>
          <select value={treatment} onChange={(e) => setTreatment(e.target.value)} className="w-full rounded bg-lab-bg border border-lab-border px-2.5 py-1.5 text-xs">
            {columns.map((c) => <option key={c} value={c}>{plainMode ? humanizeColumn(c) : c}</option>)}
          </select>
        </div>
        <div>
          <label className="block text-[10px] uppercase text-slate-400 mb-1">
            {plainMode ? "Outcome / Result" : "Outcome (Y)"}
          </label>
          <select value={outcome} onChange={(e) => setOutcome(e.target.value)} className="w-full rounded bg-lab-bg border border-lab-border px-2.5 py-1.5 text-xs">
            {columns.map((c) => <option key={c} value={c}>{plainMode ? humanizeColumn(c) : c}</option>)}
          </select>
        </div>
        <div className="md:col-span-2 flex justify-end">
          <button
            type="submit"
            disabled={running || !activeDatasetId}
            className="px-4 py-1.5 rounded bg-emerald-500 hover:bg-emerald-400 text-slate-950 font-semibold text-xs flex items-center gap-1.5 disabled:opacity-50"
          >
            <GitBranch className="w-3.5 h-3.5" />
            {running ? "Checking..." : plainMode ? "Test Cause & Effect" : "Run Causal Identification Pipeline"}
          </button>
        </div>
      </form>

      {analyses.length === 0 ? (
        <EmptyState
          title="No cause-and-effect tests run yet"
          detail="Choose a possible cause and outcome above (or run Auto-Investigate)."
        />
      ) : (
        <div className="space-y-6">
          {analyses.map((c) => {
            const passedRefs = (c.refutations || []).filter((r: any) => r.passed).length;
            const totalRefs = (c.refutations || []).length;
            return (
              <div key={c.analysis_id} className="rounded-lg border border-lab-border bg-lab-surface p-5 space-y-4">
                <div className="flex flex-wrap items-start justify-between gap-2 border-b border-lab-border pb-3">
                  <div>
                    <h3 className="text-sm font-semibold text-slate-100">
                      {plainMode
                        ? `Does "${humanizeColumn(c.treatment)}" cause changes in "${humanizeColumn(c.outcome)}"?`
                        : `${c.treatment} → ${c.outcome}`}
                    </h3>
                    {!plainMode && <p className="text-xs text-slate-400 mt-0.5">{c.research_question}</p>}
                  </div>
                  <div className="flex items-center gap-2">
                    <EpistemicBadge level={c.epistemic_level} plainMode={plainMode} />
                    {c.e_value && (
                      <span className="px-2 py-0.5 rounded bg-indigo-500/15 border border-indigo-500/30 text-[11px] font-mono text-indigo-300">
                        {plainMode ? `Robustness: ${c.e_value}×` : `E-Value = ${c.e_value}`}
                      </span>
                    )}
                  </div>
                </div>

                {c.refusal_reason && (
                  <div className="p-3 rounded border border-rose-500/40 bg-rose-500/10 text-xs text-rose-200 flex items-start gap-2">
                    <AlertTriangle className="w-4 h-4 shrink-0 mt-0.5" />
                    <div>
                      <span className="font-semibold">
                        {plainMode ? "Cannot Prove Cause & Effect: " : "Causal Identification Refused: "}
                      </span>
                      {c.refusal_reason}
                    </div>
                  </div>
                )}

                {plainMode ? (
                  <div className="p-4 rounded-lg border border-sky-500/35 bg-sky-500/10 text-xs text-sky-100 leading-relaxed space-y-2">
                    <span className="font-semibold text-sky-300 uppercase text-[10px] tracking-wider block">
                      Plain-English Takeaway
                    </span>
                    <p>{explainCausalFinding(c)}</p>
                    <p className="text-[11px] text-slate-300">
                      Stress tests passed: <strong>{passedRefs} of {totalRefs}</strong> (checked by scrambling the data, adding fake noise, and re-running on 80% slices).
                    </p>
                  </div>
                ) : (
                  <p className="text-xs text-slate-200 leading-relaxed">{c.interpretation}</p>
                )}

                <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
                  <div className="p-3 rounded border border-lab-border bg-lab-bg/70">
                    <div className="text-xs font-semibold text-slate-200 mb-1">
                      {plainMode
                        ? "Cause-and-Effect Map (Blue=Cause, Green=Result, Yellow=Other Factors Controlled)"
                        : "Structural Causal Graph (Blue=T, Green=Y, Amber=Confounder, Purple=Mediator)"}
                    </div>
                    <EChartBox option={buildDagOption(c.causal_graph)} height={230} />
                    <div className="text-[11px] text-slate-400 mt-1">
                      {plainMode
                        ? `Controlled for: ${(c.causal_graph.adjustment_set || []).map(humanizeColumn).join(", ") || "None needed"}`
                        : `Adjustment Set: [${(c.causal_graph.adjustment_set || []).join(", ") || "none"}]`}
                    </div>
                  </div>

                  {plainMode ? (
                    <div className="space-y-3">
                      <div className="p-3.5 rounded border border-lab-border bg-lab-bg/70 space-y-2">
                        <div className="text-xs font-semibold text-slate-200">
                          Independent Cross-Checks ({(c.estimates || []).length} methods compared)
                        </div>
                        {(c.estimates || []).map((e: any, idx: number) => (
                          <div key={idx} className="flex items-center justify-between text-xs py-1 border-b border-lab-border/40 last:border-0">
                            <span className="text-slate-300">{e.method.split("(")[0].trim()}</span>
                            <span className="font-mono text-sky-300">
                              {Number(e.estimate) > 0 ? `+${e.estimate}` : e.estimate}
                            </span>
                          </div>
                        ))}
                      </div>
                      {c.refutations?.length > 0 && (
                        <div className="p-3.5 rounded border border-lab-border bg-lab-bg/70 space-y-1.5">
                          <div className="text-xs font-semibold text-slate-200">Reliability Stress Tests</div>
                          {c.refutations.map((r: any, i: number) => (
                            <div key={i} className="text-xs flex items-center justify-between">
                              <span className="text-slate-300">{r.refuter_name}</span>
                              <span className={r.passed ? "text-emerald-300 font-medium" : "text-rose-300 font-medium"}>
                                {r.passed ? "✓ Passed" : "✗ Warning"}
                              </span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  ) : (
                    <div className="space-y-3">
                      <div className="p-3 rounded border border-lab-border bg-lab-bg/70">
                        <div className="text-xs font-semibold text-slate-200 mb-2">Multi-Estimator Treatment Effects</div>
                        <table className="w-full text-[11px] font-mono">
                          <thead className="text-slate-500 border-b border-lab-border">
                            <tr>
                              <th className="text-left py-1">Estimator</th>
                              <th className="text-right py-1">Est.</th>
                              <th className="text-right py-1">95% CI</th>
                              <th className="text-right py-1">p</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-lab-border/40">
                            {(c.estimates || []).map((e: any, idx: number) => (
                              <tr key={idx}>
                                <td className="py-1.5 pr-2 text-slate-200">{e.method}</td>
                                <td className="py-1.5 text-right text-sky-300">{e.estimate}</td>
                                <td className="py-1.5 text-right text-slate-400">
                                  {e.confidence_interval ? `[${e.confidence_interval[0]}, ${e.confidence_interval[1]}]` : "—"}
                                </td>
                                <td className="py-1.5 text-right">
                                  {e.p_value !== null ? Number(e.p_value).toExponential(1) : "—"}
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>

                      {c.counterfactual_summary && (
                        <div className="p-3 rounded border border-lab-border bg-lab-bg/70 text-[11px] font-mono">
                          <div className="text-xs font-sans font-semibold text-slate-200 mb-1">Counterfactual Analysis</div>
                          {Object.entries(c.counterfactual_summary).map(([k, v]) => (
                            <div key={k} className="flex justify-between text-slate-300">
                              <span className="text-slate-500">{k}:</span>
                              <span>{String(v)}</span>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>

                {!plainMode && c.refutations?.length > 0 && (
                  <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-2">
                    {c.refutations.map((r: any, i: number) => (
                      <div
                        key={i}
                        className={`p-2.5 rounded border text-[11px] ${
                          r.passed ? "bg-emerald-500/5 border-emerald-500/30" : "bg-rose-500/10 border-rose-500/40"
                        }`}
                      >
                        <div className="font-semibold text-slate-200">
                          {r.passed ? "✓" : "✗"} {r.refuter_name}
                        </div>
                        <div className="text-slate-400 mt-0.5">{r.detail}</div>
                      </div>
                    ))}
                  </div>
                )}

                {c.heterogeneous_effects?.length > 0 && (
                  <div className="p-3 rounded border border-lab-border bg-lab-bg/60">
                    <div className="text-xs font-semibold text-slate-200 mb-2">
                      {plainMode
                        ? "How the Effect Differs Across Customer / Data Groups"
                        : "Heterogeneous Treatment Effects (CATE by Subgroup)"}
                    </div>
                    <div className="grid grid-cols-2 md:grid-cols-4 gap-2 text-[11px]">
                      {c.heterogeneous_effects.map((h: any, i: number) => (
                        <div key={i} className="p-2 rounded border border-lab-border/60 bg-lab-surface">
                          <div className="text-slate-400">
                            {plainMode ? humanizeColumn(h.subgroup_column) : h.subgroup_column}:{" "}
                            <strong className="text-slate-200">{h.subgroup_value}</strong> ({h.n} rows)
                          </div>
                          <div className="text-sky-300 font-mono font-semibold mt-0.5">
                            {plainMode ? `Impact: ${h.cate_estimate}` : `CATE = ${h.cate_estimate}`}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
