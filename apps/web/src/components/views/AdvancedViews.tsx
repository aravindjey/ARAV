/* eslint-disable @typescript-eslint/no-explicit-any */
"use client";

import React, { useEffect, useState } from "react";
import { Award, CheckCircle2, Cpu, Download, FileText, Play, ShieldCheck, XCircle } from "lucide-react";
import { api } from "@/lib/api";
import { EChartBox } from "@/components/EChartBox";
import { EmptyState, EpistemicBadge, SectionHeader, VerificationBadge } from "@/components/Badges";
import type { SharedViewProps } from "@/components/views/CoreViews";
import {
  explainModelingRun,
  humanizeColumn,
  plainBenchmarkDimension,
  plainCheckName,
  plainModelScoreText,
  plainVerificationLabel,
} from "@/lib/plainEnglish";

/* ============================================================================
 * 7. PREDICTIVE MODELING / PREDICTIONS & AI
 * ============================================================================ */
export function PredictiveModelingView({ activeDatasetId, plainMode }: SharedViewProps) {
  const [runs, setRuns] = useState<any[]>([]);
  const [columns, setColumns] = useState<string[]>([]);
  const [target, setTarget] = useState("");
  const [taskType, setTaskType] = useState("");
  const [running, setRunning] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = async () => {
    const res = await api.listModelingRuns(activeDatasetId || undefined);
    setRuns(res.runs || []);
  };

  useEffect(() => {
    load();
    if (!activeDatasetId) return;
    api
      .getDataset(activeDatasetId)
      .then((d) => {
        setColumns(d.profile?.columns?.map((c: any) => c.name) || []);
        if (d.profile?.target_candidates?.[0]) setTarget(d.profile.target_candidates[0]);
      })
      .catch(() => {});
  }, [activeDatasetId]);

  const handleTrain = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeDatasetId) return;
    setRunning(true);
    setError(null);
    try {
      await api.trainModels({
        dataset_id: activeDatasetId,
        target_column: target || null,
        task_type: taskType || null,
        exclude_leakage: true,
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
        title={plainMode ? "Predictions & AI — Testing Prediction Accuracy" : "Predictive Modeling Studio (System F)"}
        subtitle={
          plainMode
            ? "Trains several AI models fairly, blocks spoiler columns automatically, and scores the winner on brand-new unseen data."
            : "Leakage-guarded, deduplicated 60/20/20 train/validation/test pipelines. Model selection uses validation metrics only; held-out test set is evaluated once on the selected champion."
        }
      />

      {error && (
        <div className="mb-4 p-3 rounded border border-rose-500/40 bg-rose-500/10 text-xs text-rose-200">{error}</div>
      )}

      <form onSubmit={handleTrain} className="rounded-lg border border-lab-border bg-lab-surface p-4 mb-6 grid grid-cols-1 md:grid-cols-4 gap-3 items-end">
        <div>
          <label className="block text-[10px] uppercase text-slate-400 mb-1">
            {plainMode ? "Prediction Goal" : "Task Type"}
          </label>
          <select value={taskType} onChange={(e) => setTaskType(e.target.value)} className="w-full rounded bg-lab-bg border border-lab-border px-2.5 py-1.5 text-xs">
            <option value="">{plainMode ? "Pick Automatically" : "Auto-detect"}</option>
            <option value="classification">{plainMode ? "Predict a Category (Yes/No)" : "Classification"}</option>
            <option value="regression">{plainMode ? "Predict a Number" : "Regression"}</option>
            <option value="clustering">{plainMode ? "Find Natural Groups" : "Clustering"}</option>
            <option value="anomaly_detection">{plainMode ? "Spot Unusual Records" : "Anomaly Detection"}</option>
            <option value="forecasting">{plainMode ? "Forecast Future Trend" : "Time-Series Forecasting"}</option>
          </select>
        </div>
        <div>
          <label className="block text-[10px] uppercase text-slate-400 mb-1">
            {plainMode ? "What to Predict" : "Target Column"}
          </label>
          <select value={target} onChange={(e) => setTarget(e.target.value)} className="w-full rounded bg-lab-bg border border-lab-border px-2.5 py-1.5 text-xs">
            <option value="">{plainMode ? "Auto / Grouping" : "Auto / Unsupervised"}</option>
            {columns.map((c) => <option key={c} value={c}>{plainMode ? humanizeColumn(c) : c}</option>)}
          </select>
        </div>
        <div className="md:col-span-2 flex justify-end">
          <button
            type="submit"
            disabled={running || !activeDatasetId}
            className="px-4 py-1.5 rounded bg-indigo-500 hover:bg-indigo-400 text-white font-semibold text-xs flex items-center gap-1.5 disabled:opacity-50"
          >
            <Cpu className="w-3.5 h-3.5" />
            {running ? "Training AI..." : plainMode ? "Train & Compare Models" : "Train & Compare Candidate Models"}
          </button>
        </div>
      </form>

      {runs.length === 0 ? (
        <EmptyState title="No prediction models trained yet" detail="Click 'Train & Compare Models' above or run Auto-Investigate." />
      ) : (
        <div className="space-y-6">
          {runs.map((run) => {
            const champ = (run.models || []).find((m: any) => m.is_selected);
            const fi = champ?.feature_importance || [];
            const fiOption = fi.length
              ? {
                  tooltip: { trigger: "axis" },
                  xAxis: { type: "value", name: plainMode ? "Clue Strength" : "Importance" },
                  yAxis: {
                    type: "category",
                    data: fi.map((f: any) => (plainMode ? humanizeColumn(f.feature) : f.feature)).reverse(),
                  },
                  series: [{ type: "bar", data: fi.map((f: any) => f.importance).reverse(), itemStyle: { color: "#6366F1" } }],
                }
              : null;
            return (
              <div key={run.run_id} className="rounded-lg border border-lab-border bg-lab-surface p-5 space-y-4">
                <div className="flex flex-wrap items-start justify-between gap-2 border-b border-lab-border pb-3">
                  <div>
                    <div className="text-sm font-semibold text-slate-100">
                      {plainMode
                        ? `Predicting "${humanizeColumn(run.target_column || "Groups")}" — Winner: ${run.best_model_name}`
                        : `${run.task_type.toUpperCase()} — ${run.target_column || "Unsupervised"} (${run.best_model_name})`}
                    </div>
                    <div className="text-[11px] font-mono text-slate-400 mt-0.5">
                      {plainMode
                        ? `Learned on ${run.train_size} rows · Picked winner on ${run.validation_size} rows · Final fair test on ${run.test_size} unseen rows`
                        : `${run.run_id} · ${run.split_strategy} · train=${run.train_size} / val=${run.validation_size} / test=${run.test_size}`}
                    </div>
                  </div>
                  <EpistemicBadge level={run.epistemic_level} plainMode={plainMode} />
                </div>

                {run.excluded_leakage_columns?.length > 0 && (
                  <div className="p-2.5 rounded border border-amber-500/40 bg-amber-500/10 text-xs text-amber-200">
                    {plainMode
                      ? `Fairness Guard: Automatically removed spoiler column "${run.excluded_leakage_columns.map(humanizeColumn).join(", ")}" so the model couldn't cheat.`
                      : `Anti-Leakage Guard excluded: ${run.excluded_leakage_columns.join(", ")}`}
                  </div>
                )}

                {plainMode ? (
                  (() => {
                    const summary = explainModelingRun(run);
                    return (
                      <div className="p-4 rounded-lg border border-indigo-500/35 bg-indigo-500/10 space-y-2">
                        <div className="flex items-center gap-2">
                          <span className="text-[10px] font-semibold uppercase tracking-wider px-2 py-0.5 rounded bg-indigo-500/25 text-indigo-200">
                            In Plain English · {summary.grade}
                          </span>
                          <span className="text-xs font-semibold text-slate-100">{summary.headline}</span>
                        </div>
                        <ul className="space-y-1 text-xs text-slate-200 pl-1">
                          {summary.bullets.map((b, i) => (
                            <li key={i}>• {b}</li>
                          ))}
                        </ul>
                      </div>
                    );
                  })()
                ) : (
                  <p className="text-xs text-slate-300">{run.interpretation}</p>
                )}

                <div className="overflow-x-auto">
                  <table className={`w-full text-xs ${plainMode ? "" : "font-mono"}`}>
                    <thead className="bg-lab-bg text-[10px] uppercase text-slate-400">
                      <tr>
                        <th className="text-left px-3 py-2">{plainMode ? "AI Model Tested" : "Model"}</th>
                        {!plainMode && <th className="text-left px-3 py-2">CV Metrics</th>}
                        <th className="text-left px-3 py-2">
                          {plainMode ? "Practice Test Score" : "Validation Metrics"}
                        </th>
                        <th className="text-left px-3 py-2">
                          {plainMode ? "Final Unseen Exam Score" : "Held-Out Test Metrics"}
                        </th>
                        <th className="text-right px-3 py-2">Time</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-lab-border/60">
                      {(run.models || []).map((m: any) => (
                        <tr key={m.model_name} className={m.is_selected ? "bg-indigo-500/10" : ""}>
                          <td className="px-3 py-2 text-slate-100 font-medium">
                            {m.model_name}{" "}
                            {m.is_selected && (
                              <span className="ml-1 px-1.5 py-0.5 rounded bg-emerald-500/20 text-emerald-300 text-[10px]">
                                {plainMode ? "BEST PICK" : "SELECTED"}
                              </span>
                            )}
                          </td>
                          {!plainMode && <td className="px-3 py-2 text-slate-400">{JSON.stringify(m.cv_metrics)}</td>}
                          <td className="px-3 py-2 text-sky-300">
                            {plainMode ? plainModelScoreText(m.validation_metrics, run.task_type) : JSON.stringify(m.validation_metrics)}
                          </td>
                          <td className="px-3 py-2 text-emerald-300">
                            {Object.keys(m.test_metrics || {}).length
                              ? plainMode
                                ? plainModelScoreText(m.test_metrics, run.task_type)
                                : JSON.stringify(m.test_metrics)
                              : plainMode
                                ? "Not selected for final exam"
                                : "Not evaluated (non-selected)"}
                          </td>
                          <td className="px-3 py-2 text-right text-slate-400">{m.training_time_seconds}s</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                {fiOption && (
                  <div className="p-3 rounded border border-lab-border bg-lab-bg/70">
                    <div className="text-xs font-semibold text-slate-200 mb-1">
                      {plainMode
                        ? `Most Useful Clues Used by ${champ.model_name}`
                        : `Validation Permutation Feature Importance (${champ.model_name})`}
                    </div>
                    <EChartBox option={fiOption} height={220} />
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
 * 8. VERIFICATION CENTER / FACT-CHECK CENTER
 * ============================================================================ */
export function VerificationCenterView({ activeDatasetId, plainMode }: SharedViewProps) {
  const [items, setItems] = useState<any[]>([]);

  useEffect(() => {
    api.listVerifications(activeDatasetId || undefined).then((r) => setItems(r.verifications || [])).catch(() => {});
  }, [activeDatasetId]);

  return (
    <div>
      <SectionHeader
        title={plainMode ? "Fact-Check Center — Which Findings Can You Trust?" : "Scientific Verification Center (System G)"}
        subtitle={
          plainMode
            ? "ARAV tries to break every single finding using 6 tough checks (re-testing, spoiler checks, hidden-factor checks, and half-data splits). Anything shaky gets rejected."
            : "Adversarial validation, Simpson's paradox confounding stress tests, leakage & outlier leverage audits, split-half stability, and uncertainty-aware abstention decisions."
        }
      />

      {items.length === 0 ? (
        <EmptyState
          title="No claims fact-checked yet"
          detail="Run an investigation in Auto-Investigate to stress-test every pattern automatically."
        />
      ) : (
        <div className="space-y-4">
          {items.map((v) => (
            <div key={v.verification_id} className="rounded-lg border border-lab-border bg-lab-surface p-5">
              <div className="flex flex-wrap items-start justify-between gap-2 pb-3 border-b border-lab-border">
                <div>
                  <div className="flex items-center gap-2">
                    <ShieldCheck className="w-4 h-4 text-sky-400" />
                    <span className="text-sm font-semibold text-slate-100">
                      {plainMode ? humanizeColumn(v.claim_summary) : v.claim_summary}
                    </span>
                  </div>
                  {!plainMode && (
                    <div className="text-[11px] font-mono text-slate-400 mt-0.5">
                      {v.verification_id} · claim={v.claim_id} ({v.claim_type})
                    </div>
                  )}
                </div>
                <div className="flex items-center gap-2">
                  <span className="font-mono text-xs text-slate-200">
                    {plainMode ? "Trust Score: " : "Evidence: "}
                    <strong className="text-sky-300">{(v.evidence_score * 100).toFixed(0)}%</strong>
                    {!plainMode && ` ± ${(v.uncertainty * 100).toFixed(0)}%`}
                  </span>
                  <VerificationBadge status={v.status} plainMode={plainMode} />
                </div>
              </div>

              {plainMode ? (
                <div className="mt-3 p-3 rounded-lg border border-sky-500/30 bg-sky-500/10 text-xs text-sky-100">
                  <strong className="text-sky-300">What This Verdict Means: </strong>
                  {plainVerificationLabel(v.status).explanation}
                </div>
              ) : (
                <p className="text-xs text-slate-200 mt-3">{v.decision_rationale}</p>
              )}

              <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-2.5 mt-3">
                {(v.checks || []).map((chk: any, idx: number) => (
                  <div
                    key={idx}
                    className={`p-3 rounded border text-[11px] ${
                      chk.passed ? "bg-emerald-500/5 border-emerald-500/25" : "bg-rose-500/10 border-rose-500/35"
                    }`}
                  >
                    <div className="flex items-center justify-between font-semibold text-slate-200">
                      <span className="flex items-center gap-1">
                        {chk.passed ? (
                          <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
                        ) : (
                          <XCircle className="w-3.5 h-3.5 text-rose-400" />
                        )}
                        {plainMode ? plainCheckName(chk.check_name) : chk.check_name}
                      </span>
                      <span className="font-mono text-slate-400">{(chk.score * 100).toFixed(0)}%</span>
                    </div>
                    {!plainMode && <p className="text-slate-400 mt-1">{chk.detail}</p>}
                  </div>
                ))}
              </div>

              {v.alternative_explanations?.length > 0 && (
                <div className="mt-3 p-3 rounded bg-lab-bg border border-lab-border text-[11px]">
                  <div className="font-semibold text-amber-300 mb-1">
                    {plainMode ? "Other Factors That Might Also Explain This" : "Alternative Explanations Investigated"}
                  </div>
                  {v.alternative_explanations.slice(0, plainMode ? 2 : 6).map((alt: string, i: number) => (
                    <div key={i} className="text-slate-300">• {alt}</div>
                  ))}
                </div>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

/* ============================================================================
 * 9. EXPERIMENTS / RUN HISTORY
 * ============================================================================ */
export function ExperimentsView({ activeDatasetId, plainMode }: SharedViewProps) {
  const [reg, setReg] = useState<any>(null);

  useEffect(() => {
    api.listAllExperiments(activeDatasetId || undefined).then(setReg).catch(() => {});
  }, [activeDatasetId]);

  const rows = [
    ...(reg?.statistical_experiments || []).map((e: any) => ({
      id: e.experiment_id,
      kind: plainMode ? "Math Check" : "Statistical",
      name: plainMode ? (e.variables || []).map(humanizeColumn).join(" vs. ") : e.method_name,
      summary: plainMode
        ? `${e.sample_size} rows checked`
        : `${e.variables?.join(", ")} · p=${e.p_value !== null ? Number(e.p_value).toExponential(2) : "—"} · effect=${e.effect_size}`,
      seed: e.random_seed,
      created_at: e.created_at,
    })),
    ...(reg?.causal_analyses || []).map((c: any) => ({
      id: c.analysis_id,
      kind: plainMode ? "Cause & Effect" : "Causal",
      name: plainMode
        ? `${humanizeColumn(c.treatment)} → ${humanizeColumn(c.outcome)}`
        : `${c.treatment} → ${c.outcome}`,
      summary: plainMode
        ? `${c.estimates?.length || 0} cross-check methods run`
        : `${c.epistemic_level} · E-val=${c.e_value ?? "—"} · ${c.estimates?.length || 0} estimators`,
      seed: 42,
      created_at: c.created_at,
    })),
    ...(reg?.modeling_runs || []).map((m: any) => ({
      id: m.run_id,
      kind: plainMode ? "Prediction AI" : "Predictive ML",
      name: plainMode ? `Winner: ${m.best_model_name}` : `${m.task_type}: ${m.best_model_name}`,
      summary: plainMode
        ? plainModelScoreText(m.final_test_metrics, m.task_type)
        : `test=${JSON.stringify(m.final_test_metrics)}`,
      seed: m.random_seed,
      created_at: m.created_at,
    })),
  ].sort((a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime());

  return (
    <div>
      <SectionHeader
        title={plainMode ? "Run History — Every Analysis Saved" : "Reproducible Experiments Registry"}
        subtitle={
          plainMode
            ? "A complete timeline of every math check, cause-and-effect test, and AI model ARAV has run."
            : "Immutable chronological audit log of every statistical test, causal identification run, and predictive model evaluation."
        }
      />
      {rows.length === 0 ? (
        <EmptyState title="No runs saved yet" detail="Run analyses or an Auto-Investigation to populate your run history." />
      ) : (
        <div className="rounded-lg border border-lab-border bg-lab-surface overflow-hidden">
          <table className={`w-full text-xs ${plainMode ? "" : "font-mono"}`}>
            <thead className="bg-lab-bg text-[10px] uppercase text-slate-400">
              <tr>
                {!plainMode && <th className="text-left px-3 py-2">Experiment ID</th>}
                <th className="text-left px-3 py-2">{plainMode ? "Type" : "Engine"}</th>
                <th className="text-left px-3 py-2">{plainMode ? "What Was Checked" : "Method / Target"}</th>
                <th className="text-left px-3 py-2">{plainMode ? "Result" : "Key Result"}</th>
                {!plainMode && <th className="text-right px-3 py-2">Seed</th>}
              </tr>
            </thead>
            <tbody className="divide-y divide-lab-border/60">
              {rows.map((r) => (
                <tr key={r.id} className="hover:bg-lab-elevated/40">
                  {!plainMode && <td className="px-3 py-2 text-sky-300">{r.id}</td>}
                  <td className="px-3 py-2 text-sky-300 font-medium">{r.kind}</td>
                  <td className="px-3 py-2 text-slate-100">{r.name}</td>
                  <td className="px-3 py-2 text-slate-300 max-w-md truncate">{r.summary}</td>
                  {!plainMode && <td className="px-3 py-2 text-right text-slate-400">{r.seed}</td>}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}

/* ============================================================================
 * 10. ARAV-BENCH / ACCURACY BENCHMARK
 * ============================================================================ */
export function BenchmarkView({ plainMode }: { plainMode: boolean }) {
  const [benchmarks, setBenchmarks] = useState<any[]>([]);
  const [split, setSplit] = useState<"train" | "dev" | "held_out_eval">("held_out_eval");
  const [running, setRunning] = useState(false);

  const load = async () => {
    const res = await api.listBenchmarks();
    setBenchmarks(res.benchmarks || []);
  };

  useEffect(() => {
    load();
  }, []);

  const handleRun = async () => {
    setRunning(true);
    try {
      await api.runBenchmark(split);
      await load();
    } finally {
      setRunning(false);
    }
  };

  const latest = benchmarks[0];
  const dims = latest ? Object.keys(latest.dimension_summary || {}) : [];
  const chartOpt = latest
    ? {
        tooltip: { trigger: "axis" },
        legend: {
          data: plainMode ? ["ARAV", "Basic Baseline"] : ["ARAV", "Naive Baseline"],
          textStyle: { color: "#CBD5E1" },
          top: 0,
        },
        xAxis: {
          type: "category",
          data: dims.map((d) => (plainMode ? plainBenchmarkDimension(d) : d)),
          axisLabel: { rotate: 24, fontSize: 10 },
        },
        yAxis: { type: "value", min: 0, max: 1 },
        series: [
          {
            name: "ARAV",
            type: "bar",
            data: dims.map((d) => latest.dimension_summary[d].arav_mean),
            itemStyle: { color: "#38BDF8" },
          },
          {
            name: plainMode ? "Basic Baseline" : "Naive Baseline",
            type: "bar",
            data: dims.map((d) => latest.dimension_summary[d].baseline_mean),
            itemStyle: { color: "#475569" },
          },
        ],
      }
    : null;

  return (
    <div>
      <SectionHeader
        title={plainMode ? "Accuracy Benchmark — How Reliable Is ARAV?" : "ARAV-Bench — Autonomous Data Science Evaluation Suite"}
        subtitle={
          plainMode
            ? "Tests ARAV on tough trap scenarios (hidden causes, fake patterns, spoiler columns, and real medical data) and compares it against a basic automated baseline."
            : "Controlled synthetic SCM ground-truth scenarios (confounding, Simpson's paradox, multiple-testing null, leakage, underpowered abstention) + external real-world validation across disjoint train/dev/held-out splits."
        }
        action={
          <div className="flex items-center gap-2">
            {!plainMode && (
              <select
                value={split}
                onChange={(e) => setSplit(e.target.value as any)}
                className="rounded bg-lab-surface border border-lab-border px-2.5 py-1.5 text-xs text-slate-200"
              >
                <option value="held_out_eval">held_out_eval</option>
                <option value="dev">dev</option>
                <option value="train">train</option>
              </select>
            )}
            <button
              onClick={handleRun}
              disabled={running}
              className="px-3 py-1.5 rounded bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold text-xs flex items-center gap-1.5 disabled:opacity-50"
            >
              <Play className="w-3.5 h-3.5" />
              {running ? "Running Tests..." : plainMode ? "Run Accuracy Test" : "Run ARAV-Bench"}
            </button>
          </div>
        }
      />

      {!latest ? (
        <EmptyState
          title="No benchmark run yet"
          detail="Click 'Run Accuracy Test' to compare ARAV against a basic baseline."
        />
      ) : (
        <div className="space-y-6">
          <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
            <div className="p-4 rounded-lg border border-lab-border bg-lab-surface">
              <div className="text-[10px] uppercase text-slate-400">
                {plainMode ? "ARAV Overall Score" : "ARAV Scientific Score"}
              </div>
              <div className="text-2xl font-mono font-semibold text-sky-400 mt-1">
                {plainMode ? `${(latest.overall_arav_score * 100).toFixed(0)}%` : latest.overall_arav_score.toFixed(3)}
              </div>
            </div>
            <div className="p-4 rounded-lg border border-lab-border bg-lab-surface">
              <div className="text-[10px] uppercase text-slate-400">
                {plainMode ? "Basic Baseline Score" : "Naive Baseline Score"}
              </div>
              <div className="text-2xl font-mono font-semibold text-slate-400 mt-1">
                {plainMode
                  ? `${(latest.overall_baseline_score * 100).toFixed(0)}%`
                  : latest.overall_baseline_score.toFixed(3)}
              </div>
            </div>
            <div className="p-4 rounded-lg border border-lab-border bg-lab-surface">
              <div className="text-[10px] uppercase text-slate-400">
                {plainMode ? "ARAV Advantage" : "Net Gain (Δ)"}
              </div>
              <div className="text-2xl font-mono font-semibold text-emerald-400 mt-1">
                {plainMode
                  ? `+${((latest.overall_arav_score - latest.overall_baseline_score) * 100).toFixed(0)} pts`
                  : `+${(latest.overall_arav_score - latest.overall_baseline_score).toFixed(3)}`}
              </div>
            </div>
            <div className="p-4 rounded-lg border border-lab-border bg-lab-surface">
              <div className="text-[10px] uppercase text-slate-400">{plainMode ? "Total Time" : "Split / Runtime"}</div>
              <div className="text-sm font-mono text-slate-200 mt-2">
                {plainMode ? `${latest.total_runtime_seconds}s` : `${latest.split} · ${latest.total_runtime_seconds}s`}
              </div>
            </div>
          </div>

          {chartOpt && (
            <div className="p-5 rounded-lg border border-lab-border bg-lab-surface">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-100 mb-2">
                <Award className="w-4 h-4 text-sky-400" />
                {plainMode ? "Score Breakdown (Higher Is Better)" : "10-Dimension Comparison (ARAV vs. Naive Baseline)"}
              </div>
              <EChartBox option={chartOpt} height={300} />
            </div>
          )}

          <div className="rounded-lg border border-lab-border bg-lab-surface overflow-hidden">
            <table className={`w-full text-xs ${plainMode ? "" : "font-mono"}`}>
              <thead className="bg-lab-bg text-[10px] uppercase text-slate-400">
                <tr>
                  <th className="text-left px-3 py-2">{plainMode ? "Test Scenario" : "Scenario"}</th>
                  <th className="text-left px-3 py-2">{plainMode ? "Source" : "Data Type"}</th>
                  <th className="text-left px-3 py-2">{plainMode ? "ARAV Outcome" : "ARAV Decision"}</th>
                  <th className="text-right px-3 py-2">Time</th>
                  <th className="text-left px-3 py-2">{plainMode ? "Issues Found" : "Failure Notes"}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-lab-border/60">
                {latest.scenarios.map((s: any) => (
                  <tr key={s.scenario_id}>
                    <td className="px-3 py-2 text-slate-100 font-medium">{s.scenario_name}</td>
                    <td className="px-3 py-2">
                      <span
                        className={`px-1.5 py-0.5 rounded text-[10px] ${
                          s.is_synthetic ? "bg-indigo-500/15 text-indigo-300" : "bg-emerald-500/15 text-emerald-300"
                        }`}
                      >
                        {s.is_synthetic ? (plainMode ? "Controlled Test" : "Synthetic SCM") : "Real-World Data"}
                      </span>
                    </td>
                    <td className="px-3 py-2 text-sky-300">
                      {plainMode ? humanizeColumn(s.arav_decision || "") : s.arav_decision}
                    </td>
                    <td className="px-3 py-2 text-right text-slate-400">{s.arav_runtime_seconds}s</td>
                    <td className="px-3 py-2 text-rose-300">{s.failure_notes?.join("; ") || "None"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}

/* ============================================================================
 * 11. RESEARCH REPORTS / REPORTS
 * ============================================================================ */
export function ReportsView({ activeDatasetId, plainMode }: SharedViewProps) {
  const [reports, setReports] = useState<any[]>([]);
  const [selected, setSelected] = useState<any>(null);

  const selectReport = async (rep: any) => {
    setSelected(rep);
    try {
      const full = await api.getReport(rep.report_id);
      setSelected(full);
    } catch {
      /* fallback to summary */
    }
  };

  useEffect(() => {
    api
      .listReports(activeDatasetId || undefined)
      .then((r) => {
        const list = r.reports || [];
        setReports(list);
        if (list.length > 0) selectReport(list[0]);
      })
      .catch(() => {});
  }, [activeDatasetId]);

  return (
    <div>
      <SectionHeader
        title={plainMode ? "Reports — Ready to Read & Download" : "Reproducible Research Reports"}
        subtitle={
          plainMode
            ? "Complete summaries combining what ARAV found, what passed fact-checking, what was rejected, and key limitations."
            : "Publication-structured scientific reports where every conclusion traces directly to persisted statistical, causal, modeling, and verification experiment IDs."
        }
      />
      {reports.length === 0 ? (
        <EmptyState title="No reports yet" detail="Run an Auto-Investigation to compile a full shareable report." />
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-4 gap-5">
          <div className="space-y-2">
            {reports.map((rep) => (
              <button
                key={rep.report_id}
                onClick={() => selectReport(rep)}
                className={`w-full text-left p-3 rounded-lg border transition ${
                  selected?.report_id === rep.report_id
                    ? "bg-sky-500/15 border-sky-500/50 text-slate-100"
                    : "bg-lab-surface border-lab-border text-slate-400 hover:text-slate-200"
                }`}
              >
                <div className="flex items-center gap-1.5 text-xs font-semibold">
                  <FileText className="w-3.5 h-3.5 text-sky-400" />
                  {rep.title}
                </div>
                {!plainMode && <div className="text-[10px] font-mono text-slate-500 mt-1">{rep.report_id}</div>}
              </button>
            ))}
          </div>

          {selected && (
            <div className="lg:col-span-3 rounded-lg border border-lab-border bg-lab-surface p-6 space-y-5">
              <div className="flex items-start justify-between gap-4 border-b border-lab-border pb-4">
                <div>
                  <h2 className="text-base font-semibold text-slate-100">{selected.title}</h2>
                  {!plainMode && (
                    <div className="text-[11px] font-mono text-slate-400 mt-1">
                      {selected.report_id} · investigation={selected.investigation_id} · sha256=
                      {selected.reproducibility?.dataset_sha256?.slice(0, 14)}…
                    </div>
                  )}
                </div>
                <a
                  href={api.getReportMarkdownUrl(selected.report_id)}
                  target="_blank"
                  rel="noreferrer"
                  className="px-3 py-1.5 rounded bg-lab-elevated border border-lab-border text-xs text-sky-300 hover:text-sky-200 flex items-center gap-1.5"
                >
                  <Download className="w-3.5 h-3.5" />
                  {plainMode ? "Download Report (.md)" : "Export Markdown"}
                </a>
              </div>

              <div>
                <h3 className="text-xs uppercase tracking-wider text-sky-400 font-semibold mb-1.5">
                  {plainMode ? "Bottom Line Summary" : "Executive Summary"}
                </h3>
                <p className="text-xs text-slate-200 leading-relaxed">{selected.executive_summary}</p>
              </div>

              <div>
                <h3 className="text-xs uppercase tracking-wider text-sky-400 font-semibold mb-1.5">
                  {plainMode ? "Fact-Check Results" : `Verification Verdicts (${selected.verification_results?.length || 0})`}
                </h3>
                <div className="space-y-2">
                  {(selected.verification_results || []).map((v: any) => (
                    <div key={v.verification_id} className="p-2.5 rounded bg-lab-bg border border-lab-border flex items-start justify-between gap-2 text-xs">
                      <div>
                        <div className="font-medium text-slate-200">
                          {plainMode ? humanizeColumn(v.claim_summary) : v.claim_summary}
                        </div>
                        <div className="text-[11px] text-slate-400 mt-0.5">
                          {plainMode ? plainVerificationLabel(v.status).explanation : v.rationale}
                        </div>
                      </div>
                      <VerificationBadge status={v.status} plainMode={plainMode} />
                    </div>
                  ))}
                </div>
              </div>

              <div>
                <h3 className="text-xs uppercase tracking-wider text-sky-400 font-semibold mb-1.5">
                  {plainMode ? "Things to Keep in Mind" : "Limitations & Epistemic Boundaries"}
                </h3>
                <ul className="list-disc pl-4 space-y-1 text-xs text-slate-400">
                  {(selected.limitations || []).map((l: string, i: number) => (
                    <li key={i}>{l}</li>
                  ))}
                </ul>
              </div>

              {!plainMode && (
                <div>
                  <h3 className="text-xs uppercase tracking-wider text-sky-400 font-semibold mb-1.5">
                    Reproducibility Manifest
                  </h3>
                  <pre className="p-3 rounded bg-lab-bg border border-lab-border text-[11px] font-mono text-slate-300 overflow-x-auto">
                    {JSON.stringify(selected.reproducibility, null, 2)}
                  </pre>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  );
}

/* ============================================================================
 * 12. SYSTEM SETTINGS / SETTINGS
 * ============================================================================ */
export function SettingsView({ plainMode }: { plainMode: boolean }) {
  const [cfg, setCfg] = useState<any>(null);

  useEffect(() => {
    api.getSettings().then(setCfg).catch(() => {});
  }, []);

  const plainGuards = [
    "Your data stays local — raw rows are never sent to outside AI services.",
    "All calculations run using real math & statistics libraries — never AI text guessing.",
    "Spoiler columns that give away answers are automatically flagged and excluded.",
    "Files are checked for size and format safety before opening.",
    "Prediction winners are always tested on brand-new unseen data.",
  ];

  return (
    <div>
      <SectionHeader
        title={plainMode ? "Settings & Safety Rules" : "System Settings & Security Posture"}
        subtitle={
          plainMode
            ? "How ARAV keeps your data safe and prevents misleading results."
            : "Live runtime configuration, deterministic computation engines, upload isolation policies, and optional LLM coordination status."
        }
      />
      {!cfg ? (
        <EmptyState title="Loading settings..." detail="Fetching runtime status from backend." />
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <div className={`rounded-lg border border-lab-border bg-lab-surface p-5 space-y-2.5 text-xs ${plainMode ? "" : "font-mono"}`}>
            <h2 className="text-sm font-sans font-semibold text-slate-100 mb-3">
              {plainMode ? "System Status" : "Runtime Configuration"}
            </h2>
            {(plainMode
              ? [
                  ["Privacy Mode", "100% Local & Offline Math (No external AI key needed)"],
                  ["Maximum File Size", `${cfg.max_upload_mb} MB per upload`],
                  ["Fast File Checker", cfg.rust_kernel_available ? "Active (Rust Engine)" : "Standard Python"],
                  ["Cause & Effect Engine", cfg.dowhy_available ? "Active" : "Standard"],
                  ["Data Storage", cfg.database_backend === "sqlite" ? "Local Database (SQLite)" : "PostgreSQL"],
                ]
              : [
                  ["Environment", cfg.environment],
                  ["Execution Mode", cfg.execution_mode],
                  ["Database Backend", cfg.database_backend],
                  ["Max Upload Size", `${cfg.max_upload_mb} MB`],
                  ["Rate Limit", `${cfg.rate_limit_per_minute} req/min`],
                  ["API Key Auth", cfg.auth_required ? "Enabled" : "Open Local Dev"],
                  ["Default Seed", cfg.default_random_seed],
                  ["Rust Streaming Kernel", cfg.rust_kernel_available ? "Active (Compiled)" : "Python Fallback"],
                  ["DoWhy Causal Engine", cfg.dowhy_available ? "Active" : "Unavailable"],
                  ["XGBoost / LightGBM", `${cfg.xgboost_available ? "XGB" : "HistGB"} / ${cfg.lightgbm_available ? "LGBM" : "HistGB"}`],
                ]
            ).map(([k, v]) => (
              <div key={String(k)} className="flex justify-between py-1.5 border-b border-lab-border/50">
                <span className="text-slate-400">{k}</span>
                <span className="text-sky-300">{String(v)}</span>
              </div>
            ))}
          </div>

          <div className="rounded-lg border border-lab-border bg-lab-surface p-5">
            <h2 className="text-sm font-semibold text-slate-100 mb-3">
              {plainMode ? "Built-In Safety Protections" : "Active Security & Scientific Guardrails"}
            </h2>
            <ul className="space-y-2 text-xs text-slate-300">
              {(plainMode ? plainGuards : cfg.security_controls || []).map((c: string, i: number) => (
                <li key={i} className="flex items-start gap-2">
                  <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />
                  <span>{c}</span>
                </li>
              ))}
            </ul>
          </div>
        </div>
      )}
    </div>
  );
}
