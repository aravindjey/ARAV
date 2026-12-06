/* eslint-disable @typescript-eslint/no-explicit-any */
"use client";

import React, { useEffect, useState } from "react";
import { CheckCircle2, Compass, Cpu, Database, ShieldAlert, XCircle } from "lucide-react";
import { api } from "@/lib/api";
import {
  explainCausalFinding,
  explainModelingRun,
  explainQualityScore,
  humanizeColumn,
  plainVerificationLabel,
} from "@/lib/plainEnglish";

interface PlainEnglishDigestProps {
  activeDatasetId: string | null;
  onNavigate: (tab: string) => void;
}

export function PlainEnglishDigest({ activeDatasetId, onNavigate }: PlainEnglishDigestProps) {
  const [bundle, setBundle] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!activeDatasetId) {
      setBundle(null);
      return;
    }
    setLoading(true);
    Promise.all([
      api.getDataset(activeDatasetId),
      api.listVerifications(activeDatasetId),
      api.listCausalAnalyses(activeDatasetId),
      api.listModelingRuns(activeDatasetId),
    ])
      .then(([ds, ver, cau, mdl]) => {
        setBundle({
          dataset: ds.dataset,
          profile: ds.profile,
          verifications: ver.verifications || [],
          causal: cau.analyses || [],
          modeling: (mdl.runs || [])[0] || null,
        });
      })
      .catch(() => setBundle(null))
      .finally(() => setLoading(false));
  }, [activeDatasetId]);

  if (!activeDatasetId) return null;
  if (loading) {
    return (
      <div className="mb-6 rounded-xl border border-sky-500/30 bg-sky-500/5 p-5 text-xs text-sky-200">
        Preparing plain-English summary for the active dataset...
      </div>
    );
  }
  if (!bundle) return null;

  const { dataset, profile, verifications, causal, modeling } = bundle;
  const supported = verifications.filter(
    (v: any) => v.status === "supported" || v.status === "partially_supported"
  );
  const rejected = verifications.filter((v: any) => v.status === "rejected");
  const modelPlain = modeling ? explainModelingRun(modeling) : null;
  const leakNames = (profile?.leakage_warnings || []).map((l: any) => l.feature);

  return (
    <div className="mb-6 rounded-xl border border-sky-500/35 bg-gradient-to-br from-lab-surface via-lab-surface to-sky-950/20 p-5 space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-lab-border pb-3">
        <div>
          <span className="inline-flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-sky-300">
            <Compass className="w-3.5 h-3.5" />
            Plain-English Summary — {dataset.name}
          </span>
          <p className="text-xs text-slate-300 mt-1">
            No statistical jargon: what your data looks like, what held up under fact-checking, what was rejected, and how accurate the prediction model is.
          </p>
        </div>
        <button
          onClick={() => onNavigate("reports")}
          className="px-3 py-1.5 rounded bg-sky-500/20 hover:bg-sky-500/30 border border-sky-500/40 text-xs font-medium text-sky-200"
        >
          Open Full Report
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* 1. Data Health */}
        <div className="rounded-lg border border-lab-border bg-lab-bg/70 p-4">
          <div className="flex items-center justify-between mb-2">
            <h3 className="text-xs font-semibold text-slate-100 flex items-center gap-1.5">
              <Database className="w-4 h-4 text-sky-400" />
              1. Is the Data Clean?
            </h3>
            <button onClick={() => onNavigate("datasets")} className="text-[11px] text-sky-400 hover:underline">
              Explore Data →
            </button>
          </div>
          <p className="text-xs text-slate-200 leading-relaxed">
            Your file has <strong>{dataset.row_count.toLocaleString()} rows</strong> and{" "}
            <strong>{dataset.column_count} columns</strong>.{" "}
            {explainQualityScore(profile?.quality?.overall_score, profile?.duplicate_row_count || 0, leakNames)}
          </p>
        </div>

        {/* 2. Prediction Model Quality */}
        <div className="rounded-lg border border-lab-border bg-lab-bg/70 p-4">
          <div className="flex items-center justify-between mb-2">
            <h3 className="text-xs font-semibold text-slate-100 flex items-center gap-1.5">
              <Cpu className="w-4 h-4 text-indigo-400" />
              2. How Well Does the Prediction Model Work?
            </h3>
            <button onClick={() => onNavigate("modeling")} className="text-[11px] text-sky-400 hover:underline">
              Model Details →
            </button>
          </div>
          {modelPlain ? (
            <div className="space-y-1.5">
              <div className="flex items-center gap-2">
                <span
                  className={`px-2 py-0.5 rounded text-[10px] font-semibold uppercase ${
                    modelPlain.grade === "Strong"
                      ? "bg-emerald-500/20 text-emerald-300"
                      : modelPlain.grade === "Good"
                        ? "bg-sky-500/20 text-sky-300"
                        : "bg-amber-500/20 text-amber-300"
                  }`}
                >
                  {modelPlain.grade} Result
                </span>
                <span className="text-xs font-medium text-slate-100">{modelPlain.headline}</span>
              </div>
              <ul className="space-y-1 text-xs text-slate-300 pl-1">
                {modelPlain.bullets.slice(0, 3).map((b, i) => (
                  <li key={i}>• {b}</li>
                ))}
              </ul>
            </div>
          ) : (
            <p className="text-xs text-slate-400">No prediction model has been trained on this dataset yet.</p>
          )}
        </div>

        {/* 3. Verified Takeaways & Cause-and-Effect */}
        <div className="rounded-lg border border-emerald-500/25 bg-emerald-500/5 p-4">
          <div className="flex items-center justify-between mb-2">
            <h3 className="text-xs font-semibold text-emerald-300 flex items-center gap-1.5">
              <CheckCircle2 className="w-4 h-4" />
              3. What Actually Held Up ({supported.length} Verified)
            </h3>
            <button onClick={() => onNavigate("causal")} className="text-[11px] text-emerald-300 hover:underline">
              Cause & Effect →
            </button>
          </div>
          <div className="space-y-2 text-xs text-slate-200">
            {causal.slice(0, 2).map((c: any) => (
              <p key={c.analysis_id} className="leading-relaxed">
                <strong className="text-emerald-300">Cause & Effect Check:</strong> {explainCausalFinding(c)}
              </p>
            ))}
            {supported.slice(0, 3).map((v: any) => (
              <div key={v.verification_id} className="flex items-start gap-1.5 text-slate-300">
                <span className="text-emerald-400">✓</span>
                <span>
                  <strong>{humanizeColumn(v.claim_summary)}</strong> —{" "}
                  {plainVerificationLabel(v.status).label} ({Math.round(v.evidence_score * 100)}% confidence)
                </span>
              </div>
            ))}
            {supported.length === 0 && causal.length === 0 && (
              <p className="text-slate-400">Run an investigation in Discovery Lab to generate verified takeaways.</p>
            )}
          </div>
        </div>

        {/* 4. Rejected / Do Not Trust */}
        <div className="rounded-lg border border-rose-500/25 bg-rose-500/5 p-4">
          <div className="flex items-center justify-between mb-2">
            <h3 className="text-xs font-semibold text-rose-300 flex items-center gap-1.5">
              <ShieldAlert className="w-4 h-4" />
              4. What ARAV Rejected & Stopped You From Trusting ({rejected.length})
            </h3>
            <button onClick={() => onNavigate("verification")} className="text-[11px] text-rose-300 hover:underline">
              Fact-Check Center →
            </button>
          </div>
          {rejected.length === 0 ? (
            <p className="text-xs text-slate-300">
              No false or misleading claims were triggered on this dataset so far.
            </p>
          ) : (
            <div className="space-y-2 text-xs text-slate-300">
              {rejected.slice(0, 3).map((v: any) => (
                <div key={v.verification_id} className="flex items-start gap-1.5">
                  <XCircle className="w-3.5 h-3.5 text-rose-400 shrink-0 mt-0.5" />
                  <div>
                    <strong className="text-slate-100">{humanizeColumn(v.claim_summary)}</strong>
                    <div className="text-[11px] text-slate-400">
                      Why rejected: {plainVerificationLabel(v.status).explanation}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
