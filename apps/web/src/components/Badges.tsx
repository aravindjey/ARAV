"use client";

import React from "react";
import { plainEpistemicLabel, plainVerificationLabel } from "@/lib/plainEnglish";

export function VerificationBadge({ status, plainMode = false }: { status: string; plainMode?: boolean }) {
  const normalized = (status || "").toLowerCase();
  const styles: Record<string, string> = {
    supported: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
    partially_supported: "bg-sky-500/15 text-sky-300 border-sky-500/40",
    rejected: "bg-rose-500/15 text-rose-300 border-rose-500/40",
    requires_additional_evidence: "bg-amber-500/15 text-amber-300 border-amber-500/40",
    inconclusive: "bg-slate-500/20 text-slate-300 border-slate-500/40",
    completed: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
    running: "bg-sky-500/15 text-sky-300 border-sky-500/40",
    failed: "bg-rose-500/15 text-rose-300 border-rose-500/40",
  };
  const cls = styles[normalized] || "bg-slate-700/40 text-slate-300 border-slate-600";
  const text =
    plainMode &&
    ["supported", "partially_supported", "rejected", "requires_additional_evidence", "inconclusive"].includes(
      normalized
    )
      ? plainVerificationLabel(normalized).label
      : normalized.replaceAll("_", " ");
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded border text-[11px] font-mono uppercase tracking-wider ${cls}`}
    >
      {text}
    </span>
  );
}

export function EpistemicBadge({ level, plainMode = false }: { level: string; plainMode?: boolean }) {
  const norm = (level || "").toLowerCase();
  const map: Record<string, string> = {
    identified_causal_effect: "bg-emerald-500/10 text-emerald-300 border-emerald-500/30",
    experimental_evidence: "bg-emerald-500/20 text-emerald-200 border-emerald-400/50",
    predictive_relationship: "bg-indigo-500/15 text-indigo-300 border-indigo-500/30",
    observational_association: "bg-sky-500/10 text-sky-300 border-sky-500/30",
    unsupported_causal_claim: "bg-rose-500/15 text-rose-300 border-rose-500/40",
  };
  const cls = map[norm] || "bg-slate-800 text-slate-300 border-slate-700";
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded border text-[10px] font-mono uppercase tracking-wide ${cls}`}
    >
      {plainMode ? plainEpistemicLabel(norm) : norm.replaceAll("_", " ")}
    </span>
  );
}

export function SectionHeader({
  title,
  subtitle,
  action,
}: {
  title: string;
  subtitle: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex flex-wrap items-start justify-between gap-4 pb-4 border-b border-lab-border mb-6">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-slate-100">{title}</h1>
        <p className="text-xs text-slate-400 mt-1 max-w-3xl">{subtitle}</p>
      </div>
      {action && <div className="flex items-center gap-2">{action}</div>}
    </div>
  );
}

export function EmptyState({ title, detail, action }: { title: string; detail: string; action?: React.ReactNode }) {
  return (
    <div className="rounded-lg border border-dashed border-lab-border bg-lab-surface/60 p-10 text-center">
      <p className="text-sm font-medium text-slate-200">{title}</p>
      <p className="text-xs text-slate-400 mt-1.5 max-w-md mx-auto">{detail}</p>
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}
