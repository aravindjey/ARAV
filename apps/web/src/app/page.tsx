/* eslint-disable @typescript-eslint/no-explicit-any */
"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  Award,
  BarChart3,
  Cpu,
  Database,
  FileText,
  FlaskConical,
  GitBranch,
  History,
  LayoutDashboard,
  Settings,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { api } from "@/lib/api";
import {
  CausalIntelligenceView,
  DatasetsView,
  DiscoveryLabView,
  HypothesesView,
  OverviewView,
  StatisticalResearchView,
} from "@/components/views/CoreViews";
import {
  BenchmarkView,
  ExperimentsView,
  PredictiveModelingView,
  ReportsView,
  SettingsView,
  VerificationCenterView,
} from "@/components/views/AdvancedViews";

const NAV_ITEMS = [
  { id: "overview", label: "Overview", plainLabel: "Summary", icon: LayoutDashboard },
  { id: "datasets", label: "Datasets", plainLabel: "Your Data", icon: Database },
  { id: "discovery", label: "Discovery Lab", plainLabel: "Auto-Investigate", icon: Sparkles },
  { id: "hypotheses", label: "Hypotheses", plainLabel: "Key Questions", icon: FlaskConical },
  { id: "statistics", label: "Statistical Research", plainLabel: "Math Checks", icon: BarChart3 },
  { id: "causal", label: "Causal Intelligence", plainLabel: "Cause & Effect", icon: GitBranch },
  { id: "modeling", label: "Predictive Modeling", plainLabel: "Predictions & AI", icon: Cpu },
  { id: "verification", label: "Verification Center", plainLabel: "Fact-Check Center", icon: ShieldCheck },
  { id: "experiments", label: "Experiments", plainLabel: "Run History", icon: History },
  { id: "benchmark", label: "ARAV-Bench", plainLabel: "Accuracy Benchmark", icon: Award },
  { id: "reports", label: "Research Reports", plainLabel: "Reports", icon: FileText },
  { id: "settings", label: "System Settings", plainLabel: "Settings", icon: Settings },
] as const;

export default function AravWorkstation() {
  const [activeTab, setActiveTab] = useState<string>("overview");
  const [datasets, setDatasets] = useState<any[]>([]);
  const [activeDatasetId, setActiveDatasetId] = useState<string | null>(null);
  const [health, setHealth] = useState<any>(null);
  const [plainMode, setPlainMode] = useState<boolean>(true);

  const refreshAll = useCallback(async () => {
    try {
      const [h, dsRes] = await Promise.all([api.health(), api.listDatasets()]);
      setHealth(h);
      const list = dsRes.datasets || [];
      setDatasets(list);
      setActiveDatasetId((prev) => prev || (list[0]?.dataset_id ?? null));
    } catch {
      setHealth(null);
    }
  }, []);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  const sharedProps = {
    datasets,
    activeDatasetId,
    setActiveDatasetId,
    onRefreshAll: refreshAll,
    onNavigate: setActiveTab,
    plainMode,
  };

  return (
    <div className="flex min-h-screen bg-lab-bg text-slate-200">
      {/* Persistent Research Navigation Sidebar */}
      <aside className="w-60 shrink-0 border-r border-lab-border bg-lab-surface flex flex-col">
        <div className="px-4 py-4 border-b border-lab-border">
          <div className="flex items-center gap-2">
            <div className="w-7 h-7 rounded bg-sky-500/20 border border-sky-500/40 flex items-center justify-center">
              <Activity className="w-4 h-4 text-sky-400" />
            </div>
            <div>
              <div className="text-sm font-bold tracking-wider text-slate-100">ARAV</div>
              <div className="text-[10px] font-mono text-slate-400 leading-tight">
                Autonomous Research
              </div>
            </div>
          </div>
        </div>

        <nav className="flex-1 px-2.5 py-3 space-y-0.5 overflow-y-auto" aria-label="Main Navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => setActiveTab(item.id)}
                className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-md text-xs font-medium transition ${
                  active
                    ? "bg-sky-500/15 text-sky-300 border border-sky-500/30"
                    : "text-slate-400 hover:text-slate-200 hover:bg-lab-elevated/60 border border-transparent"
                }`}
              >
                <Icon className="w-3.5 h-3.5 shrink-0" />
                <span>{plainMode ? item.plainLabel : item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-3 border-t border-lab-border text-[10px] font-mono space-y-1.5">
          <div className="flex items-center justify-between">
            <span className="text-slate-500">API ENGINE</span>
            <span className={health ? "text-emerald-400" : "text-rose-400"}>
              {health ? "● ONLINE" : "● OFFLINE"}
            </span>
          </div>
          {health && (
            <div className="flex items-center justify-between text-slate-400">
              <span>MODE</span>
              <span className="text-sky-300">{health.mode}</span>
            </div>
          )}
        </div>
      </aside>

      {/* Main Research Workstation Canvas */}
      <main className="flex-1 min-w-0 flex flex-col">
        {/* Top Context Strip */}
        <header className="h-12 border-b border-lab-border bg-lab-surface/70 px-6 flex items-center justify-between gap-4">
          <div className="flex items-center gap-1 rounded-md bg-lab-bg border border-lab-border p-0.5 shrink-0">
            <button
              onClick={() => setPlainMode(true)}
              className={`px-2.5 py-1 rounded text-[11px] font-medium transition ${
                plainMode
                  ? "bg-sky-500/25 text-sky-200 border border-sky-500/40"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Plain English
            </button>
            <button
              onClick={() => setPlainMode(false)}
              className={`px-2.5 py-1 rounded text-[11px] font-medium transition ${
                !plainMode
                  ? "bg-indigo-500/25 text-indigo-200 border border-indigo-500/40"
                  : "text-slate-400 hover:text-slate-200"
              }`}
            >
              Technical
            </button>
          </div>
          <div className="flex items-center gap-2 shrink-0">
            <span className="text-[10px] uppercase font-mono text-slate-500">Active Dataset:</span>
            <select
              value={activeDatasetId || ""}
              onChange={(e) => setActiveDatasetId(e.target.value)}
              className="rounded bg-lab-bg border border-lab-border px-2.5 py-1 text-xs text-slate-200 max-w-xs"
            >
              {datasets.length === 0 ? (
                <option value="">None loaded</option>
              ) : (
                datasets.map((ds) => (
                  <option key={ds.dataset_id} value={ds.dataset_id}>
                    {ds.name}
                  </option>
                ))
              )}
            </select>
          </div>
        </header>

        <div className="flex-1 p-6 overflow-y-auto max-w-[1520px] w-full mx-auto">
          {activeTab === "overview" && <OverviewView {...sharedProps} />}
          {activeTab === "datasets" && <DatasetsView {...sharedProps} />}
          {activeTab === "discovery" && <DiscoveryLabView {...sharedProps} />}
          {activeTab === "hypotheses" && <HypothesesView {...sharedProps} />}
          {activeTab === "statistics" && <StatisticalResearchView {...sharedProps} />}
          {activeTab === "causal" && <CausalIntelligenceView {...sharedProps} />}
          {activeTab === "modeling" && <PredictiveModelingView {...sharedProps} />}
          {activeTab === "verification" && <VerificationCenterView {...sharedProps} />}
          {activeTab === "experiments" && <ExperimentsView {...sharedProps} />}
          {activeTab === "benchmark" && <BenchmarkView plainMode={plainMode} />}
          {activeTab === "reports" && <ReportsView {...sharedProps} />}
          {activeTab === "settings" && <SettingsView plainMode={plainMode} />}
        </div>
      </main>
    </div>
  );
}
