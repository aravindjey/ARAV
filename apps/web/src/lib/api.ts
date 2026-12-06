/* eslint-disable @typescript-eslint/no-explicit-any */
/** Typed REST client connecting ARAV Workstation directly to the live FastAPI backend. */

export const API_BASE =
  process.env.NEXT_PUBLIC_API_BASE_URL?.replace(/\/$/, "") || "http://localhost:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    headers: {
      ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
      ...(init?.headers || {}),
    },
    cache: "no-store",
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      detail = err.detail || JSON.stringify(err);
    } catch {
      detail = await res.text();
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => request<any>("/api/v1/health"),
  overview: () => request<any>("/api/v1/overview"),

  // Datasets & EDA
  listDatasets: () => request<{ datasets: any[] }>("/api/v1/datasets"),
  getDataset: (id: string) => request<any>(`/api/v1/datasets/${id}`),
  previewDataset: (id: string, limit = 20, offset = 0) =>
    request<any>(`/api/v1/datasets/${id}/preview?limit=${limit}&offset=${offset}`),
  uploadDataset: (file: File, name?: string, description?: string) => {
    const fd = new FormData();
    fd.append("file", file);
    if (name) fd.append("name", name);
    if (description) fd.append("description", description);
    return request<any>("/api/v1/datasets/upload", { method: "POST", body: fd });
  },
  loadSampleDataset: () => request<any>("/api/v1/datasets/load-sample", { method: "POST" }),
  runEda: (id: string) => request<any>(`/api/v1/datasets/${id}/eda`, { method: "POST" }),

  // Investigations
  listInvestigations: (datasetId?: string) =>
    request<{ investigations: any[] }>(
      `/api/v1/investigations${datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : ""}`
    ),
  getInvestigation: (id: string) => request<any>(`/api/v1/investigations/${id}`),
  startInvestigation: (body: {
    dataset_id: string;
    objective: string;
    target_column?: string | null;
    treatment_column?: string | null;
    run_sync?: boolean;
    seed?: number;
  }) =>
    request<any>("/api/v1/investigations", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  // Hypotheses
  listHypotheses: (datasetId?: string) =>
    request<{ hypotheses: any[] }>(
      `/api/v1/hypotheses${datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : ""}`
    ),
  runHypotheses: (datasetId: string, objective: string, target_column?: string | null) =>
    request<any>(`/api/v1/datasets/${datasetId}/hypotheses`, {
      method: "POST",
      body: JSON.stringify({ objective, target_column: target_column || null }),
    }),

  // Statistics
  listStatExperiments: (datasetId?: string) =>
    request<{ experiments: any[] }>(
      `/api/v1/statistics/experiments${datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : ""}`
    ),
  runStatTest: (body: {
    dataset_id: string;
    test_type: string;
    predictor: string;
    outcome: string;
    moderator?: string | null;
  }) =>
    request<any>("/api/v1/statistics/run", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  // Causal
  listCausalAnalyses: (datasetId?: string) =>
    request<{ analyses: any[] }>(
      `/api/v1/causal/analyses${datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : ""}`
    ),
  runCausal: (body: {
    dataset_id: string;
    treatment: string;
    outcome: string;
    research_question?: string;
    confounders?: string[] | null;
  }) =>
    request<any>("/api/v1/causal/analyze", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  // Modeling
  listModelingRuns: (datasetId?: string) =>
    request<{ runs: any[] }>(
      `/api/v1/modeling/runs${datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : ""}`
    ),
  trainModels: (body: {
    dataset_id: string;
    target_column?: string | null;
    task_type?: string | null;
    exclude_leakage?: boolean;
  }) =>
    request<any>("/api/v1/modeling/train", {
      method: "POST",
      body: JSON.stringify(body),
    }),

  // Verification
  listVerifications: (datasetId?: string) =>
    request<{ verifications: any[] }>(
      `/api/v1/verifications${datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : ""}`
    ),
  reverifyHypothesis: (hypothesisId: string) =>
    request<any>(`/api/v1/verifications/hypothesis/${hypothesisId}`, { method: "POST" }),

  // Experiments
  listAllExperiments: (datasetId?: string) =>
    request<any>(
      `/api/v1/experiments${datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : ""}`
    ),

  // Benchmarks
  listBenchmarks: () => request<{ benchmarks: any[] }>("/api/v1/benchmarks"),
  runBenchmark: (split: "train" | "dev" | "held_out_eval") =>
    request<any>("/api/v1/benchmarks/run", {
      method: "POST",
      body: JSON.stringify({ split }),
    }),

  // Reports & Settings
  listReports: (datasetId?: string) =>
    request<{ reports: any[] }>(
      `/api/v1/reports${datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : ""}`
    ),
  getReport: (reportId: string) => request<any>(`/api/v1/reports/${reportId}`),
  getReportMarkdownUrl: (reportId: string) => `${API_BASE}/api/v1/reports/${reportId}/markdown`,
  getSettings: () => request<any>("/api/v1/settings"),
};
