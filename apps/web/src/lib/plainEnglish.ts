/* eslint-disable @typescript-eslint/no-explicit-any */
/** Translates technical statistical, causal, ML, and verification metrics into clear everyday English
 *  while strictly preserving scientific honesty (never overclaiming causation). */

export function humanizeColumn(col: string): string {
  if (!col) return "";
  return col
    .replaceAll("_", " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export function plainSemanticType(raw: string): string {
  const map: Record<string, string> = {
    numerical_continuous: "Number (Measured)",
    numerical_discrete: "Number (Count / Yes-No)",
    categorical_low_card: "Category / Group",
    categorical_high_card: "Many Categories",
    datetime: "Date / Time",
    boolean: "Yes / No",
    identifier: "Unique ID (Ignored)",
    constant: "Same Every Row (Unused)",
    text: "Free Text",
  };
  return map[raw] || raw;
}

export function plainAgentName(name: string): string {
  const map: Record<string, string> = {
    "Dataset Analyst Agent": "Checked Data Health",
    "EDA Agent": "Explored Patterns & Charts",
    "Hypothesis Researcher Agent": "Created Key Questions",
    "Statistical Analyst Agent": "Ran Math Checks",
    "Causal Research Agent": "Tested Cause & Effect",
    "Predictive Modeling Agent": "Trained Prediction AI",
    "Verification Agent": "Fact-Checked Every Claim",
    "Research Report Agent": "Wrote Final Report",
  };
  return map[name] || name;
}

export function plainCheckName(name: string): string {
  if (name.includes("Reproduction")) return "Re-ran test from scratch";
  if (name.includes("Leakage")) return "Checked for spoilers & outliers";
  if (name.includes("Assumptions")) return "Checked sample size & math rules";
  if (name.includes("Multiple-Testing")) return "Checked if big enough to matter";
  if (name.includes("Confounder") || name.includes("Simpson")) return "Checked for hidden outside factors";
  if (name.includes("Split-Half")) return "Held up in both halves of data";
  if (name.includes("DAG")) return "Cause-and-effect map check";
  if (name.includes("Consensus")) return "Agreement across multiple methods";
  if (name.includes("Refutation")) return "Stress-tested against fake data";
  if (name.includes("E-value")) return "Resistance to unknown hidden factors";
  return name;
}

export function plainBenchmarkDimension(dim: string): string {
  const map: Record<string, string> = {
    data_understanding_accuracy: "Understanding Data",
    hypothesis_quality: "Question Quality",
    statistical_validity: "Math Accuracy",
    causal_estimation_accuracy: "Cause & Effect Accuracy",
    prediction_performance: "Prediction Accuracy",
    robustness: "Reliability",
    reproducibility: "Repeatability",
    abstention_quality: "Knowing When Unsure",
    decision_utility: "Decision Value",
    computational_efficiency: "Speed",
  };
  return map[dim] || humanizeColumn(dim);
}

export function plainChanceOfFluke(p: number | null | undefined): { label: string; good: boolean } {
  if (p === null || p === undefined || Number.isNaN(p)) return { label: "Not measured", good: false };
  if (p < 0.001) return { label: "Less than 1 in 1,000 (Very unlikely luck)", good: true };
  if (p < 0.01) return { label: "Less than 1 in 100 (Strong evidence)", good: true };
  if (p < 0.05) return { label: "Less than 1 in 20 (Likely real)", good: true };
  return { label: "Could easily be random luck", good: false };
}

export function plainStrength(effect: number | null | undefined, metric?: string | null): string {
  if (effect === null || effect === undefined) return "Unknown";
  const m = (metric || "").toLowerCase();
  const mag = Math.abs(Number(effect));
  if (m.includes("odds ratio")) {
    const logOr = Math.abs(Math.log(Math.max(mag, 1e-4)));
    return logOr >= 0.7 ? "Strong link" : logOr >= 0.25 ? "Moderate link" : "Small link";
  }
  if (m.includes("cohen")) {
    return mag >= 0.8 ? "Large difference" : mag >= 0.4 ? "Medium difference" : "Small difference";
  }
  if (m.includes("eta") || m.includes("epsilon")) {
    return mag >= 0.14 ? "Large group gap" : mag >= 0.06 ? "Medium group gap" : "Small group gap";
  }
  return mag >= 0.5 ? "Strong link" : mag >= 0.25 ? "Moderate link" : mag >= 0.1 ? "Mild link" : "Very weak";
}

export function plainVerificationLabel(status: string): {
  label: string;
  explanation: string;
} {
  const s = (status || "").toLowerCase();
  switch (s) {
    case "supported":
      return {
        label: "Verified — Reliable",
        explanation:
          "This pattern passed all independent re-tests, held up across random data splits, and stayed true even after accounting for other factors.",
      };
    case "partially_supported":
      return {
        label: "Mostly True — With Caveats",
        explanation:
          "There is a real signal here, though its strength shifts somewhat across subgroups or when other factors are included.",
      };
    case "rejected":
      return {
        label: "Rejected — Do Not Rely On",
        explanation:
          "This looked like a pattern at first glance, but failed our fact-checks (for example, caused by overlap with another factor, random chance, or data cheating).",
      };
    case "requires_additional_evidence":
      return {
        label: "Needs More Data",
        explanation:
          "There is a possible hint of a pattern, but the sample size is too small to be sure yet.",
      };
    default:
      return {
        label: "Uncertain — Holding Back",
        explanation: "Our checks gave mixed signals, so ARAV refuses to guess.",
      };
  }
}

export function plainEpistemicLabel(level: string): string {
  switch ((level || "").toLowerCase()) {
    case "identified_causal_effect":
      return "Likely Real Cause & Effect";
    case "experimental_evidence":
      return "Proven by Experiment";
    case "predictive_relationship":
      return "Useful for Predictions";
    case "observational_association":
      return "Pattern Observed (Not Proven Cause)";
    case "unsupported_causal_claim":
      return "Cannot Prove Cause & Effect";
    default:
      return "Observed Pattern";
  }
}

export function explainQualityScore(score: number | null | undefined, duplicates: number, leaks: string[]): string {
  if (score === null || score === undefined) return "Not checked yet.";
  const grade =
    score >= 90
      ? "Very clean and trustworthy"
      : score >= 75
        ? "Good overall, with a few minor issues"
        : "Needs cleanup before big decisions";
  const parts = [`${grade} (${score.toFixed(0)} out of 100).`];
  if (duplicates > 0) {
    parts.push(`Found ${duplicates} repeated rows (automatically removed before training models).`);
  }
  if (leaks.length > 0) {
    parts.push(
      `Blocked ${leaks.length} "spoiler" column (${leaks.map(humanizeColumn).join(", ")}) that already gave away the final answer.`
    );
  }
  return parts.join(" ");
}

export function plainModelScoreText(metrics: Record<string, number> | undefined, taskType: string): string {
  if (!metrics || Object.keys(metrics).length === 0) return "—";
  if (taskType === "classification") {
    const auc = metrics.roc_auc !== undefined ? `${(metrics.roc_auc * 100).toFixed(1)}% separation` : null;
    const f1 = metrics.f1 !== undefined ? `${(metrics.f1 * 100).toFixed(1)}% balance (F1)` : null;
    const rec = metrics.recall !== undefined ? `catches ${(metrics.recall * 100).toFixed(0)}%` : null;
    return [auc, rec, f1].filter(Boolean).join(" · ") || "Measured";
  }
  if (taskType === "regression") {
    const r2 = metrics.r2 !== undefined ? `explains ${Math.max(0, metrics.r2 * 100).toFixed(0)}%` : null;
    const mae = metrics.mae !== undefined ? `avg error ±${metrics.mae.toFixed(2)}` : null;
    return [r2, mae].filter(Boolean).join(" · ") || "Measured";
  }
  if (taskType === "forecasting") {
    const wape = metrics.wape !== undefined ? `${(metrics.wape * 100).toFixed(1)}% error rate` : null;
    return wape || "Measured";
  }
  if (taskType === "clustering") {
    return metrics.silhouette !== undefined ? `Group clarity ${(metrics.silhouette * 100).toFixed(0)}%` : "Grouped";
  }
  return Object.entries(metrics)
    .slice(0, 2)
    .map(([k, v]) => `${humanizeColumn(k)}: ${v}`)
    .join(" · ");
}

export function explainModelingRun(run: any): {
  headline: string;
  grade: "Strong" | "Good" | "Moderate" | "Weak";
  bullets: string[];
} {
  const target = humanizeColumn(run.target_column || "outcome");
  const test = run.final_test_metrics || {};
  const champ = (run.models || []).find((m: any) => m.is_selected);
  const topFeats = (champ?.feature_importance || []).slice(0, 3).map((f: any) => humanizeColumn(f.feature));

  if (run.task_type === "classification") {
    const auc = Number(test.roc_auc ?? 0);
    const recall = Number(test.recall ?? 0);
    const precision = Number(test.precision ?? 0);
    const brier = test.brier_score !== undefined ? Number(test.brier_score) : null;

    let grade: "Strong" | "Good" | "Moderate" | "Weak" = "Moderate";
    let ratingWord = "reasonably well";
    if (auc >= 0.9) {
      grade = "Strong";
      ratingWord = "exceptionally well";
    } else if (auc >= 0.75) {
      grade = "Good";
      ratingWord = "well on noisy real-world patterns";
    } else if (auc < 0.65) {
      grade = "Weak";
      ratingWord = "only slightly better than guessing";
    }

    const bullets: string[] = [
      `Tested on ${run.test_size} brand-new records the AI never saw during training.`,
      `Catches about ${Math.round(recall * 100)} out of 100 real "${target}" cases, and when it raises a flag, it is right about ${Math.round(precision * 100)} out of 100 times.`,
      `Overall separation score: ${(auc * 100).toFixed(1)}% (50% = coin flip, 100% = perfect).`,
    ];
    if (brier !== null) {
      bullets.push(
        brier < 0.08
          ? "Its confidence percentages are very trustworthy."
          : brier < 0.22
            ? "Its confidence percentages are reasonably calibrated."
            : "Its confidence percentages carry noticeable uncertainty."
      );
    }
    if (topFeats.length > 0) {
      bullets.push(`Most helpful clues used for prediction: ${topFeats.join(", ")}.`);
    }
    if (run.excluded_leakage_columns?.length > 0) {
      bullets.push(
        `Safety check: Automatically ignored "${run.excluded_leakage_columns.map(humanizeColumn).join(", ")}" so the model couldn't cheat.`
      );
    }
    return {
      headline: `The prediction model (${run.best_model_name}) predicts "${target}" ${ratingWord}.`,
      grade,
      bullets,
    };
  }

  if (run.task_type === "regression") {
    const r2 = Number(test.r2 ?? 0);
    const mae = Number(test.mae ?? 0);
    const grade = r2 >= 0.75 ? "Strong" : r2 >= 0.45 ? "Good" : r2 >= 0.2 ? "Moderate" : "Weak";
    return {
      headline: `The model (${run.best_model_name}) explains about ${Math.max(0, Math.round(r2 * 100))}% of why "${target}" varies.`,
      grade,
      bullets: [
        `On unseen test data, its typical prediction error is ±${mae.toFixed(2)}.`,
        ...(topFeats.length ? [`Biggest predictive clues: ${topFeats.join(", ")}.`] : []),
      ],
    };
  }

  return {
    headline: `Completed ${run.task_type.replaceAll("_", " ")} using ${run.best_model_name}.`,
    grade: "Good",
    bullets: [run.interpretation],
  };
}

export function explainCausalFinding(c: any): string {
  const tr = humanizeColumn(c.treatment);
  const out = humanizeColumn(c.outcome);
  if (!c.identifiable) {
    return `We cannot prove whether "${tr}" causes "${out}" from this data alone: ${c.refusal_reason || "key assumptions were not met."}`;
  }
  const dml = (c.estimates || []).find((e: any) => String(e.method).includes("Double Machine Learning")) || c.estimates?.[0];
  if (!dml) return c.interpretation;

  const est = Number(dml.estimate);
  const dir = est > 0 ? "increases" : "decreases";
  const absVal = Math.abs(est);
  const magText =
    absVal <= 1
      ? `${(absVal * 100).toFixed(1)} percentage points (or ${absVal.toFixed(3)} units)`
      : `${absVal.toFixed(2)} units`;
  const controls = (c.causal_graph?.adjustment_set || []).map(humanizeColumn);
  const controlNote = controls.length
    ? ` even after adjusting for ${controls.join(", ")}`
    : "";
  const eNote = c.e_value
    ? ` A hidden outside factor would need to be at least ${c.e_value}× strong to erase this result.`
    : "";

  return `Each +1 step increase in "${tr}" ${dir} "${out}" by about ${magText}${controlNote}.${eNote}`;
}
