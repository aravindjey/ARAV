"""System B: Autonomous EDA Engine — univariate, bivariate, multivariate, temporal, segment, and anomaly analysis."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from core.ingestion.loader import load_bounded_pandas
from core.schemas.models import (
    AnomalySummary,
    ChartArtifact,
    DatasetProfile,
    EDAReport,
    EpistemicLevel,
    SegmentFinding,
    TemporalPattern,
)


def _chart_id(prefix: str) -> str:
    return f"cht_{prefix}_{uuid.uuid4().hex[:8]}"


def _detect_mean_change_points(
    values: np.ndarray, labels: list[str], min_seg: int = 5
) -> list[dict[str, Any]]:
    """Detect statistically validated mean-shift change points via binary CUSUM + Welch's t-test."""
    n = len(values)
    if n < 2 * min_seg:
        return []
    mean_all = float(np.mean(values))
    cusum = np.cumsum(values - mean_all)
    # Search interior split points maximizing |CUSUM|
    valid_slice = cusum[min_seg : n - min_seg]
    if len(valid_slice) == 0:
        return []
    best_rel = int(np.argmax(np.abs(valid_slice)))
    split_idx = min_seg + best_rel

    before = values[:split_idx]
    after = values[split_idx:]
    if np.std(before) == 0 and np.std(after) == 0:
        return []
    t_stat, p_val = stats.ttest_ind(before, after, equal_var=False)
    if np.isnan(p_val) or float(p_val) >= 0.01:
        return []

    pooled_std = float(np.sqrt((np.var(before, ddof=1) + np.var(after, ddof=1)) / 2.0))
    cohens_d = abs(float(np.mean(after) - np.mean(before))) / max(pooled_std, 1e-9)
    if cohens_d < 0.5:
        return []

    return [
        {
            "index": split_idx,
            "period": labels[split_idx],
            "mean_before": round(float(np.mean(before)), 4),
            "mean_after": round(float(np.mean(after)), 4),
            "shift_delta": round(float(np.mean(after) - np.mean(before)), 4),
            "cohens_d": round(cohens_d, 4),
            "p_value": float(p_val),
        }
    ]


def run_autonomous_eda(
    dataset_id: str,
    parquet_path: str | Path,
    profile: DatasetProfile,
    max_sample_rows: int = 25_000,
    seed: int = 42,
) -> EDAReport:
    """Execute System B automated exploratory data analysis and generate ECharts specs."""
    df, total_rows, was_sampled = load_bounded_pandas(
        parquet_path, max_rows=max_sample_rows, seed=seed
    )
    sample_n = len(df)
    rng = np.random.default_rng(seed)

    active_numeric = [
        c
        for c in profile.numerical_columns
        if c not in profile.identifier_columns and c not in profile.constant_columns
    ]
    low_card_cats = [
        c.name
        for c in profile.columns
        if c.name in profile.categorical_columns
        and not c.is_high_cardinality
        and not c.is_constant
        and 2 <= c.distinct_count <= 12
    ]

    univariate_findings: list[dict[str, Any]] = []
    bivariate_findings: list[dict[str, Any]] = []
    multivariate_findings: list[dict[str, Any]] = []
    temporal_patterns: list[TemporalPattern] = []
    segment_findings: list[SegmentFinding] = []
    charts: list[ChartArtifact] = []
    key_observations: list[str] = []

    # 1. Univariate analysis & distribution charts (top 4 informative numeric columns)
    num_profiles = [c for c in profile.columns if c.name in active_numeric]
    num_profiles.sort(key=lambda c: (c.is_target_candidate, abs(c.skewness or 0.0)), reverse=True)

    for col_prof in num_profiles[:4]:
        series = pd.to_numeric(df[col_prof.name], errors="coerce").dropna()
        if len(series) < 5:
            continue
        counts, bin_edges = np.histogram(series.to_numpy(), bins=min(20, max(5, int(np.sqrt(len(series))))))
        bin_labels = [f"{bin_edges[i]:.2f}–{bin_edges[i+1]:.2f}" for i in range(len(counts))]

        skew_val = float(stats.skew(series)) if len(series) >= 3 else 0.0
        shape = (
            "right-skewed"
            if skew_val > 0.75
            else "left-skewed"
            if skew_val < -0.75
            else "approximately symmetric"
        )
        univariate_findings.append(
            {
                "column": col_prof.name,
                "mean": round(float(series.mean()), 4),
                "median": round(float(series.median()), 4),
                "std": round(float(series.std()), 4),
                "skewness": round(skew_val, 4),
                "shape": shape,
                "iqr_outliers": col_prof.outlier_count_iqr,
            }
        )

        charts.append(
            ChartArtifact(
                chart_id=_chart_id("hist"),
                title=f"Distribution of {col_prof.name}",
                chart_type="histogram",
                variables=[col_prof.name],
                echarts_option={
                    "tooltip": {"trigger": "axis"},
                    "xAxis": {
                        "type": "category",
                        "data": bin_labels,
                        "axisLabel": {"rotate": 35, "fontSize": 10},
                    },
                    "yAxis": {"type": "value", "name": "Count"},
                    "series": [
                        {
                            "name": col_prof.name,
                            "type": "bar",
                            "data": [int(c) for c in counts],
                            "barWidth": "90%",
                        }
                    ],
                },
                what_it_shows=(
                    f"Empirical frequency distribution of '{col_prof.name}' (n={len(series)}, "
                    f"mean={series.mean():.2f}, median={series.median():.2f}, {shape})."
                ),
                what_it_does_not_establish=(
                    "Does not explain why values follow this shape, nor whether extreme values are errors or true tail behavior."
                ),
                epistemic_level=EpistemicLevel.OBSERVATIONAL_ASSOCIATION,
            )
        )

    # 2. Bivariate correlation analysis & scatter charts (top 3 non-trivial numeric pairs)
    leak_features = {lw.feature for lw in profile.leakage_warnings if lw.severity == "high"}
    candidate_pairs = [
        p
        for p in profile.top_correlations
        if p.column_a not in leak_features and p.column_b not in leak_features
    ]
    for pair in candidate_pairs[:6]:
        paired = df[[pair.column_a, pair.column_b]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(paired) < 15:
            continue
        r_val, p_val = stats.pearsonr(paired.iloc[:, 0], paired.iloc[:, 1])
        rho_val, rho_p = stats.spearmanr(paired.iloc[:, 0], paired.iloc[:, 1])
        bivariate_findings.append(
            {
                "column_a": pair.column_a,
                "column_b": pair.column_b,
                "pearson_r": round(float(r_val), 4),
                "pearson_p": float(p_val),
                "spearman_rho": round(float(rho_val), 4),
                "spearman_p": float(rho_p),
                "sample_size": int(len(paired)),
            }
        )

    for finding in bivariate_findings[:3]:
        ca, cb = finding["column_a"], finding["column_b"]
        paired = df[[ca, cb]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(paired) > 600:
            idx = rng.choice(len(paired), size=600, replace=False)
            plot_df = paired.iloc[idx]
        else:
            plot_df = paired
        pts = [[round(float(x), 4), round(float(y), 4)] for x, y in zip(plot_df[ca], plot_df[cb], strict=True)]
        charts.append(
            ChartArtifact(
                chart_id=_chart_id("scatter"),
                title=f"{ca} vs. {cb}",
                chart_type="scatter",
                variables=[ca, cb],
                echarts_option={
                    "tooltip": {"trigger": "item"},
                    "xAxis": {"type": "value", "name": ca, "scale": True},
                    "yAxis": {"type": "value", "name": cb, "scale": True},
                    "series": [{"name": f"{ca} vs {cb}", "type": "scatter", "symbolSize": 6, "data": pts}],
                },
                what_it_shows=(
                    f"Joint observational distribution of '{ca}' and '{cb}' showing Pearson r={finding['pearson_r']:.3f} "
                    f"and Spearman rho={finding['spearman_rho']:.3f} across n={finding['sample_size']} rows."
                ),
                what_it_does_not_establish=(
                    f"Does NOT establish that '{ca}' causes changes in '{cb}' (or vice versa); unmeasured confounders, "
                    "selection bias, or reverse causality may explain this association."
                ),
                epistemic_level=EpistemicLevel.OBSERVATIONAL_ASSOCIATION,
            )
        )

    # 3. Multivariate Correlation Heatmap & PCA Dimensionality Analysis
    mv_cols = [c for c in active_numeric if c not in leak_features][:10]
    if len(mv_cols) >= 3:
        num_mat = df[mv_cols].apply(pd.to_numeric, errors="coerce")
        corr_mat = num_mat.corr(method="pearson").fillna(0.0)
        heat_data = []
        for i, ca in enumerate(mv_cols):
            for j, cb in enumerate(mv_cols):
                heat_data.append([i, j, round(float(corr_mat.loc[ca, cb]), 3)])
        charts.append(
            ChartArtifact(
                chart_id=_chart_id("heatmap"),
                title="Numeric Feature Correlation Matrix (Pearson r)",
                chart_type="heatmap",
                variables=mv_cols,
                echarts_option={
                    "tooltip": {"position": "top"},
                    "xAxis": {"type": "category", "data": mv_cols, "axisLabel": {"rotate": 35, "fontSize": 10}},
                    "yAxis": {"type": "category", "data": mv_cols, "axisLabel": {"fontSize": 10}},
                    "visualMap": {"min": -1, "max": 1, "calculable": True, "orient": "horizontal", "left": "center", "bottom": 0},
                    "series": [{"name": "Pearson r", "type": "heatmap", "data": heat_data, "label": {"show": len(mv_cols) <= 8}}],
                },
                what_it_shows=(
                    f"Pairwise linear correlation coefficients among {len(mv_cols)} numerical features."
                ),
                what_it_does_not_establish=(
                    "Does not capture non-linear dependencies, interaction effects, or causal directionality."
                ),
                epistemic_level=EpistemicLevel.OBSERVATIONAL_ASSOCIATION,
            )
        )

        # PCA intrinsic variance check
        clean_mv = num_mat.dropna()
        if len(clean_mv) >= 25:
            scaled = StandardScaler().fit_transform(clean_mv)
            n_comp = min(len(mv_cols), 5)
            pca = PCA(n_components=n_comp, random_state=seed)
            pca.fit(scaled)
            cum_var = np.cumsum(pca.explained_variance_ratio_)
            multivariate_findings.append(
                {
                    "analysis": "PCA_Variance_Structure",
                    "features": mv_cols,
                    "explained_variance_ratio": [round(float(x), 4) for x in pca.explained_variance_ratio_],
                    "cumulative_variance_ratio": [round(float(x), 4) for x in cum_var],
                    "components_for_80pct": int(np.searchsorted(cum_var, 0.80) + 1),
                    "sample_size": int(len(clean_mv)),
                }
            )

    # 4. Segment-Level Analysis (categorical segments x key numeric/target metrics)
    target_metrics = [c for c in profile.target_candidates if c in active_numeric][:2]
    if not target_metrics:
        target_metrics = active_numeric[:2]
    # Also include top non-target continuous variable for richer segment insight
    for c in active_numeric:
        if c not in target_metrics and c not in leak_features and len(target_metrics) < 3:
            target_metrics.append(c)

    for seg_col in low_card_cats[:3]:
        for metric_col in target_metrics:
            sub = df[[seg_col, metric_col]].dropna()
            sub[metric_col] = pd.to_numeric(sub[metric_col], errors="coerce")
            sub = sub.dropna()
            groups = [g[metric_col].to_numpy() for _, g in sub.groupby(seg_col) if len(g) >= 5]
            group_names = [str(k) for k, g in sub.groupby(seg_col) if len(g) >= 5]
            if len(groups) < 2:
                continue
            h_stat, p_val = stats.kruskal(*groups)
            n_tot = sum(len(g) for g in groups)
            # Epsilon-squared effect size for Kruskal-Wallis
            eps_sq = max(0.0, float((h_stat - len(groups) + 1) / max(1, n_tot - len(groups))))

            summaries: list[dict[str, Any]] = [
                {
                    "segment": name,
                    "count": int(len(vals)),
                    "mean": round(float(np.mean(vals)), 4),
                    "median": round(float(np.median(vals)), 4),
                    "std": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0,
                }
                for name, vals in zip(group_names, groups, strict=True)
            ]
            summaries.sort(key=lambda s: float(s["mean"]), reverse=True)

            seg_finding = SegmentFinding(
                segment_column=seg_col,
                metric_column=metric_col,
                test_used="Kruskal-Wallis H test",
                statistic=round(float(h_stat), 4),
                p_value=float(p_val),
                effect_size=round(eps_sq, 4),
                group_summaries=summaries,
                interpretation=(
                    f"'{metric_col}' varies across '{seg_col}' groups (H={h_stat:.2f}, p={p_val:.3e}, "
                    f"epsilon^2={eps_sq:.3f}); highest mean in '{summaries[0]['segment']}' ({summaries[0]['mean']:.2f}) "
                    f"vs lowest in '{summaries[-1]['segment']}' ({summaries[-1]['mean']:.2f})."
                ),
            )
            segment_findings.append(seg_finding)

    segment_findings.sort(key=lambda s: s.effect_size, reverse=True)
    for sf in segment_findings[:2]:
        charts.append(
            ChartArtifact(
                chart_id=_chart_id("seg"),
                title=f"Mean {sf.metric_column} by {sf.segment_column}",
                chart_type="bar",
                variables=[sf.segment_column, sf.metric_column],
                echarts_option={
                    "tooltip": {"trigger": "axis"},
                    "xAxis": {"type": "category", "data": [g["segment"] for g in sf.group_summaries]},
                    "yAxis": {"type": "value", "name": f"Mean {sf.metric_column}"},
                    "series": [
                        {
                            "name": sf.metric_column,
                            "type": "bar",
                            "data": [g["mean"] for g in sf.group_summaries],
                        }
                    ],
                },
                what_it_shows=sf.interpretation,
                what_it_does_not_establish=(
                    f"Group differences across '{sf.segment_column}' are descriptive and may reflect confounding covariates "
                    "rather than a direct causal effect of segment membership."
                ),
                epistemic_level=EpistemicLevel.OBSERVATIONAL_ASSOCIATION,
            )
        )

    # 5. Temporal Pattern & Change-Point Detection
    for dt_col in profile.datetime_columns[:1]:
        dt_series = pd.to_datetime(df[dt_col], errors="coerce")
        valid_mask = dt_series.notna()
        if valid_mask.sum() < 20:
            continue
        span_days = int((dt_series[valid_mask].max() - dt_series[valid_mask].min()).days)
        freq = "W" if span_days >= 60 else "D"
        freq_label = "weekly" if freq == "W" else "daily"

        for metric_col in active_numeric[:4]:
            if metric_col in leak_features:
                continue
            tmp = pd.DataFrame(
                {"ts": dt_series[valid_mask], "val": pd.to_numeric(df.loc[valid_mask, metric_col], errors="coerce")}
            ).dropna()
            if len(tmp) < 20:
                continue
            agg = tmp.set_index("ts")["val"].resample(freq).mean().dropna()
            if len(agg) < 8:
                continue
            x = np.arange(len(agg), dtype=float)
            y = agg.to_numpy(dtype=float)
            lr = stats.linregress(x, y)
            labels = [d.strftime("%Y-%m-%d") for d in agg.index]
            cps = _detect_mean_change_points(y, labels)
            direction = (
                "increasing"
                if lr.pvalue < 0.05 and lr.slope > 0
                else "decreasing"
                if lr.pvalue < 0.05 and lr.slope < 0
                else "stable"
            )
            tp = TemporalPattern(
                time_column=dt_col,
                metric_column=metric_col,
                frequency=freq_label,
                trend_slope=round(float(lr.slope), 6),
                trend_p_value=float(lr.pvalue),
                trend_direction=direction,
                change_points=cps,
                period_count=int(len(agg)),
            )
            temporal_patterns.append(tp)

            if cps or lr.pvalue < 0.05:
                cp_note = (
                    f" Change-point detected around {cps[0]['period']} (delta={cps[0]['shift_delta']:+.2f}, p={cps[0]['p_value']:.2e})."
                    if cps
                    else ""
                )
                charts.append(
                    ChartArtifact(
                        chart_id=_chart_id("ts"),
                        title=f"{metric_col} Over Time ({freq_label.title()})",
                        chart_type="line",
                        variables=[dt_col, metric_col],
                        echarts_option={
                            "tooltip": {"trigger": "axis"},
                            "xAxis": {"type": "category", "data": labels},
                            "yAxis": {"type": "value", "name": metric_col, "scale": True},
                            "series": [
                                {
                                    "name": metric_col,
                                    "type": "line",
                                    "smooth": True,
                                    "data": [round(float(v), 4) for v in y],
                                }
                            ],
                        },
                        what_it_shows=(
                            f"{freq_label.title()} average of '{metric_col}' across {len(agg)} periods showing a "
                            f"{direction} linear trend (slope={lr.slope:.4f}/period, p={lr.pvalue:.2e}).{cp_note}"
                        ),
                        what_it_does_not_establish=(
                            "Temporal trends or structural breaks do not identify the root cause of the shift; "
                            "seasonality, composition changes, or external shocks must be investigated separately."
                        ),
                        epistemic_level=EpistemicLevel.OBSERVATIONAL_ASSOCIATION,
                    )
                )

    # 6. Multivariate Anomaly Detection (Isolation Forest)
    anomaly_summary: AnomalySummary | None = None
    anom_cols = [c for c in active_numeric if c not in leak_features][:8]
    if len(anom_cols) >= 2:
        anom_df = df[anom_cols].apply(pd.to_numeric, errors="coerce").dropna()
        if len(anom_df) >= 40:
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(anom_df.to_numpy())
            iso = IsolationForest(contamination=0.03, random_state=seed, n_estimators=100)
            preds = iso.fit_predict(X_scaled)
            anom_mask = preds == -1
            anom_count = int(anom_mask.sum())
            anom_indices = [int(i) for i in anom_df.index[anom_mask][:15]]

            deviations: dict[str, float] = {}
            if anom_count > 0 and (~anom_mask).sum() > 0:
                anom_means = np.abs(X_scaled[anom_mask].mean(axis=0))
                for col_name, dev in zip(anom_cols, anom_means, strict=True):
                    deviations[col_name] = round(float(dev), 3)

            anomaly_summary = AnomalySummary(
                method="IsolationForest (contamination=0.03)",
                features_used=anom_cols,
                sample_size=int(len(anom_df)),
                anomaly_count=anom_count,
                anomaly_ratio=round(anom_count / max(1, len(anom_df)), 4),
                top_anomaly_indices=anom_indices,
                feature_deviations=deviations,
            )

    # Synthesize grounded key observations
    if was_sampled:
        key_observations.append(
            f"EDA executed on a deterministic reservoir sample of {sample_n:,} rows from {total_rows:,} total records."
        )
    if bivariate_findings:
        top_b = bivariate_findings[0]
        key_observations.append(
            f"Strongest non-leakage linear association: '{top_b['column_a']}' and '{top_b['column_b']}' "
            f"(Pearson r={top_b['pearson_r']:.3f}, Spearman rho={top_b['spearman_rho']:.3f}, n={top_b['sample_size']})."
        )
    if segment_findings and segment_findings[0].p_value < 0.05:
        key_observations.append(segment_findings[0].interpretation)
    for tp in temporal_patterns:
        if tp.change_points:
            cp = tp.change_points[0]
            key_observations.append(
                f"Temporal regime shift detected in '{tp.metric_column}' around {cp['period']} "
                f"(mean shifted from {cp['mean_before']:.2f} to {cp['mean_after']:.2f}, Cohen's d={cp['cohens_d']:.2f})."
            )
    if profile.leakage_warnings:
        key_observations.append(
            f"Excluded {len(profile.leakage_warnings)} suspected target-leakage feature(s) from exploratory correlation plots."
        )

    return EDAReport(
        dataset_id=dataset_id,
        sample_size_used=sample_n,
        univariate_findings=univariate_findings,
        bivariate_findings=bivariate_findings,
        multivariate_findings=multivariate_findings,
        temporal_patterns=temporal_patterns,
        segment_findings=segment_findings[:10],
        anomaly_summary=anomaly_summary,
        charts=charts,
        key_observations=key_observations,
    )
