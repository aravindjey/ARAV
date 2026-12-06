"""System E: Causal Intelligence Engine — Causal DAGs, Backdoor ID, DML, IPW/AIPW, PSM, DiD, CATE, Counterfactuals & Sensitivity."""

from __future__ import annotations

import importlib.util
import math
import uuid
import warnings
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from core.schemas.models import (
    CausalAnalysisResult,
    CausalEstimate,
    CausalGraphSpec,
    DatasetProfile,
    EpistemicLevel,
    RefutationResult,
)

# Lazy DoWhy detection (avoids importing matplotlib/dowhy at API startup)
HAS_DOWHY = importlib.util.find_spec("dowhy") is not None


def _causal_id() -> str:
    return f"cau_{uuid.uuid4().hex[:10]}"


def _encode_covariates(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    if not cols:
        return pd.DataFrame(index=df.index)
    X = pd.get_dummies(df[cols], drop_first=True, dtype=float)
    X = X.replace([np.inf, -np.inf], np.nan)
    for c in X.columns:
        if X[c].isna().any():
            X[c] = X[c].fillna(float(X[c].median()) if X[c].notna().any() else 0.0)
    X = X.loc[:, X.nunique() > 1]
    return X


def build_causal_graph(
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    profile: DatasetProfile | None = None,
    explicit_confounders: list[str] | None = None,
    explicit_mediators: list[str] | None = None,
    explicit_colliders: list[str] | None = None,
    explicit_edges: list[tuple[str, str]] | None = None,
) -> CausalGraphSpec:
    """Construct and validate a Structural Causal Model DAG and identify the backdoor adjustment set."""
    excluded = set()
    if profile:
        excluded |= set(profile.identifier_columns)
        excluded |= set(profile.constant_columns)
        excluded |= set(profile.datetime_columns)
        excluded |= {lw.feature for lw in profile.leakage_warnings if lw.severity == "high"}
    excluded |= {treatment, outcome}

    G = nx.DiGraph()
    G.add_node(treatment)
    G.add_node(outcome)

    mediators = [c for c in (explicit_mediators or []) if c in df.columns and c not in {treatment, outcome}]
    colliders = [c for c in (explicit_colliders or []) if c in df.columns and c not in {treatment, outcome}]
    confounders: list[str] = []

    if explicit_edges:
        for u, v in explicit_edges:
            if u in df.columns and v in df.columns:
                G.add_edge(u, v)
        if not G.has_edge(treatment, outcome):
            G.add_edge(treatment, outcome)
        is_dag = nx.is_directed_acyclic_graph(G)
        if is_dag:
            t_anc = nx.ancestors(G, treatment)
            y_anc = nx.ancestors(G, outcome)
            t_desc = nx.descendants(G, treatment)
            y_desc = nx.descendants(G, outcome)
            confounders = sorted((t_anc & y_anc) - {treatment, outcome})
            mediators = sorted((t_desc & y_anc) - {treatment, outcome})
            colliders = sorted((t_desc & y_desc) - {treatment, outcome})
        adjustment_set = list(confounders)
    else:
        G.add_edge(treatment, outcome)
        if explicit_confounders is not None:
            confounders = [
                c
                for c in explicit_confounders
                if c in df.columns and c not in {treatment, outcome} and c not in mediators and c not in colliders
            ]
        else:
            # Data-informed confounder screening: covariates associated with BOTH treatment & outcome
            t_num = pd.to_numeric(df[treatment], errors="coerce")
            y_num = pd.to_numeric(df[outcome], errors="coerce")
            candidate_cols = [c for c in df.columns if c not in excluded and c not in mediators and c not in colliders]

            # Heuristic mediator cue: satisfaction/sentiment/score when treatment is operational like delivery_days
            mediator_cues = ("satisfaction", "nps", "rating", "mediator", "intermediate")
            for c in candidate_cols:
                if any(cue in c.lower() for cue in mediator_cues) and not any(
                    cue in treatment.lower() for cue in mediator_cues
                ):
                    mediators.append(c)
                    continue
                if df[c].nunique(dropna=True) > 25 and not pd.api.types.is_numeric_dtype(df[c]):
                    continue
                if pd.api.types.is_numeric_dtype(df[c]):
                    c_num = pd.to_numeric(df[c], errors="coerce")
                    sub_t = pd.concat([c_num, t_num], axis=1).dropna()
                    sub_y = pd.concat([c_num, y_num], axis=1).dropna()
                    if len(sub_t) < 25 or len(sub_y) < 25:
                        continue
                    r_t = abs(float(stats.spearmanr(sub_t.iloc[:, 0], sub_t.iloc[:, 1])[0]))
                    r_y = abs(float(stats.spearmanr(sub_y.iloc[:, 0], sub_y.iloc[:, 1])[0]))
                    if r_t >= 0.08 and r_y >= 0.08:
                        confounders.append(c)
                else:
                    # Categorical covariate: Kruskal-Wallis association with both T and Y
                    sub = df[[c, treatment, outcome]].dropna()
                    if len(sub) < 30:
                        continue
                    t_groups = [pd.to_numeric(g[treatment], errors="coerce").dropna().to_numpy() for _, g in sub.groupby(c)]
                    y_groups = [pd.to_numeric(g[outcome], errors="coerce").dropna().to_numpy() for _, g in sub.groupby(c)]
                    t_groups = [g for g in t_groups if len(g) >= 5]
                    y_groups = [g for g in y_groups if len(g) >= 5]
                    if len(t_groups) >= 2 and len(y_groups) >= 2:
                        _, pt = stats.kruskal(*t_groups)
                        _, py = stats.kruskal(*y_groups)
                        if pt < 0.05 and py < 0.05:
                            confounders.append(c)

        for c in confounders:
            G.add_edge(c, treatment)
            G.add_edge(c, outcome)
        for m in mediators:
            G.add_edge(treatment, m)
            G.add_edge(m, outcome)
        for col in colliders:
            G.add_edge(treatment, col)
            G.add_edge(outcome, col)

        is_dag = nx.is_directed_acyclic_graph(G)
        adjustment_set = list(confounders)

    return CausalGraphSpec(
        nodes=list(G.nodes()),
        edges=[(str(u), str(v)) for u, v in G.edges()],
        treatment=treatment,
        outcome=outcome,
        confounders=confounders,
        mediators=mediators,
        colliders=colliders,
        adjustment_set=adjustment_set,
        is_dag=is_dag,
        backdoor_identifiable=is_dag,
    )


def _compute_e_value(effect_diff: float, outcome_std: float, treatment_unit: float = 1.0) -> float | None:
    """VanderWeele & Ding (2017) E-value via standardized mean difference -> approximate RR conversion."""
    if outcome_std <= 1e-9:
        return None
    d = abs(effect_diff * treatment_unit) / outcome_std
    # Chinn (2000) / VanderWeele conversion: RR ≈ exp(0.91 * d)
    rr = math.exp(min(15.0, 0.91 * d))
    if rr <= 1.0:
        return 1.0
    e_val = rr + math.sqrt(rr * (rr - 1.0))
    return round(float(e_val), 3)


def _estimate_dml_robinson(
    T: np.ndarray, Y: np.ndarray, X: np.ndarray, seed: int = 42, n_splits: int = 5
) -> CausalEstimate:
    """Cross-fitted Double Machine Learning (Robinson partialing-out) with Neyman-orthogonal inference."""
    n = len(Y)
    if X.shape[1] == 0:
        # Degenerates to simple OLS when no confounders are present
        X_mat = sm.add_constant(T)
        fit = sm.OLS(Y, X_mat).fit(cov_type="HC3")
        ate = float(fit.params[1])
        se = float(fit.bse[1])
        pval = float(fit.pvalues[1])
        return CausalEstimate(
            method="Double Machine Learning (Cross-Fitted Robinson Partialing-Out)",
            estimand="ATE (per 1-unit treatment change)",
            estimate=round(ate, 5),
            std_error=round(se, 5),
            confidence_interval=[round(ate - 1.96 * se, 5), round(ate + 1.96 * se, 5)],
            p_value=pval,
            diagnostics={"n_folds": n_splits, "confounders_used": 0},
        )

    kf = KFold(n_splits=min(n_splits, max(2, n // 20)), shuffle=True, random_state=seed)
    t_res = np.zeros(n, dtype=float)
    y_res = np.zeros(n, dtype=float)
    is_bin_t = len(np.unique(T)) == 2 and set(np.unique(T).tolist()).issubset({0.0, 1.0})

    for train_idx, test_idx in kf.split(X):
        if is_bin_t:
            m_t = RandomForestClassifier(
                n_estimators=60, max_depth=5, min_samples_leaf=8, random_state=seed
            )
            m_t.fit(X[train_idx], T[train_idx].astype(int))
            t_hat = m_t.predict_proba(X[test_idx])[:, 1]
        else:
            m_t = RandomForestRegressor(
                n_estimators=60, max_depth=5, min_samples_leaf=8, random_state=seed
            )
            m_t.fit(X[train_idx], T[train_idx])
            t_hat = m_t.predict(X[test_idx])

        m_y = RandomForestRegressor(
            n_estimators=60, max_depth=5, min_samples_leaf=8, random_state=seed
        )
        m_y.fit(X[train_idx], Y[train_idx])
        y_hat = m_y.predict(X[test_idx])

        t_res[test_idx] = T[test_idx] - t_hat
        y_res[test_idx] = Y[test_idx] - y_hat

    denom = float(np.dot(t_res, t_res))
    if denom < 1e-10:
        raise ValueError("Residual treatment variance collapsed to zero (positivity/collinearity failure).")

    theta = float(np.dot(t_res, y_res) / denom)
    # Neyman-orthogonal influence function variance estimator
    psi = (y_res - theta * t_res) * t_res
    var_theta = float(np.mean(psi**2) / ((np.mean(t_res**2) ** 2) * n))
    se = math.sqrt(max(var_theta, 1e-12))
    z = theta / se
    pval = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))

    return CausalEstimate(
        method="Double Machine Learning (Cross-Fitted Robinson Partialing-Out)",
        estimand="ATE (per 1-unit treatment change)",
        estimate=round(theta, 5),
        std_error=round(se, 5),
        confidence_interval=[round(theta - 1.96 * se, 5), round(theta + 1.96 * se, 5)],
        p_value=pval,
        diagnostics={
            "n_folds": kf.get_n_splits(),
            "confounder_features": int(X.shape[1]),
            "residual_t_variance": round(float(np.var(t_res)), 5),
        },
    )


def _estimate_binary_propensity_methods(
    T_bin: np.ndarray, Y: np.ndarray, X: np.ndarray, seed: int = 42, contrast_label: str = "T=1 vs T=0"
) -> tuple[list[CausalEstimate], dict[str, Any]]:
    """Estimate IPW, AIPW (Doubly Robust), and Propensity Score Matching with positivity & balance checks."""
    n = len(Y)
    if X.shape[1] > 0:
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        ps_model = LogisticRegression(C=1.0, max_iter=500, random_state=seed)
        ps_model.fit(Xs, T_bin.astype(int))
        e_hat = ps_model.predict_proba(Xs)[:, 1]
    else:
        e_hat = np.full(n, float(np.mean(T_bin)))

    # Overlap / positivity diagnostic
    common_support_mask = (e_hat >= 0.05) & (e_hat <= 0.95)
    common_support_ratio = float(np.mean(common_support_mask))
    e_clipped = np.clip(e_hat, 0.03, 0.97)

    # 1. Stabilized IPW (Hajek estimator)
    w1 = T_bin / e_clipped
    w0 = (1.0 - T_bin) / (1.0 - e_clipped)
    mu1_ipw = float(np.sum(w1 * Y) / max(np.sum(w1), 1e-9))
    mu0_ipw = float(np.sum(w0 * Y) / max(np.sum(w0), 1e-9))
    ate_ipw = mu1_ipw - mu0_ipw

    # Bootstrap SE for IPW
    rng = np.random.default_rng(seed)
    boot_ipw = []
    for _ in range(150):
        idx = rng.integers(0, n, size=n)
        bw1, bw0, by = w1[idx], w0[idx], Y[idx]
        if np.sum(bw1) > 0 and np.sum(bw0) > 0:
            boot_ipw.append(float(np.sum(bw1 * by) / np.sum(bw1) - np.sum(bw0 * by) / np.sum(bw0)))
    se_ipw = float(np.std(boot_ipw, ddof=1)) if len(boot_ipw) > 10 else 0.0
    p_ipw = float(2.0 * (1.0 - stats.norm.cdf(abs(ate_ipw) / max(se_ipw, 1e-9)))) if se_ipw > 0 else None

    ipw_est = CausalEstimate(
        method="Inverse Probability of Treatment Weighting (Hajek IPW)",
        estimand=f"ATE ({contrast_label})",
        estimate=round(ate_ipw, 5),
        std_error=round(se_ipw, 5),
        confidence_interval=[round(ate_ipw - 1.96 * se_ipw, 5), round(ate_ipw + 1.96 * se_ipw, 5)],
        p_value=p_ipw,
        diagnostics={
            "common_support_ratio": round(common_support_ratio, 4),
            "min_propensity": round(float(np.min(e_hat)), 4),
            "max_propensity": round(float(np.max(e_hat)), 4),
        },
    )

    # 2. Augmented IPW (AIPW / Doubly Robust)
    if X.shape[1] > 0:
        m1 = Ridge(alpha=1.0).fit(X[T_bin == 1], Y[T_bin == 1])
        m0 = Ridge(alpha=1.0).fit(X[T_bin == 0], Y[T_bin == 0])
        mu1_hat = m1.predict(X)
        mu0_hat = m0.predict(X)
    else:
        mu1_hat = np.full(n, float(np.mean(Y[T_bin == 1])))
        mu0_hat = np.full(n, float(np.mean(Y[T_bin == 0])))

    aipw_scores = (
        (mu1_hat - mu0_hat)
        + T_bin * (Y - mu1_hat) / e_clipped
        - (1.0 - T_bin) * (Y - mu0_hat) / (1.0 - e_clipped)
    )
    ate_aipw = float(np.mean(aipw_scores))
    se_aipw = float(np.std(aipw_scores, ddof=1) / math.sqrt(n))
    p_aipw = float(2.0 * (1.0 - stats.norm.cdf(abs(ate_aipw) / max(se_aipw, 1e-9))))

    aipw_est = CausalEstimate(
        method="Augmented IPW (Doubly Robust Estimator)",
        estimand=f"ATE ({contrast_label})",
        estimate=round(ate_aipw, 5),
        std_error=round(se_aipw, 5),
        confidence_interval=[round(ate_aipw - 1.96 * se_aipw, 5), round(ate_aipw + 1.96 * se_aipw, 5)],
        p_value=p_aipw,
        diagnostics={
            "common_support_ratio": round(common_support_ratio, 4),
            "counterfactual_mean_treated": round(float(np.mean(mu1_hat)), 5),
            "counterfactual_mean_control": round(float(np.mean(mu0_hat)), 5),
        },
    )

    # 3. Propensity Score Matching (1:1 Nearest-Neighbor on propensity logit)
    estimates = [ipw_est, aipw_est]
    treated_idx = np.where(T_bin == 1)[0]
    control_idx = np.where(T_bin == 0)[0]
    if len(treated_idx) >= 15 and len(control_idx) >= 15:
        logit_ps = np.log(e_clipped / (1.0 - e_clipped)).reshape(-1, 1)
        nn = NearestNeighbors(n_neighbors=1).fit(logit_ps[control_idx])
        dists, indices = nn.kneighbors(logit_ps[treated_idx])
        caliper = 0.25 * float(np.std(logit_ps)) + 1e-6
        matched_mask = dists[:, 0] <= max(caliper, 0.25)
        if matched_mask.sum() >= 10:
            t_matched = treated_idx[matched_mask]
            c_matched = control_idx[indices[matched_mask, 0]]
            diffs = Y[t_matched] - Y[c_matched]
            att_psm = float(np.mean(diffs))
            se_psm = float(np.std(diffs, ddof=1) / math.sqrt(len(diffs)))
            p_psm = float(2.0 * (1.0 - stats.norm.cdf(abs(att_psm) / max(se_psm, 1e-9))))

            # Compute average absolute Standardized Mean Difference before vs after matching
            smd_before, smd_after = 0.0, 0.0
            if X.shape[1] > 0:
                smds_b, smds_a = [], []
                for j in range(X.shape[1]):
                    sd_pool = math.sqrt(
                        0.5 * (float(np.var(X[treated_idx, j])) + float(np.var(X[control_idx, j])))
                    )
                    if sd_pool > 1e-9:
                        smds_b.append(abs(float(np.mean(X[treated_idx, j]) - np.mean(X[control_idx, j]))) / sd_pool)
                        smds_a.append(abs(float(np.mean(X[t_matched, j]) - np.mean(X[c_matched, j]))) / sd_pool)
                if smds_b:
                    smd_before = round(float(np.mean(smds_b)), 4)
                    smd_after = round(float(np.mean(smds_a)), 4)

            estimates.append(
                CausalEstimate(
                    method="Propensity Score Matching (1:1 Caliper NN)",
                    estimand=f"ATT ({contrast_label})",
                    estimate=round(att_psm, 5),
                    std_error=round(se_psm, 5),
                    confidence_interval=[round(att_psm - 1.96 * se_psm, 5), round(att_psm + 1.96 * se_psm, 5)],
                    p_value=p_psm,
                    diagnostics={
                        "matched_pairs": int(len(t_matched)),
                        "avg_abs_smd_before": smd_before,
                        "avg_abs_smd_after": smd_after,
                    },
                )
            )

    positivity_diag = {
        "common_support_ratio": round(common_support_ratio, 4),
        "counterfactual_mean_treated": round(float(np.mean(mu1_hat)), 5),
        "counterfactual_mean_control": round(float(np.mean(mu0_hat)), 5),
    }
    return estimates, positivity_diag


def estimate_difference_in_differences(
    df: pd.DataFrame,
    treatment_group_col: str,
    time_col: str,
    outcome_col: str,
    post_cutoff: str | float | int,
    covariates: list[str] | None = None,
) -> CausalEstimate:
    """Two-period Difference-in-Differences estimator with HC3 robust inference."""
    cols = [treatment_group_col, time_col, outcome_col] + (covariates or [])
    sub = df[cols].dropna().copy()
    if pd.api.types.is_datetime64_any_dtype(sub[time_col]) or isinstance(post_cutoff, str):
        ts = pd.to_datetime(sub[time_col], errors="coerce")
        post = (ts >= pd.Timestamp(str(post_cutoff))).astype(float)
    else:
        post = (pd.to_numeric(sub[time_col], errors="coerce") >= float(post_cutoff)).astype(float)

    treated = pd.to_numeric(sub[treatment_group_col], errors="coerce")
    if treated.isna().any():
        top_val = sub[treatment_group_col].mode().iloc[0]
        treated = (sub[treatment_group_col] == top_val).astype(float)
    y = pd.to_numeric(sub[outcome_col], errors="coerce")

    design = pd.DataFrame(
        {
            "treated": treated,
            "post": post,
            "treated_x_post": treated * post,
        },
        index=sub.index,
    )
    if covariates:
        X_cov = _encode_covariates(sub, covariates)
        design = pd.concat([design, X_cov], axis=1)
    valid = design.notna().all(axis=1) & y.notna()
    X_const = sm.add_constant(design.loc[valid])
    fit = sm.OLS(y.loc[valid], X_const).fit(cov_type="HC3")

    est = float(fit.params["treated_x_post"])
    se = float(fit.bse["treated_x_post"])
    pval = float(fit.pvalues["treated_x_post"])
    return CausalEstimate(
        method="Difference-in-Differences (Two-Period OLS HC3)",
        estimand="ATT (DiD Interaction)",
        estimate=round(est, 5),
        std_error=round(se, 5),
        confidence_interval=[round(est - 1.96 * se, 5), round(est + 1.96 * se, 5)],
        p_value=pval,
        diagnostics={
            "n_obs": int(valid.sum()),
            "post_cutoff": str(post_cutoff),
            "r_squared": round(float(fit.rsquared), 4),
        },
    )


def run_causal_analysis(
    dataset_id: str,
    df: pd.DataFrame,
    treatment: str,
    outcome: str,
    profile: DatasetProfile | None = None,
    research_question: str | None = None,
    confounders: list[str] | None = None,
    mediators: list[str] | None = None,
    colliders: list[str] | None = None,
    edges: list[tuple[str, str]] | None = None,
    time_col: str | None = None,
    post_cutoff: str | float | int | None = None,
    seed: int = 42,
) -> CausalAnalysisResult:
    """Execute full System E Causal Intelligence pipeline with refutations and epistemic guardrails."""
    rq = research_question or f"Does '{treatment}' have a causal effect on '{outcome}'?"
    graph = build_causal_graph(
        df=df,
        treatment=treatment,
        outcome=outcome,
        profile=profile,
        explicit_confounders=confounders,
        explicit_mediators=mediators,
        explicit_colliders=colliders,
        explicit_edges=edges,
    )

    assumptions = [
        "No unmeasured confounding (conditional ignorability / unconfoundedness given the backdoor adjustment set).",
        "Positivity / common support: every covariate stratum has non-zero probability of receiving treatment.",
        "SUTVA: no interference between units and well-defined treatment versions.",
        f"Temporal precedence: '{treatment}' occurs prior to '{outcome}', and listed confounders precede '{treatment}'.",
    ]
    if graph.mediators:
        assumptions.append(
            f"Excluded potential mediator(s) {graph.mediators} from total-effect adjustment set to prevent overcontrol bias."
        )
    if graph.colliders:
        assumptions.append(
            f"Excluded collider(s) {graph.colliders} from adjustment set to prevent Berkson/collider stratification bias."
        )

    # Check immediate refusal conditions: cyclic graph or target leakage
    if not graph.is_dag:
        return CausalAnalysisResult(
            analysis_id=_causal_id(),
            dataset_id=dataset_id,
            research_question=rq,
            treatment=treatment,
            outcome=outcome,
            causal_graph=graph,
            assumptions=assumptions,
            identification_strategy="None (Cyclic Graph)",
            identifiable=False,
            refusal_reason="Specified causal graph contains a cycle; backdoor causal identification requires a Directed Acyclic Graph (DAG).",
            epistemic_level=EpistemicLevel.UNSUPPORTED_CAUSAL_CLAIM,
            interpretation="Causal effect cannot be identified because the causal graph is cyclic.",
            limitations=["Resolve feedback loops or supply time-indexed panel data."],
        )

    if profile:
        leak_match = [
            lw for lw in profile.leakage_warnings if lw.feature == treatment and lw.target == outcome
        ]
        if leak_match:
            return CausalAnalysisResult(
                analysis_id=_causal_id(),
                dataset_id=dataset_id,
                research_question=rq,
                treatment=treatment,
                outcome=outcome,
                causal_graph=graph,
                assumptions=assumptions,
                identification_strategy="Refused (Suspected Post-Outcome Leakage)",
                identifiable=False,
                refusal_reason=leak_match[0].reason,
                epistemic_level=EpistemicLevel.UNSUPPORTED_CAUSAL_CLAIM,
                interpretation=(
                    f"Refused causal estimation: '{treatment}' is flagged as suspected target leakage "
                    f"for '{outcome}'."
                ),
                limitations=["Post-outcome proxies violate temporal precedence and cannot be treated as causes."],
            )

    # Prepare modeling frame
    adj_cols = [c for c in graph.adjustment_set if c in df.columns]
    use_cols = list(dict.fromkeys([treatment, outcome] + adj_cols))
    sub = df[use_cols].copy()

    # Coerce treatment & outcome to numeric
    t_series = pd.to_numeric(sub[treatment], errors="coerce")
    if t_series.isna().mean() > 0.5:
        # Binary categorical treatment conversion
        cats = sub[treatment].dropna().unique().tolist()
        if len(cats) == 2:
            t_series = (sub[treatment] == cats[0]).astype(float)
        else:
            return CausalAnalysisResult(
                analysis_id=_causal_id(),
                dataset_id=dataset_id,
                research_question=rq,
                treatment=treatment,
                outcome=outcome,
                causal_graph=graph,
                assumptions=assumptions,
                identification_strategy="Refused (Non-binary categorical treatment)",
                identifiable=False,
                refusal_reason=f"Treatment '{treatment}' has {len(cats)} non-numeric categories; define a binary contrast or numeric exposure.",
                epistemic_level=EpistemicLevel.UNSUPPORTED_CAUSAL_CLAIM,
                interpretation=f"Cannot compute scalar ATE for multi-category non-numeric treatment '{treatment}'.",
                limitations=["Binarize treatment contrast before causal estimation."],
            )

    y_series = pd.to_numeric(sub[outcome], errors="coerce")
    valid_mask = t_series.notna() & y_series.notna()
    sub = sub.loc[valid_mask].copy()
    T = t_series.loc[valid_mask].to_numpy(dtype=float)
    Y = y_series.loc[valid_mask].to_numpy(dtype=float)

    if len(Y) < 40 or np.std(T) < 1e-8 or np.std(Y) < 1e-8:
        return CausalAnalysisResult(
            analysis_id=_causal_id(),
            dataset_id=dataset_id,
            research_question=rq,
            treatment=treatment,
            outcome=outcome,
            causal_graph=graph,
            assumptions=assumptions,
            identification_strategy="Refused (Insufficient sample or variance)",
            identifiable=False,
            refusal_reason=f"Insufficient complete observations (n={len(Y)}) or near-zero variance in treatment/outcome.",
            epistemic_level=EpistemicLevel.UNSUPPORTED_CAUSAL_CLAIM,
            interpretation="Dataset lacks adequate variation or sample size to estimate a defensible causal effect.",
            limitations=["Collect more observations with treatment variation."],
        )

    X_df = _encode_covariates(sub, adj_cols)
    X = X_df.to_numpy(dtype=float) if X_df.shape[1] > 0 else np.empty((len(Y), 0))
    is_binary_treatment = len(np.unique(T)) == 2 and set(np.unique(T).tolist()).issubset({0.0, 1.0})

    estimates: list[CausalEstimate] = []

    # 1. Backdoor Adjusted Linear / Outcome Regression (G-computation)
    reg_mat = pd.DataFrame({"__T__": T}, index=sub.index)
    if X_df.shape[1] > 0:
        reg_mat = pd.concat([reg_mat, X_df], axis=1)
    X_reg = sm.add_constant(reg_mat)
    ols_fit = sm.OLS(Y, X_reg).fit(cov_type="HC3")
    ate_ols = float(ols_fit.params["__T__"])
    se_ols = float(ols_fit.bse["__T__"])
    p_ols = float(ols_fit.pvalues["__T__"])
    estimates.append(
        CausalEstimate(
            method="Backdoor Adjusted Outcome Regression (OLS HC3)",
            estimand="ATE (per 1-unit treatment change)",
            estimate=round(ate_ols, 5),
            std_error=round(se_ols, 5),
            confidence_interval=[round(ate_ols - 1.96 * se_ols, 5), round(ate_ols + 1.96 * se_ols, 5)],
            p_value=p_ols,
            diagnostics={"r_squared": round(float(ols_fit.rsquared), 4), "n_obs": int(len(Y))},
        )
    )

    # 2. Cross-Fitted Double Machine Learning (Robinson Partialing-Out)
    dml_est: CausalEstimate | None = None
    try:
        dml_est = _estimate_dml_robinson(T, Y, X, seed=seed)
        estimates.append(dml_est)
    except Exception:
        pass

    # 3. Propensity Score Methods (IPW, AIPW, PSM)
    positivity_ok = True
    counterfactual_summary: dict[str, Any] | None = None
    if is_binary_treatment:
        ps_ests, pos_diag = _estimate_binary_propensity_methods(T, Y, X, seed=seed, contrast_label="T=1 vs T=0")
        estimates.extend(ps_ests)
        positivity_ok = pos_diag["common_support_ratio"] >= 0.60
        counterfactual_summary = {
            "intervention": f"do({treatment}=1) vs do({treatment}=0)",
            "factual_mean_outcome": round(float(np.mean(Y)), 5),
            "counterfactual_treated_mean": pos_diag["counterfactual_mean_treated"],
            "counterfactual_control_mean": pos_diag["counterfactual_mean_control"],
            "counterfactual_lift": round(
                pos_diag["counterfactual_mean_treated"] - pos_diag["counterfactual_mean_control"], 5
            ),
            "common_support_ratio": pos_diag["common_support_ratio"],
        }
    else:
        # Median-split high-vs-low contrast for IPW/AIPW diagnostic + continuous +1 SD counterfactual
        med_t = float(np.median(T))
        t_high = (med_t < T).astype(float)
        if 15 <= t_high.sum() <= len(T) - 15:
            ps_ests, pos_diag = _estimate_binary_propensity_methods(
                t_high, Y, X, seed=seed, contrast_label=f"{treatment} > {med_t:.2f} vs <= {med_t:.2f}"
            )
            estimates.extend(ps_ests)
            positivity_ok = pos_diag["common_support_ratio"] >= 0.55
        t_sd = float(np.std(T))
        primary_slope = dml_est.estimate if dml_est is not None else ate_ols
        counterfactual_summary = {
            "intervention": f"do({treatment} = observed + 1 SD [{t_sd:.2f}])",
            "factual_mean_outcome": round(float(np.mean(Y)), 5),
            "counterfactual_mean_outcome": round(float(np.mean(Y) + primary_slope * t_sd), 5),
            "estimated_delta_per_1sd": round(float(primary_slope * t_sd), 5),
        }

    # 4. Optional Difference-in-Differences if time_col & post_cutoff supplied
    if time_col and post_cutoff is not None and time_col in df.columns:
        try:
            did_est = estimate_difference_in_differences(
                df, treatment, time_col, outcome, post_cutoff, covariates=adj_cols
            )
            estimates.append(did_est)
        except Exception:
            pass

    # 5. Heterogeneous Treatment Effects (CATE across top categorical segments)
    cate_results: list[dict[str, Any]] = []
    if profile:
        seg_cols = [
            c.name
            for c in profile.columns
            if c.name in profile.categorical_columns
            and not c.is_high_cardinality
            and not c.is_constant
            and c.name not in {treatment, outcome}
            and 2 <= c.distinct_count <= 6
        ]
        for seg_col in seg_cols[:2]:
            seg_vals = df.loc[valid_mask, seg_col]
            for level, grp_idx in seg_vals.groupby(seg_vals).groups.items():
                if len(grp_idx) < 35:
                    continue
                pos_idx = sub.index.get_indexer(grp_idx)
                T_g, Y_g = T[pos_idx], Y[pos_idx]
                if np.std(T_g) < 1e-8:
                    continue
                other_covs = [c for c in adj_cols if c != seg_col]
                Xg_df = _encode_covariates(sub.iloc[pos_idx], other_covs)
                reg_g = pd.DataFrame({"__T__": T_g}, index=sub.iloc[pos_idx].index)
                if Xg_df.shape[1] > 0:
                    reg_g = pd.concat([reg_g, Xg_df], axis=1)
                try:
                    fit_g = sm.OLS(Y_g, sm.add_constant(reg_g)).fit(cov_type="HC3")
                    est_g = float(fit_g.params["__T__"])
                    se_g = float(fit_g.bse["__T__"])
                    cate_results.append(
                        {
                            "subgroup_column": seg_col,
                            "subgroup_value": str(level),
                            "n": int(len(Y_g)),
                            "cate_estimate": round(est_g, 5),
                            "std_error": round(se_g, 5),
                            "ci_95": [round(est_g - 1.96 * se_g, 5), round(est_g + 1.96 * se_g, 5)],
                            "p_value": float(fit_g.pvalues["__T__"]),
                        }
                    )
                except Exception:
                    continue

    # 6. Robustness & Sensitivity Refutations (Placebo, Random Common Cause, Data Subset + Optional DoWhy)
    primary_est = dml_est.estimate if dml_est is not None else ate_ols
    primary_se = (dml_est.std_error or se_ols) if dml_est is not None else se_ols
    rng = np.random.default_rng(seed)
    refutations: list[RefutationResult] = []

    # 6a. Placebo Treatment Refuter (permute treatment 20 times -> effect should collapse near 0)
    placebo_effects: list[float] = []
    for _ in range(20):
        T_perm = rng.permutation(T)
        rm = pd.DataFrame({"__T__": T_perm}, index=sub.index)
        if X_df.shape[1] > 0:
            rm = pd.concat([rm, X_df], axis=1)
        pf = sm.OLS(Y, sm.add_constant(rm)).fit()
        placebo_effects.append(float(pf.params["__T__"]))
    mean_placebo = float(np.mean(placebo_effects))
    placebo_sd = float(np.std(placebo_effects, ddof=1)) + 1e-9
    placebo_passed = abs(mean_placebo) < max(0.35 * abs(primary_est), 2.5 * placebo_sd)
    refutations.append(
        RefutationResult(
            refuter_name="Placebo Treatment Permutation Test",
            passed=placebo_passed,
            original_effect=round(primary_est, 5),
            refuted_effect=round(mean_placebo, 5),
            p_value=round(float(np.mean(np.abs(placebo_effects) >= abs(primary_est))), 4),
            detail=(
                f"Permuted treatment average effect={mean_placebo:.4f} (sd={placebo_sd:.4f}) vs original={primary_est:.4f}."
            ),
        )
    )

    # 6b. Random Common Cause Refuter (add synthetic independent confounder -> effect should remain stable)
    rand_cc = rng.normal(0, 1, size=len(Y))
    rm_cc = pd.DataFrame({"__T__": T, "__rand_cc__": rand_cc}, index=sub.index)
    if X_df.shape[1] > 0:
        rm_cc = pd.concat([rm_cc, X_df], axis=1)
    cc_est = float(sm.OLS(Y, sm.add_constant(rm_cc)).fit().params["__T__"])
    cc_shift = abs(cc_est - ate_ols) / max(abs(ate_ols), primary_se, 1e-6)
    refutations.append(
        RefutationResult(
            refuter_name="Random Common Cause Refuter",
            passed=cc_shift < 0.15,
            original_effect=round(ate_ols, 5),
            refuted_effect=round(cc_est, 5),
            detail=f"Adding random common cause shifted backdoor estimate from {ate_ols:.4f} to {cc_est:.4f} (rel diff={cc_shift:.3f}).",
        )
    )

    # 6c. Data Subset Stability Refuter (10 x 80% subsamples)
    sub_ests: list[float] = []
    for _ in range(10):
        idx = rng.choice(len(Y), size=int(0.8 * len(Y)), replace=False)
        rm_s = pd.DataFrame({"__T__": T[idx]}, index=sub.index[idx])
        if X_df.shape[1] > 0:
            rm_s = pd.concat([rm_s, X_df.iloc[idx]], axis=1)
        sub_ests.append(float(sm.OLS(Y[idx], sm.add_constant(rm_s)).fit().params["__T__"]))
    mean_sub = float(np.mean(sub_ests))
    sign_agree = float(np.mean(np.sign(sub_ests) == np.sign(ate_ols))) if abs(ate_ols) > 1e-8 else 1.0
    sub_passed = sign_agree >= 0.8 and abs(mean_sub - ate_ols) <= max(2.0 * primary_se, 0.25 * abs(ate_ols))
    refutations.append(
        RefutationResult(
            refuter_name="Data Subset Refuter (80% Subsamples)",
            passed=sub_passed,
            original_effect=round(ate_ols, 5),
            refuted_effect=round(mean_sub, 5),
            detail=f"Mean 80%-subsample effect={mean_sub:.4f}, sign agreement={sign_agree * 100:.0f}%.",
        )
    )

    # 6d. Formal DoWhy Backdoor Verification (lazy-imported when DoWhy is available)
    if HAS_DOWHY:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                from dowhy import CausalModel as DoWhyCausalModel

                dw_df = pd.DataFrame({"__T__": T, "__Y__": Y})
                dw_covs: list[str] = []
                for idx_c, cname in enumerate(X_df.columns[:8]):
                    safe_c = f"c_{idx_c}"
                    dw_df[safe_c] = X_df[cname].to_numpy()
                    dw_covs.append(safe_c)
                model = DoWhyCausalModel(
                    data=dw_df,
                    treatment="__T__",
                    outcome="__Y__",
                    common_causes=dw_covs if dw_covs else None,
                )
                identified = model.identify_effect(proceed_when_unidentifiable=True)
                dw_est = model.estimate_effect(identified, method_name="backdoor.linear_regression")
                dw_val = float(dw_est.value)
                dw_agree = (abs(dw_val - ate_ols) <= max(0.15 * abs(ate_ols), 0.05))
                refutations.append(
                    RefutationResult(
                        refuter_name="DoWhy Formal Backdoor Identification Check",
                        passed=dw_agree,
                        original_effect=round(ate_ols, 5),
                        refuted_effect=round(dw_val, 5),
                        detail=f"DoWhy backdoor.linear_regression estimated {dw_val:.4f} vs ARAV backdoor OLS {ate_ols:.4f}.",
                    )
                )
        except Exception:
            pass

    # Compute E-value for unmeasured confounding sensitivity
    unit = 1.0 if is_binary_treatment else float(np.std(T))
    e_val = _compute_e_value(primary_est, float(np.std(Y, ddof=1)), treatment_unit=unit)

    # Epistemic classification
    all_ref_passed = all(r.passed for r in refutations)
    primary_p = (dml_est.p_value if dml_est and dml_est.p_value is not None else p_ols)
    sign_agreement = (
        True
        if dml_est is None
        else (np.sign(dml_est.estimate) == np.sign(ate_ols) or abs(ate_ols) < 1e-6)
    )

    if not positivity_ok:
        epistemic = EpistemicLevel.UNSUPPORTED_CAUSAL_CLAIM
        identifiable = False
        refusal_reason = (
            "Severe positivity/common-support violation detected across treatment propensity scores; "
            "extrapolated causal effects are not reliable."
        )
    elif all_ref_passed and sign_agreement and len(adj_cols) > 0 and primary_p < 0.05:
        epistemic = EpistemicLevel.IDENTIFIED_CAUSAL_EFFECT
        identifiable = True
        refusal_reason = None
    elif all_ref_passed and primary_p >= 0.05:
        epistemic = EpistemicLevel.OBSERVATIONAL_ASSOCIATION
        identifiable = True
        refusal_reason = None
    else:
        epistemic = EpistemicLevel.OBSERVATIONAL_ASSOCIATION
        identifiable = len(adj_cols) > 0
        refusal_reason = None

    interp = (
        f"Under the backdoor adjustment set {adj_cols or ['(none observed)']}, "
        f"Cross-Fitted DML estimates ATE={primary_est:+.4f} (SE={primary_se:.4f}, p={primary_p:.3e}) "
        f"and Backdoor OLS estimates {ate_ols:+.4f} (E-value={e_val}). "
        f"Classification: {epistemic.value.replace('_', ' ').title()}. "
        "Causal interpretation holds ONLY if no unmeasured confounders remain outside the DAG."
    )

    return CausalAnalysisResult(
        analysis_id=_causal_id(),
        dataset_id=dataset_id,
        research_question=rq,
        treatment=treatment,
        outcome=outcome,
        causal_graph=graph,
        assumptions=assumptions,
        identification_strategy=(
            f"Backdoor Adjustment on {adj_cols}"
            if adj_cols
            else "Unadjusted Direct Effect (Warning: No Measured Confounders Identified)"
        ),
        identifiable=identifiable,
        refusal_reason=refusal_reason,
        estimates=estimates,
        heterogeneous_effects=cate_results,
        counterfactual_summary=counterfactual_summary,
        refutations=refutations,
        e_value=e_val,
        epistemic_level=epistemic,
        interpretation=interp,
        limitations=[
            "Observational causal identification depends on untestable conditional ignorability (no unmeasured confounders).",
            f"An unmeasured confounder would need strength >= E-value ({e_val}) with both treatment and outcome to explain away the estimate.",
        ],
    )
