"""System D: Statistical Research Engine — assumption-audited statistical tests, regression, Bayesian inference, bootstrap & power."""

from __future__ import annotations

import math
import uuid
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.power import TTestIndPower

from core.schemas.models import (
    AssumptionCheck,
    EpistemicLevel,
    StatisticalExperimentRecord,
)


def _exp_id() -> str:
    return f"exp_{uuid.uuid4().hex[:12]}"


def _bootstrap_ci(
    stat_fn: Any,
    arrays: tuple[np.ndarray, ...],
    n_resamples: int = 400,
    alpha: float = 0.05,
    seed: int = 42,
) -> list[float] | None:
    rng = np.random.default_rng(seed)
    boot_vals: list[float] = []
    for _ in range(n_resamples):
        sampled = tuple(arr[rng.integers(0, len(arr), size=len(arr))] for arr in arrays)
        try:
            v = float(stat_fn(*sampled))
            if np.isfinite(v):
                boot_vals.append(v)
        except Exception:
            continue
    if len(boot_vals) < 30:
        return None
    low = float(np.percentile(boot_vals, 100 * alpha / 2))
    high = float(np.percentile(boot_vals, 100 * (1 - alpha / 2)))
    return [round(low, 6), round(high, 6)]


def _bic_bayes_factor_10(n: int, r_squared: float, k_extra: int = 1) -> float | None:
    """Wagenmakers (2007) BIC approximation to Bayes Factor BF_10."""
    if n <= k_extra + 2 or r_squared < 0.0 or r_squared >= 0.999999:
        return None
    # Delta BIC = n * log(1 - R^2) + k * log(n); BF_10 = exp(-Delta BIC / 2)
    delta_bic = n * math.log(max(1e-12, 1.0 - r_squared)) + k_extra * math.log(n)
    exponent = max(-40.0, min(40.0, -0.5 * delta_bic))
    return round(float(math.exp(exponent)), 4)


def apply_multiple_testing_correction(
    p_values: list[float], method: str = "fdr_bh", alpha: float = 0.05
) -> tuple[list[bool], list[float]]:
    """Apply Benjamini-Hochberg FDR or Holm-Bonferroni correction across a family of tests."""
    if not p_values:
        return [], []
    clean = np.clip(np.asarray(p_values, dtype=float), 0.0, 1.0)
    rejected, p_adj, _, _ = multipletests(clean, alpha=alpha, method=method)
    return [bool(r) for r in rejected], [float(p) for p in p_adj]


def compare_two_groups(
    df: pd.DataFrame,
    group_col: str,
    metric_col: str,
    dataset_id: str,
    hypothesis_id: str | None = None,
    seed: int = 42,
) -> StatisticalExperimentRecord:
    """Compare a numeric metric across two groups with automatic normality & homoscedasticity checks."""
    sub = df[[group_col, metric_col]].dropna()
    sub[metric_col] = pd.to_numeric(sub[metric_col], errors="coerce")
    sub = sub.dropna()
    groups = [(str(k), g[metric_col].to_numpy(dtype=float)) for k, g in sub.groupby(group_col) if len(g) >= 3]
    groups.sort(key=lambda item: len(item[1]), reverse=True)
    if len(groups) < 2:
        raise ValueError(f"Need at least 2 non-empty groups in '{group_col}' to compare '{metric_col}'.")

    (name_a, a), (name_b, b) = groups[0], groups[1]
    n_a, n_b = len(a), len(b)
    n_total = n_a + n_b
    assumptions: list[AssumptionCheck] = []

    # Sample size check
    assumptions.append(
        AssumptionCheck(
            name="Minimum group sample size (n >= 15)",
            passed=(n_a >= 15 and n_b >= 15),
            statistic=float(min(n_a, n_b)),
            detail=f"Group '{name_a}' n={n_a}, Group '{name_b}' n={n_b}.",
        )
    )

    # Normality check (Shapiro-Wilk on capped 2000 subsample)
    rng = np.random.default_rng(seed)
    a_sub = a if n_a <= 2000 else rng.choice(a, 2000, replace=False)
    b_sub = b if n_b <= 2000 else rng.choice(b, 2000, replace=False)
    _, p_norm_a = stats.shapiro(a_sub) if np.std(a_sub) > 0 else (1.0, 0.0)
    _, p_norm_b = stats.shapiro(b_sub) if np.std(b_sub) > 0 else (1.0, 0.0)
    normal_ok = bool(p_norm_a > 0.05 and p_norm_b > 0.05) or (n_a >= 50 and n_b >= 50 and abs(float(stats.skew(a))) < 1.5 and abs(float(stats.skew(b))) < 1.5)
    assumptions.append(
        AssumptionCheck(
            name="Approximate normality / CLT applicability",
            passed=normal_ok,
            p_value=round(float(min(p_norm_a, p_norm_b)), 6),
            detail=f"Shapiro-Wilk p=('{name_a}': {p_norm_a:.4f}, '{name_b}': {p_norm_b:.4f}).",
        )
    )

    # Homoscedasticity check (Levene)
    lev_stat, lev_p = stats.levene(a, b)
    equal_var = bool(lev_p > 0.05)
    assumptions.append(
        AssumptionCheck(
            name="Homogeneity of variances (Levene test)",
            passed=equal_var,
            statistic=round(float(lev_stat), 4),
            p_value=round(float(lev_p), 6),
            detail=f"Levene W={lev_stat:.3f}, p={lev_p:.4f}.",
        )
    )

    diff_mean = float(np.mean(a) - np.mean(b))
    pooled_sd = float(np.sqrt(((n_a - 1) * np.var(a, ddof=1) + (n_b - 1) * np.var(b, ddof=1)) / max(1, n_total - 2)))
    cohens_d = diff_mean / max(pooled_sd, 1e-9)

    if normal_ok:
        if equal_var:
            method_name = "Student's Independent Two-Sample t-test"
            rationale = "Selected parametric Student's t-test because normality/CLT and Levene equal-variance assumptions passed."
            stat_val, p_val = stats.ttest_ind(a, b, equal_var=True)
        else:
            method_name = "Welch's Two-Sample t-test"
            rationale = "Selected Welch's t-test because normality/CLT is acceptable while Levene's test indicated unequal variances."
            stat_val, p_val = stats.ttest_ind(a, b, equal_var=False)
        effect_size = round(float(cohens_d), 4)
        effect_name = "Cohen's d"
        se = float(np.sqrt(np.var(a, ddof=1) / n_a + np.var(b, ddof=1) / n_b))
        ci = [round(diff_mean - 1.96 * se, 6), round(diff_mean + 1.96 * se, 6)]
    else:
        method_name = "Mann-Whitney U Test"
        rationale = "Selected non-parametric Mann-Whitney U test because distributions violated normality/symmetry assumptions."
        stat_val, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")
        # Rank-biserial correlation: r = 1 - 2U / (n_a * n_b)
        rank_biserial = 1.0 - (2.0 * float(stat_val)) / (n_a * n_b)
        effect_size = round(float(rank_biserial), 4)
        effect_name = "Rank-biserial r"
        ci = None

    boot_ci = _bootstrap_ci(lambda x, y: float(np.mean(x) - np.mean(y)), (a, b), seed=seed)
    if ci is None:
        ci = boot_ci

    # Statistical power estimate
    try:
        power = float(
            TTestIndPower().power(
                effect_size=max(0.01, abs(cohens_d)),
                nobs1=n_a,
                ratio=n_b / max(1, n_a),
                alpha=0.05,
            )
        )
        power = round(min(1.0, max(0.0, power)), 4)
    except Exception:
        power = None

    # Approximate R^2 for BIC Bayes Factor
    r_sq = (cohens_d**2) / (cohens_d**2 + 4.0)
    bf10 = _bic_bayes_factor_10(n_total, r_sq, k_extra=1)

    # Bayesian Normal-Normal posterior approximation for mean difference
    se_diff = float(np.sqrt(np.var(a, ddof=1) / n_a + np.var(b, ddof=1) / n_b))
    prob_gt_zero = float(1.0 - stats.norm.cdf(0.0, loc=diff_mean, scale=max(se_diff, 1e-9)))
    posterior_summary = {
        "mean_difference": round(diff_mean, 6),
        "posterior_sd": round(se_diff, 6),
        "credible_interval_95": [round(diff_mean - 1.96 * se_diff, 6), round(diff_mean + 1.96 * se_diff, 6)],
        "prob_positive_difference": round(prob_gt_zero, 4),
    }

    return StatisticalExperimentRecord(
        experiment_id=_exp_id(),
        dataset_id=dataset_id,
        hypothesis_id=hypothesis_id,
        method_name=method_name,
        method_category="hypothesis_test",
        selection_rationale=rationale,
        variables=[group_col, metric_col],
        sample_size=n_total,
        random_seed=seed,
        assumptions=assumptions,
        test_statistic=round(float(stat_val), 4),
        p_value=float(p_val),
        effect_size=effect_size,
        effect_size_name=effect_name,
        confidence_interval=ci,
        bootstrap_ci=boot_ci,
        statistical_power=power,
        bayes_factor_10=bf10,
        posterior_summary=posterior_summary,
        interpretation=(
            f"Comparing '{metric_col}' between '{group_col}={name_a}' (mean={np.mean(a):.3f}, n={n_a}) and "
            f"'{group_col}={name_b}' (mean={np.mean(b):.3f}, n={n_b}) using {method_name}: "
            f"stat={stat_val:.3f}, p={p_val:.3e}, {effect_name}={effect_size:.3f}."
        ),
        limitations=[
            "Unadjusted group comparison; does not control for confounding variables.",
            "Observational difference does not establish causal effect of group membership.",
        ],
        epistemic_level=EpistemicLevel.OBSERVATIONAL_ASSOCIATION,
    )


def compare_multiple_groups(
    df: pd.DataFrame,
    group_col: str,
    metric_col: str,
    dataset_id: str,
    hypothesis_id: str | None = None,
    seed: int = 42,
) -> StatisticalExperimentRecord:
    """Compare numeric metric across >= 3 groups using One-way ANOVA or Kruskal-Wallis."""
    sub = df[[group_col, metric_col]].dropna()
    sub[metric_col] = pd.to_numeric(sub[metric_col], errors="coerce")
    sub = sub.dropna()
    grouped = [(str(k), g[metric_col].to_numpy(dtype=float)) for k, g in sub.groupby(group_col) if len(g) >= 5]
    if len(grouped) < 2:
        raise ValueError(f"Insufficient groups in '{group_col}' for multi-group comparison.")
    if len(grouped) == 2:
        return compare_two_groups(df, group_col, metric_col, dataset_id, hypothesis_id, seed)

    arrays = [g[1] for g in grouped]
    n_total = sum(len(a) for a in arrays)
    lev_stat, lev_p = stats.levene(*arrays)
    equal_var = bool(lev_p > 0.05)
    max_skew = max(abs(float(stats.skew(a))) for a in arrays if len(a) >= 3)
    normal_ok = max_skew < 1.5

    assumptions = [
        AssumptionCheck(
            name="Homogeneity of variances (Levene test)",
            passed=equal_var,
            statistic=round(float(lev_stat), 4),
            p_value=round(float(lev_p), 6),
            detail=f"Levene W={lev_stat:.3f}, p={lev_p:.4f}.",
        ),
        AssumptionCheck(
            name="Group skewness within symmetric bounds (|skew| < 1.5)",
            passed=normal_ok,
            statistic=round(max_skew, 4),
            detail=f"Maximum absolute group skewness={max_skew:.3f}.",
        ),
    ]

    if equal_var and normal_ok:
        method_name = "One-Way ANOVA"
        rationale = "Selected parametric One-Way ANOVA because group variances and skewness satisfied assumptions."
        stat_val, p_val = stats.f_oneway(*arrays)
        grand_mean = float(np.concatenate(arrays).mean())
        ss_between = sum(len(a) * (float(a.mean()) - grand_mean) ** 2 for a in arrays)
        ss_total = float(np.sum((np.concatenate(arrays) - grand_mean) ** 2))
        effect_size = round(ss_between / max(ss_total, 1e-9), 4)
        effect_name = "Eta-squared"
    else:
        method_name = "Kruskal-Wallis H Test"
        rationale = "Selected non-parametric Kruskal-Wallis test due to variance heterogeneity or skewness."
        stat_val, p_val = stats.kruskal(*arrays)
        effect_size = round(max(0.0, float((stat_val - len(arrays) + 1) / max(1, n_total - len(arrays)))), 4)
        effect_name = "Epsilon-squared"

    bf10 = _bic_bayes_factor_10(n_total, min(0.99, effect_size), k_extra=len(arrays) - 1)
    return StatisticalExperimentRecord(
        experiment_id=_exp_id(),
        dataset_id=dataset_id,
        hypothesis_id=hypothesis_id,
        method_name=method_name,
        method_category="hypothesis_test",
        selection_rationale=rationale,
        variables=[group_col, metric_col],
        sample_size=n_total,
        random_seed=seed,
        assumptions=assumptions,
        test_statistic=round(float(stat_val), 4),
        p_value=float(p_val),
        effect_size=effect_size,
        effect_size_name=effect_name,
        bayes_factor_10=bf10,
        interpretation=(
            f"{method_name} across {len(arrays)} '{group_col}' groups on '{metric_col}' (n={n_total}): "
            f"stat={stat_val:.3f}, p={p_val:.3e}, {effect_name}={effect_size:.4f}."
        ),
        limitations=[
            "Omnibus test detects overall group heterogeneity without isolating pairwise causal mechanisms.",
        ],
        epistemic_level=EpistemicLevel.OBSERVATIONAL_ASSOCIATION,
    )


def test_categorical_association(
    df: pd.DataFrame,
    col_a: str,
    col_b: str,
    dataset_id: str,
    hypothesis_id: str | None = None,
    seed: int = 42,
) -> StatisticalExperimentRecord:
    """Chi-square test of independence (with Fisher's exact for sparse 2x2 tables) and Cramér's V."""
    sub = df[[col_a, col_b]].dropna()
    ct = pd.crosstab(sub[col_a], sub[col_b])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        raise ValueError(f"Contingency table for '{col_a}' x '{col_b}' has fewer than 2 levels.")
    n_total = int(ct.to_numpy().sum())
    chi2, p_chi2, dof, expected = stats.chi2_contingency(ct)
    min_expected = float(np.min(expected))
    expected_ok = min_expected >= 5.0

    assumptions = [
        AssumptionCheck(
            name="Expected cell frequency >= 5",
            passed=expected_ok,
            statistic=round(min_expected, 3),
            detail=f"Minimum expected cell count={min_expected:.2f} across {ct.shape[0]}x{ct.shape[1]} table.",
        )
    ]

    if not expected_ok and ct.shape == (2, 2):
        method_name = "Fisher's Exact Test"
        rationale = "Selected Fisher's exact test because 2x2 table contained expected cell counts < 5."
        stat_val, p_val = stats.fisher_exact(ct.to_numpy())
    else:
        method_name = "Pearson Chi-Square Test of Independence"
        rationale = "Selected Pearson Chi-Square test for categorical contingency independence."
        stat_val, p_val = chi2, p_chi2

    min_dim = min(ct.shape[0] - 1, ct.shape[1] - 1)
    cramers_v = float(np.sqrt(chi2 / max(1, n_total * max(1, min_dim))))
    bf10 = _bic_bayes_factor_10(n_total, min(0.99, cramers_v**2), k_extra=max(1, int(dof)))

    return StatisticalExperimentRecord(
        experiment_id=_exp_id(),
        dataset_id=dataset_id,
        hypothesis_id=hypothesis_id,
        method_name=method_name,
        method_category="hypothesis_test",
        selection_rationale=rationale,
        variables=[col_a, col_b],
        sample_size=n_total,
        random_seed=seed,
        assumptions=assumptions,
        test_statistic=round(float(stat_val), 4),
        p_value=float(p_val),
        effect_size=round(cramers_v, 4),
        effect_size_name="Cramér's V",
        bayes_factor_10=bf10,
        interpretation=(
            f"{method_name} between '{col_a}' and '{col_b}' (n={n_total}): "
            f"stat={stat_val:.3f}, p={p_val:.3e}, Cramér's V={cramers_v:.3f}."
        ),
        limitations=[
            "Contingency independence test evaluates marginal association and does not adjust for confounders.",
        ],
        epistemic_level=EpistemicLevel.OBSERVATIONAL_ASSOCIATION,
    )


def test_correlation(
    df: pd.DataFrame,
    col_x: str,
    col_y: str,
    dataset_id: str,
    hypothesis_id: str | None = None,
    seed: int = 42,
) -> StatisticalExperimentRecord:
    """Pearson or Spearman correlation selected via skewness/outlier assumption checks with Fisher-z & bootstrap CI."""
    sub = df[[col_x, col_y]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) < 10:
        raise ValueError(f"Insufficient valid pairs (n={len(sub)}) for correlation between '{col_x}' and '{col_y}'.")
    x = sub[col_x].to_numpy(dtype=float)
    y = sub[col_y].to_numpy(dtype=float)
    n = len(x)

    skew_x = abs(float(stats.skew(x))) if np.std(x) > 0 else 0.0
    skew_y = abs(float(stats.skew(y))) if np.std(y) > 0 else 0.0
    linear_ok = skew_x < 1.5 and skew_y < 1.5 and len(np.unique(x)) > 5 and len(np.unique(y)) > 5

    assumptions = [
        AssumptionCheck(
            name="Continuous symmetry for Pearson linear correlation",
            passed=linear_ok,
            statistic=round(max(skew_x, skew_y), 4),
            detail=f"|skew({col_x})|={skew_x:.2f}, |skew({col_y})|={skew_y:.2f}.",
        )
    ]

    if linear_ok:
        method_name = "Pearson Product-Moment Correlation"
        rationale = "Selected Pearson r because both variables are continuous with moderate skewness."
        r_val, p_val = stats.pearsonr(x, y)
        effect_name = "Pearson r"
        boot_ci = _bootstrap_ci(lambda a, b: float(np.corrcoef(a, b)[0, 1]), (x, y), seed=seed)
    else:
        method_name = "Spearman Rank Correlation"
        rationale = "Selected Spearman rho because at least one variable is skewed, ordinal, or binary."
        r_val, p_val = stats.spearmanr(x, y)
        effect_name = "Spearman rho"
        boot_ci = _bootstrap_ci(lambda a, b: float(stats.spearmanr(a, b)[0]), (x, y), seed=seed)

    r_clipped = max(-0.99999, min(0.99999, float(r_val)))
    # Fisher z 95% CI
    z = np.arctanh(r_clipped)
    se_z = 1.0 / math.sqrt(max(1, n - 3))
    ci = [round(float(np.tanh(z - 1.96 * se_z)), 6), round(float(np.tanh(z + 1.96 * se_z)), 6)]

    # Approximate power for correlation using Fisher z
    z_crit = 1.96
    power = float(
        1.0
        - stats.norm.cdf(z_crit - abs(z) / se_z)
        + stats.norm.cdf(-z_crit - abs(z) / se_z)
    )
    bf10 = _bic_bayes_factor_10(n, r_clipped**2, k_extra=1)

    return StatisticalExperimentRecord(
        experiment_id=_exp_id(),
        dataset_id=dataset_id,
        hypothesis_id=hypothesis_id,
        method_name=method_name,
        method_category="correlation",
        selection_rationale=rationale,
        variables=[col_x, col_y],
        sample_size=n,
        random_seed=seed,
        assumptions=assumptions,
        test_statistic=round(float(r_val), 4),
        p_value=float(p_val),
        effect_size=round(float(r_val), 4),
        effect_size_name=effect_name,
        confidence_interval=ci,
        bootstrap_ci=boot_ci,
        statistical_power=round(min(1.0, max(0.0, power)), 4),
        bayes_factor_10=bf10,
        interpretation=(
            f"{method_name} between '{col_x}' and '{col_y}' (n={n}): "
            f"{effect_name}={r_val:.4f} (95% CI [{ci[0]:.3f}, {ci[1]:.3f}], p={p_val:.3e})."
        ),
        limitations=[
            "Correlation measures bivariate association only and does not imply causation.",
            "Confounding variables or non-linear relationships may distort bivariate coefficients.",
        ],
        epistemic_level=EpistemicLevel.OBSERVATIONAL_ASSOCIATION,
    )


def run_regression_analysis(
    df: pd.DataFrame,
    outcome_col: str,
    predictor_cols: list[str],
    dataset_id: str,
    hypothesis_id: str | None = None,
    interaction_pair: tuple[str, str] | None = None,
    seed: int = 42,
) -> StatisticalExperimentRecord:
    """Run OLS (with HC3 robust SEs, Breusch-Pagan & VIF checks) or Logistic regression."""
    use_cols = list(dict.fromkeys([outcome_col] + predictor_cols))
    sub = df[use_cols].dropna().copy()
    if len(sub) < 25:
        raise ValueError(f"Insufficient complete rows (n={len(sub)}) for regression.")

    y_raw = pd.to_numeric(sub[outcome_col], errors="coerce")
    valid = y_raw.notna()
    sub = sub.loc[valid].copy()
    y = y_raw.loc[valid].to_numpy(dtype=float)

    X_df = pd.get_dummies(sub[predictor_cols], drop_first=True, dtype=float)
    # Add interaction term if requested for moderation testing
    inter_col_name: str | None = None
    if interaction_pair:
        p1, p2 = interaction_pair
        c1 = [c for c in X_df.columns if c == p1 or c.startswith(f"{p1}_")]
        c2 = [c for c in X_df.columns if c == p2 or c.startswith(f"{p2}_")]
        if c1 and c2:
            inter_col_name = f"{c1[0]}__x__{c2[0]}"
            X_df[inter_col_name] = X_df[c1[0]] * X_df[c2[0]]

    # Drop zero-variance columns
    X_df = X_df.loc[:, X_df.nunique() > 1]
    if X_df.shape[1] == 0:
        raise ValueError("No non-constant predictors remain after encoding.")

    X_const = sm.add_constant(X_df, has_constant="add")
    unique_y = np.unique(y)
    is_binary = len(unique_y) == 2 and set(unique_y.tolist()).issubset({0.0, 1.0})

    assumptions: list[AssumptionCheck] = []
    # Multicollinearity VIF check
    vifs: dict[str, float] = {}
    if X_df.shape[1] >= 2:
        mat = X_const.to_numpy(dtype=float)
        for idx, col in enumerate(X_const.columns):
            if col == "const":
                continue
            try:
                v = float(variance_inflation_factor(mat, idx))
                vifs[col] = round(v, 3) if np.isfinite(v) else 999.0
            except Exception:
                vifs[col] = 999.0
        max_vif = max(vifs.values()) if vifs else 1.0
        assumptions.append(
            AssumptionCheck(
                name="Low multicollinearity (max VIF < 10)",
                passed=max_vif < 10.0,
                statistic=round(max_vif, 3),
                detail=f"Maximum VIF across predictors={max_vif:.2f}.",
            )
        )

    focus_col = inter_col_name or X_df.columns[0]
    if is_binary:
        method_name = "Logistic Regression (MLE)"
        rationale = f"Selected Logistic Regression because outcome '{outcome_col}' is binary (0/1)."
        model = sm.Logit(y, X_const).fit(disp=False, maxiter=200)
        coef_val = float(model.params[focus_col])
        p_val = float(model.pvalues[focus_col])
        ci_arr = model.conf_int().loc[focus_col].tolist()
        effect_size = round(float(np.exp(coef_val)), 4)
        effect_name = f"Odds Ratio ({focus_col})"
        r2_metric = float(model.prsquared)
        reg_summary = {
            "pseudo_r_squared": round(r2_metric, 4),
            "aic": round(float(model.aic), 2),
            "bic": round(float(model.bic), 2),
            "coefficients": {
                k: {
                    "coef": round(float(model.params[k]), 5),
                    "odds_ratio": round(float(np.exp(np.clip(model.params[k], -20, 20))), 5),
                    "std_err": round(float(model.bse[k]), 5),
                    "p_value": float(model.pvalues[k]),
                }
                for k in model.params.index
                if k != "const"
            },
            "vifs": vifs,
        }
        stat_val = float(model.tvalues[focus_col])
        ci = [round(float(np.exp(np.clip(ci_arr[0], -20, 20))), 5), round(float(np.exp(np.clip(ci_arr[1], -20, 20))), 5)]
    else:
        method_name = "OLS Regression (HC3 Heteroscedasticity-Robust SE)"
        rationale = f"Selected OLS with HC3 robust standard errors because outcome '{outcome_col}' is continuous."
        base_ols = sm.OLS(y, X_const).fit()
        bp_lm, bp_p, _, _ = het_breuschpagan(base_ols.resid, X_const)
        assumptions.append(
            AssumptionCheck(
                name="Homoscedasticity (Breusch-Pagan test)",
                passed=bool(bp_p > 0.05),
                statistic=round(float(bp_lm), 4),
                p_value=round(float(bp_p), 6),
                detail=f"Breusch-Pagan LM={bp_lm:.2f}, p={bp_p:.4f} (HC3 robust SEs applied regardless).",
            )
        )
        model = base_ols.get_robustcov_results(cov_type="HC3")
        param_names = list(X_const.columns)
        f_idx = param_names.index(focus_col)
        coef_val = float(model.params[f_idx])
        p_val = float(model.pvalues[f_idx])
        ci_row = model.conf_int()[f_idx]
        ci = [round(float(ci_row[0]), 6), round(float(ci_row[1]), 6)]
        # Standardized beta for focus predictor
        sx = float(np.std(X_df[focus_col]))
        sy = float(np.std(y))
        effect_size = round(coef_val * sx / max(sy, 1e-9), 4)
        effect_name = f"Standardized beta ({focus_col})"
        r2_metric = float(model.rsquared)
        stat_val = float(model.tvalues[f_idx])
        reg_summary = {
            "r_squared": round(r2_metric, 4),
            "adj_r_squared": round(float(model.rsquared_adj), 4),
            "f_pvalue": float(model.f_pvalue) if model.f_pvalue is not None else None,
            "coefficients": {
                col: {
                    "coef": round(float(model.params[i]), 5),
                    "std_err_hc3": round(float(model.bse[i]), 5),
                    "p_value": float(model.pvalues[i]),
                }
                for i, col in enumerate(param_names)
                if col != "const"
            },
            "vifs": vifs,
        }

    bf10 = _bic_bayes_factor_10(len(sub), max(0.0, min(0.99, r2_metric)), k_extra=X_df.shape[1])
    return StatisticalExperimentRecord(
        experiment_id=_exp_id(),
        dataset_id=dataset_id,
        hypothesis_id=hypothesis_id,
        method_name=method_name,
        method_category="regression",
        selection_rationale=rationale,
        variables=use_cols,
        sample_size=int(len(sub)),
        random_seed=seed,
        assumptions=assumptions,
        test_statistic=round(stat_val, 4),
        p_value=p_val,
        effect_size=effect_size,
        effect_size_name=effect_name,
        confidence_interval=ci,
        bayes_factor_10=bf10,
        regression_summary=reg_summary,
        interpretation=(
            f"{method_name} predicting '{outcome_col}' from {predictor_cols} (n={len(sub)}): "
            f"focus term '{focus_col}' has {effect_name}={effect_size:.4f}, p={p_val:.3e}, fit R²={r2_metric:.3f}."
        ),
        limitations=[
            "Regression coefficients represent conditional associations under linearity/link assumptions, not causal effects unless backdoor identifiability holds.",
        ],
        epistemic_level=EpistemicLevel.OBSERVATIONAL_ASSOCIATION,
    )


def run_bayesian_proportion_or_mean(
    df: pd.DataFrame,
    metric_col: str,
    dataset_id: str,
    group_col: str | None = None,
    seed: int = 42,
) -> StatisticalExperimentRecord:
    """Conjugate Bayesian posterior estimation (Beta-Binomial for binary or Normal-Normal for continuous)."""
    rng = np.random.default_rng(seed)
    series = pd.to_numeric(df[metric_col], errors="coerce").dropna()
    if len(series) < 10:
        raise ValueError(f"Insufficient observations in '{metric_col}' for Bayesian estimation.")

    uniq = set(series.unique().tolist())
    is_binary = uniq.issubset({0, 1}) and len(uniq) == 2

    if group_col and group_col in df.columns:
        sub = df[[group_col, metric_col]].dropna()
        sub[metric_col] = pd.to_numeric(sub[metric_col], errors="coerce")
        sub = sub.dropna()
        groups = [(str(k), g[metric_col].to_numpy(dtype=float)) for k, g in sub.groupby(group_col) if len(g) >= 5]
        groups.sort(key=lambda x: len(x[1]), reverse=True)
        if len(groups) >= 2 and is_binary:
            (ga, a), (gb, b) = groups[0], groups[1]
            post_a = rng.beta(1 + a.sum(), 1 + len(a) - a.sum(), size=10_000)
            post_b = rng.beta(1 + b.sum(), 1 + len(b) - b.sum(), size=10_000)
            diff = post_a - post_b
            ci = [round(float(np.percentile(diff, 2.5)), 5), round(float(np.percentile(diff, 97.5)), 5)]
            p_pos = float(np.mean(diff > 0))
            return StatisticalExperimentRecord(
                experiment_id=_exp_id(),
                dataset_id=dataset_id,
                method_name="Bayesian Beta-Binomial Two-Group Comparison (Uniform Prior Beta(1,1))",
                method_category="bayesian",
                selection_rationale=f"Selected conjugate Beta-Binomial model because '{metric_col}' is binary across groups of '{group_col}'.",
                variables=[group_col, metric_col],
                sample_size=int(len(a) + len(b)),
                random_seed=seed,
                effect_size=round(float(np.mean(diff)), 5),
                effect_size_name=f"Posterior mean rate diff ({ga} - {gb})",
                confidence_interval=ci,
                posterior_summary={
                    "group_a": ga,
                    "group_a_posterior_mean": round(float(np.mean(post_a)), 5),
                    "group_b": gb,
                    "group_b_posterior_mean": round(float(np.mean(post_b)), 5),
                    "posterior_mean_diff": round(float(np.mean(diff)), 5),
                    "credible_interval_95": ci,
                    "prob_a_greater_than_b": round(p_pos, 4),
                },
                interpretation=(
                    f"Posterior rate difference between '{ga}' and '{gb}' on '{metric_col}' is "
                    f"{np.mean(diff):+.4f} (95% CrI [{ci[0]:.4f}, {ci[1]:.4f}], P({ga}>{gb})={p_pos:.3f})."
                ),
                limitations=["Uses weakly informative Beta(1,1) prior; observational comparison remains unadjusted."],
                epistemic_level=EpistemicLevel.OBSERVATIONAL_ASSOCIATION,
            )

    # Single-variable Bayesian posterior
    mean_v = float(series.mean())
    se_v = float(series.std(ddof=1) / math.sqrt(len(series)))
    ci = [round(mean_v - 1.96 * se_v, 5), round(mean_v + 1.96 * se_v, 5)]
    return StatisticalExperimentRecord(
        experiment_id=_exp_id(),
        dataset_id=dataset_id,
        method_name="Bayesian Conjugate Posterior Estimation",
        method_category="bayesian",
        selection_rationale=f"Estimated posterior mean and 95% credible interval for '{metric_col}'.",
        variables=[metric_col],
        sample_size=int(len(series)),
        random_seed=seed,
        effect_size=round(mean_v, 5),
        effect_size_name="Posterior Mean",
        confidence_interval=ci,
        posterior_summary={"posterior_mean": round(mean_v, 5), "posterior_se": round(se_v, 5), "credible_interval_95": ci},
        interpretation=f"Posterior mean of '{metric_col}' is {mean_v:.4f} (95% CrI [{ci[0]:.4f}, {ci[1]:.4f}]).",
        limitations=["Descriptive univariate posterior; does not test causal or multivariate relationships."],
        epistemic_level=EpistemicLevel.OBSERVATIONAL_ASSOCIATION,
    )


def auto_test_relationship(
    df: pd.DataFrame,
    predictor: str,
    outcome: str,
    dataset_id: str,
    hypothesis_id: str | None = None,
    moderator: str | None = None,
    covariates: list[str] | None = None,
    seed: int = 42,
) -> StatisticalExperimentRecord:
    """Intelligently select and execute the right statistical test based on variable types."""
    if moderator and moderator in df.columns:
        preds = [predictor, moderator] + [c for c in (covariates or []) if c in df.columns and c not in {predictor, moderator, outcome}]
        return run_regression_analysis(
            df=df,
            outcome_col=outcome,
            predictor_cols=preds,
            dataset_id=dataset_id,
            hypothesis_id=hypothesis_id,
            interaction_pair=(predictor, moderator),
            seed=seed,
        )

    if covariates:
        valid_covs = [c for c in covariates if c in df.columns and c not in {predictor, outcome}]
        if valid_covs:
            return run_regression_analysis(
                df=df,
                outcome_col=outcome,
                predictor_cols=[predictor] + valid_covs,
                dataset_id=dataset_id,
                hypothesis_id=hypothesis_id,
                seed=seed,
            )

    p_series = df[predictor].dropna()
    o_series = df[outcome].dropna()
    p_is_num = pd.api.types.is_numeric_dtype(p_series) and p_series.nunique() > 2
    o_is_num = pd.api.types.is_numeric_dtype(o_series) and o_series.nunique() > 2

    if p_is_num and o_is_num:
        return test_correlation(df, predictor, outcome, dataset_id, hypothesis_id, seed)
    if not p_is_num and o_is_num:
        if p_series.nunique() == 2:
            return compare_two_groups(df, predictor, outcome, dataset_id, hypothesis_id, seed)
        return compare_multiple_groups(df, predictor, outcome, dataset_id, hypothesis_id, seed)
    if p_is_num and not o_is_num:
        # Numeric predictor vs binary/categorical outcome -> compare predictor across outcome groups or logistic regression
        o_num = pd.to_numeric(o_series, errors="coerce")
        if o_num.notna().all() and set(o_num.unique().tolist()).issubset({0, 1}):
            return run_regression_analysis(
                df, outcome_col=outcome, predictor_cols=[predictor], dataset_id=dataset_id, hypothesis_id=hypothesis_id, seed=seed
            )
        return compare_multiple_groups(df, outcome, predictor, dataset_id, hypothesis_id, seed)

    # Both categorical/binary
    return test_categorical_association(df, predictor, outcome, dataset_id, hypothesis_id, seed)


test_categorical_association.__test__ = False  # type: ignore[attr-defined]
test_correlation.__test__ = False  # type: ignore[attr-defined]

