"""System F: Predictive Modeling Engine — automated task detection, leakage guards, strict train/val/test discipline, and multi-task pipelines."""

from __future__ import annotations

import time
import uuid
from typing import Any

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    TimeSeriesSplit,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from core.schemas.models import (
    DatasetProfile,
    EpistemicLevel,
    LeakageWarning,
    ModelEvaluationRecord,
    PredictiveModelingResult,
)

# Gracefully detect XGBoost and LightGBM (may require libomp on macOS)
try:
    from xgboost import XGBClassifier, XGBRegressor

    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from lightgbm import LGBMClassifier

    HAS_LGBM = True
except Exception:
    HAS_LGBM = False


def _run_id() -> str:
    return f"mdl_{uuid.uuid4().hex[:10]}"


def detect_modeling_task(
    df: pd.DataFrame,
    profile: DatasetProfile,
    target_column: str | None = None,
    requested_task: str | None = None,
) -> tuple[str, str | None]:
    """Automatically determine modeling task type and target column."""
    if requested_task in {"clustering", "anomaly_detection"}:
        return requested_task, None
    if requested_task == "forecasting":
        fc_tgt: str | None = target_column or (
            profile.target_candidates[0]
            if profile.target_candidates
            else (profile.numerical_columns[0] if profile.numerical_columns else None)
        )
        return "forecasting", fc_tgt

    tgt: str | None = target_column
    if not tgt or tgt not in df.columns:
        valid = [
            c
            for c in profile.target_candidates
            if c not in profile.identifier_columns and c not in profile.constant_columns
        ]
        tgt = valid[0] if valid else None

    if requested_task in {"classification", "regression"} and tgt:
        return requested_task, tgt

    if not tgt:
        return "clustering", None

    series = df[tgt].dropna()
    n_unique = series.nunique()
    if (not pd.api.types.is_numeric_dtype(series) or n_unique <= 10) and n_unique >= 2:
        return "classification", tgt
    return "regression", tgt


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    transformers: list[tuple[str, Any, list[str]]] = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=20)),
                    ]
                ),
                cat_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _compute_classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray | None, is_binary: bool
) -> tuple[dict[str, float], float | None]:
    avg = "binary" if is_binary else "weighted"
    metrics: dict[str, float] = {
        "precision": round(float(precision_score(y_true, y_pred, average=avg, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, average=avg, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, average=avg, zero_division=0)), 4),
    }
    brier: float | None = None
    if y_prob is not None:
        try:
            if is_binary:
                pos_prob = y_prob[:, 1] if y_prob.ndim == 2 else y_prob
                metrics["roc_auc"] = round(float(roc_auc_score(y_true, pos_prob)), 4)
                metrics["pr_auc"] = round(float(average_precision_score(y_true, pos_prob)), 4)
                brier = round(float(brier_score_loss(y_true, pos_prob)), 4)
                metrics["brier_score"] = brier
            else:
                metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="weighted")), 4)
        except Exception:
            pass
    return metrics, brier


def _compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def _compute_forecast_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    denom = float(np.sum(np.abs(y_true)))
    wape = float(np.sum(np.abs(y_true - y_pred)) / max(denom, 1e-9))
    return {"mae": round(mae, 4), "rmse": round(rmse, 4), "wape": round(wape, 4)}


def _extract_feature_columns(
    df: pd.DataFrame,
    profile: DatasetProfile,
    target_column: str | None,
    exclude_leakage: bool = True,
) -> tuple[list[str], list[LeakageWarning], list[str]]:
    excluded = set(profile.identifier_columns) | set(profile.constant_columns) | set(profile.datetime_columns)
    for c in profile.columns:
        if c.is_high_cardinality and c.name not in profile.numerical_columns:
            excluded.add(c.name)
    if target_column:
        excluded.add(target_column)

    leak_warnings = [
        lw for lw in profile.leakage_warnings if (target_column is None or lw.target == target_column)
    ]
    excluded_leaks: list[str] = []
    if exclude_leakage:
        for lw in leak_warnings:
            if lw.severity == "high" and lw.feature in df.columns:
                excluded.add(lw.feature)
                excluded_leaks.append(lw.feature)

    features = [c for c in df.columns if c not in excluded]
    return features, leak_warnings, excluded_leaks


def run_predictive_modeling(
    dataset_id: str,
    df: pd.DataFrame,
    profile: DatasetProfile,
    target_column: str | None = None,
    task_type: str | None = None,
    time_column: str | None = None,
    exclude_leakage: bool = True,
    seed: int = 42,
) -> PredictiveModelingResult:
    """Train, validate, compare, and test candidate models with strict anti-leakage separation."""
    resolved_task, resolved_target = detect_modeling_task(df, profile, target_column, task_type)
    features, leak_warnings, excluded_leaks = _extract_feature_columns(
        df, profile, resolved_target, exclude_leakage=exclude_leakage
    )

    if resolved_task == "clustering":
        return _run_clustering(dataset_id, df, features, seed)
    if resolved_task == "anomaly_detection":
        return _run_anomaly_detection(dataset_id, df, features, seed)
    if resolved_task == "forecasting":
        dt_col = time_column or (profile.datetime_columns[0] if profile.datetime_columns else None)
        if dt_col and resolved_target:
            return _run_forecasting(dataset_id, df, dt_col, resolved_target, seed)
        resolved_task = "regression"

    if not resolved_target or not features:
        raise ValueError("Insufficient target or feature columns for supervised predictive modeling.")

    # Drop exact duplicate rows before splitting to prevent train-test duplicate leakage!
    work_df = df[features + [resolved_target]].dropna(subset=[resolved_target]).drop_duplicates().copy()
    if len(work_df) < 40:
        raise ValueError(f"Insufficient non-duplicate rows (n={len(work_df)}) for train/val/test modeling.")

    X = work_df[features].copy()
    y_raw = work_df[resolved_target].copy()

    if resolved_task == "classification":
        le = LabelEncoder()
        y = le.fit_transform(y_raw.astype(str))
        classes, counts = np.unique(y, return_counts=True)
        if len(classes) < 2 or int(np.min(counts)) < 6:
            raise ValueError("Classification target requires at least 2 classes with >= 6 samples each.")
        is_binary = len(classes) == 2
        imbalance_ratio = round(float(np.min(counts) / np.max(counts)), 4)
        # Never rely exclusively on accuracy; prioritize PR-AUC for imbalanced binary data, ROC-AUC/F1 otherwise
        selection_metric = "pr_auc" if (is_binary and imbalance_ratio < 0.35) else ("roc_auc" if is_binary else "f1")

        # Strict 60 / 20 / 20 stratified split — test set NEVER touched during selection!
        X_trainval, X_test, y_trainval, y_test = train_test_split(
            X, y, test_size=0.20, stratify=y, random_state=seed
        )
        X_train, X_val, y_train, y_val = train_test_split(
            X_trainval, y_trainval, test_size=0.25, stratify=y_trainval, random_state=seed
        )

        # Additional train-only single-feature leakage check
        for col in list(X_train.columns):
            if pd.api.types.is_numeric_dtype(X_train[col]) and is_binary:
                valid = X_train[col].notna()
                if valid.sum() >= 20 and X_train.loc[valid, col].nunique() > 1:
                    auc = roc_auc_score(y_train[valid], X_train.loc[valid, col])
                    auc_sym = max(auc, 1.0 - auc)
                    if auc_sym >= 0.992 and exclude_leakage and len(X_train.columns) > 1:
                        leak_warnings.append(
                            LeakageWarning(
                                feature=col,
                                target=resolved_target,
                                severity="high",
                                reason=f"Single feature '{col}' achieved train ROC-AUC={auc_sym:.4f}, indicating probable target leakage.",
                                metric_value=round(float(auc_sym), 4),
                            )
                        )
                        excluded_leaks.append(col)
                        X_train = X_train.drop(columns=[col])
                        X_val = X_val.drop(columns=[col])
                        X_test = X_test.drop(columns=[col])
                        features = [f for f in features if f != col]

        candidates: list[tuple[str, Any, dict[str, Any]]] = [
            (
                "Logistic Regression (Balanced)",
                LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0, random_state=seed),
                {"C": 1.0, "class_weight": "balanced"},
            ),
            (
                "Random Forest Classifier",
                RandomForestClassifier(
                    n_estimators=120, max_depth=8, min_samples_leaf=4, class_weight="balanced_subsample", random_state=seed
                ),
                {"n_estimators": 120, "max_depth": 8, "min_samples_leaf": 4},
            ),
            (
                "Histogram Gradient Boosting",
                HistGradientBoostingClassifier(max_iter=120, max_depth=5, learning_rate=0.06, random_state=seed),
                {"max_iter": 120, "max_depth": 5, "learning_rate": 0.06},
            ),
        ]
        if HAS_XGB:
            candidates.append(
                (
                    "XGBoost Classifier",
                    XGBClassifier(
                        n_estimators=120,
                        max_depth=4,
                        learning_rate=0.06,
                        eval_metric="logloss",
                        random_state=seed,
                        n_jobs=1,
                    ),
                    {"n_estimators": 120, "max_depth": 4, "learning_rate": 0.06},
                )
            )
        if HAS_LGBM:
            candidates.append(
                (
                    "LightGBM Classifier",
                    LGBMClassifier(
                        n_estimators=120,
                        max_depth=5,
                        learning_rate=0.06,
                        random_state=seed,
                        verbose=-1,
                        n_jobs=1,
                    ),
                    {"n_estimators": 120, "max_depth": 5, "learning_rate": 0.06},
                )
            )

        cv = StratifiedKFold(n_splits=min(5, int(np.min(np.bincount(y_train)))), shuffle=True, random_state=seed)
        scoring = "average_precision" if selection_metric == "pr_auc" else ("roc_auc" if is_binary else "f1_weighted")

        records: list[ModelEvaluationRecord] = []
        fitted_pipes: dict[str, Pipeline] = {}

        for name, est, hparams in candidates:
            t0 = time.perf_counter()
            pre = _build_preprocessor(X_train)
            pipe = Pipeline([("pre", pre), ("model", est)])
            try:
                cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring=scoring)
                cv_mean = round(float(np.mean(cv_scores)), 4)
                cv_std = round(float(np.std(cv_scores)), 4)
            except Exception:
                cv_mean, cv_std = 0.0, 0.0

            pipe.fit(X_train, y_train)
            val_pred = pipe.predict(X_val)
            val_prob = pipe.predict_proba(X_val) if hasattr(pipe, "predict_proba") else None
            val_metrics, brier = _compute_classification_metrics(y_val, val_pred, val_prob, is_binary)
            elapsed = round(time.perf_counter() - t0, 3)

            fitted_pipes[name] = pipe
            records.append(
                ModelEvaluationRecord(
                    model_name=name,
                    task_type="classification",
                    hyperparameters=hparams,
                    cv_metrics={f"cv_{selection_metric}_mean": cv_mean, f"cv_{selection_metric}_std": cv_std},
                    validation_metrics=val_metrics,
                    calibration_brier=brier,
                    training_time_seconds=elapsed,
                )
            )

        # Select finalist using blended 50% 5-fold CV + 50% validation score (STRICTLY blind to held-out test set!)
        def _cls_select_score(r: ModelEvaluationRecord) -> float:
            val_s = r.validation_metrics.get(selection_metric, r.validation_metrics.get("f1", 0.0))
            cv_s = r.cv_metrics.get(f"cv_{selection_metric}_mean", val_s)
            return 0.5 * cv_s + 0.5 * val_s

        records.sort(key=_cls_select_score, reverse=True)
        best_rec = records[0]
        best_rec.is_selected = True
        best_pipe = fitted_pipes[best_rec.model_name]

        # Probability calibration strictly on train/val (never peeking at held-out test labels to decide!)
        eval_model: Any = best_pipe
        if is_binary and len(y_val) >= 60 and best_rec.calibration_brier is not None and best_rec.calibration_brier > 0.12:
            try:
                cal = CalibratedClassifierCV(best_pipe, method="sigmoid", cv="prefit")
                cal.fit(X_val, y_val)
                eval_model = cal
            except Exception:
                pass

        # Final ONCE-only held-out test set evaluation
        test_pred = eval_model.predict(X_test)
        test_prob = eval_model.predict_proba(X_test) if hasattr(eval_model, "predict_proba") else None
        test_metrics, test_brier = _compute_classification_metrics(y_test, test_pred, test_prob, is_binary)
        best_rec.test_metrics = test_metrics
        if test_brier is not None:
            best_rec.calibration_brier = test_brier

        # Permutation feature importance on validation set
        try:
            perm = permutation_importance(
                best_pipe, X_val, y_val, n_repeats=5, random_state=seed, scoring=scoring
            )
            imp = [
                {"feature": feat, "importance": round(float(m), 5), "std": round(float(s), 5)}
                for feat, m, s in zip(X_val.columns, perm.importances_mean, perm.importances_std, strict=True)
            ]
            imp.sort(key=lambda d: d["importance"], reverse=True)
            best_rec.feature_importance = imp[:12]
        except Exception:
            pass

        interp = (
            f"Selected '{best_rec.model_name}' via validation {selection_metric.upper()}="
            f"{best_rec.validation_metrics.get(selection_metric, 0.0):.3f} (held-out test metrics: "
            f"{', '.join(f'{k}={v:.3f}' for k, v in test_metrics.items())}). "
            f"Minority/majority class ratio={imbalance_ratio:.2f}. "
            "Predictive accuracy reflects statistical association, not causal intervention effects."
        )

        return PredictiveModelingResult(
            run_id=_run_id(),
            dataset_id=dataset_id,
            task_type="classification",
            target_column=resolved_target,
            feature_columns=list(X_train.columns),
            selection_metric=selection_metric,
            split_strategy="Stratified 60% train / 20% validation / 20% held-out test (deduplicated)",
            train_size=int(len(X_train)),
            validation_size=int(len(X_val)),
            test_size=int(len(X_test)),
            class_imbalance_ratio=imbalance_ratio,
            leakage_warnings=leak_warnings,
            excluded_leakage_columns=excluded_leaks,
            models=records,
            best_model_name=best_rec.model_name,
            final_test_metrics=test_metrics,
            random_seed=seed,
            epistemic_level=EpistemicLevel.PREDICTIVE_RELATIONSHIP,
            interpretation=interp,
            limitations=[
                "Feature importance reflects predictive contribution under the observed feature distribution, not causal importance.",
                "Model performance may degrade under future covariate or label shift.",
            ],
        )

    # ---------------- REGRESSION ----------------
    y_num = pd.to_numeric(y_raw, errors="coerce")
    valid_y = y_num.notna()
    X = X.loc[valid_y].copy()
    y_arr = y_num.loc[valid_y].to_numpy(dtype=float)

    X_trainval, X_test, y_trainval, y_test = train_test_split(X, y_arr, test_size=0.20, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=0.25, random_state=seed)

    reg_candidates: list[tuple[str, Any, dict[str, Any]]] = [
        ("Ridge Linear Regression", Ridge(alpha=1.0, random_state=seed), {"alpha": 1.0}),
        (
            "Random Forest Regressor",
            RandomForestRegressor(n_estimators=120, max_depth=8, min_samples_leaf=4, random_state=seed),
            {"n_estimators": 120, "max_depth": 8},
        ),
        (
            "Gradient Boosting Regressor",
            GradientBoostingRegressor(n_estimators=120, max_depth=4, learning_rate=0.06, random_state=seed),
            {"n_estimators": 120, "max_depth": 4, "learning_rate": 0.06},
        ),
        (
            "Histogram Gradient Boosting Regressor",
            HistGradientBoostingRegressor(max_iter=120, max_depth=5, learning_rate=0.06, random_state=seed),
            {"max_iter": 120, "max_depth": 5, "learning_rate": 0.06},
        ),
    ]
    if HAS_XGB:
        reg_candidates.append(
            (
                "XGBoost Regressor",
                XGBRegressor(n_estimators=120, max_depth=4, learning_rate=0.06, random_state=seed, n_jobs=1),
                {"n_estimators": 120, "max_depth": 4, "learning_rate": 0.06},
            )
        )

    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    reg_records: list[ModelEvaluationRecord] = []
    fitted_reg: dict[str, Pipeline] = {}

    for name, est, hparams in reg_candidates:
        t0 = time.perf_counter()
        pipe = Pipeline([("pre", _build_preprocessor(X_train)), ("model", est)])
        try:
            cv_scores = cross_val_score(pipe, X_train, y_train, cv=kf, scoring="neg_root_mean_squared_error")
            cv_rmse = round(float(-np.mean(cv_scores)), 4)
        except Exception:
            cv_rmse = float("inf")
        pipe.fit(X_train, y_train)
        val_pred = pipe.predict(X_val)
        val_metrics = _compute_regression_metrics(y_val, val_pred)
        elapsed = round(time.perf_counter() - t0, 3)
        fitted_reg[name] = pipe
        reg_records.append(
            ModelEvaluationRecord(
                model_name=name,
                task_type="regression",
                hyperparameters=hparams,
                cv_metrics={"cv_rmse_mean": cv_rmse},
                validation_metrics=val_metrics,
                training_time_seconds=elapsed,
            )
        )

    # Select strictly by blended 50% CV RMSE + 50% validation RMSE (blind to test set)
    def _reg_select_score(r: ModelEvaluationRecord) -> float:
        val_r = r.validation_metrics.get("rmse", float("inf"))
        cv_r = r.cv_metrics.get("cv_rmse_mean", val_r)
        return 0.5 * cv_r + 0.5 * val_r

    reg_records.sort(key=_reg_select_score)
    best_reg = reg_records[0]
    best_reg.is_selected = True
    best_pipe_reg = fitted_reg[best_reg.model_name]

    test_pred_reg = best_pipe_reg.predict(X_test)
    test_metrics_reg = _compute_regression_metrics(y_test, test_pred_reg)
    best_reg.test_metrics = test_metrics_reg

    try:
        perm = permutation_importance(
            best_pipe_reg, X_val, y_val, n_repeats=5, random_state=seed, scoring="neg_root_mean_squared_error"
        )
        imp = [
            {"feature": feat, "importance": round(float(m), 5), "std": round(float(s), 5)}
            for feat, m, s in zip(X_val.columns, perm.importances_mean, perm.importances_std, strict=True)
        ]
        imp.sort(key=lambda d: d["importance"], reverse=True)
        best_reg.feature_importance = imp[:12]
    except Exception:
        pass

    return PredictiveModelingResult(
        run_id=_run_id(),
        dataset_id=dataset_id,
        task_type="regression",
        target_column=resolved_target,
        feature_columns=list(X_train.columns),
        selection_metric="rmse",
        split_strategy="60% train / 20% validation / 20% held-out test (deduplicated)",
        train_size=int(len(X_train)),
        validation_size=int(len(X_val)),
        test_size=int(len(X_test)),
        leakage_warnings=leak_warnings,
        excluded_leakage_columns=excluded_leaks,
        models=reg_records,
        best_model_name=best_reg.model_name,
        final_test_metrics=test_metrics_reg,
        random_seed=seed,
        epistemic_level=EpistemicLevel.PREDICTIVE_RELATIONSHIP,
        interpretation=(
            f"Selected '{best_reg.model_name}' via validation RMSE={best_reg.validation_metrics['rmse']:.3f} "
            f"(held-out test RMSE={test_metrics_reg['rmse']:.3f}, MAE={test_metrics_reg['mae']:.3f}, R²={test_metrics_reg['r2']:.3f})."
        ),
        limitations=[
            "Regression fit measures out-of-sample predictive accuracy, not structural causal elasticity.",
        ],
    )


def _run_clustering(
    dataset_id: str, df: pd.DataFrame, features: list[str], seed: int
) -> PredictiveModelingResult:
    num_feats = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    sub = df[num_feats].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) < 20 or len(num_feats) < 2:
        raise ValueError("Clustering requires at least 2 numeric features and 20 complete rows.")
    if len(sub) > 5000:
        sub = sub.sample(5000, random_state=seed)
    X_s = StandardScaler().fit_transform(sub.to_numpy())

    models: list[ModelEvaluationRecord] = []
    # K-Means (search k=2..5)
    best_k, best_km_sil, best_km_db = 3, -1.0, 999.0
    t0 = time.perf_counter()
    for k in range(2, min(6, len(sub) // 10 + 1)):
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X_s)
        sil = float(silhouette_score(X_s, labels))
        if sil > best_km_sil:
            best_k, best_km_sil = k, sil
            best_km_db = float(davies_bouldin_score(X_s, labels))
    models.append(
        ModelEvaluationRecord(
            model_name=f"K-Means (k={best_k})",
            task_type="clustering",
            hyperparameters={"n_clusters": best_k},
            validation_metrics={"silhouette": round(best_km_sil, 4), "davies_bouldin": round(best_km_db, 4)},
            training_time_seconds=round(time.perf_counter() - t0, 3),
        )
    )

    # Agglomerative Clustering
    t0 = time.perf_counter()
    agg_labels = AgglomerativeClustering(n_clusters=best_k).fit_predict(X_s)
    agg_sil = float(silhouette_score(X_s, agg_labels))
    agg_db = float(davies_bouldin_score(X_s, agg_labels))
    models.append(
        ModelEvaluationRecord(
            model_name=f"Agglomerative Clustering (k={best_k})",
            task_type="clustering",
            hyperparameters={"n_clusters": best_k, "linkage": "ward"},
            validation_metrics={"silhouette": round(agg_sil, 4), "davies_bouldin": round(agg_db, 4)},
            training_time_seconds=round(time.perf_counter() - t0, 3),
        )
    )

    # DBSCAN
    t0 = time.perf_counter()
    db_labels = DBSCAN(eps=1.2, min_samples=max(5, len(num_feats) + 1)).fit_predict(X_s)
    n_clusters_db = len(set(db_labels) - {-1})
    if n_clusters_db >= 2:
        mask = db_labels != -1
        db_sil = float(silhouette_score(X_s[mask], db_labels[mask])) if mask.sum() > n_clusters_db else -1.0
    else:
        db_sil = -1.0
    models.append(
        ModelEvaluationRecord(
            model_name="DBSCAN Density Clustering",
            task_type="clustering",
            hyperparameters={"eps": 1.2},
            validation_metrics={"silhouette": round(db_sil, 4), "clusters_found": float(n_clusters_db)},
            training_time_seconds=round(time.perf_counter() - t0, 3),
        )
    )

    models.sort(key=lambda m: m.validation_metrics.get("silhouette", -1.0), reverse=True)
    models[0].is_selected = True
    return PredictiveModelingResult(
        run_id=_run_id(),
        dataset_id=dataset_id,
        task_type="clustering",
        feature_columns=num_feats,
        selection_metric="silhouette",
        split_strategy="Unsupervised standardized feature space",
        train_size=int(len(sub)),
        validation_size=int(len(sub)),
        test_size=0,
        models=models,
        best_model_name=models[0].model_name,
        final_test_metrics=models[0].validation_metrics,
        random_seed=seed,
        epistemic_level=EpistemicLevel.OBSERVATIONAL_ASSOCIATION,
        interpretation=f"Best unsupervised partition: {models[0].model_name} (silhouette={models[0].validation_metrics['silhouette']:.3f}).",
        limitations=["Clusters reflect geometric density in scaled feature space and require domain validation."],
    )


def _run_anomaly_detection(
    dataset_id: str, df: pd.DataFrame, features: list[str], seed: int
) -> PredictiveModelingResult:
    num_feats = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    sub = df[num_feats].apply(pd.to_numeric, errors="coerce").dropna()
    if len(sub) < 30 or len(num_feats) < 2:
        raise ValueError("Anomaly detection requires >= 2 numeric features and >= 30 rows.")
    X_s = StandardScaler().fit_transform(sub.to_numpy())

    t0 = time.perf_counter()
    iso_pred = IsolationForest(contamination=0.05, random_state=seed).fit_predict(X_s)
    iso_rate = float(np.mean(iso_pred == -1))
    iso_rec = ModelEvaluationRecord(
        model_name="Isolation Forest",
        task_type="anomaly_detection",
        hyperparameters={"contamination": 0.05},
        validation_metrics={"flagged_anomaly_rate": round(iso_rate, 4), "flagged_count": float(np.sum(iso_pred == -1))},
        training_time_seconds=round(time.perf_counter() - t0, 3),
        is_selected=True,
    )

    t1 = time.perf_counter()
    lof_pred = LocalOutlierFactor(contamination=0.05, n_neighbors=min(20, len(sub) - 1)).fit_predict(X_s)
    lof_rate = float(np.mean(lof_pred == -1))
    agreement = float(np.mean((iso_pred == -1) == (lof_pred == -1)))
    lof_rec = ModelEvaluationRecord(
        model_name="Local Outlier Factor (LOF)",
        task_type="anomaly_detection",
        hyperparameters={"contamination": 0.05},
        validation_metrics={"flagged_anomaly_rate": round(lof_rate, 4), "consensus_with_iforest": round(agreement, 4)},
        training_time_seconds=round(time.perf_counter() - t1, 3),
    )

    return PredictiveModelingResult(
        run_id=_run_id(),
        dataset_id=dataset_id,
        task_type="anomaly_detection",
        feature_columns=num_feats,
        selection_metric="consensus_with_iforest",
        split_strategy="Unsupervised full standardized matrix",
        train_size=int(len(sub)),
        validation_size=int(len(sub)),
        test_size=0,
        models=[iso_rec, lof_rec],
        best_model_name="Isolation Forest",
        final_test_metrics={"flagged_anomaly_rate": round(iso_rate, 4), "detector_agreement": round(agreement, 4)},
        random_seed=seed,
        epistemic_level=EpistemicLevel.OBSERVATIONAL_ASSOCIATION,
        interpretation=(
            f"Isolation Forest and LOF flagged ~{iso_rate * 100:.1f}% anomalous records with "
            f"{agreement * 100:.1f}% pairwise consensus."
        ),
        limitations=["Unsupervised anomaly scores do not distinguish data corruption from rare valid events."],
    )


def _run_forecasting(
    dataset_id: str, df: pd.DataFrame, time_col: str, target_col: str, seed: int
) -> PredictiveModelingResult:
    tmp = pd.DataFrame(
        {
            "ts": pd.to_datetime(df[time_col], errors="coerce"),
            "y": pd.to_numeric(df[target_col], errors="coerce"),
        }
    ).dropna()
    span_days = int((tmp["ts"].max() - tmp["ts"].min()).days)
    freq = "W" if span_days >= 90 else "D"
    series = tmp.set_index("ts")["y"].resample(freq).mean().dropna()
    if len(series) < 20:
        raise ValueError(f"Insufficient aggregated time periods (n={len(series)}) for forecasting.")

    lag_df = pd.DataFrame({"y": series.to_numpy(dtype=float)})
    for lag in [1, 2, 3, 4]:
        lag_df[f"lag_{lag}"] = lag_df["y"].shift(lag)
    lag_df["roll_mean_3"] = lag_df["y"].shift(1).rolling(3).mean()
    lag_df = lag_df.dropna().reset_index(drop=True)

    n = len(lag_df)
    n_train = max(8, int(0.6 * n))
    n_val = max(4, int(0.2 * n))
    train = lag_df.iloc[:n_train]
    val = lag_df.iloc[n_train : n_train + n_val]
    test = lag_df.iloc[n_train + n_val :]

    feat_cols = [c for c in lag_df.columns if c != "y"]
    models: list[ModelEvaluationRecord] = []

    # 1. Statistical Naive Lag-1 Baseline
    t0 = time.perf_counter()
    val_naive = _compute_forecast_metrics(val["y"].to_numpy(), val["lag_1"].to_numpy())
    models.append(
        ModelEvaluationRecord(
            model_name="Statistical Persistence Baseline (Lag-1)",
            task_type="forecasting",
            hyperparameters={"lag": 1},
            validation_metrics=val_naive,
            training_time_seconds=round(time.perf_counter() - t0, 4),
        )
    )

    # 2. Moving Average Baseline
    t0 = time.perf_counter()
    val_ma = _compute_forecast_metrics(val["y"].to_numpy(), val["roll_mean_3"].to_numpy())
    models.append(
        ModelEvaluationRecord(
            model_name="Moving Average Baseline (Window=3)",
            task_type="forecasting",
            hyperparameters={"window": 3},
            validation_metrics=val_ma,
            training_time_seconds=round(time.perf_counter() - t0, 4),
        )
    )

    # 3. Tree-Based Lagged Forecaster with TimeSeriesSplit CV
    t0 = time.perf_counter()
    rf = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=seed)
    tscv = TimeSeriesSplit(n_splits=min(3, max(2, len(train) // 5)))
    cv_rmses = []
    for tr_i, va_i in tscv.split(train[feat_cols]):
        rf.fit(train[feat_cols].iloc[tr_i], train["y"].iloc[tr_i])
        p = rf.predict(train[feat_cols].iloc[va_i])
        cv_rmses.append(float(root_mean_squared_error(train["y"].iloc[va_i], p)))
    rf.fit(train[feat_cols], train["y"])
    val_rf = _compute_forecast_metrics(val["y"].to_numpy(), rf.predict(val[feat_cols]))
    models.append(
        ModelEvaluationRecord(
            model_name="Tree-Based Lagged Forecaster (Random Forest)",
            task_type="forecasting",
            hyperparameters={"lags": [1, 2, 3, 4], "n_estimators": 100},
            cv_metrics={"ts_cv_rmse": round(float(np.mean(cv_rmses)), 4)},
            validation_metrics=val_rf,
            training_time_seconds=round(time.perf_counter() - t0, 4),
        )
    )

    models.sort(key=lambda m: m.validation_metrics["rmse"])
    best = models[0]
    best.is_selected = True

    if len(test) > 0:
        if "Persistence" in best.model_name:
            test_preds = test["lag_1"].to_numpy()
        elif "Moving Average" in best.model_name:
            test_preds = test["roll_mean_3"].to_numpy()
        else:
            rf.fit(pd.concat([train, val])[feat_cols], pd.concat([train, val])["y"])
            test_preds = rf.predict(test[feat_cols])
        best.test_metrics = _compute_forecast_metrics(test["y"].to_numpy(), test_preds)

    return PredictiveModelingResult(
        run_id=_run_id(),
        dataset_id=dataset_id,
        task_type="forecasting",
        target_column=target_col,
        feature_columns=feat_cols,
        selection_metric="rmse",
        split_strategy=f"Chronological 60/20/20 split ({freq} aggregation, TimeSeriesSplit CV)",
        train_size=int(len(train)),
        validation_size=int(len(val)),
        test_size=int(len(test)),
        models=models,
        best_model_name=best.model_name,
        final_test_metrics=best.test_metrics or best.validation_metrics,
        random_seed=seed,
        epistemic_level=EpistemicLevel.PREDICTIVE_RELATIONSHIP,
        interpretation=(
            f"Chronological forecast comparison selected '{best.model_name}' "
            f"(validation RMSE={best.validation_metrics['rmse']:.3f}, WAPE={best.validation_metrics['wape']:.3f})."
        ),
        limitations=["Forecasts assume stationarity of lag dynamics and do not anticipate exogenous regime shifts."],
    )
