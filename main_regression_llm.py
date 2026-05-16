"""
Analysis 1 — Main predictor-importance model.

Mixed-Effects Random Forest (MERF) for EMA wellbeing/mood/anxiety/focus.

Predictor set: the 12 RAW behavior variables (no _wp / _bp decomposition)
plus one time covariate for the repeated-day design:

  - day_index: days since each participant's first observation. Captures
    within-person trend (e.g. mood drift across the study window).

Rationale for dropping _wp/_bp here: MERF's random intercept b_i already
absorbs stable participant-level differences, and we want SHAP importance
attributed to the original behavior scales so the results are directly
interpretable (e.g. "more sleep → higher mood") rather than split across
two derived columns per behavior. The _wp/_bp decomposition is reserved
for the separate LMM analysis where between/within contrasts are the
explicit estimands.

Demographics (Age, Gender, Ethnicity, SES, WE Status) are excluded:
stable participant-level differences are absorbed by b_i, and the RF
baseline is kept on the same feature set for a clean apples-to-apples
comparison. Demographics remain in the LMM adjusted model
(main_regression_llmonly.py) as a sensitivity check.

MERF model:
    y_it = f_RF(X_it) + b_i + e_it
where b_i is a participant-level random intercept (Z = column of 1s).

Validation:
    5-fold GroupKFold by Study ID (no participant in both train and test).
    For held-out participants, b_i = 0 — predictions use fixed effects only.

    Caveat: because every test participant is "new" under GroupKFold, MERF
    cannot estimate a participant-specific random intercept for them. Test
    predictions therefore rely on the fixed-effect RF component alone, and
    MERF should not be expected to outperform the plain RF baseline by
    much under this split. The comparison is intentional: it isolates how
    much of the predictive signal generalizes to unseen participants,
    rather than how well the random intercept memorizes the training ones.
    If within-person prediction (filling in unseen days for known
    participants) is the question instead, switch to row-level KFold —
    that is the regime where the random intercept actually contributes.

Default mode compares plain Random Forest vs Mixed-Effects Random Forest
and computes SHAP importance for both final models. Set RUN_SHAP=False
for a faster performance-only run.

Requires:
    pip install merf scikit-learn statsmodels pandas numpy openpyxl shap
"""

import os
import warnings
import numpy as np
import pandas as pd
import shap
import statsmodels.api as sm
from merf import MERF
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.tools.sm_exceptions import ConvergenceWarning


def shap_stats(tree_model, X):
    """
    Return:
    - mean absolute SHAP: predictor importance
    - mean signed SHAP: average contribution
    - SHAP-feature correlation: direction of association
    """
    explainer = shap.TreeExplainer(tree_model)
    values = explainer.shap_values(X, check_additivity=False)

    mean_abs = np.abs(values).mean(axis=0)
    mean_signed = values.mean(axis=0)

    corrs = []
    for j in range(X.shape[1]):
        if np.std(X[:, j]) > 0 and np.std(values[:, j]) > 0:
            corrs.append(np.corrcoef(X[:, j], values[:, j])[0, 1])
        else:
            corrs.append(np.nan)

    return mean_abs, mean_signed, np.array(corrs)

DATA_PATH = "/Users/karrie/Code/2024-03-EMA_UV_ML/data/sameday_after_imputation_regression.csv"
OUTPUT_PATH = "/Users/karrie/Code/2024-03-EMA_UV_ML/results/MERF_results_v3.xlsx"

CLUSTER_COL = "Study ID"
TIME_COL = "time"
TIME_FEATURES = ["day_index"]
N_SPLITS = 5
RF_N_ESTIMATORS = 100  # Reduced from 300 for SHAP speedup.
MERF_MAX_ITER = 10 # Reduced from 5 for speedup
RANDOM_STATE = 42
RUN_RF = True
RUN_REML = False
RUN_MERF = True
RUN_SHAP = True

BEHAVIOR_VARS = [
    "exercise", "mealsquantity", "mealsquality", "water",
    "phonescreentime", "social", "gratitude",
    "liquor", "marijuana", "tobacco",
    "sleepquantity", "sleepquality",
]
OUTCOMES = ["wellbeing", "mood", "anxiety", "focus"]

PREDICTORS = BEHAVIOR_VARS + TIME_FEATURES


def add_time_features(df):
    """Add `day_index` (days since participant's first obs).
    Assumes TIME_COL is parseable as a date."""
    out = df.copy()
    t = pd.to_datetime(out[TIME_COL], errors="coerce")
    out["day_index"] = (
        t - out.groupby(CLUSTER_COL)[TIME_COL].transform(
            lambda s: pd.to_datetime(s, errors="coerce").min()
        )
    ).dt.days.astype(float)
    return out


def _metrics(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae":  float(mean_absolute_error(y_true, y_pred)),
        "r2":   float(r2_score(y_true, y_pred)),
    }


def fit_eval_merf(X_train, y_train, Z_train, clusters_train,
                  X_test,  y_test,  Z_test,  clusters_test):
    """Fit MERF on train fold, predict on test fold. b_i = 0 for new clusters."""
    merf = MERF(
        fixed_effects_model=RandomForestRegressor(
            n_estimators=RF_N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1
        ),
        max_iterations=MERF_MAX_ITER,
    )
    merf.fit(X_train, Z_train, clusters_train, y_train)
    y_pred = merf.predict(X_test, Z_test, clusters_test)
    return _metrics(y_test, y_pred), merf


def fit_eval_rf(X_train, y_train, X_test, y_test):
    """Plain RF baseline (no random effects), same split + features."""
    rf = RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    return _metrics(y_test, y_pred), rf


def fit_eval_reml(X_train, y_train, groups_train, X_test, y_test):
    """REML linear mixed model with random participant intercept."""
    X_train_const = sm.add_constant(X_train, has_constant="add")
    X_test_const = sm.add_constant(X_test, has_constant="add")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        fit = MixedLM(
            endog=y_train,
            exog=X_train_const,
            groups=groups_train,
        ).fit(method="lbfgs", reml=True)

    y_pred = fit.predict(exog=X_test_const)
    return _metrics(y_test, y_pred), fit


def fit_final_merf(X, y, Z, clusters):
    """Fit the final MERF model on all available rows for SHAP."""
    merf = MERF(
        fixed_effects_model=RandomForestRegressor(
            n_estimators=RF_N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1
        ),
        max_iterations=MERF_MAX_ITER,
    )
    merf.fit(X, Z, clusters, y)
    return merf


def fit_final_rf(X, y):
    """Fit the final plain RF model on all available rows for SHAP."""
    rf = RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1
    )
    rf.fit(X, y)
    return rf


def run_outcome(df, outcome):
    """GroupKFold CV for one outcome. Returns fold rows + optional importances.

    Uses raw behavior variables + precomputed time features as predictors;
    no _wp/_bp decomposition; the ML model focuses on raw behavioral
    predictors for cold-start prediction in unseen participants. MERF
    includes participant-level random intercepts during training, but
    these are not available for held-out participants under GroupKFold.

    SHAP is computed on final models fit to all rows for this outcome.
    For MERF, SHAP explains the fitted fixed-effects random forest.
    """
    work = df[[CLUSTER_COL, outcome] + PREDICTORS].dropna().reset_index(drop=True)
    X_df = work[PREDICTORS]
    X = X_df.to_numpy()
    y = work[outcome].to_numpy()
    clusters = work[CLUSTER_COL].astype(str)
    Z = np.ones((len(work), 1))

    gkf = GroupKFold(n_splits=N_SPLITS)
    fold_rows = []

    for fold, (tr, te) in enumerate(gkf.split(X, y, groups=clusters), start=1):
        X_train, X_test = X[tr], X[te]
        X_train_df, X_test_df = X_df.iloc[tr], X_df.iloc[te]
        clusters_tr = clusters.iloc[tr].reset_index(drop=True)
        clusters_te = clusters.iloc[te].reset_index(drop=True)

        metric_parts = []

        if RUN_RF:
            rf_m, _ = fit_eval_rf(X_train, y[tr], X_test, y[te])
            fold_rows.append({"outcome": outcome, "fold": fold, "model": "RF", **rf_m})
            metric_parts.append(f"RF R²={rf_m['r2']:.3f}")

        if RUN_REML:
            reml_m, _ = fit_eval_reml(
                X_train_df, y[tr], clusters_tr,
                X_test_df, y[te],
            )
            fold_rows.append({"outcome": outcome, "fold": fold, "model": "REML", **reml_m})
            metric_parts.append(f"REML R²={reml_m['r2']:.3f}")

        if RUN_MERF:
            merf_m, _ = fit_eval_merf(
                X_train, y[tr], Z[tr], clusters_tr,
                X_test,  y[te], Z[te], clusters_te,
            )
            fold_rows.append({"outcome": outcome, "fold": fold, "model": "MERF", **merf_m})
            metric_parts.append(f"MERF R²={merf_m['r2']:.3f}")

        print(f"  [{outcome}] fold {fold}/{N_SPLITS} - " + ", ".join(metric_parts))

    if not RUN_SHAP:
        return fold_rows, []

    rf_importances = rf_signed = rf_corr = [np.nan] * len(PREDICTORS)
    merf_importances = merf_signed = merf_corr = [np.nan] * len(PREDICTORS)

    if RUN_RF:
        print(f"  [{outcome}] fitting final RF for SHAP on {len(work)} rows ...")
        final_rf = fit_final_rf(X, y)
        rf_importances, rf_signed, rf_corr = shap_stats(final_rf, X)

    if RUN_MERF:
        print(f"  [{outcome}] fitting final MERF for SHAP on {len(work)} rows ...")
        final_merf = fit_final_merf(X, y, Z, clusters.reset_index(drop=True))
        merf_importances, merf_signed, merf_corr = shap_stats(
            final_merf.trained_fe_model, X
        )

    importance_rows = [
        {"outcome": outcome, "feature": feat,
         "rf_shap_importance":   float(ri), "rf_shap_signed":   float(rs),
         "rf_shap_corr":         float(rc),
         "merf_shap_importance": float(mi), "merf_shap_signed": float(ms),
         "merf_shap_corr":       float(mc)}
        for feat, ri, rs, rc, mi, ms, mc in zip(
            PREDICTORS,
            rf_importances, rf_signed, rf_corr,
            merf_importances, merf_signed, merf_corr,
        )
    ]
    return fold_rows, importance_rows


def summarize(fold_df):
    return (fold_df.groupby(["outcome", "model"])
                   .agg(rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
                        mae_mean=("mae", "mean"),  mae_sd=("mae", "std"),
                        r2_mean=("r2", "mean"),    r2_sd=("r2", "std"))
                   .reset_index())


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Missing input data: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} rows, {df[CLUSTER_COL].nunique()} participants")
    df = add_time_features(df)

    all_folds = []
    all_importances = []
    for outcome in OUTCOMES:
        print(f"\n=== Outcome: {outcome} ===")
        fold_rows, imp_rows = run_outcome(df, outcome)
        all_folds.extend(fold_rows)
        all_importances.extend(imp_rows)

    fold_df = pd.DataFrame(all_folds)
    importance_df = pd.DataFrame(all_importances)
    summary_df = summarize(fold_df)

    with pd.ExcelWriter(OUTPUT_PATH, engine="openpyxl") as writer:
        summary_df.to_excel(writer,         sheet_name="summary",          index=False)
        fold_df.to_excel(writer,            sheet_name="per_fold",         index=False)
        if not importance_df.empty:
            importance_df.to_excel(writer,  sheet_name="importances",      index=False)

    print(f"\nResults written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
