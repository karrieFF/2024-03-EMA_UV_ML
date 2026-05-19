"""
Lagged predictor-importance model.

Mixed-Effects Random Forest (MERF) for EMA wellbeing/mood/anxiety/focus.

This script mirrors main_regression_llm.py, but uses lag-1 behavior
predictors:

  - behavior_lag1: previous-day behavior within the same participant
  - day_index: days since each participant's first observation

Because this is the ML/SHAP analysis, predictors remain on the original
behavior scales rather than being decomposed into _wp/_bp components. The
separate LMM analysis handles explicit within-/between-person estimands.

MERF model:
    y_it = f_RF(X_i,t-1, day_index_it) + b_i + e_it
where b_i is a participant-level random intercept.

Validation:
    5-fold GroupKFold by Study ID (no participant in both train and test).
    For held-out participants, b_i = 0, so predictions use fixed effects only.

Requires:
    pip install merf scikit-learn pandas numpy openpyxl shap
"""

import os
import numpy as np
import pandas as pd
import shap
from merf import MERF
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold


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
OUTPUT_PATH = "/Users/karrie/Code/2024-03-EMA_UV_ML/results/MERF_lag1_results_v2.xlsx"

CLUSTER_COL = "Study ID"
TIME_COL = "time"
LAG_DAYS = 1
TIME_FEATURES = ["day_index"]
N_SPLITS = 5
RF_N_ESTIMATORS = 100 # Reduced from 300 for SHAP speedup.
MERF_MAX_ITER = 10 # Reduced from 20 for speedup
RANDOM_STATE = 42

BEHAVIOR_VARS = [
    "exercise", "mealsquantity", "mealsquality", "water",
    "phonescreentime", "social", "gratitude",
    "liquor", "marijuana", "tobacco",
    "sleepquantity", "sleepquality",
]
OUTCOMES = ["focus"] #"wellbeing", "mood", "anxiety", 
TEST_OUTCOME = None  # Set to an outcome name, e.g. "wellbeing", for quick testing.

LAGGED_BEHAVIOR_VARS = [f"{v}_lag{LAG_DAYS}" for v in BEHAVIOR_VARS]
PREDICTORS = LAGGED_BEHAVIOR_VARS + TIME_FEATURES


def add_time_features(df):
    """Add day_index: days since each participant's first observation."""
    out = df.copy()
    out[TIME_COL] = pd.to_datetime(out[TIME_COL], errors="coerce")
    out["day_index"] = (
        out[TIME_COL]
        - out.groupby(CLUSTER_COL)[TIME_COL].transform("min")
    ).dt.days.astype(float)
    return out


def add_lagged_behaviors(df, lag=LAG_DAYS):
    """Add previous-day behavior predictors within each participant."""
    out = df.copy()
    out[TIME_COL] = pd.to_datetime(out[TIME_COL], errors="coerce")
    out = out.sort_values([CLUSTER_COL, TIME_COL]).reset_index(drop=True)

    for v in BEHAVIOR_VARS:
        out[f"{v}_lag{lag}"] = out.groupby(CLUSTER_COL)[v].shift(lag)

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
    """GroupKFold CV for one outcome. Returns fold rows + final importances."""
    work = df[[CLUSTER_COL, outcome] + PREDICTORS].dropna().reset_index(drop=True)
    X = work[PREDICTORS].to_numpy()
    y = work[outcome].to_numpy()
    clusters = work[CLUSTER_COL].astype(str)
    Z = np.ones((len(work), 1))

    gkf = GroupKFold(n_splits=N_SPLITS)
    fold_rows = []

    for fold, (tr, te) in enumerate(gkf.split(X, y, groups=clusters), start=1):
        X_train, X_test = X[tr], X[te]
        clusters_tr = clusters.iloc[tr].reset_index(drop=True)
        clusters_te = clusters.iloc[te].reset_index(drop=True)

        merf_m, _ = fit_eval_merf(
            X_train, y[tr], Z[tr], clusters_tr,
            X_test,  y[te], Z[te], clusters_te,
        )
        rf_m, _ = fit_eval_rf(X_train, y[tr], X_test, y[te])

        fold_rows.append({"outcome": outcome, "fold": fold, "model": "MERF", **merf_m})
        fold_rows.append({"outcome": outcome, "fold": fold, "model": "RF",   **rf_m})

        print(f"  [{outcome}] fold {fold}/{N_SPLITS} - "
              f"MERF R2={merf_m['r2']:.3f}, RF R2={rf_m['r2']:.3f}")

    print(f"  [{outcome}] fitting final RF for SHAP on {len(work)} rows ...")
    final_rf = fit_final_rf(X, y)
    rf_importances, rf_signed, rf_corr = shap_stats(final_rf, X)

    print(f"  [{outcome}] fitting final MERF for SHAP on {len(work)} rows ...")
    final_merf = fit_final_merf(X, y, Z, clusters.reset_index(drop=True))
    merf_importances, merf_signed, merf_corr = shap_stats(final_merf.trained_fe_model, X)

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
    df = add_lagged_behaviors(df)

    outcomes_to_run = [TEST_OUTCOME] if TEST_OUTCOME else OUTCOMES
    print(f"Running outcomes: {', '.join(outcomes_to_run)}")

    all_folds = []
    all_importances = []
    for outcome in outcomes_to_run:
        print(f"\n=== Outcome: {outcome} ===")
        fold_rows, imp_rows = run_outcome(df, outcome)
        all_folds.extend(fold_rows)
        all_importances.extend(imp_rows)

    fold_df = pd.DataFrame(all_folds)
    importance_df = pd.DataFrame(all_importances)
    summary_df = summarize(fold_df)

    print(summary_df)

    with pd.ExcelWriter(OUTPUT_PATH, engine="openpyxl") as writer:
        summary_df.to_excel(writer,         sheet_name="summary",     index=False)
        fold_df.to_excel(writer,            sheet_name="per_fold",    index=False)
        importance_df.to_excel(writer,      sheet_name="importances", index=False)

    print(f"\nResults written to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
