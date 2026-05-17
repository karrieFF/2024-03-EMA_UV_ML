"""
Linear Mixed-Effects Model (LMM) for EMA wellbeing/mood/anxiety/focus.

Matches LLM.R's specification:
  - 12 behavior variables are decomposed into within-person (_wp) and
    between-person (_bp) components, exactly as in LLM.R.
  - Three model specs per outcome:
        wp_bp     : y ~ wp + bp + (1|id)            (matches LLM.R model_wp_bp)
        adjusted  : y ~ wp + bp + demographics      (matches LLM.R model_adjusted)
                       + day_index + (1|id)
        lag1_wp_bp:
                    y_t ~ behavior_t-1_wp + behavior_t-1_bp + (1|id)
        lag1_adjusted:
                    y_t ~ behavior_t-1_wp + behavior_t-1_bp
                          + demographics + day_index + (1|id)

Notes vs LLM.R:
  - `time` in the CSV is a date string (YYYY-MM-DD). LLM.R passes it to lmer
    as a character, which expands to one dummy per unique day. Here we use
    `day_index` = days since each participant's first observation — a single
    within-person linear trend coefficient. Set USE_DAY_INDEX=False to drop time.

Evaluation:
  - 5-fold GroupKFold by Study ID for honest predictive RMSE/MAE/R²
    (no participant appears in both train and test).
  - Inference fit (coefficients, summary, variance components) is on the
    full data — same as LLM.R.

Outputs (LLMonly_results.xlsx):
  summary               — mean ± SD of RMSE/MAE/R² per (outcome, model)
  per_fold              — raw fold-level metrics per (outcome, model)
  coefficients          — fixed-effect estimates/SE/z/p/CI per (outcome, model, term)
  standardized_coefficients
                        — fixed-effect estimates scaled as β * SD(x) / SD(y)
  variance_components   — σ²_b, σ², ICC, n_obs, n_groups per (outcome, model)
  fit_diagnostics       — convergence status and warnings for each fitted model
Also LLMonly_summaries.txt — full statsmodels summary() per (outcome, model).
"""

import os
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from statsmodels.regression.mixed_linear_model import MixedLM
from statsmodels.tools.sm_exceptions import ConvergenceWarning

DATA_PATH = "C:\\Others\\EIC-Code\\00-Python\\2024-03 EMA_UV_ML\\data\\sameday_after_imputation_regression.csv"
OUTPUT_XLSX = "C:\\Others\\EIC-Code\\00-Python\\2024-03 EMA_UV_ML\\results\\LLMonly_results.xlsx"
OUTPUT_TXT = "C:\\Others\\EIC-Code\\00-Python\\2024-03 EMA_UV_ML\\results\\LLMonly_summaries.txt"

CLUSTER_COL = "Study ID"
TIME_COL = "time"
USE_DAY_INDEX = True
LAG_DAYS = 1
N_SPLITS = 5

BEHAVIOR_VARS = [
    "exercise", "mealsquantity", "mealsquality", "water",
    "phonescreentime", "social", "gratitude",
    "liquor", "marijuana", "tobacco",
    "sleepquantity", "sleepquality",
]
DEMOGRAPHIC_COVARIATES = [
    "Age", "Gender", "Ethnicity", "Fam_Status (SES)", "WE Status",
]
OUTCOMES = ["wellbeing", "mood", "anxiety", "focus"]

WP_BP_PREDICTORS = (
    [f"{v}_wp" for v in BEHAVIOR_VARS] + [f"{v}_bp" for v in BEHAVIOR_VARS]
)
LAGGED_WP_BP_PREDICTORS = (
    [f"{v}_lag{LAG_DAYS}_wp" for v in BEHAVIOR_VARS]
    + [f"{v}_lag{LAG_DAYS}_bp" for v in BEHAVIOR_VARS]
)
ADJUSTED_EXTRA = DEMOGRAPHIC_COVARIATES + (["day_index"] if USE_DAY_INDEX else [])
MODEL_SPECS = {
    "wp_bp":         WP_BP_PREDICTORS,
    "adjusted":      WP_BP_PREDICTORS + ADJUSTED_EXTRA,
    "lag1_wp_bp":    LAGGED_WP_BP_PREDICTORS,
    "lag1_adjusted": LAGGED_WP_BP_PREDICTORS + ADJUSTED_EXTRA,
}


def add_wp_bp(df):
    """Within-person and between-person decomposition of behavior variables."""
    for v in BEHAVIOR_VARS:
        person_mean = df.groupby(CLUSTER_COL)[v].transform("mean")
        df[f"{v}_bp"] = person_mean
        df[f"{v}_wp"] = df[v] - person_mean
    return df


def add_day_index(df):
    """Numeric days since each participant's first observation."""
    t = pd.to_datetime(df[TIME_COL], errors="coerce")
    first_obs = df.groupby(CLUSTER_COL)[TIME_COL].transform(
        lambda s: pd.to_datetime(s, errors="coerce").min()
    )
    df["day_index"] = (t - first_obs).dt.days.astype(float)
    return df


def add_lagged_behaviors(df, lag=LAG_DAYS):
    """Add previous-day behavior predictors and decompose into _wp/_bp."""
    df[TIME_COL] = pd.to_datetime(df[TIME_COL], errors="coerce")
    df = df.sort_values([CLUSTER_COL, TIME_COL]).reset_index(drop=True)
    for v in BEHAVIOR_VARS:
        lag_col = f"{v}_lag{lag}"
        df[lag_col] = df.groupby(CLUSTER_COL)[v].shift(lag)
        person_mean = df.groupby(CLUSTER_COL)[lag_col].transform("mean")
        df[f"{lag_col}_bp"] = person_mean
        df[f"{lag_col}_wp"] = df[lag_col] - person_mean
    return df


def _metrics(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae":  float(mean_absolute_error(y_true, y_pred)),
        "r2":   float(r2_score(y_true, y_pred)),
    }


def fit_lmm(X_df, y, groups):
    X_const = sm.add_constant(X_df, has_constant="add")
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always", ConvergenceWarning)
        warnings.simplefilter("always", UserWarning)
        fit = MixedLM(endog=y, exog=X_const, groups=groups).fit(
            method="lbfgs", reml=True
        )
    warning_messages = [
        f"{w.category.__name__}: {w.message}" for w in caught_warnings
    ]
    return fit, warning_messages


def predict_lmm(fit, X_df):
    """Fixed-effects-only prediction (b_i = 0 for held-out participants)."""
    X_const = sm.add_constant(X_df, has_constant="add")
    return fit.predict(exog=X_const)


def cv_outcome_model(work, outcome, model_name, predictors):
    X_df = work[predictors]
    y = work[outcome].to_numpy()
    clusters = work[CLUSTER_COL].astype(str).reset_index(drop=True)
    gkf = GroupKFold(n_splits=N_SPLITS)
    rows = []
    diagnostics = []
    for fold, (tr, te) in enumerate(gkf.split(X_df, y, groups=clusters), start=1):
        fit, fit_warnings = fit_lmm(X_df.iloc[tr], y[tr], clusters.iloc[tr])
        y_pred = predict_lmm(fit, X_df.iloc[te])
        m = _metrics(y[te], y_pred)
        rows.append({"outcome": outcome, "model": model_name, "fold": fold, **m})
        diagnostics.append(fit_diagnostics_row(
            fit, fit_warnings, outcome, model_name, f"cv_fold_{fold}",
            n_obs=len(tr), n_groups=clusters.iloc[tr].nunique(),
        ))
        print(f"  [{outcome} / {model_name}] fold {fold}/{N_SPLITS} — "
              f"R²={m['r2']:.3f}  RMSE={m['rmse']:.3f}  MAE={m['mae']:.3f}")
    return rows, diagnostics


def inference_outcome_model(work, outcome, model_name, predictors):
    X_df = work[predictors]
    y = work[outcome].to_numpy()
    clusters = work[CLUSTER_COL].astype(str).reset_index(drop=True)

    fit, fit_warnings = fit_lmm(X_df, y, clusters)
    ci = fit.conf_int()

    is_fixed = ~fit.params.index.str.contains("Group", case=False)
    coef_df = pd.DataFrame({
        "outcome":   outcome,
        "model":     model_name,
        "term":      fit.params.index[is_fixed],
        "estimate":  fit.params.values[is_fixed],
        "std_error": fit.bse.values[is_fixed],
        "z":         fit.tvalues.values[is_fixed],
        "p_value":   fit.pvalues.values[is_fixed],
        "ci_low":    ci[0].values[is_fixed],
        "ci_high":   ci[1].values[is_fixed],
    })

    sigma2_b = float(fit.cov_re.iloc[0, 0]) if fit.cov_re is not None else np.nan
    sigma2_resid = float(fit.scale)
    icc = (sigma2_b / (sigma2_b + sigma2_resid)
           if (sigma2_b + sigma2_resid) > 0 else np.nan)
    var_df = pd.DataFrame([{
        "outcome": outcome,
        "model": model_name,
        "random_intercept_var": sigma2_b,
        "residual_var": sigma2_resid,
        "ICC": icc,
        "n_obs": int(len(y)),
        "n_groups": int(clusters.nunique()),
    }])
    diag_df = pd.DataFrame([fit_diagnostics_row(
        fit, fit_warnings, outcome, model_name, "full_inference",
        n_obs=len(y), n_groups=clusters.nunique(),
    )])
    return fit, coef_df, var_df, diag_df


def fit_diagnostics_row(fit, fit_warnings, outcome, model_name, fit_type,
                        n_obs, n_groups):
    """Summarize convergence status and warnings from one MixedLM fit."""
    return {
        "outcome": outcome,
        "model": model_name,
        "fit_type": fit_type,
        "converged": bool(getattr(fit, "converged", False)),
        "n_warnings": len(fit_warnings),
        "warnings": " | ".join(fit_warnings),
        "n_obs": int(n_obs),
        "n_groups": int(n_groups),
    }


def standardized_coefficients(coef_df, work, outcome, predictors):
    """Convert raw fixed effects to standardized coefficients.

    Standardized beta is beta_raw * SD(x) / SD(y), computed after derived
    predictors (_wp/_bp and lagged _wp/_bp) have been created. The intercept
    is omitted because it is not meaningful as a standardized effect size.
    """
    y_sd = work[outcome].std(ddof=0)
    rows = []
    for _, row in coef_df.iterrows():
        term = row["term"]
        if term == "const" or term not in predictors:
            continue

        x_sd = work[term].std(ddof=0)
        scale = x_sd / y_sd if y_sd > 0 and x_sd > 0 else np.nan
        rows.append({
            "outcome": row["outcome"],
            "model": row["model"],
            "term": term,
            "std_estimate": row["estimate"] * scale,
            "std_error": row["std_error"] * scale,
            "z": row["z"],
            "p_value": row["p_value"],
            "std_ci_low": row["ci_low"] * scale,
            "std_ci_high": row["ci_high"] * scale,
            "raw_estimate": row["estimate"],
            "predictor_sd": x_sd,
            "outcome_sd": y_sd,
        })
    return pd.DataFrame(rows)


def summarize(fold_df):
    return (fold_df.groupby(["outcome", "model"])
                   .agg(rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
                        mae_mean=("mae", "mean"),   mae_sd=("mae", "std"),
                        r2_mean=("r2", "mean"),     r2_sd=("r2", "std"))
                   .reset_index())


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Missing input data: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df)} rows, {df[CLUSTER_COL].nunique()} participants")

    df = add_wp_bp(df)
    if USE_DAY_INDEX:
        df = add_day_index(df)
    df = add_lagged_behaviors(df)

    all_folds, all_coefs, all_std_coefs, all_vars, all_diags = [], [], [], [], []
    summaries_text = []

    for outcome in OUTCOMES:
        for model_name, predictors in MODEL_SPECS.items():
            print(f"\n=== Outcome: {outcome} | Model: {model_name} ===")
            cols_needed = [CLUSTER_COL, outcome] + predictors
            work = df[cols_needed].dropna().reset_index(drop=True)

            fold_rows, diag_rows = cv_outcome_model(
                work, outcome, model_name, predictors
            )
            all_folds.extend(fold_rows)
            all_diags.extend(diag_rows)

            fit, coef_df, var_df, diag_df = inference_outcome_model(
                work, outcome, model_name, predictors
            )
            all_coefs.append(coef_df)
            all_std_coefs.append(
                standardized_coefficients(coef_df, work, outcome, predictors)
            )
            all_vars.append(var_df)
            all_diags.append(diag_df.iloc[0].to_dict())
            summaries_text.append(
                f"\n{'='*70}\nOutcome: {outcome} | Model: {model_name}"
                f"\n{'='*70}\n{fit.summary()}\n"
            )

    fold_df    = pd.DataFrame(all_folds)
    coef_df    = pd.concat(all_coefs, ignore_index=True)
    std_coef_df = pd.concat(all_std_coefs, ignore_index=True)
    var_df     = pd.concat(all_vars, ignore_index=True)
    diag_df    = pd.DataFrame(all_diags)
    summary_df = summarize(fold_df)

    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="summary",             index=False)
        fold_df.to_excel(writer,    sheet_name="per_fold",            index=False)
        coef_df.to_excel(writer,    sheet_name="coefficients",        index=False)
        std_coef_df.to_excel(writer, sheet_name="standardized_coefficients", index=False)
        var_df.to_excel(writer,     sheet_name="variance_components", index=False)
        diag_df.to_excel(writer,    sheet_name="fit_diagnostics",     index=False)

    with open(OUTPUT_TXT, "w") as f:
        f.write("\n".join(summaries_text))

    print(f"\nResults written to {OUTPUT_XLSX}")
    print(f"Full summaries written to {OUTPUT_TXT}")


if __name__ == "__main__":
    main()
