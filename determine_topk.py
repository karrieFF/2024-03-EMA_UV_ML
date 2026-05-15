"""
Analysis 2 — Top-K SHAP feature-selection sweep.

Procedure:
  1. Fit RF and MERF on the FULL dataset (all 13 predictors) per outcome.
  2. Compute SHAP on that fitted model and rank predictors by mean |SHAP|.
  3. For each K = 1..N_PREDICTORS, refit the model under the SAME
     GroupKFold splits using only the top-K predictors. Record per-fold
     RMSE / MAE / R².
  4. Identify the smallest K whose mean R² is within TOPK_TOL of the peak —
     the "elbow" where adding more features no longer meaningfully helps.

Reuses constants and fit helpers from main_regression_llm.py so the two
analyses stay consistent.

Output: results/topk_results.xlsx
  - topk_rankings: per (outcome, model) predictors sorted by SHAP
  - topk_summary:  per (outcome, model, K) mean ± SD of RMSE / MAE / R²
  - topk_per_fold: per (outcome, model, K, fold) raw metrics
  - topk_elbow:    per (outcome, model) the chosen K*
Plus one PNG per outcome in results/ showing RMSE / MAE / R² vs K with the
elbow marked.
"""

import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from merf import MERF
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold

from main_regression_llm import (
    CLUSTER_COL, DATA_PATH, MERF_MAX_ITER, N_SPLITS, OUTCOMES, PREDICTORS,
    RANDOM_STATE, RF_N_ESTIMATORS,
    add_time_features, fit_eval_merf, fit_eval_rf, shap_stats,
)

TOPK_TOL = 0.01
OUTPUT_XLSX = "/Users/karrie/Code/2024-03-EMA_UV_ML/results/topk_results.xlsx"
PLOT_DIR = "/Users/karrie/Code/2024-03-EMA_UV_ML/results"


def fit_full_models(X, y, Z, clusters):
    rf = RandomForestRegressor(
        n_estimators=RF_N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1
    )
    rf.fit(X, y)
    merf = MERF(
        fixed_effects_model=RandomForestRegressor(
            n_estimators=RF_N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1
        ),
        max_iterations=MERF_MAX_ITER,
    )
    merf.fit(X, Z, clusters, y)
    return rf, merf


def rank_by_shap(rf, merf, X):
    rf_abs, *_ = shap_stats(rf, X)
    merf_abs, *_ = shap_stats(merf.trained_fe_model, X)
    rf_rank = [PREDICTORS[i] for i in np.argsort(rf_abs)[::-1]]
    merf_rank = [PREDICTORS[i] for i in np.argsort(merf_abs)[::-1]]
    return rf_rank, merf_rank


def topk_curve(work, outcome, rankings, ks=None):
    """For each (model, K) refit under the SAME GroupKFold splits."""
    y = work[outcome].to_numpy()
    clusters = work[CLUSTER_COL].astype(str)
    Z = np.ones((len(work), 1))
    if ks is None:
        ks = list(range(1, len(PREDICTORS) + 1))

    splits = list(GroupKFold(n_splits=N_SPLITS).split(work, y, groups=clusters))

    rows = []
    for model_name, ranking in rankings.items():
        for K in ks:
            top = ranking[:K]
            X_k = work[top].to_numpy()
            for fold, (tr, te) in enumerate(splits, start=1):
                clusters_tr = clusters.iloc[tr].reset_index(drop=True)
                clusters_te = clusters.iloc[te].reset_index(drop=True)
                if model_name == "MERF":
                    metrics, _ = fit_eval_merf(
                        X_k[tr], y[tr], Z[tr], clusters_tr,
                        X_k[te], y[te], Z[te], clusters_te,
                    )
                else:
                    metrics, _ = fit_eval_rf(X_k[tr], y[tr], X_k[te], y[te])
                rows.append({
                    "outcome": outcome, "model": model_name,
                    "K": K, "fold": fold,
                    "features": ",".join(top),
                    **metrics,
                })
            print(f"  [{outcome}] {model_name} K={K}/{len(PREDICTORS)} done")
    return rows


def summarize_and_elbow(topk_df, tol=TOPK_TOL):
    agg = (topk_df.groupby(["outcome", "model", "K"])
                   .agg(rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
                        mae_mean=("mae", "mean"),  mae_sd=("mae", "std"),
                        r2_mean=("r2", "mean"),    r2_sd=("r2", "std"))
                   .reset_index()
                   .sort_values(["outcome", "model", "K"]))
    elbow_rows = []
    for (outcome, model), grp in agg.groupby(["outcome", "model"]):
        peak = grp["r2_mean"].max()
        within = grp[grp["r2_mean"] >= peak - tol]
        k_star = int(within["K"].min())
        elbow_rows.append({
            "outcome": outcome, "model": model,
            "peak_r2_mean": float(peak),
            "elbow_K": k_star,
            "r2_at_elbow": float(grp.loc[grp["K"] == k_star, "r2_mean"].iloc[0]),
            "tol": tol,
        })
    return agg, pd.DataFrame(elbow_rows)


def plot_topk(agg, elbow_df, out_dir=PLOT_DIR):
    metrics = [("rmse_mean", "rmse_sd", "RMSE"),
               ("mae_mean",  "mae_sd",  "MAE"),
               ("r2_mean",   "r2_sd",   "R^2")]
    for outcome, grp in agg.groupby("outcome"):
        fig, axes = plt.subplots(1, 3, figsize=(13, 4))
        for ax, (mean_col, sd_col, label) in zip(axes, metrics):
            for model_name, sub in grp.groupby("model"):
                ax.errorbar(sub["K"], sub[mean_col], yerr=sub[sd_col],
                            marker="o", capsize=3, label=model_name)
                k_star = int(elbow_df.query(
                    "outcome == @outcome and model == @model_name"
                )["elbow_K"].iloc[0])
                ax.axvline(k_star, linestyle="--", alpha=0.4)
            ax.set_xlabel("Top-K features")
            ax.set_ylabel(label)
            ax.set_xticks(range(1, len(PREDICTORS) + 1))
            ax.grid(True, alpha=0.3)
            ax.legend()
        fig.suptitle(f"Top-K SHAP feature sweep - {outcome}")
        fig.tight_layout()
        png = os.path.join(out_dir, f"topk_curves_{outcome}.png")
        fig.savefig(png, dpi=150)
        plt.close(fig)
        print(f"  wrote {png}")


def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(DATA_PATH)
    df = pd.read_csv(DATA_PATH)
    df = add_time_features(df)
    print(f"Loaded {len(df)} rows, {df[CLUSTER_COL].nunique()} participants")

    ranking_rows = []
    all_topk = []
    for outcome in OUTCOMES:
        print(f"\n=== Outcome: {outcome} ===")
        work = df[[CLUSTER_COL, outcome] + PREDICTORS].dropna().reset_index(drop=True)
        X = work[PREDICTORS].to_numpy()
        y = work[outcome].to_numpy()
        clusters = work[CLUSTER_COL].astype(str)
        Z = np.ones((len(work), 1))

        print(f"  fitting full RF + MERF on {len(work)} rows for ranking ...")
        rf_full, merf_full = fit_full_models(X, y, Z, clusters)
        rf_rank, merf_rank = rank_by_shap(rf_full, merf_full, X)
        for r, feat in enumerate(rf_rank,   start=1):
            ranking_rows.append({"outcome": outcome, "model": "RF",   "rank": r, "feature": feat})
        for r, feat in enumerate(merf_rank, start=1):
            ranking_rows.append({"outcome": outcome, "model": "MERF", "rank": r, "feature": feat})

        rankings = {"RF": rf_rank, "MERF": merf_rank}
        all_topk.extend(topk_curve(work, outcome, rankings))

    topk_df = pd.DataFrame(all_topk)
    summary_df, elbow_df = summarize_and_elbow(topk_df)
    rankings_df = pd.DataFrame(ranking_rows)

    with pd.ExcelWriter(OUTPUT_XLSX, engine="openpyxl") as w:
        rankings_df.to_excel(w, sheet_name="topk_rankings", index=False)
        summary_df.to_excel(w,  sheet_name="topk_summary",  index=False)
        topk_df.to_excel(w,     sheet_name="topk_per_fold", index=False)
        elbow_df.to_excel(w,    sheet_name="topk_elbow",    index=False)
    print(f"\nWrote {OUTPUT_XLSX}")

    plot_topk(summary_df, elbow_df)

    print("\nElbow K per (outcome, model):")
    for _, r in elbow_df.iterrows():
        print(f"  {r['outcome']:>10s}  {r['model']:>4s}  "
              f"K* = {r['elbow_K']:>2d}  "
              f"(r2_at_elbow={r['r2_at_elbow']:.3f}, "
              f"peak={r['peak_r2_mean']:.3f}, tol={r['tol']})")


if __name__ == "__main__":
    main()
