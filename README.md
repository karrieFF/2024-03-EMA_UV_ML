# EMA UV Machine Learning Analysis

This repository contains preprocessing, regression, classification, mixed-effects modeling, and feature-importance analyses for EMA wellbeing outcomes. The main outcomes are:

- `wellbeing`
- `mood`
- `anxiety`
- `focus`

The core predictors are daily behavior variables such as exercise, meals, water intake, phone screen time, social behavior, gratitude, substance use, and sleep quantity/quality.

This repository tracks source code and documentation. Research data (`data/`),
notebooks (`notebooks/` and all `*.ipynb` files), and generated results (`results/`)
are kept locally and excluded from Git by `.gitignore`. They are not included in
new checkouts. Local Python environments, caches, and macOS metadata are also ignored.

These ignore rules apply to future commits; they do not remove files from earlier
commits or copies already pushed to GitHub.

## Repository Structure

```text
.
├── .gitignore                    # Excludes local research files and environment artifacts
├── comparison.py                 # Generic model comparison helpers
├── preprocessing.py              # Data type conversion, missingness, and imputation helpers
├── data_manipulation.py          # Data preparation utilities
├── fea_imp.py                    # Feature importance and SHAP helper functions
├── determine_topk.py             # Top-k feature selection/summary utilities
├── hypertuning.py                # Hyperparameter tuning experiments
├── main_regression_llm.py        # Same-day RF/MERF regression and SHAP analysis
├── main_regression_llmlag.py     # Lag-1 RF/MERF regression and SHAP analysis
├── main_regression_llmonly_standardize.py
│                                  # Linear mixed-effects models with standardized coefficients
├── main_regression_llmonly_no standardize.py
│                                  # Linear mixed-effects models without standardized coefficients
└── LLM.R                         # R implementation/reference for linear mixed models
```

## Local Data Files

Supply the required processed datasets locally in `data/` before running analyses.
The datasets are not distributed with this repository. Expected filenames include:

- `sameday_after_imputation_regression.csv`: main same-day regression dataset with `Study ID`, `time`, demographics, outcomes, and behavior variables.
- `sameday_after_imputation.csv`: same-day imputed dataset used by earlier comparison workflows.
- `previous1day_after_imputation.csv`: previous-day dataset with next-day outcome columns.
- `sameday_afimputation_afclassify_v2.csv`: same-day classification-ready dataset.
- `previous1day_afimputation_afclassify_v2.csv`: previous-day classification-ready dataset.

The main regression dataset includes these behavior predictors:

```text
exercise, mealsquantity, mealsquality, water, phonescreentime, social,
gratitude, liquor, marijuana, tobacco, sleepquantity, sleepquality
```

## Main Analyses

### 1. Same-Day RF and MERF Regression

Run:

```bash
python3 main_regression_llm.py
```

This fits:

- Random Forest regression
- Mixed-Effects Random Forest (MERF)

Predictors:

- 12 raw behavior variables
- `day_index`, defined as days since each participant's first observation

Validation:

- 5-fold `GroupKFold` by `Study ID`
- No participant appears in both train and test

Main output:

- `results/MERF_results_v3.xlsx`

### 2. Lag-1 RF and MERF Regression

Run:

```bash
python3 main_regression_llmlag.py
```

This mirrors the same-day RF/MERF workflow, but uses previous-day predictors:

```text
exercise_lag1, mealsquantity_lag1, ..., sleepquality_lag1, day_index
```

Main output:

- `results/MERF_lag1_results_v2.xlsx`

Note: the script is currently configured to run `focus` only:

```python
OUTCOMES = ["focus"]
```

Edit that list to run all outcomes.

### 3. Linear Mixed-Effects Models

Run:

```bash
python3 main_regression_llmonly_standardize.py
```

This fits linear mixed-effects models with participant-level random intercepts. It includes four model specifications per outcome:

- `wp_bp`: within-person and between-person behavior predictors
- `adjusted`: `wp_bp` plus demographics and `day_index`
- `lag1_wp_bp`: lag-1 within-person and between-person predictors
- `lag1_adjusted`: `lag1_wp_bp` plus demographics and `day_index`

Main outputs:

- `results/LLMonly_results_standard.xlsx`
- `results/LLMonly_summaries_standard.txt`

The non-standardized version is:

```bash
python3 "main_regression_llmonly_no standardize.py"
```

## Local Results

Analysis outputs are written to the local, ignored `results/` directory and are not
distributed with this repository. Common result files include:

- `results/model_comparison_sameday_regression.csv`: same-day regression benchmark results from earlier `train_test_split` workflows.
- `results/model_comparsion_previous1day_classification2.csv`: previous-day classification benchmark results.
- `results/wb_sameday_feature_importance.csv`: wellbeing same-day RF feature importance.
- `results/mood_rf_importance_sameday.csv`: mood same-day RF feature importance.
- `results/wellbeing_rf_sameday_shap_values.csv`: wellbeing SHAP values.
- `results/LLMonly_summaries.txt`: mixed-model summaries without standardized coefficients.
- `results/LLMonly_summaries_standard.txt`: mixed-model summaries with standardized coefficient output.

## Setup

Create the local input and output directories, then supply the required datasets
listed above in `data/`:

```bash
mkdir -p data results
```

Several scripts currently use absolute paths under
`/Users/karrie/Code/2024-03-EMA_UV_ML`. Before running them from another location,
update their input and output path settings to point to your local `data/` and
`results/` directories (including paths in `LLM.R` if using R).

Create and activate a Python environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the main Python dependencies:

```bash
pip install pandas numpy scikit-learn statsmodels openpyxl shap merf
```

For plotting or your own local notebooks, you may also want:

```bash
pip install jupyter matplotlib seaborn
```

The R reference script `LLM.R` requires an R environment with mixed-model packages such as `lme4` and supporting packages used in that script.

## Modeling Notes

The ML and LMM results should be interpreted carefully because some workflows use different validation designs and feature sets.

- `comparison.py` uses ordinary `train_test_split`, so rows from the same participant can appear in both train and test.
- `main_regression_llm.py`, `main_regression_llmlag.py`, and the LMM scripts use participant-level `GroupKFold`, which is stricter because test participants are completely unseen during training.
- MERF includes a participant random intercept during training, but under `GroupKFold`, test participants are new clusters. The random intercept is therefore not available for held-out participants, so predictions rely mainly on the fixed-effect Random Forest component.
- The LMM lagged models use explicit within-person and between-person decomposition (`*_wp`, `*_bp`), while the RF/MERF lagged model currently uses raw lagged behavior values. This means direct performance comparisons are not fully apples-to-apples unless the predictor sets are aligned.

## Recommended Comparison Practice

For a fair model comparison:

1. Use the same input rows.
2. Use the same train/test split strategy.
3. Use the same outcome definition.
4. Use the same predictor set.
5. Report both mean and standard deviation across folds for RMSE, MAE, and R2.

For repeated-measures EMA data, participant-level `GroupKFold` is preferred when the goal is generalization to new participants. Row-level splits are more appropriate only when the goal is predicting unseen days for participants who already appear in the training data.

