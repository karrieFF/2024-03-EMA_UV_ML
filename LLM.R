

install.packages("lmerTest")   # run once
install.packages("performance")   # run once
install.packages("writexl")   # run once

library(dplyr)
library(lmerTest)
library(performance)
library(writexl)

after_imputation = read.csv('/Users/karrie/Code/2024-03-EMA_UV_ML/data/sameday_after_imputation_regression.csv')

after_imputation <- after_imputation %>%
  rename(id = Study.ID)

colnames(after_imputation)

behavior_vars <- c(
  "exercise", "mealsquantity", "mealsquality", "water",
  "phonescreentime", "social", "gratitude", "liquor", "marijuana",
  "tobacco", "sleepquantity", "sleepquality"
)

data_ml <- after_imputation %>%
  group_by(id) %>%
  mutate(
    across(
      all_of(behavior_vars),
      list(
        bp = ~ mean(.x, na.rm = TRUE),
        wp = ~ .x - mean(.x, na.rm = TRUE)
      ),
      .names = "{.col}_{.fn}"
    )
  ) %>%
  ungroup()

#"wellbeing"        "mood"           "anxiety"          "focus"
outcomes <- c("wellbeing", "mood", "anxiety", "focus")

wp_terms <- paste0(behavior_vars, "_wp")
bp_terms <- paste0(behavior_vars, "_bp")
covariates <- c("Age", "Gender", "Ethnicity", "Fam_Status..SES.", "WE.Status", "time")

results_wp_bp    <- list()
results_adjusted <- list()
metrics_rows     <- list()
fixed_effect_rows <- list()

extract_fixed_effects <- function(model, outcome_name, model_name) {
  coefs <- as.data.frame(summary(model)$coefficients)
  coefs$term <- rownames(coefs)
  rownames(coefs) <- NULL
  data.frame(
    outcome   = outcome_name,
    model     = model_name,
    term      = coefs$term,
    estimate  = coefs[, "Estimate"],
    std_error = coefs[, "Std. Error"],
    df        = if ("df" %in% colnames(coefs)) coefs[, "df"] else NA_real_,
    t_value   = coefs[, "t value"],
    p_value   = if ("Pr(>|t|)" %in% colnames(coefs)) coefs[, "Pr(>|t|)"] else NA_real_,
    stringsAsFactors = FALSE
  )
}

for (outcome in outcomes) {
  cat("\n\n=====================================================\n")
  cat("Outcome:", outcome, "\n")
  cat("=====================================================\n")

  #run the model (no covariates)
  formula_wp_bp <- reformulate(
    termlabels = c(wp_terms, bp_terms, "(1 | id)"),
    response   = outcome
  )
  model_wp_bp <- lmer(formula_wp_bp, data = data_ml, REML = TRUE)

  cat("\n--- model_wp_bp (", outcome, ") ---\n", sep = "")
  print(summary(model_wp_bp))

  resid_wp_bp <- residuals(model_wp_bp)
  rmse <- sqrt(mean(resid_wp_bp^2, na.rm = TRUE))
  mae  <- mean(abs(resid_wp_bp), na.rm = TRUE)

  cat("RMSE:", rmse, "\n")
  cat("MAE :", mae, "\n")
  r2_wp_bp <- r2(model_wp_bp)
  print(r2_wp_bp)

  results_wp_bp[[outcome]] <- list(model = model_wp_bp, rmse = rmse, mae = mae)

  metrics_rows[[length(metrics_rows) + 1]] <- data.frame(
    outcome         = outcome,
    model           = "wp_bp",
    rmse            = rmse,
    mae             = mae,
    r2_marginal     = as.numeric(r2_wp_bp$R2_marginal),
    r2_conditional  = as.numeric(r2_wp_bp$R2_conditional),
    stringsAsFactors = FALSE
  )
  fixed_effect_rows[[length(fixed_effect_rows) + 1]] <-
    extract_fixed_effects(model_wp_bp, outcome, "wp_bp")

  #add covariates
  formula_adjusted <- reformulate(
    termlabels = c(wp_terms, bp_terms, covariates, "(1 | id)"),
    response   = outcome
  )
  model_adjusted <- lmer(formula_adjusted, data = data_ml, REML = TRUE)

  cat("\n--- model_adjusted (", outcome, ") ---\n", sep = "")
  print(summary(model_adjusted))

  resid_adjusted <- residuals(model_adjusted)
  rmse <- sqrt(mean(resid_adjusted^2, na.rm = TRUE))
  mae  <- mean(abs(resid_adjusted), na.rm = TRUE)

  cat("RMSE:", rmse, "\n")
  cat("MAE :", mae, "\n")
  r2_adjusted <- r2(model_adjusted)
  print(r2_adjusted)

  results_adjusted[[outcome]] <- list(model = model_adjusted, rmse = rmse, mae = mae)

  metrics_rows[[length(metrics_rows) + 1]] <- data.frame(
    outcome         = outcome,
    model           = "adjusted",
    rmse            = rmse,
    mae             = mae,
    r2_marginal     = as.numeric(r2_adjusted$R2_marginal),
    r2_conditional  = as.numeric(r2_adjusted$R2_conditional),
    stringsAsFactors = FALSE
  )
  fixed_effect_rows[[length(fixed_effect_rows) + 1]] <-
    extract_fixed_effects(model_adjusted, outcome, "adjusted")
}

metrics_df       <- do.call(rbind, metrics_rows)
fixed_effects_df <- do.call(rbind, fixed_effect_rows)

output_path <- "/Users/karrie/Code/2024-03-EMA_UV_ML/results/LLM_results.xlsx"
write_xlsx(
  list(metrics = metrics_df, fixed_effects = fixed_effects_df),
  path = output_path
)
cat("\nResults written to:", normalizePath(output_path), "\n")