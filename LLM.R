library(dplyr)
install.packages("lmerTest")   # run once
install.packages("performance")   # run once
library(lmerTest)
library(performance)

after_imputation = read.csv('C:\\Others\\EIC-Code\\00-Python\\2024-03 EMA_UV_ML\\sameday_after_imputation_regression.csv')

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
#run the model
model_wp_bp <- lmer(
  wellbeing ~ 
    exercise_wp + mealsquantity_wp + mealsquality_wp +
    water_wp + phonescreentime_wp + social_wp + gratitude_wp +
    liquor_wp + marijuana_wp + tobacco_wp + sleepquantity_wp + sleepquality_wp +
    
    exercise_bp + mealsquantity_bp + mealsquality_bp +
    water_bp + phonescreentime_bp + social_bp + gratitude_bp +
    liquor_bp + marijuana_bp + tobacco_bp + sleepquantity_bp + sleepquality_bp +
    
    (1 | id),
  data = data_ml,
  REML = TRUE
)

summary(model_wp_bp)

#calculate Rmse AND M
pred <- predict(model_wp_bp) # Predicted values from the multilevel model
obs <- after_imputation$wellbeing # Observed values

# RMSE
rmse <- sqrt(mean((obs - pred)^2, na.rm = TRUE))
# MAE
mae <- mean(abs(obs - pred), na.rm = TRUE)

rmse
mae
r2(model_wp_bp)


#"Age"  "Gender"  "Ethnicity"  "Fam_Status..SES." "WE.Status" 
#add covariates
model_adjusted <- lmer(
  wellbeing ~ 

    exercise_wp + mealsquantity_wp + mealsquality_wp +
    water_wp + phonescreentime_wp + social_wp + gratitude_wp +
    liquor_wp + marijuana_wp + tobacco_wp + sleepquantity_wp + sleepquality_wp +
    
    exercise_bp + mealsquantity_bp + mealsquality_bp +
    water_bp + phonescreentime_bp + social_bp + gratitude_bp +
    liquor_bp + marijuana_bp + tobacco_bp + sleepquantity_bp + sleepquality_bp +
    
    Age + Gender + Ethnicity + Fam_Status..SES. + WE.Status + time +
    (1 | id),
  data = data_ml,
  REML = TRUE
)

summary(model_adjusted)
pred <- predict(model_adjusted) # Predicted values from the multilevel model
obs <- after_imputation$wellbeing # Observed values

# RMSE
rmse <- sqrt(mean((obs - pred)^2, na.rm = TRUE))
# MAE
mae <- mean(abs(obs - pred), na.rm = TRUE)

rmse
mae
r2(model_adjusted)