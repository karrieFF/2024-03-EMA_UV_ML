library(dplyr)

after_imputation = read.csv('C:\\Others\\EIC-Code\\00-Python\\2024-03 EMA_UV_ML\\sameday_after_imputation_regression.csv')

behavior_vars <- c(
  "focus", "exercise", "mealsquantity", "mealsquality", "water",
  "phonescreentime", "social", "gratitude", "liquor", "marijuana",
  "tobacco", "sleepquantity", "sleepquality"
)

data_ml <- data %>%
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


#run the model
model_wp_bp <- lmer(
  mentalhealth ~ 
    focus_wp + exercise_wp + mealsquantity_wp + mealsquality_wp +
    water_wp + phonescreentime_wp + social_wp + gratitude_wp +
    liquor_wp + marijuana_wp + tobacco_wp + sleepquantity_wp + sleepquality_wp +
    
    focus_bp + exercise_bp + mealsquantity_bp + mealsquality_bp +
    water_bp + phonescreentime_bp + social_bp + gratitude_bp +
    liquor_bp + marijuana_bp + tobacco_bp + sleepquantity_bp + sleepquality_bp +
    
    (1 | id),
  data = data_ml,
  REML = TRUE
)

summary(model_wp_bp)


#add time as covariates
model_adjusted <- lmer(
  mentalhealth ~ 
    day +
    focus_wp + exercise_wp + mealsquantity_wp + mealsquality_wp +
    water_wp + phonescreentime_wp + social_wp + gratitude_wp +
    liquor_wp + marijuana_wp + tobacco_wp + sleepquantity_wp + sleepquality_wp +
    
    focus_bp + exercise_bp + mealsquantity_bp + mealsquality_bp +
    water_bp + phonescreentime_bp + social_bp + gratitude_bp +
    liquor_bp + marijuana_bp + tobacco_bp + sleepquantity_bp + sleepquality_bp +
    
    age + gender +
    (1 | id),
  data = data_ml,
  REML = TRUE
)

summary(model_adjusted)