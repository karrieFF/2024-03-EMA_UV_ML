
from sklearn.model_selection import GridSearchCV
#'memory', 'steps', 'verbose'

#model = RandomForestClassifier(random_state=42) #the most high performance model
# gridsearch tuning
X = after_imputation[predictor]
y = after_imputation['wellbeing_next_day'] #['wellbeing_next_day', 'mood_next_day', 'anxiety_next_day', 'focus_next_day']
X_train, X_test, y_train, y_test = train_test_split(X, y)

#pipe = make_pipeline(StandardScaler(), model)
pipe = Pipeline([
    ('scalar',StandardScaler()),
    ('model', RandomForestClassifier(random_state=42))
])

param_grid  = {'model__n_estimators': [100, 200, 300],
              'model__criterion': ['gini', 'entropy'],#, #['memory', 'steps', 'verbose']
              'model__max_depth': [None, 10, 20, 30],
              'model__min_samples_split': [2, 5, 10],
              'model__min_samples_leaf': [1,2,4],
              'model__max_features':('auto', 'sqrt', 'log2')
}                 
rf_grid_search = GridSearchCV(estimator = pipe,
                              param_grid = param_grid, 
                              cv = 5)

rf_grid_search.fit(X_train, y_train)

y_pred_rf_gs = rf_grid_search.predict(X_test)
print("\nRandom Forest Grid Search Performance:")
print("F1:", f1_score(y_test, y_pred_rf_gs))

# bayesian tuning

from bayes_opt import BayesianOptimization
from sklearn.model_selection import cross_val_score
from sklearn.model_selection import GridSearchCV
import time

X = after_imputation[predictor]
y = after_imputation['wellbeing_next_day'] #['wellbeing_next_day', 'mood_next_day', 'anxiety_next_day', 'focus_next_day']
X_train, X_test, y_train, y_test = train_test_split(X, y)

#pipe = make_pipeline(StandardScaler(), model)
#n_estimators,criterion, max_depth,min_samples_split, min_samples_leaf,max_features
def rf_cl_bo (max_depth,max_features,n_estimators, min_samples_split):
    params_rf = {}
    # params_rf['n_estimators'] = round (n_estimators)
    # params_rf['criterion'] = criterion
    # params_rf['max_depth'] = round(max_depth)
    # params_rf['min_samples_split'] = round(min_samples_split)
    # params_rf['min_samples_leaf'] = min_samples_leaf
    # params_rf['max_features'] = round (max_features)
    params_rf['max_depth'] = round(max_depth)
    params_rf['max_features'] = round(max_features)
    params_rf['n_estimators'] = round(n_estimators)
    params_rf['min_samples_split'] = round(min_samples_split)

    pipe = Pipeline([
    ('scalar',StandardScaler()),
    ('model', RandomForestClassifier(random_state=42, **params_rf))
    ])

    y_pred = pipe.fit(X_train, y_train).predict(X_test)
    score = f1_score (y_pred, y_test)
    #scores = cross_val_score(pipe, X_train, y_train, scoring = 'f1', cv = 5).mean()
    #score = scores.mean()
    return score

# Run Bayesian Optimization
start = time.time()
# params_rf  = {'n_estimators': [100, 200, 300],
#               'criterion': ['gini', 'entropy'],#, #['memory', 'steps', 'verbose']
#               'max_depth': [10, 20, 30],
#               'min_samples_split': [2, 5, 10],
#               'min_samples_leaf': [1,2,4],
#               'max_features':('auto', 'sqrt', 'log2')
# }  
# params_rf ={
#     'max_depth':(3, 10),
#     'max_features':(0.8, 1),
#     'n_estimators':(80, 150),
# }

params_rf ={
    'max_depth':(10, 30),
    'max_features':(0.8, 1),
    'n_estimators':(50, 200),
    'min_samples_split': (2,10),
 }
#    'min_samples_leaf': (1,2,4),

gbm_bo = BayesianOptimization(rf_cl_bo, params_rf, random_state= 42)
gbm_bo.maximize(init_points=20, n_iter=4)
print('It takes %s minutes' % ((time.time() - start)/60))

#random search
from sklearn.model_selection import RandomizedSearchCV
#model = RandomForestClassifier(random_state=42) #the most high performance model

#randomized tuning
X = after_imputation[predictor]
y = after_imputation['wellbeing_next_day'] #['wellbeing_next_day', 'mood_next_day', 'anxiety_next_day', 'focus_next_day']
X_train, X_test, y_train, y_test = train_test_split(X, y)

#pipe = make_pipeline(StandardScaler(), model)
pipe = Pipeline([
    ('scalar',StandardScaler()),
    ('model', RandomForestClassifier(random_state=42))
])

param_grid  = {'model__n_estimators': [50, 100, 200, 300],
              'model__criterion': ['gini', 'entropy'],
              'model__max_depth': [None, 5, 10, 20, 30],
              'model__min_samples_split': [1, 2, 5],
              'model__min_samples_leaf': [1, 2, 4],
              'model__max_features':(None,'sqrt','log2')
} 

rf_random_search = RandomizedSearchCV(pipe,
                                    param_distributions=param_grid, 
                                    cv = 5,
                                    random_state=0)

rf_random_search.fit(X_train, y_train)

y_pred_rf_gs = rf_random_search.predict(X_test)
print("\nRandom Forest Grid Search Performance:")
print("F1:", f1_score(y_test, y_pred_rf_gs))
print(rf_random_search.best_params_)