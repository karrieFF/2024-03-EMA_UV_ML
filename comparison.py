import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import time

def compare_algorithms(models, data, predictor, outcomes, metrics):

    len_model = len(models)
    len_outcome = len(outcomes)

    output_results = pd.DataFrame(columns = metrics, index = [i for i in range(len_model*len_outcome)]) #

    for i1 in range(len_outcome):

        outcome = outcomes[i1]

        X = data[predictor]
        y = data[outcome]

        scaler = StandardScaler()

        transfer_X = pd.DataFrame(scaler.fit_transform(X), columns = X.columns)

        X_train, X_test, y_train, y_test = train_test_split (transfer_X, y, random_state=42, test_size = 0.2)

        z_start = i1*len_model

        for i2 in range(len_model):

            model = models[i2]

            start =time.time()
            #pipe = make_pipeline(StandardScaler(), model)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            end=time.time()
            total_time = end-start

            #model performance
            precision = precision_score (y_test, y_pred)
            recall = recall_score (y_test, y_pred)
            F1 = f1_score (y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_pred)
            #r2 = r2_score(y_test, y_pred)

            results_index = z_start + i2
            output_results.loc [results_index,'time'] = total_time
            output_results.loc [results_index,'outcome'] = outcome
            output_results.loc [results_index,'model'] = model
            output_results.loc [results_index,'precision'] = precision
            output_results.loc [results_index,'recall'] = recall
            output_results.loc [results_index,'F1'] = F1
            output_results.loc [results_index,'roc_auc'] = roc_auc

            #output_results.loc [results_index,'r2'] = r2

    return output_results


def compare_algorithms_regression(models, data, predictor, outcomes, metrics=None):
    """Compare regression models on continuous outcomes.

    Args:
        models: List of regression model instances
        data: DataFrame containing features and outcomes
        predictor: List of feature column names
        outcomes: List of outcome column names
        metrics: List of metric names to include (default: ['time','outcome','model','r2','rmse','mae'])

    Returns:
        DataFrame with model comparison results
    """
    if metrics is None:
        metrics = ['time', 'outcome', 'model', 'r2', 'rmse', 'mae']

    len_model = len(models)
    len_outcome = len(outcomes)

    results_list = []

    for i1 in range(len_outcome):
        outcome = outcomes[i1]

        X = data[predictor]
        y = data[outcome]

        scaler = StandardScaler()
        transfer_X = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

        X_train, X_test, y_train, y_test = train_test_split(transfer_X, y, random_state=42, test_size=0.2)

        for i2 in range(len_model):
            model = models[i2]

            start = time.time()
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            end = time.time()
            total_time = end - start

            r2 = r2_score(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))
            mae = mean_absolute_error(y_test, y_pred)

            results_list.append({
                'time': total_time,
                'outcome': outcome,
                'model': str(model),
                'r2': r2,
                'rmse': rmse,
                'mae': mae
            })

    output_results = pd.DataFrame(results_list)
    return output_results