import pandas as pd
import numpy as np
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from sklearn import preprocessing

def compare_algorithm_long (models, X_var, time_series, sort_time, outcome, out_columns, time_column_name, Sample_ID):
    
    len_model = len(models)
    len_days = len(sort_time)
    len_index = len_model*(len_days-1)
    output_results = pd.DataFrame(columns = out_columns, index = [i for i in range(len_index)]) #'accuracy',
    
    for i in range(len_days-1):
        # select the previous day's behaviors and next day's depression
        ix = i
        iy = i+1
        
        specific_time_ix = sort_time[0:ix+1] #long time point
        specific_time_iy = sort_time[iy]

        #select all day of the specific day
        X_all = time_series[time_series['time'].isin(specific_time_ix)]
        y_all = time_series[time_series['time'] == specific_time_iy]
        
        dropvar = time_column_name
        X_all.drop(columns = dropvar, inplace = True)
        X_all_group = X_all.groupby(by = Sample_ID).mean()

        y_all.set_index(Sample_ID, inplace=True)

        y_all.rename(columns = {outcome:'outcome_next_day'}, inplace = True)

        join_data = pd.concat([X_all_group, y_all['outcome_next_day']], axis = 1)
        
        missing_length = len(join_data[pd.isnull(join_data['outcome_next_day'])])/len(join_data['outcome_next_day'])

        if missing_length > 0.5:
            continue
        
        else:
        #impute missing value
            impute_join_data = join_data.copy()  
            imputer = IterativeImputer (max_iter = 10, random_state = 0) #instantiate the MICE imputer with the desired parameters
            impute_join_data = pd.DataFrame(imputer.fit_transform(impute_join_data), columns = impute_join_data.columns) # fit the imputer on the data and transform it to obtain the imputed values

            impute_join_data ['outcome_next_day_dico'] = impute_join_data ['outcome_next_day'].apply(lambda x:0 if x < 50 else 1) #category variable
            impute_join_data ['outcome_next_day_dico'] = impute_join_data ['outcome_next_day_dico'].astype('int64')

            #select the needed variables of specific day and split to training and testing dataset
            X = impute_join_data [X_var]
            y = impute_join_data ['outcome_next_day_dico']
            X_normal = pd.DataFrame(preprocessing.normalize(X),columns = X.columns)         

            X_train, X_test, y_train, y_test = train_test_split (X_normal, y, random_state=42, test_size=0.2)

            z_start = i*len_model
            
            for i2 in range(len_model):
                model =models [i2]
                model_fit = model.fit (X_train, y_train) #tune parameters > update this in the following research
                y_pred = model_fit.predict (X_test)

                #model performance
                precision = precision_score (y_test, y_pred)
                recall = recall_score (y_test, y_pred)
                F1 = f1_score (y_test, y_pred)
                
                index_table = z_start+i2
                output_results.loc [index_table,'model'] = i2
                output_results.loc [index_table,'precision'] = precision
                output_results.loc [index_table,'recall'] = recall
                output_results.loc [index_table,'F1'] = F1
        
    return output_results

    
def compare_algorithm_short(models, X_var, time_series, sort_time, outcome, out_columns, time_column_name, Sample_ID):
    
    len_model = len(models)
    len_days = len(sort_time)
    len_index = len_model*(len_days-1)
    output_results = pd.DataFrame(columns = out_columns, index = [i for i in range(len_index)]) #'accuracy',
    
    for i in range(len_days-1):
        # select the previous day's behaviors and next day's depression
        ix = i
        iy = i+1

        specific_time_ix = sort_time[i] #short_timepoint
        specific_time_iy = sort_time[iy]

        #select all day of the specific day
        X_all = time_series[time_series['time'] == specific_time_ix]
        y_all = time_series[time_series['time'] == specific_time_iy]
        
        dropvar = time_column_name
        X_all.drop(columns = dropvar, inplace = True)
        X_all_group = X_all.groupby(by = Sample_ID).mean()

        y_all.set_index(Sample_ID, inplace=True)

        y_all.rename(columns = {outcome:'outcome_next_day'}, inplace = True)

        join_data = pd.concat([X_all_group, y_all['outcome_next_day']], axis = 1)
        
        missing_length = len(join_data[pd.isnull(join_data['outcome_next_day'])])/len(join_data['outcome_next_day'])

        if missing_length > 0.5:
            continue
        
        else:
        #impute missing value
            impute_join_data = join_data.copy()  
            imputer = IterativeImputer (max_iter = 10, random_state = 0) #instantiate the MICE imputer with the desired parameters
            impute_join_data = pd.DataFrame(imputer.fit_transform(impute_join_data), columns = impute_join_data.columns) # fit the imputer on the data and transform it to obtain the imputed values

            impute_join_data ['outcome_next_day_dico'] = impute_join_data ['outcome_next_day'].apply(lambda x:0 if x < 50 else 1) #category variable
            impute_join_data ['outcome_next_day_dico'] = impute_join_data ['outcome_next_day_dico'].astype('int64')

            #select the needed variables of specific day and split to training and testing dataset
            X = impute_join_data [X_var]
            y = impute_join_data ['outcome_next_day_dico']
            X_normal = pd.DataFrame(preprocessing.normalize(X),columns = X.columns)         

            X_train, X_test, y_train, y_test = train_test_split (X_normal, y, random_state=42, test_size=0.2)

            z_start = i*len_model
            
            for i2 in range(len_model):
                model =models [i2]
                model_fit = model.fit (X_train, y_train) #tune parameters > update this in the following research
                y_pred = model_fit.predict (X_test)

                #model performance
                precision = precision_score (y_test, y_pred)
                recall = recall_score (y_test, y_pred)
                F1 = f1_score (y_test, y_pred)
                
                index_table = z_start+i2
                output_results.loc [index_table,'model'] = i2
                output_results.loc [index_table,'precision'] = precision
                output_results.loc [index_table,'recall'] = recall
                output_results.loc [index_table,'F1'] = F1
        
    return output_results