import shap
import numpy as np
import pandas as pd
from sklearn.impute import IterativeImputer
from sklearn.model_selection import train_test_split
from sklearn import preprocessing

def gini_imp(model, timepoint, X_var, sort_time , time_series, outcome):

    #output_results = pd.DataFrame(columns = ['model','precision','recall','F1'], index = [i for i in range(len_index)]) #'accuracy',
    len_sort_time = len(sort_time)
    fea_imp_results = pd.DataFrame(columns = X_var, index = [i for i in range(len_sort_time)])
    
    for i in range(len_sort_time-1):

        if timepoint == 'long':
            times_x = sort_time[0:i+1] #long time point
            X_data = time_series[time_series['time'].isin(times_x)]
            
        else:
            times_x = sort_time[i] #short_timepoint
            X_data = time_series[time_series['time']==times_x] #
        
        time_y = sort_time[i+1]
        
        y_data = time_series[time_series['time'] == time_y] 

        dropvar = 'time'
        X_data.drop(columns = dropvar, inplace = True)
        X_data_group = X_data.groupby(by = 'Study ID').mean()
        y_data.set_index('Study ID', inplace=True)

        y_data.rename(columns = {outcome:'outcome_next_day'}, inplace = True)

        join_data = pd.concat([X_data_group, y_data['outcome_next_day']], axis = 1)
                
        col2 = join_data.columns


        #impute missing value
        impute_join_data = join_data.copy()  
        imputer = IterativeImputer (max_iter=10, random_state=0) #instantiate the MICE imputer with the desired parameters
        impute_join_data = pd.DataFrame(imputer.fit_transform(impute_join_data), columns = col2) # fit the imputer on the data and transform it to obtain the imputed values

        impute_join_data['outcome_next_day_dico'] = impute_join_data['outcome_next_day'].apply(lambda x:0 if x < 50 else 1)
        impute_join_data['outcome_next_day_dico'] = impute_join_data['outcome_next_day_dico'].astype('int64')

        #WE status
        #impute_join_data['WE Status'] = impute_join_data['WE Status'].astype('int64')
        #impute_join_data['Gender'] = impute_join_data['Gender'].astype('int64')
        #impute_join_data['Ethnicity'] = impute_join_data['Ethnicity'].astype('int64')

        #select the needed variables of specific day and split to training and testing dataset
        X = impute_join_data[X_var]
        X_normal = pd.DataFrame(preprocessing.normalize(X),columns = X.columns) 
        
        y = impute_join_data['outcome_next_day_dico'] #暂时只写mood

        X_train, X_test, y_train, y_test = train_test_split(X_normal, y, random_state = 42, test_size = 0.2)

        model_fit = model.fit(X_train, y_train) #tune parameters > update this in the following research

        # feature_importance for feature importance
        fea_imp = model_fit.feature_importances_
 
        fea_imp_results.loc[i,X_var] = fea_imp

    return fea_imp_results, model_fit, X_test


def shap_imp_long(model, X_var, sort_time , time_series, outcome):
     
    shap_values_table = None
    shap_data_table = None
    lst_base_values = []

    #output_results = pd.DataFrame(columns = ['model','precision','recall','F1'], index = [i for i in range(len_index)]) #'accuracy',
    len_sort_time = len(sort_time)
    #fea_imp_results = pd.DataFrame(columns = X_var, index = [i for i in range(len_sort_time)])

    for i in range(len_sort_time-1):
        
        times_x = sort_time[0:i+1] #long time point
        time_y = sort_time[i+1]

        X_data = time_series[time_series['time'].isin(times_x)]
        y_data = time_series[time_series['time'] == time_y] 

        dropvar = 'time'
        X_data.drop(columns = dropvar, inplace = True)
        X_data_group = X_data.groupby(by = 'Study ID').mean()
        y_data.set_index('Study ID', inplace=True)

        y_data.rename(columns = {outcome:'outcome_next_day'}, inplace = True)

        join_data = pd.concat([X_data_group, y_data['outcome_next_day']], axis = 1)
                
        col2 = join_data.columns

        missing_length = len(join_data[pd.isnull(join_data['outcome_next_day'])])/len(join_data['outcome_next_day'])

        if missing_length > 0.5:
            continue
        
        else:
            #impute missing value
            impute_join_data = join_data.copy()  
            imputer = IterativeImputer (max_iter=10, random_state=0) #instantiate the MICE imputer with the desired parameters
            impute_join_data = pd.DataFrame(imputer.fit_transform(impute_join_data), columns = col2) # fit the imputer on the data and transform it to obtain the imputed values

            impute_join_data['outcome_next_day_dico'] = impute_join_data['outcome_next_day'].apply(lambda x:0 if x < 50 else 1)
            impute_join_data['outcome_next_day_dico'] = impute_join_data['outcome_next_day_dico'].astype('int64')

            #select the needed variables of specific day and split to training and testing dataset
            X = impute_join_data[X_var]
            y = impute_join_data['outcome_next_day_dico'] #暂时只写mood

            X_normal = pd.DataFrame(preprocessing.normalize(X),columns = X.columns) 
            X_normal.drop(columns = 'Gender', inplace = True)          
            
            new_gender = impute_join_data['Gender']
            
            X_normal = pd.concat([X_normal, new_gender], axis = 1) 

            X_train, X_test, y_train, y_test = train_test_split(X_normal, y, random_state = 42, test_size = 0.2)

            model_fit = model.fit(X_train, y_train) #tune parameters > update this in the following research

            # feature_importance for feature importance
            #background dstirbution
            back_num = int(len(X_test)/10)
            X100 = shap.utils.sample(X_test, back_num) #_train, 100
            explainer = shap.Explainer(model_fit.predict, X100)
            shap_values = explainer(X_test)

            new_values = pd.DataFrame(shap_values.values)
            new_base_values = shap_values.base_values
            new_data = pd.DataFrame(shap_values.data)
            
            for n in new_base_values:
                lst_base_values.append(n)

            if shap_values_table is None:
                shap_values_table = new_values
                shap_data_table = new_data
                
            else:
                shap_values_table = shap_values_table.append(new_values)
                shap_data_table = shap_data_table.append(new_data)
    
    return shap_values, shap_values_table, shap_data_table, lst_base_values



def shap_imp_short(model, X_var, sort_time , time_series, outcome):
     
    shap_values_table = None
    shap_data_table = None
    lst_base_values = []

    #output_results = pd.DataFrame(columns = ['model','precision','recall','F1'], index = [i for i in range(len_index)]) #'accuracy',
    len_sort_time = len(sort_time)
    #fea_imp_results = pd.DataFrame(columns = X_var, index = [i for i in range(len_sort_time)])

    for i in range(len_sort_time-1):
        
        times_x = sort_time[i] #short_timepoint
        time_y = sort_time[i+1]

        X_data = time_series[time_series['time'] == times_x] #
        y_data = time_series[time_series['time'] == time_y] 

        dropvar = 'time'
        X_data.drop(columns = dropvar, inplace = True)
        X_data_group = X_data.groupby(by = 'Study ID').mean()
        y_data.set_index('Study ID', inplace=True)

        y_data.rename(columns = {outcome:'outcome_next_day'}, inplace = True)

        join_data = pd.concat([X_data_group, y_data['outcome_next_day']], axis = 1)
                
        col2 = join_data.columns

        missing_length = len(join_data[pd.isnull(join_data['outcome_next_day'])])/len(join_data['outcome_next_day'])

        if missing_length > 0.5:
            continue
        
        else:
            #impute missing value
            impute_join_data = join_data.copy()  
            imputer = IterativeImputer (max_iter=10, random_state=0) #instantiate the MICE imputer with the desired parameters
            impute_join_data = pd.DataFrame(imputer.fit_transform(impute_join_data), columns = col2) # fit the imputer on the data and transform it to obtain the imputed values

            impute_join_data['outcome_next_day_dico'] = impute_join_data['outcome_next_day'].apply(lambda x:0 if x < 50 else 1)
            impute_join_data['outcome_next_day_dico'] = impute_join_data['outcome_next_day_dico'].astype('int64')

            #select the needed variables of specific day and split to training and testing dataset
            X = impute_join_data[X_var]
            y = impute_join_data['outcome_next_day_dico'] #暂时只写mood
            

            X_normal = pd.DataFrame(preprocessing.normalize(X),columns = X.columns) 

            X_normal.drop(columns='Gender', inplace = True)
            new_gender = impute_join_data['Gender']
            X_normal = pd.concat([X_normal, new_gender], axis = 1) 

            X_train, X_test, y_train, y_test = train_test_split(X_normal, y, random_state = 42, test_size = 0.2)

            model_fit = model.fit(X_train, y_train) #tune parameters > update this in the following research

            # feature_importance for feature importance
            #background dstirbution
            back_num = int(len(X_test)/10)
            X100 = shap.utils.sample(X_test, back_num) #_train, 100
            explainer = shap.Explainer(model_fit.predict, X100)
            shap_values = explainer(X_test)

            new_values = pd.DataFrame(shap_values.values)
            new_base_values = shap_values.base_values
            new_data = pd.DataFrame(shap_values.data)
            
            for n in new_base_values:
                lst_base_values.append(n)

            if shap_values_table is None:
                shap_values_table = new_values
                shap_data_table = new_data
                
            else:
                shap_values_table = shap_values_table.append(new_values)
                shap_data_table = shap_data_table.append(new_data)
    
    return shap_values, shap_values_table, shap_data_table, lst_base_values