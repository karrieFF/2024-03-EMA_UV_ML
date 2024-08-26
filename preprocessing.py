from sklearn.impute import IterativeImputer
import numpy as np
import pandas as pd

def transfer_data_type(select_data):
    #replance str into group
    WE_class = {'CAU':0, 'WE':1}
    select_data['WE Status'] = select_data['WE Status'].map(WE_class)
    return select_data

def missing_detection (select_data):
    #tackle missing value

    len_index = len(select_data) 
    col = select_data.columns
    len_col = len(col)
    missing_table = pd.DataFrame(columns = ['variables','missing_rate'], index = [i for i in range(len_col)])

    for i in range(len_col):
        var1 = col[i]
        len_null = len(select_data[pd.isnull(select_data[var1])])
        rate = len_null/len_index
        missing_table['variables'][i] = var1
        missing_table['missing_rate'][i] = rate
    
    return missing_table


def multiple_imputation (data):

    imputer = IterativeImputer (max_iter=10, random_state = 0) #instantiate the MICE imputer with the desired parameters
    after_imputation = pd.DataFrame(imputer.fit_transform(data), columns = data.columns) # fit the imputer on the data and transform it to obtain the imputed values
    return after_imputation
    


