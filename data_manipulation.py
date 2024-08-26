import pandas as pd

#previous one day combination
def manipulate_1day (time_series):
    
    sort_time = sorted (time_series['time'].unique()) #215 days data, so we will have 214 models
    len_days = len(sort_time)

    previous1day_original =  time_series.copy()

    previous1day = None #25435

    for i in range(len_days-1):

        #previous day data
        previous_day = previous1day_original[previous1day_original['time'] == sort_time[i]]

        #next day data
        next_day_data = previous1day_original[previous1day_original['time'] == sort_time[i+1]]

        next_day_data.rename(columns = {'wellbeing':'wellbeing_next_day'}, inplace = True)
        next_day_data.rename(columns = {'mood':'mood_next_day'}, inplace = True)
        next_day_data.rename(columns = {'anxiety':'anxiety_next_day'}, inplace = True)
        next_day_data.rename(columns = {'focus':'focus_next_day'}, inplace = True)
        
        merge_data = pd.merge(previous_day, next_day_data[['Study ID','wellbeing_next_day', 'mood_next_day','anxiety_next_day','focus_next_day']], how = 'inner',on=["Study ID"]) # right
        #join_data = pd.concat([previous_day, next_day_data['outcome_next_day']], axis = 1)
        
        merge_data.drop(columns = ['wellbeing','mood','anxiety','focus'], inplace = True )

        if previous1day is None:
            previous1day = merge_data

        else:
            previous1day = previous1day.append(merge_data)
    
    return previous1day

    
    miss_detect_var = ['wellbeing_next_day', 'mood_next_day', 'anxiety_next_day', 'focus_next_day']

    for var in miss_detect_var:
        missing_rate = len(previous1day[var][pd.isnull(previous1day[var])])/len(previous1day[var])
        print(missing_rate)

    #0.28378218989581283
    #0.28378218989581283
    #0.28378218989581283
    #0.28378218989581283


def manipulate_3day (time_series):

    sort_time = sorted (time_series['time'].unique()) #215 days data, so we will have 214 models
    len_days = len(sort_time)

    # previous 3 days combination
    previous3day_original = time_series.copy()

    previous3day = None #32017

    for i in range(len_days-3):

        #time index
        day3_time = sort_time[i:i+3]
        day4_time = sort_time[i+3]

        #different time data
        previous_3day = previous3day_original[previous3day_original['time'].isin(day3_time)]
        group_previous_3day = previous_3day.groupby(by = 'Study ID').mean().reset_index()

        day4_data = previous3day_original[previous3day_original['time'] == day4_time]

        day4_data.rename(columns = {'wellbeing':'wellbeing_next_day'}, inplace = True)
        day4_data.rename(columns = {'mood':'mood_next_day'}, inplace = True)
        day4_data.rename(columns = {'anxiety':'anxiety_next_day'}, inplace = True)
        day4_data.rename(columns = {'focus':'focus_next_day'}, inplace = True)

        #merge data
        merge_data = pd.merge(group_previous_3day, day4_data[['Study ID','wellbeing_next_day', 'mood_next_day', 'anxiety_next_day', 'focus_next_day']], how = 'inner',on=["Study ID"]) # right
        merge_data.drop(columns = ['wellbeing','mood','anxiety','focus'], inplace = True )

        if previous3day is None:
            previous3day = merge_data
            
        else:
            previous3day = previous3day.append(merge_data)
    
    return previous3day

    miss_detect_var = ['wellbeing_next_day', 'mood_next_day', 'anxiety_next_day', 'focus_next_day']

    for var in miss_detect_var:
        missing_rate = len(previous3day[var][pd.isnull(previous3day[var])])/len(previous3day[var])
        print(missing_rate)
    #0.10422588000124934
    #0.10435081363025893
    #0.10438204703751132
    #0.10444451385201611


def manipulate_7day (time_series):
    #pervious 7 days combination

    sort_time = sorted (time_series['time'].unique()) #215 days data, so we will have 214 models
    len_days = len(sort_time)

    previous7day_original = time_series.copy()
    previous7day = None #31777

    for i in range(len_days-7):
        #time index
        day7_time = sort_time[i:i+7]
        day8_time = sort_time[i+7]

        #different time data
        previous_7day = previous7day_original[previous7day_original['time'].isin(day7_time)]
        group_previous_7day = previous_7day.groupby(by = 'Study ID').mean().reset_index()

        day8_data = previous7day_original[previous7day_original['time'] == day8_time]
        day8_data.rename(columns = {'wellbeing':'wellbeing_next_day'}, inplace = True)
        day8_data.rename(columns = {'mood':'mood_next_day'}, inplace = True)
        day8_data.rename(columns = {'anxiety':'anxiety_next_day'}, inplace = True)
        day8_data.rename(columns = {'focus':'focus_next_day'}, inplace = True)

        #merge data
        merge_data = pd.merge(group_previous_7day, day8_data[['Study ID','wellbeing_next_day', 'mood_next_day', 'anxiety_next_day', 'focus_next_day']], how = 'inner',on=["Study ID"]) # right
        merge_data.drop(columns = ['wellbeing','mood','anxiety','focus'], inplace = True )

        if previous7day is None:
            previous7day = merge_data
        else:
            previous7day = previous7day.append(merge_data)
    
    return previous7day

    miss_detect_var = ['wellbeing_next_day', 'mood_next_day', 'anxiety_next_day', 'focus_next_day']

    for var in miss_detect_var:
        missing_rate = len(previous7day[var][pd.isnull(previous7day[var])])/len(previous7day[var])
        print(missing_rate)

    #0.10089058123800233
    #0.10101645844478711
    #0.10111086634987569
    #0.1011423356515719

def manipulate_30day (time_series):
    #pervious 7 days combination

    sort_time = sorted (time_series['time'].unique()) #215 days data, so we will have 214 models
    len_days = len(sort_time)

    #pervious 30 days combination
    previous30day_original = time_series.copy()
    previous30day = None #27809

    for i in range(len_days-30):
        #time index
        day30_time = sort_time[i:i+30]
        day31_time = sort_time[i+30]

        #different time data
        previous_30day = previous30day_original[previous30day_original['time'].isin(day30_time)]
        group_previous_30day = previous_30day.groupby(by = 'Study ID').mean().reset_index()

        day31_data = previous30day_original[previous30day_original['time'] == day31_time]

        day31_data.rename(columns = {'wellbeing':'wellbeing_next_day'}, inplace = True)
        day31_data.rename(columns = {'mood':'mood_next_day'}, inplace = True)
        day31_data.rename(columns = {'anxiety':'anxiety_next_day'}, inplace = True)
        day31_data.rename(columns = {'focus':'focus_next_day'}, inplace = True)

        #merge data
        merge_data = pd.merge(group_previous_30day, day31_data[['Study ID','wellbeing_next_day', 'mood_next_day', 'anxiety_next_day', 'focus_next_day']], how = 'inner',on=["Study ID"]) # right
        merge_data.drop(columns = ['wellbeing','mood','anxiety','focus'], inplace = True )

        if previous30day is None:
            previous30day = merge_data
        else:
            previous30day = previous30day.append(merge_data)
    
    return previous30day

    miss_detect_var = ['wellbeing_next_day', 'mood_next_day', 'anxiety_next_day', 'focus_next_day']

    for var in miss_detect_var:
        missing_rate = len(previous30day[var][pd.isnull(previous30day[var])])/len(previous30day[var])
        print(missing_rate)

    #0.08763349994606062
    #0.08777733827178251
    #0.08784925743464346
    #0.08784925743464346