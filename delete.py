
#group student id
#group_stu = after_imputation.groupby(by = 'Study ID').mean()
#group_stu = group_stu.reset_index() #不用转换为.astype('int64')
#split to year, date, and time time_series['year'] = time_series['date'].dt.year
#high_perform_index = sort_all_rf.index[1]
