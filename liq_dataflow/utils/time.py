import pandas as pd
from datetime import timedelta
from datetime import datetime


def change_timezone(df, col, n_hour):
    df = df.copy()
    df[col] = pd.to_datetime(df[col])
    df[col] = df[col] + pd.Timedelta(hours=n_hour)
    return df


def cal_hour_diff(time1, time2):

    # Calculate the difference
    time_diff = time2 - time1

    # Extract the number of hours
    hours_diff = time_diff.total_seconds() / 3600
    return hours_diff


def select_time_period(df_data, start_time, end_time):
    # '2023-10-10 11:00:00'
    df = df_data.copy()
    df = df.reset_index()
    df['time'] = pd.to_datetime(df['time'])

    #start_time = pd.to_datetime(start_time)
    #end_time = pd.to_datetime(end_time)
    if start_time is not None:
        df = df[(df['time'] >= start_time)]
    if end_time is not None:
        df = df[(df['time'] <= end_time)]
    return df

def filter_data(df_data, n_days, start_date, end_date):
    df = df_data.copy()
    df = df.reset_index()
    df['time'] = pd.to_datetime(df['time'])
    if n_days:
        start = df.iloc[-1]['time']
        n_days_ago = (start - timedelta(days=n_days))
        df = df[df['time'] >= n_days_ago]
    if start_date and end_date:
        df = select_time_period(df, start_date, end_date)
    return df

def get_raw(filepath):
    df_data = pd.read_csv(filepath, index_col=0)
    df_data = df_data.reset_index()
    return df_data