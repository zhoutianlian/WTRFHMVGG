import pytest
from datetime import datetime, timedelta

import pandas as pd

from liq_dataflow.core_config.settings import DATA_DIR
from liq_dataflow.detrend_model.download_data import download_btc_price_lld
from liq_dataflow.detrend_model.pipline import TrendRiskFactorStrategy
from liq_dataflow.utils.time import get_raw, select_time_period

# rise dramatically
# 2023/1/10 to 2/1
# 2023-10-10 10:00:00
# start = datetime(2023, 1, 1, 0, 0, 0)
# end = datetime(2023, 2, 1, 0, 0, 0)
# filepath = '/Users/zhoutianlian/Documents/MyGitHub/WTRCodeHub/CryptoQuant/test/BTC_price_lld.csv'
# subdir = 'trf_n'


def test_trf(filepath, start, end, subdir='trf'):

    df_data = get_raw(filepath)
    df_data = select_time_period(df_data, None, start)
    print('New Data')
    print(df_data.iloc[-1])
    data_dir = DATA_DIR / subdir
    trf_strategy = TrendRiskFactorStrategy(data_dir, df_raw=df_data)
    trf_strategy.run()

    df_data = get_raw(filepath)

    current_date = start
    while current_date <= end:
        df_data_tmp = select_time_period(df_data, None, current_date)
        print('New Data')
        print(df_data_tmp.iloc[-1])
        trf_strategy = TrendRiskFactorStrategy(data_dir, df_raw=df_data_tmp)
        trf_strategy.run()
        print(f'Finish {current_date}')
        current_date += timedelta(hours=1)


def test_trf_new(start_time, subdir):
    filepath = '/Users/zhoutianlian/Documents/MyGitHub/WTRCodeHub/CryptoQuant/test/BTC_price_lld.csv'
    df_data = download_btc_price_lld()
    df_data.to_csv(filepath, index=False)

    end = pd.to_datetime(df_data.iloc[-1]['time'])
    df_data_s = select_time_period(df_data, None, start_time)

    print('New Data')
    print(df_data_s.iloc[-1])
    data_dir = DATA_DIR / subdir
    trf_strategy = TrendRiskFactorStrategy(data_dir, df_raw=df_data_s)
    trf_strategy.run()

    current_date = start_time
    while current_date <= end:
        df_data_tmp = select_time_period(df_data, None, current_date)
        print('New Data')
        print(df_data_tmp.iloc[-1])
        trf_strategy = TrendRiskFactorStrategy(data_dir, df_raw=df_data_tmp)
        trf_strategy.run()
        print(f'Finish {current_date}')
        current_date += timedelta(hours=1)
