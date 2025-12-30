from datetime import datetime, timedelta
from pathlib import Path
import unittest
import sys
from datetime import datetime, timedelta

import pandas as pd

from liq_dataflow.core_config.settings import DATA_DIR
from liq_dataflow.detrend_model.download_data import download_btc_price_lld
from liq_dataflow.detrend_model.pipline import TrendRiskFactorStrategy
from liq_dataflow.utils.time import get_raw, select_time_period

class TestTRFNew(unittest.TestCase):

    def setUp(self):
        print("Running test...")
        self.start = datetime(2025, 12, 21, 14, 0, 0)
        self.data_dir = DATA_DIR
        self.filepath = '/Users/zhoutianlian/Documents/MyGitHub/WTRCodeHub/CryptoQuant/test/BTC_price_lld.csv'


    def tearDown(self):
        print("Test finished.")

    def test_trf(self):
        print('Start test trf')
        # decline dramatically 2021/11/10 to 12/1
        from liq_dataflow.detrend_model.config import Logger

        # # Initialize a logger and core_config


        df_data = download_btc_price_lld(Logger)
        df_data.to_csv(self.filepath, index=False)

        end = pd.to_datetime(df_data.iloc[-1]['time'])
        df_data_s = select_time_period(df_data, None, self.start)

        print('New Data')
        print(df_data_s.iloc[-1])
        trf_strategy = TrendRiskFactorStrategy(self.data_dir, df_raw=df_data_s)
        trf_strategy.run()

        #current_date = self.start - timedelta(hours=1)
        current_date = end
        while current_date <= end:
            df_data_tmp = select_time_period(df_data, None, current_date)
            print('New Data')
            print(df_data_tmp.iloc[-1])
            trf_strategy = TrendRiskFactorStrategy(self.data_dir, df_raw=df_data_tmp)
            trf_strategy.run()
            print(f'Finish {current_date}')
            current_date += timedelta(hours=1)


# Press the green button in the gutter to run the script.
if __name__ == '__main__':

    runner = unittest.TextTestRunner(stream=sys.stdout, verbosity=2)
    unittest.main(testRunner=runner)
