from datetime import datetime
import unittest
import sys
from datetime import datetime, timedelta

from liq_dataflow.test.test_base import test_trf
from liq_dataflow.core_config.settings import DATA_DIR
from liq_dataflow.detrend_model.pipline import TrendRiskFactorStrategy
from liq_dataflow.utils.time import get_raw, select_time_period


class TestTRFHistorical(unittest.TestCase):

    def setUp(self):
        print("Running test...")
        self.filepath = '/Users/zhoutianlian/Documents/MyGitHub/WTRCodeHub/CryptoQuant/test/BTC_price_lld.csv'
        self.start = datetime(2021, 7, 21, 10, 0, 0)
        self.end = datetime(2021, 8, 10, 0, 0, 0)
        self.subdir = 'bull_20210720'
        #
        # # rise dramatically 2023/1/10 to 2/1
        # self.start = datetime(2023, 1, 1, 21, 0, 0)
        # self.end = datetime(2023, 2, 1, 0, 0, 0)
        # self.subdir = 'bear_20230110'
        #
        # # decline dramatically 2022/6/1 to 6/15
        # self.start = datetime(2022, 5, 29, 17, 0, 0)
        # self.end = datetime(2022, 7, 1, 0, 0, 0)
        # self.subdir = 'bear_20220601'
        #
        # # decline dramatically 2021/11/10 to 12/1
        # self.start = datetime(2021, 11, 2, 1, 0, 0)
        # self.end = datetime(2021, 12, 15, 0, 0, 0)
        # self.subdir = 'bear_20211110'

    def tearDown(self):
        print("Test finished.")

    def test_trf(filepath, start, end, subdir='trf'):
        df_data = get_raw(filepath)
        df_data = select_time_period(df_data, None, start)
        print('New Data')
        print(df_data.iloc[-1])
        data_dir = DATA_DIR / subdir
        trf_strategy = TrendRiskFactorStrategy(data_dir, df_raw=df_data, mode='c')
        trf_strategy.run()

        df_data = get_raw(filepath)

        current_date = end
        while current_date <= end:
            df_data_tmp = select_time_period(df_data, None, current_date)
            print('New Data')
            print(df_data_tmp.iloc[-1])
            trf_strategy = TrendRiskFactorStrategy(data_dir, df_raw=df_data_tmp, mode='a')
            trf_strategy.run()
            print(f'Finish {current_date}')
            current_date += timedelta(hours=1)
class TestModel(unittest.TestCase):
    def test(self):
        # rise dramatically, 2021/7/20 - 8/10
        start = datetime(2021, 7, 21, 10, 0, 0)
        end = datetime(2021, 8, 10, 0, 0, 0)
        filepath = '/Users/zhoutianlian/Documents/MyGitHub/WTRCodeHub/CryptoQuant/test/BTC_price_lld.csv'
        subdir = 'trf1'

        test_trf(filepath, start, end, subdir)


if __name__ == '__main__':
    TestTRFHistorical.filepath = '/Users/zhoutianlian/Documents/MyGitHub/WTRCodeHub/CryptoQuant/test/BTC_price_lld.csv'

    runner = unittest.TextTestRunner(stream=sys.stdout, verbosity=2)
    unittest.main(testRunner=runner)


