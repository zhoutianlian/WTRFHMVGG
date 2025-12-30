import pandas as pd
import numpy as np
from scipy.ndimage import gaussian_filter1d

from pathlib import Path

from liq_dataflow.detrend_model.config import DetrendPM, DATA_HUB_DIR
from liq_dataflow.detrend_model.feature_engineering_rpn import DataHub, DetrendUpdater
from pykalman import KalmanFilter

import warnings
import pywt


warnings.filterwarnings("ignore", category=UserWarning, message="Level value of .* is too high: all coefficients will experience boundary effects.")



if __name__ == '__main__':
    df = pd.read_csv(Path(__file__).with_name("BTC_price_lld.csv"), index_col=0)
    df = df.reset_index()

    data_hub = DataHub(DATA_HUB_DIR / 'lld_cwt_kf.csv')
    DetrendPM.set_parameter("wavelet", 'coif3')
    DetrendPM.set_parameter("level", 6)
    DetrendPM.set_parameter("threshold_method", 'soft')
    DetrendPM.set_parameter("window_size", 24*360*2)

    DetrendPM.set_parameter("indicator_new", 'lld_cwt_kf')
    DetrendPM.set_parameter("indicator", 'long_liquidations_dominance')

    detrend_updater = DetrendUpdater(df, data_hub, DetrendPM)
    df_lld_cwt_kf = detrend_updater.detrend_indicator()


    DetrendPM.set_parameter("indicator_new", 'fll_cwt_kf')
    DetrendPM.set_parameter("indicator", 'futures_long_liquidations')
    data_hub = DataHub(DATA_HUB_DIR / 'fll_cwt_kf.csv')
    detrend_updater = DetrendUpdater(df, data_hub, DetrendPM)
    df_fll_cwt_kf = detrend_updater.detrend_indicator()


    DetrendPM.set_parameter("indicator_new", 'fsl_cwt_kf')
    DetrendPM.set_parameter("indicator", 'futures_short_liquidations')
    data_hub = DataHub(DATA_HUB_DIR / 'fsl_cwt_kf.csv')
    detrend_updater = DetrendUpdater(df, data_hub, DetrendPM)
    df_fsl_cwt_kf = detrend_updater.detrend_indicator()

    # merge data
    dfs = [df.set_index(['time']) for df in [df[['time', 'price']], df_lld_cwt_kf[['time', 'lld_cwt_kf']],
                                             df_fll_cwt_kf[['time', 'fll_cwt_kf']], df_fsl_cwt_kf[['time', 'fsl_cwt_kf']]]]
    df_total = pd.concat(dfs, join='inner', axis=1).dropna().reset_index()
    print(df_total)
    print(df_lld_cwt_kf[['time', 'lld_cwt_kf']])
    df_total.to_csv(DATA_HUB_DIR / 'rpn_price.csv', index=False)




