# -*- coding: utf-8 -*-
import os
import numpy as np
import pywt
import pandas as pd
from datetime import datetime, timedelta

from pykalman import KalmanFilter


class DataHub:
    def __init__(self, target_file):
        self.target_file = target_file

    def get_latest_time(self):
        if os.path.exists(self.target_file):
            df = pd.read_csv(self.target_file)
            return pd.to_datetime(df['time']).max()
        return None

    def get_historical_data(self):
        df = pd.read_csv(self.target_file, index_col=0)
        df = df.reset_index()
        return df

    def save_data(self, new_data):
        if os.path.exists(self.target_file):
            df = pd.read_csv(self.target_file, index_col=0)
            df = df.reset_index()
            df = pd.concat([df, new_data], ignore_index=True)
        else:
            df = new_data
        df.to_csv(self.target_file, index=False)
        return df


class DetrendUpdater:
    def __init__(self, df_data, data_hub, detrend_pm, start=None):
        self.df_data = df_data
        self.data_hub = data_hub
        self.detrend_pm = detrend_pm
        # detrend_pm.get_parameter("indicator")
        self.start = start
        # start = datetime(2023, 10, 1, 3)

    @staticmethod
    def detrend_cwt(df, col, col_new, wavelet='db4', level=4, threshold_method='soft'):
        df = df.copy()
        """
        Reduce noise and cyclic using Continuous Wavelet Transform, keeping only the trend.
        Parameters:
        - data: 1D array-like, input signal
        - wavelet: str, type of wavelet to use
        - level: int, decomposition level
        - threshold_method: str, 'soft' or 'hard' for thresholding
        Returns:
        - trend: 1D array-like, reconstructed trend signal
        """
        # Decompose the signal

        # Check IF the column contains any NaN values at all
        if df[col].isnull().any():
            print(f"✅ Yes, the column '{col}' contains NaN values.\n")

            # --- Now, let's print the useful information ---

            # 1. Print the count of NaN values
            nan_count = df[col].isnull().sum()
            print(f"Number of NaN values: {nan_count}\n")

            # 2. Print the actual rows that contain NaN in that column
            # This is the most useful part for debugging
            print("Rows with NaN values:")
            nan_rows = df[df[col].isnull()]
            print(nan_rows)

        else:
            print(f"❌ No, the column '{col}' does not contain any NaN values.")

        coeffs = pywt.wavedec(df[col], wavelet, level=level)

        # Extract approximation coefficients (trend)
        approx = coeffs[0]

        # Estimate noise level from the finest detail coefficients
        sigma = np.median(np.abs(coeffs[-1])) / 0.6745
        threshold = sigma * np.sqrt(2 * np.log(len(df[col])))

        # Apply thresholding to detail coefficients
        for i in range(1, len(coeffs)):
            coeffs[i] = pywt.threshold(coeffs[i], threshold, mode=threshold_method)

        # Reconstruct using only the approximation coefficients
        trend = pywt.upcoef('a', approx, wavelet, level=level, take=len(df[col]))
        df[col_new] = trend[:len(df[col])]

        return df

    @staticmethod
    def detrend_kf(df, col, col_new):
        df = df.copy()
        # Define Kalman Filter
        kf = KalmanFilter(
            transition_matrices=[1],  # State transition matrix
            observation_matrices=[1],  # Observation matrix
            initial_state_mean=0.49,  # Initial state mean
            initial_state_covariance=50,  # Initial state covariance
            observation_covariance=80,  # Observation noise covariance
            transition_covariance=0.05  # Process noise covariance
        )
        # Apply Kalman Smoother
        filtered_state_means, _ = kf.filter(df[col])
        # Add the filtered values to a new column
        df[col_new] = filtered_state_means

        return df

    def detrend_indicator(self):
        df = self.df_data.copy()
        df['time'] = pd.to_datetime(df['time'])
        latest_time = self.data_hub.get_latest_time()
        map_detrend_pm = self.detrend_pm.to_dict()

        def _update_cwt(row, df, map_detrend_pm, start):

            # If the current record's time is less than the start date, return None
            if start:
                if row['time'] <= start:
                    return None
            # Get the historical data window
            historical_data = df[
                (df['time'] < row['time']) & (df['time'] >= row['time'] - timedelta(hours=map_detrend_pm["window_size"]))]

            if not historical_data.empty:
                df_wt = DetrendUpdater.detrend_cwt(historical_data, map_detrend_pm["indicator"],
                                        f"{map_detrend_pm['indicator']}_cwt",
                                        wavelet=map_detrend_pm["wavelet"],
                                        level=map_detrend_pm["level"],
                                        threshold_method=map_detrend_pm["threshold_method"])
                print(df_wt["time"].iloc[-1], df_wt[f"{map_detrend_pm['indicator']}_cwt"].iloc[-1])
                return df_wt[f"{map_detrend_pm['indicator']}_cwt"].iloc[-1]
            else:
                return None

        df[f"{map_detrend_pm['indicator']}_cwt"] = df.apply(
            lambda row: _update_cwt(row, df, map_detrend_pm, latest_time), axis=1)
        df = df.dropna()
        df = df[['time', f"{map_detrend_pm['indicator']}_cwt"]]
        print('add')
        print(df)
        df = self.data_hub.save_data(df)

        df_kf = DetrendUpdater.detrend_kf(df, f"{map_detrend_pm['indicator']}_cwt", map_detrend_pm["indicator_new"])
        df_kf = df_kf.reset_index()
        df_kf = df_kf[['time', map_detrend_pm["indicator_new"]]]

        return df_kf


# Example Indicator Calculation Function
def calculate_simple_moving_average(historical_data, new_data, window_size):
    combined_data = pd.concat([historical_data, new_data], ignore_index=True)
    combined_data['indicator'] = combined_data['indicator'].rolling(window=window_size).mean()
    return combined_data




def cal_ema(df, cols, cols_new, ema_span):
    df = df.copy()
    """
    Smooth the noise
    EMA = (value - previous EMA) * multiplier + previous EMA
    :param df:
    :param cols:
    :param cols_new:
    :param ema_span:
    :return:
    """
    for col, col_new in zip(cols, cols_new):
        df.loc[:, (col_new)] = df[col].ewm(span=ema_span, adjust=False).mean()
    return df

# Usage
# df_ema = cal_ema(df_normal, ['long_liquidations_dominance', 'fll_normal', 'fsl_normal'],
#                  ['lld_ema', 'fll_ema', 'fsl_ema'], 4)
# df_ema['fll_fsl_ema'] = df_ema['fll_ema']  / (df_ema['fll_ema'] + df_ema['fsl_ema'])


def cal_ewma(df, cols, cols_new, alpha=0.5):
    df = df.copy()
    for col, col_new in zip(cols, cols_new):
        df.loc[:, (col_new)] = df[col].ewm(alpha=alpha, adjust=False).mean()
    return df

# Usage
# df = cal_ewma(df, ['lld_cwt_kf'], ['lld_cwt_kf_smooth'], 0.5)


def cal_is_extreme(df, col_v='lld_cwt_kf', col_new='is_rpn_extreme', window_size=30*24):
    df = df.copy()
    def func(rolling_rpn):
        rolling_rpn = rolling_rpn.tolist()
        if 8 in rolling_rpn:
            last_8_index = len(rolling_rpn) - 1 - rolling_rpn[::-1].index(8)
            sublist = rolling_rpn[last_8_index + 1:]
            if 4 in sublist:
                return 0
            else:
                return -1
        if 0 in rolling_rpn:
            last_0_index = len(rolling_rpn) - 1 - rolling_rpn[::-1].index(0)
            sublist = rolling_rpn[last_0_index + 1:]
            if 5 in sublist:
                return 0
            else:
                return 1
        return 0

    # Compute is_extreme using rolling window
    df[col_new] = df[col_v].rolling(window=window_size, min_periods=window_size).apply(func, raw=False)

    return df

# Usage
# df = cal_is_extreme(df, 'lld_cwt_kf', 'is_rpn_extreme', 30*24)


def classify_delta_corr(df, col1, col2):
    df = df.copy()

    df['delta_fll'] = df[col1].diff()
    df['delta_fsl'] = df[col2].diff()

    # Determine the cases
    conditions = [
      # Both rise
      (df['delta_fll'] > 0) & (df['delta_fsl'] > 0) & (df[col1] > df[col2]),
      (df['delta_fll'] > 0) & (df['delta_fsl'] > 0) & (df[col1] <= df[col2]),
      # Both decline
      (df['delta_fll'] < 0) & (df['delta_fsl'] < 0) & (df[col1] > df[col2]),
      (df['delta_fll'] < 0) & (df['delta_fsl'] < 0) & (df[col1] <= df[col2]),
      # Move in different directions
      (df['delta_fll'] > 0) & (df['delta_fsl'] < 0) & (df[col1] > df[col2]),
      (df['delta_fll'] > 0) & (df['delta_fsl'] < 0) & (df[col1] <= df[col2]),
      # Move in different directions
      (df['delta_fll'] < 0) & (df['delta_fsl'] > 0) & (df[col1] > df[col2]),
      (df['delta_fll'] < 0) & (df['delta_fsl'] > 0) & (df[col1] <= df[col2]),
    ]
    choices = ['LUSUL', 'LUSUS', 'LDSDL', 'LDSDS', 'LUSDL', 'LUSDS', 'LDSUL', 'LDSUS']
    df['corr_case'] = np.select(conditions, choices, default='None')

    return df

# Usage
# df_wt_delta_corr = classify_delta_corr(df_wt, 'fll_ema_wt', 'fsl_ema_wt')


def cal_variation(df, col1, col2):
    """
    Calculate the short term variation of col1 and col2
    :param df:
    :param col1:
    :param col2:
    :return:
    """
    # Ensure the DataFrame is sorted by time
    df = df.sort_values(by='time')

    # Set time as the index for rolling calculations
    df.set_index('time', inplace=True)

    # Calculate variation over the past 72 hours (3 days) for each column
    window = 6
    df['fll_variation'] = df[col1] - df[col1].shift(window)
    df['fsl_variation'] = df[col2] - df[col2].shift(window)

    # Reset the index for further processing or export
    df.reset_index(inplace=True)
    return df

# Usage
# df_wt_var = cal_variation(df_wt_delta_corr, 'fll_wt', 'fsl_wt')


def cal_diff(df, col1, col2):
    """
    FSL FLL absolute difference Analyze
    :param df:
    :param col1:
    :param col2:
    :return:
    """
    df['dir_fll_fsl'] = (df[col1] > df[col2]).astype(int) * 2 - 1
    df['diff_fll_fsl'] = np.abs(df[col1] - df[col2])

    return df

# Usage
#df_diff_fll_fsl = cal_diff(df_wt, 'fll_wt', 'fsl_wt')


def _cal_percentile(window, value):
    """
    Calculate the percentile of a value in a rolling window.
    """
    return (np.searchsorted(window, value) / len(window))


def cal_percentile(df, col, col_new, window_size=180*24):
    df = df.copy()
    df[col_new] = df[col].rolling(window=window_size, min_periods=1).apply(
        lambda x: _cal_percentile(x, x[-1]), raw=True
    )
    return df

