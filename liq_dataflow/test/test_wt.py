import numpy as np
import pandas as pd
import pywt
from pykalman import KalmanFilter
import matplotlib.pyplot as plt
import time

# 模拟金融时序数据
np.random.seed(42)
dates = pd.date_range('2023-01-01', periods=500, freq='H')
prices = np.cumsum(np.random.randn(500)) + 100  # 模拟价格数据
df = pd.DataFrame({'date': dates, 'price': prices})


# 小波变换提取趋势
def wavelet_trend_extraction(data, wavelet='db4', level=4):
    coeffs = pywt.wavedec(data, wavelet, level=level)
    coeffs_filtered = [coeffs[0]] + [np.zeros_like(c) for c in coeffs[1:]]
    trend = pywt.waverec(coeffs_filtered, wavelet)
    return trend


# 卡尔曼滤波平滑趋势
def kalman_filter_trend(data):
    kf = KalmanFilter(transition_matrices=[1], observation_matrices=[1], initial_state_mean=data.iloc[0])
    trend, _ = kf.filter(data.values)
    return trend


# 初始化滑动窗口
window_size = 24  # 24 小时窗口
df['wavelet_trend'] = np.nan
df['kalman_trend'] = np.nan

# 模拟实时更新数据并绘图
for i in range(window_size, len(df)):
    print(i)
    # 获取窗口数据
    window_data = df['price'].iloc[i - window_size:i]

    # 小波变换提取趋势
    trend = wavelet_trend_extraction(window_data)

    # 卡尔曼滤波平滑趋势
    kalman_trend = kalman_filter_trend(pd.Series(trend))

    # 更新趋势列
    df.loc[df.index[i - 1], 'wavelet_trend'] = trend[-1]
    df.loc[df.index[i - 1], 'kalman_trend'] = kalman_trend[-1]

    # 绘制最新时序图
    plt.figure(figsize=(12, 6))
    plt.plot(df['date'].iloc[:i], df['price'].iloc[:i], label='Price', alpha=0.5)
    plt.plot(df['date'].iloc[:i], df['wavelet_trend'].iloc[:i], label='Wavelet Trend')
    plt.plot(df['date'].iloc[:i], df['kalman_trend'].iloc[:i], label='Kalman Filtered Trend')
    plt.legend()
    plt.title(f'Real-Time Trend Extraction (Updated at {df["date"].iloc[i - 1]})')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.grid(True)
    plt.show()

    # 模拟每小时更新
    time.sleep(1)  # 每秒更新一次（模拟每小时更新）