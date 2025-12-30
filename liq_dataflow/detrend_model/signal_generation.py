import os
import pandas as pd
import numpy as np
from liq_dataflow.core.signal_buffer import SignalBuffer

# dominance col_dom='dominance'
# sub dominance col_dom_sub='sub_dominance'
# break bound col_break='break_bound'
# speed col_rapid='is_rapid_change'

# df_momentum_speed = cal_momentum_speed(df_momentum, arr_bin_duration)
def cal_signal(df, col_dom='dominance', col_hcb='hit_ceiling_bottom', col_rcb='reverse_ceiling_bottom'):
    df = df.copy()

    def func(x):
        if x[col_dom] == 1:
            return 1
        if x[col_dom] == -1:
            return -1
        return 0

    def func2(x):
        if x[col_hcb] == 1:
            return 1
        if x[col_hcb] == -1:
            return -1
        return 0

    def func3(x):
        if x[col_rcb] == 1:
            return 1
        if x[col_rcb] == -1:
            return -1
        return 0

    df['signal_l1'] = df.apply(func, axis=1)
    df['signal_l2'] = df.apply(func2, axis=1)
    df['signal_l3'] = df.apply(func3, axis=1)

    return df

# Usage
# df_momentum_signal = cal_momentum_signal(df_momentum)


def cal_significant_signal(df, col, col_new):
    """
    Set Signal Rule For Momentum
    :param df:
    :return:
    """
    df = df.copy()

    def _get_last_high(df, col):
        current_value = df[col].iloc[-1]
        highest_value = current_value
        for i in range(len(df) - 2, -1, -1):
            next_value = df[col].iloc[i]
            if next_value > current_value:
                highest_value = next_value
                current_value = next_value
            else:
                break
        return highest_value

    def _get_last_low(df, col):
        current_value = df[col].iloc[-1]
        lowest_value = current_value
        for i in range(len(df) - 2, -1, -1):
            next_value = df[col].iloc[i]
            if next_value < current_value:
                lowest_value = next_value
                current_value = next_value
            else:
                break
        return lowest_value

    def _is_diff_significant(df, signal, col):
        if signal == 0:
            return False
        if signal == 1:
            if df.iloc[-1][col] >= 0:
                return False
            if df.iloc[-1][col] - df.iloc[-2][col] >= 0:
                return False
            if _get_last_high(df, col) + df.iloc[-1][col] >= 0:
                return False

        if signal == -1:
            if df.iloc[-1][col] <= 0:
                return False
            if df.iloc[-1][col] - df.iloc[-2][col] <= 0:
                return False
            if _get_last_low(df, col) + df.iloc[-1][col] <= 0:
                return False

        return True

    if not col_new in df.columns:
        df[col_new] = None
    for i in range(1, len(df)):
        if not pd.isna(df.loc[i, col_new]):
            continue
        is_significant = _is_diff_significant(df.iloc[:i+1], df.iloc[i]['signal'], col)
        df.loc[i, col_new] = is_significant
    return df


class TRFSignalBuffer(SignalBuffer):

    def __init__(self, buffer_window, col, col_new):
        super().__init__(buffer_window, col, col_new)
        self.buffer_window = buffer_window
        self.col = col
        self.col_new = col_new

    def _buffer_rule(self, df):

        def _func(x, df, window=4):
            idx = x.name
            past_values = df.loc[max(0, idx - window):idx - 1, 'bin_index']

            if not pd.isna(x[self.col_new]):
                return x[self.col_new]
            if x['signal'] == 1:
                if x['acc_signal'] >= self.buffer_window:
                    if x['bin_index'] - min(past_values) <= 1:
                        return 1
                if x['is_diff_significant']:
                    return 1
            elif x['signal'] == -1:
                if x['acc_signal'] >= self.buffer_window:
                    if max(past_values) - x['bin_index'] <= 1:
                        return -1
                if x['is_diff_significant']:
                    return -1
            return 0

        df[self.col_new] = df.apply(_func, df=df.copy(), axis=1)

        return df
