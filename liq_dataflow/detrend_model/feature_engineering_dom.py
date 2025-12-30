import pandas as pd
import numpy as np


def cal_direction(df, col_v='risk_priority_number', col_new='rpn_direction', threshold=0):
    col_prev = f'{col_v}_prev'
    df[col_prev] = df[col_v].shift(1)
    def func(x):
        if x[col_prev] - x[col_v] > threshold:
            return -1
        elif x[col_v] - x[col_prev] > threshold:
            return 1
        return 0
    df[col_new] = df.apply(func, axis=1)
    df = df.drop([col_prev], axis=1)
    return df

# Usage
# df_direction = cal_direction(df, 'risk_priority_number', 'rpn_direction')
# df_direction = cal_direction(df, 'diff_ls_cwt_kf', 'diff_ls_direction')


def cal_beta(df, col_v='diff_ls_cwt_kf', col_new='diff_beta', window_size=3):
    # Calculate rolling regression coefficients
    sum_y = df[col_v].rolling(window=window_size, min_periods=window_size).sum()
    sum_xy = df[col_v].rolling(window=window_size, min_periods=window_size).apply(
        lambda x: np.dot(x, np.arange(window_size)), raw=True
    )

    # Compute regression coefficients (slopes)
    numerator = window_size * sum_xy - (window_size * (window_size - 1) / 2) * sum_y
    denominator = (window_size ** 2 * (window_size ** 2 - 1)) / 12
    df[col_new] = numerator / denominator

    return df

# Usage
# df = cal_beta(df, 'diff_ls_cwt_kf', 'diff_beta_long', 10)
# df = cal_beta(df, 'diff_ls_cwt_kf', 'diff_beta_short', 3)


def cal_speed(df, col_v='risk_priority_number', col_dir='rpn_direction', col_new='rpn_speed', window_size=3):
    speeds = []

    for i, row in df.iterrows():
        rpn = row[col_v]
        x = 0
        prev_idx = i

        if row[col_dir] <= 0:
            while prev_idx > 0:
                prev_idx -= 1
                if df.at[prev_idx, col_v] < df.at[prev_idx + 1, col_v]:
                    break
                x += 1
                if x >= window_size:
                    break
        else:
            while prev_idx > 0:
                prev_idx -= 1
                if df.at[prev_idx, col_v] > df.at[prev_idx + 1, col_v]:
                    break
                x += 1
                if x >= window_size:
                    break

        speed = np.abs(df.at[prev_idx + 1, col_v] - rpn) / x
        speeds.append(speed)

    df[col_new] = speeds
    return df


# Usage
# df_speed = cal_speed(df, 'risk_priority_number', 'rpn_speed', 6)
# df_speed = cal_speed(df, 'diff_ls_cwt_kf', 'diff_ls_speed', 6)

def cal_continuous_trend(arr_num):

    direction = 0
    # Remove neighboring duplicates
    arr_num_unique = list()
    for num in arr_num:
        if not arr_num_unique or num != arr_num_unique[-1]:
            arr_num_unique.append(num)
    arr_num = arr_num_unique.copy()

    if len(arr_num) < 2:
        return (0, 0, 0)

    last_num = arr_num[-1]
    prev_num = arr_num[-2]
    if last_num < prev_num:
        direction = -1
    elif last_num > prev_num:
        direction = 1

    tmp_list = [last_num]
    var = 0
    n_turn = 0
    if direction == -1:
        for num in reversed(arr_num[:-1]):
            max_num = max(tmp_list)
            if num > tmp_list[-1]:
                tmp_list.append(num)
            elif num >= max_num - 1:
                tmp_list.append(num)
                if tmp_list.count(max_num) == 1:
                    n_turn += 1
            else:
                break
        var = last_num - max(tmp_list)
    elif direction == 1:
        for num in reversed(arr_num[:-1]):
            if num < tmp_list[-1]:
                tmp_list.append(num)
            elif num <= min(tmp_list) + 1:
                tmp_list.append(num)
                n_turn += 1
            else:
                break
        var = last_num - min(tmp_list)

    return (var, n_turn-2, direction)


def cal_momentum(df, col_index='bin_index', col_mm='bin_momentum', col_turn='bin_turn', col_directoin='bin_mm_direction'):
    """
    Calculate Bin Variation Momentum
    :param df: features, bin_index
    :return:
    """
    df = df.copy()
    df['time'] = pd.to_datetime(df['time'])
    df[col_directoin] = 0
    df[col_mm] = 0

    window_size = 24 * 30
    df['bin_index_window'] = [df[col_index].iloc[max(0, i - window_size):i].tolist() for i in range(len(df))]

    df['bin_var_turn_dir'] = df['bin_index_window'].apply(lambda x: cal_continuous_trend(x))
    df[[col_mm, col_turn, col_directoin]] = df['bin_var_turn_dir'].apply(pd.Series)
    df = df.drop(columns=['bin_var_turn_dir', 'bin_index_window'])

    return df

# Usage
# df = cal_momentum(df, 'bin_index', 'bin_momentum', 'bin_turn', 'bin_mm_direction')


def cal_prev_rpn_same_index(df, col_rpn='risk_priority_number', col_index='bin_index', col_new='rpn_prev'):
    df = df.copy()
    df[col_new] = df[col_rpn].apply(lambda x: [x])
    for i in range(1, len(df)):
        if df.loc[i, col_index] == df.loc[i - 1, col_index]:  # Check if index matches previous
            df.at[i, col_new] = df.at[i - 1, col_new] + [df.at[i - 1, col_rpn]]
    return df

# Usage
# df = cal_prev_rpn_same_index(df, 'risk_priority_number', 'bin_index', 'rpn_prev')

def _cal_dominance_rpn(bin_index, bin_momentum, bin_turn, rpn_beta, arr_rpn_prev, thr_rpn_beta_pos, thr_rpn_beta_neg):
    if bin_index == 0:
        return 1
    if bin_index == 8:
        return -1

    if bin_turn == 0:
        n_trend_sell = 9
        n_trend_buy = -1
    else:
        n_trend_sell = 10
        n_trend_buy = -2

    condition_sell_trend = (bin_index >= 5 and (bin_momentum + bin_index) >= n_trend_sell) or (bin_index == 7 and bin_momentum >= 1)
    condition_sell_edge = len(arr_rpn_prev) >= 3 and arr_rpn_prev[-1] - arr_rpn_prev[0] < -0.02
    beta_rise = (rpn_beta >= thr_rpn_beta_neg)
    sell_edge = (bin_index == 5)

    condition_buy_trend = (bin_index <= 3 and (bin_momentum + bin_index) <= n_trend_buy) or (bin_index == 1 and bin_momentum <= -1)
    condition_buy_edge = len(arr_rpn_prev) >= 5 and arr_rpn_prev[-1] - arr_rpn_prev[0] < 0.02
    beta_decline = (rpn_beta <= thr_rpn_beta_pos)
    buy_edge = (bin_index == 3)

    #if condition_sell_trend and beta_rise:
    if condition_sell_trend:
        if sell_edge:
            if condition_sell_edge:
                return -1
        else:
            return -1
    #if condition_buy_trend and beta_decline:
    if condition_buy_trend:
        if buy_edge:
            if condition_buy_edge:
                return 1
        else:
            return 1

    return 0

def cal_dominance_rpn(df, col_rpn='risk_priority_number', col_index='bin_index', col_dom='dominance_rpn'):
    df = df.copy()
    df[col_dom] = 0

    df = cal_direction(df, col_rpn, 'rpn_direction', 0)
    df = cal_speed(df, col_rpn,
                   'rpn_direction', 'rpn_speed', 3)
    print(f"[INFO] speed {df['rpn_speed'].quantile(0.05)}")
    df = cal_direction(df, col_rpn, 'rpn_direction', df['rpn_speed'].quantile(0.05))

    df = cal_momentum(df, col_index,'bin_momentum', 'bin_turn', 'bin_mm_direction')
    df = cal_beta(df, col_rpn, 'rpn_beta_24', 8)
    df = cal_prev_rpn_same_index(df, 'risk_priority_number', 'bin_index', 'rpn_prev')
    thr_rpn_beta_pos = df[df['rpn_beta_24'] >= 0]['rpn_beta_24'].quantile(0.25)
    thr_rpn_beta_neg = df[df['rpn_beta_24'] <= 0]['rpn_beta_24'].quantile(0.75)

    def _func_rpn(x):
        bin_index = x['bin_index']
        bin_momentum = x['bin_momentum']
        bin_turn = x['bin_turn']
        rpn_beta = x['rpn_beta_24']
        arr_rpn_prev = x['rpn_prev']
        dominance = _cal_dominance_rpn(bin_index, bin_momentum, bin_turn, rpn_beta, arr_rpn_prev, thr_rpn_beta_pos, thr_rpn_beta_neg)
        return dominance
    df[col_dom] = df.apply(_func_rpn, axis=1)

    return df


def _cal_dominance_diff(dominance_rpn, rpn_bin, diff, thr_diff_pos, thr_diff_neg, thr_diff_pos_base, thr_diff_neg_base):
    dominance = 0

    if diff <= thr_diff_neg and rpn_bin <= 4:
        dominance = 1
    if dominance_rpn == 1 and diff <= thr_diff_neg_base:
        dominance = 1
    if diff >= thr_diff_pos and rpn_bin >= 4:
        dominance = -1
    if dominance_rpn == -1 and diff >= thr_diff_pos_base:
        dominance = -1
    return dominance

def cal_dominance(df, col_rpn='risk_priority_number', col_index='bin_index', col_diff='diff_ls_cwt_kf', col_dom='dominance'):
    df = cal_dominance_rpn(df, col_rpn, col_index, 'dominance_rpn')

    df = cal_beta(df, col_diff, 'diff_beta_long', 10)
    df = cal_beta(df, col_diff, 'diff_beta_8', 8)
    df = cal_variation(df, col_diff, 'diff_beta_long', 'max_variation_diff')

    df['thr_diff_pos'] = df[col_diff].rolling(window=365 * 24, min_periods=1).quantile(0.8)
    df['thr_diff_neg'] = df[col_diff].rolling(window=365 * 24, min_periods=1).quantile(0.2)

    df['thr_diff_pos_base'] = df[col_diff].rolling(window=365 * 24, min_periods=1).quantile(0.6)
    df['thr_diff_neg_base'] = df[col_diff].rolling(window=365 * 24, min_periods=1).quantile(0.3)

    def _func_diff(x):
        diff = x[col_diff]
        thr_diff_pos = x['thr_diff_pos']
        thr_diff_neg = x['thr_diff_neg']
        thr_diff_pos_base = x['thr_diff_pos_base']
        thr_diff_neg_base = x['thr_diff_neg_base']
        rpn_bin = x['bin_index']
        dominance_rpn = x['dominance_rpn']
        dom = _cal_dominance_diff(dominance_rpn, rpn_bin, diff, thr_diff_pos, thr_diff_neg,
                                  thr_diff_pos_base, thr_diff_neg_base)
        return dom

    df[col_dom] = df.apply(_func_diff, axis=1)
    return df


def calculate_dominance_duration(df):
    # Create a copy to avoid modifying the original dataframe
    result = df.copy()
    dominance = result['dominance'].values
    n = len(dominance)
    duration = np.zeros(n, dtype=int)

    current_mode = None  # Will be 1 after -1→0→1 pattern, -1 after 1→0→-1 pattern
    current_count = 0

    # Find the initial non-zero dominance value (if any)
    initial_nonzero = None
    for val in dominance:
        if val != 0:
            initial_nonzero = val
            break

    # Phase 1: Process sequences correctly
    for i in range(n):
        if i > 1:
            # Check for transition patterns
            if dominance[i] == 1 and dominance[i - 1] == 0:
                # Check if there's a -1 before this sequence of 0's
                has_negative_before = False
                for j in range(i - 2, -1, -1):
                    if dominance[j] == -1:
                        has_negative_before = True
                        break
                    if dominance[j] != 0:
                        break

                if has_negative_before:
                    current_mode = 1
                    current_count = 1
                    duration[i] = current_count
                    continue

            elif dominance[i] == -1 and dominance[i - 1] == 0:
                # Check if there's a 1 before this sequence of 0's
                has_positive_before = False
                for j in range(i - 2, -1, -1):
                    if dominance[j] == 1:
                        has_positive_before = True
                        break
                    if dominance[j] != 0:
                        break

                if has_positive_before:
                    current_mode = -1
                    current_count = 1
                    duration[i] = current_count
                    continue

        # If we're in a pattern, increment the count
        if current_mode is not None:
            current_count += 1
            duration[i] = current_count

    # Based on the example pattern and rules, initialize the initial sequences
    if duration[2] == 0 and dominance[2] == -1:
        duration[2] = 1
        for j in range(3, n):
            if duration[j] == 0:
                duration[j] = duration[j - 1] + 1
            else:
                break

    result['dominance_duration_total'] = duration
    return result
def cal_dominance_status(df, col_dom='dominance', col_dom_last='dominance_last',
                         col_dom_dur='dominance_duration', col_dom_total='dominance_duration_total',
                         col_dom_time='dominance_time'):
    """
    Add two columns to the dataframe:

    - dominance_last: last meaningful dominance value based on specified rules
      - if dominance is 0, find the last non zero dominance
      - if dominance is 1 or -1, find the dominance before it changes from 0 to current status
    - dominance_duration: number of hours the current dominance value has persisted
    - dominance_duration_total:
      - if dominance is 0, value is 0
      - if dominance is 1 or -1, value is number of hours since the latest time dominance changed from 0 to 1 or -1
    - dominance_time:
      - if dominance is 0, value is 0
      - if dominance is 1 or -1, how many times dominance changed from 0 to 1 or -1 after latest -1 or 1
    """
    # Create a copy to avoid modifying the original
    result_df = df.copy()

    # Calculate dominance_duration
    # First, identify where dominance changes
    change_points = result_df[col_dom] != result_df[col_dom].shift(1)

    # Create groups of consecutive identical values
    groups = change_points.cumsum()

    # Count records within each group
    result_df[col_dom_dur] = result_df.groupby(groups).cumcount() + 1

    # Calculate dominance_last
    result_df[col_dom_last] = None

    for i in range(len(result_df)):
        current_dominance = result_df.iloc[i][col_dom]

        # Skip first row (no previous data)
        if i == 0:
            continue

        if current_dominance == 0:
            # For dominance=0: find most recent non-zero dominance
            for j in range(i - 1, -1, -1):
                prev_dominance = result_df.iloc[j][col_dom]
                if prev_dominance != 0:
                    result_df.at[i, col_dom_last] = prev_dominance
                    break
        else:
            # For dominance=1 or -1: find most recent different non-zero dominance
            for j in range(i - 1, -1, -1):
                prev_dominance = result_df.iloc[j][col_dom]
                if prev_dominance != current_dominance:
                    if prev_dominance == 0:
                        # Skip zeros when looking for the last meaningful dominance
                        continue
                    else:
                        result_df.at[i, col_dom_last] = prev_dominance
                        break

    # Initialize the new column with zeros
    result_df[col_dom_time] = 0

    # Helper function to detect a transition from 0 to target value
    def is_transition(idx, target_value):
        if idx == 0:  # First row can't be a transition
            return False
        return (result_df.iloc[idx - 1][col_dom] == 0 and
                result_df.iloc[idx][col_dom] == target_value)

    # Process each row
    last_minus_one_idx = -1
    last_plus_one_idx = -1

    # First, identify all transitions from 0 to 1 or 0 to -1
    transitions_to_plus_one = []
    transitions_to_minus_one = []

    for i in range(len(result_df)):
        if is_transition(i, 1):
            transitions_to_plus_one.append(i)
        elif is_transition(i, -1):
            transitions_to_minus_one.append(i)

    # Now process each row to calculate dominance_time
    for i in range(len(result_df)):
        current_dominance = result_df.iloc[i][col_dom]

        # If dominance is 0, keep it as 0
        if current_dominance == 0:
            continue

        # Find the most recent opposite dominance index
        if current_dominance == 1:
            # Look for the most recent -1
            last_opposite_idx = None
            for j in range(i - 1, -1, -1):
                if result_df.iloc[j][col_dom] == -1:
                    last_opposite_idx = j
                    break

            # Count transitions from 0 to 1 after the most recent -1
            if last_opposite_idx is None:
                # No previous -1, count all transitions from start
                count = sum(1 for idx in transitions_to_plus_one if idx <= i)
            else:
                count = sum(1 for idx in transitions_to_plus_one if idx > last_opposite_idx and idx <= i)

        else:  # current_dominance == -1
            # Look for the most recent 1
            last_opposite_idx = None
            for j in range(i - 1, -1, -1):
                if result_df.iloc[j][col_dom] == 1:
                    last_opposite_idx = j
                    break

            # Count transitions from 0 to -1 after the most recent 1
            if last_opposite_idx is None:
                # No previous 1, count all transitions from start
                count = sum(1 for idx in transitions_to_minus_one if idx <= i)
            else:
                count = sum(1 for idx in transitions_to_minus_one if idx > last_opposite_idx and idx <= i)

        result_df.at[i, col_dom_time] = count

    result_df = calculate_dominance_duration(result_df)

    return result_df


# Usage
# df = cal_dominance_status(df, 'dominance', 'dominance_last', 'dominance_duration', 'dominance_duration_total', 'dominance_time')


def cal_inflection_beta(df, col_v1='diff_beta_long', col_v2='diff_beta_short', col_dd='diff_drawdown',
                        col_new='inflection_diff_beta', window_size=3):
    df = df.copy()

    df['max_beta_prev'] = df[col_v1].rolling(window=window_size, min_periods=1).max().shift(1)
    df['min_beta_prev'] = df[col_v1].rolling(window=window_size, min_periods=1).min().shift(1)
    #df['beta_long_prev'] = df[col_v1].shift(1)

    thr_l_pos = df[df[col_v1] > 0][col_v1].quantile(0.05)
    thr_l_neg = df[df[col_v1] < 0][col_v1].quantile(0.95)

    def quantile(x, q):
        x = x.dropna()
        if len(x) > 0:
            return x.quantile(q)
        return np.nan

    df['beta_l_pos'] = df[col_v2].where(df[col_v2] > 0)
    df['thr_beta_l_pos'] = df['beta_l_pos'].rolling(window=365 * 24, min_periods=1).apply(
        lambda x: quantile(x, 0.3), raw=False
    )
    df['beta_l_neg'] = df[col_v1].where(df[col_v2] < 0)
    df['thr_beta_l_neg'] = df['beta_l_neg'].rolling(window=365 * 24, min_periods=1).apply(
        lambda x: quantile(x, 0.7), raw=False
    )
    df.drop(columns=['beta_l_pos', 'beta_l_neg'], inplace=True)

    thr_drawdown = 0

    def func(x):
        if x['min_beta_prev'] <= x['thr_beta_l_neg']:
            if x[col_v1] >= thr_l_neg:
                return 1
            if x[col_v2] >= 0:
                return 1
        if x['max_beta_prev'] >= x['thr_beta_l_pos']:
            if x[col_v1] <= thr_l_pos:
                return -1
            if x[col_v2] <= 0:
                return -1
        return 0

    df[col_new] = df.apply(func, axis=1)
    df = df.drop(columns=['max_beta_prev', 'min_beta_prev'])

    return df

# Usage
# df = cal_inflection_beta(df, 'diff_beta_long', 'diff_beta_short', 'diff_drawdown',
#                         'inflection_diff_beta', 10)


def cal_variation(df, col_v='diff_ls_cwt_kf', col_dir='diff_beta_long', col_new='max_variation_diff'):
    df[col_new] = None
    for i in range(1, len(df)):
        max_diff = 0
        for j in range(i - 1, -1, -1):
            if df.loc[i, col_dir] * df.loc[j, col_dir] >= 0:
                max_diff = max(max_diff, abs(df.loc[i, col_v] - df.loc[j, col_v]))
            else:
                break
        df.loc[i, col_new] = max_diff
    return df


# Usage
# df = cal_variation(df, 'diff_ls_cwt_kf', 'diff_beta_long', 'max_variation_diff')


def cal_drawdown_prev_variation(df, col_v='diff_ls_cwt_kf', col_var='max_variation_diff',
                                col_dd='diff_drawdown', col_var_prev='diff_var_prev',
                                col_beta='diff_beta_short', window_size=3):
    df = df.copy()

    df[col_dd] = 0
    df[col_var_prev] = 0

    df['max_diff'] = df[col_v].rolling(window=window_size).max().shift(1)  # Max of previous 3 rows
    df['min_diff'] = df[col_v].rolling(window=window_size).min().shift(1)  # Min of previous 3 rows

    df[col_dd] = np.where(
        df[col_beta] <= 0,
        df['max_diff'] - df[col_v],  # If direction is -1, use max_diff
        df[col_v] - df['min_diff']  # If direction is 1, use min_diff
    )

    df[col_var_prev] = np.where(
        df[col_beta] <= 0,
        df[col_var].shift(1).where(df[col_v].shift(1) == df['max_diff']).ffill(),  # Match max_diff
        df[col_var].shift(1).where(df[col_v].shift(1) == df['min_diff']).ffill()  # Match min_diff
    )

    df.drop(columns=['max_diff', 'min_diff'], inplace=True)

    return df

# Usage
# df = cal_drawdown_prev_variation(df, 'diff_ls_cwt_kf', 'max_variation_diff' ,'diff_drawdown', 'diff_var_prev', 'diff_beta_short', 3)


def cal_ceiling_bottom(inflection_diff_beta, diff, fll, fsl,
                       bin_index, var_diff,
                       dominance, dominance_last, dominance_duration_total, dominance_time,
                       thr_fll, thr_fsl, thr_diff_pos, thr_diff_neg,
                       thr_diff_var, thr_diff_var_base):
    """
    diff_ls, extreme low, upward inflection, decline quickly, then increase toward 0 >> hit ceiling
    diff_ls, extreme high, downward inflection, increase quickly, then decline toward 0 >> hit bottom
    """
    # capture ceiling
    # necessary condition
    # downward inflection, has entered into bull for some time, current is bull
    # optional condition
    # diff is extreme
    # diff is low
    # enter into bull for a long time, bull will end soon
    # duration time larger than 3, enter into bear many times
    # var_diff is high
    upward_inflection = inflection_diff_beta == 1
    in_bull = (dominance_last == 1 and dominance_duration_total >= 24*2) or dominance_duration_total >= 24 * 3
    bull_current = bin_index <= 1 or dominance == 1
    in_bull_long = dominance_duration_total >= 24*5 or dominance_time >= 3
    low_diff = diff <= thr_diff_neg
    large_var = False if var_diff is None or (isinstance(var_diff, (float, np.number)) and np.isnan(var_diff)) else var_diff >= thr_diff_var
    if upward_inflection and in_bull and bull_current:
        return -1
        # if in_bull_long:
        #     return -1

    # capture bottom
    # necessary condition
    # downward inflection, has entered into bear for some time,
    # optional condition
    # fll is extreme
    # fll is high, diff is high
    # enter into bear for a long time, bear will end soon
    # duration time larger than 3, enter into bear many times
    # var_diff is high
    downward_inflection = inflection_diff_beta == -1
    in_bear =(dominance_last == -1 or dominance_duration_total >= 48)
    in_bear_long = dominance_duration_total >= 24 * 5 or dominance_time >= 3
    bear_current = (bin_index >= 7 or dominance == -1)

    high_diff = diff >= thr_diff_pos
    high_fll = fll >= thr_fll

    if downward_inflection and in_bear:
        if high_diff:
            if high_fll:
                return 1
            if in_bear_long:
                return 1
        if bear_current and dominance_duration_total >= 24*10:
            if diff >= 1:
                return 1
    return 0


def find_non_zero_index(window):
    reversed_window = window[::-1]
    for index in reversed_window:
        if index != 0:
            return index
    return 0


def remove_duplicates(df, col_v, window_size):
    df = df.copy()
    df['tmp'] = df[col_v]
    for i in range(len(df)):
        if df.loc[i, col_v] != 0:
            past_records = df.iloc[max(0, i - window_size):i]
            if (past_records['tmp'] == df.loc[i, col_v]).any():
                df.loc[i, col_v] = 0
    df.drop(columns=['tmp'], inplace=True)
    return df


def cal_hit_ceiling_bottom(df, col_dom='dominance', col_index='bin_index', col_diff='diff_ls_cwt_kf',
                           col_fll='fll_cwt_kf', col_fsl='fsl_cwt_kf',
                           col_new='hit_ceiling_bottom'):
    df = df.copy()

    df = cal_dominance_status(df, 'dominance', 'dominance_last',
                              'dominance_duration', 'dominance_duration_total',
                              'dominance_time')
    df['fll_rolling_high'] = df[col_fll].rolling(window=365 * 24, min_periods=1).quantile(0.8)
    df['fsl_rolling_high'] = df[col_fsl].rolling(window=365 * 24, min_periods=1).quantile(0.8)
    df['thr_diff_var'] = df['thr_diff_pos'] - df['thr_diff_neg']

    df = cal_beta(df, col_diff, 'diff_beta_long', 8)
    df = cal_beta(df, col_diff, 'diff_beta_short', 3)
    df = cal_beta(df, col_diff, 'diff_beta_24', 24)
    df = cal_drawdown_prev_variation(df, col_diff, 'max_variation_diff',
                                     'diff_drawdown', 'diff_var_prev',
                                     'diff_beta_short', 3)
    df = cal_inflection_beta(df, 'diff_beta_long', 'diff_beta_short',
                             'diff_drawdown',   'inflection_diff_beta', 4)


    # Apply rolling window and custom function
    window_size = 10
    df['dominance_past'] = (
        df[col_dom]
        .rolling(window=window_size, min_periods=1)
        .apply(find_non_zero_index, raw=False)
    )

    def _func(x):
        inflection_diff_beta = x['inflection_diff_beta']
        dominance = x['dominance_past']
        dominance_last = x['dominance_last']
        dominance_time = x['dominance_time']
        dominance_duration_total = x['dominance_duration_total']
        diff = x[col_diff]
        fll = x[col_fll]
        fsl = x[col_fsl]
        thr_fll = x['fll_rolling_high']
        thr_fsl = x['fsl_rolling_high']
        thr_diff_pos = x['thr_diff_pos']
        thr_diff_neg = x['thr_diff_neg']
        thr_diff_var = x['thr_diff_var']

        var_diff = x['max_variation_diff']
        bin_index = x[col_index]
        thr_diff_var_base = 0.4
        ceiling_bottom = cal_ceiling_bottom(inflection_diff_beta, diff, fll, fsl,
                                            bin_index, var_diff,
                                            dominance, dominance_last, dominance_duration_total, dominance_time,
                                            thr_fll, thr_fsl, thr_diff_pos, thr_diff_neg,
                                            thr_diff_var, thr_diff_var_base)
        return ceiling_bottom

    df[col_new] = df.apply(_func, axis=1)
    df = remove_duplicates(df, col_new, 3)

    return df

# Usage
# df = cal_hit_ceiling_bottom(df, 'dominance', 'risk_priority_number', 'diff_ls_cwt_kf', 'fll_cwt_kf', 'fsl_cwt_kf', 'hit_ceiling_bottom')


def cal_reverse_variation(row, df, col_diff='diff_ls_cwt_kf'):
    thr_var = 0.2
    past_records = df.iloc[max(0, row.name - 7):row.name + 1]
    signal_ceiling = past_records[past_records['hit_ceiling_bottom'] == -1]
    if not signal_ceiling.empty:
        diff_ceiling = signal_ceiling[col_diff].values[0]
        if row[col_diff] <= diff_ceiling - thr_var:
            return 1
    signal_bottom = past_records[past_records['hit_ceiling_bottom'] == 1]
    if not signal_bottom.empty:
        diff_bottom = signal_bottom[col_diff].values[0]
        if row[col_diff] >= diff_bottom + thr_var:
            return -1
    return 0


def cal_reverse_ceiling_bottom(df, col_cb='hit_ceiling_bottom', col_beta='diff_beta_8', col_diff='diff_ls_cwt_kf', col_new='reverse_ceiling_bottom', window_size=8):
    thr_beta_pos = df[df[col_beta] >= 0][col_beta].quantile(0.4)
    thr_beta_neg = df[df[col_beta] <= 0][col_beta].quantile(0.6)
    df['ceiling_bottom_prev'] = df[col_cb].shift(window_size)

    def _func(x):
        if x['ceiling_bottom_prev'] > 0:
            if x[col_beta] >= thr_beta_pos:
                return x['ceiling_bottom_prev'] * (-1)
        if x['ceiling_bottom_prev'] < 0:
            if x[col_beta] <= thr_beta_neg:
                return x['ceiling_bottom_prev'] * (-1)
        return 0
    df[col_new] = df.apply(_func, axis=1)
    df[col_new] = df.apply(lambda row: cal_reverse_variation(row, df), axis=1)

    thr_diff_pos = df[df[col_diff] >= 0][col_diff].quantile(0.9)
    thr_diff_neg = df[df[col_diff] <= 0][col_diff].quantile(0.1)
    def _func2(x):
        if x[col_new] == -1 and x[col_diff] >= thr_diff_pos:
            return 0
        if x[col_new] == 1 and x[col_diff] <= thr_diff_neg:
            return 0
        return x[col_new]

    df[col_new] = df.apply(_func2, axis=1)
    df = remove_duplicates(df, col_new, 3)

    df.drop(columns=['ceiling_bottom_prev'], inplace=True)

    return df

# Usage
# df = cal_reverse_ceiling_bottom(df, 'hit_ceiling_bottom', 'diff_beta_8', 'reverse_ceiling_bottom', 8)


def classify_dominance(df, col_dom='dominance'):
    """
    Classify Signal
    :param df:
    :return:
    """
    df = df.copy()
    df['time'] = pd.to_datetime(df['time'])
    df['dominance_prev'] = df[col_dom].shift(1)

    def func(x):
        if x[col_dom] == -1:
            return 'Bear'
        elif x[col_dom] == 1:
            return 'Bull'
        else:
            return 'Congestion'

    df['dominance_class'] = df.apply(func, axis=1)

    def func1(x):
        if x[col_dom] == -1 and x['dominance_prev'] == -1:
            return 1
        if x[col_dom] == 1 and x['dominance_prev'] == 1:
            return 1
        return 0

    df['is_keep'] = df.apply(func1, axis=1)

    df['is_strengthen'] = 0
    def func2(x):
        if x['dominance_class'] == 'Bull':
            if x['dominance_last'] == 1:
                return 1
        elif x['dominance_class'] == 'Bear':
            if x['dominance_last'] == -1:
                return 1
        else:
            return 0

    df['is_strengthen'] = df.apply(func2, axis=1)
    return df

# Usage
# df_dominance_class = classify_dominance(df, 'dominance')
