
#
# def cal_hit_ceiling_bottom_orig(df, col_new='hit_ceiling_bottom', n_std=1):
#     df = df.copy()
#
#     df = cal_last_dominance(df, 'dominance')
#
#     df = cal_inflection(df, 'diff_ls_direction', 'diff_inflection')
#     df = cal_direction_cache(df, 'diff_ls_cwt_kf', 'diff_direction_cache', 5)
#     df = cal_inflection_cache(df, 'diff_direction_cache', 'diff_inflection',
#                               'diff_inflection_cache', 10)
#
#     df = cal_continuous_variation(df, 'diff_ls_cwt_kf', 'diff_ls_direction', 'max_variation_diff')
#     var_threshold = 1
#     print(f"[INFO] var_threshold {df['max_variation_diff'].quantile(0.5)}")
#
#     df_segment_rolling_bound = cal_seg_rolling_bound(df, 'dominance', 'diff_ls_cwt_kf',
#                                    'diff_ls_seg_mean', 'diff_ls_seg_std',
#                                    'diff_ls_seg_upper', 'diff_ls_seg_lower', n_std)
#
#     df_speed = cal_speed(df_segment_rolling_bound, 'diff_ls_cwt_kf', 'diff_ls_direction',
#                          'diff_ls_speed', 3)
#
#     df_rapid = cal_is_rapid(df_speed, 'diff_ls_speed', 'diff_ls_direction',
#                          'is_rapid_diff_ls', 0.5)
#
#     threshold_high = df_rapid[df_rapid['diff_ls_cwt_kf']>=0]['diff_ls_cwt_kf'].quantile(0.3)
#     threshold_low = df_rapid[df_rapid['diff_ls_cwt_kf']<=0]['diff_ls_cwt_kf'].quantile(0.7)
#     print(f'[INFO] threshold_high {threshold_high}, threshold_low {threshold_low}')
#
#     df_rapid['is_rapid_diff_ls_prev'] = df_rapid['is_rapid_diff_ls'].shift(1)
#     df_rapid['diff_ls_direction_prev'] = df_rapid['diff_ls_direction'].shift(1)
#     df_rapid['diff_ls_cwt_kf_prev'] = df_rapid['diff_ls_cwt_kf'].shift(1)
#
#     df_rapid['max_variation_diff_prev'] = df_rapid['max_variation_diff'].rolling(window=5, min_periods=5).max().shift(1)
#
#     def func(x):
#         # diff_ls, extreme low, upward inflection, decline quickly, then increase toward 0 >> hit ceiling
#         # diff_ls, extreme high, downward inflection, increase quickly, then decline toward 0 >> hit bottom
#         if x['diff_inflection_cache'] == 1:
#             if x['diff_ls_cwt_kf'] <= threshold_low or x['max_variation_diff_prev'] >= var_threshold:
#                 return -1
#         if x['diff_inflection_cache'] == -1:
#             if x['diff_ls_cwt_kf'] >= threshold_high or x['max_variation_diff_prev'] >= var_threshold:
#                 return 1
#         #
#         #
#         # if x['dominance_last'] == -1:
#         #     if x['diff_inflection_cache'] == 1:
#         #         if x['diff_ls_cwt_kf'] <= threshold_low or x['max_variation_diff_prev'] >= var_threshold:
#         #             return -1
#         #     if x['diff_inflection_cache'] == -1:
#         #         if x['diff_ls_cwt_kf'] >= threshold_high or x['max_variation_diff_prev'] >= var_threshold:
#         #             return 1
#         #
#         # if x['dominance'] == -1:
#         #     if x['diff_inflection_cache'] == -1:
#         #         if x['diff_ls_cwt_kf'] >= threshold_high or x['max_variation_diff_prev'] >= var_threshold:
#         #             return 1
#         #
#         # if x['dominance_last'] == 1:
#         #     if x['diff_inflection_cache'] == 1:
#         #         if x['diff_ls_cwt_kf'] <= threshold_low or x['max_variation_diff_prev'] >= var_threshold:
#         #             return -1
#         #     if x['diff_inflection_cache'] == -1:
#         #         if x['diff_ls_cwt_kf'] >= threshold_high or x['max_variation_diff_prev'] >= var_threshold:
#         #             return 1
#         #
#         # if x['dominance'] == 1:
#         #     if x['diff_inflection_cache'] == 1:
#         #         if x['diff_ls_cwt_kf'] <= threshold_low or x['max_variation_diff_prev'] >= var_threshold:
#         #             return -1
#
#         return 0
#
#     df_rapid[col_new] = df_rapid.apply(func, axis=1)
#
#
#
#     df_rapid['diff_ls_speed_orig'] = df_rapid['diff_ls_speed'] * df_rapid['diff_ls_direction']
#     df_rapid = cal_direction(df_rapid, 'diff_ls_speed_orig', 'diff_speed_direction', 0)
#     df_rapid = cal_seg_rolling_bound(df_rapid, 'diff_ls_direction', 'diff_ls_speed_orig',
#                                                      'diff_speed_seg_mean', 'diff_speed_seg_std',
#                                                      'diff_speed_seg_upper', 'diff_speed_seg_lower', 0.5)
#     df_rapid['diff_ls_speed_orig_prev'] = df_rapid['diff_ls_speed_orig'].shift(1)
#     std_pos = df_rapid[df_rapid['diff_ls_direction'] > 0]['diff_ls_speed'].std()
#     std_neg = df_rapid[df_rapid['diff_ls_direction'] < 0]['diff_ls_speed'].std()
#     print(f"[INFO] speed std {std_pos} {std_neg}")
#     #std_threshold = 0.02
#
#     # Identify changes in direction
#     # df_rapid['group'] = (df_rapid['diff_speed_direction'] != df_rapid['diff_speed_direction'].shift()).cumsum()
#     # df_rapid['acc_diff_speed_direction'] = df_rapid.groupby('group').cumcount() + 1
#     # df_rapid.drop(columns=['group'], inplace=True)
#     threshold_high = df_rapid[df_rapid['diff_ls_cwt_kf'] >= 0]['diff_ls_cwt_kf'].quantile(0.2)
#     threshold_low = df_rapid[df_rapid['diff_ls_cwt_kf'] <= 0]['diff_ls_cwt_kf'].quantile(0.8)
#     print(f'[INFO] threshold_high diff_ls_speed {threshold_high}, threshold_low {threshold_low}')
#     rpn_speed_threshold_low = df_rapid['rpn_speed'].quantile(0.3)
#     def func2(x):
#         if x['diff_ls_direction'] > 0 and x['diff_speed_direction'] < 0 and x['diff_speed_seg_std'] >= std_pos * 0.2:
#             if x['diff_ls_speed_orig'] <= x['diff_speed_seg_lower']:
#                 return 1
#         if x['diff_ls_direction'] < 0 and x['diff_speed_direction'] > 0 and x['diff_speed_seg_std'] >= std_neg * 0.15:
#             if x['diff_ls_speed_orig'] >= x['diff_speed_seg_upper']:
#                 return -1
#         return 0
#
#     #df_rapid[col_new] = df_rapid.apply(func2, axis=1)
#
#     return df_rapid



#
# def cal_momentum(df, col_index='bin_index', col_mm='bin_momentum', col_directoin='bin_mm_direction', is_sub=False):
#     """
#     Calculate Bin Variation Momentum
#     :param df: features, bin_index
#     :return:
#     """
#     df = df.copy()
#     df['time'] = pd.to_datetime(df['time'])
#     df[col_directoin] = 0
#
#     for i in range(len(df)):
#         origin_rpn = df.loc[i, col_index]
#         current_rpn = df.loc[i, col_index]
#         temp_list = [origin_rpn]
#         direction = 0
#
#         for j in range(i - 1, -1, -1):
#             if df.loc[j, col_index] != current_rpn:
#                 current_rpn = df.loc[j, col_index]
#                 temp_list.append(current_rpn)
#                 if direction == 0:
#                     direction = validate_order(temp_list, is_sub)
#                 if validate_order(temp_list, is_sub) == 0:
#                     temp_list = temp_list[:-1]
#                     break
#         df.loc[i, col_directoin] = direction * (-1)
#         if direction == -1:
#             momentum = origin_rpn - min(temp_list)
#         else:
#             momentum = origin_rpn - max(temp_list)
#         df.loc[i, col_mm] = momentum
#
#     return df

# Usage
# df_momentum = cal_momentum(df, 'bin_index', 'bin_momentum', 'bin_turn', 'bin_mm_direction')
# df_momentum = cal_momentum(df_momentum, col_index='sub_bin_index', col_mm='sub_bin_momentum', col_directoin='sub_bin_mm_direction')


# def validate_order(nums, is_sub=False):
#     """
#     Validate the order of variation of bin index
#     1  out of order is acceptable
#     :param nums: a list of bin index integer
#     :return: 1 ascending, -1 descending, 0 no order
#     """
#     if len(nums) <= 2:
#         if nums[1] >= nums[0]:
#             return 1
#         else:
#             return -1
#
#     if is_sub:
#         if -1 in nums:
#             return 0
#         if all(nums[i] <= nums[i + 1] for i in range(len(nums) - 1)):
#             return 1
#         elif all(nums[i] >= nums[i + 1] for i in range(len(nums) - 1)):
#             return -1
#         else:
#             return 0
#
#     differences = [nums[i + 1] - nums[i] for i in range(len(nums) - 1)]
#
#     # Check for valid non-decreasing order with corrections
#     valid_incr = True
#     i = 0
#     while i < len(differences):
#         if differences[i] == -1:
#             if i == len(differences) - 1:
#                 valid_incr = False
#                 break
#             if differences[i + 1] != 1:
#                 valid_incr = False
#                 break
#             i += 2  # Skip the next element as it's part of the correction
#         else:
#             i += 1
#
#     # Check for valid non-increasing order with corrections
#     valid_decr = True
#     i = 0
#     while i < len(differences):
#         if differences[i] == 1:
#             if i == len(differences) - 1:
#                 valid_decr = False
#                 break
#             if differences[i + 1] != -1:
#                 valid_decr = False
#                 break
#             i += 2  # Skip the next element as it's part of the correction
#         else:
#             i += 1
#
#     if valid_incr:
#         return 1
#     if valid_decr:
#         return -1
#     return 0



#
# def cal_sub_dominance(df, col_index='sub_bin_index', col_mm='sub_bin_momentum', col_dom='sub_dominance'):
#     """
#     Set Signal Rule For Momentum
#     rpn bin_index
#     0,1,2: trend, rise
#     6,7,8: trend, decline
#     3,4,5: congestion
#     rpn leave 2 from 0
#     fsl dominant period over, rising trend to congestion
#     sell
#
#     rpn leave 6 from 8
#     fll dominant period over, declining trend to congestion
#     buy
#
#     rpn goto 6 from area lower than 2
#     fll dominant period start, congestion to declining trend
#     sell
#
#     rpn goto 2 from area higher than 6
#     short liquidation dominant
#     fsl dominant period start, congestion to rising trend
#     buy
#
#     :param df:
#     :return:
#     """
#     df = df.copy()
#
#     df_momentum = cal_momentum(df, 'sub_bin_index',
#                                'sub_bin_momentum', 'sub_bin_mm_direction', True)
#     def func(x):
#         if x[col_index] == -1:
#             return 0
#         if x[col_mm] >= 3:
#             if x[col_index] >= 4:
#                 return -1
#         if x[col_mm] <= -3:
#             if x[col_index] <= 4:
#                 return 1
#
#         return 0
#
#     df_momentum[col_dom] = df_momentum.apply(func, axis=1)
#     return df_momentum

# Usage
# df_dominance_sub = cal_sub_dominance(df, 'sub_bin_index', 'sub_bin_momentum', 'sub_dominance')


#
# def cal_dominance_vanish_reverse(df, col_new='dominance_vanish_reverse'):
#     df = df.copy()
#     df['diff_ls_cwt_kf_prev'] = df['diff_ls_cwt_kf'].shift(1)
#     df['rpn_prev'] = df['risk_priority_number'].shift(1)
#     df['bin_momentum_prev'] = df['bin_momentum'].shift(1)
#
#     def func(x):
#         if x['dominance'] != 0:
#             return 0
#         if x['dominance_last'] == 1 and x['rpn_direction'] == -1:
#             if x['bin_momentum'] == -1 and x['bin_momentum_prev'] > -1:
#                 return 1
#         if x['dominance'] == 0 and x['dominance_last'] == -1 and x['rpn_direction'] == 1:
#             if x['bin_momentum'] >= 1 and x['bin_momentum_prev'] < 1:
#                 return -1
#         return 0
#
#     df[col_new] = df.apply(func, axis=1)
#
#     df = df.drop(['rpn_prev'], axis=1)
#     df = df.drop(['diff_ls_cwt_kf_prev'], axis=1)
#
#     return df

#
# def cal_is_rapid(df, col_v='diff_ls_speed', col_dir='diff_ls_direction',
#                      col_new='is_rapid_diff_ls', threshold_q=0.8):
#     threshold = df[col_v].quantile(threshold_q)
#     # diff_ls_cwt_kf
#     def func(x):
#         if x[col_v] >= threshold:
#             if x[col_dir] == -1:
#                 return -1
#             if x[col_dir] == 1:
#                 return 1
#         return 0
#
#     df[col_new] = df.apply(func, axis=1)
#     return df
#
# # df_rapid = cal_is_rapid(df, 'rpn_speed', 'rpn_direction',
# #                      'is_rapid_rpn', 0.8)
# # df_rapid = cal_is_rapid(df, 'diff_ls_speed', 'diff_ls_direction',
# #                      'is_rapid_diff_ls', 0.8)
#
# def cal_dominance_vanish(df, col_new='dominance_vanish'):
#     df = df.copy()
#
#     df_rpn_seg_rolling_bound = cal_seg_rolling_bound(df, 'dominance', 'risk_priority_number',
#                               'rpn_seg_mean', 'rpn_seg_std',
#                            'rpn_seg_upper', 'rpn_seg_lower', 0.5)
#
#     df_rapid = cal_is_rapid(df_rpn_seg_rolling_bound, 'rpn_speed', 'rpn_direction',
#                          'is_rapid_rpn', 0.7)
#
#     n_std = 0
#     def _func(dominance, dominance_last, bin_momentum, is_rapid_rpn, diff_ls_cwt_kf):
#         # bull, rpn increase rapidly, bull vanish >> sell
#         # bear, rpn increase rapidly, bear vanish >> buy
#         if dominance != 0:
#             return 0
#         if dominance_last == 1:
#             if bin_momentum >= 1:
#                 if is_rapid_rpn == 1:
#                     return -1
#         if dominance_last == -1:
#             if bin_momentum <= -1 and diff_ls_cwt_kf <= 0:
#                 if is_rapid_rpn == -1:
#                     return 1
#         return 0
#
#     df_rapid[col_new] = 0
#
#     for i in range(1, len(df_rapid)):
#         dominance = df_rapid.loc[i, 'dominance']
#         dominance_last = df_rapid.loc[i, 'dominance_last']
#         bin_momentum = df_rapid.loc[i, 'bin_momentum']
#         is_rapid_rpn = df_rapid.loc[i, 'is_rapid_rpn']
#         diff_ls_cwt_kf = df_rapid.loc[i, 'diff_ls_cwt_kf']
#         rpn_direction = df_rapid.loc[i, 'rpn_direction']
#
#         vanish = _func(dominance, dominance_last, bin_momentum, is_rapid_rpn, diff_ls_cwt_kf)
#         if vanish != 0:
#             for j in range(i-1, -1, -1):
#                 if df_rapid.loc[j, 'dominance'] != 0 or df_rapid.loc[j, 'rpn_direction'] != rpn_direction:
#                     break
#                 if df_rapid.loc[j, 'hit_ceiling_bottom'] != 0 and df_rapid.loc[j, 'hit_ceiling_bottom'] != vanish:
#                     break
#                 if df_rapid.loc[j, 'dominance_vanish_reverse'] != 0 and df_rapid.loc[j, 'dominance_vanish_reverse'] != vanish:
#                     break
#                 if df_rapid.loc[j, col_new] != 0 and df_rapid.loc[j, col_new] == vanish:
#                     vanish = 0
#                     break
#         df_rapid.loc[i, col_new] = vanish
#
#     return df_rapid

#
# def cal_inflection(df, col_v='diff_ls_direction', col_new='diff_inflection'):
#     df = df.copy()
#     df[col_new] = 0
#     # Upward inflection: current direction = 1 and previous = -1
#     up_mask = (df[col_v] == 1) & (df[col_v].shift(1) < 1)
#     # Downward inflection: current direction = -1 and previous = 1
#     down_mask = (df[col_v] == -1) & (df[col_v].shift(1) > -1)
#
#     # Apply the masks
#     df.loc[up_mask, col_new] = 1
#     df.loc[down_mask, col_new] = -1
#
#     return df

# usage
# df = cal_inflection(df, 'diff_ls_direction', 'diff_inflection')

#
# def cal_seg_rolling_bound(df, col_idx='dominance', col_v='risk_priority_number',
#                           col_mean='rpn_seg_mean', col_std='rpn_seg_std',
#                           col_upper='rpn_seg_upper', col_lower='rpn_seg_lower', n_std=0.5):
#     """
#     Calculate the rolling mean +/ n * std in each dominance segment
#     as upper and lower bounds
#     """
#     df = df.copy()
#     # Identify continuous segments where dominance is either -1 or 1
#     df['segment'] = (df[col_idx] != df[col_idx].shift()).cumsum()
#
#     df[col_mean] = np.nan
#     df[col_std] = np.nan
#     df[col_upper] = np.nan
#     df[col_lower] = np.nan
#
#     for segment, group in df.groupby('segment'):
#         rolling_mean = group[col_v].expanding().mean()
#         rolling_std = group[col_v].expanding().std()
#         #rolling_ema = group[col_v].ewm(span=window_ema, adjust=False).mean()
#         df.loc[group.index, col_mean] = rolling_mean
#         df.loc[group.index, col_std] = rolling_std
#         df.loc[group.index, col_upper] = rolling_mean + n_std * rolling_std
#         df.loc[group.index, col_lower] = rolling_mean - n_std * rolling_std
#         #df.loc[group.index, col_ema] = rolling_ema
#
#     df[col_upper] = df[col_upper].fillna(df[col_v])
#     df[col_lower] = df[col_lower].fillna(df[col_v])
#     df[col_mean] = df[col_mean].fillna(df[col_v])
#
#     return df

# Usage
# df_segment_rolling_bound = cal_seg_rolling_bound(df, 'dominance', 'risk_priority_number',
#                               'rpn_seg_mean', 'rpn_seg_std',
#                           'rpn_seg_upper', 'rpn_seg_lower', 0.5)
# df_segment_rolling_bound = cal_seg_rolling_bound(df, 'dominance', 'diff_ls_cwt_kf',
#                               'diff_ls_seg_mean', 'diff_ls_seg_std',
#                           'diff_ls_seg_upper', 'diff_ls_seg_lower', 1)

#
#
# def vis_price_dom_rapid(df, output_dir, duration=None):
#     # 'dominance', 'is_rapid_change'
#     fig_name = 'price_rpn_dom_rapid'
#     time_params = set_time_param(duration)
#     rpn_price_dom_sub = IndicatorPriceDominancePlot(data=df,
#                                                         start_date=None, end_date=None,
#                                                         n_days=time_params['n_days'],
#                                                         title='RPN Dominance Vanish & Rapid',
#                                                         save_path=output_dir / fig_name,
#                                                         indicator='risk_priority_number',
#                                                         indicator2='dominance_vanish',
#                                                         color_indicator='bin_index',
#                                                         map_color=BIN_COLORS,
#                                                         locator_type=time_params['locator_type'],
#                                                         interval=time_params['interval'],
#                                                         style='seaborn-v0_8-darkgrid')
#     indicator_plot, indicator_path = rpn_price_dom_sub.plot()
#
#     return indicator_plot, indicator_path
#
# def vis_price_dom_sub(df, output_dir, duration=None):
#     # 'dominance', 'sub_dominance'
#     fig_name = 'price_rpn_dom_sub'
#     time_params = set_time_param(duration)
#     rpn_price_dom_sub = IndicatorPriceDominancePlot(data=df,
#                                                         start_date=None, end_date=None,
#                                                         n_days=time_params['n_days'],
#                                                         title='BTC Price RPN Dominance Sub',
#                                                         save_path=output_dir / fig_name,
#                                                         indicator='risk_priority_number',
#                                                         indicator2='sub_dominance',
#                                                         color_indicator='bin_index',
#                                                         map_color=BIN_COLORS,
#                                                         locator_type=time_params['locator_type'],
#                                                         interval=time_params['interval'],
#                                                         style='seaborn-v0_8-darkgrid')
#     indicator_plot, indicator_path = rpn_price_dom_sub.plot()
#
#     return indicator_plot, indicator_path
#
#
# def vis_price_rpn_color(df, output_dir, duration=None):
#     """
#     Plot price and indicator RPN
#     :param df:
#     :param col:
#     :return:
#     """
#     fig_name = 'price_rpn_color_bin'
#     time_params = set_time_param(duration)
#     indicator_color_price_plot = IndicatorColorPricePlot(data=df,
#                                               start_date=None, end_date=None, n_days=time_params['n_days'],
#                                               title='BTC Price Colored by Risk Priority Number Bins',
#                                               save_path=output_dir / fig_name,
#                                               indicator='risk_priority_number',
#                                               color_indicator='bin_index',
#                                               map_color=BIN_COLORS,
#                                               locator_type=time_params['locator_type'], interval=time_params['interval'],
#                                               style='seaborn-v0_8-darkgrid')
#     indicator_plot, indicator_path = indicator_color_price_plot.plot()
#     return indicator_plot, indicator_path
#
#
# def vis_price_fll_fsl_diff_smooth(df, output_dir, duration=None):
#     fig_name = 'price_fll_fsl_diff'
#     time_params = set_time_param(duration)
#     price_indicator_plot = IndicatorNegPosBoundPricePlot(data=df,
#                                                     start_date=None, end_date=None, n_days=time_params['n_days'],
#                                                     title='Price & FLL FSL DIff Smooth Dominance',
#                                                     save_path=output_dir / fig_name,
#                                                     indicator='diff_ls_smooth',
#                                                     fill_index='dominance',
#                                                     indicator2='hit_ceiling_bottom',
#                                                     upper_bound='diff_ls_seg_upper',
#                                                     lower_bound='diff_ls_seg_lower',
#                                                     label_pos='FLL Dominant',
#                                                     label_neg='FSL Dominant',
#                                                     locator_type=time_params['locator_type'], interval=time_params['interval'],
#                                                     style='seaborn-v0_8-darkgrid')
#     indicator_plot, indicator_path = price_indicator_plot.plot()
#
#     return indicator_plot, indicator_path
#
#
# def vis_price_dom_bound(df, output_dir, duration=None):
#     fig_name = 'price_rpn_dom_bound'
#     time_params = set_time_param(duration)
#     rpn_price_dom_bound = IndicatorColorPriceDominanceBoundPlot(data=df,
#                                               start_date=None, end_date=None, n_days=time_params['n_days'],
#                                               title='RPN Dominance Vanish Reverse & Bound',
#                                               save_path=output_dir / fig_name,
#                                               indicator='risk_priority_number',
#                                               indicator2='dominance_vanish_reverse',
#                                               upper_bound='rpn_seg_upper',
#                                               lower_bound='rpn_seg_lower',
#                                               color_indicator='bin_index',
#                                               map_color=BIN_COLORS,
#                                               locator_type=time_params['locator_type'], interval=time_params['interval'],
#                                               style='seaborn-v0_8-darkgrid')
#     indicator_plot, indicator_path = rpn_price_dom_bound.plot()
#
#     return indicator_plot, indicator_path
#
#
# def vis_price_beta(df, output_dir, duration=None):
#
#     fig_name = 'price_fll_fsl_diff_beta'
#     time_params = set_time_param(duration)
#     price_indicator_plot = IndicatorNegPosBoundPricePlot(data=df,
#                                                     start_date=None, end_date=None, n_days=time_params['n_days'],
#                                                     title='Price & FLL FSL Diff Beta',
#                                                     save_path=output_dir / fig_name,
#                                                     indicator='diff_beta_long',
#                                                     fill_index='diff_ls_direction',
#                                                     indicator2='hit_ceiling_bottom',
#                                                     upper_bound='diff_beta_seg_upper',
#                                                     lower_bound='diff_beta_seg_lower',
#                                                     label_pos='Diff Rise',
#                                                     label_neg='Diff Decline',
#                                                     locator_type=time_params['locator_type'], interval=time_params['interval'],
#                                                     style='seaborn-v0_8-darkgrid')
#     indicator_plot, indicator_path = price_indicator_plot.plot()
#
#     return indicator_plot, indicator_path

#
# class IndicatorColorPriceDominanceBoundPlot(BaseVisualization):
#     def __init__(self, data, start_date, end_date, n_days, title, save_path, indicator, indicator2,
#                  upper_bound, lower_bound, color_indicator, map_color,
#                  locator_type, interval, style):
#         super().__init__(data, start_date, end_date, n_days, title, save_path, locator_type, interval, style)
#         self.price = 'price'
#         self.indicator = indicator
#         self.indicator2 = indicator2
#         self.upper_bound = upper_bound
#         self.lower_bound = lower_bound
#         self.dominance = 'dominance'
#         self.color_indicator = color_indicator
#         self.map_color = map_color
#
#     def plot(self):
#         # Initialize the plot
#         fig, ax1 = plt.subplots()
#
#         # Set x axis
#         ax1.set_xlabel('Time', color='#5b5b5b', fontsize=16, fontweight='bold')
#         ax1.tick_params(axis='x', labelcolor='#5b5b5b', rotation=45)
#
#         ax1.plot(self.data.index, self.data[self.price], color='#f1c232', label='Price', linewidth=1, alpha=0.8)
#
#         signals_up = self.data[self.data[self.indicator2] == 1]
#         ax1.scatter(signals_up.index, signals_up['price'], marker='^', color='#93c47d', s=10, alpha=0.6,
#                     label='Sub Dominance Up')
#         signals_down = self.data[self.data[self.indicator2] == -1]
#         ax1.scatter(signals_down.index, signals_down['price'], marker='v', color='#e06666', s=10, alpha=0.6,
#                     label='Sub Dominance Down')
#
#         ax1.set_ylim(self.data['price'].min() - 500, self.data['price'].max() + 500)
#
#         ax1.set_ylabel('Price', color='#f1c232', fontsize=16, fontweight='bold')
#         ax1.tick_params(axis='y', labelcolor='#f1c232')
#
#         ax2 = ax1.twinx()
#         self.data['color'] = self.data[self.color_indicator].map(self.map_color).fillna('grey')
#         ax2.scatter(
#             self.data.index,
#             self.data[self.indicator],
#             c=self.data['color'],
#             s=3,  # Marker size
#             alpha=0.7,
#             label='Price'
#         )
#         ax2.plot(self.data.index, self.data[self.upper_bound], color='#cc0000', linestyle='--',
#                  label='Upper Bound', linewidth=0.8, alpha=0.8)
#         ax2.plot(self.data.index, self.data[self.lower_bound], color='#6aa84f', linestyle='--',
#                  label='Lower Bound', linewidth=0.8, alpha=0.8)
#         ax2.set_ylabel(f'{self.indicator}', color='#3d85c6', fontsize=16, fontweight='bold')
#         ax2.tick_params(axis='y', labelcolor='#3d85c6')
#
#         # Change fill color based on 'dominance'
#         for i in range(1, len(self.data.index)):
#             if self.data[self.dominance][i] == 1:
#                 ax1.fill_between(self.data.index[i - 1:i + 1], self.data['price'][i - 1:i + 1], color='#b6d7a8', alpha=0.1)
#             elif self.data[self.dominance][i] == -1:
#                 ax1.fill_between(self.data.index[i - 1:i + 1], self.data['price'][i - 1:i + 1], color='#ea9999', alpha=0.1)
#
#         # Set style and labels
#         self.set_locator_formatter(ax1)
#         ax1.set_title(self.title, fontsize=30, fontweight='bold')
#
#         # Add legend
#         ax1.legend(loc='upper left')
#         legend_elements = [
#             Line2D([0], [0], marker='o', color='w',
#                    label=f'bin{bin_idx}',
#                    markerfacecolor=color, markersize=10)
#             for bin_idx, color in self.map_color.items()
#         ]
#         if self.data['color'].str.lower().eq('grey').any():
#             legend_elements.append(Line2D([0], [0], marker='o', color='w', label='Others',
#                                           markerfacecolor='grey', markersize=10))
#         ax2.legend(handles=legend_elements, title='Risk Priority Number Bins', bbox_to_anchor=(1.05, 1),
#                    loc='upper left')
#         plt.tight_layout()
#
#         self.save_plot(fig)
#         return fig, self.save_path

#
# ax2.plot(self.data.index, self.data[self.upper_bound], color='#cc0000', linestyle='--',
#          label='Upper Bound', linewidth=0.8, alpha=0.8)
# ax2.plot(self.data.index, self.data[self.lower_bound], color='#6aa84f', linestyle='--',
#          label='Lower Bound', linewidth=0.8, alpha=0.8)


#
# class IndicatorPriceDominancePlot(BaseVisualization):
#     def __init__(self, data, start_date, end_date, n_days, title, save_path, indicator, indicator2, color_indicator, map_color,
#                  locator_type, interval, style):
#         super().__init__(data, start_date, end_date, n_days, title, save_path, locator_type, interval, style)
#         self.price = 'price'
#         self.indicator = indicator
#         self.dominance = 'dominance'
#         self.indicator2 = indicator2
#         self.color_indicator = color_indicator
#         self.map_color = map_color
#
#     def plot(self):
#         # Initialize the plot
#         fig, ax1 = plt.subplots()
#
#         # Set x axis
#         ax1.set_xlabel('Time', color='#5b5b5b', fontsize=16, fontweight='bold')
#         ax1.tick_params(axis='x', labelcolor='#5b5b5b', rotation=45)
#
#         ax1.plot(self.data.index, self.data[self.price], color='#f1c232', label='Price', linewidth=1, alpha=0.8)
#         ax1.set_ylabel('Price', color='#f1c232', fontsize=16, fontweight='bold')
#         ax1.tick_params(axis='y', labelcolor='#f1c232')
#
#         signals_up = self.data[self.data[self.indicator2] == 1]
#         ax1.scatter(signals_up.index, signals_up['price'], marker='^', color='#e06666', s=10, alpha=0.6,
#                     label='Sub Dominance Up')
#         signals_down = self.data[self.data[self.indicator2] == -1]
#         ax1.scatter(signals_down.index, signals_down['price'], marker='v', color='#93c47d', s=10, alpha=0.6,
#                     label='Sub Dominance Down')
#
#         # Change fill color based on 'dominance'
#         for i in range(1, len(self.data.index)):
#             if self.data[self.dominance][i] == 1:
#                 ax1.fill_between(self.data.index[i - 1:i + 1], self.data['price'][i - 1:i + 1], color='#b6d7a8', alpha=0.1)
#             elif self.data[self.dominance][i] == -1:
#                 ax1.fill_between(self.data.index[i - 1:i + 1], self.data['price'][i - 1:i + 1], color='#ea9999', alpha=0.1)
#
#         ax1.set_ylim(self.data['price'].min() - 500, self.data['price'].max() - 500)
#
#         ax2 = ax1.twinx()
#         self.data['color'] = self.data[self.color_indicator].map(self.map_color).fillna('grey')
#         ax2.scatter(
#             self.data.index,
#             self.data[self.indicator],
#             c=self.data['color'],
#             s=3,  # Marker size
#             alpha=0.7,
#             label='Price'
#         )
#         ax2.set_ylabel(f'{self.indicator}', color='#3d85c6', fontsize=16, fontweight='bold')
#         ax2.tick_params(axis='y', labelcolor='#3d85c6')
#
#         # Set style and labels
#         self.set_locator_formatter(ax1)
#         ax1.set_title(self.title, fontsize=30, fontweight='bold')
#
#         # Add legend
#         ax1.legend(loc='upper left')
#         legend_elements = [
#             Line2D([0], [0], marker='o', color='w',
#                    label=f'bin{bin_idx}',
#                    markerfacecolor=color, markersize=10)
#             for bin_idx, color in self.map_color.items()
#         ]
#         if self.data['color'].str.lower().eq('grey').any():
#             legend_elements.append(Line2D([0], [0], marker='o', color='w', label='Others',
#                                           markerfacecolor='grey', markersize=10))
#         ax2.legend(handles=legend_elements, title='Risk Priority Number Bins', bbox_to_anchor=(1.05, 1),
#                    loc='upper left')
#
#         plt.tight_layout()
#
#         self.save_plot(fig)
#         return fig, self.save_path


# self.logger.log("Performing updating signals.")
        # df_signal = self.signal_tracker.update_record(df_signal)

        # self.logger.log("Performing buffering signals.")
        # signal_buffer = TRFSignalBuffer(12, 'signal', 'signal_report')
        # df_signal_buffer = signal_buffer.apply(df_signal)
#
# output = (
#           f"{self.model_name}\n\n"
#           f"Report Generated at:\n"
#           f"  {current_time}\n"
#           f"  Current Signal: {current_signal:.0f}\n"
#           f"Latest Signal (not equal to current one):\n"
#           f"  Time:   {latest_diff_record['time'].strftime('%Y-%m-%d %H:%M:%S')}\n"
#           f"  Signal L1: {signal_l1}\n\n"
#           f"  Signal L2: {signal_l2}\n\n"
#           f"  Signal L3: {signal_l3}\n\n"
#           f"  Price: {latest_diff_record['price']:.2f}\n\n"
#           f"Last 12 Signals:\n"
#           f"{'Time':<10} {'Signal':>7} {'Price':>10}\n"
#           f"{'-' * 30}\n"
#         )
#         for _, row in last_12_records.iterrows():
#             output += (
#                 f"{row['time'].strftime('%m/%d/%y-%H'):<10} {row['signal']:>7} {row['price']:>10.2f}\n"
#             )

#
# def plot_fill(self):
#     # Initialize the plot
#     fig, ax = plt.subplots()
#
#     # Set x axis
#     ax.set_xlabel('Time', color='#5b5b5b', fontsize=16, fontweight='bold')
#     ax.tick_params(axis='x', labelcolor='#5b5b5b', rotation=45)
#
#     ax.plot(self.data.index, self.data[self.price], color='#f1c232', label='Price', linewidth=1, alpha=0.8)
#     ax.set_ylabel('Price', color='#f1c232', fontsize=16, fontweight='bold')
#     ax.tick_params(axis='y', labelcolor='#f1c232')
#
#     signals_up = self.data[self.data['signal_l2'] == 1]
#     ax.scatter(signals_up.index, signals_up['price'], marker='^', color='#6fa8dc', s=10, alpha=0.6,
#                label='Sub Buy Signal')
#     signals_down = self.data[self.data['signal_l2'] == -1]
#     ax.scatter(signals_down.index, signals_down['price'], marker='v', color='#f6b26b', s=10, alpha=0.6,
#                label='Sub Sell Signal')
#
#     # Change fill color based on 'dominance'
#     for i in range(1, len(self.data.index)):
#         if self.data['signal'][i] == 1:
#             ax.fill_between(self.data.index[i - 1:i + 1], self.data['price'][i - 1:i + 1], color='#b6d7a8',
#                             alpha=0.1)
#         elif self.data['signal'][i] == -1:
#             ax.fill_between(self.data.index[i - 1:i + 1], self.data['price'][i - 1:i + 1], color='#ea9999',
#                             alpha=0.1)
#
#     # Set style and labels
#     self.set_locator_formatter(ax)
#     ax.set_title(self.title, fontsize=30, fontweight='bold')
#     ax.set_xlabel('Time', fontsize=16, fontweight='bold')
#     ax.tick_params(axis='x', rotation=45)
#     ax.set_ylabel('Price', color='#fff2cc', fontsize=16, fontweight='bold')
#     ax.tick_params(axis='y', labelcolor='#fff2cc')
#     ax.legend(loc='upper right')
#     plt.grid(True, linestyle='--', alpha=0.3)
#     self.save_plot(fig)
#     # plt.show()
#     return fig
#
#
# def plot_line(self):
#     # Initialize the plot
#     fig, ax = plt.subplots()
#
#     ax.set_xlabel('Time', fontsize=16, fontweight='bold')
#     ax.tick_params(axis='x', rotation=45)
#
#     color_map = {'Congestion': "#bcbcbc",
#                  'Bear': "#cc0000", 'BearStrengthen': '#e06666', 'BearKeep': '#ea9999',
#                  'BearVanish': '#f6b26b', 'BearVanishReverse': '#6fa8dc',
#                  'Bull': "#6aa84f", 'BullStrengthen': '#93c47d', 'BullKeep': '#b6d7a8',
#                  'BullVanish': '#6fa8dc', 'BullVanishReverse': '#f6b26b'}
#     # 'Bull', 'BullKeep', 'BullStrengthen', 'BullVanish', 'BullVanishReverse'
#     # 'Bear', 'BearKeep', 'BearStrengthen', 'BearVanish', 'BearVanishReverse'
#     self.data['color'] = self.data['signal_class'].map(color_map)
#
#     ax.scatter(self.data.index, self.data["price"], c=self.data['color'], label="Price Status", alpha=0.9, s=10)
#     # Set label & tick
#     ax.set_ylabel('Price', color='#fff2cc', fontsize=16, fontweight='bold')
#     ax.tick_params(axis='y', labelcolor='#fff2cc')
#
#     for time in self.data.index[self.data['signal_class'] == 'Buy']:
#         ax.axvline(x=time, color='#6aa84f', linestyle='-', linewidth=1.5, alpha=0.9)
#         y = self.data[self.data.index == time]['price'].values[0]
#         ax.text(time, y, f"Buy \n {time.strftime('%Y-%m-%d %H:%M')} \n ${y:.2f}",
#                 fontsize=8, color="#6aa84f", ha="left", va="bottom",
#                 bbox=dict(facecolor='black', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.3'))
#
#     # for time in self.data.index[self.data['signal_class'] == 'StrengthenBuy']:
#     #     ax.axvline(x=time, color='#93c47d', linestyle='--', linewidth=1.5, alpha=0.9)
#     #     y = self.data[self.data.index == time]['price'].values[0]
#     #     ax.text(time, y, f"Keep Buy \n {time.strftime('%Y-%m-%d %H:%M')} \n ${y:.2f}",
#     #              fontsize=8, color="#93c47d", ha="left", va="bottom",
#     #              bbox=dict(facecolor='black', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.3'))
#
#     for time in self.data.index[self.data['signal_class'] == 'Sell']:
#         ax.axvline(x=time, color='#cc0000', linestyle='-', linewidth=1.5, alpha=0.9)
#         y = self.data[self.data.index == time]['price'].values[0]
#         ax.text(time, y, f"Sell \n {time.strftime('%Y-%m-%d %H:%M')} \n ${y:.2f}",
#                 fontsize=8, color="#cc0000", ha="left", va="bottom",
#                 bbox=dict(facecolor='black', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.3'))
#
#     # for time in self.data.index[self.data['signal_class'] == 'StrengthenSell']:
#     #     ax.axvline(x=time, color='#e06666', linestyle='--', linewidth=1.5, alpha=0.9)
#     #     y = self.data[self.data.index == time]['price'].values[0]
#     #     ax.text(time, y, f"Keep Sell \n {time.strftime('%Y-%m-%d %H:%M')} \n ${y:.2f}",
#     #              fontsize=8, color="#e06666", ha="left", va="bottom",
#     #              bbox=dict(facecolor='black', alpha=0.7, edgecolor='none', boxstyle='round,pad=0.3'))
#
#     # Set style and locator
#     self.set_locator_formatter(ax)
#     ax.set_title(self.title, fontsize=30, fontweight='bold')
#
#     # Set legend
#     ax.legend(loc='upper right')
#     # Set Grid
#     plt.grid(True, linestyle='--', alpha=0.3)
#     self.save_plot(fig)
#
#     return fig