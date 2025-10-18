from visualizer.visualizer import IndicatorColorPlot, IndicatorColorPriceFillPlot, IndicatorPosNegPriceFillPlot, \
    IndicatorPosNegFeaturePriceFillPlot, IndicatorHighLowPriceFillPlot, \
    IndicatorBetaPriceFillPlot, IndicatorsCorrThrPriceFillPlot

BIN_COLORS = {
        0: '#cc0000',  # Red
        1: '#e06666',  # Orange
        2: '#f6b26b',  # Yellow
        3: '#ffd966',  # Light Green
        4: '#b6d7a8',  # Green
        5: '#6aa84f',  # Dark Green
        6: '#45818e',  # Blue
        7: '#3d85c6',  # Dark Blue
        8: '#a64d79'  # Black
    }


CASE_COLORS = {
      'None': '#38761d',
      'LUSUL': '#38761d',
      'LUSUS': '#cc0000',
      'LDSDL': '#6aa84f',
      'LDSDS': '#e06666',
      'LUSDL': '#93c47d',
      'LUSDS': '#ea9999',
      'LDSUL': '#93c47d',
      'LDSUS': '#ea9999'

  }


def set_time_param(duration=None):
    params = {
       'n_days': None,
        'locator_type': 'monthly',
        'interval': 1
    }
    if duration == 1:
        params['n_days'] = 30
        params['locator_type'] = 'daily'
        params['interval'] = 1
    elif duration == 3:
        params['n_days'] = 90
        params['locator_type'] = 'daily'
        params['interval'] = 3
    return params


def vis_price_color(df, output_dir, duration=None):
    """
    Plot price colored by RPN Bins, 9 * colors
    :param df:
    :return:
    """
    fig_name = 'price_color_bin'
    time_params = set_time_param(duration)

    indicator_color_plot = IndicatorColorPlot(data=df,
                                              start_date=None, end_date=None, n_days=time_params['n_days'],
                                              title='BTC Price Colored by Risk Priority Number Bins',
                                              save_path=output_dir / fig_name,
                                              indicator='risk_priority_number',
                                              color_indicator='bin_index',
                                              map_color=BIN_COLORS,
                                              locator_type=time_params['locator_type'], interval=time_params['interval'],
                                              style='seaborn-v0_8-darkgrid')

    indicator_plot, indicator_path = indicator_color_plot.plot()

    return indicator_plot, indicator_path


def vis_price_rpn_color_dom(df, output_dir, duration=None):
    """
    Plot price and indicator RPN
    :param df:
    :param col:
    :return:
    """
    fig_name = 'price_rpn_color_bin_fill'
    time_params = set_time_param(duration)
    indicator_color_price_plot = IndicatorColorPriceFillPlot(data=df,
                                              start_date=None, end_date=None, n_days=time_params['n_days'],
                                              title='BTC Price Colored by Risk Priority Number Bins With Dominance',
                                              save_path=output_dir / fig_name,
                                              indicator='risk_priority_number',
                                              color_indicator='bin_index',
                                              map_color=BIN_COLORS,
                                              indicator_fill='dominance',
                                              locator_type=time_params['locator_type'], interval=time_params['interval'],
                                              style='seaborn-v0_8-darkgrid')
    indicator_plot, indicator_path = indicator_color_price_plot.plot()
    return indicator_plot, indicator_path


def vis_price_fll_fsl_dom(df, output_dir, duration=None):
    fig_name = 'price_fll_fsl_diff'
    time_params = set_time_param(duration)
    price_indicator_plot = IndicatorPosNegPriceFillPlot(data=df,
                                                    start_date=None, end_date=None, n_days=time_params['n_days'],
                                                    title='Price & FLL FSL DIff',
                                                    save_path=output_dir / fig_name,
                                                    indicator='diff_ls_cwt_kf',
                                                    label_pos='FLL Dominant',
                                                    label_neg='FSL Dominant',
                                                    fill_index = 'dominance',
                                                    locator_type=time_params['locator_type'], interval=time_params['interval'],
                                                    style='seaborn-v0_8-darkgrid')
    indicator_plot, indicator_path = price_indicator_plot.plot()

    return indicator_plot, indicator_path


def vis_price_dom_status(df, output_dir, duration=None):
    fig_name = 'price_dom_status'
    time_params = set_time_param(duration)
    price_indicator_plot = IndicatorHighLowPriceFillPlot(data=df,
                                                    start_date=None, end_date=None, n_days=time_params['n_days'],
                                                    title='Price & Dominance Status',
                                                    save_path=output_dir / fig_name,
                                                    indicator='dominance_duration_total',
                                                    indicator2='dominance_time',
                                                    label_high='high',
                                                    label_low='low',
                                                    fill_index = 'dominance',
                                                    locator_type=time_params['locator_type'], interval=time_params['interval'],
                                                    style='seaborn-v0_8-darkgrid')
    indicator_plot, indicator_path = price_indicator_plot.plot()

    return indicator_plot, indicator_path

def vis_price_fll_fsl_color_corr(df, output_dir, duration=None):
    """
    Plot Price, FLL, FSL
    fill the area between fll, fsl with colors mapping with cases
    :param df:
    :param output_dir:
    :return:
    """
    fig_name = 'price_fll_fsl_fill'
    time_params = set_time_param(duration)
    indicator_color_price_plot = IndicatorsCorrThrPriceFillPlot(data=df,
                                                         start_date=None, end_date=None, n_days=time_params['n_days'],
                                                         title='BTC Price Colored by Risk Priority Number Bins',
                                                         save_path=output_dir / fig_name,
                                                         indicator1='fll_cwt_kf',
                                                         indicator2='fsl_cwt_kf',
                                                         thr1='fll_rolling_high',
                                                         thr2='fsl_rolling_high',
                                                         color_indicator='corr_case',
                                                         map_color=CASE_COLORS,
                                                         locator_type=time_params['locator_type'], interval=time_params['interval'],
                                                         style='seaborn-v0_8-darkgrid')
    indicator_plot, indicator_path = indicator_color_price_plot.plot()
    return indicator_plot, indicator_path


def vis_price_fll_fsl_cb_dom(df, output_dir, duration=None):
    fig_name = 'price_fll_fsl_diff'
    time_params = set_time_param(duration)
    price_indicator_plot = IndicatorPosNegFeaturePriceFillPlot(data=df,
                                                    start_date=None, end_date=None, n_days=time_params['n_days'],
                                                    title='Price & FLL FSL DIff',
                                                    save_path=output_dir / fig_name,
                                                    indicator='diff_ls_cwt_kf',
                                                    label_pos='FLL Dominant',
                                                    label_neg='FSL Dominant',
                                                    thr1='thr_diff_pos',
                                                    thr2='thr_diff_neg',
                                                    fill_index = 'dominance',
                                                    feature1 = 'hit_ceiling_bottom',
                                                    feature2 = 'reverse_ceiling_bottom',
                                                    locator_type=time_params['locator_type'], interval=time_params['interval'],
                                                    style='seaborn-v0_8-darkgrid')
    indicator_plot, indicator_path = price_indicator_plot.plot()

    return indicator_plot, indicator_path

def vis_price_fll_fsl_beta_dom(df, output_dir, duration=None):
    fig_name = 'price_fll_fsl_beta'
    time_params = set_time_param(duration)
    price_indicator_plot = IndicatorBetaPriceFillPlot(data=df,
                                                    start_date=None, end_date=None, n_days=time_params['n_days'],
                                                    title='Price & FLL FSL Beta',
                                                    save_path=output_dir / fig_name,
                                                    indicator='diff_ls_cwt_kf',
                                                    label_pos='FLL Dominant',
                                                    label_neg='FSL Dominant',
                                                    beta_short='diff_beta_short',
                                                    beta_long='diff_beta_long',
                                                    beta_12='diff_beta_24',
                                                    thr_lp='thr_beta_l_pos',
                                                    thr_ln='thr_beta_l_neg',
                                                    fill_index = 'dominance',
                                                    feature='inflection_diff_beta',
                                                    locator_type=time_params['locator_type'], interval=time_params['interval'],
                                                    style='seaborn-v0_8-darkgrid')
    indicator_plot, indicator_path = price_indicator_plot.plot()

    return indicator_plot, indicator_path


if __name__ == '__main__':
    merged_dom = call_plot_functions(vis_price_color, vis_price_rpn_color_dom, vis_price_fll_fsl_dom, vis_price_dom_status,
                                             title=self.path_features / f"rpn_dominance-{current_time.strftime('%Y-%m-%d-%H')}.png",
                                             df=df_data, output_dir=self.path_features, duration=None)
    merged_features = call_plot_functions(vis_price_fll_fsl_color_corr, vis_price_fll_fsl_cb_dom,
                                                  title=self.path_features / f"rpn_features-{current_time.strftime('%Y-%m-%d-%H')}.png",
                                                  df=df_data, output_dir=self.path_features, duration=None)

