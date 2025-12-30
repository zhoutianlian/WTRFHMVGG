import pandas as pd
import logging

from liq_dataflow.core.base_pipeline import BaseStrategy
from liq_dataflow.core.signal_classify import classify_signal
from liq_dataflow.core.signal_tracker import SignalTracker
from liq_dataflow.core_config.settings import IS_TESTING
from liq_dataflow.detrend_model.config import Config, Logger, DATA_HUB_DIR, DetrendPM
from liq_dataflow.detrend_model.data_preprocess import smooth_outlier
from liq_dataflow.detrend_model.download_data import download_btc_price_lld, \
    download_btc_price_10m
from liq_dataflow.detrend_model.feature_engineering_bin import kmeans_binning, get_kmeans_stats
from liq_dataflow.detrend_model.feature_engineering_dom import cal_dominance, \
    classify_dominance, cal_hit_ceiling_bottom, cal_reverse_ceiling_bottom
from liq_dataflow.detrend_model.feature_engineering_rpn import classify_delta_corr, DataHub, \
    DetrendUpdater, cal_ema, cal_is_extreme
from liq_dataflow.detrend_model.feature_vis import vis_price_color, vis_price_rpn_color_dom, vis_price_fll_fsl_dom, \
    vis_price_fll_fsl_color_corr, vis_price_fll_fsl_cb_dom, vis_price_dom_status, vis_price_fll_fsl_beta_dom
from liq_dataflow.detrend_model.signal_generation import cal_signal
from liq_dataflow.visualizer.visualizer import merge_imgs
from liq_dataflow.visualizer.plotly_trf import write_trf_dominance_dashboard, write_trf_features_dashboard


class TrendRiskFactorStrategy(BaseStrategy):
    """
    Pipeline for Trend Risk Factor Strategy
    """
    def __init__(self, data_dir, df_raw=None):
        super().__init__(Config, Logger, data_dir, df_raw)
        self.signal_tracker = SignalTracker(self.path_signal)

    def download_data(self):
        """
        Download data from GlassNode
        :return: raw data
        """
        self.logger.log("Downloading data")  # level=logging.INFO
        df_price_10m = download_btc_price_10m(self.logger)
        df_price_10m.to_csv(self.path_raw / 'BTC_price_10m.csv', index=False)
        if self.df_raw is None:
            df_price_lld = download_btc_price_lld(self.logger)
            df_price_lld.to_csv(self.path_raw / 'BTC_price_lld.csv', index=False)
            self.logger.log(f"Finish Downloading. \nRaw data stored at: {self.path_raw}")
            return df_price_lld
        else:
            self.logger.log(f"Finish Loading. \nRaw data stored at: {self.path_raw}", level=logging.INFO)
            return self.df_raw

    def preprocess_data(self, df_data):
        """
        Desc: Preprocess raw data from glassnode
        :param df_data: raw data, i.e. time, price, lld, etc
        :return: clean data
        """
        self.logger.log("Preprocessing data", level=logging.INFO)
        # Filter Date after 2021-2-1
        start_time = pd.to_datetime('2/1/21')
        df_data = df_data.copy()
        df_data['time'] = pd.to_datetime(df_data['time'])
        df_data = df_data[df_data['time'] >= start_time]

        # Remove Outlier
        df_normal = smooth_outlier(df_data, 'futures_long_liquidations', 'fll_normal')
        df_normal = smooth_outlier(df_normal, 'futures_short_liquidations', 'fsl_normal')
        def _cal_lld(row):
            fll = row['fll_normal']
            fsl = row['fsl_normal']
            if fll == 0 and fsl == 0:
                return row['long_liquidations_dominance']  # Keep the original value
            else:
                denominator = fll + fsl
                if denominator == 0:
                    return row['long_liquidations_dominance']  # Or some other default, like 0 or np.nan
                return fll / denominator

        # Apply the function row by row
        df_normal['lld_normal'] = df_normal.apply(_cal_lld, axis=1)
        df_normal['diff_ls_normal'] = df_normal['fll_normal'] - df_normal['fsl_normal']
        df_normal['total_ls_normal'] = df_normal['fll_normal'] + df_normal['fsl_normal']
        def _cal_diff_dom(row):
            fll = row['fll_normal']
            fsl = row['fsl_normal']
            diff = row['diff_ls_normal']
            denominator = fll + fsl
            if denominator == 0:
                return 0
            return diff / denominator

        df_normal['diff_dom_ls_normal'] = df_normal.apply(_cal_diff_dom, axis=1)

        df_normal = df_normal.reset_index()
        df_normal = df_normal[['time', 'price', 'lld_normal',
                               'fll_normal', 'fsl_normal',
                               'diff_ls_normal',
                               'total_ls_normal',
                               'diff_dom_ls_normal']]
        df_normal.to_csv(self.path_clean / 'clean_data.csv', index=False)
        self.logger.log(f"Finish Preprocessing. \nClean data stored at: {self.path_clean}", level=logging.INFO)
        return df_normal

    def feature_engineering_rpn(self, df_data):
        """
        Perform feature engineering on transfers volume loss
        :param df_data: clean data
        :return:
        """
        self.logger.log("Performing feature engineering.")

        self.logger.log("Detrend long_liquidations_dominance.")
        DetrendPM.set_parameter("wavelet", 'coif3')
        DetrendPM.set_parameter("level", 6)
        DetrendPM.set_parameter("threshold_method", 'soft')
        DetrendPM.set_parameter("window_size", 24 * 360 * 2)

        data_hub = DataHub(DATA_HUB_DIR / 'lld_cwt.csv')
        DetrendPM.set_parameter("indicator", 'lld_normal')
        DetrendPM.set_parameter("indicator_new", 'lld_cwt_kf')
        detrend_updater = DetrendUpdater(df_data, data_hub, DetrendPM)
        df_lld_cwt_kf = detrend_updater.detrend_indicator()

        self.logger.log("Detrend futures_long_liquidations.")
        DetrendPM.set_parameter("indicator", 'fll_normal')
        DetrendPM.set_parameter("indicator_new", 'fll_cwt_kf')
        data_hub = DataHub(DATA_HUB_DIR / 'fll_cwt.csv')
        detrend_updater = DetrendUpdater(df_data, data_hub, DetrendPM)
        df_fll_cwt_kf = detrend_updater.detrend_indicator()

        self.logger.log("Detrend futures_short_liquidations.")
        DetrendPM.set_parameter("indicator", 'fsl_normal')
        DetrendPM.set_parameter("indicator_new", 'fsl_cwt_kf')
        data_hub = DataHub(DATA_HUB_DIR / 'fsl_cwt.csv')
        detrend_updater = DetrendUpdater(df_data, data_hub, DetrendPM)
        df_fsl_cwt_kf = detrend_updater.detrend_indicator()

        self.logger.log("Detrend diff of futures_long_liquidations and futures_short_liquidations.")
        DetrendPM.set_parameter("indicator", 'diff_ls_normal')
        DetrendPM.set_parameter("indicator_new", 'diff_ls_cwt_kf')
        data_hub = DataHub(DATA_HUB_DIR / 'diff_ls_cwt.csv')
        detrend_updater = DetrendUpdater(df_data, data_hub, DetrendPM)
        df_diff_fll_fsl_cwt_kf = detrend_updater.detrend_indicator()

        self.logger.log("Detrend total of futures_long_liquidations and futures_short_liquidations.")
        DetrendPM.set_parameter("indicator", 'total_ls_normal')
        DetrendPM.set_parameter("indicator_new", 'total_ls_cwt_kf')
        data_hub = DataHub(DATA_HUB_DIR / 'total_ls_cwt.csv')
        detrend_updater = DetrendUpdater(df_data, data_hub, DetrendPM)
        df_total_fll_fsl_cwt_kf = detrend_updater.detrend_indicator()

        self.logger.log("Detrend diff dominance of futures_long_liquidations and futures_short_liquidations.")
        DetrendPM.set_parameter("indicator", 'diff_dom_ls_normal')
        DetrendPM.set_parameter("indicator_new", 'diff_dom_ls_cwt_kf')
        data_hub = DataHub(DATA_HUB_DIR / 'diff_dom_ls_cwt_kf.csv')
        detrend_updater = DetrendUpdater(df_data, data_hub, DetrendPM)
        df_diff_dom_fll_fsl_cwt_kf = detrend_updater.detrend_indicator()

        # merge data
        df_data = df_data.reset_index()
        df_price = df_data[['time', 'price']]

        dfs = [df.set_index(['time']) for df in [df_lld_cwt_kf,
                                                 df_fll_cwt_kf, df_fsl_cwt_kf,
                                                 df_diff_fll_fsl_cwt_kf,
                                                 df_total_fll_fsl_cwt_kf,
                                                 df_diff_dom_fll_fsl_cwt_kf]]
        df_total = pd.concat(dfs, join='inner', axis=1).dropna()
        df_total = df_total.reset_index()
        df_total['time'] = pd.to_datetime(df_total['time'])
        print(df_total)
        print(df_price)

        df_total = pd.merge(df_price, df_total, on='time')
        df_total.to_csv(DATA_HUB_DIR / 'rpn_price.csv', index=False)

        df_total = cal_ema(df_total, ['diff_ls_cwt_kf'], ['diff_ls_smooth'], 16)
        df_total = cal_ema(df_total, ['lld_cwt_kf'], ['lld_cwt_kf_smooth'], 12)
        df_total = cal_is_extreme(df_total, 'lld_cwt_kf', 'is_rpn_extreme', 30 * 24)

        df_total = classify_delta_corr(df_total, 'fll_cwt_kf', 'fsl_cwt_kf')

        df_total = df_total.rename(columns={'lld_cwt_kf': 'risk_priority_number'})
        df_total = df_total[['time', 'price', 'fll_cwt_kf', 'fsl_cwt_kf', 'risk_priority_number',
                            'lld_cwt_kf_smooth', 'diff_ls_smooth',
                            'diff_ls_cwt_kf', 'total_ls_cwt_kf', 'diff_dom_ls_cwt_kf',
                             'corr_case', 'delta_fll', 'delta_fsl',
                             'is_rpn_extreme']]

        df_total.to_csv(self.path_features / 'features_rpn.csv', index=False)
        self.logger.log(f"Finish feature engineering RPN. \nFeature engineered results stored at: {self.path_features}")
        return df_total

    def feature_engineering_bin(self, df_data):
        """
        Perform feature engineering on transfers volume loss
        :param df_data: clean data
        :return:
        """
        self.logger.log("Performing feature engineering.", level=logging.INFO)
        df_rpn_kmeans = kmeans_binning(df_data, 9, 'risk_priority_number')
        df_kmeans_stats = get_kmeans_stats(df_rpn_kmeans)

        df_rpn_kmeans.to_csv(self.path_features / 'features_rpn_bin.csv', index=False)
        df_kmeans_stats.to_csv(self.path_features / 'features_kmeans_stats.csv', index=False)
        self.logger.log(f"Finish feature engineering Bins. \nFeature engineered results stored at: {self.path_features}")
        return df_rpn_kmeans, df_kmeans_stats

    def feature_engineering_dominance(self, df_data):
        self.logger.log("Performing feature engineering - Dominance", level=logging.INFO)
        df = df_data.copy()

        df = cal_dominance(df, 'risk_priority_number', 'bin_index', 'diff_ls_cwt_kf', 'dominance')

        df = cal_hit_ceiling_bottom(df, 'dominance', 'bin_index', 'diff_ls_cwt_kf', 'fll_cwt_kf', 'fsl_cwt_kf', 'hit_ceiling_bottom')
        df = cal_reverse_ceiling_bottom(df, 'hit_ceiling_bottom', 'diff_beta_8', 'diff_ls_cwt_kf', 'reverse_ceiling_bottom', 8)
        df = classify_dominance(df, 'dominance')

        df.to_csv(self.path_features / 'features_rpn_bin.csv', index=False)
        self.logger.log(f"Finish feature engineering MDS. \nFeature engineered results stored at: {self.path_features}")
        return df

    def feature_engineering(self, df_data):
        df_rpn = self.feature_engineering_rpn(df_data)
        df_rpn_kmeans, df_kmeans_stats = self.feature_engineering_bin(df_rpn)
        df = self.feature_engineering_dominance(df_rpn_kmeans)
        return df

    def feature_visualization(self, df_data):
        """
        Visualize the features, like tvl and price, enhance the interpretability of signal
        :param df_data: features
        :return: pics of features
        """

        def call_plot_functions(*functions, title, **params):
            arr_path = []
            for func in functions:
                fig, path = func(**params)
                arr_path.append(path)
            merged_plot_3m = merge_imgs(
                arr_path,
                title)
            return merged_plot_3m
        self.logger.log("Performing feature enhance.", level=logging.INFO)
        current_time = pd.to_datetime(df_data.iloc[-1]["time"])

        for pattern in (
            "rpn_dominance*.png",
            "rpn_dominance*.html",
            "rpn_dominance*.h5",
            "rpn_features*.png",
            "rpn_features*.html",
            "rpn_features*.h5",
        ):
            for path in self.path_features.glob(pattern):
                if path.is_file():
                    path.unlink()

        merged_dom_3m = call_plot_functions(
            vis_price_rpn_color_dom,
            vis_price_fll_fsl_dom,
            title=self.path_features / f"rpn_dominance-3M-{current_time.strftime('%Y-%m-%d-%H')}.png",
            df=df_data,
            output_dir=self.path_features,
            duration=3,
        )
        write_trf_dominance_dashboard(
            df_data,
            self.path_features / "rpn_dominance-latest.html",
            duration=None,
            freq="1H",
            max_points=None,
        )

        merged_features_3m = call_plot_functions(
            vis_price_fll_fsl_color_corr,
            vis_price_fll_fsl_cb_dom,
            title=self.path_features / f"rpn_features-3M-{current_time.strftime('%Y-%m-%d-%H')}.png",
            df=df_data,
            output_dir=self.path_features,
            duration=3,
        )
        write_trf_features_dashboard(
            df_data,
            self.path_features / "rpn_features-latest.html",
            duration=None,
            freq="1H",
            max_points=None,
        )

        self.logger.log(f"Finish feature enhance. \nPics stored at: {self.path_features}")

        self.logger.log(f"Start sending feature enhance pics to client.")
        if not IS_TESTING:
            self.robot_internal.send_to_client(merged_features_3m, True)
            self.robot_internal.send_to_client(merged_dom_3m, True)
        self.logger.log(f"Finish sending feature enhance pics to client.")

    def signal_generation(self, df_data):
        self.logger.log("Performing generating signals.")
        df_data.reset_index(drop=True, inplace=True)
        df_signal = cal_signal(df_data)

        self.logger.log("Performing classifying signals.", level=logging.INFO)
        df_signal_class = classify_signal(df_signal)

        self.logger.log("Finish generating signals.", level=logging.INFO)
        return df_signal_class

    def save_record(self, df):
        self.logger.log("Performing saving records.", level=logging.INFO)
        print('[UPDATE]')
        print(df.iloc[-1])
        self.logger.log(f"Latest record: \n{df.iloc[-1]}.", level=logging.INFO)
        external_cols = ['time', 'price', 'risk_priority_number', 'signal_l1', 'signal_l2', 'signal_l3', 'signal_class']
        self.signal_tracker.save_record(df, external_cols)
        self.logger.log(f"Finish generating signals. \nSignals stored at: {self.path_signal}", level=logging.INFO)
