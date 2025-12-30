from __future__ import annotations
from liq_dataflow.detrend_model.vis_HMM import *
from liq_dataflow.detrend_model.feature_plie_HMM import *

import numpy as np
import pandas as pd
from liq_dataflow.core_config.settings import DATA_DIR

def prepare_data():
    # load raw data
    df_rpn = pd.read_csv(
        DATA_DIR / "features" / "features_rpn.csv",
        index_col=0)
    df_rpn = df_rpn.reset_index()
    print(df_rpn.head(5))

    # load raw data
    df_price = pd.read_csv(
        DATA_DIR / "raw" / "BTC_price_10m.csv",
        index_col=0)
    df_price = df_price.reset_index()
    df_price.columns = ['time', 'price']
    print(df_price.head(5))

    df_rpn = df_rpn[['time', 'price', 'fll_cwt_kf', 'fsl_cwt_kf', 'risk_priority_number', 'diff_ls_cwt_kf']]
    df_rpn['time'] = pd.to_datetime(df_rpn['time'])
    df_price['time'] = pd.to_datetime(df_price['time'])

    df_data = merge_to_10min_with_ffill(df_price, df_rpn, time_col='time', price_col='price')
    df_data = df_data.dropna()
    print(df_data.tail())
    print(df_data.head())

    df_data.to_csv(
        DATA_DIR / "raw" / "BTC_price_lld_10m.csv",
        index=False)

def load_data():
    df_data = pd.read_csv(
        DATA_DIR / "raw" / "BTC_price_lld_10m.csv",
        index_col=False)

    df_data["time"] = pd.to_datetime(df_data["time"])
    df_data = df_data.sort_values("time")
    return df_data

if __name__ == "__main__":
    """
    Prepare Data
    """
    prepare_data()


    """
    Load Data
    """
    df_data = load_data()

    """
    Set Logger
    """
    logger = setup_logger()

    """
    Full Train
    """

    feature_cfg = FeatureConfig(
        timestamp_col="time",  # or None if your df is already indexed by datetime
        col_L="fll_cwt_kf",
        col_S="fsl_cwt_kf",
        col_rpn="risk_priority_number",
        col_diff="diff_ls_cwt_kf",
        lookback="365D",
        min_obs=int(365 * 24 * 6 * 0.5),
    )

    hmm_cfg = HMMConfig(
        n_states=5,
        covariance_type="diag",  # recommended for stability
        p_stay=0.999,
        transmat_diag_conc=50.0,
        transmat_offdiag_conc=1.0,
    )

    bundle, info = train_liquidation_hmm(df_data, feature_cfg, hmm_cfg, warm_start_bundle=None, logger=logger)
    save_bundle(bundle, "liq_hmm_bundle.joblib")

    df_with_states = apply_model_bundle(
        df_data,
        bundle,
        inference=InferenceConfig(mode="filtered", decision="debounce", confirm_bars=6, switch_prob=0.65),
        add_prob_cols=True,
        logger=logger,
    )
    print(df_with_states)
    print(df_with_states["hmm_state"].value_counts(dropna=True).sort_index())
    plot_price_with_hmm_states(df_with_states.iloc[-90 * 24 * 6:])

    """
    save
    """
    df_with_states = df_with_states.reset_index()
    df_with_states.to_csv('hmm_state.csv', index=False)


    """
    Initialize once (with your historical df)
    """

    bundle = load_bundle("liq_hmm_bundle.joblib")

    ct_cfg = ContinuousTrainingConfig(
        retrain_every="1D",        # retrain daily
        min_new_bars=144,          # 10m bars/day
        train_window="365D",       # refit on last 1y (fast + adaptive)
        retrain_n_iter=80,
        retrain_n_restarts=1,      # warm-start only (fastest)
    )

    trainer = ContinuousRegimeTrainer(
        bundle=bundle,
        history_df=df_data,  # your historical raw df
        ct_cfg=ct_cfg,
        inference=InferenceConfig(mode="filtered", decision="debounce", confirm_bars=3, switch_prob=0.6),
        logger=logger,
    )

    """
    Streaming (1 bar at a time)
    """
    res = trainer.ingest_bar(ts, L, S, rpn=rpn_value, imb=diff_value)
    if res is not None:
        print(res["time"], res["hmm_state"], res["hmm_state_conf"])
    # if retrain triggers, trainer.bundle is automatically swapped to the new model

    """
    Batch new data (chunk)
    """
    df_states_new = trainer.ingest_frame(df_new_chunk)


    """
    Persist / resume
    """
    save_continuous_state(trainer, "liq_hmm_cont_state.joblib")
    trainer = load_continuous_state("liq_hmm_cont_state.joblib", logger=logger)

    """
    Get new Data
    """
    row = df_data.iloc[-1]

    # pick ONE of the following depending on trainer.raw_store.index.tz
    ts = pd.to_datetime(row["time"])  # naive
    # ts = pd.to_datetime(row["time"], utc=True)     # UTC-aware

    L = float(row["fll_cwt_kf"])
    S = float(row["fsl_cwt_kf"])

    rpn = row["risk_priority_number"]
    rpn = None if pd.isna(rpn) else float(rpn)

    imb = row["diff_ls_cwt_kf"]
    imb = None if pd.isna(imb) else float(imb)

    res = trainer.ingest_bar(ts, L, S, rpn=rpn, imb=imb)

    """
        Inference
        """

    # bundle = load_bundle("liq_hmm_bundle.joblib")
    # engine = OnlineRegimeEngine(bundle, inference=InferenceConfig(mode="filtered", decision="debounce", confirm_bars=3,
    #                                                               switch_prob=0.6))
    #
    # # each new bar:
    # res = engine.step(ts, L, S, rpn=rpn_value, imb=diff_value)  # rpn/imb optional; it can compute from L/S
    # if res is not None:
    #     print(res["time"], res["hmm_state"], res["hmm_state_conf"])
    #


