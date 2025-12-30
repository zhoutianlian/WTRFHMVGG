# -*- coding: utf-8 -*-
import logging
import pandas as pd
import sys
from liq_dataflow.download.download_glassnode import GlassnodeClient, get_n_days_ago


def _log(logger, message: str, level: int = logging.INFO) -> None:
    if logger is None:
        return
    if hasattr(logger, "log"):
        logger.log(message, level=level)
        return
    # Fallback for standard logging.Logger-like objects
    method = getattr(logger, logging.getLevelName(level).lower(), None)
    if callable(method):
        method(message)


def _last_valid_time(df: pd.DataFrame, col: str) -> pd.Timestamp | None:
    if df is None or df.empty or "time" not in df.columns or col not in df.columns:
        return None
    return df.set_index("time")[col].last_valid_index()


def download_glassnode_metric(gs_client, endpoint, col_new, logger, freq='1h'):
    # set desired parameters
    gs_client.reset_parameters()
    gs_client.set_parameter('a', 'BTC')
    # client.set_parameter('s', get_n_days_ago(210))
    gs_client.set_parameter('u', get_n_days_ago(0))
    gs_client.set_parameter('i', freq)

    gs_client.endpoint = endpoint
    df = gs_client.get_dataframe()
    if df is None or df.empty:
        _log(logger, f"[Glassnode] Empty data for {col_new}; exiting.", level=logging.ERROR)
        sys.exit(1)  # Or sys.exit(0) depending on how you view "empty"
    df.columns = ['time', col_new]
    return df


def download_btc_price_lld(logger=None):
    """
    Download BTC price, Long Liquidations Dominance,
    Futures Long/Short Liquidations in certain period from Glassnode
    Merge into a dataframe
    Returns:
      DataFrame
    """
    client = GlassnodeClient(logger)

    df_price = download_glassnode_metric(client, "metrics/market/price_usd_close", 'price', logger)
    df_lld = download_glassnode_metric(client, "metrics/derivatives/futures_liquidated_volume_long_relative", 'long_liquidations_dominance', logger)
    df_fll = download_glassnode_metric(client, "metrics/derivatives/futures_liquidated_volume_long_sum", 'futures_long_liquidations', logger)
    df_fsl = download_glassnode_metric(client, "metrics/derivatives/futures_liquidated_volume_short_sum", 'futures_short_liquidations', logger)


    dfs = [df.set_index(['time']) for df in [df_price, df_lld, df_fll, df_fsl]]
    #df_total = pd.concat(dfs, join='inner', axis=1).dropna().reset_index()
    df_total = pd.concat(dfs, join='inner', axis=1)

    # check valid value
    now_utc = pd.Timestamp.utcnow()
    if now_utc.tz is not None:
        now_utc = now_utc.tz_convert(None)
    now_utc = now_utc.floor("min")
    for col, df in (
        ("price", df_price),
        ("futures_long_liquidations", df_fll),
        ("futures_short_liquidations", df_fsl),
        ("long_liquidations_dominance", df_lld),
    ):
        last_valid_time = _last_valid_time(df, col)
        if isinstance(last_valid_time, pd.Timestamp) and last_valid_time.tz is not None:
            last_valid_time = last_valid_time.tz_convert(None)
        if last_valid_time is None or pd.isna(last_valid_time):
            msg = f"\nLast valid time returned by Glassnode for {col} was: <none>"
        else:
            lag_hours = (now_utc - last_valid_time).total_seconds() / 3600.0
            msg = f"\nLast valid time returned by Glassnode for {col} was: {last_valid_time} UTC (lag={lag_hours:.1f}h)"
        print(msg)
        _log(logger, msg.lstrip(), level=logging.INFO)

    replacement_values = df_total['futures_long_liquidations'] / (df_total['futures_long_liquidations'] + df_total['futures_short_liquidations'])
    df_total['long_liquidations_dominance'] = df_total['long_liquidations_dominance'].fillna(replacement_values)
    df_total = df_total.dropna().reset_index()

    return df_total

# Usage
# df_lld_p = download_btc_price_lld()




def download_btc_price_10m(logger=None):
    client = GlassnodeClient(logger)
    df = download_glassnode_metric(client, "metrics/market/price_usd_close",
                                         'price', logger, '10m')
    df = df.set_index("time").sort_index()
    df = df.dropna().reset_index()

    return df
