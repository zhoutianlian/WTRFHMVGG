from __future__ import annotations

import pandas as pd


def rolling_mad_scale(x: pd.Series, window: int, min_periods: int) -> pd.Series:
    """Trailing robust scale sigma ≈ 1.4826*MAD."""
    med = x.rolling(window, min_periods=min_periods).median()
    mad = (x - med).abs().rolling(window, min_periods=min_periods).median()
    return 1.4826 * mad


def build_event_time_error_features(
    df: pd.DataFrame,
    time_col: str,
    price_col: str,
    expected_return_col: str,
    state_col: str,
    horizon_steps: int,
    state_alignment: str,
    mad_window: int,
    mad_min_periods: int,
) -> pd.DataFrame:
    """
    Build event-time error series (no future data leakage):

      ret_real[t] = price[t] / price[t-h] - 1
      mu_used[t]  = mu_mix[t-h]
      err[t]      = ret_real[t] - mu_used[t]

    state_used:
      - signal: state[t-h]
      - event : state[t]
    """
    out = df.copy()
    h = int(horizon_steps)
    if h <= 0:
        raise ValueError("horizon_steps must be > 0")

    out["ret_real"] = out[price_col] / out[price_col].shift(h) - 1.0
    out["mu_used"] = out[expected_return_col].shift(h)

    if state_alignment == "signal":
        out["state_used"] = out[state_col].shift(h)
    elif state_alignment == "event":
        out["state_used"] = out[state_col]
    else:
        raise ValueError("state_alignment must be one of {'signal','event'}")

    out = out.dropna(subset=["ret_real", "mu_used", "state_used"]).reset_index(drop=True)
    out["state_used"] = out["state_used"].astype(int)

    out["err"] = out["ret_real"] - out["mu_used"]
    out["sigma"] = rolling_mad_scale(out["err"], window=mad_window, min_periods=mad_min_periods)
    out["z"] = out["err"] / out["sigma"]
    out = out.dropna(subset=["z"]).reset_index(drop=True)

    return out
