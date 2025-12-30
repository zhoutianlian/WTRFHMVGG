from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .config import FeatureConfig

EPS = 1e-12

def infer_bar_minutes(time_index: pd.DatetimeIndex) -> int:
    if len(time_index) < 3:
        raise ValueError("Need at least 3 timestamps to infer bar size.")
    diffs = time_index.to_series().diff().dropna().dt.total_seconds().values
    # Use median to be robust to rare gaps
    sec = float(np.median(diffs))
    minutes = int(round(sec / 60.0))
    if minutes <= 0:
        raise ValueError("Could not infer positive bar size.")
    return minutes

def validate_and_sort(df: pd.DataFrame) -> pd.DataFrame:
    if "time" not in df.columns:
        raise ValueError("CSV must contain a 'time' column.")
    out = df.copy()
    out["time"] = pd.to_datetime(out["time"], utc=True, errors="coerce")
    out = out.dropna(subset=["time"]).sort_values("time")
    out = out.drop_duplicates(subset=["time"], keep="last")
    out = out.set_index("time")
    # Ensure monotonic
    out = out[~out.index.duplicated(keep="last")]
    return out

def canonicalize_input_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map upstream CSV column names to canonical feature names.

    This lets the rest of the pipeline stay stable even when your upstream naming differs.
    Canonical names used by this package:
      - TotalP_eff, NetP_eff (liquidation flow)
      - sdom (signed dominance / direction proxy)
      - RPN (risk priority number)
    """
    out = df.copy()
    rename: Dict[str, str] = {}

    alias = {
        "total_ls_cwt_kf": "TotalP_eff",
        "diff_ls_cwt_kf": "NetP_eff",
        "diff_dom_ls_cwt_kf": "sdom",
        "risk_priority_number": "RPN",
    }
    for src, dst in alias.items():
        if dst not in out.columns and src in out.columns:
            rename[src] = dst

    if rename:
        out = out.rename(columns=rename)
    return out

def signed_log1p(x: pd.Series) -> pd.Series:
    """Stable log-like transform that supports negative values."""
    x = x.astype(float)
    return np.sign(x) * np.log1p(np.abs(x))

def calculate_kama(series: pd.Series, window: int, fast_ema: int = 2, slow_ema: int = 30) -> pd.Series:
    """Kaufman's Adaptive Moving Average (KAMA), computed causally (left-to-right)."""
    if window <= 0:
        raise ValueError("window must be positive.")
    if len(series) == 0:
        return series.copy()

    s = series.astype(float)
    direction = (s - s.shift(window)).abs()
    volatility = s.diff().abs().rolling(window=window).sum()

    er = direction / (volatility + EPS)
    fast_sc = 2.0 / (fast_ema + 1.0)
    slow_sc = 2.0 / (slow_ema + 1.0)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2

    kama = pd.Series(index=s.index, dtype=float)
    kama.iloc[0] = s.iloc[0]
    for i in range(1, len(s)):
        if pd.notna(sc.iloc[i]) and np.isfinite(sc.iloc[i]) and pd.notna(s.iloc[i]):
            kama.iloc[i] = kama.iloc[i - 1] + sc.iloc[i] * (s.iloc[i] - kama.iloc[i - 1])
        else:
            kama.iloc[i] = kama.iloc[i - 1]
    return kama

def kalman_filter_slope(
    price: pd.Series,
    process_noise: float = 0.01,
    measurement_noise: float = 1.0,
) -> pd.Series:
    """One-sided local-linear-trend Kalman filter slope (velocity).

    State: [level, slope]
      level_t = level_{t-1} + slope_{t-1} + w
      slope_t = slope_{t-1} + u
    Measurement: price_t = level_t + v
    """
    p = price.astype(float)
    if len(p) == 0:
        return p.copy()

    x = np.array([[p.iloc[0]], [0.0]], dtype=float)
    P = np.array([[1000.0, 0.0], [0.0, 1000.0]], dtype=float)
    F = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=float)
    H = np.array([[1.0, 0.0]], dtype=float)

    q = float(process_noise)
    r = float(measurement_noise)
    Q = np.array([[q / 4.0, q / 2.0], [q / 2.0, q]], dtype=float)
    R = np.array([[r]], dtype=float)

    slopes = np.zeros(len(p), dtype=float)
    for i, yi in enumerate(p.to_numpy(dtype=float)):
        # predict
        x = F @ x
        P = F @ P @ F.T + Q

        if not np.isfinite(yi):
            slopes[i] = x[1, 0]
            continue

        # update
        y = yi - (H @ x)[0, 0]
        S = (H @ P @ H.T + R)[0, 0]
        K = (P @ H.T) / (S + EPS)
        x = x + K * y
        P = (np.eye(2) - K @ H) @ P
        slopes[i] = x[1, 0]

    return pd.Series(slopes, index=p.index, dtype=float)

def compute_price_features(df: pd.DataFrame, bar_minutes: int, cfg: FeatureConfig) -> pd.DataFrame:
    out = df.copy()
    if "price" not in out.columns:
        raise ValueError("Data must contain 'price'.")
    enable_logp = bool(getattr(cfg, "enable_price_logp", True))
    enable_r_bar = bool(getattr(cfg, "enable_price_r_bar", True))
    enable_mom = bool(getattr(cfg, "enable_price_momentum", True))
    enable_vol = bool(getattr(cfg, "enable_price_realized_vol", True))
    enable_T = bool(getattr(cfg, "enable_price_T", True))

    out["logp"] = np.log(out["price"].astype(float).clip(lower=EPS))
    out["r_bar"] = out["logp"].diff()

    # Momentum: logp - logp.shift(k)
    if enable_mom:
        for w_min in cfg.mom_windows_min:
            k = max(int(round(w_min / bar_minutes)), 1)
            out[f"mom_{w_min}m"] = out["logp"] - out["logp"].shift(k)

    # Realized vol: rolling std of r_bar
    if enable_vol:
        for w_min in cfg.vol_windows_min:
            k = max(int(round(w_min / bar_minutes)), 1)
            out[f"vol_{w_min}m"] = out["r_bar"].rolling(k, min_periods=min(k, max(3, k//3))).std()

    # Trend proxy 'T' for leverage transitions in FHMV (simple, causal)
    # Use 3h momentum scaled by 12h vol (robust direction signal).
    if enable_T:
        w_mom = cfg.mom_windows_min[1] if len(cfg.mom_windows_min) > 1 else cfg.mom_windows_min[0]
        w_vol = cfg.vol_windows_min[2] if len(cfg.vol_windows_min) > 2 else cfg.vol_windows_min[-1]
        k_mom = max(int(round(w_mom / bar_minutes)), 1)
        k_vol = max(int(round(w_vol / bar_minutes)), 1)
        mom_tmp = out["logp"] - out["logp"].shift(k_mom)
        vol_tmp = out["r_bar"].rolling(k_vol, min_periods=min(k_vol, max(3, k_vol // 3))).std()
        out["T"] = mom_tmp / (vol_tmp + EPS)

    if getattr(cfg, "enable_price_kalman_slope", True):
        # Kalman trend slope (velocity), normalized by price for scale-invariance.
        vel = kalman_filter_slope(
            out["price"].astype(float),
            process_noise=float(getattr(cfg, "price_kalman_process_noise", 0.01)),
            measurement_noise=float(getattr(cfg, "price_kalman_measurement_noise", 1.0)),
        )
        out["kalman_vel"] = vel
        out["kalman_slope"] = vel / (out["price"].astype(float).clip(lower=EPS))

    if getattr(cfg, "enable_price_vol_adaptive", True):
        # Adaptive volatility on log-returns (same units as vol_* features).
        short_k = max(int(round(cfg.price_vol_adaptive_short_window_min / bar_minutes)), 1)
        long_k = max(int(round(cfg.price_vol_adaptive_long_window_min / bar_minutes)), 1)
        short_vol = out["r_bar"].rolling(short_k, min_periods=min(short_k, max(3, short_k // 3))).std()
        long_vol = out["r_bar"].rolling(long_k, min_periods=min(long_k, max(3, long_k // 3))).std()
        vol_ratio = short_vol / (long_vol + EPS)
        w_min = float(getattr(cfg, "price_vol_adaptive_min_weight", 0.3))
        w = vol_ratio.clip(lower=w_min, upper=1.0)
        out["vol_adaptive"] = w * short_vol + (1.0 - w) * long_vol
        out["vol_ratio_short_long"] = vol_ratio

    # Drop disabled outputs (compute still uses internal intermediates above).
    if not enable_mom:
        mom_cols = [f"mom_{w_min}m" for w_min in cfg.mom_windows_min]
        out = out.drop(columns=[c for c in mom_cols if c in out.columns], errors="ignore")
    if not enable_vol:
        vol_cols = [f"vol_{w_min}m" for w_min in cfg.vol_windows_min]
        out = out.drop(columns=[c for c in vol_cols if c in out.columns], errors="ignore")
    if not enable_T and "T" in out.columns:
        out = out.drop(columns=["T"])

    if not enable_logp and "logp" in out.columns:
        out = out.drop(columns=["logp"])
    if not enable_r_bar and "r_bar" in out.columns:
        out = out.drop(columns=["r_bar"])

    return out

def compute_liquidation_features(df: pd.DataFrame, bar_minutes: int, cfg: FeatureConfig) -> pd.DataFrame:
    out = df.copy()

    enable_logTotalP = bool(getattr(cfg, "enable_liq_logTotalP", True))
    enable_sdom = bool(getattr(cfg, "enable_liq_sdom", True))
    enable_dom = bool(getattr(cfg, "enable_liq_dom", True))
    enable_rpn = bool(getattr(cfg, "enable_liq_rpn", True))
    enable_z = bool(getattr(cfg, "enable_liq_zscores", True))
    enable_deltas = bool(getattr(cfg, "enable_liq_deltas", True))

    # Require base fields, but be graceful if they are missing.
    if enable_logTotalP and "TotalP_eff" in out.columns:
        out["logTotalP"] = np.log1p(out["TotalP_eff"].astype(float).clip(lower=0.0))

    # Prefer provided sdom/dom if they already exist (e.g. diff_dom_ls_cwt_kf -> sdom).
    # Fallback: derive from NetP_eff and TotalP_eff.
    if enable_sdom:
        if "sdom" in out.columns:
            out["sdom"] = out["sdom"].astype(float)
        elif "NetP_eff" in out.columns and "TotalP_eff" in out.columns:
            total = out["TotalP_eff"].astype(float).clip(lower=0.0)
            net = out["NetP_eff"].astype(float)
            out["sdom"] = net / (total + EPS)

    if enable_dom:
        if "dom" in out.columns:
            out["dom"] = out["dom"].astype(float)
        elif "sdom" in out.columns:
            # If sdom is provided (signed), dom is its absolute value.
            out["dom"] = out["sdom"].astype(float).abs()
        elif "NetP_eff" in out.columns and "TotalP_eff" in out.columns:
            total = out["TotalP_eff"].astype(float).clip(lower=0.0)
            net = out["NetP_eff"].astype(float)
            out["dom"] = np.abs(net) / (total + EPS)

    # Robust z-scores on a rolling past window (for stability across drift)
    base_cols: List[str] = []
    if enable_logTotalP:
        base_cols.append("logTotalP")
    if enable_dom:
        base_cols.append("dom")
    if enable_sdom:
        base_cols.append("sdom")
    if enable_rpn:
        base_cols.append("RPN")

    if enable_z:
        z_k = max(int(round(cfg.liq_z_window_min / bar_minutes)), 1)
        for c in base_cols:
            if c not in out.columns:
                continue
            med = out[c].rolling(z_k, min_periods=max(20, z_k // 3)).median()
            mad = (out[c] - med).abs().rolling(z_k, min_periods=max(20, z_k // 3)).median()
            out[f"z_{c}"] = (out[c] - med) / (1.4826 * mad + EPS)

    if enable_deltas:
        # Burst / acceleration features: changes
        for c in base_cols:
            if c in out.columns:
                out[f"d1_{c}"] = out[c].diff()
                out[f"d3_{c}"] = out[c].diff(3)

    # Liquidation side magnitudes (if provided)
    if "fll_cwt_kf" in out.columns and "fsl_cwt_kf" in out.columns:
        if getattr(cfg, "enable_liq_spike_kama", True):
            w_steps = max(int(round(cfg.liq_spike_window_min / bar_minutes)), 1)
            fll_s = signed_log1p(out["fll_cwt_kf"])
            fsl_s = signed_log1p(out["fsl_cwt_kf"])
            out["fll_spike_kama"] = fll_s - calculate_kama(
                fll_s, window=w_steps, fast_ema=cfg.liq_kama_fast_ema, slow_ema=cfg.liq_kama_slow_ema
            )
            out["fsl_spike_kama"] = fsl_s - calculate_kama(
                fsl_s, window=w_steps, fast_ema=cfg.liq_kama_fast_ema, slow_ema=cfg.liq_kama_slow_ema
            )

        if getattr(cfg, "enable_liq_roc", True):
            span = max(int(round(cfg.liq_roc_smooth_window_min / bar_minutes)), 1)

            def _roc_pair(x: pd.Series, prefix: str) -> None:
                xs = signed_log1p(x)
                xsm = xs.ewm(span=span, adjust=False, min_periods=max(3, span // 3)).mean()
                roc1 = xsm.diff()
                out[f"{prefix}_roc1"] = roc1
                out[f"{prefix}_roc2"] = roc1.diff()

            _roc_pair(out["fll_cwt_kf"], "fll")
            _roc_pair(out["fsl_cwt_kf"], "fsl")

    # Drop disabled outputs (even if present in input).
    if not enable_logTotalP:
        out = out.drop(columns=[c for c in ["logTotalP", "z_logTotalP", "d1_logTotalP", "d3_logTotalP"] if c in out.columns], errors="ignore")
    if not enable_sdom:
        out = out.drop(columns=[c for c in ["sdom", "z_sdom", "d1_sdom", "d3_sdom"] if c in out.columns], errors="ignore")
    if not enable_dom:
        out = out.drop(columns=[c for c in ["dom", "z_dom", "d1_dom", "d3_dom"] if c in out.columns], errors="ignore")
    if not enable_rpn:
        out = out.drop(columns=[c for c in ["RPN", "z_RPN", "d1_RPN", "d3_RPN"] if c in out.columns], errors="ignore")
    if not enable_z:
        out = out.drop(columns=[c for c in ["z_logTotalP", "z_sdom", "z_dom", "z_RPN"] if c in out.columns], errors="ignore")
    if not enable_deltas:
        out = out.drop(columns=[c for c in ["d1_logTotalP", "d3_logTotalP", "d1_sdom", "d3_sdom", "d1_dom", "d3_dom", "d1_RPN", "d3_RPN"] if c in out.columns], errors="ignore")

    if not bool(getattr(cfg, "enable_liq_spike_kama", True)):
        out = out.drop(columns=[c for c in ["fll_spike_kama", "fsl_spike_kama"] if c in out.columns], errors="ignore")
    if not bool(getattr(cfg, "enable_liq_roc", True)):
        out = out.drop(columns=[c for c in ["fll_roc1", "fll_roc2", "fsl_roc1", "fsl_roc2"] if c in out.columns], errors="ignore")

    return out

def compute_state_features(df: pd.DataFrame, bar_minutes: int, cfg: FeatureConfig) -> pd.DataFrame:
    out = df.copy()

    enable_probs = bool(getattr(cfg, "enable_hmm_probs", True))
    enable_entropy = bool(getattr(cfg, "enable_hmm_entropy", True))
    enable_conf = bool(getattr(cfg, "enable_hmm_conf", True))
    enable_duration = bool(getattr(cfg, "enable_hmm_duration", True))

    # Soft posterior features if present
    p_cols = [c for c in out.columns if c.startswith("p_state_")]
    maxp_series: Optional[pd.Series] = None
    if p_cols:
        p = out[p_cols].astype(float).clip(lower=0.0)
        p = p.div(p.sum(axis=1) + EPS, axis=0)
        if enable_entropy:
            out["hmm_entropy"] = -(p * np.log(p + EPS)).sum(axis=1)
        if enable_entropy or (enable_conf and "hmm_state_conf" not in out.columns):
            maxp_series = p.max(axis=1)
            if enable_entropy:
                out["hmm_maxp"] = maxp_series
    elif "hmm_state" in out.columns:
        # fallback: one-hot
        if enable_probs:
            for s in [1, 2, 3, 4, 5]:
                out[f"p_state_{s}"] = (out["hmm_state"].astype(int) == s).astype(float)
        if enable_entropy:
            out["hmm_entropy"] = 0.0
            out["hmm_maxp"] = 1.0
        if enable_conf and "hmm_state_conf" not in out.columns:
            maxp_series = pd.Series(1.0, index=out.index)

    if enable_conf:
        if "hmm_state_conf" in out.columns:
            out["hmm_conf"] = out["hmm_state_conf"].astype(float)
        else:
            out["hmm_conf"] = maxp_series if maxp_series is not None else 1.0

    # Duration/age in current hard state (causal given the provided state sequence)
    if enable_duration and "hmm_state" in out.columns:
        s = out["hmm_state"].astype(int)
        # episode id increments on change
        episode_id = (s != s.shift(1)).cumsum()
        out["episode_id"] = episode_id.astype(int)
        out["age_in_state"] = out.groupby("episode_id").cumcount().astype(int)
        out["prev_state"] = s.groupby(out["episode_id"]).transform(lambda x: x.iloc[0]).shift(1)
        # situation code (prev_state -> current_state)
        out["situation"] = (out["prev_state"].fillna(0).astype(int) * 10 + s).astype(int)
        # Age buckets (for models that want nonlinearity but keep it stable)
        # Buckets in bars: [0,6)=<=1h, [6,18)=<=3h, [18,72)=<=12h, [72,inf)=late
        a = out["age_in_state"].astype(float)
        out["age_bucket"] = pd.cut(a, bins=[-0.5, 5.5, 17.5, 71.5, 1e9], labels=[0, 1, 2, 3]).astype(float)

    # Drop disabled outputs (even if present in input).
    if not enable_probs:
        drop_p = [c for c in out.columns if c.startswith("p_state_")]
        if drop_p:
            out = out.drop(columns=drop_p)
    if not enable_entropy:
        out = out.drop(columns=[c for c in ["hmm_entropy", "hmm_maxp"] if c in out.columns], errors="ignore")
    if not enable_conf and "hmm_conf" in out.columns:
        out = out.drop(columns=["hmm_conf"])
    if not enable_duration:
        out = out.drop(
            columns=[c for c in ["episode_id", "age_in_state", "prev_state", "situation", "age_bucket"] if c in out.columns],
            errors="ignore",
        )

    return out

def _mad_roll(x: pd.Series, k: int, minp: int) -> pd.Series:
    med = x.rolling(k, min_periods=minp).median()
    mad = (x - med).abs().rolling(k, min_periods=minp).median()
    return 1.4826 * mad

def student_t_kalman_local_level(z: np.ndarray, q: float, r: float, nu: float) -> Tuple[np.ndarray, np.ndarray]:
    """One-sided (filtering) robust local-level model with Student-t measurement.

    x_t = x_{t-1} + w_t,  w~N(0,q)
    z_t = x_t + v_t,      v~t_nu(0,r)

    Returns:
        x_filt: filtered latent state
        w_meas: robustness weights in (0,1]
    """
    T = len(z)
    x = np.zeros(T, dtype=float)
    P = 1.0  # initial variance
    wts = np.ones(T, dtype=float)
    for t in range(T):
        # predict
        x_pred = x[t-1] if t > 0 else 0.0
        P_pred = P + q if t > 0 else 1.0 + q

        if not np.isfinite(z[t]):
            x[t] = x_pred
            P = P_pred
            wts[t] = 0.0
            continue

        innov = z[t] - x_pred
        S = P_pred + r
        s2 = (innov * innov) / (S + EPS)
        # Student-t weight (downweight large innovations)
        w = (nu + 1.0) / (nu + s2 + EPS)
        w = float(np.clip(w, 1e-3, 1.0))
        r_eff = r / w

        K = P_pred / (P_pred + r_eff + EPS)
        x_filt = x_pred + K * innov
        P = (1.0 - K) * P_pred

        x[t] = x_filt
        wts[t] = w
    return x, wts

def compute_difference_features(df: pd.DataFrame, bar_minutes: int, cfg: FeatureConfig) -> pd.DataFrame:
    """Compute strictly-causal difference features if mu_mix is available, otherwise use provided x/kind.

    Alignment follows btc_difference_plan_and_design.md:
      - error is timestamped at *event time* t
      - uses mu_{t-h} and return from P_{t-h} to P_t
    """
    out = df.copy()
    if not bool(getattr(cfg, "enable_difference", True)):
        # Drop all difference-related derived outputs (keep other feature blocks).
        drop_cols = ["x", "kind", "kind_enc", "diff_err", "diff_z", "kalman_w", "x_abs", "dx", "dx3"]
        return out.drop(columns=[c for c in drop_cols if c in out.columns], errors="ignore")

    enable_kind_enc = bool(getattr(cfg, "enable_difference_kind_enc", True))
    enable_x_transforms = bool(getattr(cfg, "enable_difference_x_transforms", True))

    h_steps = int(round(cfg.horizon_minutes / bar_minutes))

    if cfg.recompute_difference_if_possible and "mu_mix" in out.columns and "price" in out.columns:
        # Event-time realized 30m simple return (using price ratio)
        P = out["price"].astype(float)
        ret_real = P / P.shift(h_steps) - 1.0
        mu_used = out["mu_mix"].astype(float).shift(h_steps)
        err = ret_real - mu_used

        # Robust scale via rolling MAD (past-only)
        k = max(int(round(cfg.diff_mad_lookback_min / bar_minutes)), 1)
        sigma = _mad_roll(err, k=k, minp=max(200, k//5))
        z = err / (sigma + EPS)

        x_filt, w_meas = student_t_kalman_local_level(
            z.to_numpy(dtype=float),
            q=float(cfg.kalman_q),
            r=float(cfg.kalman_r),
            nu=float(cfg.kalman_nu),
        )

        out["diff_err"] = err
        out["diff_z"] = z
        out["x"] = x_filt
        out["kalman_w"] = w_meas

        # kind via fixed thresholds on x (you can later switch to state-conditional rolling thresholds)
        # conservative defaults; tune in config/backtest.
        enter_hi, exit_hi = 2.0, 1.0
        enter_lo, exit_lo = -2.0, -1.0
        kind = []
        state = "medium"
        for xt in out["x"].to_numpy(dtype=float):
            if state == "medium":
                if xt >= enter_hi:
                    state = "high"
                elif xt <= enter_lo:
                    state = "low"
            elif state == "high":
                if xt <= exit_hi:
                    state = "medium"
            elif state == "low":
                if xt >= exit_lo:
                    state = "medium"
            kind.append(state)
        out["kind"] = pd.Series(kind, index=out.index)

    # Encode kind (if present)
    if enable_kind_enc and "kind" in out.columns:
        mapping = {"high": 1.0, "medium": 0.0, "low": -1.0}
        out["kind_enc"] = out["kind"].astype(str).map(mapping).astype(float)

    # Additional stable transforms
    if enable_x_transforms and "x" in out.columns:
        out["x_abs"] = out["x"].abs()
        out["dx"] = out["x"].diff()
        out["dx3"] = out["x"].diff(3)

    if not enable_kind_enc and "kind_enc" in out.columns:
        out = out.drop(columns=["kind_enc"])
    if not enable_x_transforms:
        out = out.drop(columns=[c for c in ["x_abs", "dx", "dx3"] if c in out.columns], errors="ignore")

    return out

def resample_to_decision_bars(df: pd.DataFrame, bar_minutes: int, decision_minutes: int) -> pd.DataFrame:
    """Resample base-bar dataframe to decision cadence.

    Intended for your setup where raw data can be 10m but trading cadence is 30m.
    We resample to decision bars and use *end-of-window* values for state-like signals
    and *sum/mean* for flow-like signals.

    This is causal as long as you only trade on the bar close.
    """
    if decision_minutes == bar_minutes:
        return df.copy()

    if decision_minutes % bar_minutes != 0:
        raise ValueError("decision_minutes must be multiple of bar_minutes")

    rule = f"{decision_minutes}min"
    out = pd.DataFrame(index=df.resample(rule).last().index)

    # price: use last
    if "price" in df.columns:
        out["price"] = df["price"].resample(rule).last()

    # Sum flow-like fields across the window
    for c in ["TotalP_eff", "NetP_eff", "fll_cwt_kf", "fsl_cwt_kf"]:
        if c in df.columns:
            out[c] = df[c].resample(rule).sum()

    # Mean for ratios/probabilities and smoothed indicators
    mean_cols = [
        c
        for c in df.columns
        if c
        in {
            "RPN",
            "z_RPN",
            "hmm_state_conf",
            "hmm_conf",
            "hmm_entropy",
            "hmm_maxp",
            "x",
            "kind_enc",
            "logTotalP",
            "dom",
            "sdom",
            "z_logTotalP",
            "z_dom",
            "z_sdom",
        }
    ]
    for c in mean_cols:
        if c in df.columns:
            out[c] = df[c].resample(rule).mean()

    # Hard state: take last
    for c in ["hmm_state", "kind", "episode_id", "age_in_state", "age_bucket", "situation", "prev_state"]:
        if c in df.columns:
            out[c] = df[c].resample(rule).last()

    # p_state soft features: take mean (probabilities across window)
    p_cols = [c for c in df.columns if c.startswith("p_state_")]
    for c in p_cols:
        out[c] = df[c].resample(rule).mean()

    # Price features recomputed later at decision cadence
    out = out.dropna(subset=["price"]).copy()
    return out

def build_feature_matrix(raw_df: pd.DataFrame, cfg: FeatureConfig) -> Tuple[pd.DataFrame, int]:
    """Main feature pipeline.

    Returns:
        df_feat: features at base bar frequency (sorted, indexed by time)
        bar_minutes: inferred or configured base bar size
    """
    df = validate_and_sort(raw_df)
    df = canonicalize_input_columns(df)
    bar_minutes = cfg.bar_minutes or infer_bar_minutes(df.index)

    df = compute_price_features(df, bar_minutes=bar_minutes, cfg=cfg)
    df = compute_liquidation_features(df, bar_minutes=bar_minutes, cfg=cfg)
    df = compute_state_features(df, bar_minutes=bar_minutes, cfg=cfg)
    df = compute_difference_features(df, bar_minutes=bar_minutes, cfg=cfg)

    return df, bar_minutes

def default_fhmv_feature_columns(df: pd.DataFrame) -> List[str]:
    """Select a compute-efficient, production-stable feature set for FHMV.

    Principle:
    - Keep D small (≈10–18) because FHMV emissions are expensive (Student-t mixtures in D dims).
    - Prefer robust, slowly-varying signals to avoid micro-chatter.
    - Prefer *soft* HMM probabilities (continuous) over hard states (jumpiness).

    This default is conservative. Add more features only if they improve OOS results.
    """
    cols: List[str] = []

    # Liquidation (direction + stress), robustly normalized
    for c in ["z_logTotalP", "z_sdom", "z_RPN"]:
        if c in df.columns:
            cols.append(c)
    # Prefer spike features if available (side-specific liquidation burstiness)
    spike_cols = [c for c in ["fll_spike_kama", "fsl_spike_kama"] if c in df.columns]
    cols += spike_cols
    if not spike_cols:
        for c in ["dom", "d1_logTotalP"]:
            if c in df.columns:
                cols.append(c)

    # Soft regime probabilities (5 dims)
    p_cols = sorted([c for c in df.columns if c.startswith("p_state_")])
    cols += p_cols

    # Confidence + duration (duration is critical for liquidation exhaustion logic)
    for c in ["hmm_conf", "age_in_state", "duration"]:
        if c in df.columns:
            cols.append(c)

    # MOE forecast (if available). This is known at time t and can stabilize regimes.
    for c in ["mu_mix"]:
        if c in df.columns:
            cols.append(c)

    # Difference (filtered error regime)
    for c in ["x", "kind_enc"]:
        if c in df.columns:
            cols.append(c)

    # Price action (single scale to avoid overfitting)
    if "T" in df.columns:
        cols.append("T")
    # Prefer Kalman slope + adaptive vol; fallback to classic momentum/vol if missing.
    if "kalman_slope" in df.columns:
        cols.append("kalman_slope")
    elif "mom_180m" in df.columns:
        cols.append("mom_180m")

    if "vol_adaptive" in df.columns:
        cols.append("vol_adaptive")
    elif "vol_180m" in df.columns:
        cols.append("vol_180m")

    # Deduplicate while preserving order
    seen = set()
    out_cols = []
    for c in cols:
        if c not in seen:
            seen.add(c)
            out_cols.append(c)

    return out_cols
