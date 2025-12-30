from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

try:
    from sklearn.cluster import KMeans
    SKLEARN = True
except Exception:
    SKLEARN = False
    KMeans = None

EPS = 1e-12
FHMV6_REGIME_NAMES: List[str] = ["ST", "VT", "RC", "RHA", "HPEM", "AMB"]

def forward_returns(price: pd.Series, horizon_steps: int, log: bool = True) -> pd.Series:
    if log:
        return np.log(price.shift(-horizon_steps) / price)  # log return
    return price.shift(-horizon_steps) / price - 1.0

def weighted_mean(x: np.ndarray, w: np.ndarray) -> float:
    s = np.sum(w)
    if s <= EPS:
        return float(np.nan)
    return float(np.sum(w * x) / s)

def weighted_var(x: np.ndarray, w: np.ndarray) -> float:
    s = np.sum(w)
    if s <= EPS:
        return float(np.nan)
    mu = np.sum(w * x) / s
    return float(np.sum(w * (x - mu) ** 2) / s)

def weighted_cvar(x: np.ndarray, w: np.ndarray, alpha: float = 0.05) -> float:
    """Weighted CVaR of x at level alpha (left tail).
    Returns the mean of the worst-alpha fraction of outcomes.
    """
    # sort by x ascending
    idx = np.argsort(x)
    x_sorted = x[idx]
    w_sorted = w[idx]
    w_sorted = np.clip(w_sorted, 0.0, None)
    tot = w_sorted.sum()
    if tot <= EPS:
        return float(np.nan)
    cum = np.cumsum(w_sorted) / tot
    mask = cum <= alpha
    if not np.any(mask):
        # take the smallest point
        return float(x_sorted[0])
    return float(np.sum(x_sorted[mask] * w_sorted[mask]) / (w_sorted[mask].sum() + EPS))

@dataclass
class RegimeStats:
    mu: np.ndarray
    vol: np.ndarray
    cvar5: np.ndarray
    stress: np.ndarray

def compute_regime_stats(
    probs: np.ndarray,
    y_fwd: np.ndarray,
    stress_proxy: Optional[np.ndarray] = None,
) -> RegimeStats:
    """Compute weighted stats per regime from training data."""
    probs = np.asarray(probs, dtype=float)
    y = np.asarray(y_fwd, dtype=float)
    K = probs.shape[1]

    mu = np.zeros(K, dtype=float)
    vol = np.zeros(K, dtype=float)
    cvar5 = np.zeros(K, dtype=float)
    stress = np.zeros(K, dtype=float)

    for k in range(K):
        w = probs[:, k]
        # Exclude nan y
        mask = np.isfinite(y) & np.isfinite(w)
        yy = y[mask]
        ww = w[mask]
        mu[k] = weighted_mean(yy, ww)
        var = weighted_var(yy, ww)
        vol[k] = float(np.sqrt(max(var, 0.0)))
        cvar5[k] = weighted_cvar(yy, ww, alpha=0.05)
        if stress_proxy is not None:
            sp = np.asarray(stress_proxy, dtype=float)[mask]
            stress[k] = weighted_mean(sp, ww)
        else:
            stress[k] = 0.0
    return RegimeStats(mu=mu, vol=vol, cvar5=cvar5, stress=stress)

def build_combined_to_final_mapping(
    stats: RegimeStats,
    num_final: int,
    random_state: int = 7,
) -> Tuple[Dict[int,int], List[str]]:
    """Cluster combined regimes into fewer final regimes for interpretability/stability.

    Clustering features: (mu, vol, stress).
    Then we order clusters by mu to assign labels.
    """
    K = len(stats.mu)
    if num_final >= K:
        mapping = {i: i for i in range(K)}
        names = [f"REGIME_{i}" for i in range(K)]
        return mapping, names

    X = np.column_stack([stats.mu, stats.vol, stats.stress])
    # Fill NaNs with medians
    for j in range(X.shape[1]):
        col = X[:, j]
        med = np.nanmedian(col)
        col[~np.isfinite(col)] = med
        X[:, j] = col

    if SKLEARN:
        km = KMeans(n_clusters=num_final, random_state=random_state, n_init=20)
        labels = km.fit_predict(X)
    else:
        # fallback: quantile bucketing by mu
        ranks = np.argsort(stats.mu)
        labels = np.zeros(K, dtype=int)
        for idx, state in enumerate(ranks):
            labels[state] = int(idx * num_final / K)

    # Order clusters by cluster mean mu
    cluster_mu = []
    for c in range(num_final):
        mask = labels == c
        cluster_mu.append((c, float(np.nanmean(stats.mu[mask]))))
    cluster_mu.sort(key=lambda x: x[1])
    cluster_order = {c: i for i, (c, _) in enumerate(cluster_mu)}  # low mu -> 0

    # Map combined idx -> ordered cluster idx
    mapping: Dict[int,int] = {}
    for i in range(K):
        mapping[i] = cluster_order[int(labels[i])]

    # Name final regimes by ordered mu (bear->bull)
    names = []
    for i in range(num_final):
        if i == 0:
            names.append("BEARISH")
        elif i == num_final - 1:
            names.append("BULLISH")
        elif i < num_final/2:
            names.append(f"BEARISH_{i}")
        elif i == int(num_final/2):
            names.append("NEUTRAL")
        else:
            names.append(f"BULLISH_{i}")
    return mapping, names


def _pick_first_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for c in candidates:
        if c in df.columns:
            return c
    return None


def _robust_minmax(x: np.ndarray, q_low: float = 0.05, q_high: float = 0.95) -> Tuple[float, float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return 0.0, 1.0
    lo = float(np.nanquantile(x, q_low))
    hi = float(np.nanquantile(x, q_high))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo + EPS:
        med = float(np.nanmedian(x))
        return med - 1.0, med + 1.0
    return lo, hi


def _normalize_unit(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    den = float(hi - lo)
    if not np.isfinite(den) or den <= EPS:
        return np.full_like(np.asarray(x, dtype=float), 0.5, dtype=float)
    z = (np.asarray(x, dtype=float) - lo) / den
    return np.clip(z, 0.0, 1.0)


def _state_weighted_mean(probs: np.ndarray, x: np.ndarray) -> np.ndarray:
    probs = np.asarray(probs, dtype=float)
    x = np.asarray(x, dtype=float)
    K = probs.shape[1]
    out = np.zeros(K, dtype=float)
    for k in range(K):
        w = probs[:, k]
        mask = np.isfinite(x) & np.isfinite(w)
        out[k] = weighted_mean(x[mask], w[mask])
    return out


def build_combined_to_fhmv6_mapping(
    df: pd.DataFrame,
    probs_combined: np.ndarray,
) -> Tuple[Dict[int, int], List[str]]:
    """Map combined regimes -> the 6 FHMVResearch regimes.

    Target final regimes:
      - ST (Stable Trend)
      - VT (Volatile Trend)
      - RC (Range-bound/Consolidation)
      - RHA (Reversal/High Absorption)
      - HPEM (High Pressure/Extreme Move)
      - AMB (Ambiguous)

    This is intentionally training-only and uses weighted state profiles + simple scoring.
    """
    probs = np.asarray(probs_combined, dtype=float)
    if probs.ndim != 2:
        raise ValueError("probs_combined must be 2D (T, K).")
    if len(df) != probs.shape[0]:
        raise ValueError(f"df rows ({len(df)}) must match probs_combined rows ({probs.shape[0]}).")

    Kc = probs.shape[1]
    if Kc < len(FHMV6_REGIME_NAMES):
        raise ValueError(
            f"Need at least {len(FHMV6_REGIME_NAMES)} combined states to form FHMV6 regimes; got Kc={Kc}."
        )

    vol_col = _pick_first_column(df, ["vol_adaptive", "vol_180m", "vol_60m", "vol_720m"])
    trend_col = _pick_first_column(df, ["T", "kalman_slope", "mom_180m", "mom_60m", "mom_720m"])
    liq_col = _pick_first_column(df, ["z_logTotalP", "logTotalP", "TotalP_eff"])
    rpn_col = _pick_first_column(df, ["RPN"])
    diff_mag_col = _pick_first_column(df, ["x_abs", "x"])
    kalman_w_col = _pick_first_column(df, ["kalman_w"])

    missing = [name for name, col in [("vol", vol_col), ("trend", trend_col), ("liq", liq_col)] if col is None]
    if missing:
        raise ValueError(f"Missing required columns for FHMV6 mapping: {', '.join(missing)}.")

    vol = df[vol_col].astype(float).to_numpy()
    trend_strength = df[trend_col].astype(float).abs().to_numpy()
    liq = df[liq_col].astype(float).to_numpy()

    # "Absorption" proxy: we do not compute the classical Abs=LM/|ΔP| here; instead we use
    # difference features (computed by compute_difference_features) as a proxy for extreme moves
    # / liquidation inefficacy relative to expected behavior.
    if kalman_w_col is not None:
        w = df[kalman_w_col].astype(float).to_numpy()
        diff_extreme = 1.0 - np.clip(w, 0.0, 1.0)  # larger => more outlier-ish
    elif diff_mag_col is not None:
        if diff_mag_col == "x_abs":
            diff_extreme = df[diff_mag_col].astype(float).to_numpy()
        else:
            diff_extreme = df[diff_mag_col].astype(float).abs().to_numpy()
    else:
        diff_extreme = np.full(len(df), np.nan, dtype=float)

    if rpn_col is not None:
        rpn_bias = (df[rpn_col].astype(float) - 0.5).abs().to_numpy()
    else:
        rpn_bias = np.full(len(df), np.nan, dtype=float)

    # State profiles (probability-weighted means)
    st_vol = _state_weighted_mean(probs, vol)
    st_trend = _state_weighted_mean(probs, trend_strength)
    st_liq = _state_weighted_mean(probs, liq)
    st_rpn = _state_weighted_mean(probs, rpn_bias)
    st_diff = _state_weighted_mean(probs, diff_extreme)

    # Normalize to [0,1] using time-distribution quantiles for stability.
    vol_lo, vol_hi = _robust_minmax(vol)
    trend_lo, trend_hi = _robust_minmax(trend_strength)
    liq_lo, liq_hi = _robust_minmax(liq)
    rpn_lo, rpn_hi = _robust_minmax(rpn_bias)
    diff_lo, diff_hi = _robust_minmax(diff_extreme)

    vol_u = _normalize_unit(st_vol, vol_lo, vol_hi)
    trend_u = _normalize_unit(st_trend, trend_lo, trend_hi)
    liq_u = _normalize_unit(st_liq, liq_lo, liq_hi)
    rpn_u = _normalize_unit(st_rpn, rpn_lo, rpn_hi)
    diff_u = _normalize_unit(st_diff, diff_lo, diff_hi)

    # Regime score heuristics based on FHMVResearch signatures.
    rc_vol_score = np.clip(1.0 - 2.0 * np.abs(vol_u - 0.5), 0.0, 1.0)  # peak at mid vol
    score_st = 2.0 * trend_u + (1.0 - vol_u) + (1.0 - liq_u)
    score_vt = 2.0 * trend_u + vol_u + liq_u + 0.5 * rpn_u
    score_rc = 2.0 * (1.0 - trend_u) + rc_vol_score + (1.0 - rpn_u) + (1.0 - liq_u)
    score_rha = 2.0 * liq_u + vol_u + (1.0 - diff_u) + 0.25 * (1.0 - trend_u)
    score_hpem = 2.0 * liq_u + 2.0 * vol_u + trend_u + diff_u + rpn_u
    score_stack = np.vstack([score_st, score_vt, score_rc, score_rha, score_hpem])  # (5, Kc)

    # Prefer assigning regimes using states with non-trivial occupancy.
    occupancy = probs.sum(axis=0)  # sums to T across states
    occ_min = max(1.0, 0.001 * float(probs.shape[0]))
    active = occupancy >= occ_min
    if active.sum() < len(FHMV6_REGIME_NAMES):
        active = occupancy >= 1.0  # at least one expected bar

    remaining = [i for i in range(Kc) if bool(active[i])]
    if len(remaining) < len(FHMV6_REGIME_NAMES):
        # As a last resort, allow all states (even near-degenerate).
        remaining = list(range(Kc))

    def _take_best(score_vec: np.ndarray) -> int:
        best_i = int(remaining[int(np.argmax(score_vec[remaining]))])
        remaining.remove(best_i)
        return best_i

    chosen_hpem = _take_best(score_hpem)
    chosen_rha = _take_best(score_rha)
    chosen_rc = _take_best(score_rc)
    chosen_vt = _take_best(score_vt)
    chosen_st = _take_best(score_st)

    # AMB: pick the most "unexplained" state (lowest max score among the 5 operational regimes).
    max_oper = score_stack.max(axis=0)
    chosen_amb = int(remaining[int(np.argmin(max_oper[remaining]))])
    remaining.remove(chosen_amb)

    mapping_state_to_name: Dict[int, str] = {
        chosen_st: "ST",
        chosen_vt: "VT",
        chosen_rc: "RC",
        chosen_rha: "RHA",
        chosen_hpem: "HPEM",
        chosen_amb: "AMB",
    }

    # Assign remaining states to their best-fitting regime (incl. AMB as residual).
    # AMB score is highest when no operational regime dominates.
    amb_score = 1.0 / (1.0 + max_oper)
    for i in remaining:
        scores6 = {
            "ST": float(score_st[i]),
            "VT": float(score_vt[i]),
            "RC": float(score_rc[i]),
            "RHA": float(score_rha[i]),
            "HPEM": float(score_hpem[i]),
            "AMB": float(amb_score[i]),
        }
        mapping_state_to_name[i] = max(scores6.items(), key=lambda kv: kv[1])[0]

    name_to_idx = {name: idx for idx, name in enumerate(FHMV6_REGIME_NAMES)}
    mapping: Dict[int, int] = {int(k): int(name_to_idx[v]) for k, v in mapping_state_to_name.items()}
    return mapping, list(FHMV6_REGIME_NAMES)
