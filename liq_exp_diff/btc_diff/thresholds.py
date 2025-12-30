from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class ThresholdSet:
    enter_hi: float
    exit_hi: float
    enter_lo: float
    exit_lo: float


@dataclass(frozen=True)
class ThresholdQuantiles:
    enter_hi_q: float
    exit_hi_q: float
    enter_lo_q: float
    exit_lo_q: float

    def as_list(self) -> List[float]:
        return [self.enter_hi_q, self.exit_hi_q, self.enter_lo_q, self.exit_lo_q]


def _quantiles(x: np.ndarray, qs: List[float]) -> List[float]:
    if x.size == 0:
        return [float("nan")] * len(qs)
    return [float(np.quantile(x, q)) for q in qs]


def compute_thresholds_by_state_from_window(
    x_win: np.ndarray,
    state_win: np.ndarray,
    states: List[int],
    quantiles_by_state: Dict[int, ThresholdQuantiles],
    min_count_per_state: int,
) -> Dict[int, ThresholdSet]:
    """Compute state-conditional hysteresis thresholds from a window (past-only)."""
    missing = [s for s in states if s not in quantiles_by_state]
    if missing:
        raise ValueError(f"Missing quantile config for states: {missing}")

    global_fallback: Dict[int, ThresholdSet] = {}
    for s in states:
        qspec = quantiles_by_state[s]
        qs = qspec.as_list()
        g_enter_hi, g_exit_hi, g_enter_lo, g_exit_lo = _quantiles(x_win, qs)
        global_fallback[s] = ThresholdSet(g_enter_hi, g_exit_hi, g_enter_lo, g_exit_lo)

    out: Dict[int, ThresholdSet] = {}
    for s in states:
        mask = (state_win == s)
        xs = x_win[mask]
        qspec = quantiles_by_state[s]
        qs = qspec.as_list()
        if xs.size < min_count_per_state:
            out[s] = global_fallback[s]
            continue

        ehi, exhi, elo, exlo = _quantiles(xs, qs)
        out[s] = ThresholdSet(ehi, exhi, elo, exlo)
    return out


def build_threshold_schedule_rolling(
    x: np.ndarray,
    state_used: np.ndarray,
    quantiles_by_state: Dict[int, ThresholdQuantiles],
    min_count_per_state: int,
    lookback_points: int,
    recalibration_points: int,
) -> Tuple[pd.DataFrame, Dict[int, np.ndarray]]:
    """
    Build a rolling (walk-forward) threshold schedule.

    Causality:
      At recalibration index i, thresholds are computed from [i-lookback, i) (exclude i).
      The resulting thresholds are applied to indices [i, i+recalibration_points).

    Returns:
      - threshold_schedule_df (per recalibration; audit trail)
      - per-row arrays: enter_hi[i], exit_hi[i], enter_lo[i], exit_lo[i] (state-conditional)
        implemented as dict state -> array, to be selected by state at runtime.
    """
    n = len(x)
    if n == 0:
        raise ValueError("Empty x")
    L = int(lookback_points)
    R = int(recalibration_points)
    if L <= 0 or R <= 0:
        raise ValueError("lookback_points and recalibration_points must be positive")

    states = sorted(list(set(int(s) for s in np.unique(state_used))))
    # arrays: state -> per-row thresholds
    enter_hi = {s: np.full(n, np.nan, dtype=float) for s in states}
    exit_hi  = {s: np.full(n, np.nan, dtype=float) for s in states}
    enter_lo = {s: np.full(n, np.nan, dtype=float) for s in states}
    exit_lo  = {s: np.full(n, np.nan, dtype=float) for s in states}

    rows = []

    # Start after we have enough history
    start = max(L, 1)
    for i in range(start, n, R):
        a = max(0, i - L)
        b = i  # exclude i
        x_win = x[a:b]
        st_win = state_used[a:b]

        thr_map = compute_thresholds_by_state_from_window(
            x_win=x_win,
            state_win=st_win,
            states=states,
            quantiles_by_state=quantiles_by_state,
            min_count_per_state=min_count_per_state,
        )

        j_end = min(n, i + R)
        for s in states:
            enter_hi[s][i:j_end] = thr_map[s].enter_hi
            exit_hi[s][i:j_end]  = thr_map[s].exit_hi
            enter_lo[s][i:j_end] = thr_map[s].enter_lo
            exit_lo[s][i:j_end]  = thr_map[s].exit_lo

            rows.append({
                "recal_index": i,
                "apply_start": i,
                "apply_end": j_end - 1,
                "lookback_start": a,
                "lookback_end": b - 1,
                "state": s,
                "enter_hi": thr_map[s].enter_hi,
                "exit_hi": thr_map[s].exit_hi,
                "enter_lo": thr_map[s].enter_lo,
                "exit_lo": thr_map[s].exit_lo,
                "count_state_in_window": int(np.sum(st_win == s)),
                "count_window": int(len(x_win)),
            })

    schedule = pd.DataFrame(rows)
    return schedule, {"enter_hi": enter_hi, "exit_hi": exit_hi, "enter_lo": enter_lo, "exit_lo": exit_lo}


def compute_thresholds_train_test(
    x_train: np.ndarray,
    state_train: np.ndarray,
    states: List[int],
    quantiles_by_state: Dict[int, ThresholdQuantiles],
    min_count_per_state: int,
) -> Dict[int, ThresholdSet]:
    return compute_thresholds_by_state_from_window(
        x_win=x_train,
        state_win=state_train,
        states=states,
        quantiles_by_state=quantiles_by_state,
        min_count_per_state=min_count_per_state,
    )
