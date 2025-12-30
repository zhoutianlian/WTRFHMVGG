from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Segment:
    kind: str  # "high" or "low"
    start_idx: int
    end_idx: int


def label_points_from_segments(
    n_points: int,
    segments: List[Segment],
    default_kind: str = "medium",
    start_offset: int = 0,
) -> np.ndarray:
    """
    Build a per-point label array ("high" / "low" / default_kind) from segments.

    Args:
        n_points: total length of the series being labeled.
        segments: list of contiguous segments (indices are relative to the series that was segmented).
        default_kind: label for points not inside any segment.
        start_offset: add this to segment indices (useful when segments were built on a sliced view).
    """
    labels = np.full(int(n_points), default_kind, dtype=object)
    if n_points <= 0:
        return labels

    for seg in segments:
        a = max(0, int(seg.start_idx) + start_offset)
        b = min(int(seg.end_idx) + start_offset, n_points - 1)
        if a > b:
            continue
        labels[a : b + 1] = seg.kind
    return labels


def _merge_gaps(segments: List[Segment], merge_gap_points: int) -> List[Segment]:
    if not segments:
        return segments
    segments = sorted(segments, key=lambda s: (s.kind, s.start_idx))
    merged: List[Segment] = []
    for seg in segments:
        if not merged:
            merged.append(seg)
            continue
        last = merged[-1]
        if seg.kind == last.kind and seg.start_idx - last.end_idx - 1 <= merge_gap_points:
            merged[-1] = Segment(last.kind, last.start_idx, seg.end_idx)
        else:
            merged.append(seg)
    return merged


def extract_segments_state_conditional_hysteresis(
    x: np.ndarray,
    state_used: np.ndarray,
    thr_arrays: Dict[str, Dict[int, np.ndarray]],
    min_len_points: int,
    merge_gap_points: int,
    start_index: int = 0,
) -> List[Segment]:
    """
    Extract segments using per-row, state-conditional hysteresis thresholds.

    Note:
      This function applies offline post-processing (min duration + gap merging) which can
      retroactively change labels for earlier points. Do not use it to generate a per-row
      trading signal without an explicit delay.

    thr_arrays:
      {
        "enter_hi": {state: array[n]},
        "exit_hi":  {state: array[n]},
        "enter_lo": {state: array[n]},
        "exit_lo":  {state: array[n]},
      }
    """
    n = len(x)
    segs: List[Segment] = []
    mode = 0  # 0 neutral, +1 high, -1 low
    start = -1

    for i in range(start_index, n):
        s = int(state_used[i])
        # if thresholds are NaN (warmup), skip
        ehi = thr_arrays["enter_hi"][s][i]
        exhi = thr_arrays["exit_hi"][s][i]
        elo = thr_arrays["enter_lo"][s][i]
        exlo = thr_arrays["exit_lo"][s][i]
        if np.isnan(ehi) or np.isnan(exhi) or np.isnan(elo) or np.isnan(exlo):
            continue

        v = x[i]

        if mode == 0:
            if v >= ehi:
                mode = +1
                start = i
            elif v <= elo:
                mode = -1
                start = i
        elif mode == +1:
            if v <= exhi:
                segs.append(Segment("high", start, i))
                mode = 0
                start = -1
        elif mode == -1:
            if v >= exlo:
                segs.append(Segment("low", start, i))
                mode = 0
                start = -1

    if mode != 0 and start >= 0:
        segs.append(Segment("high" if mode == +1 else "low", start, n - 1))

    segs = [s for s in segs if (s.end_idx - s.start_idx + 1) >= min_len_points]
    segs = _merge_gaps(segs, merge_gap_points=merge_gap_points)
    return segs


def label_points_state_conditional_hysteresis_online(
    x: np.ndarray,
    state_used: np.ndarray,
    thr_arrays: Dict[str, Dict[int, np.ndarray]],
    start_index: int = 0,
    default_kind: str = "medium",
) -> np.ndarray:
    """
    Causal per-point `kind` labeling using the hysteresis state machine only.

    This is online/streaming safe: each label at i depends only on (x[i], state_used[i])
    and thresholds at i. It does not apply any retroactive post-processing.
    """
    n = len(x)
    labels = np.full(int(n), default_kind, dtype=object)
    mode = 0  # 0 neutral, +1 high, -1 low

    for i in range(int(start_index), n):
        s = int(state_used[i])
        ehi = thr_arrays["enter_hi"][s][i]
        exhi = thr_arrays["exit_hi"][s][i]
        elo = thr_arrays["enter_lo"][s][i]
        exlo = thr_arrays["exit_lo"][s][i]
        if np.isnan(ehi) or np.isnan(exhi) or np.isnan(elo) or np.isnan(exlo):
            labels[i] = default_kind
            mode = 0
            continue

        v = x[i]
        if mode == 0:
            if v >= ehi:
                mode = +1
                labels[i] = "high"
            elif v <= elo:
                mode = -1
                labels[i] = "low"
            else:
                labels[i] = default_kind
        elif mode == +1:
            labels[i] = "high"
            if v <= exhi:
                mode = 0
        elif mode == -1:
            labels[i] = "low"
            if v >= exlo:
                mode = 0

    return labels


def summarize_segments(
    df: pd.DataFrame,
    segments: List[Segment],
    time_col: str,
    state_col: str,
    x_col: str,
    z_col: str,
    err_col: str,
    ret_col: str,
    weight_col: str,
) -> pd.DataFrame:
    cols = [
        "kind",
        "start_utc",
        "end_utc",
        "duration_minutes",
        "duration_hours",
        "n_points",
        "score",
        "x_mean",
        "x_max",
        "x_min",
        "z_mean",
        "z_max",
        "z_min",
        "err_mean",
        "err_max",
        "err_min",
        "ret_mean",
        "ret_max",
        "ret_min",
        "weight_mean",
        "weight_min",
        "dominant_state",
        "state_counts",
    ]
    rows = []
    for seg in segments:
        sub = df.iloc[seg.start_idx : seg.end_idx + 1]
        t0 = sub[time_col].iloc[0]
        t1 = sub[time_col].iloc[-1]
        duration_minutes = (t1 - t0).total_seconds() / 60.0 + 10.0

        sc = sub[state_col].astype(int).value_counts().to_dict()
        dominant_state = max(sc.items(), key=lambda kv: kv[1])[0]

        x_mean = float(sub[x_col].mean())
        n = len(sub)
        score = x_mean * math.sqrt(n) if seg.kind == "high" else (-x_mean) * math.sqrt(n)

        rows.append(
            dict(
                kind=seg.kind,
                start_utc=t0,
                end_utc=t1,
                duration_minutes=duration_minutes,
                duration_hours=duration_minutes / 60.0,
                n_points=n,
                score=float(score),
                x_mean=x_mean,
                x_max=float(sub[x_col].max()),
                x_min=float(sub[x_col].min()),
                z_mean=float(sub[z_col].mean()),
                z_max=float(sub[z_col].max()),
                z_min=float(sub[z_col].min()),
                err_mean=float(sub[err_col].mean()),
                err_max=float(sub[err_col].max()),
                err_min=float(sub[err_col].min()),
                ret_mean=float(sub[ret_col].mean()),
                ret_max=float(sub[ret_col].max()),
                ret_min=float(sub[ret_col].min()),
                weight_mean=float(sub[weight_col].mean()),
                weight_min=float(sub[weight_col].min()),
                dominant_state=int(dominant_state),
                state_counts=json.dumps({int(k): int(v) for k, v in sc.items()}, sort_keys=True),
            )
        )

    out = pd.DataFrame(rows, columns=cols)
    if not out.empty:
        out = out.sort_values("score", ascending=False).reset_index(drop=True)
    return out
