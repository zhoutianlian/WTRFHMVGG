from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .io import read_input_csv
from .transforms import build_event_time_error_features
from .kalman import student_t_local_level_kalman
from .thresholds import (
    build_threshold_schedule_rolling,
    compute_thresholds_train_test,
)
from .segments import (
    extract_segments_state_conditional_hysteresis,
    summarize_segments,
    label_points_state_conditional_hysteresis_online,
)


def _train_test_split_indices(df: pd.DataFrame, cfg: PipelineConfig) -> tuple[int, int]:
    n = len(df)
    if cfg.train_end_time_utc:
        t_end = pd.to_datetime(cfg.train_end_time_utc, utc=True)
        idx = int(np.searchsorted(df[cfg.time_col].to_numpy(), t_end.to_datetime64(), side="right"))
        idx = max(1, min(n - 1, idx))
        return idx, n
    else:
        idx = int(max(1, min(n - 1, round(n * cfg.train_fraction))))
        return idx, n


def run_pipeline(input_csv: str | Path, output_dir: str | Path, cfg: PipelineConfig) -> Dict[str, Path]:
    input_csv = Path(input_csv)
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)

    df0 = read_input_csv(str(input_csv))
    input_cols = list(df0.columns)

    # Features: event-time error, robust scale, normalized z
    df = build_event_time_error_features(
        df0,
        time_col=cfg.time_col,
        price_col=cfg.price_col,
        expected_return_col=cfg.expected_return_col,
        state_col=cfg.state_col,
        horizon_steps=cfg.horizon_steps,
        state_alignment=cfg.state_alignment,
        mad_window=cfg.mad_window,
        mad_min_periods=cfg.mad_min_periods,
    )

    y = df["z"].to_numpy(dtype=float)
    x, P, w = student_t_local_level_kalman(
        y=y,
        q=cfg.kalman_q,
        r=cfg.kalman_r,
        nu=cfg.kalman_nu,
        P0=cfg.kalman_P0,
        x0=cfg.kalman_x0,
    )
    df["x"] = x
    df["x_var"] = P
    df["kalman_weight"] = w

    state_used = df["state_used"].to_numpy(dtype=int)
    states = sorted(list(set(int(s) for s in np.unique(state_used))))
    quantiles_by_state = cfg.quantiles_by_state(states)

    artifacts: Dict[str, Path] = {}

    cfg_path = outdir / "config.json"
    cfg.to_json(cfg_path)
    artifacts["config"] = cfg_path

    if cfg.threshold_mode == "rolling":
        schedule_df, thr_arrays = build_threshold_schedule_rolling(
            x=df["x"].to_numpy(dtype=float),
            state_used=state_used,
            quantiles_by_state=quantiles_by_state,
            min_count_per_state=cfg.min_count_per_state,
            lookback_points=cfg.threshold_lookback_points,
            recalibration_points=cfg.threshold_recalibration_points,
        )

        # Determine warmup start where thresholds become available
        warmup_start = max(cfg.threshold_lookback_points, 1)

        kind_labels = label_points_state_conditional_hysteresis_online(
            x=df["x"].to_numpy(dtype=float),
            state_used=state_used,
            thr_arrays=thr_arrays,
            start_index=warmup_start,
            default_kind="medium",
        )

        segments = extract_segments_state_conditional_hysteresis(
            x=df["x"].to_numpy(dtype=float),
            state_used=state_used,
            thr_arrays=thr_arrays,
            min_len_points=cfg.min_len_points,
            merge_gap_points=cfg.merge_gap_points,
            start_index=warmup_start,
        )

        periods = summarize_segments(
            df=df,
            segments=segments,
            time_col=cfg.time_col,
            state_col="state_used",
            x_col="x",
            z_col="z",
            err_col="err",
            ret_col="ret_real",
            weight_col="kalman_weight",
        )

        # save schedule
        schedule_path = outdir / "threshold_schedule.csv.gz"
        schedule_df.to_csv(schedule_path, index=False, compression="gzip")
        artifacts["threshold_schedule"] = schedule_path

        # thresholds_by_state: last schedule snapshot
        if not schedule_df.empty:
            last = schedule_df.sort_values(["recal_index", "state"]).groupby("state").tail(1).copy()
            thr_by_state = last[["state","enter_hi","exit_hi","enter_lo","exit_lo","count_state_in_window","count_window"]].rename(columns={"state":"hmm_state"})
        else:
            thr_by_state = pd.DataFrame(columns=["hmm_state","enter_hi","exit_hi","enter_lo","exit_lo","count_state_in_window","count_window"])

    elif cfg.threshold_mode == "train_test":
        train_end_idx, n = _train_test_split_indices(df, cfg)
        df_train = df.iloc[:train_end_idx].copy()
        df_test = df.iloc[train_end_idx:].copy()

        thr_map = compute_thresholds_train_test(
            x_train=df_train["x"].to_numpy(dtype=float),
            state_train=df_train["state_used"].to_numpy(dtype=int),
            states=states,
            quantiles_by_state=quantiles_by_state,
            min_count_per_state=cfg.min_count_per_state,
        )

        # build per-row arrays for test only (constant thresholds)
        n_test = len(df_test)
        thr_arrays = {k: {s: np.full(n_test, np.nan, dtype=float) for s in states} for k in ["enter_hi","exit_hi","enter_lo","exit_lo"]}
        for s in states:
            thr_arrays["enter_hi"][s][:] = thr_map[s].enter_hi
            thr_arrays["exit_hi"][s][:]  = thr_map[s].exit_hi
            thr_arrays["enter_lo"][s][:] = thr_map[s].enter_lo
            thr_arrays["exit_lo"][s][:]  = thr_map[s].exit_lo

        segments = extract_segments_state_conditional_hysteresis(
            x=df_test["x"].to_numpy(dtype=float),
            state_used=df_test["state_used"].to_numpy(dtype=int),
            thr_arrays=thr_arrays,
            min_len_points=cfg.min_len_points,
            merge_gap_points=cfg.merge_gap_points,
            start_index=0,
        )

        periods = summarize_segments(
            df=df_test,
            segments=segments,
            time_col=cfg.time_col,
            state_col="state_used",
            x_col="x",
            z_col="z",
            err_col="err",
            ret_col="ret_real",
            weight_col="kalman_weight",
        )

        thr_by_state = pd.DataFrame([
            {
                "hmm_state": s,
                "enter_hi": thr_map[s].enter_hi,
                "exit_hi": thr_map[s].exit_hi,
                "enter_lo": thr_map[s].enter_lo,
                "exit_lo": thr_map[s].exit_lo,
                "count_state_in_window": int((df_train["state_used"].to_numpy() == s).sum()),
                "count_window": int(len(df_train)),
            }
            for s in states
        ]).sort_values("hmm_state").reset_index(drop=True)

        kind_test = label_points_state_conditional_hysteresis_online(
            x=df_test["x"].to_numpy(dtype=float),
            state_used=df_test["state_used"].to_numpy(dtype=int),
            thr_arrays=thr_arrays,
            start_index=0,
            default_kind="medium",
        )
        kind_labels = np.full(len(df), "medium", dtype=object)
        kind_labels[train_end_idx:] = kind_test

    else:
        raise ValueError("threshold_mode must be 'rolling' or 'train_test'")

    # Write outputs
    if cfg.write_features:
        feat_path = outdir / "features.csv.gz"
        df.to_csv(feat_path, index=False, compression="gzip")
        artifacts["features"] = feat_path

    thr_path = outdir / "thresholds_by_state.csv"
    thr_by_state.to_csv(thr_path, index=False)
    artifacts["thresholds_by_state"] = thr_path

    periods_path = outdir / "extreme_periods_state_conditional.csv"
    periods.to_csv(periods_path, index=False)
    artifacts["extreme_periods_all"] = periods_path

    hi_path = outdir / "extreme_periods_high.csv"
    lo_path = outdir / "extreme_periods_low.csv"
    periods[periods["kind"] == "high"].to_csv(hi_path, index=False)
    periods[periods["kind"] == "low"].to_csv(lo_path, index=False)
    artifacts["extreme_periods_high"] = hi_path
    artifacts["extreme_periods_low"] = lo_path

    extra_cols = [
        "state_used",
        "ret_real",
        "mu_used",
        "err",
        "sigma",
        "z",
        "x",
        "x_var",
        "kalman_weight",
    ]
    # Keep all original input columns in the full records output, then append derived fields.
    records_cols = input_cols + [c for c in extra_cols if c not in input_cols]
    records_df = df[records_cols].copy()
    records_df["kind"] = kind_labels
    records_path = outdir / "period_records_full.csv.gz"
    records_df.to_csv(records_path, index=False, compression="gzip")
    artifacts["period_records_full"] = records_path

    # Lightweight view
    slim_df = df[["time", "price", cfg.state_col, "x"]].copy()
    slim_df = slim_df.rename(columns={"time": "time", cfg.state_col: "hmm_state"})
    slim_df["kind"] = kind_labels
    slim_path = outdir / "period_records_light.csv"
    slim_df.to_csv(slim_path, index=False)
    artifacts["period_records_light"] = slim_path

    return artifacts
