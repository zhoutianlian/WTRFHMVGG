from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Tuple

import joblib

import numpy as np
import pandas as pd

from data import validate_and_sort
from features import AgeBucketConfig, make_features
from models.gate import GateConfig, GateModel, crossfit_gate_labels
from models.hazard import HazardConfig
from models.liq_expert import LiquidationExpert
from models.price_expert import PriceExpert, PriceExpertConfig
from uncertainty import ConformalConfig, ConformalInterval


@dataclass
class BacktestConfig:
    horizon: int = 3
    bar_minutes: int = 10
    train_days: int = 365 * 4
    refit_every: int = 144  # bars
    min_train_samples: int = 500
    kappa: float = 50.0
    hazard_features: List[str] = field(
        default_factory=lambda: ["age_in_state", "vol_1h", "logTotalP", "dom", "hmm_state_conf"]
    )
    price_features: List[str] = field(
        default_factory=lambda: ["r_10m", "mom_1h", "mom_3h", "mom_12h", "vol_1h", "vol_3h", "vol_12h"]
    )
    gate_features: List[str] = field(
        default_factory=lambda: ["age_in_state", "vol_1h", "logTotalP", "dom", "hmm_state_conf"]
    )
    gate_config: GateConfig = field(default_factory=GateConfig)
    hazard_config: HazardConfig = field(default_factory=HazardConfig)
    price_config: PriceExpertConfig = field(default_factory=PriceExpertConfig)
    conformal_config: ConformalConfig = field(default_factory=ConformalConfig)
    age_bucket_config: AgeBucketConfig = field(default_factory=AgeBucketConfig)


@dataclass
class ModelArtifacts:
    """
    Serializable bundle of fitted components for reuse in inference.
    """

    price_model: PriceExpert
    liq_model: LiquidationExpert
    gate_model: GateModel
    conformal: ConformalInterval
    pending_residuals: List[Tuple[pd.Timestamp, float]]
    config: BacktestConfig
    last_refit_time: pd.Timestamp


def _select_training_window(df: pd.DataFrame, end_time: pd.Timestamp, train_days: int) -> pd.DataFrame:
    start_time = end_time - pd.Timedelta(days=train_days)
    return df[(df["time"] >= start_time) & (df["time"] <= end_time)]


def _fit_models(train_slice: pd.DataFrame, cfg: BacktestConfig) -> Tuple[PriceExpert, LiquidationExpert, GateModel]:
    price_model = PriceExpert(feature_cols=cfg.price_features, config=cfg.price_config)
    price_model.fit(train_slice)

    if cfg.conformal_config.fallback_scale == 0.0 or np.isnan(cfg.conformal_config.fallback_scale):
        cfg.conformal_config.fallback_scale = float(train_slice["y_fwd"].std())

    liq_model = LiquidationExpert.fit(
        df=train_slice,
        hazard_features=cfg.hazard_features,
        hazard_config=cfg.hazard_config,
        kappa=cfg.kappa,
    )

    gate_training = crossfit_gate_labels(
        train_df=train_slice,
        hazard_features=cfg.hazard_features,
        hazard_config=cfg.hazard_config,
        kappa=cfg.kappa,
        price_features=cfg.price_features,
        price_config=cfg.price_config,
        gate_config=cfg.gate_config,
        embargo=cfg.horizon,
    )
    gate_model = GateModel(feature_cols=cfg.gate_features, config=cfg.gate_config)
    gate_model.fit(gate_training)
    return price_model, liq_model, gate_model


def _seed_conformal(
    train_slice: pd.DataFrame,
    price_model: PriceExpert,
    liq_model: LiquidationExpert,
    gate_model: GateModel,
    cfg: BacktestConfig,
) -> Tuple[ConformalInterval, List[Tuple[pd.Timestamp, float]]]:
    """
    Initialize conformal buffer using available residuals in the training slice.
    """
    conformal = ConformalInterval(cfg.conformal_config)
    comp = liq_model.predict_components(train_slice)
    mu_px = price_model.predict(train_slice)
    w = gate_model.predict_proba(train_slice)
    mu_mix = w * comp["mu_liq"] + (1 - w) * mu_px
    horizon_delta = pd.Timedelta(minutes=cfg.bar_minutes * cfg.horizon)
    pending: List[Tuple[pd.Timestamp, float]] = []
    for idx, row in train_slice.iterrows():
        if np.isnan(row["y_fwd"]) or np.isnan(mu_mix.loc[idx]):
            continue
        avail_time = row["time"] + horizon_delta
        residual = abs(row["y_fwd"] - mu_mix.loc[idx])
        if avail_time <= train_slice["time"].iloc[-1]:
            conformal.update(avail_time, residual)
        else:
            pending.append((avail_time, residual))
    return conformal, pending


def run_walk_forward(
    raw_df: pd.DataFrame, config: Optional[BacktestConfig] = None, return_state: bool = False
) -> pd.DataFrame | Tuple[pd.DataFrame, ModelArtifacts]:
    """
    Execute the online rolling training + prediction loop.
    """
    cfg = config or BacktestConfig()
    logging.info("Starting walk-forward run: horizon=%s bars, train_days=%s, refit_every=%s bars", cfg.horizon, cfg.train_days, cfg.refit_every)
    df = validate_and_sort(raw_df)
    feat_df = make_features(df, horizon=cfg.horizon, age_cfg=cfg.age_bucket_config)
    times = feat_df["time"]
    n = len(feat_df)
    horizon_delta = pd.Timedelta(minutes=cfg.bar_minutes * cfg.horizon)

    # Determine first refit index with enough history
    refit_indices = list(range(0, n, cfg.refit_every))
    if refit_indices[-1] != n - 1:
        refit_indices.append(n - 1)

    conformal = ConformalInterval(cfg.conformal_config)
    pending_residuals: List[tuple] = []

    results = []
    latest_artifacts: Optional[ModelArtifacts] = None
    for i, refit_idx in enumerate(refit_indices):
        refit_time = times.iloc[refit_idx]
        train_end_time = refit_time - horizon_delta
        train_slice = _select_training_window(feat_df, train_end_time, cfg.train_days)
        train_slice = train_slice.dropna(subset=["y_fwd", "exit_next_H"])
        if len(train_slice) < cfg.min_train_samples:
            continue

        logging.info("Refit %d at %s using %d samples", i, refit_time, len(train_slice))

        price_model, liq_model, gate_model = _fit_models(train_slice, cfg)

        # Prediction window
        next_refit_idx = refit_indices[i + 1] if i + 1 < len(refit_indices) else n
        pred_slice = feat_df.iloc[refit_idx:next_refit_idx].copy()
        comp = liq_model.predict_components(pred_slice)
        mu_px = price_model.predict(pred_slice)
        w = gate_model.predict_proba(pred_slice)
        mu_mix = w * comp["mu_liq"] + (1 - w) * mu_px

        for idx, row in pred_slice.iterrows():
            current_time = row["time"]
            # incorporate residuals that became observable by current_time
            while pending_residuals and pending_residuals[0][0] <= current_time:
                avail_time, resid = pending_residuals.pop(0)
                conformal.update(avail_time, resid)
            rad = conformal.radius(current_time)
            mu_val = mu_mix.loc[idx]
            lo, hi = mu_val - rad, mu_val + rad

            # compute residual for future inclusion
            if not np.isnan(row["y_fwd"]):
                avail_time = current_time + horizon_delta
                residual = abs(row["y_fwd"] - mu_val)
                pending_residuals.append((avail_time, residual))

            results.append(
                {
                    **feat_df.loc[idx].to_dict(),
                    "p_exit": comp.loc[idx, "p_exit"],
                    "mu_stay": comp.loc[idx, "mu_stay"],
                    "mu_exit": comp.loc[idx, "mu_exit"],
                    "mu_liq": comp.loc[idx, "mu_liq"],
                    "mu_px": mu_px.loc[idx],
                    "w_liq": w.loc[idx],
                    "mu_mix": mu_val,
                    "lo_95": lo,
                    "hi_95": hi,
                }
            )
        latest_artifacts = ModelArtifacts(
            price_model=price_model,
            liq_model=liq_model,
            gate_model=gate_model,
            conformal=conformal,
            pending_residuals=list(pending_residuals),
            config=cfg,
            last_refit_time=refit_time,
        )

    if not results:
        logging.warning("No predictions generated; insufficient data.")
        return (feat_df, latest_artifacts) if return_state else feat_df

    result_df = pd.DataFrame(results).sort_values("time").reset_index(drop=True)
    logging.info("Walk-forward complete: generated %d predictions", len(result_df))
    if return_state:
        return result_df, latest_artifacts
    return result_df


def run_walk_forward_time_window(
    raw_df: pd.DataFrame,
    prediction_start: Optional[pd.Timestamp | str] = None,
    prediction_end: Optional[pd.Timestamp | str] = None,
    refit_every_hours: int = 144,
    config: Optional[BacktestConfig] = None,
    return_state: bool = False,
) -> pd.DataFrame | Tuple[pd.DataFrame, ModelArtifacts]:
    """
    Time-based walk-forward run that always refits at the start of the requested window and then every refit_every_hours.
    All historical data is available for training slices; predictions are restricted to [prediction_start, prediction_end].
    """
    cfg = config or BacktestConfig()
    logging.info(
        "Starting time-window walk-forward: window=[%s, %s], refit_every=%sh",
        prediction_start,
        prediction_end,
        refit_every_hours,
    )
    df = validate_and_sort(raw_df)
    feat_df = make_features(df, horizon=cfg.horizon, age_cfg=cfg.age_bucket_config)
    if feat_df.empty:
        logging.warning("No data available after feature construction.")
        return (feat_df, None) if return_state else feat_df

    times = feat_df["time"]
    horizon_delta = pd.Timedelta(minutes=cfg.bar_minutes * cfg.horizon)

    start_ts = pd.Timestamp(prediction_start) if prediction_start is not None else times.iloc[0]
    end_ts = pd.Timestamp(prediction_end) if prediction_end is not None else times.iloc[-1]
    if start_ts > end_ts:
        raise ValueError("prediction_start must be before prediction_end")
    if start_ts < times.iloc[0]:
        logging.warning("prediction_start %s precedes first observation %s; snapping to dataset start", start_ts, times.iloc[0])
        start_ts = times.iloc[0]
    if end_ts > times.iloc[-1]:
        logging.warning("prediction_end %s exceeds last observation %s; capping at dataset end", end_ts, times.iloc[-1])
        end_ts = times.iloc[-1]

    refit_delta = pd.Timedelta(hours=refit_every_hours)
    refit_times = []
    current_refit = start_ts
    while current_refit <= end_ts:
        refit_times.append(current_refit)
        current_refit += refit_delta
    if not refit_times:
        logging.warning("No refit times generated for requested window.")
        return (feat_df, None) if return_state else feat_df

    conformal = ConformalInterval(cfg.conformal_config)
    pending_residuals: List[Tuple[pd.Timestamp, float]] = []
    results = []
    latest_artifacts: Optional[ModelArtifacts] = None

    for i, refit_time in enumerate(refit_times):
        refit_idx = times.searchsorted(refit_time, side="left")
        if refit_idx >= len(feat_df):
            break

        train_end_time = refit_time - horizon_delta
        train_slice = _select_training_window(feat_df, train_end_time, cfg.train_days)
        train_slice = train_slice.dropna(subset=["y_fwd", "exit_next_H"])
        if len(train_slice) < cfg.min_train_samples:
            logging.info("Skipping refit at %s; only %d usable samples", refit_time, len(train_slice))
            continue

        logging.info("Time-based refit %d at %s using %d samples", i, refit_time, len(train_slice))
        price_model, liq_model, gate_model = _fit_models(train_slice, cfg)

        next_refit_time = refit_times[i + 1] if i + 1 < len(refit_times) else None
        if next_refit_time is None:
            pred_mask = (times >= refit_time) & (times <= end_ts)
        else:
            pred_mask = (times >= refit_time) & (times < next_refit_time) & (times <= end_ts)
        pred_slice = feat_df.loc[pred_mask].copy()
        if pred_slice.empty:
            continue

        comp = liq_model.predict_components(pred_slice)
        mu_px = price_model.predict(pred_slice)
        w = gate_model.predict_proba(pred_slice)
        mu_mix = w * comp["mu_liq"] + (1 - w) * mu_px

        for idx, row in pred_slice.iterrows():
            current_time = row["time"]
            while pending_residuals and pending_residuals[0][0] <= current_time:
                avail_time, resid = pending_residuals.pop(0)
                conformal.update(avail_time, resid)
            rad = conformal.radius(current_time)
            mu_val = mu_mix.loc[idx]
            lo, hi = mu_val - rad, mu_val + rad

            if not np.isnan(row["y_fwd"]):
                avail_time = current_time + horizon_delta
                residual = abs(row["y_fwd"] - mu_val)
                pending_residuals.append((avail_time, residual))

            results.append(
                {
                    **feat_df.loc[idx].to_dict(),
                    "p_exit": comp.loc[idx, "p_exit"],
                    "mu_stay": comp.loc[idx, "mu_stay"],
                    "mu_exit": comp.loc[idx, "mu_exit"],
                    "mu_liq": comp.loc[idx, "mu_liq"],
                    "mu_px": mu_px.loc[idx],
                    "w_liq": w.loc[idx],
                    "mu_mix": mu_val,
                    "lo_95": lo,
                    "hi_95": hi,
                }
            )

        latest_artifacts = ModelArtifacts(
            price_model=price_model,
            liq_model=liq_model,
            gate_model=gate_model,
            conformal=conformal,
            pending_residuals=list(pending_residuals),
            config=cfg,
            last_refit_time=refit_time,
        )

    if not results:
        logging.warning("No predictions generated in requested window.")
        return (feat_df, latest_artifacts) if return_state else feat_df

    result_df = pd.DataFrame(results).sort_values("time").reset_index(drop=True)
    logging.info("Time-window walk-forward complete: generated %d predictions", len(result_df))
    if return_state:
        return result_df, latest_artifacts
    return result_df


def save_artifacts(artifacts: ModelArtifacts, path: str) -> None:
    """
    Persist a fitted model bundle to disk.
    """
    joblib.dump(artifacts, path)


def load_artifacts(path: str) -> ModelArtifacts:
    """
    Load a persisted model bundle from disk.
    """
    return joblib.load(path)


def train_and_save(raw_df: pd.DataFrame, path: str, config: Optional[BacktestConfig] = None) -> ModelArtifacts:
    """
    Train models on the latest available window and save artifacts for future inference.
    Uses the last timestamp as refit point with training window [T-365D, T-H].
    """
    cfg = config or BacktestConfig()
    logging.info("Training models for persistence with config: %s", cfg)
    df = validate_and_sort(raw_df)
    feat_df = make_features(df, horizon=cfg.horizon, age_cfg=cfg.age_bucket_config)
    horizon_delta = pd.Timedelta(minutes=cfg.bar_minutes * cfg.horizon)
    refit_time = feat_df["time"].iloc[-1]
    train_end_time = refit_time - horizon_delta
    train_slice = _select_training_window(feat_df, train_end_time, cfg.train_days)
    train_slice = train_slice.dropna(subset=["y_fwd", "exit_next_H"])
    if len(train_slice) < cfg.min_train_samples:
        raise ValueError("Not enough data to train; increase history or lower min_train_samples.")

    price_model, liq_model, gate_model = _fit_models(train_slice, cfg)
    conformal, pending = _seed_conformal(train_slice, price_model, liq_model, gate_model, cfg)
    artifacts = ModelArtifacts(
        price_model=price_model,
        liq_model=liq_model,
        gate_model=gate_model,
        conformal=conformal,
        pending_residuals=pending,
        config=cfg,
        last_refit_time=refit_time,
    )
    save_artifacts(artifacts, path)
    logging.info("Artifacts saved to %s", path)
    return artifacts


def predict_with_artifacts(
    raw_df: pd.DataFrame, artifacts: ModelArtifacts
) -> Tuple[pd.DataFrame, ModelArtifacts]:
    """
    Load-time inference: apply persisted models to a new DataFrame.
    Updates conformal buffer with any realized y_fwd present in the data.
    """
    cfg = artifacts.config
    logging.info(
        "Predicting with persisted models: input_rows=%d, last_refit=%s", len(raw_df), artifacts.last_refit_time
    )
    df = validate_and_sort(raw_df)
    feat_df = make_features(df, horizon=cfg.horizon, age_cfg=cfg.age_bucket_config)
    logging.info(
        "Feature build complete for prediction slice: rows=%d, cols=%d, time span [%s, %s]",
        len(feat_df),
        len(feat_df.columns),
        feat_df['time'].iloc[0] if not feat_df.empty else None,
        feat_df['time'].iloc[-1] if not feat_df.empty else None,
    )
    horizon_delta = pd.Timedelta(minutes=cfg.bar_minutes * cfg.horizon)

    comp = artifacts.liq_model.predict_components(feat_df)
    mu_px = artifacts.price_model.predict(feat_df)
    w = artifacts.gate_model.predict_proba(feat_df)
    mu_mix = w * comp["mu_liq"] + (1 - w) * mu_px

    conformal = artifacts.conformal
    pending = list(artifacts.pending_residuals)
    results = []
    for idx, row in feat_df.iterrows():
        current_time = row["time"]
        while pending and pending[0][0] <= current_time:
            avail_time, resid = pending.pop(0)
            conformal.update(avail_time, resid)
        rad = conformal.radius(current_time)
        mu_val = mu_mix.loc[idx]
        lo, hi = mu_val - rad, mu_val + rad

        if not np.isnan(row.get("y_fwd", np.nan)):
            residual = abs(row["y_fwd"] - mu_val)
            avail_time = current_time + horizon_delta
            pending.append((avail_time, residual))

        results.append(
            {
                **feat_df.loc[idx].to_dict(),
                "p_exit": comp.loc[idx, "p_exit"],
                "mu_stay": comp.loc[idx, "mu_stay"],
                "mu_exit": comp.loc[idx, "mu_exit"],
                "mu_liq": comp.loc[idx, "mu_liq"],
                "mu_px": mu_px.loc[idx],
                "w_liq": w.loc[idx],
                "mu_mix": mu_val,
                "lo_95": lo,
                "hi_95": hi,
            }
        )

    updated_artifacts = ModelArtifacts(
        price_model=artifacts.price_model,
        liq_model=artifacts.liq_model,
        gate_model=artifacts.gate_model,
        conformal=conformal,
        pending_residuals=pending,
        config=cfg,
        last_refit_time=artifacts.last_refit_time,
    )
    result_df = pd.DataFrame(results).sort_values("time").reset_index(drop=True)
    logging.info(
        "Prediction complete: rows=%d, mu_mix range=(%.4e, %.4e)",
        len(result_df),
        result_df["mu_mix"].min() if not result_df.empty else float("nan"),
        result_df["mu_mix"].max() if not result_df.empty else float("nan"),
    )
    return result_df, updated_artifacts
