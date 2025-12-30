from __future__ import annotations

import os
import json
import pickle
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import PipelineConfig
from .features import (
    build_feature_matrix,
    default_fhmv_feature_columns,
    resample_to_decision_bars,
    compute_price_features,
    compute_liquidation_features,
    compute_state_features,
    compute_difference_features,
)
from .scaling import RobustZScaler
from .regime_mapping import (
    forward_returns,
    compute_regime_stats,
    build_combined_to_final_mapping,
    build_combined_to_fhmv6_mapping,
)
from .market_status import RegimeReturnMap

# Vendor the engine to keep this package self-contained
from .vendor.fhmv_core_engine import FHMVCoreEngine
from .vendor.fhmv_core_engine_fast import FHMVCoreEngineFast

EPS = 1e-12
logger = logging.getLogger(__name__)

@dataclass
class ModelArtifact:
    """All objects needed for streaming inference."""
    config: Dict
    bar_minutes: int
    decision_minutes: int
    horizon_steps_decision: int

    feature_cols: List[str]
    scaler_state: Dict

    fhmv_config: Dict
    fhmv_engine_bytes: bytes

    combined_to_final_mapping: Dict[int,int]
    final_regime_names: List[str]
    return_map: Dict  # RegimeReturnMap dict

    # Metadata
    train_start: str
    train_end: str
    created_at: str

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str) -> "ModelArtifact":
        with open(path, "rb") as f:
            return pickle.load(f)

def _pickle_engine(engine: FHMVCoreEngine) -> bytes:
    return pickle.dumps(engine)

def _unpickle_engine(b: bytes) -> FHMVCoreEngine:
    return pickle.loads(b)

def _train_fhmv_em(
    engine: FHMVCoreEngine,
    X_train: pd.DataFrame,
    warm_start: bool,
    max_iter: Optional[int] = None,
) -> FHMVCoreEngine:
    """Warm-start capable EM loop using engine internals."""
    if not warm_start or getattr(engine, "stmm_emission_params_", None) is None:
        logger.info("Initializing FHMV parameters (cold start)")
        engine._initialize_all_parameters(X_train)
    else:
        logger.info("Warm start enabled: reusing previous parameters")

    engine.log_likelihood_history_ = []
    prev_ll = -np.inf
    iters = int(max_iter or engine.em_max_iterations)
    logger.info("Starting EM: iters=%d X_train=%s", iters, tuple(X_train.shape))
    for it in range(iters):
        t_e0 = time.time()
        logger.info("E-step start | iter=%d/%d", it + 1, iters)
        e = engine._e_step(X_train)
        logger.info("E-step done | iter=%d/%d sec=%.2f", it + 1, iters, time.time() - t_e0)
        ll = float(e.get("current_log_likelihood", np.nan))
        engine.log_likelihood_history_.append(ll)
        t_m0 = time.time()
        logger.info("M-step start | iter=%d/%d", it + 1, iters)

        stop = threading.Event()

        def _heartbeat():
            while not stop.wait(60.0):
                logger.info("M-step still running... iter=%d/%d elapsed_min=%.1f", it + 1, iters, (time.time() - t_m0) / 60.0)

        hb = threading.Thread(target=_heartbeat, daemon=True)
        hb.start()
        try:
            engine._m_step(X_train, e)
        finally:
            stop.set()
            hb.join(timeout=1.0)

        logger.info("M-step done | iter=%d/%d sec=%.2f", it + 1, iters, time.time() - t_m0)

        logger.info("EM iter %d/%d | loglik=%.6f", it + 1, iters, ll)

        if np.isfinite(prev_ll) and np.isfinite(ll) and abs(ll - prev_ll) < engine.em_tolerance:
            logger.info("EM converged at iter %d (Δll=%.6g)", it + 1, abs(ll - prev_ll))
            break
        prev_ll = ll
    return engine

def train_once(
    raw_df: pd.DataFrame,
    cfg: PipelineConfig,
    asof_time: pd.Timestamp,
    prev_artifact: Optional[ModelArtifact] = None,
) -> ModelArtifact:
    """Train model using only data strictly before asof_time."""
    logger.info("train_once start | asof=%s", str(asof_time))

    # Build base-bar features
    logger.info("Building base-bar feature matrix...")
    feat_df, bar_minutes = build_feature_matrix(raw_df, cfg.feature)
    logger.info("Base features built | bar_minutes=%d rows=%d cols=%d", bar_minutes, len(feat_df), len(feat_df.columns))

    # Determine decision cadence dataframe
    decision_minutes = int(cfg.feature.decision_minutes)
    logger.info("Resampling to decision cadence | decision_minutes=%d", decision_minutes)
    df_dec = resample_to_decision_bars(feat_df, bar_minutes=bar_minutes, decision_minutes=decision_minutes)
    logger.info("Decision frame built | rows=%d cols=%d", len(df_dec), len(df_dec.columns))

    # Recompute price/liquidation/state/diff features at decision frequency (more stable)
    # NOTE: This recomputation is causal; it uses only values within each resample window and past rolls.
    logger.info("Recomputing stable features at decision cadence...")
    df_dec = compute_price_features(df_dec.reset_index().rename(columns={"index": "time"}), bar_minutes=decision_minutes, cfg=cfg.feature)
    df_dec = compute_liquidation_features(df_dec, bar_minutes=decision_minutes, cfg=cfg.feature)
    df_dec = compute_state_features(df_dec, bar_minutes=decision_minutes, cfg=cfg.feature)
    df_dec = compute_difference_features(df_dec, bar_minutes=decision_minutes, cfg=cfg.feature)
    df_dec = df_dec.set_index("time")
    logger.info("Decision features recomputed | rows=%d cols=%d", len(df_dec), len(df_dec.columns))

    # Slice training window
    lookback_days = int(getattr(cfg.training, "train_lookback_days", 365))
    if lookback_days <= 0:
        train_start = pd.Timestamp(df_dec.index.min())
    else:
        lookback = pd.Timedelta(days=lookback_days)
        train_start = asof_time - lookback
    horizon_steps = int(round(cfg.feature.horizon_minutes / decision_minutes))
    embargo_steps = max(horizon_steps, 1)

    # Train must end at asof_time - horizon to avoid using labels that peek beyond asof_time in mapping
    train_end = asof_time - pd.Timedelta(minutes=decision_minutes * embargo_steps)

    train_df = df_dec.loc[(df_dec.index >= train_start) & (df_dec.index < train_end)].copy()
    logger.info("Training window | start=%s end=%s rows=%d", str(train_start), str(train_end), len(train_df))
    if len(train_df) < 500:
        raise ValueError(f"Not enough training rows: {len(train_df)}. Increase lookback or check data.")

    # Select FHMV features
    feature_cols = cfg.feature_cols or default_fhmv_feature_columns(train_df)
    logger.info("Selected %d feature columns for FHMV: %s", len(feature_cols), ", ".join(feature_cols))
    # Drop rows with NaNs in required features
    train_df = train_df.dropna(subset=feature_cols + ["price"]).copy()
    logger.info("After dropping NaNs in features/price | rows=%d", len(train_df))

    # Fit robust scaler on train only (no leakage)
    scaler = RobustZScaler(cols=feature_cols)
    X_train = scaler.fit_transform(train_df[feature_cols])
    logger.info("Scaler fit complete | X_train=%s", tuple(X_train.shape))

    # FHMV config
    fcfg = {
        "num_features": len(feature_cols),
        "num_persistence_chains": cfg.fhmv.num_persistence_chains,
        "num_jump_states": cfg.fhmv.num_jump_states,
        "num_leverage_states": cfg.fhmv.num_leverage_states,
        "num_stmm_mix_components": cfg.fhmv.num_stmm_mix_components,
        "em_max_iterations": cfg.fhmv.em_max_iterations,
        "em_tolerance": cfg.fhmv.em_tolerance,
        "min_prob_transition_param": cfg.fhmv.min_prob_transition_param,
        "max_prob_transition_param": cfg.fhmv.max_prob_transition_param,
        "leverage_trend_threshold_pos": cfg.fhmv.leverage_trend_threshold_pos,
        "leverage_trend_threshold_neg": cfg.fhmv.leverage_trend_threshold_neg,
        "leverage_prob_stay_favored": cfg.fhmv.leverage_prob_stay_favored,
        "leverage_prob_stay_unfavored": cfg.fhmv.leverage_prob_stay_unfavored,
        "num_fhmv_regimes": cfg.fhmv.num_final_regimes,
        "combined_to_final_regime_mapping": None,
    }
    # Fast-engine knobs (ignored by the slow engine).
    fcfg.update(
        {
            "fast_mode": bool(getattr(cfg.fhmv, "fast_mode", True)),
            "covariance_type": str(getattr(cfg.fhmv, "covariance_type", "diag")),
            "cov_diag_floor": float(getattr(cfg.fhmv, "cov_diag_floor", 1e-10)),
            "magnitude_update_every": int(getattr(cfg.fhmv, "magnitude_update_every", 1)),
            "emission_block_size": getattr(cfg.fhmv, "emission_block_size", None),
        }
    )

    # Initialize engine
    engine_mode = str(getattr(cfg.fhmv, "engine", "slow")).lower().strip()
    if engine_mode not in {"slow", "fast"}:
        raise ValueError("cfg.fhmv.engine must be one of: 'slow', 'fast'")

    if engine_mode == "slow":
        # The slow engine ignores the fast-engine knobs and can be prohibitively slow on large T.
        if (
            str(getattr(cfg.fhmv, "covariance_type", "diag")).lower().strip() != "full"
            or int(getattr(cfg.fhmv, "magnitude_update_every", 1)) != 1
            or getattr(cfg.fhmv, "emission_block_size", None) is not None
        ):
            logger.warning(
                "cfg.fhmv.engine='slow' ignores fast-engine knobs (covariance_type/magnitude_update_every/emission_block_size). "
                "Set cfg.fhmv.engine='fast' to use them."
            )
        if len(X_train) >= 50_000:
            logger.warning(
                "Slow engine on T=%d rows can take hours (magnitude optimization inside M-step). "
                "Consider cfg.fhmv.engine='fast' or reducing training.train_lookback_days.",
                len(X_train),
            )

    engine_cls = FHMVCoreEngineFast if engine_mode == "fast" else FHMVCoreEngine
    logger.info("Initializing engine | mode=%s class=%s", engine_mode, engine_cls.__name__)
    engine = engine_cls(fcfg)

    # Warm start if previous artifact is provided and compatible
    warm = bool(cfg.training.warm_start and prev_artifact is not None)
    logger.info("Warm start requested=%s", warm)
    if warm:
        try:
            prev_engine = _unpickle_engine(prev_artifact.fhmv_engine_bytes)
            # sanity check dimensionality
            if prev_artifact.feature_cols == feature_cols:
                # transplant parameters
                engine.stmm_emission_params_ = prev_engine.stmm_emission_params_
                engine.initial_state_probs_ = prev_engine.initial_state_probs_
                engine.fhmv_params_ = prev_engine.fhmv_params_
            else:
                warm = False
        except Exception:
            warm = False

    max_iter = cfg.training.warm_start_em_iters if warm else cfg.fhmv.em_max_iterations
    logger.info("Training EM | warm_start=%s max_iter=%d", warm, int(max_iter))
    engine = _train_fhmv_em(engine, X_train, warm_start=warm, max_iter=max_iter)

    # Get filtered regime probabilities on training (causal within window)
    probs_train = engine.get_state_probabilities(X_train, smoothed=False)  # shape (T, K_final or combined)
    logger.info("Computed filtered regime probabilities | probs_train=%s", tuple(probs_train.shape))

    # Build mapping from combined->final regimes for stability
    # If engine didn't map, probs_train is combined-state probs.
    # We'll compute combined-state stats and then cluster into final regimes.
    # Stress proxy: use z_logTotalP if available else logTotalP else 0.
    stress_proxy = None
    if "z_logTotalP" in train_df.columns:
        stress_proxy = train_df["z_logTotalP"].to_numpy(dtype=float)
    elif "logTotalP" in train_df.columns:
        stress_proxy = train_df["logTotalP"].to_numpy(dtype=float)

    # Forward returns for financial meaning mapping (30m horizon at decision cadence)
    y_fwd = forward_returns(train_df["price"], horizon_steps=horizon_steps, log=True).to_numpy(dtype=float)

    # IMPORTANT: y_fwd uses future prices within train_df, but train_df ends at train_end < asof_time,
    # so it's still strictly past-only relative to asof_time.
    stats_combined = compute_regime_stats(probs_train, y_fwd, stress_proxy=stress_proxy)

    if int(cfg.fhmv.num_final_regimes) == 6:
        combined_to_final, final_names = build_combined_to_fhmv6_mapping(train_df, probs_train)
    else:
        combined_to_final, final_names = build_combined_to_final_mapping(
            stats_combined, num_final=cfg.fhmv.num_final_regimes
        )

    logger.info("Collapsed combined->final regimes | K_final=%d names=%s", len(final_names), ", ".join(final_names))

    # Aggregate combined probs into final probs for return mapping
    Kc = probs_train.shape[1]
    Kf = cfg.fhmv.num_final_regimes
    probs_final = np.zeros((probs_train.shape[0], Kf), dtype=float)
    for j in range(Kc):
        probs_final[:, combined_to_final[j]] += probs_train[:, j]
    probs_final = probs_final / (probs_final.sum(axis=1, keepdims=True) + EPS)

    stats_final = compute_regime_stats(probs_final, y_fwd, stress_proxy=stress_proxy)

    # Risk-off threshold: quantile of regime-weighted vol proxy (use CVaR magnitude)
    risk_series = probs_final @ np.abs(stats_final.cvar5)
    risk_off_th = float(np.nanquantile(risk_series, cfg.status.risk_off_quantile))
    logger.info("Computed risk_off_threshold=%.6f (quantile=%.3f)", risk_off_th, float(cfg.status.risk_off_quantile))

    return_map = RegimeReturnMap(
        mu=stats_final.mu,
        vol=stats_final.vol,
        cvar5=stats_final.cvar5,
        risk_off_threshold=risk_off_th,
        regime_names=final_names,
    )

    # Store artifact
    from datetime import datetime
    art = ModelArtifact(
        config=cfg.to_dict(),
        bar_minutes=bar_minutes,
        decision_minutes=decision_minutes,
        horizon_steps_decision=horizon_steps,
        feature_cols=feature_cols,
        scaler_state=scaler.state_dict(),
        fhmv_config=fcfg,
        fhmv_engine_bytes=_pickle_engine(engine),
        combined_to_final_mapping={int(k): int(v) for k, v in combined_to_final.items()},
        final_regime_names=final_names,
        return_map=return_map.to_dict(),
        train_start=str(train_start),
        train_end=str(train_end),
        created_at=datetime.utcnow().isoformat(),
    )
    logger.info("train_once complete | artifact_decision_minutes=%d feature_dim=%d", art.decision_minutes, len(art.feature_cols))
    return art
