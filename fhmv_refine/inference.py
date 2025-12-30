from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Optional, Tuple

from .trainer import ModelArtifact, _unpickle_engine
from .scaling import RobustZScaler
from .market_status import RegimeReturnMap, build_market_status
from .features import (
    build_feature_matrix,
    resample_to_decision_bars,
    compute_price_features,
    compute_liquidation_features,
    compute_state_features,
    compute_difference_features,
)
from .config import PipelineConfig

EPS = 1e-12

def _aggregate_probs(probs_combined: np.ndarray, mapping: dict, K_final: int) -> np.ndarray:
    out = np.zeros((probs_combined.shape[0], K_final), dtype=float)
    for j in range(probs_combined.shape[1]):
        out[:, int(mapping[j])] += probs_combined[:, j]
    out = out / (out.sum(axis=1, keepdims=True) + EPS)
    return out

def predict_market_status(
    raw_df: pd.DataFrame,
    artifact: ModelArtifact,
    start_time: Optional[pd.Timestamp] = None,
    end_time: Optional[pd.Timestamp] = None,
) -> pd.DataFrame:
    """Compute market status outputs for a time range, using *filtered* inference (no future data)."""
    from .config import pipeline_config_from_dict
    cfg = pipeline_config_from_dict(artifact.config)

    feat_df, bar_minutes = build_feature_matrix(raw_df, cfg.feature)
    df_dec = resample_to_decision_bars(feat_df, bar_minutes=bar_minutes, decision_minutes=artifact.decision_minutes)

    # Recompute stable features at decision cadence
    df_dec = compute_price_features(df_dec.reset_index().rename(columns={"index": "time"}), bar_minutes=artifact.decision_minutes, cfg=cfg.feature)
    df_dec = compute_liquidation_features(df_dec, bar_minutes=artifact.decision_minutes, cfg=cfg.feature)
    df_dec = compute_state_features(df_dec, bar_minutes=artifact.decision_minutes, cfg=cfg.feature)
    df_dec = compute_difference_features(df_dec, bar_minutes=artifact.decision_minutes, cfg=cfg.feature)
    df_dec = df_dec.set_index("time")

    if start_time is not None:
        df_dec = df_dec.loc[df_dec.index >= pd.to_datetime(start_time, utc=True)]
    if end_time is not None:
        df_dec = df_dec.loc[df_dec.index <= pd.to_datetime(end_time, utc=True)]

    feature_cols = artifact.feature_cols
    df_use = df_dec.dropna(subset=feature_cols + ["price"]).copy()

    scaler = RobustZScaler.from_state_dict(artifact.scaler_state)
    X = scaler.transform(df_use[feature_cols])

    engine = _unpickle_engine(artifact.fhmv_engine_bytes)
    probs_combined = engine.get_state_probabilities(X, smoothed=False)

    K_final = len(artifact.final_regime_names)
    probs_final = _aggregate_probs(probs_combined, artifact.combined_to_final_mapping, K_final)

    regime_map = RegimeReturnMap.from_dict(artifact.return_map)
    ms = build_market_status(
        probs=probs_final,
        regime_map=regime_map,
        cfg=cfg.status,
        decision_minutes=artifact.decision_minutes,
    )

    out = pd.DataFrame(index=df_use.index)
    out["price"] = df_use["price"]
    for i, name in enumerate(artifact.final_regime_names):
        out[f"p_{name}"] = probs_final[:, i]

    dom_idx = np.argmax(probs_final, axis=1)
    regime_names = np.asarray(artifact.final_regime_names, dtype=object)
    out["dominant_regime"] = regime_names[dom_idx]
    out["regime_maxp"] = probs_final[np.arange(len(probs_final)), dom_idx]

    out["eret"] = ms.eret
    out["risk"] = ms.risk
    out["conf"] = ms.conf
    out["score_raw"] = ms.score_raw
    out["score"] = ms.score_smooth
    out["risk_override"] = ms.risk_override
    out["amb_override"] = ms.amb_override
    out["pos"] = ms.pos
    # Primary discrete label for downstream analysis/visualization:
    # use the 6 final regimes (dominant regime at each time).
    out["status"] = out["dominant_regime"]

    # Optional: legacy BULL/NEUTRAL/BEAR derived from the continuous score.
    out["market_status"] = ms.status

    return out
