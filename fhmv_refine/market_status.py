from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Tuple

from .config import MarketStatusConfig

EPS = 1e-12

def exp_smooth(x: np.ndarray, alpha: float) -> np.ndarray:
    out = np.empty_like(x, dtype=float)
    prev = np.nan
    for i, v in enumerate(x):
        if i == 0 or not np.isfinite(prev):
            prev = v
        else:
            prev = (1 - alpha) * prev + alpha * v
        out[i] = prev
    return out

def halflife_to_alpha(halflife_steps: float) -> float:
    return float(1 - np.exp(np.log(0.5) / max(halflife_steps, 1e-6)))

@dataclass
class RegimeReturnMap:
    """Maps regime probabilities -> expected forward return and tail-risk.

    This is the layer that gives **financial meaning** to latent regimes:
    each regime is associated with an empirical forward return distribution.
    """
    mu: np.ndarray          # shape (K,)
    vol: np.ndarray         # shape (K,)
    cvar5: np.ndarray       # shape (K,)
    risk_off_threshold: float  # scalar, learned on training
    regime_names: List[str]

    def predict(self, probs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (Eret, Risk, Conf) for each time.

        - Eret: probability-weighted expected forward log-return
        - Risk: probability-weighted |CVaR_5%| (tail-loss magnitude)
        - Conf: 1 - normalized entropy in [0,1]
        """
        probs = np.asarray(probs, dtype=float)
        probs = probs / (probs.sum(axis=1, keepdims=True) + EPS)

        eret = probs @ self.mu
        risk = probs @ np.abs(self.cvar5)
        ent = -(probs * np.log(probs + EPS)).sum(axis=1)
        ent_norm = ent / (np.log(probs.shape[1] + EPS))
        conf = 1.0 - ent_norm
        conf = np.clip(conf, 0.0, 1.0)
        return eret, risk, conf

    def to_dict(self) -> Dict:
        return {
            "mu": self.mu.tolist(),
            "vol": self.vol.tolist(),
            "cvar5": self.cvar5.tolist(),
            "risk_off_threshold": float(self.risk_off_threshold),
            "regime_names": list(self.regime_names),
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "RegimeReturnMap":
        return cls(
            mu=np.array(d["mu"], dtype=float),
            vol=np.array(d["vol"], dtype=float),
            cvar5=np.array(d["cvar5"], dtype=float),
            risk_off_threshold=float(d["risk_off_threshold"]),
            regime_names=list(d["regime_names"]),
        )

@dataclass
class MarketStatusOutputs:
    score_raw: np.ndarray
    score_smooth: np.ndarray
    pos: np.ndarray
    status: List[str]
    eret: np.ndarray
    risk: np.ndarray
    conf: np.ndarray
    risk_override: np.ndarray  # boolean array
    amb_override: np.ndarray   # boolean array

class StickyStatusMachine:
    """Discrete status with hysteresis + hard minimum duration.

    IMPORTANT:
    - This machine **never** switches status faster than `min_duration_steps`.
    - Emergency risk management is expressed via a separate `risk_override` flag,
      not by forcing state transitions (so the status duration guarantee holds).
    """
    def __init__(self, cfg: MarketStatusConfig, min_duration_steps: int):
        self.cfg = cfg
        self.min_duration_steps = int(min_duration_steps)
        self.state = "NEUTRAL"
        self.age = 10**9  # allow first switch

    def step(self, score: float) -> str:
        can_switch = self.age >= self.min_duration_steps

        if self.state == "NEUTRAL":
            if score >= self.cfg.enter_bull and can_switch:
                self.state = "BULL"
                self.age = 0
            elif score <= self.cfg.enter_bear and can_switch:
                self.state = "BEAR"
                self.age = 0
        elif self.state == "BULL":
            if score <= self.cfg.exit_bull and can_switch:
                self.state = "NEUTRAL"
                self.age = 0
        elif self.state == "BEAR":
            if score >= self.cfg.exit_bear and can_switch:
                self.state = "NEUTRAL"
                self.age = 0

        self.age += 1
        return self.state

def score_to_position(score: float, conf: float, cfg: MarketStatusConfig) -> float:
    # Long-only position sizing based on smooth score and confidence.
    pos_base = 1.0 / (1.0 + np.exp(-cfg.kappa * score))
    conf_scale = np.clip(conf / max(cfg.min_conf_for_full_risk, 1e-6), 0.0, 1.0)
    pos = pos_base * conf_scale
    return float(np.clip(pos, cfg.min_pos, cfg.max_pos))

def build_market_status(
    probs: np.ndarray,
    regime_map: RegimeReturnMap,
    cfg: MarketStatusConfig,
    decision_minutes: int,
) -> MarketStatusOutputs:
    eret, risk, conf = regime_map.predict(probs)

    # Financial-meaning score: expected return per unit tail-risk.
    score_raw = (eret / (risk + EPS)) * float(getattr(cfg, "score_scale", 1.0))

    # Smoothness: EMA with 12h half-life by default
    halflife_steps = cfg.score_smoothing_halflife_min / max(decision_minutes, 1e-6)
    alpha = halflife_to_alpha(halflife_steps)
    score_smooth = exp_smooth(score_raw, alpha=alpha)

    # Discrete status with hysteresis + min duration (hard)
    min_steps = int(round(cfg.min_status_duration_min / decision_minutes))
    sm = StickyStatusMachine(cfg=cfg, min_duration_steps=min_steps)
    status: List[str] = []
    pos = np.zeros_like(score_smooth)

    # Risk override does not change status (preserves 12h minimum), but can force pos=0.
    risk_override = (risk >= regime_map.risk_off_threshold)
    amb_override = np.zeros(len(score_smooth), dtype=bool)
    if "AMB" in regime_map.regime_names:
        try:
            amb_idx = int(regime_map.regime_names.index("AMB"))
            amb_override = probs[:, amb_idx] >= float(getattr(cfg, "amb_prob_risk_off", 1.1))
        except Exception:
            amb_override = np.zeros(len(score_smooth), dtype=bool)

    for i in range(len(score_smooth)):
        st = sm.step(float(score_smooth[i]))
        status.append(st)

        if st == "BEAR" or bool(risk_override[i]) or bool(amb_override[i]):
            pos[i] = 0.0
        else:
            pos[i] = score_to_position(float(score_smooth[i]), float(conf[i]), cfg)

    return MarketStatusOutputs(
        score_raw=score_raw,
        score_smooth=score_smooth,
        pos=pos,
        status=status,
        eret=eret,
        risk=risk,
        conf=conf,
        risk_override=risk_override.astype(bool),
        amb_override=amb_override.astype(bool),
    )
