from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class ConformalConfig:
    alpha: float = 0.05
    window_days: int = 365
    max_points: int = 5000
    min_points: int = 50
    fallback_scale: float = 0.0


class ConformalInterval:
    """
    Rolling conformal residual buffer producing predictive intervals.
    """

    def __init__(self, config: Optional[ConformalConfig] = None):
        self.config = config or ConformalConfig()
        self.buffer: List[Tuple[pd.Timestamp, float]] = []

    def update(self, timestamp: pd.Timestamp, residual: float) -> None:
        self.buffer.append((timestamp, float(abs(residual))))
        if len(self.buffer) > self.config.max_points:
            self.buffer = self.buffer[-self.config.max_points :]

    def _prune(self, now: pd.Timestamp) -> None:
        if not self.buffer:
            return
        cutoff = now - pd.Timedelta(days=self.config.window_days)
        self.buffer = [(t, r) for t, r in self.buffer if t >= cutoff]

    def radius(self, now: pd.Timestamp) -> float:
        self._prune(now)
        if len(self.buffer) >= self.config.min_points:
            residuals = np.array([r for _, r in self.buffer])
            return float(np.quantile(residuals, 1 - self.config.alpha))
        return float(self.config.fallback_scale)

    def interval(self, now: pd.Timestamp, mu: float) -> Tuple[float, float]:
        rad = self.radius(now)
        return mu - rad, mu + rad
