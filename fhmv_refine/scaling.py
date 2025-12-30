from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Sequence, Optional, Dict, Any

def _mad(x: np.ndarray) -> float:
    med = np.nanmedian(x)
    mad = np.nanmedian(np.abs(x - med))
    return float(mad)

@dataclass
class RobustZScaler:
    """Robust z-score scaler using median and MAD (past-only fit).

    Transform:
        z = (x - median) / (1.4826*MAD + eps)

    Notes:
    - MAD is robust to crypto heavy tails.
    - This is designed for *streaming* usage: you fit on a training window
      and apply forward until next retrain.
    """
    cols: Sequence[str]
    eps: float = 1e-12
    center_: Optional[np.ndarray] = None
    scale_: Optional[np.ndarray] = None

    def fit(self, df: pd.DataFrame) -> "RobustZScaler":
        centers = []
        scales = []
        for c in self.cols:
            x = df[c].to_numpy(dtype=float)
            med = np.nanmedian(x)
            mad = _mad(x)
            centers.append(med)
            scales.append(1.4826 * mad + self.eps)
        self.center_ = np.array(centers, dtype=float)
        self.scale_ = np.array(scales, dtype=float)
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("Scaler not fit.")
        out = df.copy()
        for i, c in enumerate(self.cols):
            out[c] = (out[c].astype(float) - self.center_[i]) / self.scale_[i]
        return out

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    def state_dict(self) -> Dict[str, Any]:
        return {
            "cols": list(self.cols),
            "eps": self.eps,
            "center_": None if self.center_ is None else self.center_.tolist(),
            "scale_": None if self.scale_ is None else self.scale_.tolist(),
        }

    @classmethod
    def from_state_dict(cls, d: Dict[str, Any]) -> "RobustZScaler":
        obj = cls(cols=d["cols"], eps=float(d.get("eps", 1e-12)))
        if d.get("center_") is not None:
            obj.center_ = np.array(d["center_"], dtype=float)
        if d.get("scale_") is not None:
            obj.scale_ = np.array(d["scale_"], dtype=float)
        return obj
