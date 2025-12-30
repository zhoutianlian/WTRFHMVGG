from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class HazardConfig:
    per_state: bool = True
    min_state_samples: int = 200
    max_iter: int = 200
    random_state: int = 0


class HazardModel:
    """
    Logistic exit probability model with optional per-state specialization.
    """

    def __init__(self, feature_cols: Iterable[str], config: Optional[HazardConfig] = None):
        self.feature_cols: List[str] = list(feature_cols)
        self.config = config or HazardConfig()
        self.pooled_model: Optional[Pipeline] = None
        self.state_models: Dict[int, Pipeline] = {}
        self.base_rate: float = 0.5

    def _build_pipeline(self) -> Pipeline:
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=self.config.max_iter,
                        solver="lbfgs",
                        n_jobs=None,
                        random_state=self.config.random_state,
                    ),
                ),
            ]
        )

    def _fit_model(self, X: pd.DataFrame, y: pd.Series) -> Optional[Pipeline]:
        if X.empty or y.nunique(dropna=True) < 2:
            return None
        model = self._build_pipeline()
        model.fit(X, y)
        return model

    def fit(self, df: pd.DataFrame, target_col: str = "exit_next_H", state_col: str = "hmm_state") -> None:
        usable = df.dropna(subset=[target_col])
        available_cols = [c for c in self.feature_cols if c in usable.columns]
        if not available_cols:
            logging.warning("No hazard features available; falling back to base rate.")
            self.base_rate = float(usable[target_col].mean()) if not usable.empty else 0.5
            return

        self.base_rate = float(usable[target_col].mean()) if not usable.empty else 0.5
        usable = usable.dropna(subset=available_cols + [target_col])
        X = usable[available_cols]
        y = usable[target_col]
        self.pooled_model = self._fit_model(X, y)

        if self.config.per_state:
            for state, g in usable.groupby(state_col):
                if len(g) < self.config.min_state_samples:
                    continue
                model = self._fit_model(g[available_cols], g[target_col])
                if model:
                    self.state_models[int(state)] = model

    def predict_proba(self, df: pd.DataFrame, state_col: str = "hmm_state") -> pd.Series:
        if df.empty:
            return pd.Series([], dtype=float)
        available_cols = [c for c in self.feature_cols if c in df.columns]
        if not available_cols:
            return pd.Series(self.base_rate, index=df.index)

        pooled_pred: Optional[pd.Series] = None
        if self.pooled_model:
            pooled_vals = self.pooled_model.predict_proba(df[available_cols].fillna(0.0))[:, 1]
            pooled_pred = pd.Series(pooled_vals, index=df.index)

        preds = pd.Series(self.base_rate, index=df.index)
        for state, idx in df.groupby(state_col).groups.items():
            if state in self.state_models:
                model = self.state_models[state]
                preds.loc[idx] = model.predict_proba(df.loc[idx, available_cols].fillna(0.0))[:, 1]
            elif pooled_pred is not None:
                preds.loc[idx] = pooled_pred.loc[idx]
        return preds.clip(0.0, 1.0)
