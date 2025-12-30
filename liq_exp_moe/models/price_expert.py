from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class PriceExpertConfig:
    alpha: float = 5.0
    include_state_onehot: bool = True
    random_state: int = 0


class PriceExpert:
    """
    Rolling ridge regression on price-action features.
    """

    def __init__(self, feature_cols: Iterable[str], config: Optional[PriceExpertConfig] = None):
        self.feature_cols: List[str] = list(feature_cols)
        self.config = config or PriceExpertConfig()
        self.pipeline: Optional[Pipeline] = None
        self.columns_: List[str] = []

    def _build_design_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        available = [c for c in self.feature_cols if c in df.columns]
        missing = set(self.feature_cols) - set(available)
        if missing:
            logging.warning("Missing price features %s; filling with zeros.", missing)
        for col in self.feature_cols:
            if col in df.columns:
                X[col] = df[col]
            else:
                X[col] = 0.0
        if self.config.include_state_onehot and "hmm_state" in df.columns:
            state_dummies = pd.get_dummies(df["hmm_state"], prefix="state", dummy_na=False)
            for col in sorted(state_dummies.columns):
                X[col] = state_dummies[col]
        return X

    def fit(self, df: pd.DataFrame, target_col: str = "y_fwd") -> None:
        usable = df.dropna(subset=[target_col])
        if usable.empty:
            logging.warning("No samples available to fit price expert.")
            self.pipeline = None
            self.columns_ = []
            return
        X = self._build_design_matrix(usable)
        y = usable[target_col]
        X = X.dropna()
        y = y.loc[X.index]
        self.columns_ = list(X.columns)
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "ridge",
                    Ridge(alpha=self.config.alpha, random_state=self.config.random_state),
                ),
            ]
        )
        self.pipeline.fit(X, y)

    def predict(self, df: pd.DataFrame) -> pd.Series:
        if self.pipeline is None or not self.columns_:
            return pd.Series(0.0, index=df.index)
        X = self._build_design_matrix(df)
        # align columns
        for col in self.columns_:
            if col not in X.columns:
                X[col] = 0.0
        X = X[self.columns_]
        X = X.fillna(0.0)
        preds = self.pipeline.predict(X)
        return pd.Series(preds, index=df.index)
