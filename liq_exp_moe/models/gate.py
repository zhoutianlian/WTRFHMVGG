from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .hazard import HazardConfig
from .liq_expert import LiquidationExpert
from .price_expert import PriceExpert, PriceExpertConfig


@dataclass
class GateConfig:
    n_folds: int = 5
    min_train_per_fold: int = 200
    include_state_onehot: bool = True
    max_iter: int = 200
    random_state: int = 0


def _sequential_folds(n: int, n_folds: int) -> List[range]:
    boundaries = np.linspace(0, n, n_folds + 1, dtype=int)
    folds = []
    for i in range(n_folds):
        start, end = boundaries[i], boundaries[i + 1]
        if start == end:
            continue
        folds.append(range(start, end))
    return folds


def crossfit_gate_labels(
    train_df: pd.DataFrame,
    hazard_features: Iterable[str],
    hazard_config: Optional[HazardConfig],
    kappa: float,
    price_features: Iterable[str],
    price_config: Optional[PriceExpertConfig],
    gate_config: GateConfig,
    embargo: int = 0,
) -> pd.DataFrame:
    """
    Build out-of-fold expert predictions and gate labels using time-ordered folds.

    Notes
    -----
    If targets are fixed-horizon forward-looking (e.g., `y_fwd` at H bars), the last H rows
    before a validation fold boundary have labels that overlap the validation period. To
    avoid lookahead in cross-fitting, set `embargo` to at least H (often a bit more).
    """
    embargo = int(max(0, embargo))
    n = len(train_df)
    folds = _sequential_folds(n, gate_config.n_folds)
    mu_liq_oof = pd.Series(np.nan, index=train_df.index)
    mu_px_oof = pd.Series(np.nan, index=train_df.index)

    for fold in folds:
        val_idx = list(fold)
        train_end = max(0, fold.start - embargo)
        train_idx = list(range(0, train_end))
        if len(train_idx) < gate_config.min_train_per_fold:
            continue
        train_slice = train_df.iloc[train_idx]
        val_slice = train_df.iloc[val_idx]

        price_model = PriceExpert(feature_cols=price_features, config=price_config)
        price_model.fit(train_slice)

        liq_model = LiquidationExpert.fit(
            df=train_slice,
            hazard_features=hazard_features,
            hazard_config=hazard_config,
            kappa=kappa,
        )
        comp = liq_model.predict_components(val_slice)
        mu_liq_oof.iloc[val_idx] = comp["mu_liq"]
        mu_px_oof.iloc[val_idx] = price_model.predict(val_slice)

    y = train_df["y_fwd"]
    label = np.where(
        (mu_liq_oof.notna()) & (mu_px_oof.notna()) & y.notna(),
        (y - mu_liq_oof).abs() < (y - mu_px_oof).abs(),
        np.nan,
    )
    out = train_df.copy()
    out["mu_liq_oof"] = mu_liq_oof
    out["mu_px_oof"] = mu_px_oof
    out["gate_label"] = label.astype(float)
    return out


class GateModel:
    """
    Logistic gating model trained on OOF expert competition labels.
    """

    def __init__(self, feature_cols: Iterable[str], config: Optional[GateConfig] = None):
        self.feature_cols: List[str] = list(feature_cols)
        self.config = config or GateConfig()
        self.pipeline: Optional[Pipeline] = None
        self.columns_: List[str] = []

    def _build_design(self, df: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        for col in self.feature_cols:
            if col in df.columns:
                X[col] = df[col]
            else:
                X[col] = 0.0
        if self.config.include_state_onehot and "hmm_state" in df.columns:
            dummies = pd.get_dummies(df["hmm_state"], prefix="state")
            for col in sorted(dummies.columns):
                X[col] = dummies[col]
        return X

    def fit(self, df: pd.DataFrame, label_col: str = "gate_label") -> None:
        usable = df.dropna(subset=[label_col])
        if usable.empty:
            logging.warning("No samples to fit gate model; defaulting to 0.5 weight.")
            self.pipeline = None
            self.columns_ = []
            return
        X = self._build_design(usable).fillna(0.0)
        y = usable[label_col]
        self.columns_ = list(X.columns)
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=self.config.max_iter,
                        solver="lbfgs",
                        class_weight="balanced",
                        random_state=self.config.random_state,
                    ),
                ),
            ]
        )
        self.pipeline.fit(X, y)

    def predict_proba(self, df: pd.DataFrame) -> pd.Series:
        if self.pipeline is None or not self.columns_:
            return pd.Series(0.5, index=df.index)
        X = self._build_design(df)
        for col in self.columns_:
            if col not in X.columns:
                X[col] = 0.0
        X = X[self.columns_].fillna(0.0)
        probs = self.pipeline.predict_proba(X)[:, 1]
        return pd.Series(probs, index=df.index)
