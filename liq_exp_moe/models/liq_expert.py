from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Hashable, Iterable, Optional, Tuple

import numpy as np
import pandas as pd

from .hazard import HazardConfig, HazardModel


def _shrink(stat: Optional[Tuple[int, float]], parent_mean: float, kappa: float) -> float:
    if stat is None:
        return parent_mean
    n, m = stat
    if n <= 0:
        return parent_mean
    weight = n / (n + kappa)
    return weight * m + (1 - weight) * parent_mean


@dataclass
class DurationStats:
    kappa: float = 50.0
    global_mean: float = 0.0
    exit_level: Dict[int, Tuple[int, float]] = None  # exit -> (n, mean)
    state_exit: Dict[Tuple[int, int], Tuple[int, float]] = None  # (state, exit)
    state_age_exit: Dict[Tuple[int, Hashable, int], Tuple[int, float]] = None  # (state, age_bucket, exit)
    situation_age_exit: Dict[Tuple[Hashable, Hashable, int], Tuple[int, float]] = None  # (situation, age_bucket, exit)

    def fit(self, df: pd.DataFrame) -> None:
        usable = df.dropna(subset=["y_fwd", "exit_next_H"])
        if usable.empty:
            logging.warning("No samples for duration stats; using zero global mean.")
            self.global_mean = 0.0
            self.exit_level = {}
            self.state_exit = {}
            self.state_age_exit = {}
            self.situation_age_exit = {}
            return

        self.global_mean = float(usable["y_fwd"].mean())

        def agg(keys: Iterable[str]) -> Dict[Tuple, Tuple[int, float]]:
            if not isinstance(keys, (list, tuple)):
                keys = [keys]
            groups = usable.groupby(keys)["y_fwd"].agg(["count", "mean"])
            stats: Dict[Tuple, Tuple[int, float]] = {}

            def _normalize(val):
                if isinstance(val, (float, np.floating)) and float(val).is_integer():
                    return int(val)
                return val

            for k, row in groups.iterrows():
                c, m = row["count"], row["mean"]
                if isinstance(k, tuple):
                    key = tuple(_normalize(x) for x in k)
                else:
                    key = _normalize(k)
                stats[key] = (int(c), float(m))
            return stats

        self.exit_level = agg(["exit_next_H"])
        self.state_exit = agg(["hmm_state", "exit_next_H"])
        self.state_age_exit = agg(["hmm_state", "age_bucket", "exit_next_H"])
        self.situation_age_exit = agg(["situation", "age_bucket", "exit_next_H"])

    def mean_for(self, situation: Hashable, state: int, age_bucket: Hashable, exit_val: int) -> float:
        """
        Return shrunk mean for given grouping using hierarchical parents.
        """
        m_global = self.global_mean
        m_exit = _shrink(self.exit_level.get(exit_val), m_global, self.kappa)
        m_state_exit = _shrink(self.state_exit.get((state, exit_val)), m_exit, self.kappa)
        m_state_age_exit = _shrink(self.state_age_exit.get((state, age_bucket, exit_val)), m_state_exit, self.kappa)
        m_situation_age_exit = _shrink(
            self.situation_age_exit.get((situation, age_bucket, exit_val)), m_state_age_exit, self.kappa
        )
        return m_situation_age_exit


class LiquidationExpert:
    """
    Combines duration-dependent statistics with an HSMM-style hazard model.
    """

    def __init__(self, hazard_model: HazardModel, duration_stats: DurationStats):
        self.hazard_model = hazard_model
        self.duration_stats = duration_stats

    @classmethod
    def fit(
        cls,
        df: pd.DataFrame,
        hazard_features: Iterable[str],
        hazard_config: Optional[HazardConfig] = None,
        kappa: float = 50.0,
    ) -> "LiquidationExpert":
        hazard_model = HazardModel(feature_cols=hazard_features, config=hazard_config)
        hazard_model.fit(df)
        duration_stats = DurationStats(kappa=kappa)
        duration_stats.fit(df)
        return cls(hazard_model=hazard_model, duration_stats=duration_stats)

    def _vectorized_mean(self, df: pd.DataFrame, exit_val: int) -> pd.Series:
        keys = list(zip(df["situation"], df["hmm_state"], df["age_bucket"]))
        unique_keys = set(keys)
        cache: Dict[Tuple, float] = {}
        for key in unique_keys:
            sit, state, age = key
            cache[key] = self.duration_stats.mean_for(sit, int(state), age, exit_val)
        return pd.Series([cache[k] for k in keys], index=df.index)

    def predict_components(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return pd.DataFrame(columns=["p_exit", "mu_stay", "mu_exit", "mu_liq"])
        p_exit = self.hazard_model.predict_proba(df)
        mu_exit = self._vectorized_mean(df, exit_val=1)
        mu_stay = self._vectorized_mean(df, exit_val=0)
        mu_liq = (1 - p_exit) * mu_stay + p_exit * mu_exit
        return pd.DataFrame(
            {"p_exit": p_exit, "mu_stay": mu_stay, "mu_exit": mu_exit, "mu_liq": mu_liq}, index=df.index
        )
