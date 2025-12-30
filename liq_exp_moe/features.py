import logging
from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

EPS = 1e-8


@dataclass
class AgeBucketConfig:
    """
    Configurable age buckets.
    Default edges follow the design spec:
        a0:    age == 0
        a1_2:  1-2
        a3_5:  3-5
        a6_11: 6-11
        a12_23:12-23
        a24p:  24+
    """

    edges: Sequence[int] = field(default_factory=lambda: [0, 1, 3, 6, 12, 24])
    labels: Sequence[str] = field(
        default_factory=lambda: ["a0", "a1_2", "a3_5", "a6_11", "a12_23", "a24p"]
    )

    def bucket(self, age: pd.Series) -> pd.Series:
        bins = list(self.edges) + [np.inf]
        return pd.cut(age, bins=bins, labels=self.labels, right=False, include_lowest=True)


def compute_base_features(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    out = df.copy()
    out["logp"] = np.log(out["price"])
    out["r_10m"] = out["logp"] - out["logp"].shift(1)
    out["y_fwd"] = out["logp"].shift(-horizon) - out["logp"]
    return out


def compute_liquidation_features(df: pd.DataFrame, eps: float = EPS) -> pd.DataFrame:
    out = df.copy()
    # Map external column names to internal names
    if {"fll_cwt_kf", "fsl_cwt_kf", "diff_ls_cwt_kf",
        "risk_priority_number", 'total_ls_cwt_kf', 'diff_dom_ls_cwt_kf'}.issubset(out.columns):
        out["P_eff_L"] = out["fll_cwt_kf"]
        out["P_eff_S"] = out["fsl_cwt_kf"]
        out["NetP"] = out["diff_ls_cwt_kf"]
        out["RPN"] = out["risk_priority_number"]
        out["TotalP"] = out["total_ls_cwt_kf"]
        out["dom"] = out["diff_dom_ls_cwt_kf"]
        out["logTotalP"] = np.log1p(out["TotalP"])
    else:
        missing = {"NetP", "TotalP", "RPN", "dom", "logTotalP"}
        for col in missing:
            out[col] = np.nan
        logging.warning(
            "Liquidation columns (fll_cwt_kf/fsl_cwt_kf/diff_ls_cwt_kf/risk_priority_number) missing; continuing in degraded mode."
        )
    return out


def compute_episode_features(df: pd.DataFrame, age_cfg: Optional[AgeBucketConfig] = None) -> pd.DataFrame:
    if age_cfg is None:
        age_cfg = AgeBucketConfig()
    out = df.copy()
    state = out["hmm_state"]
    episode_break = state.ne(state.shift(1)).astype(int)
    out["episode_id"] = episode_break.cumsum()
    out["age_in_state"] = out.groupby("episode_id").cumcount()

    first_idx = out.groupby("episode_id").head(1).index
    prev_states = state.shift(1).loc[first_idx]
    prev_state_map = {out.loc[idx, "episode_id"]: prev_states.loc[idx] for idx in first_idx}
    out["prev_distinct_state"] = out["episode_id"].map(prev_state_map)
    out["prev_distinct_state"] = out.groupby("episode_id")["prev_distinct_state"].transform("first")
    out["situation"] = (
        out["prev_distinct_state"].fillna("None").astype(str) + "->" + out["hmm_state"].astype(str)
    )
    out["age_bucket"] = age_cfg.bucket(out["age_in_state"])
    return out


def compute_price_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["mom_1h"] = out["logp"] - out["logp"].shift(6)
    out["mom_3h"] = out["logp"] - out["logp"].shift(18)
    out["mom_12h"] = out["logp"] - out["logp"].shift(72)
    out["vol_1h"] = out["r_10m"].rolling(6, min_periods=3).std()
    out["vol_3h"] = out["r_10m"].rolling(18, min_periods=6).std()
    out["vol_12h"] = out["r_10m"].rolling(72, min_periods=12).std()
    return out


def compute_exit_label(df: pd.DataFrame, horizon: int) -> pd.Series:
    exit_flag = pd.Series(False, index=df.index)
    for k in range(1, horizon + 1):
        exit_flag |= df["hmm_state"].shift(-k) != df["hmm_state"]
    exit_flag = exit_flag.astype(float)
    # Rows near the end where future states are unknown -> NaN
    max_shift = df["hmm_state"].shift(-horizon)
    exit_flag.loc[max_shift.isna()] = np.nan
    return exit_flag


def make_features(
    df: pd.DataFrame,
    horizon: int,
    age_cfg: Optional[AgeBucketConfig] = None,
    eps: float = EPS,
) -> pd.DataFrame:
    """
    Compute all engineered features required by the modeling pipeline.
    """
    out = compute_base_features(df, horizon=horizon)
    out = compute_liquidation_features(out, eps=eps)
    out = compute_episode_features(out, age_cfg=age_cfg)
    out = compute_price_features(out)
    out["exit_next_H"] = compute_exit_label(out, horizon=horizon)
    return out
