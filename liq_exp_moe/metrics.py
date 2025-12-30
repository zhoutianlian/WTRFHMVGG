from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
import pandas as pd


def mae(y_true: pd.Series, y_pred: pd.Series) -> float:
    mask = y_true.notna() & y_pred.notna()
    if mask.sum() == 0:
        return np.nan
    return float(np.abs(y_true[mask] - y_pred[mask]).mean())


def rmse(y_true: pd.Series, y_pred: pd.Series) -> float:
    mask = y_true.notna() & y_pred.notna()
    if mask.sum() == 0:
        return np.nan
    return float(np.sqrt(((y_true[mask] - y_pred[mask]) ** 2).mean()))


def information_coefficient(y_true: pd.Series, y_pred: pd.Series) -> float:
    mask = y_true.notna() & y_pred.notna()
    if mask.sum() == 0:
        return np.nan
    return float(np.corrcoef(y_true[mask], y_pred[mask])[0, 1])


def directional_accuracy(y_true: pd.Series, y_pred: pd.Series) -> float:
    mask = y_true.notna() & y_pred.notna()
    if mask.sum() == 0:
        return np.nan
    return float((np.sign(y_true[mask]) == np.sign(y_pred[mask])).mean())


def segmented_metrics(df: pd.DataFrame, segment_col: str, pred_col: str, target_col: str) -> Dict:
    segments = {}
    for seg, g in df.groupby(segment_col):
        segments[seg] = {
            "mae": mae(g[target_col], g[pred_col]),
            "rmse": rmse(g[target_col], g[pred_col]),
            "ic": information_coefficient(g[target_col], g[pred_col]),
            "directional": directional_accuracy(g[target_col], g[pred_col]),
            "count": len(g),
        }
    return segments
