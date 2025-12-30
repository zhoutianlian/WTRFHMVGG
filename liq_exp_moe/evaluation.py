from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from metrics import directional_accuracy, information_coefficient, mae, rmse, segmented_metrics


@dataclass
class EvaluationResult:
    overall: Dict[str, float]
    segments: Dict[str, Dict[str, float]]
    coverage: Dict[str, float]


def _coverage(df: pd.DataFrame, target_col: str, lo_col: str, hi_col: str, segment: Optional[str] = None) -> Dict[str, float]:
    data = df.dropna(subset=[target_col, lo_col, hi_col])
    if data.empty:
        return {}
    hits = (data[target_col] >= data[lo_col]) & (data[target_col] <= data[hi_col])
    cover = float(hits.mean())
    if not segment:
        return {"coverage": cover, "count": float(len(data))}
    out: Dict[str, float] = {}
    for seg, g in data.groupby(segment):
        seg_hits = (g[target_col] >= g[lo_col]) & (g[target_col] <= g[hi_col])
        out[str(seg)] = float(seg_hits.mean())
    return out


def evaluate_predictions(
    df: pd.DataFrame,
    target_col: str = "y_fwd",
    pred_col: str = "mu_mix",
    lo_col: str = "lo_95",
    hi_col: str = "hi_95",
    segment_cols: Optional[List[str]] = None,
    add_intensity_deciles: bool = True,
) -> EvaluationResult:
    """
    Compute overall and segmented metrics + interval coverage.
    """
    eval_df = df.copy()
    if add_intensity_deciles and "TotalP" in eval_df.columns and eval_df["TotalP"].notna().any():
        eval_df["intensity_decile"] = pd.qcut(eval_df["TotalP"], 10, labels=False, duplicates="drop")

    overall = {
        "mae": mae(eval_df[target_col], eval_df[pred_col]),
        "rmse": rmse(eval_df[target_col], eval_df[pred_col]),
        "ic": information_coefficient(eval_df[target_col], eval_df[pred_col]),
        "directional": directional_accuracy(eval_df[target_col], eval_df[pred_col]),
        "count": float(eval_df[target_col].notna().sum()),
    }

    segments: Dict[str, Dict[str, float]] = {}
    if segment_cols:
        for col in segment_cols:
            if col in eval_df.columns:
                segments[col] = segmented_metrics(eval_df, segment_col=col, pred_col=pred_col, target_col=target_col)

    coverage = _coverage(eval_df, target_col, lo_col, hi_col)
    if segment_cols:
        for col in segment_cols:
            if col in eval_df.columns:
                coverage_keyed = _coverage(eval_df, target_col, lo_col, hi_col, segment=col)
                if coverage_keyed:
                    coverage[f"coverage_by_{col}"] = coverage_keyed

    return EvaluationResult(overall=overall, segments=segments, coverage=coverage)



