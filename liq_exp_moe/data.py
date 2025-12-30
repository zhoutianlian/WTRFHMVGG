import logging
from typing import Iterable, Optional

import pandas as pd

REQUIRED_COLUMNS = ["time", "price", "hmm_state"]


def validate_and_sort(df: pd.DataFrame, required: Optional[Iterable[str]] = None) -> pd.DataFrame:
    """
    Validate that required columns exist and sort by time ascending.

    Parameters
    ----------
    df : pd.DataFrame
        Input data frame.
    required : Iterable[str], optional
        Additional required columns.

    Returns
    -------
    pd.DataFrame
        Sorted dataframe with reset index.
    """
    req = set(REQUIRED_COLUMNS)
    if required:
        req.update(required)
    missing = [c for c in req if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if not pd.api.types.is_datetime64_any_dtype(df["time"]):
        raise ValueError("Column 'time' must be datetime-like")

    df_sorted = df.sort_values("time").reset_index(drop=True)
    if df_sorted["time"].is_monotonic_increasing is False:
        logging.warning("Input time column is not strictly increasing; duplicates may exist.")
    return df_sorted
