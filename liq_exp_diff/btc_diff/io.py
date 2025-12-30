from __future__ import annotations

import pandas as pd


REQUIRED_COLS = ("time", "price", "mu_mix", "hmm_state")


def read_input_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found: {list(df.columns)}")

    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    if df["time"].isna().any():
        bad = df[df["time"].isna()].head(5)
        raise ValueError(f"Unparsable timestamps in 'time'. Examples:\n{bad}")

    df = df.sort_values("time").reset_index(drop=True)
    if not df["time"].is_monotonic_increasing:
        raise ValueError("time is not monotonic after sorting; check duplicates / data issues.")

    df["hmm_state"] = df["hmm_state"].astype(int)
    return df
