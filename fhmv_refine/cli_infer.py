from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import pandas as pd

from .trainer import ModelArtifact
from .inference import predict_market_status


def _infer_format(out_path: str) -> str:
    p = out_path.lower()
    if p.endswith(".parquet"):
        return "parquet"
    if p.endswith(".csv"):
        return "csv"
    return "parquet"


def _write_df(df: pd.DataFrame, out_path: str) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fmt = _infer_format(out_path)
    if fmt == "parquet":
        df.to_parquet(out_path, index=False)
    elif fmt == "csv":
        df.to_csv(out_path, index=False)
    else:
        raise ValueError(f"Unsupported output format inferred from: {out_path}")


def _parse_time(s: Optional[str]) -> Optional[pd.Timestamp]:
    if s is None:
        return None
    return pd.to_datetime(s, utc=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="Path to period_records CSV")
    ap.add_argument("--model", required=True, help="Trained model artifact path (.pkl)")
    ap.add_argument("--start", "--asof", dest="start", default=None, help="Start time (ISO, UTC recommended)")
    ap.add_argument("--end", default=None, help="End time (ISO, UTC recommended)")
    ap.add_argument("--out_dir", default="prediction", help="Output directory for predictions")
    ap.add_argument("--out", default=None, help="Output file path (.parquet or .csv). Default: <out_dir>/predictions.parquet")
    args = ap.parse_args()

    out_path = args.out or str(Path(args.out_dir) / "predictions.parquet")

    raw_df = pd.read_csv(args.csv)
    artifact = ModelArtifact.load(args.model)

    pred = predict_market_status(
        raw_df=raw_df,
        artifact=artifact,
        start_time=_parse_time(args.start),
        end_time=_parse_time(args.end),
    )

    if pred.empty:
        raise ValueError("No predictions produced (empty dataframe). Check --start/--end and input data coverage.")

    out_df = pred.reset_index()
    if "index" in out_df.columns and "time" not in out_df.columns:
        out_df = out_df.rename(columns={"index": "time"})

    _write_df(out_df, out_path)
    print(f"Wrote predictions: {out_path} (decision_minutes={artifact.decision_minutes})")


if __name__ == "__main__":
    main()

