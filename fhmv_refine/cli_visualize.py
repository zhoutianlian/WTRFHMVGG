from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import pandas as pd

from .visualize import make_market_status_figure, write_html


def _read_table(path: str) -> pd.DataFrame:
    p = path.lower()
    if p.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _parse_time(s: Optional[str]) -> Optional[pd.Timestamp]:
    if s is None:
        return None
    return pd.to_datetime(s, utc=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="Predictions file from cli_infer (.parquet or .csv)")
    ap.add_argument("--csv", default=None, help="Optional: raw CSV to use 10m price series (recommended if model cadence != 10m)")
    ap.add_argument("--start", default=None, help="Start time (ISO)")
    ap.add_argument("--end", default=None, help="End time (ISO)")
    ap.add_argument("--freq_min", type=int, default=10, help="Plot frequency in minutes (default: 10)")
    ap.add_argument("--status_col", default="status", help="Column to shade by (default: status). Use 'market_status' to plot BULL/BEAR/NEUTRAL.")
    ap.add_argument("--shade_mode", choices=["subplot", "background"], default="subplot", help="Shading style: compact regime band ('subplot') or full background ('background').")
    ap.add_argument("--shade_opacity", type=float, default=0.85, help="Shading opacity (default: 0.85).")
    ap.add_argument("--band_height", type=float, default=0.14, help="When shade_mode=subplot: height fraction for the regime band (default: 0.14).")
    ap.add_argument("--out_dir", default="output", help="Output directory for HTML")
    ap.add_argument("--name", default="status.html", help="HTML filename")
    ap.add_argument("--title", default=None, help="Plot title")
    args = ap.parse_args()

    start = _parse_time(args.start)
    end = _parse_time(args.end)

    pred_df = _read_table(args.pred)
    if "time" not in pred_df.columns:
        raise ValueError("Predictions file must contain a 'time' column.")

    pred_df["time"] = pd.to_datetime(pred_df["time"], utc=True, errors="coerce")
    pred_df = pred_df.dropna(subset=["time"]).sort_values("time")

    if start is not None:
        pred_df = pred_df.loc[pred_df["time"] >= start]
    if end is not None:
        pred_df = pred_df.loc[pred_df["time"] <= end]

    if pred_df.empty:
        raise ValueError("No rows to plot after applying --start/--end.")

    df_plot = pred_df.copy()
    if args.status_col not in df_plot.columns:
        raise ValueError(f"Predictions file must contain the requested status column: {args.status_col}")

    # Optional: use raw CSV price at 10m (or requested freq) for a smoother price chart.
    if args.csv is not None:
        raw = pd.read_csv(args.csv)
        if "time" not in raw.columns or "price" not in raw.columns:
            raise ValueError("Raw CSV must include 'time' and 'price'.")

        raw["time"] = pd.to_datetime(raw["time"], utc=True, errors="coerce")
        raw = raw.dropna(subset=["time"]).sort_values("time")
        if start is not None:
            raw = raw.loc[raw["time"] >= start]
        if end is not None:
            raw = raw.loc[raw["time"] <= end]

        raw = raw.set_index("time")
        rule = f"{int(args.freq_min)}min"
        raw = raw.resample(rule).last()
        raw["price"] = raw["price"].astype(float).ffill()

        pred_idx = pred_df.set_index("time").sort_index()
        pred_aligned = pred_idx.reindex(raw.index, method="ffill")
        df_plot = raw[["price"]].join(pred_aligned.drop(columns=["price"], errors="ignore"), how="left").reset_index()
        df_plot = df_plot.dropna(subset=["price", args.status_col])

    title = args.title or f"Status ({args.status_col}, {args.freq_min}m)"
    fig = make_market_status_figure(
        df_plot,
        title=title,
        freq_min=args.freq_min,
        status_col=args.status_col,
        shade_mode=args.shade_mode,
        shade_opacity=args.shade_opacity,
        band_height=args.band_height,
    )

    out_path = str(Path(args.out_dir) / args.name)
    write_html(fig, out_path)
    print(f"Wrote HTML: {out_path}")


if __name__ == "__main__":
    main()
