from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import pandas as pd

from .analysis_predictions import analyze_predictions, write_analysis
from .visualize import compute_status_segments, ordered_unique_labels, resolve_status_colors


def _read_table(path: str) -> pd.DataFrame:
    p = path.lower()
    if p.endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def _write_html_report(df: pd.DataFrame, out_path: str, *, title: str, freq_min: int) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    df = df.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df = df.dropna(subset=["time"]).sort_values("time")

    # Subplots: price+status, score/pos, equity
    fig = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.55, 0.20, 0.25],
        specs=[[{"secondary_y": False}], [{"secondary_y": True}], [{"secondary_y": False}]],
    )

    # Background shading for status on row 1 only
    segs = compute_status_segments(df["time"].to_list(), df["status"].astype(str).to_list(), freq_min=freq_min)
    labels = ordered_unique_labels(df["status"].astype(str).to_list())
    colors = resolve_status_colors(labels)
    for seg in segs:
        color = colors.get(seg.status, "#607d8b")
        fig.add_vrect(
            x0=seg.start,
            x1=seg.end,
            fillcolor=color,
            opacity=0.14,
            layer="below",
            line_width=0,
            row=1,
            col=1,
        )

    fig.add_trace(
        go.Scatter(x=df["time"], y=df["price"].astype(float), mode="lines", name="Price", line=dict(color="#00d5ff", width=2)),
        row=1,
        col=1,
    )

    # Legend entries for status colors (shapes don't show)
    for st in labels:
        color = colors.get(st, "#607d8b")
        fig.add_trace(
            go.Scatter(x=[None], y=[None], mode="markers", name=f"Status: {st}", marker=dict(size=10, color=color), showlegend=True),
            row=1,
            col=1,
        )

    if "score" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["time"], y=df["score"].astype(float), mode="lines", name="Score", line=dict(color="#ffd54f", width=1.6)),
            row=2,
            col=1,
            secondary_y=False,
        )
    if "pos" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["time"], y=df["pos"].astype(float), mode="lines", name="Pos", line=dict(color="#00c853", width=1.2)),
            row=2,
            col=1,
            secondary_y=True,
        )

    if "equity_net" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["time"], y=df["equity_net"].astype(float), mode="lines", name="Equity (net)", line=dict(color="#ff6d00", width=1.8)),
            row=3,
            col=1,
        )
    if "equity_gross" in df.columns:
        fig.add_trace(
            go.Scatter(x=df["time"], y=df["equity_gross"].astype(float), mode="lines", name="Equity (gross)", line=dict(color="#9c27b0", width=1.2)),
            row=3,
            col=1,
        )

    fig.update_layout(
        title=title,
        template="plotly_dark",
        hovermode="x unified",
        height=900,
        margin=dict(l=50, r=30, t=60, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="rgba(255,255,255,0.06)",
        rangeslider=dict(visible=True, thickness=0.07),
    )
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)", title_text="Price", row=1, col=1)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)", title_text="Score", row=2, col=1, secondary_y=False)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)", title_text="Pos", row=2, col=1, secondary_y=True)
    fig.update_yaxes(showgrid=True, gridcolor="rgba(255,255,255,0.06)", title_text="Equity (log)", row=3, col=1)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_path, include_plotlyjs="cdn", full_html=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="Predictions file (.parquet or .csv) from cli_infer")
    ap.add_argument("--out_dir", default="analysis", help="Output directory (writes summary + tables + performance)")
    ap.add_argument("--status_col", default="status", help="Discrete label column to analyze (default: status). Use 'market_status' for BULL/BEAR/NEUTRAL.")
    ap.add_argument("--horizon_min", type=int, default=30, help="Forward-return horizon in minutes (default: 30)")
    ap.add_argument("--freq_min", type=int, default=None, help="Frequency in minutes (default: inferred from timestamps)")
    ap.add_argument("--fee_bps", type=float, default=0.0, help="Fee in bps per position change (default: 0)")
    ap.add_argument("--slippage_bps", type=float, default=0.0, help="Slippage in bps per position change (default: 0)")
    ap.add_argument("--no_html", action="store_true", help="Disable HTML report output")
    ap.add_argument("--title", default="Prediction Analysis", help="HTML report title")
    args = ap.parse_args()

    df = _read_table(args.pred)
    analysis = analyze_predictions(
        df,
        status_col=args.status_col,
        horizon_min=args.horizon_min,
        freq_min=args.freq_min,
        fee_bps=args.fee_bps,
        slippage_bps=args.slippage_bps,
    )

    paths = write_analysis(analysis, out_dir=args.out_dir)

    if not args.no_html:
        out_path = str(Path(args.out_dir) / "report.html")
        _write_html_report(
            analysis.performance.rename(columns={"time": "time"}),
            out_path,
            title=args.title,
            freq_min=int(analysis.summary["freq_min"]),
        )
        paths["report_html"] = out_path

    print("Wrote analysis:")
    for k, v in paths.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
