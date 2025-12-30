#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Pastel-but-visible palette for fallback hmm_state shading
STATE_PALETTE = [
    "#D6E5FF",
    "#F7DDF0",
    "#CFF5E2",
    "#FFE6C7",
    "#E0DCFF",
    "#C8F2F2",
    "#DDE6FF",
    "#F5D9C0",
    "#D0DFFF",
]

# Preferred colors for specific hmm_state values
STATE_FIXED_COLORS = {
    1: "#3A7BD5",  # blue
    2: "#2E9B4A",  # green
    3: "#F2C94C",  # yellow
    4: "#F2994A",  # orange
    5: "#D9534F",  # red
}


def _require_columns(df: pd.DataFrame, cols: Sequence[str]) -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Found: {list(df.columns)}")


def load_records(path: str | Path) -> pd.DataFrame:
    """Load per-record output (period_records_full.csv.gz) and sort by time."""
    df = pd.read_csv(path)
    _require_columns(df, ["time", "price", "err", "hmm_state", "kind"])
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    if df["time"].isna().any():
        bad = df[df["time"].isna()].head(5)
        raise ValueError(f"Unparsable timestamps in 'time'. Examples:\n{bad}")
    df = df.sort_values("time").reset_index(drop=True)
    return df


def _build_state_color_map(states: Iterable[int]) -> Dict[int, str]:
    colors: Dict[int, str] = {}
    uniq_states = sorted(set(int(v) for v in states))
    # cycle through fallback palette starting after fixed colors
    palette_iter = iter(STATE_PALETTE)
    for s in uniq_states:
        if s in STATE_FIXED_COLORS:
            colors[s] = STATE_FIXED_COLORS[s]
        else:
            colors[s] = next(palette_iter, STATE_PALETTE[-1])
    return colors


def _state_legend_traces(color_map: Dict[int, str]) -> List[go.Scatter]:
    traces: List[go.Scatter] = []
    for s, color in sorted(color_map.items(), key=lambda kv: kv[0]):
        traces.append(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker={"size": 10, "color": color, "symbol": "square"},
                name=f"hmm_state {s}",
                showlegend=True,
            )
        )
    return traces


def _contiguous_runs(values: np.ndarray) -> List[tuple[int, int, int]]:
    runs: List[tuple[int, int, int]] = []
    if len(values) == 0:
        return runs
    start = 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            runs.append((int(values[start]), start, i - 1))
            start = i
    return runs


def _contiguous_true_runs(mask: np.ndarray) -> List[tuple[int, int]]:
    """Return (start, end) runs where mask is True."""
    if mask.size == 0:
        return []
    runs: List[tuple[int, int]] = []
    start = None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        elif (not m) and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def build_state_shapes(df: pd.DataFrame, state_col: str, color_map: Dict[int, str]) -> List[dict]:
    states = df[state_col].to_numpy()
    times = df["time"].to_numpy()
    shapes: List[dict] = []
    for state, a, b in _contiguous_runs(states):
        x0 = times[a]
        x1 = times[b]
        shapes.append(
            dict(
                type="rect",
                xref="x",
                yref="paper",
                x0=x0,
                x1=x1,
                y0=0,
                y1=1,
                fillcolor=color_map.get(state, "#EEF2F7"),
                opacity=0.24,
                line={"width": 0},
                layer="below",
            )
        )
    return shapes


def build_figure(
    df: pd.DataFrame,
    price_col: str = "price",
    diff_col: str = "err",
    kind_col: str = "kind",
    state_col: str = "hmm_state",
) -> go.Figure:
    color_map = _build_state_color_map(df[state_col].unique())

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    diff_col = 'x'

    t = df["time"]
    diff = df[diff_col]
    price = df[price_col]
    kind_arr = df[kind_col].to_numpy()

    # Fill per contiguous run to guarantee exclusivity (never overlap).
    high_runs = _contiguous_true_runs(kind_arr == "high")
    low_runs = _contiguous_true_runs(kind_arr == "low")
    for idx, (a, b) in enumerate(high_runs):
        fig.add_scatter(
            x=t.iloc[a : b + 1],
            y=diff.iloc[a : b + 1],
            mode="lines",
            line={"color": "rgba(12,143,73,0)", "width": 0},
            fill="tozeroy",
            fillcolor="rgba(12,143,73,0.28)",
            name="High area" if idx == 0 else None,
            hovertemplate="Time: %{x}<br>Difference: %{y:.4f}<extra></extra>",
            showlegend=(idx == 0),
            connectgaps=False,
        )
    for idx, (a, b) in enumerate(low_runs):
        fig.add_scatter(
            x=t.iloc[a : b + 1],
            y=diff.iloc[a : b + 1],
            mode="lines",
            line={"color": "rgba(200,55,55,0)", "width": 0},
            fill="tozeroy",
            fillcolor="rgba(200,55,55,0.28)",
            name="Low area" if idx == 0 else None,
            hovertemplate="Time: %{x}<br>Difference: %{y:.4f}<extra></extra>",
            showlegend=(idx == 0),
            connectgaps=False,
        )

    # Legend entries for hmm_state background
    for tr in _state_legend_traces(color_map):
        fig.add_trace(tr)

    fig.add_scatter(
        x=t,
        y=diff,
        mode="lines",
        name="Difference (err)",
        line={"color": "#0B4F6C", "width": 1.8},
        hovertemplate="Time: %{x}<br>Difference: %{y:.4f}<extra></extra>",
    )

    fig.add_scatter(
        x=t,
        y=price,
        mode="lines",
        name="Price",
        line={"color": "#F5853F", "width": 1.4},
        hovertemplate="Time: %{x}<br>Price: %{y:.2f}<extra></extra>",
        secondary_y=True,
    )

    fig.update_layout(
        template="plotly_white",
        hovermode="x unified",
        margin={"l": 70, "r": 70, "t": 90, "b": 80},
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.12,
            "xanchor": "right",
            "x": 0.99,
            "title": {"text": ""},
            "bgcolor": "rgba(255,255,255,0.85)",
        },
        shapes=build_state_shapes(df, state_col=state_col, color_map=color_map),
        title="BTC Forecast-Error vs Price",
    )

    fig.update_yaxes(
        title_text="Difference (err)",
        zeroline=True,
        zerolinecolor="#C7D3DF",
        gridcolor="#E9EEF5",
        secondary_y=False,
    )
    fig.update_yaxes(
        title_text="Price",
        showgrid=False,
        secondary_y=True,
    )
    fig.update_xaxes(
        rangeselector=dict(
            buttons=[
                dict(count=1, step="day", stepmode="backward", label="1d"),
                dict(count=3, step="day", stepmode="backward", label="3d"),
                dict(count=7, step="day", stepmode="backward", label="7d"),
                dict(count=30, step="day", stepmode="backward", label="30d"),
                dict(count=90, step="day", stepmode="backward", label="90d"),
                dict(step="all", label="all"),
            ]
        ),
        rangeslider=dict(visible=True, bgcolor="#F3F5F9"),
        type="date",
        showgrid=True,
        gridcolor="#EEF2F7",
    )
    return fig


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Interactive BTC difference/price visualization.")
    p.add_argument(
        "--records",
        default="output/period_records_full.csv.gz",
        help="Path to period_records_full.csv.gz",
    )
    p.add_argument(
        "--out",
        default="output/diff_price_view.html",
        help="Where to write the HTML plot.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    df = load_records(args.records)
    fig = build_figure(df)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_path), include_plotlyjs="cdn", full_html=True)
    print(f"Wrote visualization to {out_path}")


if __name__ == "__main__":
    main()
"""
python -m btc_diff.visualization --records output/period_records_full.csv.gz --out output/diff_price_view.html
"""
