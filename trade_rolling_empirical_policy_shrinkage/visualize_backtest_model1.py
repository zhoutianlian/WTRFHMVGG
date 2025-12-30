"""
visualize_backtest_model1.py

Generate interactive HTML visualizations for Model 1 backtest output.

Outputs:
- btc_price_portfolio.html
- btc_price_trade.html
"""
from __future__ import annotations

import argparse
import json
import os
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd


DEFAULT_STATE_COLORS = {
    1: "#264653",
    2: "#2A9D8F",
    3: "#E9C46A",
    4: "#F4A261",
    5: "#E76F51",
}


def _require_columns(df: pd.DataFrame, cols: Iterable[str], where: str = "") -> None:
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns {missing} {where}".strip())


def _to_utc_times(df: pd.DataFrame, time_col: str = "time") -> pd.Series:
    times = pd.to_datetime(df[time_col], utc=True, errors="coerce")
    return times


def _format_time(ts: pd.Timestamp) -> str:
    ts = pd.Timestamp(ts)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def _state_segments(times: pd.Series, states: np.ndarray) -> List[Tuple[pd.Timestamp, pd.Timestamp, int]]:
    if len(states) == 0:
        return []
    segments = []
    start_idx = 0
    for i in range(1, len(states)):
        if states[i] != states[i - 1]:
            segments.append((times.iloc[start_idx], times.iloc[i], int(states[start_idx])))
            start_idx = i
    if len(times) > 1:
        deltas = times.diff().dropna()
        bar_delta = deltas.median() if len(deltas) else pd.Timedelta(minutes=30)
    else:
        bar_delta = pd.Timedelta(minutes=30)
    segments.append((times.iloc[start_idx], times.iloc[-1] + bar_delta, int(states[start_idx])))
    return segments


def _build_state_shapes(segments: List[Tuple[pd.Timestamp, pd.Timestamp, int]], colors: Dict[int, str]) -> List[Dict[str, object]]:
    shapes = []
    for start, end, state in segments:
        color = colors.get(state, "#CCCCCC")
        shapes.append(
            {
                "type": "rect",
                "xref": "x",
                "yref": "paper",
                "x0": _format_time(start),
                "x1": _format_time(end),
                "y0": 0,
                "y1": 1,
                "fillcolor": color,
                "opacity": 0.08,
                "line": {"width": 0},
                "layer": "below",
            }
        )
    return shapes


def _build_state_legend_traces(states: Iterable[int], colors: Dict[int, str], x_anchor: str, y_anchor: float) -> List[Dict[str, object]]:
    traces = []
    for state in states:
        color = colors.get(int(state), "#CCCCCC")
        traces.append(
            {
                "type": "scatter",
                "mode": "markers",
                "x": [x_anchor],
                "y": [y_anchor],
                "marker": {"size": 10, "color": color, "line": {"color": "#444", "width": 0.5}},
                "name": f"hmm_state={int(state)}",
                "visible": True,
                "showlegend": True,
                "hoverinfo": "skip",
            }
        )
    return traces


def _layout_base(title: str, shapes: List[Dict[str, object]]) -> Dict[str, object]:
    return {
        "title": {"text": title, "x": 0.01, "xanchor": "left"},
        "hovermode": "x unified",
        "dragmode": "zoom",
        "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.16, "xanchor": "left", "x": 0, "bgcolor": "rgba(255,255,255,0.9)", "font": {"size": 12}},
        "margin": {"l": 60, "r": 60, "t": 110, "b": 70},
        "plot_bgcolor": "white",
        "paper_bgcolor": "white",
        "shapes": shapes,
        "xaxis": {
            "title": "Time (UTC)",
            "type": "date",
            "rangeslider": {"visible": True, "thickness": 0.1},
            "rangeselector": {
                "buttons": [
                    {"count": 1, "label": "1D", "step": "day", "stepmode": "backward"},
                    {"count": 7, "label": "1W", "step": "day", "stepmode": "backward"},
                    {"count": 1, "label": "1M", "step": "month", "stepmode": "backward"},
                    {"count": 3, "label": "3M", "step": "month", "stepmode": "backward"},
                    {"step": "all", "label": "All"},
                ],
                "x": 0,
                "y": 1.08,
                "xanchor": "left",
                "yanchor": "bottom",
                "bgcolor": "rgba(255,255,255,0.9)",
                "font": {"size": 12},
            },
        },
    }


def _write_html(path: str, title: str, div_id: str, data: List[Dict[str, object]], layout: Dict[str, object]) -> None:
    config = {"responsive": True, "displaylogo": False, "scrollZoom": True}
    html = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8"/>
  <title>{title}</title>
  <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
  <style>
    body {{ margin: 0; font-family: Arial, sans-serif; }}
    #{div_id} {{ width: 100%; height: 100vh; }}
  </style>
</head>
<body>
  <div id="{div_id}"></div>
  <script>
    const data = {json.dumps(data)};
    const layout = {json.dumps(layout)};
    const config = {json.dumps(config)};
    Plotly.newPlot("{div_id}", data, layout, config);
  </script>
</body>
</html>
"""
    with open(path, "w") as f:
        f.write(html)


def build_price_equity_plot(df: pd.DataFrame, out_path: str, state_colors: Dict[int, str]) -> None:
    times = _to_utc_times(df)
    states = df["hmm_state"].astype(int).values
    segments = _state_segments(times, states)
    shapes = _build_state_shapes(segments, state_colors)

    x = times.dt.strftime("%Y-%m-%dT%H:%M:%SZ").tolist()
    price = df["price"].astype(float).values.tolist()
    equity = df["equity"].astype(float).values.tolist()

    data = [
        {
            "type": "scatter",
            "mode": "lines",
            "name": "BTC Price",
            "x": x,
            "y": price,
            "line": {"color": "#111111", "width": 1.4},
            "hovertemplate": "%{x}<br>Price: %{y:.2f}<extra></extra>",
        },
        {
            "type": "scatter",
            "mode": "lines",
            "name": "Portfolio Value",
            "x": x,
            "y": equity,
            "yaxis": "y2",
            "line": {"color": "#2A9D8F", "width": 1.6},
            "hovertemplate": "%{x}<br>Portfolio: %{y:.4f}<extra></extra>",
        },
    ]

    legend_traces = _build_state_legend_traces(sorted(set(states)), state_colors, x[0], price[0])
    data.extend(legend_traces)

    layout = _layout_base("BTC Price vs Portfolio Value", shapes)
    layout.update(
        {
            "yaxis": {"title": "BTC Price", "showgrid": True, "gridcolor": "#EFEFEF"},
            "yaxis2": {"title": "Portfolio Value", "overlaying": "y", "side": "right", "showgrid": False},
        }
    )

    _write_html(out_path, "BTC Price vs Portfolio Value", "price_equity", data, layout)


def build_price_trade_plot(df: pd.DataFrame, out_path: str, state_colors: Dict[int, str]) -> None:
    times = _to_utc_times(df)
    states = df["hmm_state"].astype(int).values
    segments = _state_segments(times, states)
    shapes = _build_state_shapes(segments, state_colors)

    x = times.dt.strftime("%Y-%m-%dT%H:%M:%SZ").tolist()
    price = df["price"].astype(float).values.tolist()
    trade = df["executed_trade"].astype(float).values
    trade_colors = [
        "#2A9D8F" if v > 0 else "#E76F51" if v < 0 else "#BDBDBD" for v in trade
    ]

    data = [
        {
            "type": "scatter",
            "mode": "lines",
            "name": "BTC Price",
            "x": x,
            "y": price,
            "line": {"color": "#111111", "width": 1.4},
            "hovertemplate": "%{x}<br>Price: %{y:.2f}<extra></extra>",
            "yaxis": "y",
            "showlegend": True,
        },
        {
            "type": "bar",
            "name": "Trade Amount",
            "x": x,
            "y": trade.tolist(),
            "yaxis": "y2",
            "marker": {"color": trade_colors},
            "opacity": 0.8,
            "hovertemplate": "%{x}<br>Trade Amount: %{y:.4f}<extra></extra>",
            "showlegend": True,
        },
    ]

    legend_traces = _build_state_legend_traces(sorted(set(states)), state_colors, x[0], price[0])
    data.extend(legend_traces)

    layout = _layout_base("BTC Price vs Trade Amount", shapes)
    layout.update(
        {
            # Two-row layout with shared x-axis
            "yaxis": {"title": "BTC Price", "showgrid": True, "gridcolor": "#EFEFEF", "domain": [0.35, 1.0]},
            "yaxis2": {
                "title": "Trade Amount",
                "domain": [0.0, 0.30],
                "showgrid": True,
                "gridcolor": "#F3F3F3",
                "zeroline": True,
                "zerolinecolor": "#CCCCCC",
            },
            "xaxis": {
                **layout["xaxis"],
                "rangeslider": {"visible": True, "thickness": 0.12},
                "domain": [0.0, 1.0],
            },
            "hovermode": "x unified",
            "hoverlabel": {"bgcolor": "rgba(255,255,255,0.95)", "font": {"size": 12}},
            "height": 900,
            "shapes": shapes,
        }
    )

    _write_html(out_path, "BTC Price vs Trade Amount", "price_trade", data, layout)


def main() -> None:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=os.path.join(base_dir, "output", "bt_tape.csv"), help="Backtest tape CSV path")
    ap.add_argument("--out_dir", default=os.path.join(base_dir, "output"), help="Output directory for HTML files")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    _require_columns(df, ["time", "price", "equity", "executed_trade", "hmm_state"], where="in backtest tape")
    df = df.dropna(subset=["time"]).copy()
    df["time"] = _to_utc_times(df)
    df = df.dropna(subset=["time"]).sort_values("time").drop_duplicates(subset=["time"], keep="last").reset_index(drop=True)

    if df.empty:
        raise ValueError("Input backtest tape is empty after cleaning.")

    os.makedirs(args.out_dir, exist_ok=True)
    price_equity_path = os.path.join(args.out_dir, "btc_price_portfolio.html")
    price_trade_path = os.path.join(args.out_dir, "btc_price_trade.html")

    build_price_equity_plot(df, price_equity_path, DEFAULT_STATE_COLORS)
    build_price_trade_plot(df, price_trade_path, DEFAULT_STATE_COLORS)

    print("Wrote:", price_equity_path)
    print("Wrote:", price_trade_path)


if __name__ == "__main__":
    main()

    """
    python visualize_backtest_model1.py \
        --input ./output/bt_tape.csv \
        --out_dir ./output

    """
