from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from liq_dataflow.utils.time import filter_data


def _rangeselector_buttons() -> list[dict[str, Any]]:
    return [
        {"count": 24, "label": "1D", "step": "hour", "stepmode": "backward"},
        {"count": 7, "label": "1W", "step": "day", "stepmode": "backward"},
        {"count": 1, "label": "1M", "step": "month", "stepmode": "backward"},
        {"count": 3, "label": "3M", "step": "month", "stepmode": "backward"},
        {"count": 6, "label": "6M", "step": "month", "stepmode": "backward"},
        {"count": 1, "label": "1Y", "step": "year", "stepmode": "backward"},
        {"step": "all", "label": "ALL"},
    ]


def _write_html(fig: go.Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pio.write_html(
        fig,
        file=str(output_path),
        full_html=True,
        include_plotlyjs="cdn",
        config={"responsive": True, "scrollZoom": True, "displaylogo": False},
    )


def _maybe_write_latest(output_path: Path) -> None:
    if "-latest" in output_path.stem:
        return
    stem_parts = output_path.stem.split("-")
    if len(stem_parts) < 5:
        return
    latest_stem = "-".join(stem_parts[:-4] + ["latest"])
    latest_path = output_path.with_name(f"{latest_stem}{output_path.suffix}")
    latest_path.write_text(output_path.read_text(encoding="utf-8"), encoding="utf-8")


def write_signal_arrow_dashboard(
    df: pd.DataFrame,
    output_path: Path,
    *,
    n_days: int | None = None,
    title: str | None = None,
) -> None:
    if "time" not in df.columns:
        dfp = df.reset_index()
    else:
        dfp = df.copy()
    dfp["time"] = pd.to_datetime(dfp["time"])
    dfp = dfp.sort_values("time").reset_index(drop=True)
    dfp = filter_data(dfp, n_days=n_days, start_date=None, end_date=None)
    dfp["time"] = pd.to_datetime(dfp["time"])
    dfp = dfp.sort_values("time").reset_index(drop=True)

    current_time = pd.to_datetime(dfp.iloc[-1]["time"])
    if title is None:
        title = f"Trading Signals - {current_time.strftime('%Y-%m-%d %H:%M')}"

    time = dfp["time"]
    price = pd.to_numeric(dfp["price"], errors="coerce")

    fig = go.Figure()

    fig.add_trace(go.Scatter(x=time, y=price, mode="lines", name="Price", line={"color": "#f1c232", "width": 1.2}))

    if "signal_l1" in dfp.columns:
        sig_l1 = pd.to_numeric(dfp["signal_l1"], errors="coerce")
        y_buy = price.where(sig_l1 == 1)
        y_sell = price.where(sig_l1 == -1)
        fig.add_trace(
            go.Scatter(
                x=time,
                y=y_buy,
                mode="lines",
                line={"color": "rgba(0,0,0,0)"},
                fill="tozeroy",
                fillcolor="rgba(106,168,79,0.20)",
                name="Signal L1=Buy",
                connectgaps=False,
                showlegend=False,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=time,
                y=y_sell,
                mode="lines",
                line={"color": "rgba(0,0,0,0)"},
                fill="tozeroy",
                fillcolor="rgba(224,102,102,0.20)",
                name="Signal L1=Sell",
                connectgaps=False,
                showlegend=False,
            )
        )

    if {"signal_l1", "is_keep", "dominance_last"}.issubset(dfp.columns):
        buy_l1 = dfp[(dfp["signal_l1"] == 1) & (dfp["is_keep"] == 0) & (dfp["dominance_last"] == -1)]
        sell_l1 = dfp[(dfp["signal_l1"] == -1) & (dfp["is_keep"] == 0) & (dfp["dominance_last"] == 1)]
        if not buy_l1.empty:
            fig.add_trace(
                go.Scatter(
                    x=buy_l1["time"],
                    y=pd.to_numeric(buy_l1["price"], errors="coerce"),
                    mode="markers",
                    name="Buy Signal L1",
                    marker={"symbol": "triangle-up", "color": "#38761d", "size": 9, "opacity": 0.9},
                )
            )
        if not sell_l1.empty:
            fig.add_trace(
                go.Scatter(
                    x=sell_l1["time"],
                    y=pd.to_numeric(sell_l1["price"], errors="coerce"),
                    mode="markers",
                    name="Sell Signal L1",
                    marker={"symbol": "triangle-down", "color": "#cc0000", "size": 9, "opacity": 0.9},
                )
            )

    if "signal_l3" in dfp.columns:
        buy_l3 = dfp[dfp["signal_l3"] == 1]
        sell_l3 = dfp[dfp["signal_l3"] == -1]
        if not buy_l3.empty:
            fig.add_trace(
                go.Scatter(
                    x=buy_l3["time"],
                    y=pd.to_numeric(buy_l3["price"], errors="coerce"),
                    mode="markers",
                    name="Buy Signal L3",
                    marker={"symbol": "star", "color": "#e06666", "size": 9, "opacity": 0.8},
                )
            )
        if not sell_l3.empty:
            fig.add_trace(
                go.Scatter(
                    x=sell_l3["time"],
                    y=pd.to_numeric(sell_l3["price"], errors="coerce"),
                    mode="markers",
                    name="Sell Signal L3",
                    marker={"symbol": "star", "color": "#6aa84f", "size": 9, "opacity": 0.8},
                )
            )

    if "signal_l2" in dfp.columns:
        for t in time[dfp["signal_l2"] == 1]:
            fig.add_vline(x=t, line_color="#6aa84f", line_width=1, opacity=0.35)
        for t in time[dfp["signal_l2"] == -1]:
            fig.add_vline(x=t, line_color="#e06666", line_width=1, opacity=0.35)

    fig.update_layout(
        template="plotly_dark",
        title=title,
        hovermode="x unified",
        height=650,
        margin={"l": 60, "r": 20, "t": 80, "b": 60},
    )
    fig.update_xaxes(rangeselector={"buttons": _rangeselector_buttons()}, rangeslider={"visible": True})

    _write_html(fig, output_path)
    _maybe_write_latest(output_path)
