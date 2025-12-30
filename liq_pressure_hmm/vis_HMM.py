from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.colors import qualitative
from plotly.subplots import make_subplots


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


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


@dataclass(frozen=True)
class HMMVisStyle:
    template: str = "plotly_dark"
    bg: str = "#0b0f1a"
    grid: str = "rgba(255,255,255,0.08)"
    price_color: str = "#f1c232"
    band_alpha: float = 0.18


DEFAULT_STATE_COLORS: dict[int, str] = {
    1: "#4C78A8",  # blue
    2: "#54A24B",  # green
    3: "#F2CF5B",  # yellow
    4: "#E45756",  # red
    5: "#F58518",  # orange
}


def _coerce_time_index(df: pd.DataFrame, time_col: str | None) -> pd.DataFrame:
    dfp = df.copy()
    if time_col is not None:
        dfp[time_col] = pd.to_datetime(dfp[time_col])
        dfp = dfp.set_index(time_col)
    else:
        if not isinstance(dfp.index, pd.DatetimeIndex):
            dfp.index = pd.to_datetime(dfp.index)
    return dfp.sort_index()


def _contiguous_state_segments(df: pd.DataFrame, state_col: str) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    state_change_id = (df[state_col] != df[state_col].shift()).cumsum()
    segments: list[tuple[pd.Timestamp, pd.Timestamp, int]] = []
    for _, grp in df.groupby(state_change_id):
        state = int(grp[state_col].iloc[0])
        start = pd.to_datetime(grp.index[0])
        end = pd.to_datetime(grp.index[-1])
        segments.append((start, end, state))
    return segments


def plot_price_with_hmm_states_html(
    df: pd.DataFrame,
    *,
    output_path: str | Path = "hmm_price_states.html",
    time_col: str | None = None,
    price_col: str = "price",
    state_col: str = "hmm_state",
    title: str | None = None,
    style: HMMVisStyle = HMMVisStyle(),
) -> Path:
    dfp = _coerce_time_index(df, time_col=time_col)
    dfp = dfp.dropna(subset=[price_col, state_col])
    if dfp.empty:
        raise ValueError("Empty dataframe after dropping NaNs for price/state.")

    dfp[state_col] = pd.to_numeric(dfp[state_col], errors="coerce").astype("Int64")
    dfp = dfp.dropna(subset=[state_col])
    dfp[state_col] = dfp[state_col].astype(int)

    unique_states = sorted(dfp[state_col].unique().tolist())
    palette = qualitative.Dark24 if len(unique_states) <= len(qualitative.Dark24) else qualitative.Alphabet
    state_color = {s: DEFAULT_STATE_COLORS.get(s, palette[i % len(palette)]) for i, s in enumerate(unique_states)}

    if title is None:
        end_time = pd.to_datetime(dfp.index.max())
        title = f"HMM Regimes on Price — {end_time.strftime('%Y-%m-%d %H:%M')}"

    fig = go.Figure()

    PriceTrace = go.Scattergl if len(dfp) >= 50_000 else go.Scatter
    fig.add_trace(
        PriceTrace(
            x=dfp.index,
            y=pd.to_numeric(dfp[price_col], errors="coerce"),
            mode="lines",
            name="Price",
            line={"color": style.price_color, "width": 1.25, "simplify": False},
            hovertemplate="%{x|%Y-%m-%d %H:%M}<br>Price=%{y:.2f}<extra></extra>",
        )
    )

    segments = _contiguous_state_segments(dfp, state_col=state_col)
    fig.update_layout(
        shapes=[
            {
                "type": "rect",
                "xref": "x",
                "yref": "paper",
                "x0": start,
                "x1": end,
                "y0": 0,
                "y1": 1,
                "fillcolor": _hex_to_rgba(state_color[state], style.band_alpha),
                "line": {"width": 0},
                "layer": "below",
            }
            for start, end, state in segments
        ]
    )

    for s in unique_states:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker={"symbol": "square", "size": 10, "color": state_color[s]},
                name=f"State {s}",
            )
        )

    fig.update_layout(
        template=style.template,
        title=title,
        hovermode="x unified",
        height=680,
        margin={"l": 70, "r": 160, "t": 120, "b": 60},
        paper_bgcolor=style.bg,
        plot_bgcolor=style.bg,
        legend={
            "orientation": "v",
            "yanchor": "top",
            "y": 1.0,
            "xanchor": "left",
            "x": 1.02,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11},
            "itemsizing": "constant",
        },
        font={"family": "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Arial", "color": "#e8eaed"},
    )

    fig.update_xaxes(
        rangeselector={
            "buttons": _rangeselector_buttons(),
            "x": 0.0,
            "xanchor": "left",
            "y": 1.18,
            "yanchor": "top",
            "font": {"size": 11, "color": "#e8eaed"},
            "bgcolor": "rgba(255,255,255,0.06)",
            "activecolor": "rgba(0,229,255,0.18)",
            "bordercolor": "rgba(255,255,255,0.12)",
            "borderwidth": 1,
        },
        rangeslider={
            "visible": True,
            "thickness": 0.06,
            "bgcolor": "rgba(255,255,255,0.03)",
            "bordercolor": "rgba(255,255,255,0.10)",
            "borderwidth": 1,
        },
        showgrid=True,
        gridcolor=style.grid,
        zeroline=False,
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikecolor="rgba(255,255,255,0.35)",
        spikethickness=1,
    )
    fig.update_yaxes(showgrid=True, gridcolor=style.grid, zeroline=False)

    out_path = Path(output_path)
    _write_html(fig, out_path)
    return out_path


def plot_price_and_exp_ret_with_hmm_states_html(
    df: pd.DataFrame,
    *,
    output_path: str | Path = "hmm_price_exp_ret_30m.html",
    time_col: str | None = None,
    price_col: str = "price",
    exp_ret_col: str = "exp_ret_30m",
    state_col: str = "hmm_state",
    title: str | None = None,
    style: HMMVisStyle = HMMVisStyle(),
) -> Path:
    dfp = _coerce_time_index(df, time_col=time_col)
    dfp = dfp.dropna(subset=[price_col, exp_ret_col, state_col])
    if dfp.empty:
        raise ValueError("Empty dataframe after dropping NaNs for price/exp_ret/state.")

    dfp[state_col] = pd.to_numeric(dfp[state_col], errors="coerce").astype("Int64")
    dfp = dfp.dropna(subset=[state_col])
    dfp[state_col] = dfp[state_col].astype(int)

    unique_states = sorted(dfp[state_col].unique().tolist())
    palette = qualitative.Dark24 if len(unique_states) <= len(qualitative.Dark24) else qualitative.Alphabet
    state_color = {s: DEFAULT_STATE_COLORS.get(s, palette[i % len(palette)]) for i, s in enumerate(unique_states)}

    if title is None:
        end_time = pd.to_datetime(dfp.index.max())
        title = f"HMM Regimes — Price & Exp. Return — {end_time.strftime('%Y-%m-%d %H:%M')}"

    fig = make_subplots(specs=[[{"secondary_y": True}]])

    PriceTrace = go.Scattergl if len(dfp) >= 50_000 else go.Scatter
    fig.add_trace(
        PriceTrace(
            x=dfp.index,
            y=pd.to_numeric(dfp[price_col], errors="coerce"),
            mode="lines",
            name="Price",
            line={"color": style.price_color, "width": 1.25, "simplify": False},
        ),
        secondary_y=False,
    )
    RetTrace = go.Scattergl if len(dfp) >= 50_000 else go.Scatter
    fig.add_trace(
        RetTrace(
            x=dfp.index,
            y=pd.to_numeric(dfp[exp_ret_col], errors="coerce"),
            mode="lines",
            name="Exp. Return (30m)",
            line={"color": "#00e5ff", "width": 1.1, "dash": "dot", "simplify": False},
        ),
        secondary_y=True,
    )

    segments = _contiguous_state_segments(dfp, state_col=state_col)
    fig.update_layout(
        shapes=[
            {
                "type": "rect",
                "xref": "x",
                "yref": "paper",
                "x0": start,
                "x1": end,
                "y0": 0,
                "y1": 1,
                "fillcolor": _hex_to_rgba(state_color[state], style.band_alpha),
                "line": {"width": 0},
                "layer": "below",
            }
            for start, end, state in segments
        ]
    )

    for s in unique_states:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker={"symbol": "square", "size": 10, "color": state_color[s]},
                name=f"State {s}",
            ),
            secondary_y=False,
        )

    fig.update_layout(
        template=style.template,
        title=title,
        hovermode="x unified",
        height=720,
        margin={"l": 70, "r": 170, "t": 120, "b": 60},
        paper_bgcolor=style.bg,
        plot_bgcolor=style.bg,
        legend={
            "orientation": "v",
            "yanchor": "top",
            "y": 1.0,
            "xanchor": "left",
            "x": 1.02,
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"size": 11},
            "itemsizing": "constant",
        },
        font={"family": "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Arial", "color": "#e8eaed"},
    )

    fig.update_xaxes(
        rangeselector={
            "buttons": _rangeselector_buttons(),
            "x": 0.0,
            "xanchor": "left",
            "y": 1.18,
            "yanchor": "top",
            "font": {"size": 11, "color": "#e8eaed"},
            "bgcolor": "rgba(255,255,255,0.06)",
            "activecolor": "rgba(0,229,255,0.18)",
            "bordercolor": "rgba(255,255,255,0.12)",
            "borderwidth": 1,
        },
        rangeslider={
            "visible": True,
            "thickness": 0.06,
            "bgcolor": "rgba(255,255,255,0.03)",
            "bordercolor": "rgba(255,255,255,0.10)",
            "borderwidth": 1,
        },
        showgrid=True,
        gridcolor=style.grid,
        zeroline=False,
    )
    fig.update_yaxes(showgrid=True, gridcolor=style.grid, zeroline=False, secondary_y=False, title_text="Price")
    fig.update_yaxes(showgrid=False, zeroline=False, secondary_y=True, title_text="Exp. Return (30m)")

    out_path = Path(output_path)
    _write_html(fig, out_path)
    return out_path
