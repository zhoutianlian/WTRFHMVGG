from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

import plotly.graph_objects as go


MARKET_STATUS_COLORS: Dict[str, str] = {
    "BULL": "#00c853",
    "NEUTRAL": "#9e9e9e",
    "BEAR": "#ff1744",
}

REGIME_COLORS: Dict[str, str] = {
    "ST": "#4caf50",
    "VT": "#ff9800",
    "RC": "#2196f3",
    "RHA": "#9c27b0",
    "HPEM": "#f44336",
    "AMB": "#607d8b",
}

# Backwards-compatible name (used by cli_analyze); includes both market status and regimes.
STATUS_COLORS: Dict[str, str] = {
    **MARKET_STATUS_COLORS,
    **REGIME_COLORS,
}

FHMV6_REGIME_ORDER: List[str] = ["ST", "VT", "RC", "RHA", "HPEM", "AMB"]
MARKET_STATUS_ORDER: List[str] = ["BULL", "NEUTRAL", "BEAR"]

_FALLBACK_COLOR = "#607d8b"
_QUAL_PALETTE: List[str] = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
    "#bcbd22",
    "#17becf",
]


def _color_for_label(label: str) -> str:
    s = str(label)
    if s in STATUS_COLORS:
        return STATUS_COLORS[s]
    if s.startswith("p_") and s[2:] in STATUS_COLORS:
        return STATUS_COLORS[s[2:]]

    import hashlib

    idx = int(hashlib.md5(s.encode("utf-8")).hexdigest(), 16) % len(_QUAL_PALETTE)
    return _QUAL_PALETTE[idx]


def ordered_unique_labels(labels: Iterable[str]) -> List[str]:
    uniq = {str(x) for x in labels if x is not None and str(x) != "nan"}
    if uniq.issubset(set(FHMV6_REGIME_ORDER)):
        return [x for x in FHMV6_REGIME_ORDER if x in uniq]
    if uniq.issubset(set(MARKET_STATUS_ORDER)):
        return [x for x in MARKET_STATUS_ORDER if x in uniq]
    return sorted(uniq)


def resolve_status_colors(labels: Iterable[str]) -> Dict[str, str]:
    ordered = ordered_unique_labels(labels)
    return {lab: _color_for_label(lab) for lab in ordered}


@dataclass(frozen=True)
class StatusSegment:
    start: pd.Timestamp
    end: pd.Timestamp
    status: str


def _ensure_time_index(df: pd.DataFrame, time_col: str = "time") -> pd.DataFrame:
    if time_col not in df.columns:
        raise ValueError(f"Missing required column: {time_col}")
    out = df.copy()
    out[time_col] = pd.to_datetime(out[time_col], utc=True, errors="coerce")
    out = out.dropna(subset=[time_col]).sort_values(time_col)
    out = out.set_index(time_col)
    out = out[~out.index.duplicated(keep="last")]
    return out


def regularize_frequency(
    df: pd.DataFrame,
    freq_min: int = 10,
    price_col: str = "price",
    status_col: str = "status",
) -> pd.DataFrame:
    """Regularize to a fixed frequency for plotting.

    This is a visualization helper: it forward-fills status, and forward-fills
    numeric columns to avoid gaps in the plot.
    """
    if freq_min <= 0:
        raise ValueError("freq_min must be positive.")

    out = df.copy()
    rule = f"{int(freq_min)}min"

    out = out.resample(rule).last()
    if price_col in out.columns:
        out[price_col] = out[price_col].astype(float).ffill()
    if status_col in out.columns:
        out[status_col] = out[status_col].astype(str).replace({"nan": np.nan}).ffill()

    # Forward fill remaining numeric columns (score/pos/etc), if present.
    num_cols = [c for c in out.columns if c != status_col and pd.api.types.is_numeric_dtype(out[c])]
    if num_cols:
        out[num_cols] = out[num_cols].ffill()

    out = out.dropna(subset=[price_col, status_col])
    return out


def compute_status_segments(
    times: Iterable[pd.Timestamp],
    statuses: Iterable[str],
    freq_min: int,
) -> List[StatusSegment]:
    t = list(times)
    s = list(statuses)
    if len(t) == 0:
        return []
    if len(t) != len(s):
        raise ValueError("times and statuses must have the same length.")

    step = pd.Timedelta(minutes=int(freq_min))
    segments: List[StatusSegment] = []

    cur_status = str(s[0])
    seg_start = pd.Timestamp(t[0])

    for i in range(1, len(t)):
        si = str(s[i])
        if si != cur_status:
            seg_end = pd.Timestamp(t[i])
            segments.append(StatusSegment(start=seg_start, end=seg_end, status=cur_status))
            seg_start = pd.Timestamp(t[i])
            cur_status = si

    # last segment: extend one step so the last bar is shaded
    segments.append(StatusSegment(start=seg_start, end=pd.Timestamp(t[-1]) + step, status=cur_status))
    return segments


def make_market_status_figure(
    df: pd.DataFrame,
    *,
    title: str = "Market Status (Price + Background Status)",
    freq_min: int = 10,
    price_col: str = "price",
    status_col: str = "status",
    shade_mode: str = "subplot",
    shade_opacity: float = 0.85,
    band_height: float = 0.14,
) -> go.Figure:
    if price_col not in df.columns:
        raise ValueError(f"Missing required column: {price_col}")
    if status_col not in df.columns:
        raise ValueError(f"Missing required column: {status_col}")
    if shade_mode not in {"background", "subplot"}:
        raise ValueError("shade_mode must be one of: background, subplot.")
    if not (0.0 < float(shade_opacity) <= 1.0):
        raise ValueError("shade_opacity must be in (0, 1].")
    if not (0.05 <= float(band_height) <= 0.30):
        raise ValueError("band_height must be in [0.05, 0.30].")

    idx_df = _ensure_time_index(df, time_col="time")
    idx_df = idx_df.dropna(subset=[price_col, status_col]).copy()
    idx_df[price_col] = idx_df[price_col].astype(float)
    idx_df[status_col] = idx_df[status_col].astype(str)

    idx_df = regularize_frequency(idx_df, freq_min=freq_min, price_col=price_col, status_col=status_col)

    times = idx_df.index
    price = idx_df[price_col].to_numpy(dtype=float)
    statuses = idx_df[status_col].astype(str).to_list()
    labels = ordered_unique_labels(statuses)
    colors = resolve_status_colors(labels)

    segments = compute_status_segments(times, statuses, freq_min=freq_min)

    status_customdata = np.asarray(statuses, dtype=object).reshape(-1, 1)
    hovertemplate = (
        "%{x|%Y-%m-%d %H:%M} UTC<br>"
        + f"Bar: {int(freq_min)}m<br>"
        + "Status: %{customdata[0]}<br>"
        + "Price: %{y:,.2f}"
        + "<extra></extra>"
    )

    grid_color = "rgba(255,255,255,0.06)"
    range_slider = dict(visible=(shade_mode == "background"), thickness=0.08)
    range_selector = dict(
        buttons=list(
            [
                dict(count=6, label="6H", step="hour", stepmode="backward"),
                dict(count=1, label="1D", step="day", stepmode="backward"),
                dict(count=7, label="1W", step="day", stepmode="backward"),
                dict(step="all", label="All"),
            ]
        ),
        x=0.0,
        y=1.12,
        xanchor="left",
        yanchor="top",
    )

    if shade_mode == "subplot":
        from plotly.subplots import make_subplots

        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.02,
            row_heights=[1.0 - float(band_height), float(band_height)],
            specs=[[{"secondary_y": False}], [{"secondary_y": False}]],
        )

        # Regime band (subplot row 2). We use filled scatter polygons instead of vrect
        # because add_vrect(row=..., col=...) is not supported consistently across
        # plotly versions.
        band_y0, band_y1 = 0.0, 1.0
        for st in labels:
            xs: List[Optional[pd.Timestamp]] = []
            ys: List[Optional[float]] = []
            for seg in segments:
                if seg.status != st:
                    continue
                xs.extend([seg.start, seg.start, seg.end, seg.end, seg.start, None])
                ys.extend([band_y0, band_y1, band_y1, band_y0, band_y0, None])
            if xs:
                fig.add_trace(
                    go.Scatter(
                        x=xs,
                        y=ys,
                        mode="lines",
                        line=dict(width=0),
                        fill="toself",
                        fillcolor=colors.get(st, _FALLBACK_COLOR),
                        opacity=float(shade_opacity),
                        hoverinfo="skip",
                        showlegend=False,
                        name=f"Status: {st}",
                    ),
                    row=2,
                    col=1,
                )

        fig.add_trace(
            go.Scatter(
                x=times,
                y=price,
                mode="lines",
                name="Price",
                customdata=status_customdata,
                hovertemplate=hovertemplate,
                line=dict(color="#00d5ff", width=2),
            ),
            row=1,
            col=1,
        )

        for st in labels:
            color = colors.get(st, _FALLBACK_COLOR)
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    name=f"Status: {st}",
                    marker=dict(size=10, color=color),
                    showlegend=True,
                ),
                row=1,
                col=1,
            )

        fig.update_yaxes(range=[band_y0, band_y1], visible=False, fixedrange=True, row=2, col=1)
        fig.update_xaxes(showgrid=False, row=2, col=1)
        fig.update_yaxes(showgrid=True, gridcolor=grid_color, title_text="Price", row=1, col=1)

        fig.update_layout(
            title=title,
            template="plotly_dark",
            hovermode="x unified",
            height=720,
            margin=dict(l=50, r=160, t=80, b=40),
            legend=dict(orientation="v", yanchor="top", y=1.0, xanchor="left", x=1.02),
        )
    else:
        fig = go.Figure()

        # Full-background shading: build shapes list once for performance.
        shapes = []
        for seg in segments:
            color = colors.get(seg.status, _FALLBACK_COLOR)
            shapes.append(
                dict(
                    type="rect",
                    xref="x",
                    yref="paper",
                    x0=seg.start,
                    x1=seg.end,
                    y0=0,
                    y1=1,
                    fillcolor=color,
                    opacity=float(shade_opacity),
                    layer="below",
                    line=dict(width=0),
                )
            )

        fig.add_trace(
            go.Scatter(
                x=times,
                y=price,
                mode="lines",
                name="Price",
                customdata=status_customdata,
                hovertemplate=hovertemplate,
                line=dict(color="#00d5ff", width=2),
            )
        )

        for st in labels:
            color = colors.get(st, _FALLBACK_COLOR)
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    name=f"Status: {st}",
                    marker=dict(size=10, color=color),
                    showlegend=True,
                )
            )

        fig.update_layout(
            title=title,
            template="plotly_dark",
            hovermode="x unified",
            height=650,
            margin=dict(l=50, r=160, t=80, b=40),
            legend=dict(orientation="v", yanchor="top", y=1.0, xanchor="left", x=1.02),
            shapes=shapes,
        )
        fig.update_yaxes(showgrid=True, gridcolor=grid_color, title_text="Price")

    # X-axis controls: ensure they are configured once (subplots have xaxis + xaxis2).
    fig.update_layout(
        xaxis=dict(
            showgrid=True,
            gridcolor=grid_color,
            rangeslider=range_slider,
            rangeselector=range_selector,
        )
    )
    if hasattr(fig.layout, "xaxis2"):
        fig.update_layout(xaxis2=dict(showgrid=False, gridcolor=grid_color, rangeslider=dict(visible=False), rangeselector=None))

    return fig


def write_html(fig: go.Figure, out_path: str) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(out_path, include_plotlyjs="cdn", full_html=True)
