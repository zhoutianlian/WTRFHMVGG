from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

from liq_dataflow.utils.time import filter_data


BIN_COLORS = {
    0: "#cc0000",
    1: "#e06666",
    2: "#f6b26b",
    3: "#ffd966",
    4: "#b6d7a8",
    5: "#6aa84f",
    6: "#45818e",
    7: "#3d85c6",
    8: "#a64d79",
}


CASE_COLORS = {
    "None": "#38761d",
    "LUSUL": "#38761d",
    "LUSUS": "#cc0000",
    "LDSDL": "#6aa84f",
    "LDSDS": "#e06666",
    "LUSDL": "#93c47d",
    "LUSDS": "#ea9999",
    "LDSUL": "#93c47d",
    "LDSUS": "#ea9999",
}

PLOT_FONT_FAMILY = "Space Grotesk, IBM Plex Sans, Segoe UI, sans-serif"
PLOT_BG = "#0b0f14"
PLOT_TEXT = "#e6edf3"
PLOT_GRID = "rgba(255,255,255,0.08)"
FEATURE_MAX_POINTS = 2000
DOMINANCE_MAX_POINTS = 4000
FILL_ALPHA_CORR = 0.18
FILL_ALPHA_DOM = 0.18
DOM_BAND_POS = "rgba(182,215,168,0.18)"  # dominance == 1 (FSL dominant / Bull)
DOM_BAND_NEG = "rgba(234,153,153,0.18)"  # dominance == -1 (FLL dominant / Bear)

HTML_HEAD_SNIPPET = (
    '<meta name="viewport" content="width=device-width, initial-scale=1" />'
    "<style>"
    "html, body { margin: 0; padding: 0; background: #0b0f14; color: #e6edf3; "
    "font-family: 'Space Grotesk', 'IBM Plex Sans', 'Segoe UI', sans-serif; }"
    ".plotly-time-controls { display: flex; flex-wrap: wrap; gap: 6px; padding: 8px 12px; "
    "margin: 8px 12px 10px; background: rgba(11,15,20,0.7); border: 1px solid rgba(230,237,243,0.15); "
    "border-radius: 12px; justify-content: center; align-items: center; position: relative; z-index: 1000; }"
    ".plotly-time-label { font-size: 12px; font-weight: 600; letter-spacing: 0.02em; "
    "color: rgba(230,237,243,0.85); margin-right: 4px; }"
    ".plotly-time-controls button { appearance: none; border: 1px solid rgba(230,237,243,0.2); "
    "background: rgba(18,22,28,0.85); color: #e6edf3; padding: 4px 10px; font-size: 12px; "
    "border-radius: 999px; cursor: pointer; touch-action: manipulation; -webkit-tap-highlight-color: transparent; }"
    ".plotly-time-controls button:hover { border-color: rgba(230,237,243,0.45); }"
    ".plotly-time-controls button:active { transform: translateY(1px); }"
    ".plotly-time-controls button.active { border-color: rgba(230,237,243,0.6); "
    "background: rgba(35,42,52,0.9); }"
    "@media (max-width: 720px) {"
    ".plotly-time-controls { margin: 6px 8px 8px; padding: 8px 8px; }"
    ".plotly-time-controls button { padding: 6px 10px; font-size: 11px; }"
    ".modebar-container { display: none !important; }"
    "}"
    "@media (pointer: coarse) {"
    ".modebar-container { display: none !important; }"
    "}"
    "</style>"
)


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _duration_to_days(duration: int | None) -> int | None:
    if duration is None:
        return None
    if duration == 1:
        return 30
    if duration == 3:
        return 90
    if duration == 12:
        return 365
    return None


def _duration_label(duration: int | None) -> str:
    if duration is None:
        return "All Data"
    return f"Last {duration}M"


def _rangeselector_buttons() -> list[dict[str, Any]]:
    return [
        {"count": 24, "label": "1D", "step": "hour", "stepmode": "backward"},
        {"count": 7, "label": "1W", "step": "day", "stepmode": "backward"},
        {"count": 1, "label": "1M", "step": "month", "stepmode": "backward"},
        {"count": 3, "label": "3M", "step": "month", "stepmode": "backward"},
        {"count": 6, "label": "6M", "step": "month", "stepmode": "backward"},
        {"step": "year", "stepmode": "todate", "label": "YTD"},
        {"count": 1, "label": "1Y", "step": "year", "stepmode": "backward"},
        {"count": 2, "label": "2Y", "step": "year", "stepmode": "backward"},
        {"step": "all", "label": "ALL"},
    ]


def _prepare_df(df: pd.DataFrame, n_days: int | None) -> pd.DataFrame:
    df = filter_data(df, n_days=n_days, start_date=None, end_date=None)
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values("time").reset_index(drop=True)
    return df


def _resample_df(df: pd.DataFrame, *, freq: str, event_cols: tuple[str, ...] = ()) -> pd.DataFrame:
    if df.empty:
        return df
    dfp = df.copy()
    dfp["time"] = pd.to_datetime(dfp["time"])
    dfp = dfp.sort_values("time")
    dfp = dfp.set_index("time")
    dfp = dfp.resample(freq).last()
    event_cols_set = set(event_cols).intersection(dfp.columns)
    non_event_cols = [c for c in dfp.columns if c not in event_cols_set]
    if non_event_cols:
        dfp[non_event_cols] = dfp[non_event_cols].ffill()
    for col in event_cols_set:
        dfp[col] = dfp[col].fillna(0)
    if "price" in dfp.columns:
        dfp = dfp.dropna(subset=["price"])
    return dfp.reset_index()


def _downsample_df(
    df: pd.DataFrame,
    *,
    max_points: int,
    keep_cols: tuple[str, ...] = (),
    change_cols: tuple[str, ...] = (),
) -> pd.DataFrame:
    if max_points <= 0 or len(df) <= max_points:
        return df

    must_keep = pd.Series(False, index=df.index)
    must_keep.iloc[0] = True
    must_keep.iloc[-1] = True
    for col in keep_cols:
        if col in df:
            values = pd.to_numeric(df[col], errors="coerce").fillna(0)
            must_keep |= values.ne(0)

    optional_keep = pd.Series(False, index=df.index)
    for col in change_cols:
        if col in df:
            prev = df[col].shift()
            changed = df[col].ne(prev)
            changed &= ~(df[col].isna() & prev.isna())
            optional_keep |= changed.fillna(False)

    must_idx = df.index[must_keep]
    if len(must_idx) >= max_points:
        step = max(1, (len(must_idx) + max_points - 1) // max_points)
        return df.loc[must_idx[::step]].reset_index(drop=True)

    remaining_slots = max_points - len(must_idx)
    candidate_idx = df.index[optional_keep & ~must_keep]
    if remaining_slots > 0 and len(candidate_idx) > remaining_slots:
        step = max(1, (len(candidate_idx) + remaining_slots - 1) // remaining_slots)
        candidate_idx = candidate_idx[::step]

    keep_idx = must_idx.union(candidate_idx)
    if len(keep_idx) >= max_points:
        return df.loc[keep_idx[:max_points]].reset_index(drop=True)

    remaining_mask = ~df.index.isin(keep_idx)
    remaining_idx = df.index[remaining_mask]
    target = max_points - len(keep_idx)
    if target > 0 and len(remaining_idx) > 0:
        step = max(1, (len(remaining_idx) + target - 1) // target)
        keep_idx = keep_idx.union(remaining_idx[::step])

    return df.loc[keep_idx].sort_index().reset_index(drop=True)


def _inject_html_head(html: str) -> str:
    marker = "<head>"
    if marker not in html:
        return html
    return html.replace(marker, f"{marker}{HTML_HEAD_SNIPPET}", 1)


def _swap_plotly_cdn_bundle(html: str, *, bundle: str = "plotly-cartesian") -> str:
    match = re.search(r'https://cdn\.plot\.ly/plotly-([0-9.]+)\.min\.js', html)
    if not match:
        return html
    version = match.group(1)
    return re.sub(
        r'https://cdn\.plot\.ly/plotly-[0-9.]+\.min\.js',
        f"https://cdn.plot.ly/{bundle}-{version}.min.js",
        html,
        count=1,
    )


def _write_h5(output_path: Path, html: str) -> None:
    if output_path.suffix.lower() != ".html":
        return
    h5_path = output_path.with_suffix(".h5")
    h5_path.write_text(html, encoding="utf-8")


def _extract_plot_id(html: str) -> str | None:
    match = re.search(r'<div id="([^"]+)" class="plotly-graph-div"', html)
    return match.group(1) if match else None


def _inject_time_controls(html: str, plot_id: str) -> str:
    buttons = ["1D", "1W", "1M", "3M", "6M", "YTD", "1Y", "2Y", "ALL"]
    controls = ''.join(
        f'<button type="button" data-range="{label}">{label}</button>' for label in buttons
    )
    controls_html = (
        f'<div class="plotly-time-controls" data-plot-id="{plot_id}">'
        f'<span class="plotly-time-label">Range</span>'
        f"{controls}"
        f"</div>"
    )
    marker = f'<div id="{plot_id}" class="plotly-graph-div"'
    if marker not in html:
        return html
    return html.replace(marker, f"{controls_html}{marker}", 1)


def _inject_time_controls_script(html: str, plot_id: str) -> str:
    script = f"""
<script type="text/javascript">
(function() {{
  function init() {{
    var plotId = "{plot_id}";
    var gd = document.getElementById(plotId);
    var controls = document.querySelector('.plotly-time-controls[data-plot-id="' + plotId + '"]');
    if (!gd || !controls) return;
    var buttons = controls.querySelectorAll('button[data-range]');
    var initialized = false;
    var afterplotHooked = false;
    var pendingRangeKey = null;
    var rangeTimer = null;
    var lastActivateAt = 0;
    var attempts = 0;
    function isPlotReady() {{
      return !!(window.Plotly && gd && gd.data && gd.data.length && gd.layout);
    }}
    function shiftDate(end, opts) {{
      var d = new Date(end.getTime());
      if (opts.years) d.setFullYear(d.getFullYear() - opts.years);
      if (opts.months) d.setMonth(d.getMonth() - opts.months);
      if (opts.days) d.setDate(d.getDate() - opts.days);
      return d;
    }}
    function pad2(n) {{
      return n < 10 ? ('0' + n) : String(n);
    }}
    function toPlotlyLocal(d) {{
      return d.getFullYear() + '-' + pad2(d.getMonth() + 1) + '-' + pad2(d.getDate()) + 'T' +
        pad2(d.getHours()) + ':' + pad2(d.getMinutes()) + ':' + pad2(d.getSeconds());
    }}
    function getTrace0X() {{
      var t0 = gd && gd.data && gd.data[0] ? gd.data[0] : null;
      if (!t0) return null;
      if (t0.x && t0.x.length) {{
        return {{kind: 'array', x: t0.x}};
      }}
      if (t0.x0 !== undefined && t0.dx !== undefined && t0.y && t0.y.length) {{
        return {{kind: 'lin', x0: t0.x0, dx: Number(t0.dx), n: t0.y.length}};
      }}
      return null;
    }}
    function getFullRangeStrings() {{
      var t = getTrace0X();
      if (!t) return null;
      if (t.kind === 'array') {{
        return [t.x[0], t.x[t.x.length - 1]];
      }}
      var start = new Date(t.x0);
      if (!isFinite(start.getTime())) return null;
      var end = new Date(start.getTime() + t.dx * Math.max(0, t.n - 1));
      return [toPlotlyLocal(start), toPlotlyLocal(end)];
    }}
    function getFullRange() {{
      var full = getFullRangeStrings();
      if (!full) return null;
      return [new Date(full[0]), new Date(full[1])];
    }}
    function getEndDate() {{
      var layout = gd.layout || {{}};
      var axis = layout.xaxis2 || layout.xaxis || {{}};
      if (axis.range && axis.range.length === 2) {{
        return new Date(axis.range[1]);
      }}
      var full = getFullRange();
      return full ? full[1] : null;
    }}
    function setActive(activeBtn) {{
      buttons.forEach(function(btn) {{
        btn.classList.toggle('active', btn === activeBtn);
      }});
    }}
    function relayoutRange(startStr, endStr) {{
      if (!window.Plotly || !gd || !gd.layout) return;
      var update = {{}};
      if (gd.layout.xaxis) update['xaxis.range'] = [startStr, endStr];
      if (gd.layout.xaxis2) update['xaxis2.range'] = [startStr, endStr];
      Plotly.relayout(gd, update);
    }}
    function setRange(key) {{
      if (!isPlotReady()) return;
      var fullStr = getFullRangeStrings();
      var full = getFullRange();
      var end = getEndDate();
      if (!end || !fullStr || !full) return;
      if (key === "ALL") {{
        relayoutRange(fullStr[0], fullStr[1]);
        return;
      }}
      var start = end;
      if (key === "1D") start = shiftDate(end, {{days: 1}});
      if (key === "1W") start = shiftDate(end, {{days: 7}});
      if (key === "1M") start = shiftDate(end, {{months: 1}});
      if (key === "3M") start = shiftDate(end, {{months: 3}});
      if (key === "6M") start = shiftDate(end, {{months: 6}});
      if (key === "YTD") start = new Date(end.getFullYear(), 0, 1);
      if (key === "1Y") start = shiftDate(end, {{years: 1}});
      if (key === "2Y") start = shiftDate(end, {{years: 2}});
      relayoutRange(toPlotlyLocal(start), toPlotlyLocal(end));
    }}
    function isMobileLike() {{
      var minDim = Math.min(window.innerWidth, window.innerHeight);
      var coarse = window.matchMedia && window.matchMedia('(pointer: coarse)').matches;
      return minDim <= 768 || (coarse && minDim <= 1024);
    }}
    function isLandscape() {{
      if (window.matchMedia && window.matchMedia('(orientation: landscape)').matches) return true;
      return window.innerWidth > window.innerHeight;
    }}
    function applyMobileFit() {{
      if (!isMobileLike()) return;
      var landscape = isLandscape();
      var factor = landscape ? 0.92 : 0.78;
      var target = Math.floor(window.innerHeight * factor);
      target = Math.max(320, target);
      target = Math.min(target, Math.max(280, window.innerHeight - 24));
      if (!window.Plotly || !gd) return;
      Plotly.relayout(gd, {{
        showlegend: false,
        hovermode: 'closest',
        dragmode: 'pan',
        height: target,
        'margin.l': 50,
        'margin.r': 20,
        'margin.t': landscape ? 95 : 115,
        'margin.b': landscape ? 45 : 55,
        'xaxis.rangeslider.visible': false,
        'xaxis2.rangeslider.visible': false,
        'font.size': 11,
        'title.font.size': 16,
        'legend.font.size': 9,
        'legend.itemwidth': 70,
        'legend.y': 1.02
      }});
      Plotly.Plots.resize(gd);
    }}
    function requestRange(key) {{
      pendingRangeKey = key;
      if (isPlotReady()) {{
        var k = pendingRangeKey;
        pendingRangeKey = null;
        setRange(k);
        return;
      }}
      if (rangeTimer) return;
      rangeTimer = setTimeout(function tick() {{
        rangeTimer = null;
        if (!pendingRangeKey) return;
        if (!isPlotReady()) {{
          rangeTimer = setTimeout(tick, 250);
          return;
        }}
        var kk = pendingRangeKey;
        pendingRangeKey = null;
        setRange(kk);
      }}, 250);
    }}
    function bindButtons() {{
      function activate(btn, e) {{
        var now = Date.now();
        if (now - lastActivateAt < 250) {{
          if (e && e.preventDefault) e.preventDefault();
          return;
        }}
        lastActivateAt = now;
        if (e) {{
          if (e.preventDefault) e.preventDefault();
          if (e.stopImmediatePropagation) e.stopImmediatePropagation();
          if (e.stopPropagation) e.stopPropagation();
        }}
        setActive(btn);
        requestRange(btn.getAttribute('data-range'));
      }}
      controls.addEventListener('touchstart', function(e) {{
        if (e && e.stopPropagation) e.stopPropagation();
      }}, {{passive: true}});
      buttons.forEach(function(btn) {{
        btn.addEventListener('click', function(e) {{ activate(btn, e); }});
        btn.addEventListener('touchend', function(e) {{ activate(btn, e); }}, {{passive: false}});
        if (window.PointerEvent) {{
          btn.addEventListener('pointerup', function(e) {{ activate(btn, e); }});
        }}
      }});
    }}
    function setup() {{
      if (initialized) return;
      initialized = true;
      bindButtons();
      var defaultBtn = controls.querySelector('button[data-range=\"ALL\"]');
      if (defaultBtn) setActive(defaultBtn);
      applyMobileFit();
      window.addEventListener('resize', function() {{
        if (isPlotReady()) applyMobileFit();
      }});
      window.addEventListener('orientationchange', function() {{
        setTimeout(function() {{
          if (isPlotReady()) applyMobileFit();
        }}, 350);
      }});
      if (window.visualViewport && window.visualViewport.addEventListener) {{
        window.visualViewport.addEventListener('resize', function() {{
          if (isPlotReady()) applyMobileFit();
        }});
      }}
    }}
    function trySetup() {{
      if (!afterplotHooked && gd && gd.on) {{
        afterplotHooked = true;
        gd.on('plotly_afterplot', function() {{ if (initialized) applyMobileFit(); else setup(); }});
      }}
      if (!window.Plotly) {{
        if (attempts < 40) {{
          attempts += 1;
          setTimeout(trySetup, 250);
        }}
        return;
      }}
      if (!initialized) setup();
      if (isPlotReady()) applyMobileFit();
    }}
    trySetup();
  }}
  if (document.readyState === "loading") {{
    document.addEventListener("DOMContentLoaded", init);
  }} else {{
    init();
  }}
}})();
</script>
"""
    return html.replace("</body>", f"{script}</body>", 1)


def _write_html(fig: go.Figure, output_path: Path, *, title: str, time_controls: bool = False) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.update_layout(title_text=title)
    html = pio.to_html(
        fig,
        full_html=True,
        include_plotlyjs="cdn",
        config={
            "responsive": True,
            "scrollZoom": True,
            "displaylogo": False,
            "displayModeBar": False,
        },
    )
    html = _inject_html_head(html)
    html = _swap_plotly_cdn_bundle(html, bundle="plotly-cartesian")
    if time_controls:
        plot_id = _extract_plot_id(html)
        if plot_id:
            html = _inject_time_controls(html, plot_id)
            html = _inject_time_controls_script(html, plot_id)
    output_path.write_text(html, encoding="utf-8")


def _maybe_write_latest(output_path: Path) -> None:
    if "-latest" in output_path.stem:
        return
    stem_parts = output_path.stem.split("-")
    if len(stem_parts) < 5:
        return
    latest_stem = "-".join(stem_parts[:-4] + ["latest"])
    latest_path = output_path.with_name(f"{latest_stem}{output_path.suffix}")
    html = output_path.read_text(encoding="utf-8")
    latest_path.write_text(html, encoding="utf-8")


def _apply_trf_layout(fig: go.Figure, *, height: int = 980) -> None:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        hovermode="x unified",
        dragmode="zoom",
        margin={"l": 70, "r": 40, "t": 170, "b": 70},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.18,
            "xanchor": "left",
            "x": 0,
            "bgcolor": "rgba(11,15,20,0.75)",
            "bordercolor": "rgba(230,237,243,0.15)",
            "borderwidth": 1,
            "font": {"size": 11},
        },
        paper_bgcolor=PLOT_BG,
        plot_bgcolor=PLOT_BG,
        font={"family": PLOT_FONT_FAMILY, "size": 12, "color": PLOT_TEXT},
        hoverlabel={
            "bgcolor": "rgba(18,22,28,0.92)",
            "bordercolor": "rgba(230,237,243,0.2)",
            "font": {"color": PLOT_TEXT},
        },
        title={"x": 0.01, "xanchor": "left", "y": 0.98, "yanchor": "top", "font": {"size": 20}},
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor=PLOT_GRID,
        zerolinecolor="rgba(255,255,255,0.2)",
        showline=True,
        linecolor="rgba(255,255,255,0.15)",
        ticks="outside",
        tickcolor="rgba(255,255,255,0.25)",
        ticklen=4,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=PLOT_GRID,
        zerolinecolor="rgba(255,255,255,0.2)",
        showline=True,
        linecolor="rgba(255,255,255,0.15)",
        ticks="outside",
        tickcolor="rgba(255,255,255,0.25)",
        ticklen=4,
    )
    fig.update_annotations(font={"size": 14, "color": PLOT_TEXT}, yshift=6)


def _subplot_axis_refs(
    fig: go.Figure,
    row: int,
    col: int,
    *,
    secondary_y: bool = False,
) -> tuple[str, str]:
    grid = getattr(fig, "_grid_ref", None)
    if not grid:
        return ("x", "y")
    cell = grid[row - 1][col - 1]
    ref = cell[1] if secondary_y else cell[0]
    return ref.trace_kwargs["xaxis"], ref.trace_kwargs["yaxis"]


def _dominance_segments(
    time: pd.Series,
    price: pd.Series,
    dominance: pd.Series,
) -> list[tuple[int, list[Any], list[float]]]:
    segments: list[tuple[int, list[Any], list[float]]] = []
    current_dom: int | None = None
    seg_x: list[Any] = []
    seg_y: list[float] = []
    for t, p, dom in zip(time, price, dominance):
        if pd.isna(dom) or pd.isna(p) or dom == 0:
            if current_dom is not None and seg_x:
                segments.append((current_dom, seg_x, seg_y))
            current_dom = None
            seg_x = []
            seg_y = []
            continue
        dom_val = 1 if dom > 0 else -1
        if current_dom is None:
            current_dom = dom_val
            seg_x = [t]
            seg_y = [float(p)]
            continue
        if dom_val != current_dom:
            if seg_x:
                segments.append((current_dom, seg_x, seg_y))
            current_dom = dom_val
            seg_x = [t]
            seg_y = [float(p)]
            continue
        seg_x.append(t)
        seg_y.append(float(p))
    if current_dom is not None and seg_x:
        segments.append((current_dom, seg_x, seg_y))
    return segments


def _add_dominance_fill(
    fig: go.Figure,
    *,
    time: pd.Series,
    price: pd.Series,
    dominance: pd.Series,
    row: int,
    col: int,
) -> None:
    segments = _dominance_segments(time, price, dominance)
    step = pd.Timedelta(hours=1)
    time_diff = pd.to_datetime(time).diff().dropna()
    time_diff = time_diff[time_diff > pd.Timedelta(0)]
    if not time_diff.empty:
        step = time_diff.min()
    price_num = pd.to_numeric(price, errors="coerce")
    price_min = price_num.min()
    price_max = price_num.max()
    if pd.isna(price_min) or pd.isna(price_max):
        return
    y0 = float(price_min) * 0.95
    y1 = float(price_max) * 1.05

    pos_x: list[Any] = []
    pos_y: list[float | None] = []
    neg_x: list[Any] = []
    neg_y: list[float | None] = []
    for dom_val, seg_x, _seg_y in segments:
        if not seg_x:
            continue
        x0 = seg_x[0]
        x1 = seg_x[-1] + step
        poly_x = [x0, x1, x1, x0, x0, None]
        poly_y: list[float | None] = [y0, y0, y1, y1, y0, None]
        if dom_val == 1:
            pos_x.extend(poly_x)
            pos_y.extend(poly_y)
        else:
            neg_x.extend(poly_x)
            neg_y.extend(poly_y)

    if pos_x:
        fig.add_trace(
            go.Scatter(
                x=pos_x,
                y=pos_y,
                mode="lines",
                line={"width": 0},
                fill="toself",
                fillcolor=f"rgba(182,215,168,{FILL_ALPHA_DOM})",
                hoverinfo="skip",
                showlegend=False,
            ),
            row=row,
            col=col,
            secondary_y=False,
        )
    if neg_x:
        fig.add_trace(
            go.Scatter(
                x=neg_x,
                y=neg_y,
                mode="lines",
                line={"width": 0},
                fill="toself",
                fillcolor=f"rgba(234,153,153,{FILL_ALPHA_DOM})",
                hoverinfo="skip",
                showlegend=False,
            ),
            row=row,
            col=col,
            secondary_y=False,
        )


def _add_event_lines(
    fig: go.Figure,
    *,
    time: pd.Series,
    mask: pd.Series,
    y_range: list[float] | None,
    color: str,
    dash: str | None,
    row: int,
    col: int,
) -> None:
    if y_range is None or mask is None:
        return
    event_times = time[mask]
    if event_times.empty:
        return
    y0, y1 = y_range
    x_vals: list[Any] = []
    y_vals: list[float | None] = []
    for t in event_times:
        x_vals.extend([t, t, None])
        y_vals.extend([y0, y1, None])
    line = {"color": color, "width": 1}
    if dash:
        line["dash"] = dash
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=y_vals,
            mode="lines",
            line=line,
            hoverinfo="skip",
            showlegend=False,
        ),
        row=row,
        col=col,
        secondary_y=False,
    )


def write_trf_dominance_dashboard(
    df: pd.DataFrame,
    output_path: Path,
    *,
    duration: int | None = None,
    freq: str | None = None,
    max_points: int | None = DOMINANCE_MAX_POINTS,
) -> None:
    n_days = _duration_to_days(duration)
    dfp = _prepare_df(df, n_days=n_days)
    if freq:
        dfp = _resample_df(dfp, freq=freq)
    if max_points is not None:
        dfp = _downsample_df(
            dfp,
            max_points=max_points,
            change_cols=("bin_index", "dominance"),
        )
    current_time = pd.to_datetime(dfp.iloc[-1]["time"])

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        specs=[[{"secondary_y": True}], [{"secondary_y": True}]],
        subplot_titles=(
            "BTC Price & Risk Priority Number (Bins) With Dominance",
            "BTC Price & FLL/FSL Diff (Dominance Fill)",
        ),
    )

    time = dfp["time"]
    price = pd.to_numeric(dfp["price"], errors="coerce")
    x_full: dict[str, Any] = {"x": time}
    if len(time) >= 2:
        t0 = pd.to_datetime(time.iloc[0])
        t1 = pd.to_datetime(time.iloc[1])
        dx_ms = int((t1 - t0).total_seconds() * 1000)
        if dx_ms > 0:
            x_full = {"x0": t0, "dx": dx_ms}

    rpn = dfp.get("risk_priority_number")
    bin_index = dfp.get("bin_index")
    dominance = pd.to_numeric(dfp.get("dominance"), errors="coerce")
    diff_ls = dfp.get("diff_ls_cwt_kf")

    if dominance is not None:
        _add_dominance_fill(fig, time=time, price=price, dominance=dominance, row=1, col=1)
        _add_dominance_fill(fig, time=time, price=price, dominance=dominance, row=2, col=1)
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                name="FSL Dominant",
                marker={"size": 10, "color": DOM_BAND_POS},
            ),
            row=1,
            col=1,
            secondary_y=False,
        )
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                name="FLL Dominant",
                marker={"size": 10, "color": DOM_BAND_NEG},
            ),
            row=1,
            col=1,
            secondary_y=False,
        )

    fig.add_trace(
        go.Scatter(**x_full, y=price, mode="lines", name="Price", line={"color": "#f1c232", "width": 1.5}),
        row=1,
        col=1,
        secondary_y=False,
    )

    if rpn is not None and bin_index is not None:
        bidx = pd.to_numeric(bin_index, errors="coerce")
        marker_colors = bidx.map(BIN_COLORS).fillna("grey")
        fig.add_trace(
            go.Scatter(
                **x_full,
                y=rpn,
                mode="markers",
                name="RPN (binned)",
                marker={"color": marker_colors, "size": 4, "opacity": 0.85},
                showlegend=False,
            ),
            row=1,
            col=1,
            secondary_y=True,
        )
        for k, color in BIN_COLORS.items():
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    name=f"bin{k}",
                    marker={"color": color, "size": 6, "opacity": 0.9},
                ),
                row=1,
                col=1,
                secondary_y=True,
            )
        if (~bidx.isin(list(BIN_COLORS.keys()))).any():
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="markers",
                    name="Others",
                    marker={"color": "grey", "size": 6, "opacity": 0.9},
                ),
                row=1,
                col=1,
                secondary_y=True,
            )

    fig.update_yaxes(title_text="Price", row=1, col=1, secondary_y=False)
    fig.update_yaxes(title_text="Risk Priority Number", row=1, col=1, secondary_y=True)

    fig.add_trace(
        go.Scatter(
            **x_full,
            y=price,
            mode="lines",
            name="Price",
            line={"color": "#f1c232", "width": 1.0},
            opacity=0.6,
            showlegend=False,
        ),
        row=2,
        col=1,
        secondary_y=False,
    )

    if diff_ls is not None:
        diff_ls = pd.to_numeric(diff_ls, errors="coerce")
        diff_colors = diff_ls.apply(lambda v: "#f44336" if v >= 0 else "#8fce00")
        fig.add_trace(
            go.Scatter(
                **x_full,
                y=diff_ls,
                mode="markers",
                name="diff_ls_cwt_kf",
                marker={"color": diff_colors, "size": 3, "opacity": 0.6},
                showlegend=False,
            ),
            row=2,
            col=1,
            secondary_y=True,
        )

    fig.update_yaxes(title_text="Price", row=2, col=1, secondary_y=False)
    fig.update_yaxes(title_text="diff_ls_cwt_kf", row=2, col=1, secondary_y=True)

    _apply_trf_layout(fig, height=980)
    fig.update_xaxes(
        rangeslider={
            "visible": True,
            "thickness": 0.08,
            "bgcolor": "rgba(18,22,28,0.8)",
            "bordercolor": "rgba(255,255,255,0.2)",
            "borderwidth": 1,
        },
        row=2,
        col=1,
    )

    duration_label = _duration_label(duration)
    title = f"TRF Dominance Dashboard ({duration_label}) - {current_time.strftime('%Y-%m-%d %H:%M')}"
    _write_html(fig, output_path, title=title, time_controls=True)
    _maybe_write_latest(output_path)


def write_trf_features_dashboard(
    df: pd.DataFrame,
    output_path: Path,
    *,
    duration: int | None = None,
    freq: str | None = None,
    max_points: int | None = FEATURE_MAX_POINTS,
) -> None:
    n_days = _duration_to_days(duration)
    dfp = _prepare_df(df, n_days=n_days)
    if freq:
        dfp = _resample_df(
            dfp,
            freq=freq,
            event_cols=("hit_ceiling_bottom", "reverse_ceiling_bottom", "is_rpn_extreme"),
        )
    if max_points is not None:
        dfp = _downsample_df(
            dfp,
            max_points=max_points,
            keep_cols=("hit_ceiling_bottom", "reverse_ceiling_bottom"),
            change_cols=("corr_case", "dominance"),
        )
    current_time = pd.to_datetime(dfp.iloc[-1]["time"])

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        specs=[[{"secondary_y": True}], [{"secondary_y": True}]],
        subplot_titles=(
            "BTC Price & FLL/FSL (Corr Fill)",
            "BTC Price & Diff (Thresholds + CB/RCB Markers)",
        ),
    )

    time = dfp["time"]
    price = dfp["price"]
    x_full: dict[str, Any] = {"x": time}
    if len(time) >= 2:
        t0 = pd.to_datetime(time.iloc[0])
        t1 = pd.to_datetime(time.iloc[1])
        dx_ms = int((t1 - t0).total_seconds() * 1000)
        if dx_ms > 0:
            x_full = {"x0": t0, "dx": dx_ms}

    fll = pd.to_numeric(dfp.get("fll_cwt_kf"), errors="coerce")
    fsl = pd.to_numeric(dfp.get("fsl_cwt_kf"), errors="coerce")
    fll_thr = pd.to_numeric(dfp.get("fll_rolling_high"), errors="coerce")
    fsl_thr = pd.to_numeric(dfp.get("fsl_rolling_high"), errors="coerce")
    corr_case = dfp.get("corr_case")

    dominance = dfp.get("dominance")
    diff_ls = pd.to_numeric(dfp.get("diff_ls_cwt_kf"), errors="coerce")
    thr_pos = pd.to_numeric(dfp.get("thr_diff_pos"), errors="coerce")
    thr_neg = pd.to_numeric(dfp.get("thr_diff_neg"), errors="coerce")
    hit_cb = pd.to_numeric(dfp.get("hit_ceiling_bottom"), errors="coerce")
    rev_cb = pd.to_numeric(dfp.get("reverse_ceiling_bottom"), errors="coerce")

    fig.add_trace(
        go.Scatter(**x_full, y=price, mode="lines", name="Price", line={"color": "#f1c232", "width": 1.0}),
        row=1,
        col=1,
        secondary_y=False,
    )

    if corr_case is not None and fll is not None and fsl is not None:
        fll_valid = fll.notna()
        fsl_valid = fsl.notna()
        for case, color in CASE_COLORS.items():
            mask = (corr_case == case) & fll_valid & fsl_valid
            if not mask.any():
                continue
            x_fill: list[Any] = []
            y_fill: list[float | None] = []
            in_run = False
            run_start = 0
            mask_vals = mask.to_numpy()
            for i, is_on in enumerate(mask_vals):
                if is_on and not in_run:
                    in_run = True
                    run_start = i
                elif not is_on and in_run:
                    seg_x = time.iloc[run_start:i]
                    if len(seg_x) >= 2:
                        x_forward = seg_x.tolist()
                        x_fill.extend(x_forward + x_forward[::-1] + [None])
                        y_forward = fll.iloc[run_start:i].tolist()
                        y_fill.extend(y_forward + fsl.iloc[run_start:i].tolist()[::-1] + [None])
                    in_run = False
            if in_run:
                seg_x = time.iloc[run_start:]
                if len(seg_x) >= 2:
                    x_forward = seg_x.tolist()
                    x_fill.extend(x_forward + x_forward[::-1] + [None])
                    y_forward = fll.iloc[run_start:].tolist()
                    y_fill.extend(y_forward + fsl.iloc[run_start:].tolist()[::-1] + [None])

            if x_fill:
                fig.add_trace(
                    go.Scatter(
                        x=x_fill,
                        y=y_fill,
                        mode="lines",
                        line={"width": 0},
                        fill="toself",
                        fillcolor=_hex_to_rgba(color, FILL_ALPHA_CORR),
                        hoverinfo="skip",
                        showlegend=False,
                        connectgaps=False,
                    ),
                    row=1,
                    col=1,
                    secondary_y=True,
                )

    if fll is not None:
        fig.add_trace(
            go.Scatter(**x_full, y=fll, mode="lines", name="FLL", line={"color": "#8fce00", "width": 1.2}),
            row=1,
            col=1,
            secondary_y=True,
        )
    if fsl is not None:
        fig.add_trace(
            go.Scatter(**x_full, y=fsl, mode="lines", name="FSL", line={"color": "#f44336", "width": 1.2}),
            row=1,
            col=1,
            secondary_y=True,
        )
    if fll_thr is not None:
        fig.add_trace(
            go.Scatter(
                **x_full,
                y=fll_thr,
                mode="lines",
                name="FLL High",
                line={"color": "#8fce00", "width": 1.0, "dash": "dot"},
                opacity=0.7,
            ),
            row=1,
            col=1,
            secondary_y=True,
        )
    if fsl_thr is not None:
        fig.add_trace(
            go.Scatter(
                **x_full,
                y=fsl_thr,
                mode="lines",
                name="FSL High",
                line={"color": "#f44336", "width": 1.0, "dash": "dot"},
                opacity=0.7,
            ),
            row=1,
            col=1,
            secondary_y=True,
        )
    if fsl is not None:
        fsl_median = fsl.rolling(window=365 * 24, min_periods=1).quantile(0.5)
        fsl_low = fsl.rolling(window=365 * 24, min_periods=1).quantile(0.25)
        fig.add_trace(
            go.Scatter(
                **x_full,
                y=fsl_median,
                mode="lines",
                name="FSL Median",
                line={"color": "#ea9999", "width": 1.0},
                opacity=0.7,
            ),
            row=1,
            col=1,
            secondary_y=True,
        )
        fig.add_trace(
            go.Scatter(
                **x_full,
                y=fsl_low,
                mode="lines",
                name="FSL Low",
                line={"color": "#f4cccc", "width": 1.0},
                opacity=0.7,
            ),
            row=1,
            col=1,
            secondary_y=True,
        )

    price_min = price.min()
    price_max = price.max()
    price_range = None
    if pd.notna(price_min) and pd.notna(price_max):
        price_range = [price_min * 0.95, price_max * 1.05]

    fig.update_yaxes(title_text="Price", row=1, col=1, secondary_y=False, range=price_range)
    fig.update_yaxes(title_text="FLL/FSL", row=1, col=1, secondary_y=True)

    if dominance is not None:
        _add_dominance_fill(fig, time=time, price=price, dominance=dominance, row=2, col=1)
    fig.add_trace(
        go.Scatter(
            **x_full,
            y=price,
            mode="lines",
            name="Price",
            line={"color": "#f1c232", "width": 1.0},
            opacity=0.6,
            showlegend=False,
        ),
        row=2,
        col=1,
        secondary_y=False,
    )

    if hit_cb is not None:
        _add_event_lines(
            fig,
            time=time,
            mask=hit_cb == 1,
            y_range=price_range,
            color="rgba(56,118,29,0.35)",
            dash=None,
            row=2,
            col=1,
        )
        _add_event_lines(
            fig,
            time=time,
            mask=hit_cb == -1,
            y_range=price_range,
            color="rgba(204,0,0,0.35)",
            dash=None,
            row=2,
            col=1,
        )
    if rev_cb is not None:
        _add_event_lines(
            fig,
            time=time,
            mask=rev_cb == 1,
            y_range=price_range,
            color="rgba(204,0,0,0.45)",
            dash="dash",
            row=2,
            col=1,
        )
        _add_event_lines(
            fig,
            time=time,
            mask=rev_cb == -1,
            y_range=price_range,
            color="rgba(56,118,29,0.45)",
            dash="dash",
            row=2,
            col=1,
        )

    if diff_ls is not None:
        pos_mask = diff_ls >= 0
        neg_mask = diff_ls < 0
        if pos_mask.any():
            fig.add_trace(
                go.Scatter(
                    x=time[pos_mask],
                    y=diff_ls[pos_mask],
                    mode="markers",
                    name="FLL Dom",
                    marker={"color": "#f44336", "size": 3, "opacity": 0.6},
                ),
                row=2,
                col=1,
                secondary_y=True,
            )
        if neg_mask.any():
            fig.add_trace(
                go.Scatter(
                    x=time[neg_mask],
                    y=diff_ls[neg_mask],
                    mode="markers",
                    name="FSL Dom",
                    marker={"color": "#8fce00", "size": 3, "opacity": 0.6},
                ),
                row=2,
                col=1,
                secondary_y=True,
            )
    if thr_pos is not None:
        fig.add_trace(
            go.Scatter(
                **x_full,
                y=thr_pos,
                mode="lines",
                name="Thr +",
                line={"color": "#f44336", "width": 1.0},
                opacity=0.7,
            ),
            row=2,
            col=1,
            secondary_y=True,
        )
    if thr_neg is not None:
        fig.add_trace(
            go.Scatter(
                **x_full,
                y=thr_neg,
                mode="lines",
                name="Thr -",
                line={"color": "#8fce00", "width": 1.0},
                opacity=0.7,
            ),
            row=2,
            col=1,
            secondary_y=True,
        )

    fig.update_yaxes(title_text="Price", row=2, col=1, secondary_y=False, range=price_range)
    fig.update_yaxes(title_text="diff_ls_cwt_kf", row=2, col=1, secondary_y=True)

    _apply_trf_layout(fig, height=980)
    fig.update_layout(
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.08,
            "xanchor": "left",
            "x": 0,
            "font": {"size": 10},
            "itemsizing": "constant",
            "itemwidth": 90,
        },
        margin={"l": 70, "r": 40, "t": 150, "b": 70},
    )
    fig.update_xaxes(
        rangeslider={
            "visible": True,
            "thickness": 0.08,
            "bgcolor": "rgba(18,22,28,0.8)",
            "bordercolor": "rgba(255,255,255,0.2)",
            "borderwidth": 1,
        },
        row=2,
        col=1,
    )

    duration_label = _duration_label(duration)
    title = f"TRF Features Dashboard ({duration_label}) - {current_time.strftime('%Y-%m-%d %H:%M')}"
    _write_html(fig, output_path, title=title, time_controls=True)
    _maybe_write_latest(output_path)
