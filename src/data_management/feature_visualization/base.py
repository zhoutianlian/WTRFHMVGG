from __future__ import annotations

import os
os.environ.setdefault('NPY_DISABLE_MAC_OSX_ACCELERATE', '1')
os.environ.setdefault('NPY_DISABLE_MACOS_ACCELERATE', '1')
from typing import Dict, List, Optional, Tuple
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class VizTheme:
    """Centralized dark theme and colors for finance-grade charts."""
    colors: Dict[str, str] = {
        'primary': '#00d4ff',      # Bright cyan
        'secondary': '#ffd700',    # Gold
        'success': '#00ff88',      # Bright green
        'warning': '#ff6b35',      # Orange
        'danger': '#ff3366',       # Red
        'background': '#0a0a0a',   # Deep black
        'surface': '#1a1a1a',      # Dark gray
        'text': '#ffffff',         # White
        'text_secondary': '#b0b0b0', # Light gray
        'grid': '#333333',         # Grid lines
        'accent': '#7c4dff'        # Purple accent
    }

    @staticmethod
    def hex_to_rgb(hex_color: str) -> str:
        c = hex_color.lstrip('#')
        return f"{int(c[0:2], 16)}, {int(c[2:4], 16)}, {int(c[4:6], 16)}"


def apply_dark_layout(fig: go.Figure, title: str, n_rows: int, theme: VizTheme = VizTheme()) -> go.Figure:
    """Apply dark layout with unified hover, legend, and responsive sizing."""
    dynamic_height = 180 + n_rows * 200  # base + per-subplot height
    fig.update_layout(
        title=dict(text=f"<b>{title}</b>", x=0.5, font=dict(size=22, color=VizTheme.colors['text'])),
        font=dict(family="-apple-system, Segoe UI, Roboto, Arial", color=VizTheme.colors['text']),
        paper_bgcolor=VizTheme.colors['background'],
        plot_bgcolor=VizTheme.colors['surface'],
        height=dynamic_height,
        autosize=True,
        hovermode='x unified',
        legend=dict(
            orientation='h', x=0.5, xanchor='center', y=1.05, yanchor='bottom',
            bgcolor='rgba(26,26,26,0.8)', bordercolor=VizTheme.colors['grid'], borderwidth=1,
            font=dict(color=VizTheme.colors['text'])
        ),
        hoverlabel=dict(bgcolor=VizTheme.colors['surface'], bordercolor=VizTheme.colors['primary'], font=dict(color=VizTheme.colors['text'])),
        margin=dict(l=80, r=40, t=110, b=50)
    )
    return fig


def create_time_series_subplots(
    df: pd.DataFrame,
    time_col: str,
    value_cols: List[str],
    title: str,
    colors: Optional[Dict[str, str]] = None,
    vertical_spacing: float = 0.08,
) -> go.Figure:
    """Create one time-series subplot per column, sharing x-axis and with a time selector."""
    if colors is None:
        colors = {}

    n = len(value_cols)
    if n == 0:
        return go.Figure()

    # Slightly larger first row (often the primary indicator)
    if n == 1:
        heights = [1.0]
    else:
        first = 0.30
        rest = (1.0 - first) / (n - 1)
        heights = [first] + [rest] * (n - 1)

    fig = make_subplots(
        rows=n,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=vertical_spacing,
        row_heights=heights,
        subplot_titles=value_cols,
        specs=[[{"secondary_y": False}] for _ in range(n)]
    )

    for idx, col in enumerate(value_cols):
        row = idx + 1
        color = colors.get(col, VizTheme.colors['primary'])
        fig.add_trace(
            go.Scatter(
                x=df[time_col], y=df[col], mode='lines', name=col,
                line=dict(color=color, width=2),
                hovertemplate=(
                    f"<b>{col}</b><br>Time: %{{x|%Y-%m-%d %H:%M:%S}}<br>"
                    f"Value: %{{y}}<extra></extra>"
                ),
            ),
            row=row, col=1,
        )

        # Axes styling
        fig.update_yaxes(
            title_text=col,
            gridcolor=VizTheme.colors['grid'], gridwidth=0.5,
            zeroline=True, zerolinecolor=VizTheme.colors['grid'], zerolinewidth=1,
            row=row, col=1,
        )

    # X-axis and time selectors (only bottom row shows labels)
    fig.update_xaxes(
        gridcolor=VizTheme.colors['grid'], gridwidth=0.5,
        row=n, col=1,
        title_text='Time',
        rangeslider_visible=True,
        rangeselector=dict(
            buttons=[
                dict(count=1, label='1D', step='day', stepmode='backward'),
                dict(count=7, label='1W', step='day', stepmode='backward'),
                dict(count=1, label='1M', step='month', stepmode='backward'),
                dict(count=3, label='3M', step='month', stepmode='backward'),
                dict(count=1, label='1Y', step='year', stepmode='backward'),
                dict(step='all', label='All'),
            ],
            bgcolor=VizTheme.colors['surface'],
            activecolor=VizTheme.colors['primary'],
            font=dict(color=VizTheme.colors['text']),
            x=0.0, xanchor='left', y=1.04, yanchor='bottom',
        ),
    )

    # Style intermediate x-axes
    for row in range(1, n):
        fig.update_xaxes(gridcolor=VizTheme.colors['grid'], gridwidth=0.5, row=row, col=1, showticklabels=False)

    fig = apply_dark_layout(fig, title=title, n_rows=n)
    return fig


def write_html(fig: go.Figure, output_path: str):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    html = fig.to_html(
        include_plotlyjs='cdn',
        full_html=True,
        config={
            'displayModeBar': True,
            'displaylogo': False,
            'responsive': True,
        },
    )
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)


def figure_div(fig: go.Figure, include_js: bool = False) -> str:
    return fig.to_html(
        include_plotlyjs='cdn' if include_js else False,
        full_html=False,
        config={
            'displayModeBar': True,
            'displaylogo': False,
            'responsive': True,
        },
    )


def write_multi_figure_html(
    titled_figs: List[Tuple[str, go.Figure, Optional[str]]],
    output_path: str,
    page_title: str = 'Feature Visualization',
):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    sections: List[str] = []
    for idx, (title, fig, extra_html) in enumerate(titled_figs):
        div = figure_div(fig, include_js=(idx == 0))
        section_html = f"""
        <section class="panel">
          <h2 class="panel-title">{title}</h2>
          {div}
          {extra_html or ''}
        </section>
        """
        sections.append(section_html)

    css = f"""
    <style>
      body {{
        background: {VizTheme.colors['background']};
        color: {VizTheme.colors['text']};
        font-family: -apple-system, Segoe UI, Roboto, Arial, sans-serif;
        margin: 0; padding: 0 16px 32px 16px;
      }}
      .page-title {{
        text-align: center; padding: 18px 0 6px 0; margin: 0;
        font-size: 28px; font-weight: 700;
        background: linear-gradient(135deg, {VizTheme.colors['primary']}, {VizTheme.colors['secondary']});
        -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
      }}
      .subtitle {{
        text-align: center; color: {VizTheme.colors['text_secondary']}; margin: 0 0 18px 0;
      }}
      .time-toolbar {{
        display: flex;
        align-items: center;
        justify-content: center;
        flex-wrap: wrap;
        gap: 12px;
        margin: 0 auto 18px auto;
        padding: 10px 16px;
        max-width: min(96vw, 1480px);
        border: 1px solid {VizTheme.colors['grid']};
        border-radius: 12px;
        background: rgba(26,26,26,0.75);
        backdrop-filter: blur(6px);
      }}
      .time-toolbar .label {{
        font-size: 14px;
        color: {VizTheme.colors['text_secondary']};
        letter-spacing: 0.08em;
        text-transform: uppercase;
      }}
      .time-toolbar button {{
        background: transparent;
        border: 1px solid {VizTheme.colors['grid']};
        color: {VizTheme.colors['text']};
        padding: 6px 12px;
        border-radius: 6px;
        font-size: 13px;
        cursor: pointer;
        transition: all 0.2s ease;
      }}
      .time-toolbar button:hover,
      .time-toolbar button.active {{
        border-color: {VizTheme.colors['primary']};
        color: {VizTheme.colors['primary']};
        box-shadow: 0 0 12px rgba({VizTheme.hex_to_rgb(VizTheme.colors['primary'])}, 0.35);
      }}
      .panel {{
        width: min(96vw, 1480px);
        margin: 32px auto;
        padding: 20px 24px;
        border: 1px solid {VizTheme.colors['grid']};
        border-radius: 12px;
        background: {VizTheme.colors['surface']};
        box-shadow: 0 12px 28px rgba(0,0,0,0.35);
      }}
      .panel-title {{
        margin: 0 0 12px 0; font-size: 20px; font-weight: 600; color: {VizTheme.colors['text']};
      }}
      .panel .js-plotly-plot,
      .panel .plotly-graph-div {{
        width: 100% !important;
        min-height: 420px;
      }}
      .stats {{
        margin-top: 10px; display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px;
      }}
      .stat {{
        background: {VizTheme.colors['background']}; border: 1px solid {VizTheme.colors['grid']}; padding: 10px; border-radius: 8px;
      }}
      .stat .label {{ color: {VizTheme.colors['text_secondary']}; font-size: 12px; }}
      .stat .value {{ color: {VizTheme.colors['text']}; font-weight: 700; font-size: 16px; }}
    </style>
    """

    sync_script = """
    <script>
    document.addEventListener('DOMContentLoaded', () => {
      function init() {
        if (typeof Plotly === 'undefined') {
          requestAnimationFrame(init);
          return;
        }
        const graphs = Array.from(document.querySelectorAll('.panel .plotly-graph-div'));
        if (!graphs.length) {
          return;
        }

        function graphsReady() {
          return graphs.every((graph) => typeof graph.on === 'function' && graph._fullLayout);
        }

        function collectAxes(graph) {
          const layout = graph._fullLayout || {};
          return Object.keys(layout).filter((key) => key.startsWith('xaxis'));
        }

        function gatherExtent(graph) {
          const values = [];
          const collect = (trace) => {
            if (!trace || !trace.x) {
              return;
            }
            trace.x.forEach((val) => {
              const time = new Date(val);
              if (!Number.isNaN(time.valueOf())) {
                values.push(time.valueOf());
              }
            });
          };
          (graph.data || []).forEach(collect);
          (graph._fullData || []).forEach(collect);
          if (!values.length) {
            return null;
          }
          values.sort((a, b) => a - b);
          return [new Date(values[0]).toISOString(), new Date(values[values.length - 1]).toISOString()];
        }

        const extentCache = new Map();

        function applyRange(targets, start, end, autorange) {
          const promises = targets.map((graph) => {
            const axes = collectAxes(graph);
            if (!axes.length) {
              return Promise.resolve();
            }
            const update = {};
            axes.forEach((axis) => {
              if (autorange) {
                update[`${axis}.autorange`] = true;
              } else {
                update[`${axis}.autorange`] = false;
                if (start) {
                  update[`${axis}.range[0]`] = start;
                }
                if (end) {
                  update[`${axis}.range[1]`] = end;
                }
              }
            });
            return Plotly.relayout(graph, update);
          });
          return Promise.all(promises);
        }

        function activateButton(button) {
          document.querySelectorAll('.time-toolbar button').forEach((btn) => {
            btn.classList.toggle('active', btn === button);
          });
        }

        function setupAfterReady() {
          if (!graphsReady()) {
            requestAnimationFrame(setupAfterReady);
            return;
          }

          const master = graphs[0];
          const slaves = graphs.slice(1);
          const buttons = document.querySelectorAll('.time-toolbar button[data-range]');
          if (!buttons.length) {
            return;
          }

          const extent = gatherExtent(master);
          if (extent) {
            extentCache.set(master, extent);
          }

          let syncing = false;
          master.on('plotly_relayout', (event) => {
            if (syncing) {
              return;
            }
            const range0 = event['xaxis.range[0]'];
            const range1 = event['xaxis.range[1]'];
            const autorange = event['xaxis.autorange'];
            if (range0 || range1 || autorange !== undefined) {
              syncing = true;
              applyRange(slaves, range0, range1, autorange === true).finally(() => {
                syncing = false;
              });
            }
          });

          buttons.forEach((button) => {
            button.addEventListener('click', () => {
              const datasetRange = extentCache.get(master) || gatherExtent(master);
              if (!datasetRange) {
                return;
              }
              const key = button.dataset.range;
              activateButton(button);

              if (key === 'all') {
                syncing = true;
                applyRange(graphs, null, null, true).finally(() => {
                  syncing = false;
                });
                return;
              }

              const amount = parseInt(key.slice(0, -1), 10);
              const unit = key.slice(-1);
              let ms = 0;
              if (unit === 'D') {
                ms = amount * 24 * 60 * 60 * 1000;
              } else if (unit === 'M') {
                ms = amount * 30 * 24 * 60 * 60 * 1000;
              } else if (unit === 'Y') {
                ms = amount * 365 * 24 * 60 * 60 * 1000;
              }
              if (!ms) {
                return;
              }

              const endTs = new Date(datasetRange[1]).getTime();
              const startTs = Math.max(new Date(datasetRange[0]).getTime(), endTs - ms);
              const startIso = new Date(startTs).toISOString();
              const endIso = new Date(endTs).toISOString();

              syncing = true;
              applyRange(graphs, startIso, endIso, false).finally(() => {
                syncing = false;
              });
            });
          });
        }

        setupAfterReady();
      }

      init();
    });
    </script>
    """

    html = f"""
    <!DOCTYPE html>
    <html lang="en">
      <head>
        <meta charset="utf-8" />
        <meta name="viewport" content="width=device-width, initial-scale=1" />
        <title>{page_title}</title>
        {css}
      </head>
      <body>
        <h1 class="page-title">{page_title}</h1>
        <p class="subtitle">Interactive, dark-themed charts with full-width layout and time selectors</p>
        <div class="time-toolbar" role="group" aria-label="Time window selector">
          <span class="label">Time Window</span>
          <button type="button" data-range="7D">7D</button>
          <button type="button" data-range="14D">14D</button>
          <button type="button" data-range="1M">1M</button>
          <button type="button" data-range="3M">3M</button>
          <button type="button" data-range="6M">6M</button>
          <button type="button" data-range="1Y">1Y</button>
          <button type="button" data-range="all" class="active">All</button>
        </div>
        {''.join(sections)}
        {sync_script}
      </body>
    </html>
    """

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html)
