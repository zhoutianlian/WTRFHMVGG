from __future__ import annotations

import os
import re
from typing import Dict, List, Optional, Sequence, Tuple
import pandas as pd
import plotly.graph_objects as go

from ..database_manager import DatabaseManager
from ..config_manager import ConfigManager
from plotly.subplots import make_subplots
import numpy as np
from .base import VizTheme, write_multi_figure_html, apply_dark_layout


PLIE_NUMERIC_COLUMNS_PREFERRED_ORDER: List[str] = [
    # PLIE signals first
    'PLIE', 'PLIE_kalman', 'PLIE_real', 'PLIE_real_kalman', 'PLIE_diff_kalman',
    # Effective pressures
    'P_eff_L', 'P_eff_S', 'NetP_eff', 'TotalP_eff',
    # Derived / labels
    'plie_level', 'Future_Return', 'PLIE_diff',
]


PLIE_LEVEL_FILL_COLORS: Dict[int, str] = {
    -2: 'rgba(224, 102, 102, 0.25)',
    -1: 'rgba(244, 204, 204, 0.20)',
    1: 'rgba(182, 215, 168, 0.20)',
    2: 'rgba(106, 168, 79, 0.25)',
}


PLIE_LEVEL_LABELS: Dict[int, str] = {
    -2: 'Strong Negative PLIE',
    -1: 'Negative PLIE',
    1: 'Positive PLIE',
    2: 'Strong Positive PLIE',
}


NOTEBOOK_LINE_COLORS: Dict[str, str] = {
    'raw_signal': '#ffd966',
    'kalman_signal': '#f6b26b',
    'price_context': '#bcbcbc',
}


NOTEBOOK_DIFF_COLOR_MAP: Dict[str, str] = {
    'PLIE(-), Real(-)': '#ea9999',
    'PLIE(+), Real(+)': '#b6d7a8',
    'PLIE(-), Real(+)': '#38761d',
    'PLIE(+), Real(-)': '#cc0000',
    'Neutral/0 region': '#999999',
}


class PLIEVisualizer:
    """
    Visualize PLIE features from `btc_plie` table as an interactive HTML dashboard.

    - Dark theme, bright colors
    - Mouse interaction, unified hover
    - Time range selector and slider
    - Each feature plotted on its own row with adequate spacing
    """

    def __init__(
        self,
        db_manager: Optional[DatabaseManager] = None,
        config_manager: Optional[ConfigManager] = None,
        output_dir: str = os.path.join(os.path.dirname(__file__), 'visualization_outputs'),
        source_table: str = 'btc_plie',
    ):
        if config_manager is None:
            config_manager = ConfigManager()
            try:
                config_manager.update_from_env()
            except Exception:
                pass
        if db_manager is None:
            db_manager = DatabaseManager(config_manager.get_database_config())

        self.db = db_manager
        self.cm = config_manager
        self.output_dir = output_dir
        self.source_table = self._validate_table_name(source_table)

    def _validate_table_name(self, table_name: str) -> str:
        if not table_name:
            raise ValueError('Table name must be provided for PLIE visualization.')
        if not re.fullmatch(r'[A-Za-z0-9_]+', table_name):
            raise ValueError('Table name contains invalid characters. Allowed: letters, numbers, underscore.')
        return table_name

    def _build_plie_query(self) -> str:
        return f"SELECT * FROM {self.source_table} ORDER BY time ASC"

    def fetch_plie_data(self) -> pd.DataFrame:
        query = self._build_plie_query()
        df = self.db.read_data(query)
        # normalize dtypes
        if 'time' in df.columns:
            df['time'] = pd.to_datetime(df['time'])
        return df

    def _numeric_columns(self, df: pd.DataFrame) -> List[str]:
        # Exclude non-plottable columns
        exclude = {'id', 'created_at', 'NetP_eff_Bin', 'TotalP_eff_Bin', 'CompositeState'}
        exclude_lower = {c.lower() for c in exclude}
        numeric_cols = [c for c in df.columns if c.lower() not in exclude_lower and c.lower() != 'time']

        # Keep numeric-only
        numeric_cols = [c for c in numeric_cols if pd.api.types.is_numeric_dtype(df[c])]

        # Order preferred first, then the rest alphabetically
        lookup = {c.lower(): c for c in numeric_cols}
        ordered: List[str] = []
        for name in PLIE_NUMERIC_COLUMNS_PREFERRED_ORDER:
            actual = lookup.get(name.lower())
            if actual and actual not in ordered:
                ordered.append(actual)

        remaining = sorted([c for c in numeric_cols if c not in ordered], key=str.lower)
        return ordered + remaining

    def _format_num(self, x: float) -> str:
        try:
            if abs(x) >= 1e6:
                return f"{x/1e6:.3f}M"
            if abs(x) >= 1e3:
                return f"{x/1e3:.3f}K"
            return f"{x:.6f}"
        except Exception:
            return str(x)

    def _resolve_column(self, df: pd.DataFrame, name: Optional[str]) -> Optional[str]:
        if not name:
            return None
        lookup = {c.lower(): c for c in df.columns}
        return lookup.get(name.lower())

    def _contiguous_segments(
        self,
        time_values: Sequence[pd.Timestamp],
        signal: Sequence[int],
        level: int,
    ) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
        """Return list of contiguous (start, end) timestamps where signal == level."""
        time_series = pd.Series(list(time_values))
        if time_series.empty:
            return []

        time_series = pd.to_datetime(time_series)
        diffs = time_series.diff().dropna()
        default_delta = diffs.median() if not diffs.empty else pd.Timedelta(minutes=10)
        if pd.isna(default_delta) or default_delta == pd.Timedelta(0):
            default_delta = pd.Timedelta(minutes=10)

        values = list(signal)
        segments: List[Tuple[pd.Timestamp, pd.Timestamp]] = []
        start_idx: Optional[int] = None

        for idx, val in enumerate(values):
            matches = pd.notna(val) and val == level
            if matches:
                if start_idx is None:
                    start_idx = idx
            elif start_idx is not None:
                start_time = pd.Timestamp(time_series.iloc[start_idx])
                end_time = pd.Timestamp(time_series.iloc[idx])
                segments.append((start_time, end_time))
                start_idx = None

        if start_idx is not None:
            start_time = pd.Timestamp(time_series.iloc[start_idx])
            end_time = pd.Timestamp(time_series.iloc[-1]) + default_delta
            segments.append((start_time, end_time))

        return segments

    def _add_plie_level_shading(
        self,
        fig: go.Figure,
        time_values: pd.Series,
        plie_levels: pd.Series,
        row: int,
        col: int,
    ) -> None:
        """Overlay subtle background shading representing PLIE level regimes."""
        if plie_levels is None:
            return

        unique_levels = [lvl for lvl in sorted(PLIE_LEVEL_FILL_COLORS.keys()) if lvl in set(plie_levels.dropna().unique())]
        if not unique_levels:
            return

        for lvl in unique_levels:
            color = PLIE_LEVEL_FILL_COLORS[lvl]
            label = PLIE_LEVEL_LABELS.get(lvl, str(lvl))
            for start, end in self._contiguous_segments(time_values, plie_levels, lvl):
                fig.add_vrect(
                    x0=start,
                    x1=end,
                    row=row,
                    col=col,
                    fillcolor=color,
                    opacity=0.18,
                    layer='below',
                    line_width=0,
                )

            # Add legend proxy if not already present
            fig.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode='markers',
                    marker=dict(color=color, size=12, symbol='square'),
                    name=label,
                    legendgroup=f"plie_level_{lvl}",
                    showlegend=True,
                    hoverinfo='skip',
                ),
                row=row,
                col=col,
            )

    def _apply_time_axis_controls(self, fig: go.Figure, row: int, col: int) -> None:
        fig.update_xaxes(
            gridcolor=VizTheme.colors['grid'],
            gridwidth=0.5,
            row=row,
            col=col,
            title_text='Time',
            rangeslider_visible=True,
            rangeselector=dict(
                buttons=[
                    dict(count=7, label='1W', step='day', stepmode='backward'),
                    dict(count=1, label='1M', step='month', stepmode='backward'),
                    dict(count=3, label='3M', step='month', stepmode='backward'),
                    dict(count=6, label='6M', step='month', stepmode='backward'),
                    dict(count=1, label='1Y', step='year', stepmode='backward'),
                    dict(step='all', label='All'),
                ],
                bgcolor=VizTheme.colors['surface'],
                activecolor=VizTheme.colors['primary'],
                font=dict(color=VizTheme.colors['text']),
                x=0.0,
                xanchor='left',
                y=1.05,
                yanchor='bottom',
            ),
        )

    def _kalman_feature_fill_figure(
        self,
        df: pd.DataFrame,
        col: str,
        col_kalman: str,
        fill_type: Optional[str] = None,
    ) -> go.Figure:
        local = df.copy()
        if 'price' in local.columns:
            local['price'] = pd.to_numeric(local['price'], errors='coerce')
        local[col] = pd.to_numeric(local[col], errors='coerce')
        local[col_kalman] = pd.to_numeric(local[col_kalman], errors='coerce')

        fig = make_subplots(rows=1, cols=1, specs=[[{"secondary_y": True}]])

        fig.add_trace(
            go.Scatter(
                x=local['time'],
                y=local[col],
                mode='lines',
                name=col,
                line=dict(color=NOTEBOOK_LINE_COLORS['raw_signal'], width=2.2),
                hovertemplate=(
                    f"<b>{col}</b><br>Time: %{{x|%Y-%m-%d %H:%M:%S}}<br>Value: %{{y}}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
            secondary_y=False,
        )

        fig.add_trace(
            go.Scatter(
                x=local['time'],
                y=local[col_kalman],
                mode='lines',
                name=col_kalman,
                line=dict(color=NOTEBOOK_LINE_COLORS['kalman_signal'], width=2.2),
                hovertemplate=(
                    f"<b>{col_kalman}</b><br>Time: %{{x|%Y-%m-%d %H:%M:%S}}<br>Value: %{{y}}<extra></extra>"
                ),
            ),
            row=1,
            col=1,
            secondary_y=False,
        )

        if 'price' in local.columns:
            fig.add_trace(
                go.Scatter(
                    x=local['time'],
                    y=local['price'],
                    mode='lines',
                    name='Price (context)',
                    line=dict(color=NOTEBOOK_LINE_COLORS['price_context'], width=1.6, dash='dot'),
                    hovertemplate=(
                        "<b>Price</b><br>Time: %{x|%Y-%m-%d %H:%M:%S}<br>Value: %{y}<extra></extra>"
                    ),
                    opacity=0.85,
                ),
                row=1,
                col=1,
                secondary_y=True,
            )

        if fill_type and fill_type in local.columns:
            self._add_plie_level_shading(fig, local['time'], local[fill_type], row=1, col=1)

        fig.update_yaxes(
            title_text=f"{col} / {col_kalman}",
            gridcolor=VizTheme.colors['grid'],
            gridwidth=0.5,
            zeroline=True,
            zerolinecolor=VizTheme.colors['grid'],
            row=1,
            col=1,
            secondary_y=False,
        )

        if 'price' in local.columns:
            fig.update_yaxes(
                title_text='Price',
                gridcolor=VizTheme.colors['grid'],
                gridwidth=0.5,
                showgrid=False,
                row=1,
                col=1,
                secondary_y=True,
            )

        self._apply_time_axis_controls(fig, row=1, col=1)
        fig = apply_dark_layout(fig, title=f"{col} vs {col_kalman} (Kalman Fill)", n_rows=1)
        fig.update_layout(
            legend=dict(yanchor='top', y=1.20, xanchor='left', x=0.0),
            hovermode='x unified',
        )
        return fig

    def _kalman_plie_diff_figure(
        self,
        df: pd.DataFrame,
        col_plie_kalman: str,
        col_real_kalman: str,
        col_diff: str,
        fill_type: Optional[str] = None,
    ) -> go.Figure:
        local = df.copy()
        if 'price' in local.columns:
            local['price'] = pd.to_numeric(local['price'], errors='coerce')

        fig = make_subplots(rows=1, cols=1, specs=[[{"secondary_y": True}]])

        plie_vals = pd.to_numeric(local[col_plie_kalman], errors='coerce')
        real_vals = pd.to_numeric(local[col_real_kalman], errors='coerce')
        diff_vals = pd.to_numeric(local[col_diff], errors='coerce')

        trace_cls = go.Scattergl if len(local) > 50_000 else go.Scatter

        condition_masks = {
            'PLIE(-), Real(-)': (plie_vals < 0) & (real_vals < 0),
            'PLIE(+), Real(+)': (plie_vals > 0) & (real_vals > 0),
            'PLIE(-), Real(+)': (plie_vals < 0) & (real_vals > 0),
            'PLIE(+), Real(-)': (plie_vals > 0) & (real_vals < 0),
        }

        for label, mask in condition_masks.items():
            if not mask.any():
                continue
            fig.add_trace(
                trace_cls(
                    x=local['time'],
                    y=np.where(mask, diff_vals, np.nan),
                    mode='lines',
                    line=dict(color=NOTEBOOK_DIFF_COLOR_MAP[label], width=2.2),
                    name=label,
                    customdata=np.column_stack((plie_vals, real_vals)),
                    hovertemplate=(
                        f"<b>{label}</b><br>Time: %{{x|%Y-%m-%d %H:%M:%S}}"
                        "<br>PLIE_diff: %{y:.6f}<br>PLIE_kalman: %{customdata[0]:.6f}"
                        "<br>PLIE_real_kalman: %{customdata[1]:.6f}<extra></extra>"
                    ),
                ),
                row=1,
                col=1,
                secondary_y=False,
            )

        mask_values = list(condition_masks.values())
        combined_mask = np.logical_or.reduce(mask_values) if mask_values else np.zeros(len(local), dtype=bool)
        neutral_mask = np.isnan(diff_vals) | ~combined_mask
        if neutral_mask.any():
            fig.add_trace(
                trace_cls(
                    x=local['time'],
                    y=np.where(neutral_mask, diff_vals, np.nan),
                    mode='lines',
                    line=dict(color=NOTEBOOK_DIFF_COLOR_MAP['Neutral/0 region'], width=1.6, dash='dot'),
                    name='Neutral/0 region',
                    customdata=np.column_stack((plie_vals, real_vals)),
                    hovertemplate=(
                        "<b>Neutral/0 region</b><br>Time: %{x|%Y-%m-%d %H:%M:%S}" \
                        "<br>PLIE_diff: %{y:.6f}<br>PLIE_kalman: %{customdata[0]:.6f}" \
                        "<br>PLIE_real_kalman: %{customdata[1]:.6f}<extra></extra>"
                    ),
                ),
                row=1,
                col=1,
                secondary_y=False,
            )

        fig.add_hline(y=0.0, line=dict(color=VizTheme.colors['grid'], width=1, dash='dash'))

        if 'price' in local.columns:
            fig.add_trace(
                trace_cls(
                    x=local['time'],
                    y=local['price'],
                    mode='lines',
                    name='Price (context)',
                    line=dict(color=NOTEBOOK_LINE_COLORS['price_context'], width=1.6, dash='dot'),
                    hovertemplate=(
                        "<b>Price</b><br>Time: %{x|%Y-%m-%d %H:%M:%S}<br>Value: %{y}<extra></extra>"
                    ),
                    opacity=0.75,
                ),
                row=1,
                col=1,
                secondary_y=True,
            )

        if fill_type and fill_type in local.columns:
            self._add_plie_level_shading(fig, local['time'], local[fill_type], row=1, col=1)

        fig.update_yaxes(
            title_text=col_diff,
            gridcolor=VizTheme.colors['grid'],
            gridwidth=0.5,
            zeroline=False,
            row=1,
            col=1,
            secondary_y=False,
        )
        if 'price' in local.columns:
            fig.update_yaxes(
                title_text='Price',
                gridcolor=VizTheme.colors['grid'],
                gridwidth=0.5,
                showgrid=False,
                row=1,
                col=1,
                secondary_y=True,
            )

        self._apply_time_axis_controls(fig, row=1, col=1)
        fig = apply_dark_layout(fig, title=f"{col_diff} Regime Analysis", n_rows=1)
        fig.update_layout(
            legend=dict(yanchor='top', y=1.20, xanchor='left', x=0.0),
            hovermode='x unified',
        )
        return fig

    def _feature_panel(self, df: pd.DataFrame, col: str) -> go.Figure:
        """Create a panel figure for a single feature with time series + rolling mean, histogram, and boxplot."""
        fig = make_subplots(
            rows=2, cols=2,
            specs=[[{"colspan": 2}, None], [{}, {}]],
            subplot_titles=(f"{col} — Time Series", f"{col} — Distribution", f"{col} — Boxplot"),
            vertical_spacing=0.12,
        )

        ts_color = VizTheme.colors['primary']
        roll_color = VizTheme.colors['secondary']

        # Time series
        fig.add_trace(
            go.Scatter(
                x=df['time'], y=df[col], mode='lines', name=col,
                line=dict(color=ts_color, width=2),
                hovertemplate=(
                    f"<b>{col}</b><br>Time: %{{x|%Y-%m-%d %H:%M:%S}}<br>Value: %{{y}}<extra></extra>"
                ),
            ),
            row=1, col=1,
        )

        # Rolling mean (7 days ~ 168 hours) if length sufficient
        try:
            window = 168
            if len(df) >= window:
                roll = df[col].rolling(window=window, min_periods=max(8, window//8)).mean()
                fig.add_trace(
                    go.Scatter(
                        x=df['time'], y=roll, mode='lines', name=f"{col} (7D avg)",
                        line=dict(color=roll_color, width=2, dash='dot'),
                        hovertemplate=(
                            f"<b>{col} (7D avg)</b><br>Time: %{{x|%Y-%m-%d %H:%M:%S}}<br>Value: %{{y}}<extra></extra>"
                        ),
                    ),
                    row=1, col=1,
                )
        except Exception:
            pass

        # Histogram (density)
        hist = go.Histogram(
            x=df[col], nbinsx=60, histnorm='probability density', name='Histogram',
            marker_color=VizTheme.colors['accent'], opacity=0.75,
            hovertemplate="Bin center: %{x}<br>Density: %{y}<extra></extra>",
        )
        fig.add_trace(hist, row=2, col=1)

        # Boxplot (horizontal)
        box = go.Box(
            x=df[col], name='Box', orientation='h',
            marker_color=VizTheme.colors['warning'], boxmean=True,
            hovertemplate="Value: %{x}<extra></extra>",
        )
        fig.add_trace(box, row=2, col=2)

        # Axes styling
        fig.update_yaxes(title_text=col, gridcolor=VizTheme.colors['grid'], gridwidth=0.5, row=1, col=1)
        fig.update_xaxes(
            title_text='Time', gridcolor=VizTheme.colors['grid'], gridwidth=0.5,
            row=1, col=1,
            rangeslider_visible=True,
            rangeselector=dict(
                buttons=[
                    dict(count=7, label='1W', step='day', stepmode='backward'),
                    dict(count=1, label='1M', step='month', stepmode='backward'),
                    dict(count=3, label='3M', step='month', stepmode='backward'),
                    dict(count=1, label='1Y', step='year', stepmode='backward'),
                    dict(step='all', label='All'),
                ],
                bgcolor=VizTheme.colors['surface'], activecolor=VizTheme.colors['primary'],
                font=dict(color=VizTheme.colors['text']), x=0.0, xanchor='left', y=1.06, yanchor='bottom'
            ),
        )
        fig.update_xaxes(title_text='Value', gridcolor=VizTheme.colors['grid'], gridwidth=0.5, row=2, col=1)
        fig.update_yaxes(title_text='Density', gridcolor=VizTheme.colors['grid'], gridwidth=0.5, row=2, col=1)
        fig.update_xaxes(title_text='Value', gridcolor=VizTheme.colors['grid'], gridwidth=0.5, row=2, col=2)

        # Layout
        fig.update_layout(
            title=dict(text=f"<b>{col} — Characteristics</b>", x=0.5, font=dict(size=18, color=VizTheme.colors['text'])),
            font=dict(color=VizTheme.colors['text']),
            paper_bgcolor=VizTheme.colors['background'], plot_bgcolor=VizTheme.colors['surface'],
            hovermode='x unified',
            margin=dict(l=80, r=40, t=90, b=50),
            legend=dict(orientation='h', x=0.5, xanchor='center', y=1.03, yanchor='bottom',
                        bgcolor='rgba(26,26,26,0.8)', bordercolor=VizTheme.colors['grid'], borderwidth=1),
        )
        return fig

    def _stats_block(self, df: pd.DataFrame, col: str) -> str:
        s = df[col].dropna()
        if s.empty:
            return ''
        stats = {
            'Min': self._format_num(float(s.min())),
            'Max': self._format_num(float(s.max())),
            'Mean': self._format_num(float(s.mean())),
            'Std': self._format_num(float(s.std())),
            'Count': f"{len(s):,}",
        }
        items = '\n'.join(
            f"<div class=\"stat\"><div class=\"label\">{k}</div><div class=\"value\">{v}</div></div>" for k, v in stats.items()
        )
        return f"<div class=\"stats\">{items}</div>"

    def save_dashboard(self, df: pd.DataFrame) -> str:
        if 'time' not in df.columns:
            raise ValueError('PLIE data must contain a `time` column for visualization.')
        df = df.sort_values('time').reset_index(drop=True)

        cols = self._numeric_columns(df)
        titled_figs = []

        # Notebook-inspired headline visualizations
        plie_pairs = [
            ("PLIE vs PLIE_kalman", 'PLIE', 'PLIE_kalman', 'plie_level'),
            ("PLIE_real vs PLIE_real_kalman", 'PLIE_real', 'PLIE_real_kalman', 'plie_level'),
        ]
        for title, base_col, kalman_col, fill_col in plie_pairs:
            base_actual = self._resolve_column(df, base_col)
            kalman_actual = self._resolve_column(df, kalman_col)
            fill_actual = self._resolve_column(df, fill_col)
            if base_actual and kalman_actual:
                fig = self._kalman_feature_fill_figure(
                    df,
                    base_actual,
                    kalman_actual,
                    fill_actual,
                )
                titled_figs.append((title, fig, None))

        diff_cols = [
            self._resolve_column(df, 'PLIE_kalman'),
            self._resolve_column(df, 'PLIE_real_kalman'),
            self._resolve_column(df, 'PLIE_diff_kalman'),
        ]
        if all(diff_cols):
            diff_fig = self._kalman_plie_diff_figure(
                df,
                diff_cols[0],
                diff_cols[1],
                diff_cols[2],
                self._resolve_column(df, 'plie_level'),
            )
            titled_figs.append(("PLIE_diff_kalman Regime Analysis", diff_fig, None))

        for col in cols:
            panel = self._feature_panel(df, col)
            stat_html = self._stats_block(df, col)
            titled_figs.append((col, panel, stat_html))

        out_path = os.path.join(self.output_dir, 'plie_visualization.html')
        write_multi_figure_html(titled_figs, out_path, page_title='PLIE Feature Visualization (btc_plie)')
        return out_path

    def run(self) -> str:
        df = self.fetch_plie_data()
        if df.empty:
            raise RuntimeError('btc_plie table is empty; nothing to visualize.')
        path = self.save_dashboard(df)
        return path
