from __future__ import annotations

import os
from typing import Dict, List, Optional, Set, Tuple
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..database_manager import DatabaseManager
from ..config_manager import ConfigManager
from .base import VizTheme, write_multi_figure_html


class TableFeatureVisualizer:
    """
    Generic visualizer for a database table with a timestamp column 'time'.
    Builds per-feature panels (time series + rolling mean, histogram, box) with stats.
    """

    def __init__(
        self,
        table_name: str,
        output_filename: str,
        page_title: str,
        exclude_columns: Optional[Set[str]] = None,
        preferred_order: Optional[List[str]] = None,
        color_map: Optional[Dict[str, str]] = None,
        db_manager: Optional[DatabaseManager] = None,
        config_manager: Optional[ConfigManager] = None,
        output_dir: str = os.path.join(os.path.dirname(__file__), 'visualization_outputs'),
    ):
        self.table_name = table_name
        self.output_filename = output_filename
        self.page_title = page_title
        self.exclude_columns = exclude_columns or set()
        self.preferred_order = preferred_order or []
        self.color_map = color_map or {}
        self.output_dir = output_dir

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

    def fetch_data(self) -> pd.DataFrame:
        q = f"SELECT * FROM {self.table_name} ORDER BY time ASC"
        df = self.db.read_data(q)
        if 'time' in df.columns:
            df['time'] = pd.to_datetime(df['time'])
        return df

    def _numeric_columns(self, df: pd.DataFrame) -> List[str]:
        exclude = set(self.exclude_columns) | {'id', 'created_at'}
        # keep numeric columns only
        numeric_cols = [c for c in df.columns if c not in exclude and c != 'time' and pd.api.types.is_numeric_dtype(df[c])]
        ordered = [c for c in self.preferred_order if c in numeric_cols]
        remaining = sorted([c for c in numeric_cols if c not in ordered])
        return ordered + remaining

    def _feature_panel(self, df: pd.DataFrame, col: str) -> go.Figure:
        fig = make_subplots(
            rows=2, cols=2,
            specs=[[{"colspan": 2}, None], [{}, {}]],
            subplot_titles=(f"{col} — Time Series", f"{col} — Distribution", f"{col} — Boxplot"),
            vertical_spacing=0.12,
        )

        ts_color = self.color_map.get(col, VizTheme.colors['primary'])
        roll_color = VizTheme.colors['secondary']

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

        # Rolling mean (7D ~ 168 hours) if enough data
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

        # Histogram & Box
        fig.add_trace(
            go.Histogram(
                x=df[col], nbinsx=60, histnorm='probability density', name='Histogram',
                marker_color=VizTheme.colors['accent'], opacity=0.75,
                hovertemplate="Bin center: %{x}<br>Density: %{y}<extra></extra>",
            ),
            row=2, col=1,
        )
        fig.add_trace(
            go.Box(
                x=df[col], name='Box', orientation='h', marker_color=VizTheme.colors['warning'], boxmean=True,
                hovertemplate="Value: %{x}<extra></extra>",
            ),
            row=2, col=2,
        )

        fig.update_yaxes(title_text=col, gridcolor=VizTheme.colors['grid'], gridwidth=0.5, row=1, col=1)
        fig.update_xaxes(
            title_text='Time', gridcolor=VizTheme.colors['grid'], gridwidth=0.5, row=1, col=1,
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

        fig.update_layout(
            title=dict(text=f"<b>{col} — Characteristics</b>", x=0.5, font=dict(size=18, color=VizTheme.colors['text'])),
            font=dict(color=VizTheme.colors['text']),
            paper_bgcolor=VizTheme.colors['background'], plot_bgcolor=VizTheme.colors['surface'],
            hovermode='x unified', margin=dict(l=80, r=40, t=90, b=50),
            legend=dict(orientation='h', x=0.5, xanchor='center', y=1.03, yanchor='bottom',
                        bgcolor='rgba(26,26,26,0.8)', bordercolor=VizTheme.colors['grid'], borderwidth=1),
        )
        return fig

    def _stats_block(self, df: pd.DataFrame, col: str) -> str:
        s = df[col].dropna()
        if s.empty:
            return ''
        try:
            stats = {
                'Min': f"{s.min():,.6f}", 'Max': f"{s.max():,.6f}", 'Mean': f"{s.mean():,.6f}", 'Std': f"{s.std():,.6f}", 'Count': f"{len(s):,}"
            }
        except Exception:
            stats = {'Count': f"{len(s):,}"}
        items = '\n'.join(
            f"<div class=\"stat\"><div class=\"label\">{k}</div><div class=\"value\">{v}</div></div>" for k, v in stats.items()
        )
        return f"<div class=\"stats\">{items}</div>"

    def run(self) -> str:
        df = self.fetch_data()
        if df.empty:
            raise RuntimeError(f"{self.table_name} is empty; nothing to visualize.")
        cols = self._numeric_columns(df)
        sections: List[Tuple[str, go.Figure, Optional[str]]] = []
        for col in cols:
            panel = self._feature_panel(df, col)
            stat_html = self._stats_block(df, col)
            sections.append((col, panel, stat_html))

        out_path = os.path.join(self.output_dir, self.output_filename)
        write_multi_figure_html(sections, out_path, page_title=self.page_title)
        return out_path

