from __future__ import annotations

import os
os.environ.setdefault('NPY_DISABLE_MAC_OSX_ACCELERATE', '1')
os.environ.setdefault('NPY_DISABLE_MACOS_ACCELERATE', '1')
from itertools import cycle
from typing import Dict, List, Optional, Set, TYPE_CHECKING

import pandas as pd
import plotly.graph_objects as go
from plotly import colors as plotly_colors
from plotly.subplots import make_subplots

from .base import VizTheme, apply_dark_layout, write_multi_figure_html

if TYPE_CHECKING:  # pragma: no cover - for type hints only
    from ..config_manager import ConfigManager
    from ..database_manager import DatabaseManager


class AbsorptionVisualizer:
    """Interactive dashboard builder for absorption ratio classifications.

    The visualization mirrors the `vis_abs` notebook routine while adding
    Plotly interactivity, a dark theme, and multiple linked charts in one HTML page.
    """

    QUERY_ABSORPTION = """
        SELECT time, abs_type
        FROM btc_abs
        ORDER BY time ASC
    """

    QUERY_PLIE = """
        SELECT time, PLIE_kalman, PLIE_real_kalman, PLIE_diff_kalman, plie_level
        FROM btc_plie
        ORDER BY time ASC
    """

    QUERY_PRICE = """
        SELECT time, price
        FROM btc_price_10min
        ORDER BY time ASC
    """

    BASE_CATEGORY_ORDER = ['Absorb', 'Amplify', 'Neutral']

    BASE_CATEGORY_COLORS = {
        'absorb': VizTheme.colors['danger'],
        'amplify': VizTheme.colors['success'],
        'neutral': VizTheme.colors['accent'],
        'unclassified': '#8e9aaf',
    }

    VIS_ABS_STATE_COLORS = {
        'plie_pos_abs_good': '#00ffc6',
        'plie_pos_abs_norm': '#ffde59',
        'plie_pos_abs_ext_good_recover': '#845ec2',
        'plie_pos_abs_ext_bad_recover': '#ff6f91',
        'plie_neg_abs_good': '#2bb0ff',
        'plie_neg_abs_norm': '#ff3366',
        'plie_neg_abs_ext_good_recover': '#ff8e72',
        'plie_neg_abs_ext_bad_recover': '#2c73d2',
        'plie_n_abs_pos': '#57f287',
        'plie_n_abs_neg': '#ffee93',
        'plie_n_abs_ext_pos_recover': '#f9a620',
        'plie_n_abs_ext_neg_recover': '#845ef7',
        'plie_pos_abs_uncertain': '#a29bfe',
        'plie_neg_abs_uncertain': '#a29bfe',
        'plie_n_abs_uncertain': '#a29bfe',
    }

    DIFF_TRACE_COLORS = {
        'PLIE < 0, Real < 0': '#ff6f91',
        'PLIE > 0, Real > 0': '#57f287',
        'PLIE < 0, Real > 0': '#00bfff',
        'PLIE > 0, Real < 0': '#ffd166',
    }

    PLIE_LEVEL_FILLS = {
        -2: ('Strong Negative PLIE', '#e06666'),
        -1: ('Negative PLIE', '#f4cccc'),
        1: ('Positive PLIE', '#b6d7a8'),
        2: ('Strong Positive PLIE', '#6aa84f'),
    }

    REQUIRED_VIS_ABS_COLUMNS = {
        'plie_kalman',
        'plie_real_kalman',
        'plie_diff_kalman',
        'plie_level',
        'price',
    }

    def __init__(
        self,
        db_manager: Optional['DatabaseManager'] = None,
        config_manager: Optional['ConfigManager'] = None,
        output_dir: str = os.path.join(os.path.dirname(__file__), 'visualization_outputs'),
        database_profile: Optional[str] = None,
    ):
        if config_manager is None:
            from ..config_manager import ConfigManager as _ConfigManager

            config_manager = _ConfigManager()
            try:
                config_manager.update_from_env()
            except Exception:
                pass
        self.cm = config_manager
        self.database_profile = database_profile or 'database'

        if db_manager is None:
            from ..database_manager import DatabaseManager as _DatabaseManager

            db_config = self._get_database_config()
            db_manager = _DatabaseManager(db_config)

        self.db = db_manager
        self.output_dir = output_dir

    # ------------------------------------------------------------------
    # Data loading & preparation
    # ------------------------------------------------------------------

    def fetch_data(self) -> pd.DataFrame:
        """Load absorption, PLIE, and price history from the database."""
        abs_df = self._standardize(self.db.read_data(self.QUERY_ABSORPTION))
        plie_df = self._standardize(self.db.read_data(self.QUERY_PLIE))
        price_df = self._standardize(self.db.read_data(self.QUERY_PRICE))

        if abs_df.empty:
            return pd.DataFrame()

        for frame in (abs_df, plie_df, price_df):
            if 'time' in frame.columns:
                frame['time'] = pd.to_datetime(frame['time'])

        df = abs_df
        if not plie_df.empty:
            df = df.merge(plie_df, on='time', how='left')
        if not price_df.empty:
            df = df.merge(price_df, on='time', how='left')

        df = df.sort_values('time').dropna(subset=['time']).reset_index(drop=True)
        if 'abs_type' in df.columns:
            df['abs_type'] = (
                df['abs_type']
                .fillna('Unclassified')
                .astype(str)
                .replace({'nan': 'Unclassified', 'None': 'Unclassified'})
                .str.strip()
            )
        return df

    @staticmethod
    def _standardize(df: pd.DataFrame) -> pd.DataFrame:
        """Lower-case columns for consistent downstream access."""
        if df is None or df.empty:
            return pd.DataFrame()
        rename = {col: col.lower() for col in df.columns}
        return df.rename(columns=rename)

    def _get_database_config(self) -> Dict[str, object]:
        getter = getattr(self.cm, 'get_database_config', None)
        if getter is None:
            return {}
        try:
            config = getter(self.database_profile)
        except TypeError:  # Backwards compatibility: method expects no args
            config = getter()
        return dict(config or {})

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------




    def create_overview_dashboard(
        self,
        df: pd.DataFrame,
        palette: Optional[Dict[str, str]] = None,
    ) -> go.Figure:
        """Overview dashboard with timeline, daily mix, and totals."""
        if palette is None:
            palette = self._build_category_palette(df)
        categories = self._ordered_categories(df)

        if not categories:
            return go.Figure()

        n_rows, n_cols = 2, 2
        fig = make_subplots(
            rows=n_rows,
            cols=n_cols,
            specs=[[{"colspan": 2}, None], [{}, {}]],
            subplot_titles=(
                "Absorption Classification Timeline",
                "Daily Distribution (Stacked)",
                "Overall Share",
            ),
            vertical_spacing=0.18,
        )

        # Panel 1: Classified timeline
        for cat in categories:
            color = palette.get(cat, VizTheme.colors['primary'])
            mask = df['abs_type'] == cat
            if not mask.any():
                continue
            fig.add_trace(
                go.Scatter(
                    x=df.loc[mask, 'time'],
                    y=[categories.index(cat) + 1] * int(mask.sum()),
                    mode='markers',
                    name=cat,
                    marker=dict(
                        color=color,
                        size=6,
                        opacity=0.95,
                    ),
                    hovertemplate=f"<b>{cat}</b><br>%{{x|%Y-%m-%d %H:%M}}<extra></extra>",
                ),
                row=1,
                col=1,
            )

        fig.update_yaxes(
            tickvals=list(range(1, len(categories) + 1)),
            ticktext=categories,
            range=[0.5, len(categories) + 0.5],
            gridcolor=VizTheme.colors['grid'],
            row=1,
            col=1,
        )
        fig.update_xaxes(
            title_text="Time",
            gridcolor=VizTheme.colors['grid'],
            row=1,
            col=1,
            rangeslider_visible=True,
            rangeselector=self._default_range_selector(),
        )

        # Panel 2: Daily stacked bars
        df_day = df.dropna(subset=['time']).copy()
        df_day['day'] = df_day['time'].dt.floor('D')
        daily_counts = df_day.groupby(['day', 'abs_type']).size().unstack(fill_value=0)
        daily_counts = daily_counts.reindex(columns=categories, fill_value=0)
        for cat in categories:
            fig.add_trace(
                go.Bar(
                    x=daily_counts.index,
                    y=daily_counts[cat],
                    name=cat,
                    marker_color=palette.get(cat, VizTheme.colors['primary']),
                    hovertemplate=f"{cat}: %{{y}}<br>%{{x|%Y-%m-%d}}<extra></extra>",
                    showlegend=(cat == categories[0]),
                ),
                row=2,
                col=1,
            )
        fig.update_yaxes(title_text='Count', gridcolor=VizTheme.colors['grid'], row=2, col=1)
        fig.update_xaxes(title_text='Day', gridcolor=VizTheme.colors['grid'], row=2, col=1)
        fig.update_layout(barmode='stack')

        # Panel 3: Totals
        overall = df['abs_type'].value_counts().reindex(categories, fill_value=0)
        fig.add_trace(
            go.Bar(
                x=overall.index,
                y=overall.values,
                marker_color=[palette.get(cat, VizTheme.colors['primary']) for cat in overall.index],
                hovertemplate="%{x}: %{y}<extra></extra>",
                showlegend=False,
            ),
            row=2,
            col=2,
        )
        fig.update_yaxes(title_text='Count', gridcolor=VizTheme.colors['grid'], row=2, col=2)
        fig.update_xaxes(title_text='Class', gridcolor=VizTheme.colors['grid'], row=2, col=2)

        fig = apply_dark_layout(fig, title='Absorption Ratio Overview (btc_abs)', n_rows=n_rows)
        fig.update_layout(
            legend=dict(orientation='h', yanchor='bottom', y=1.08),
            margin=dict(l=70, r=40, t=120, b=70),
            dragmode='pan',
        )
        return fig

    def create_vis_abs_figure(
        self,
        df: pd.DataFrame,
        col_plie: str = 'plie_kalman',
        col_real: str = 'plie_real_kalman',
        col_diff: str = 'plie_diff_kalman',
        col_abs: str = 'abs_type',
        fill_type: str = 'plie_level',
        palette: Optional[Dict[str, str]] = None,
    ) -> go.Figure:
        """Plotly recreation of the notebook `vis_abs` figure."""
        expected_columns = set(self.REQUIRED_VIS_ABS_COLUMNS) | {col_abs}
        missing = expected_columns - set(df.columns)
        if missing:
            raise RuntimeError(
                f"Missing required columns for absorption vis_abs figure: {sorted(missing)}"
            )

        local = df.dropna(subset=['time']).copy()
        local['time'] = pd.to_datetime(local['time'])
        local = local.sort_values('time').reset_index(drop=True)
        local[col_abs] = (
            local[col_abs]
            .fillna('Unclassified')
            .astype(str)
            .replace({'nan': 'Unclassified', 'None': 'Unclassified'})
            .str.strip()
        )

        if palette is None:
            palette = self._build_category_palette(local)
        categories = self._ordered_categories(local)

        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.14,
            specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
            subplot_titles=(
                "PLIE Difference Alignment",
                "Price Coloured by Absorption Type",
            ),
        )

        # Top panel — PLIE diff coloured by quadrants
        conditions = {
            'PLIE < 0, Real < 0': (local[col_plie] < 0) & (local[col_real] < 0),
            'PLIE > 0, Real > 0': (local[col_plie] > 0) & (local[col_real] > 0),
            'PLIE < 0, Real > 0': (local[col_plie] < 0) & (local[col_real] > 0),
            'PLIE > 0, Real < 0': (local[col_plie] > 0) & (local[col_real] < 0),
        }
        for name, mask in conditions.items():
            y = local[col_diff].where(mask)
            if y.notna().sum() == 0:
                continue
            fig.add_trace(
                go.Scatter(
                    x=local['time'],
                    y=y,
                    mode='lines',
                    name=name,
                    legendgroup='plie-diff',
                    line=dict(
                        color=self.DIFF_TRACE_COLORS.get(name, VizTheme.colors['primary']),
                        width=2.2,
                    ),
                    hovertemplate=(
                        f"<b>{name}</b><br>Time: %{{x|%Y-%m-%d %H:%M}}<br>"
                        f"{col_diff}: %{{y:.4f}}<extra></extra>"
                    ),
                ),
                row=1,
                col=1,
                secondary_y=False,
            )

        # Price context overlay
        fig.add_trace(
            go.Scatter(
                x=local['time'],
                y=local['price'],
                mode='lines',
                name='Price (context)',
                legendgroup='price-context',
                line=dict(color='#d0d0d0', width=1.6, dash='dot'),
                opacity=0.7,
                hovertemplate="<b>Price</b><br>%{x|%Y-%m-%d %H:%M}<br>Price: %{y:.2f}<extra></extra>",
            ),
            row=1,
            col=1,
            secondary_y=True,
        )

        # Bottom panel — price coloured by absorption type
        for cat in categories:
            price_masked = local['price'].where(local[col_abs] == cat)
            if price_masked.notna().sum() == 0:
                continue
            fig.add_trace(
                go.Scatter(
                    x=local['time'],
                    y=price_masked,
                    mode='lines',
                    name=f'Price: {cat}',
                    legendgroup=f'price:{cat}',
                    line=dict(color=palette.get(cat, VizTheme.colors['primary']), width=2.4),
                    hovertemplate=(
                        f"<b>{cat}</b><br>Time: %{{x|%Y-%m-%d %H:%M}}<br>Price: %{{y:.2f}}<extra></extra>"
                    ),
                ),
                row=2,
                col=1,
            )

        # Shared formatting
        fig.update_yaxes(
            title_text=col_diff,
            gridcolor=VizTheme.colors['grid'],
            row=1,
            col=1,
            secondary_y=False,
        )
        fig.update_yaxes(
            title_text='Price',
            gridcolor=VizTheme.colors['grid'],
            secondary_y=True,
            row=1,
            col=1,
        )
        fig.update_yaxes(
            title_text='Price',
            gridcolor=VizTheme.colors['grid'],
            row=2,
            col=1,
        )

        fig.update_xaxes(
            gridcolor=VizTheme.colors['grid'],
            title_text='Time',
            row=2,
            col=1,
            rangeslider_visible=True,
            rangeselector=self._default_range_selector(),
        )
        fig.update_xaxes(gridcolor=VizTheme.colors['grid'], row=1, col=1, showticklabels=False)

        self._add_plie_level_shading(fig, local, fill_type)

        fig = apply_dark_layout(fig, title='PLIE Alignment & Absorption Signals', n_rows=2)
        fig.update_layout(
            margin=dict(l=70, r=40, t=120, b=90),
            legend=dict(orientation='h', yanchor='bottom', y=1.04, x=0.5, xanchor='center'),
            dragmode='pan',
            hoverdistance=60,
        )
        return fig



    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _ordered_categories(self, df: pd.DataFrame) -> List[str]:
        if 'abs_type' not in df.columns:
            return []
        series = df['abs_type'].dropna().astype(str)
        if series.empty:
            return []

        counts = series.value_counts()

        def _match(label: str) -> Optional[str]:
            for candidate in counts.index:
                if candidate.lower() == label.lower():
                    return candidate
            return None

        ordered: List[str] = []
        for base in self.BASE_CATEGORY_ORDER:
            match = _match(base)
            if match and match not in ordered:
                ordered.append(match)

        for label in counts.index:
            if label not in ordered:
                ordered.append(label)
        return ordered

    def _build_category_palette(
        self,
        df: pd.DataFrame,
        categories: Optional[List[str]] = None,
    ) -> Dict[str, str]:
        if categories is None:
            categories = self._ordered_categories(df)

        fallback_colors: List[str] = []
        for name in ('Bold', 'Dark24', 'Light24', 'Pastel', 'Set3', 'Prism'):
            palette = getattr(plotly_colors.qualitative, name, None)
            if palette:
                fallback_colors.extend(list(palette))
        if not fallback_colors:
            fallback_colors = [
                '#00d4ff', '#ff6f91', '#845ec2', '#00c9a7', '#ffc75f', '#ff8e72', '#2c73d2',
                '#f9f871', '#57f287', '#a29bfe', '#ff3366', '#ffee93', '#00ffc6', '#5cdb95',
            ]

        palette_map: Dict[str, str] = {}
        fallback_cycle = cycle(fallback_colors)
        seen_colors: Set[str] = set()

        for cat in categories:
            if cat is None:
                continue
            label = str(cat)
            normalized = label.strip().lower()
            color = (
                self.VIS_ABS_STATE_COLORS.get(normalized)
                or self.BASE_CATEGORY_COLORS.get(normalized)
            )

            if color is None:
                for _ in range(len(fallback_colors)):
                    candidate = next(fallback_cycle)
                    if candidate not in seen_colors:
                        color = candidate
                        break
                else:
                    color = next(fallback_cycle)

            palette_map[label] = color
            seen_colors.add(color)

        return palette_map


    @staticmethod
    def _default_range_selector() -> Dict[str, object]:
        return dict(
            buttons=[
                dict(count=3, label='3D', step='day', stepmode='backward'),
                dict(count=1, label='1W', step='day', stepmode='backward'),
                dict(count=1, label='1M', step='month', stepmode='backward'),
                dict(count=3, label='3M', step='month', stepmode='backward'),
                dict(count=1, label='1Y', step='year', stepmode='backward'),
                dict(step='all', label='All'),
            ],
            bgcolor=VizTheme.colors['surface'],
            activecolor=VizTheme.colors['primary'],
            font=dict(color=VizTheme.colors['text']),
            x=0.0,
            xanchor='left',
            y=1.02,
            yanchor='bottom',
        )

    def _add_plie_level_shading(self, fig: go.Figure, df: pd.DataFrame, fill_type: str) -> None:
        if fill_type not in df.columns:
            return

        span = self._infer_bar_span(df)
        shading_df = df[['time', fill_type]].dropna().copy()
        if shading_df.empty:
            return
        shading_df['level'] = shading_df[fill_type].round().astype(int)
        shading_df['group'] = (shading_df['level'] != shading_df['level'].shift()).cumsum()

        for _, group in shading_df.groupby('group'):
            level = group['level'].iloc[0]
            if level == 0 or level not in self.PLIE_LEVEL_FILLS:
                continue
            label, color = self.PLIE_LEVEL_FILLS[level]
            start = group['time'].iloc[0]
            end = group['time'].iloc[-1] + span
            fig.add_vrect(
                x0=start,
                x1=end,
                fillcolor=color,
                opacity=0.12,
                line_width=0,
                layer='below',
            )

    @staticmethod
    def _infer_bar_span(df: pd.DataFrame) -> pd.Timedelta:
        diffs = df['time'].sort_values().diff().dropna()
        if diffs.empty:
            return pd.Timedelta(minutes=10)
        return diffs.median()

    def _build_overview_stats(self, df: pd.DataFrame) -> str:
        categories = self._ordered_categories(df)
        counts_series = df['abs_type'].value_counts()
        if categories:
            counts = counts_series.reindex(categories, fill_value=0)
        else:
            counts = counts_series
        total = int(counts.sum())
        start = df['time'].min()
        end = df['time'].max()
        stats = [
            (
                'Coverage',
                f"{start:%Y-%m-%d} → {end:%Y-%m-%d}" if pd.notna(start) and pd.notna(end) else 'N/A',
            ),
            ('Records', f"{total:,}"),
        ]
        stats.extend((cat, f"{int(val):,}") for cat, val in counts.items())

        cards = []
        for label, value in stats:
            cards.append(
                f"""
                <div class="stat">
                  <div class="label">{label}</div>
                  <div class="value">{value}</div>
                </div>
                """
            )
        return f"<div class=\"stats\">{''.join(cards)}</div>"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self) -> str:
        df = self.fetch_data()
        if df.empty:
            raise RuntimeError('btc_abs table is empty; nothing to visualize.')

        palette = self._build_category_palette(df)

        overview_fig = self.create_overview_dashboard(df, palette=palette)
        vis_abs_fig = self.create_vis_abs_figure(df, palette=palette)

        sections = [
            (
                'Absorption Ratio Overview',
                overview_fig,
                self._build_overview_stats(df),
            ),
            (
                'PLIE Alignment & Absorption Signals',
                vis_abs_fig,
                None,
            ),
        ]

        os.makedirs(self.output_dir, exist_ok=True)
        output_path = os.path.join(self.output_dir, 'absorption_visualization.html')
        write_multi_figure_html(sections, output_path, page_title='Absorption Ratio Dashboard')
        return output_path
