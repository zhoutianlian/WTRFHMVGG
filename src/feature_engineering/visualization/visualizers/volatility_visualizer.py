"""
Volatility Visualizer
=====================

Specialized visualizer for volatility-related features including adaptive volatility,
GARCH volatility, and other volatility measures with regime highlighting.
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import logging

from ..core.base_visualizer import BaseVisualizer


class VolatilityVisualizer(BaseVisualizer):
    """
    Specialized visualizer for volatility features
    
    Features:
    - Multiple volatility measures visualization
    - Volatility regime detection and highlighting
    - Risk-return scatter plots
    - Volatility clustering analysis
    - Statistical overlays (percentiles, rolling stats)
    """
    
    def __init__(self, 
                 data: pd.DataFrame,
                 theme_manager,
                 interaction_manager,
                 time_col: str = 'time',
                 **kwargs):
        """Initialize volatility visualizer"""
        
        super().__init__(data, theme_manager, interaction_manager, time_col)
        
        # Volatility feature patterns
        self.volatility_patterns = [
            'vol_adaptive', 'vol_garch', 'volatility', 'vol_', 'variance',
            'adaptive_volatility', 'garch_volatility'
        ]
        
        # Price column patterns for context
        self.price_patterns = ['price', 'close', 'value']
        
    def _prepare_data(self):
        """Prepare volatility data for visualization"""
        super()._prepare_data()
        
        # Identify volatility columns
        self.volatility_columns = self._identify_volatility_columns()
        self.price_column = self._identify_price_column()
        
        # Calculate additional volatility metrics if price is available
        if self.price_column:
            self._calculate_additional_metrics()
        
        # Detect volatility regimes
        self._detect_volatility_regimes()
        
        self.logger.info(
            f"📊 Prepared volatility visualization",
            volatility_columns=len(self.volatility_columns),
            price_available=self.price_column is not None,
            total_records=len(self.data)
        )
    
    def _identify_volatility_columns(self) -> List[str]:
        """Identify columns containing volatility data"""
        
        vol_columns = []
        for col in self.data.columns:
            col_lower = col.lower()
            if any(pattern in col_lower for pattern in self.volatility_patterns):
                if pd.api.types.is_numeric_dtype(self.data[col]) and not self.data[col].isna().all():
                    vol_columns.append(col)
        
        return vol_columns
    
    def _identify_price_column(self) -> Optional[str]:
        """Identify price column for context"""
        
        for col in self.data.columns:
            col_lower = col.lower()
            if any(pattern in col_lower for pattern in self.price_patterns):
                if pd.api.types.is_numeric_dtype(self.data[col]) and not self.data[col].isna().all():
                    return col
        
        return None
    
    def _calculate_additional_metrics(self):
        """Calculate additional volatility metrics from price data"""
        
        if self.price_column not in self.data.columns:
            return
        
        # Calculate rolling volatility if not present
        if 'rolling_vol' not in self.data.columns and len(self.volatility_columns) == 0:
            returns = self.data[self.price_column].pct_change()
            self.data['rolling_vol_20'] = returns.rolling(20).std() * np.sqrt(252)  # Annualized
            self.data['rolling_vol_5'] = returns.rolling(5).std() * np.sqrt(252)
            self.volatility_columns.extend(['rolling_vol_20', 'rolling_vol_5'])
        
        # Calculate price-based volatility percentiles
        if self.volatility_columns:
            primary_vol = self.volatility_columns[0]
            self.data['vol_percentile'] = self.data[primary_vol].rolling(252).rank(pct=True)
    
    def _detect_volatility_regimes(self):
        """Detect and classify volatility regimes"""
        
        if not self.volatility_columns:
            return
        
        # Use primary volatility measure
        primary_vol = self.volatility_columns[0]
        vol_data = self.data[primary_vol].fillna(method='ffill')
        
        if vol_data.empty or vol_data.isna().all():
            return
        
        # Calculate rolling quantiles for regime detection
        vol_rolling = vol_data.rolling(60, min_periods=30)
        
        self.data['vol_regime'] = 'Medium'  # Default
        
        # Define regimes based on rolling quantiles
        low_threshold = vol_rolling.quantile(0.25)
        high_threshold = vol_rolling.quantile(0.75)
        
        self.data.loc[vol_data <= low_threshold, 'vol_regime'] = 'Low'
        self.data.loc[vol_data >= high_threshold, 'vol_regime'] = 'High'
        
        # Calculate regime persistence
        self.data['regime_duration'] = (
            self.data['vol_regime'] != self.data['vol_regime'].shift()
        ).cumsum()
    
    def create_charts(self, title: Optional[str] = None, **kwargs) -> go.Figure:
        """
        Create comprehensive volatility visualization
        
        Args:
            title: Optional title for the visualization
            **kwargs: Additional configuration
        """
        
        if not self.volatility_columns:
            # Create empty figure with message
            fig = go.Figure()
            fig.add_annotation(
                text="No volatility features found for visualization",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16, color=self.theme_manager.get_text_color())
            )
            return fig
        
        # Create subplot structure based on available data
        subplot_config = self._determine_subplot_structure()
        
        fig = make_subplots(
            rows=subplot_config['rows'],
            cols=subplot_config['cols'],
            subplot_titles=subplot_config['titles'],
            specs=subplot_config['specs'],
            vertical_spacing=0.08
        )
        
        # Add main volatility time series
        self._add_volatility_time_series(fig, row=1, col=1)
        
        # Add regime highlighting
        if 'vol_regime' in self.data.columns:
            self._add_regime_highlighting(fig, row=1, col=1)
        
        # Add price context if available
        if self.price_column and subplot_config['rows'] >= 2:
            self._add_price_context(fig, row=2, col=1)
        
        # Add volatility distribution if we have multiple measures
        if len(self.volatility_columns) > 1 and subplot_config['cols'] >= 2:
            self._add_volatility_comparison(fig, row=1, col=2)
        
        # Add regime analysis if we have regime data
        if 'vol_regime' in self.data.columns and subplot_config.get('regime_row'):
            self._add_regime_analysis(fig, row=subplot_config['regime_row'], col=1)
        
        # Apply layout and styling
        self._apply_layout(fig, title or "Volatility Analysis", subplot_config)
        
        return fig
    
    def _determine_subplot_structure(self) -> Dict[str, Any]:
        """Determine optimal subplot structure based on available data"""
        
        has_price = self.price_column is not None
        has_multiple_vol = len(self.volatility_columns) > 1
        has_regimes = 'vol_regime' in self.data.columns
        
        if has_price and has_multiple_vol and has_regimes:
            # Full layout: main vol, price, comparison, regimes
            return {
                'rows': 3, 'cols': 2,
                'titles': ['Volatility Time Series', 'Volatility Comparison', 
                          'Price Context', '', 'Regime Analysis', ''],
                'specs': [[{"secondary_y": True}, {"secondary_y": False}],
                         [{"secondary_y": False}, {"secondary_y": False}],
                         [{"colspan": 2, "secondary_y": False}, None]],
                'regime_row': 3
            }
        elif has_price and has_multiple_vol:
            # Price + multiple volatility measures
            return {
                'rows': 2, 'cols': 2,
                'titles': ['Volatility Time Series', 'Volatility Comparison', 'Price Context', ''],
                'specs': [[{"secondary_y": True}, {"secondary_y": False}],
                         [{"secondary_y": False}, {"secondary_y": False}]]
            }
        elif has_price:
            # Simple price + volatility layout
            return {
                'rows': 2, 'cols': 1,
                'titles': ['Volatility Time Series', 'Price Context'],
                'specs': [[{"secondary_y": True}], [{"secondary_y": False}]]
            }
        elif has_multiple_vol:
            # Multiple volatility measures only
            return {
                'rows': 1, 'cols': 2,
                'titles': ['Volatility Time Series', 'Volatility Comparison'],
                'specs': [[{"secondary_y": True}, {"secondary_y": False}]]
            }
        else:
            # Single volatility measure
            return {
                'rows': 1, 'cols': 1,
                'titles': ['Volatility Time Series'],
                'specs': [[{"secondary_y": True}]]
            }
    
    def _add_volatility_time_series(self, fig: go.Figure, row: int, col: int):
        """Add main volatility time series"""
        
        colors = ['#00D4FF', '#7B61FF', '#FF6B9D', '#00F5A0', '#FFB800']
        
        for i, vol_col in enumerate(self.volatility_columns):
            
            # Get clean data
            vol_data = self.data[vol_col].fillna(method='ffill')
            
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=vol_data,
                    mode='lines',
                    name=self._format_column_name(vol_col),
                    line=dict(
                        color=colors[i % len(colors)],
                        width=2 if i == 0 else 1.5
                    ),
                    hovertemplate=f"""
                    <b>{self._format_column_name(vol_col)}</b><br>
                    Time: %{{x}}<br>
                    Volatility: %{{y:.4f}}<br>
                    <extra></extra>
                    """
                ),
                row=row, col=col
            )
        
        # Add volatility percentiles if available
        if 'vol_percentile' in self.data.columns:
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=self.data['vol_percentile'],
                    mode='lines',
                    name='Vol Percentile',
                    line=dict(color='rgba(255, 255, 255, 0.3)', width=1, dash='dot'),
                    yaxis='y2',
                    hovertemplate="""
                    <b>Volatility Percentile</b><br>
                    Time: %{x}<br>
                    Percentile: %{y:.2%}<br>
                    <extra></extra>
                    """
                ),
                row=row, col=col, secondary_y=True
            )
    
    def _add_regime_highlighting(self, fig: go.Figure, row: int, col: int):
        """Add volatility regime background highlighting"""
        
        if 'vol_regime' not in self.data.columns:
            return
        
        # Define regime colors
        regime_colors = {
            'Low': 'rgba(0, 245, 160, 0.15)',    # Green for low vol
            'Medium': 'rgba(123, 97, 255, 0.1)',  # Purple for medium vol
            'High': 'rgba(255, 51, 102, 0.15)'    # Red for high vol
        }
        
        # Find regime change points
        regime_changes = self.data['vol_regime'] != self.data['vol_regime'].shift()
        change_points = self.data.loc[regime_changes, self.time_col].tolist()
        
        if not change_points:
            return
        
        # Add first point if needed
        if change_points[0] != self.data[self.time_col].iloc[0]:
            change_points.insert(0, self.data[self.time_col].iloc[0])
        
        # Add last point if needed
        if change_points[-1] != self.data[self.time_col].iloc[-1]:
            change_points.append(self.data[self.time_col].iloc[-1])
        
        # Add regime rectangles
        for i in range(len(change_points) - 1):
            start_time = change_points[i]
            end_time = change_points[i + 1]
            
            # Get regime for this period
            regime_mask = (self.data[self.time_col] >= start_time) & (self.data[self.time_col] < end_time)
            if regime_mask.any():
                regime = self.data.loc[regime_mask, 'vol_regime'].iloc[0]
                
                fig.add_vrect(
                    x0=start_time, x1=end_time,
                    fillcolor=regime_colors.get(regime, 'rgba(255, 255, 255, 0.05)'),
                    layer='below',
                    line_width=0,
                    row=row, col=col
                )
    
    def _add_price_context(self, fig: go.Figure, row: int, col: int):
        """Add price context for volatility analysis"""
        
        if not self.price_column:
            return
        
        fig.add_trace(
            go.Scatter(
                x=self.data[self.time_col],
                y=self.data[self.price_column],
                mode='lines',
                name=self._format_column_name(self.price_column),
                line=dict(color='#00F5A0', width=2),
                hovertemplate=f"""
                <b>Price</b><br>
                Time: %{{x}}<br>
                {self._format_column_name(self.price_column)}: %{{y:,.2f}}<br>
                <extra></extra>
                """
            ),
            row=row, col=col
        )
        
        # Add price moving averages for trend context
        if len(self.data) > 50:
            ma_20 = self.data[self.price_column].rolling(20).mean()
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=ma_20,
                    mode='lines',
                    name='MA(20)',
                    line=dict(color='rgba(0, 212, 255, 0.6)', width=1),
                    hovertemplate="""
                    <b>20-Period MA</b><br>
                    Time: %{x}<br>
                    MA: %{y:,.2f}<br>
                    <extra></extra>
                    """
                ),
                row=row, col=col
            )
    
    def _add_volatility_comparison(self, fig: go.Figure, row: int, col: int):
        """Add volatility measures comparison"""
        
        if len(self.volatility_columns) < 2:
            return
        
        # Create scatter plot of volatility measures
        primary_vol = self.volatility_columns[0]
        secondary_vol = self.volatility_columns[1]
        
        fig.add_trace(
            go.Scatter(
                x=self.data[primary_vol],
                y=self.data[secondary_vol],
                mode='markers',
                name=f'{self._format_column_name(secondary_vol)} vs {self._format_column_name(primary_vol)}',
                marker=dict(
                    color=self.data.index,
                    colorscale='Viridis',
                    size=6,
                    opacity=0.7,
                    colorbar=dict(title="Time")
                ),
                hovertemplate=f"""
                <b>Volatility Comparison</b><br>
                {self._format_column_name(primary_vol)}: %{{x:.4f}}<br>
                {self._format_column_name(secondary_vol)}: %{{y:.4f}}<br>
                <extra></extra>
                """
            ),
            row=row, col=col
        )
        
        # Add diagonal reference line
        min_val = min(self.data[primary_vol].min(), self.data[secondary_vol].min())
        max_val = max(self.data[primary_vol].max(), self.data[secondary_vol].max())
        
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode='lines',
                name='Perfect Correlation',
                line=dict(color='rgba(255, 255, 255, 0.4)', width=1, dash='dash'),
                showlegend=False
            ),
            row=row, col=col
        )
    
    def _add_regime_analysis(self, fig: go.Figure, row: int, col: int):
        """Add volatility regime analysis"""
        
        if 'vol_regime' not in self.data.columns:
            return
        
        # Calculate regime statistics
        regime_stats = self.data.groupby('vol_regime').agg({
            'vol_regime': 'count',
            self.volatility_columns[0]: ['mean', 'std']
        }).round(4)
        
        regimes = regime_stats.index.tolist()
        counts = regime_stats[('vol_regime', 'count')].tolist()
        
        fig.add_trace(
            go.Bar(
                x=regimes,
                y=counts,
                name='Regime Frequency',
                marker=dict(
                    color=['#00F5A0', '#7B61FF', '#FF3366'],
                    opacity=0.8
                ),
                hovertemplate="""
                <b>%{x} Volatility Regime</b><br>
                Count: %{y}<br>
                <extra></extra>
                """
            ),
            row=row, col=col
        )
    
    def _format_column_name(self, col_name: str) -> str:
        """Format column name for display"""
        formatted = col_name.replace('_', ' ').title()
        
        # Handle common abbreviations
        replacements = {
            'Vol': 'Volatility',
            'Garch': 'GARCH', 
            'Adaptive': 'Adaptive',
            'Rolling': 'Rolling'
        }
        
        for old, new in replacements.items():
            formatted = formatted.replace(old, new)
        
        return formatted
    
    def _apply_layout(self, fig: go.Figure, title: str, subplot_config: Dict):
        """Apply layout and styling"""
        
        fig.update_layout(
            title=dict(
                text=title,
                font=dict(size=24, color=self.theme_manager.get_text_color()),
                x=0.5
            ),
            plot_bgcolor=self.theme_manager.get_background_color(),
            paper_bgcolor=self.theme_manager.get_background_color(),
            font=dict(color=self.theme_manager.get_text_color()),
            showlegend=True,
            legend=dict(
                bgcolor='rgba(26, 31, 58, 0.8)',
                bordercolor=self.theme_manager.get_border_color(),
                borderwidth=1
            ),
            height=300 + (subplot_config['rows'] * 250)
        )
        
        # Update all axes
        fig.update_xaxes(
            gridcolor=self.theme_manager.get_grid_color(),
            gridwidth=1,
            tickfont=dict(color=self.theme_manager.get_text_color())
        )
        
        fig.update_yaxes(
            gridcolor=self.theme_manager.get_grid_color(),
            gridwidth=1,
            tickfont=dict(color=self.theme_manager.get_text_color())
        )
        
        # Update secondary y-axes if present
        if subplot_config.get('specs', [{}])[0].get('secondary_y'):
            fig.update_yaxes(
                secondary_y=True,
                tickfont=dict(color=self.theme_manager.get_text_color()),
                title_text="Percentile"
            )
    
    def get_chart_type(self) -> str:
        """Return chart type identifier"""
        return "volatility"
    
    def get_required_columns(self) -> List[str]:
        """Return required columns"""
        return [self.time_col] + self.volatility_columns
    
    def validate_data(self) -> bool:
        """Validate data for volatility visualization"""
        
        if self.data.empty:
            self.logger.warning("Empty dataset for volatility visualization")
            return False
        
        if not self.volatility_columns:
            self.logger.warning("No volatility columns found")
            return False
        
        return True