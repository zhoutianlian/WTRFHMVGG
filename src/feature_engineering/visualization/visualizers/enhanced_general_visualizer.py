"""
Enhanced General Features Visualizer

This visualizer provides comprehensive dashboard views combining multiple feature categories
for holistic market analysis and feature overview.
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
from datetime import datetime, timedelta

from ..core.base_visualizer import BaseVisualizer
from ..core.theme_manager import UnifiedThemeManager


class EnhancedGeneralVisualizer(BaseVisualizer):
    """Enhanced general visualizer for comprehensive feature overview"""
    
    def __init__(self, db_manager, theme_manager: Optional[UnifiedThemeManager] = None):
        super().__init__(db_manager, theme_manager)
        self.feature_type = "general"
        self.title_prefix = "Bitcoin Features Overview"
        
        # Feature category configurations
        self.category_configs = {
            'price': {'color': '#FFD700', 'table': 'btc_processed_data', 'columns': ['price']},
            'rpn': {'color': '#FF6B6B', 'table': 'btc_features_rpn', 'columns': ['risk_priority_number', 'lld_cwt_kf']},
            'binning': {'color': '#4ECDC4', 'table': 'btc_features_bin', 'columns': ['bin_index', 'bin_momentum']},
            'dominance': {'color': '#45B7D1', 'table': 'btc_features_dominance', 'columns': ['dominance', 'dominance_class']},
            'signals': {'color': '#96CEB4', 'table': 'btc_features_signals', 'columns': ['signal_class', 'signal_l1']},
            'advanced': {'color': '#FECA57', 'table': 'btc_features_advanced', 'columns': ['vol_adaptive', 'rsi']}
        }
    
    def create_overview_dashboard(self, duration_months: Optional[int] = None) -> go.Figure:
        """Create comprehensive overview dashboard with all feature categories"""
        
        # Create 4x2 subplot grid
        fig = make_subplots(
            rows=4, cols=2,
            subplot_titles=[
                'Price Action & Volume', 'Risk Priority Number (RPN)',
                'Market Binning Classification', 'Market Dominance Regime',
                'Trading Signals Overview', 'Volatility & Advanced Metrics',
                'Feature Correlation Matrix', 'System Performance Metrics'
            ],
            specs=[
                [{"secondary_y": True}, {"secondary_y": True}],
                [{"secondary_y": False}, {"secondary_y": False}],
                [{"secondary_y": False}, {"secondary_y": True}],
                [{"type": "heatmap"}, {"secondary_y": False}]
            ],
            vertical_spacing=0.08,
            horizontal_spacing=0.1
        )
        
        # Load data from all categories
        data = self._load_comprehensive_data(duration_months)
        
        if not data or all(df.empty for df in data.values()):
            return self._create_empty_overview_chart()
        
        # 1. Price Action & Volume (Row 1, Col 1)
        self._add_price_overview(fig, data.get('price'), row=1, col=1)
        
        # 2. Risk Priority Number (Row 1, Col 2)
        self._add_rpn_overview(fig, data.get('rpn'), row=1, col=2)
        
        # 3. Market Binning (Row 2, Col 1)
        self._add_binning_overview(fig, data.get('binning'), row=2, col=1)
        
        # 4. Market Dominance (Row 2, Col 2)
        self._add_dominance_overview(fig, data.get('dominance'), row=2, col=2)
        
        # 5. Trading Signals (Row 3, Col 1)
        self._add_signals_overview(fig, data.get('signals'), row=3, col=1)
        
        # 6. Volatility & Advanced Metrics (Row 3, Col 2)
        self._add_advanced_overview(fig, data.get('advanced'), row=3, col=2)
        
        # 7. Feature Correlation Matrix (Row 4, Col 1)
        self._add_correlation_matrix(fig, data, row=4, col=1)
        
        # 8. System Performance (Row 4, Col 2)
        self._add_performance_metrics(fig, data, row=4, col=2)
        
        # Update layout with enhanced styling
        fig.update_layout(
            title=dict(
                text=f"{self.title_prefix} - Comprehensive Dashboard",
                x=0.5,
                font=dict(size=24, color=self.theme.colors['text_primary'])
            ),
            height=1600,  # Taller to accommodate 4 rows
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=-0.02,
                xanchor="center",
                x=0.5
            )
        )
        
        # Apply theme
        self.theme.apply_to_figure(fig)
        
        return fig
    
    def _load_comprehensive_data(self, duration_months: Optional[int]) -> Dict[str, pd.DataFrame]:
        """Load data from all feature categories"""
        
        end_time = datetime.now()
        start_time = end_time - timedelta(days=duration_months * 30 if duration_months else 365)
        
        data = {}
        
        for category, config in self.category_configs.items():
            try:
                df = self.db.get_data_range(config['table'], start_time, end_time)
                if not df.empty:
                    data[category] = df
                else:
                    self.logger.warning(f"No data available for {category} features")
                    data[category] = pd.DataFrame()
            except Exception as e:
                self.logger.error(f"Failed to load {category} data: {e}")
                data[category] = pd.DataFrame()
        
        return data
    
    def _add_price_overview(self, fig: go.Figure, price_data: pd.DataFrame, row: int, col: int):
        """Add price overview to subplot"""
        if price_data.empty:
            return
        
        # Price candlestick or line
        if 'open' in price_data.columns and 'high' in price_data.columns:
            fig.add_trace(
                go.Candlestick(
                    x=price_data['time'],
                    open=price_data['open'],
                    high=price_data['high'],
                    low=price_data['low'],
                    close=price_data['price'],
                    name="BTC Price",
                    increasing_line_color=self.theme.colors['bullish'],
                    decreasing_line_color=self.theme.colors['bearish']
                ),
                row=row, col=col
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=price_data['time'],
                    y=price_data['price'],
                    mode='lines',
                    name='BTC Price',
                    line=dict(color=self.category_configs['price']['color'], width=2)
                ),
                row=row, col=col
            )
        
        # Volume if available
        if 'volume' in price_data.columns:
            fig.add_trace(
                go.Bar(
                    x=price_data['time'],
                    y=price_data['volume'],
                    name='Volume',
                    marker_color=self.theme.colors['accent_secondary'],
                    opacity=0.3,
                    yaxis='y2'
                ),
                row=row, col=col, secondary_y=True
            )
    
    def _add_rpn_overview(self, fig: go.Figure, rpn_data: pd.DataFrame, row: int, col: int):
        """Add RPN overview to subplot"""
        if rpn_data.empty:
            return
        
        # Risk Priority Number
        if 'risk_priority_number' in rpn_data.columns:
            fig.add_trace(
                go.Scatter(
                    x=rpn_data['time'],
                    y=rpn_data['risk_priority_number'],
                    mode='lines',
                    name='Risk Priority Number',
                    line=dict(color=self.category_configs['rpn']['color'], width=2)
                ),
                row=row, col=col
            )
        
        # Liquidation differential if available
        if 'lld_cwt_kf' in rpn_data.columns:
            fig.add_trace(
                go.Scatter(
                    x=rpn_data['time'],
                    y=rpn_data['lld_cwt_kf'],
                    mode='lines',
                    name='Liquidation Differential',
                    line=dict(color=self.theme.colors['accent_primary'], width=1),
                    yaxis='y2'
                ),
                row=row, col=col, secondary_y=True
            )
    
    def _add_binning_overview(self, fig: go.Figure, binning_data: pd.DataFrame, row: int, col: int):
        """Add binning overview to subplot"""
        if binning_data.empty or 'bin_index' not in binning_data.columns:
            return
        
        # Create bin index heatmap-style visualization
        bin_colors = self._generate_bin_colors(binning_data['bin_index'])
        
        fig.add_trace(
            go.Scatter(
                x=binning_data['time'],
                y=binning_data['bin_index'],
                mode='markers+lines',
                name='Market Bin',
                marker=dict(
                    color=bin_colors,
                    colorscale='RdYlGn_r',
                    size=8,
                    showscale=False
                ),
                line=dict(color=self.category_configs['binning']['color'], width=1)
            ),
            row=row, col=col
        )
        
        # Add bin momentum if available
        if 'bin_momentum' in binning_data.columns:
            fig.add_trace(
                go.Bar(
                    x=binning_data['time'],
                    y=binning_data['bin_momentum'],
                    name='Bin Momentum',
                    marker_color=self.theme.colors['accent_secondary'],
                    opacity=0.5
                ),
                row=row, col=col
            )
    
    def _add_dominance_overview(self, fig: go.Figure, dominance_data: pd.DataFrame, row: int, col: int):
        """Add dominance overview to subplot"""
        if dominance_data.empty:
            return
        
        if 'dominance' in dominance_data.columns:
            # Color dominance by regime
            regime_colors = dominance_data.get('dominance_class', 'Neutral').map({
                'Bull': self.theme.colors['bullish'],
                'Bear': self.theme.colors['bearish'],
                'Congestion': self.theme.colors['neutral']
            }).fillna(self.theme.colors['neutral'])
            
            fig.add_trace(
                go.Scatter(
                    x=dominance_data['time'],
                    y=dominance_data['dominance'],
                    mode='markers+lines',
                    name='Market Dominance',
                    marker=dict(
                        color=regime_colors,
                        size=6
                    ),
                    line=dict(color=self.category_configs['dominance']['color'], width=1)
                ),
                row=row, col=col
            )
    
    def _add_signals_overview(self, fig: go.Figure, signals_data: pd.DataFrame, row: int, col: int):
        """Add signals overview to subplot"""
        if signals_data.empty:
            return
        
        # Signal distribution pie chart would be ideal, but we'll use scatter
        if 'signal_l1' in signals_data.columns:
            fig.add_trace(
                go.Scatter(
                    x=signals_data['time'],
                    y=signals_data['signal_l1'],
                    mode='markers+lines',
                    name='L1 Signals',
                    line=dict(color=self.category_configs['signals']['color'], width=2)
                ),
                row=row, col=col
            )
        
        # Add signal class indicators if available
        if 'signal_class' in signals_data.columns:
            signal_numeric = signals_data['signal_class'].map({
                'Strong_Buy': 2,
                'Buy': 1,
                'Neutral': 0,
                'Sell': -1,
                'Strong_Sell': -2
            }).fillna(0)
            
            fig.add_trace(
                go.Bar(
                    x=signals_data['time'],
                    y=signal_numeric,
                    name='Signal Strength',
                    marker=dict(
                        color=signal_numeric,
                        colorscale='RdYlGn',
                        cmin=-2,
                        cmax=2
                    )
                ),
                row=row, col=col
            )
    
    def _add_advanced_overview(self, fig: go.Figure, advanced_data: pd.DataFrame, row: int, col: int):
        """Add advanced metrics overview to subplot"""
        if advanced_data.empty:
            return
        
        # Volatility metrics
        volatility_cols = [col for col in advanced_data.columns if 'vol' in col.lower()]
        for col in volatility_cols[:2]:  # Limit to 2 for readability
            fig.add_trace(
                go.Scatter(
                    x=advanced_data['time'],
                    y=advanced_data[col],
                    mode='lines',
                    name=col.replace('_', ' ').title(),
                    line=dict(width=1)
                ),
                row=row, col=col
            )
        
        # RSI if available
        if 'rsi' in advanced_data.columns:
            fig.add_trace(
                go.Scatter(
                    x=advanced_data['time'],
                    y=advanced_data['rsi'],
                    mode='lines',
                    name='RSI',
                    line=dict(color=self.theme.colors['accent_primary'], width=1),
                    yaxis='y2'
                ),
                row=row, col=col, secondary_y=True
            )
    
    def _add_correlation_matrix(self, fig: go.Figure, data: Dict[str, pd.DataFrame], row: int, col: int):
        """Add feature correlation matrix heatmap"""
        
        # Collect key features for correlation analysis
        correlation_features = {}
        
        for category, df in data.items():
            if df.empty:
                continue
                
            if category == 'price' and 'price' in df.columns:
                correlation_features['price'] = df.set_index('time')['price']
            elif category == 'rpn' and 'risk_priority_number' in df.columns:
                correlation_features['rpn'] = df.set_index('time')['risk_priority_number']
            elif category == 'binning' and 'bin_index' in df.columns:
                correlation_features['bin_index'] = df.set_index('time')['bin_index']
            elif category == 'dominance' and 'dominance' in df.columns:
                correlation_features['dominance'] = df.set_index('time')['dominance']
            elif category == 'advanced':
                if 'vol_adaptive' in df.columns:
                    correlation_features['volatility'] = df.set_index('time')['vol_adaptive']
                if 'rsi' in df.columns:
                    correlation_features['rsi'] = df.set_index('time')['rsi']
        
        if len(correlation_features) < 2:
            return
        
        # Create correlation DataFrame
        corr_df = pd.DataFrame(correlation_features).corr()
        
        fig.add_trace(
            go.Heatmap(
                z=corr_df.values,
                x=corr_df.columns,
                y=corr_df.columns,
                colorscale='RdBu_r',
                zmid=0,
                name='Feature Correlation',
                showscale=True,
                colorbar=dict(title="Correlation")
            ),
            row=row, col=col
        )
    
    def _add_performance_metrics(self, fig: go.Figure, data: Dict[str, pd.DataFrame], row: int, col: int):
        """Add system performance metrics"""
        
        # Calculate data availability metrics
        categories = []
        record_counts = []
        data_coverage = []
        
        for category, df in data.items():
            if not df.empty:
                categories.append(category.title())
                record_counts.append(len(df))
                
                # Calculate data coverage (percentage of expected data points)
                if 'time' in df.columns:
                    time_range = (df['time'].max() - df['time'].min()).total_seconds() / 3600  # hours
                    expected_points = int(time_range)  # Assuming hourly data
                    coverage = min(100, (len(df) / max(expected_points, 1)) * 100)
                else:
                    coverage = 100
                data_coverage.append(coverage)
        
        if not categories:
            return
        
        # Create performance bar chart
        fig.add_trace(
            go.Bar(
                x=categories,
                y=record_counts,
                name='Record Count',
                marker_color=self.theme.colors['accent_primary'],
                text=[f"{count:,}" for count in record_counts],
                textposition='auto'
            ),
            row=row, col=col
        )
        
        # Add data coverage on secondary y-axis
        fig.add_trace(
            go.Scatter(
                x=categories,
                y=data_coverage,
                mode='lines+markers',
                name='Data Coverage %',
                line=dict(color=self.theme.colors['warning'], width=3),
                marker=dict(size=8),
                yaxis='y2'
            ),
            row=row, col=col, secondary_y=True
        )
    
    def _generate_bin_colors(self, bin_indices: pd.Series) -> List[str]:
        """Generate colors for bin indices"""
        # Map bin indices to colors (0-8 bins typically)
        color_map = {
            0: '#FF4444',  # Extreme bearish
            1: '#FF6666',
            2: '#FF8888',
            3: '#FFAA88',
            4: '#FFDD88',  # Neutral
            5: '#DDFF88',
            6: '#AAFF88',
            7: '#66FF88',
            8: '#44FF88'   # Extreme bullish
        }
        
        return [color_map.get(int(bin_idx), '#DDDDDD') for bin_idx in bin_indices.fillna(4)]
    
    def _create_empty_overview_chart(self) -> go.Figure:
        """Create empty overview chart when no data is available"""
        
        fig = go.Figure()
        
        fig.add_annotation(
            text="No comprehensive data available for overview dashboard",
            x=0.5, y=0.5,
            xref='paper', yref='paper',
            showarrow=False,
            font=dict(size=16, color=self.theme.colors['text_secondary'])
        )
        
        fig.update_layout(
            title=f"{self.title_prefix} - No Data Available",
            height=600,
            showlegend=False
        )
        
        self.theme.apply_to_figure(fig)
        return fig
    
    def create_feature_distribution_analysis(self, duration_months: Optional[int] = 3) -> go.Figure:
        """Create feature distribution analysis charts"""
        
        data = self._load_comprehensive_data(duration_months)
        
        fig = make_subplots(
            rows=2, cols=3,
            subplot_titles=[
                'Price Distribution', 'RPN Distribution', 'Bin Distribution',
                'Signal Distribution', 'Volatility Distribution', 'Feature Density'
            ],
            specs=[[{"type": "histogram"}, {"type": "histogram"}, {"type": "histogram"}],
                   [{"type": "histogram"}, {"type": "histogram"}, {"type": "histogram"}]]
        )
        
        # Add distributions for key features
        distributions = [
            ('price', 'price', 1, 1),
            ('rpn', 'risk_priority_number', 1, 2),
            ('binning', 'bin_index', 1, 3),
            ('signals', 'signal_l1', 2, 1),
            ('advanced', 'vol_adaptive', 2, 2)
        ]
        
        for category, column, row, col in distributions:
            if category in data and not data[category].empty and column in data[category].columns:
                fig.add_trace(
                    go.Histogram(
                        x=data[category][column],
                        name=f"{category.title()} {column}",
                        marker_color=self.category_configs.get(category, {}).get('color', '#888888'),
                        opacity=0.7,
                        nbinsx=50
                    ),
                    row=row, col=col
                )
        
        # Feature density overview (last subplot)
        self._add_feature_density_overview(fig, data, 2, 3)
        
        fig.update_layout(
            title="Feature Distribution Analysis",
            height=800,
            showlegend=True
        )
        
        self.theme.apply_to_figure(fig)
        return fig
    
    def _add_feature_density_overview(self, fig: go.Figure, data: Dict[str, pd.DataFrame], row: int, col: int):
        """Add feature density overview to subplot"""
        
        # Calculate feature density (non-null values per time period)
        densities = []
        categories = []
        
        for category, df in data.items():
            if not df.empty and 'time' in df.columns:
                # Calculate density as percentage of non-null values
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 1:  # Exclude time column
                    density = (df[numeric_cols].count().sum() / (len(df) * len(numeric_cols))) * 100
                    densities.append(density)
                    categories.append(category.title())
        
        if densities:
            fig.add_trace(
                go.Bar(
                    x=categories,
                    y=densities,
                    name='Feature Density %',
                    marker_color=[self.category_configs.get(cat.lower(), {}).get('color', '#888888') for cat in categories],
                    text=[f"{d:.1f}%" for d in densities],
                    textposition='auto'
                ),
                row=row, col=col
            )