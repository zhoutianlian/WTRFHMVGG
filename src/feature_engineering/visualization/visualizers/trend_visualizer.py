"""
Trend Visualizer
================

Specialized visualizer for trend-following indicators and adaptive filters.
Handles KAMA, trend strength, direction indicators, and adaptive filtering.
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from typing import Dict, List, Any, Optional, Union, Tuple
import logging
from datetime import datetime

from ..core.base_visualizer import BaseVisualizer


class TrendVisualizer(BaseVisualizer):
    """
    Specialized visualizer for trend analysis features
    
    Features:
    - KAMA (Kaufman Adaptive Moving Average) with efficiency ratio
    - Trend strength and direction indicators
    - Adaptive filtering visualization
    - Trend regime detection and highlighting
    - Multi-timeframe trend analysis
    """
    
    def __init__(self, 
                 data: pd.DataFrame,
                 theme_manager,
                 interaction_manager,
                 time_col: str = 'time',
                 **kwargs):
        """Initialize trend visualizer with feature data"""
        
        super().__init__(data, theme_manager, interaction_manager, time_col)
        
        # Trend feature categories
        self.trend_categories = {
            'adaptive_ma': ['kama', 'adaptive_ma', 'kaufman'],
            'trend_strength': ['trend_strength', 'trend_power', 'directional_strength'],
            'trend_direction': ['trend_direction', 'trend_bias', 'directional_bias'],
            'trend_filter': ['trend_filter', 'adaptive_filter', 'noise_filter']
        }
        
        # Trend visualization configurations
        self.trend_configs = {
            'adaptive_ma': {
                'color': '#00F5A0',
                'width': 2,
                'style': 'solid'
            },
            'trend_strength': {
                'color': '#FFB800',
                'fill_area': True,
                'threshold_lines': [0.2, 0.8]
            },
            'trend_direction': {
                'color': '#7B61FF',
                'binary_colors': {'up': '#00F5A0', 'down': '#FF3366'},
                'center_line': 0
            },
            'trend_filter': {
                'color': '#00D4FF',
                'smooth': True,
                'alpha': 0.7
            }
        }
    
    def _prepare_data(self):
        """Prepare data for trend visualization"""
        super()._prepare_data()
        
        # Identify trend features by category
        self.trend_features = self._categorize_trend_features()
        
        # Calculate additional trend metrics
        if self.trend_features:
            self.trend_analysis = self._analyze_trend_characteristics()
        else:
            self.trend_analysis = {}
        
        self.logger.info(
            f"📈 Prepared trend visualization",
            trend_categories=list(self.trend_features.keys()),
            total_features=sum(len(features) for features in self.trend_features.values())
        )
    
    def _categorize_trend_features(self) -> Dict[str, List[str]]:
        """Categorize columns into trend feature types"""
        
        categorized = {category: [] for category in self.trend_categories.keys()}
        
        for col in self.data.columns:
            if col == self.time_col or not pd.api.types.is_numeric_dtype(self.data[col]):
                continue
                
            col_lower = col.lower()
            
            # Check each category
            for category, keywords in self.trend_categories.items():
                if any(keyword in col_lower for keyword in keywords):
                    categorized[category].append(col)
                    break
        
        # Remove empty categories
        return {k: v for k, v in categorized.items() if v}
    
    def _analyze_trend_characteristics(self) -> Dict[str, Dict]:
        """Analyze characteristics of trend features"""
        
        analysis = {}
        
        for category, features in self.trend_features.items():
            category_analysis = {}
            
            for feature in features:
                series = self.data[feature].dropna()
                
                if len(series) == 0:
                    continue
                
                feature_analysis = {
                    'mean': series.mean(),
                    'std': series.std(),
                    'trend_strength': self._calculate_trend_strength(series),
                    'regime_changes': self._detect_trend_regime_changes(series),
                    'efficiency_ratio': self._calculate_efficiency_ratio(series)
                }
                
                category_analysis[feature] = feature_analysis
            
            if category_analysis:
                analysis[category] = category_analysis
        
        return analysis
    
    def _calculate_trend_strength(self, series: pd.Series) -> float:
        """Calculate overall trend strength for a series"""
        
        if len(series) < 10:
            return 0.0
        
        # Calculate linear regression slope normalized by price range
        x = np.arange(len(series))
        slope = np.polyfit(x, series.values, 1)[0]
        price_range = series.max() - series.min()
        
        if price_range == 0:
            return 0.0
        
        normalized_slope = abs(slope) / (price_range / len(series))
        return min(normalized_slope, 1.0)
    
    def _detect_trend_regime_changes(self, series: pd.Series, window: int = 20) -> int:
        """Detect number of trend regime changes"""
        
        if len(series) < window * 2:
            return 0
        
        # Calculate rolling trend direction
        trend_directions = []
        for i in range(window, len(series) - window):
            before = series.iloc[i-window:i].mean()
            after = series.iloc[i:i+window].mean()
            trend_directions.append(1 if after > before else -1)
        
        # Count direction changes
        changes = 0
        for i in range(1, len(trend_directions)):
            if trend_directions[i] != trend_directions[i-1]:
                changes += 1
        
        return changes
    
    def _calculate_efficiency_ratio(self, series: pd.Series, period: int = 10) -> float:
        """Calculate Kaufman Efficiency Ratio for the series"""
        
        if len(series) < period + 1:
            return 0.0
        
        # Direction (net change over period)
        direction = abs(series.iloc[-1] - series.iloc[-period-1])
        
        # Volatility (sum of absolute changes)
        changes = series.diff().abs()
        volatility = changes.iloc[-period:].sum()
        
        if volatility == 0:
            return 0.0
        
        return direction / volatility
    
    def create_charts(self, title: Optional[str] = None, **kwargs) -> go.Figure:
        """
        Create trend analysis visualization charts
        
        Args:
            title: Optional title for the charts
            **kwargs: Additional configuration options
        """
        
        if not self.trend_features:
            # Create empty figure with message
            fig = go.Figure()
            fig.add_annotation(
                text="No trend features found for visualization",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16, color=self.theme_manager.get_text_color())
            )
            return fig
        
        # Determine layout based on available categories
        n_categories = len(self.trend_features)
        
        if n_categories == 1:
            rows, cols = 1, 1
        elif n_categories == 2:
            rows, cols = 2, 1
        elif n_categories <= 4:
            rows, cols = 2, 2
        else:
            rows, cols = 3, 2
        
        # Create subplot titles
        subplot_titles = []
        for category in list(self.trend_features.keys())[:rows*cols]:
            category_title = category.replace('_', ' ').title()
            subplot_titles.append(f"{category_title} Analysis")
        
        # Create subplots
        fig = make_subplots(
            rows=rows, cols=cols,
            subplot_titles=subplot_titles,
            vertical_spacing=0.1,
            horizontal_spacing=0.1
        )
        
        # Add charts for each category
        for i, (category, features) in enumerate(list(self.trend_features.items())[:rows*cols]):
            row = (i // cols) + 1
            col = (i % cols) + 1
            
            self._add_category_chart(fig, category, features, row, col)
        
        # Apply layout and styling
        self._apply_layout(fig, title or "Trend Analysis Dashboard", rows)
        
        return fig
    
    def _add_category_chart(self, fig: go.Figure, category: str, features: List[str], row: int, col: int):
        """Add chart for a specific trend category"""
        
        config = self.trend_configs.get(category, self.trend_configs['trend_filter'])
        
        if category == 'adaptive_ma':
            self._add_adaptive_ma_chart(fig, features, config, row, col)
        elif category == 'trend_strength':
            self._add_trend_strength_chart(fig, features, config, row, col)
        elif category == 'trend_direction':
            self._add_trend_direction_chart(fig, features, config, row, col)
        elif category == 'trend_filter':
            self._add_trend_filter_chart(fig, features, config, row, col)
        else:
            self._add_generic_trend_chart(fig, features, config, row, col)
    
    def _add_adaptive_ma_chart(self, fig: go.Figure, features: List[str], config: Dict, row: int, col: int):
        """Add adaptive moving average chart"""
        
        for i, feature in enumerate(features[:3]):  # Limit to 3 features per subplot
            y_data = self.data[feature].fillna(method='ffill')
            
            # Calculate efficiency ratio if available
            efficiency = None
            if feature in self.trend_analysis.get('adaptive_ma', {}):
                efficiency = self.trend_analysis['adaptive_ma'][feature].get('efficiency_ratio', 0)
            
            color = config['color']
            if i > 0:  # Use different colors for multiple features
                colors = ['#00F5A0', '#FFB800', '#7B61FF']
                color = colors[i % len(colors)]
            
            trace = go.Scatter(
                x=self.data[self.time_col],
                y=y_data,
                mode='lines',
                name=f"{feature.replace('_', ' ').title()}",
                line=dict(color=color, width=config['width']),
                hovertemplate=f"""
                <b>{feature.replace('_', ' ').title()}</b><br>
                Time: %{{x}}<br>
                Value: %{{y:.4f}}<br>
                {'Efficiency: ' + f'{efficiency:.3f}' if efficiency else ''}
                <extra></extra>
                """
            )
            
            fig.add_trace(trace, row=row, col=col)
    
    def _add_trend_strength_chart(self, fig: go.Figure, features: List[str], config: Dict, row: int, col: int):
        """Add trend strength chart with threshold lines"""
        
        for feature in features[:2]:  # Limit to 2 features
            y_data = self.data[feature].fillna(0)
            
            # Main trend strength line
            trace = go.Scatter(
                x=self.data[self.time_col],
                y=y_data,
                mode='lines',
                name=f"{feature.replace('_', ' ').title()}",
                line=dict(color=config['color'], width=2),
                fill='tonexty' if config.get('fill_area') else None,
                fillcolor=f"rgba(255, 184, 0, 0.1)",
                hovertemplate=f"""
                <b>Trend Strength</b><br>
                Time: %{{x}}<br>
                Strength: %{{y:.3f}}<br>
                <extra></extra>
                """
            )
            
            fig.add_trace(trace, row=row, col=col)
            
            # Add threshold lines
            for threshold in config.get('threshold_lines', []):
                fig.add_hline(
                    y=threshold, 
                    line_dash="dash", 
                    line_color="rgba(255, 255, 255, 0.3)",
                    row=row, col=col
                )
    
    def _add_trend_direction_chart(self, fig: go.Figure, features: List[str], config: Dict, row: int, col: int):
        """Add trend direction chart with binary coloring"""
        
        for feature in features[:2]:
            y_data = self.data[feature].fillna(0)
            
            # Create binary colored trace
            colors = []
            for val in y_data:
                if val > config.get('center_line', 0):
                    colors.append(config['binary_colors']['up'])
                else:
                    colors.append(config['binary_colors']['down'])
            
            trace = go.Scatter(
                x=self.data[self.time_col],
                y=y_data,
                mode='markers+lines',
                name=f"{feature.replace('_', ' ').title()}",
                line=dict(color=config['color'], width=2),
                marker=dict(
                    color=colors,
                    size=4,
                    opacity=0.8
                ),
                hovertemplate=f"""
                <b>Trend Direction</b><br>
                Time: %{{x}}<br>
                Direction: %{{y:.3f}}<br>
                <extra></extra>
                """
            )
            
            fig.add_trace(trace, row=row, col=col)
            
            # Add center line
            if 'center_line' in config:
                fig.add_hline(
                    y=config['center_line'], 
                    line_dash="dot", 
                    line_color="rgba(255, 255, 255, 0.5)",
                    row=row, col=col
                )
    
    def _add_trend_filter_chart(self, fig: go.Figure, features: List[str], config: Dict, row: int, col: int):
        """Add trend filter chart with smoothing"""
        
        for i, feature in enumerate(features[:3]):
            y_data = self.data[feature].fillna(method='ffill')
            
            # Apply smoothing if configured
            if config.get('smooth'):
                window = min(10, len(y_data) // 20)
                if window > 1:
                    y_data = y_data.rolling(window=window, center=True).mean().fillna(y_data)
            
            color = config['color']
            if i > 0:
                colors = ['#00D4FF', '#FF6B9D', '#7B61FF']
                color = colors[i % len(colors)]
            
            trace = go.Scatter(
                x=self.data[self.time_col],
                y=y_data,
                mode='lines',
                name=f"{feature.replace('_', ' ').title()}",
                line=dict(
                    color=color, 
                    width=2,
                    opacity=config.get('alpha', 1.0)
                ),
                hovertemplate=f"""
                <b>Trend Filter</b><br>
                Time: %{{x}}<br>
                Filtered Value: %{{y:.4f}}<br>
                <extra></extra>
                """
            )
            
            fig.add_trace(trace, row=row, col=col)
    
    def _add_generic_trend_chart(self, fig: go.Figure, features: List[str], config: Dict, row: int, col: int):
        """Add generic trend chart for uncategorized features"""
        
        for feature in features[:2]:
            y_data = self.data[feature].fillna(method='ffill')
            
            trace = go.Scatter(
                x=self.data[self.time_col],
                y=y_data,
                mode='lines',
                name=f"{feature.replace('_', ' ').title()}",
                line=dict(color=config['color'], width=2),
                hovertemplate=f"""
                <b>{feature.replace('_', ' ').title()}</b><br>
                Time: %{{x}}<br>
                Value: %{{y:.4f}}<br>
                <extra></extra>
                """
            )
            
            fig.add_trace(trace, row=row, col=col)
    
    def _apply_layout(self, fig: go.Figure, title: str, rows: int):
        """Apply layout and styling to the figure"""
        
        fig.update_layout(
            title=dict(
                text=title,
                font=dict(size=24, color=self.theme_manager.get_text_color()),
                x=0.5
            ),
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1,
                font=dict(color=self.theme_manager.get_text_color())
            ),
            plot_bgcolor=self.theme_manager.get_background_color(),
            paper_bgcolor=self.theme_manager.get_background_color(),
            font=dict(color=self.theme_manager.get_text_color()),
            height=300 + (rows * 350),
            margin=dict(t=100, b=50, l=60, r=50)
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
        
        # Update subplot titles
        fig.update_annotations(
            font=dict(size=14, color=self.theme_manager.get_text_color())
        )
    
    def get_chart_type(self) -> str:
        """Return the chart type identifier"""
        return "trend"
    
    def get_required_columns(self) -> List[str]:
        """Return required columns"""
        return [self.time_col]
    
    def validate_data(self) -> bool:
        """Validate that data is suitable for trend visualization"""
        
        if self.data.empty:
            self.logger.warning("Empty dataset for trend visualization")
            return False
        
        if self.time_col not in self.data.columns:
            self.logger.warning(f"Time column '{self.time_col}' not found")
            return False
        
        if not self.trend_features:
            self.logger.warning("No trend features found for visualization")
            return False
        
        return True