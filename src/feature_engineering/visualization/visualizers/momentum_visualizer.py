"""
Momentum Visualizer
===================

Specialized visualizer for momentum indicators including RSI, MACD, ROC dynamics,
and other momentum-based features with oscillator styling and signal detection.
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import logging

from ..core.base_visualizer import BaseVisualizer


class MomentumVisualizer(BaseVisualizer):
    """
    Specialized visualizer for momentum indicators
    
    Features:
    - Multi-panel oscillator layout
    - Momentum divergence detection
    - Overbought/oversold level highlighting  
    - Signal line overlays and crossovers
    - Velocity/acceleration visualization
    """
    
    def __init__(self, 
                 data: pd.DataFrame,
                 theme_manager,
                 interaction_manager,
                 time_col: str = 'time',
                 **kwargs):
        """Initialize momentum visualizer"""
        
        super().__init__(data, theme_manager, interaction_manager, time_col)
        
        # Momentum indicator patterns
        self.momentum_patterns = {
            'rsi': ['rsi', 'relative_strength'],
            'macd': ['macd', 'moving_average_convergence'],
            'stochastic': ['stoch', 'stochastic'],
            'roc': ['roc', 'rate_of_change', 'velocity', 'acceleration'],
            'momentum': ['momentum', 'mom'],
            'bin_momentum': ['bin_momentum']
        }
        
        # Oscillator bounds
        self.oscillator_bounds = {
            'rsi': {'min': 0, 'max': 100, 'overbought': 70, 'oversold': 30},
            'stoch': {'min': 0, 'max': 100, 'overbought': 80, 'oversold': 20},
            'macd': {'min': None, 'max': None, 'zero_line': True},
            'roc': {'min': None, 'max': None, 'zero_line': True}
        }
        
    def _prepare_data(self):
        """Prepare momentum data for visualization"""
        super()._prepare_data()
        
        # Categorize momentum indicators
        self.momentum_indicators = self._categorize_momentum_indicators()
        self.price_column = self._identify_price_column()
        
        # Calculate momentum signals and divergences
        self._calculate_momentum_signals()
        
        # Detect momentum regimes
        self._detect_momentum_regimes()
        
        self.logger.info(
            f"📊 Prepared momentum visualization",
            indicator_categories=len(self.momentum_indicators),
            total_indicators=sum(len(indicators) for indicators in self.momentum_indicators.values()),
            price_available=self.price_column is not None
        )
    
    def _categorize_momentum_indicators(self) -> Dict[str, List[str]]:
        """Categorize columns by momentum indicator type"""
        
        categorized = {category: [] for category in self.momentum_patterns.keys()}
        
        for col in self.data.columns:
            if col == self.time_col or not pd.api.types.is_numeric_dtype(self.data[col]):
                continue
            
            col_lower = col.lower()
            
            # Check each pattern category
            for category, patterns in self.momentum_patterns.items():
                if any(pattern in col_lower for pattern in patterns):
                    if not self.data[col].isna().all():
                        categorized[category].append(col)
                    break
        
        # Remove empty categories
        return {k: v for k, v in categorized.items() if v}
    
    def _identify_price_column(self) -> Optional[str]:
        """Identify price column for divergence analysis"""
        
        price_patterns = ['price', 'close', 'value']
        
        for col in self.data.columns:
            col_lower = col.lower()
            if any(pattern in col_lower for pattern in price_patterns):
                if pd.api.types.is_numeric_dtype(self.data[col]) and not self.data[col].isna().all():
                    return col
        
        return None
    
    def _calculate_momentum_signals(self):
        """Calculate momentum signals and crossovers"""
        
        # RSI signals
        if 'rsi' in self.momentum_indicators:
            for rsi_col in self.momentum_indicators['rsi']:
                rsi_data = self.data[rsi_col]
                self.data[f'{rsi_col}_overbought'] = (rsi_data >= 70).astype(int)
                self.data[f'{rsi_col}_oversold'] = (rsi_data <= 30).astype(int)
        
        # MACD signals
        if 'macd' in self.momentum_indicators:
            macd_cols = self.momentum_indicators['macd']
            macd_line = None
            signal_line = None
            
            # Find MACD line and signal line
            for col in macd_cols:
                col_lower = col.lower()
                if 'signal' in col_lower:
                    signal_line = col
                elif 'histogram' not in col_lower:
                    macd_line = col
            
            if macd_line and signal_line:
                self.data[f'macd_bullish'] = (
                    (self.data[macd_line] > self.data[signal_line]) & 
                    (self.data[macd_line].shift(1) <= self.data[signal_line].shift(1))
                ).astype(int)
                
                self.data[f'macd_bearish'] = (
                    (self.data[macd_line] < self.data[signal_line]) & 
                    (self.data[macd_line].shift(1) >= self.data[signal_line].shift(1))
                ).astype(int)
        
        # ROC zero crossovers
        if 'roc' in self.momentum_indicators:
            for roc_col in self.momentum_indicators['roc']:
                if 'velocity' in roc_col.lower() or 'roc' in roc_col.lower():
                    roc_data = self.data[roc_col]
                    self.data[f'{roc_col}_bullish'] = (
                        (roc_data > 0) & (roc_data.shift(1) <= 0)
                    ).astype(int)
                    self.data[f'{roc_col}_bearish'] = (
                        (roc_data < 0) & (roc_data.shift(1) >= 0)
                    ).astype(int)
    
    def _detect_momentum_regimes(self):
        """Detect momentum regimes based on multiple indicators"""
        
        if not self.momentum_indicators:
            return
        
        # Aggregate momentum score
        momentum_scores = []
        
        # RSI contribution
        if 'rsi' in self.momentum_indicators:
            for rsi_col in self.momentum_indicators['rsi']:
                rsi_normalized = (self.data[rsi_col] - 50) / 50  # -1 to 1
                momentum_scores.append(rsi_normalized)
        
        # MACD contribution
        if 'macd' in self.momentum_indicators:
            macd_cols = self.momentum_indicators['macd']
            for col in macd_cols:
                if 'histogram' not in col.lower():
                    macd_normalized = self.data[col] / (self.data[col].rolling(50).std() + 1e-8)
                    macd_normalized = np.clip(macd_normalized, -2, 2) / 2  # -1 to 1
                    momentum_scores.append(macd_normalized)
        
        if momentum_scores:
            # Average momentum score
            avg_momentum = pd.concat(momentum_scores, axis=1).mean(axis=1)
            
            self.data['momentum_regime'] = 'Neutral'
            self.data.loc[avg_momentum > 0.3, 'momentum_regime'] = 'Bullish'
            self.data.loc[avg_momentum < -0.3, 'momentum_regime'] = 'Bearish'
            
            # Regime strength
            self.data['momentum_strength'] = np.abs(avg_momentum)
    
    def create_charts(self, title: Optional[str] = None, **kwargs) -> go.Figure:
        """
        Create comprehensive momentum visualization
        
        Args:
            title: Optional title for the visualization
            **kwargs: Additional configuration
        """
        
        if not self.momentum_indicators:
            # Create empty figure with message
            fig = go.Figure()
            fig.add_annotation(
                text="No momentum indicators found for visualization",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16, color=self.theme_manager.get_text_color())
            )
            return fig
        
        # Determine subplot layout
        subplot_config = self._determine_subplot_layout()
        
        fig = make_subplots(
            rows=subplot_config['rows'],
            cols=1,
            subplot_titles=subplot_config['titles'],
            shared_xaxes=True,
            vertical_spacing=0.06,
            row_heights=subplot_config['row_heights']
        )
        
        current_row = 1
        
        # Add price context if available
        if self.price_column:
            self._add_price_context(fig, current_row)
            current_row += 1
        
        # Add RSI indicators
        if 'rsi' in self.momentum_indicators:
            self._add_rsi_indicators(fig, current_row)
            current_row += 1
        
        # Add MACD indicators
        if 'macd' in self.momentum_indicators:
            self._add_macd_indicators(fig, current_row)
            current_row += 1
        
        # Add ROC/Velocity indicators
        if 'roc' in self.momentum_indicators:
            self._add_roc_indicators(fig, current_row)
            current_row += 1
        
        # Add Stochastic indicators
        if 'stochastic' in self.momentum_indicators:
            self._add_stochastic_indicators(fig, current_row)
            current_row += 1
        
        # Add other momentum indicators
        remaining_indicators = {k: v for k, v in self.momentum_indicators.items() 
                              if k not in ['rsi', 'macd', 'roc', 'stochastic']}
        if remaining_indicators:
            self._add_other_momentum_indicators(fig, current_row, remaining_indicators)
        
        # Apply layout and styling
        self._apply_layout(fig, title or "Momentum Analysis", subplot_config)
        
        return fig
    
    def _determine_subplot_layout(self) -> Dict[str, Any]:
        """Determine optimal subplot layout"""
        
        subplot_count = 0
        titles = []
        row_heights = []
        
        # Price context
        if self.price_column:
            subplot_count += 1
            titles.append("Price Context")
            row_heights.append(0.3)
        
        # Individual indicator panels
        if 'rsi' in self.momentum_indicators:
            subplot_count += 1
            titles.append("RSI Oscillators")
            row_heights.append(0.2)
        
        if 'macd' in self.momentum_indicators:
            subplot_count += 1
            titles.append("MACD Indicators")
            row_heights.append(0.2)
        
        if 'roc' in self.momentum_indicators:
            subplot_count += 1
            titles.append("ROC Dynamics")
            row_heights.append(0.15)
        
        if 'stochastic' in self.momentum_indicators:
            subplot_count += 1
            titles.append("Stochastic Oscillators")
            row_heights.append(0.15)
        
        # Other momentum indicators
        remaining = set(self.momentum_indicators.keys()) - {'rsi', 'macd', 'roc', 'stochastic'}
        if remaining:
            subplot_count += 1
            titles.append("Other Momentum")
            row_heights.append(0.15)
        
        # Normalize row heights
        total_height = sum(row_heights)
        row_heights = [h / total_height for h in row_heights]
        
        return {
            'rows': subplot_count,
            'titles': titles,
            'row_heights': row_heights
        }
    
    def _add_price_context(self, fig: go.Figure, row: int):
        """Add price context with momentum regime highlighting"""
        
        # Price line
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
                Price: %{{y:,.2f}}<br>
                <extra></extra>
                """
            ),
            row=row, col=1
        )
        
        # Momentum regime highlighting
        if 'momentum_regime' in self.data.columns:
            self._add_momentum_regime_highlighting(fig, row)
        
        # Moving averages for trend context
        if len(self.data) > 50:
            ma_20 = self.data[self.price_column].rolling(20).mean()
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=ma_20,
                    mode='lines',
                    name='MA(20)',
                    line=dict(color='rgba(255, 255, 255, 0.5)', width=1),
                    hovertemplate="""<b>MA(20)</b><br>Time: %{x}<br>MA: %{y:,.2f}<extra></extra>"""
                ),
                row=row, col=1
            )
    
    def _add_rsi_indicators(self, fig: go.Figure, row: int):
        """Add RSI indicators with overbought/oversold levels"""
        
        colors = ['#00D4FF', '#7B61FF', '#FF6B9D']
        
        for i, rsi_col in enumerate(self.momentum_indicators['rsi']):
            
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=self.data[rsi_col],
                    mode='lines',
                    name=self._format_column_name(rsi_col),
                    line=dict(color=colors[i % len(colors)], width=2),
                    hovertemplate=f"""
                    <b>{self._format_column_name(rsi_col)}</b><br>
                    Time: %{{x}}<br>
                    RSI: %{{y:.1f}}<br>
                    <extra></extra>
                    """
                ),
                row=row, col=1
            )
        
        # Add overbought/oversold levels
        for level, color, name in [(70, '#FF3366', 'Overbought'), (30, '#00F5A0', 'Oversold')]:
            fig.add_hline(
                y=level, 
                line=dict(color=color, width=1, dash='dash'),
                annotation_text=name,
                annotation_position="right",
                row=row, col=1
            )
        
        # Add midline
        fig.add_hline(
            y=50,
            line=dict(color='rgba(255, 255, 255, 0.3)', width=1),
            row=row, col=1
        )
    
    def _add_macd_indicators(self, fig: go.Figure, row: int):
        """Add MACD indicators with signal line and histogram"""
        
        macd_line = None
        signal_line = None
        histogram = None
        
        # Identify MACD components
        for col in self.momentum_indicators['macd']:
            col_lower = col.lower()
            if 'signal' in col_lower:
                signal_line = col
            elif 'histogram' in col_lower:
                histogram = col
            else:
                macd_line = col
        
        # MACD line
        if macd_line:
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=self.data[macd_line],
                    mode='lines',
                    name='MACD',
                    line=dict(color='#00D4FF', width=2),
                    hovertemplate="""<b>MACD</b><br>Time: %{x}<br>MACD: %{y:.4f}<extra></extra>"""
                ),
                row=row, col=1
            )
        
        # Signal line
        if signal_line:
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=self.data[signal_line],
                    mode='lines',
                    name='Signal',
                    line=dict(color='#FF6B9D', width=1.5),
                    hovertemplate="""<b>Signal</b><br>Time: %{x}<br>Signal: %{y:.4f}<extra></extra>"""
                ),
                row=row, col=1
            )
        
        # Histogram
        if histogram:
            histogram_data = self.data[histogram]
            colors = ['#00F5A0' if x >= 0 else '#FF3366' for x in histogram_data]
            
            fig.add_trace(
                go.Bar(
                    x=self.data[self.time_col],
                    y=histogram_data,
                    name='Histogram',
                    marker=dict(color=colors, opacity=0.7),
                    hovertemplate="""<b>Histogram</b><br>Time: %{x}<br>Value: %{y:.4f}<extra></extra>"""
                ),
                row=row, col=1
            )
        
        # Zero line
        fig.add_hline(
            y=0,
            line=dict(color='rgba(255, 255, 255, 0.3)', width=1),
            row=row, col=1
        )
    
    def _add_roc_indicators(self, fig: go.Figure, row: int):
        """Add ROC/velocity/acceleration indicators"""
        
        colors = ['#FFB800', '#7B61FF', '#00F5A0']
        
        for i, roc_col in enumerate(self.momentum_indicators['roc']):
            
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=self.data[roc_col],
                    mode='lines',
                    name=self._format_column_name(roc_col),
                    line=dict(color=colors[i % len(colors)], width=1.5),
                    hovertemplate=f"""
                    <b>{self._format_column_name(roc_col)}</b><br>
                    Time: %{{x}}<br>
                    Value: %{{y:.4f}}<br>
                    <extra></extra>
                    """
                ),
                row=row, col=1
            )
        
        # Zero line
        fig.add_hline(
            y=0,
            line=dict(color='rgba(255, 255, 255, 0.3)', width=1),
            row=row, col=1
        )
    
    def _add_stochastic_indicators(self, fig: go.Figure, row: int):
        """Add stochastic oscillators"""
        
        colors = ['#00D4FF', '#7B61FF']
        
        for i, stoch_col in enumerate(self.momentum_indicators['stochastic']):
            
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=self.data[stoch_col],
                    mode='lines',
                    name=self._format_column_name(stoch_col),
                    line=dict(color=colors[i % len(colors)], width=2),
                    hovertemplate=f"""
                    <b>{self._format_column_name(stoch_col)}</b><br>
                    Time: %{{x}}<br>
                    Value: %{{y:.1f}}<br>
                    <extra></extra>
                    """
                ),
                row=row, col=1
            )
        
        # Overbought/oversold levels
        for level, color, name in [(80, '#FF3366', 'Overbought'), (20, '#00F5A0', 'Oversold')]:
            fig.add_hline(
                y=level,
                line=dict(color=color, width=1, dash='dash'),
                annotation_text=name,
                annotation_position="right",
                row=row, col=1
            )
    
    def _add_other_momentum_indicators(self, fig: go.Figure, row: int, indicators: Dict[str, List[str]]):
        """Add other momentum indicators"""
        
        colors = ['#FFB800', '#00F5A0', '#FF6B9D', '#3B82F6']
        color_idx = 0
        
        for category, cols in indicators.items():
            for col in cols:
                
                fig.add_trace(
                    go.Scatter(
                        x=self.data[self.time_col],
                        y=self.data[col],
                        mode='lines',
                        name=self._format_column_name(col),
                        line=dict(color=colors[color_idx % len(colors)], width=1.5),
                        hovertemplate=f"""
                        <b>{self._format_column_name(col)}</b><br>
                        Time: %{{x}}<br>
                        Value: %{{y:.3f}}<br>
                        <extra></extra>
                        """
                    ),
                    row=row, col=1
                )
                
                color_idx += 1
    
    def _add_momentum_regime_highlighting(self, fig: go.Figure, row: int):
        """Add momentum regime background highlighting"""
        
        if 'momentum_regime' not in self.data.columns:
            return
        
        regime_colors = {
            'Bullish': 'rgba(0, 245, 160, 0.1)',
            'Neutral': 'rgba(123, 97, 255, 0.05)',
            'Bearish': 'rgba(255, 51, 102, 0.1)'
        }
        
        # Find regime changes
        regime_changes = self.data['momentum_regime'] != self.data['momentum_regime'].shift()
        change_points = self.data.loc[regime_changes, self.time_col].tolist()
        
        if not change_points:
            return
        
        if change_points[0] != self.data[self.time_col].iloc[0]:
            change_points.insert(0, self.data[self.time_col].iloc[0])
        
        if change_points[-1] != self.data[self.time_col].iloc[-1]:
            change_points.append(self.data[self.time_col].iloc[-1])
        
        # Add regime rectangles
        for i in range(len(change_points) - 1):
            start_time = change_points[i]
            end_time = change_points[i + 1]
            
            regime_mask = (self.data[self.time_col] >= start_time) & (self.data[self.time_col] < end_time)
            if regime_mask.any():
                regime = self.data.loc[regime_mask, 'momentum_regime'].iloc[0]
                
                fig.add_vrect(
                    x0=start_time, x1=end_time,
                    fillcolor=regime_colors.get(regime, 'rgba(255, 255, 255, 0.02)'),
                    layer='below',
                    line_width=0,
                    row=row, col=1
                )
    
    def _format_column_name(self, col_name: str) -> str:
        """Format column name for display"""
        
        formatted = col_name.replace('_', ' ').title()
        
        replacements = {
            'Rsi': 'RSI',
            'Macd': 'MACD',
            'Stoch': 'Stochastic',
            'Roc': 'ROC',
            'Mom': 'Momentum',
            'Bin': 'Bin'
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
                borderwidth=1,
                y=1,
                yanchor='top'
            ),
            height=300 + (subplot_config['rows'] * 200)
        )
        
        # Update axes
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
        
        # Set y-axis ranges for oscillators
        if 'rsi' in self.momentum_indicators:
            fig.update_yaxes(range=[0, 100], row=2 if self.price_column else 1, col=1)
        
        if 'stochastic' in self.momentum_indicators:
            stoch_row = len([k for k in ['price', 'rsi', 'macd', 'roc'] if k in ['price'] or k in self.momentum_indicators]) + 1
            if stoch_row <= subplot_config['rows']:
                fig.update_yaxes(range=[0, 100], row=stoch_row, col=1)
    
    def get_chart_type(self) -> str:
        """Return chart type identifier"""
        return "momentum"
    
    def get_required_columns(self) -> List[str]:
        """Return required columns"""
        all_indicators = []
        for indicators in self.momentum_indicators.values():
            all_indicators.extend(indicators)
        return [self.time_col] + all_indicators
    
    def validate_data(self) -> bool:
        """Validate data for momentum visualization"""
        
        if self.data.empty:
            self.logger.warning("Empty dataset for momentum visualization")
            return False
        
        if not self.momentum_indicators:
            self.logger.warning("No momentum indicators found")
            return False
        
        return True