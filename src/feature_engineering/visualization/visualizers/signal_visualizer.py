"""
Signal Visualizer
=================

Trading signal visualization using the unified framework.
Refactored from the original signal_visualizations.py to inherit from BaseVisualizer.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Any

from ..core.base_visualizer import BaseVisualizer


class SignalVisualizer(BaseVisualizer):
    """
    Signal visualization - refactored to use unified framework
    Visualizes trading signals and related analysis
    """
    
    def __init__(self, data: pd.DataFrame, theme_manager, interaction_manager):
        """Initialize signal visualizer"""
        super().__init__(data, theme_manager, interaction_manager)
        self.feature_name = "Trading Signal Analysis"
    
    def create_charts(self, title: Optional[str] = None, **kwargs) -> go.Figure:
        """
        Create signal-specific visualizations
        
        Args:
            title: Optional title override
            **kwargs: Additional parameters
            
        Returns:
            Plotly figure with signal visualizations
        """
        # Check required columns
        if not self.validate_required_columns(['time']):
            return self.create_empty_figure("Missing required time column for signal visualization")
        
        # Create subplot structure
        fig = self.create_subplot_figure(
            rows=4,
            cols=1,
            subplot_titles=[
                'BTC Price with Trading Signals',
                'Signal Generation Components',
                'Signal Strength & Confidence',
                'Signal Performance Analysis'
            ],
            shared_xaxes=True,
            vertical_spacing=0.05,
            row_heights=[0.35, 0.25, 0.2, 0.2]
        )
        
        # Row 1: Price with signal markers
        self._add_price_with_signals(fig, row=1)
        
        # Row 2: Signal components
        self._add_signal_components(fig, row=2)
        
        # Row 3: Signal strength
        self._add_signal_strength(fig, row=3)
        
        # Row 4: Performance metrics
        self._add_performance_analysis(fig, row=4)
        
        # Update layout
        fig.update_layout(
            title=self.format_title(title),
            height=1000,
            showlegend=True
        )
        
        return fig
    
    def _add_price_with_signals(self, fig: go.Figure, row: int):
        """Add price chart with signal markers"""
        if 'price' in self.data.columns:
            self.add_price_trace(fig, row=row, col=1)
            
            # Add signal markers
            if 'signal_class' in self.data.columns:
                self._add_signal_markers(fig, row)
            
            # Add ceiling/bottom markers
            if 'hit_ceiling_bottom' in self.data.columns:
                self.add_marker_trace(
                    fig, 'hit_ceiling_bottom', 'Ceiling/Bottom',
                    marker_symbol='triangle-up', color_index=2, row=row, col=1
                )
            
            # Add reversal markers
            if 'reverse_ceiling_bottom' in self.data.columns:
                self.add_marker_trace(
                    fig, 'reverse_ceiling_bottom', 'Reversal Signal',
                    marker_symbol='star', color_index=3, row=row, col=1
                )
        
        fig.update_yaxes(title_text="BTC Price ($)", row=row, col=1)
    
    def _add_signal_markers(self, fig: go.Figure, row: int):
        """Add different signal class markers"""
        signal_colors = {
            'buy': self.colors['success'],
            'sell': self.colors['danger'],
            'hold': self.colors['warning']
        }
        
        for signal_class, color in signal_colors.items():
            signal_data = self.data[self.data['signal_class'].str.lower() == signal_class]
            if not signal_data.empty and 'price' in self.data.columns:
                fig.add_trace(
                    go.Scatter(
                        x=signal_data[self.time_col],
                        y=signal_data['price'],
                        mode='markers',
                        name=f'{signal_class.title()} Signal',
                        marker=dict(
                            color=color,
                            size=12,
                            symbol='circle',
                            line=dict(color='white', width=2)
                        ),
                        hovertemplate=f'<b>{signal_class.title()} Signal</b><br>Time: %{{x}}<br>Price: $%{{y:,.2f}}<extra></extra>'
                    ),
                    row=row, col=1
                )
    
    def _add_signal_components(self, fig: go.Figure, row: int):
        """Add signal generation components"""
        color_idx = 0
        
        # Beta calculation
        if 'diff_beta_8' in self.data.columns:
            self.add_feature_trace(
                fig, 'diff_beta_8', 'Diff Beta',
                color_index=color_idx, row=row, col=1
            )
            color_idx += 1
        
        # Dominance (if used in signals)
        if 'dominance' in self.data.columns:
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=self.data['dominance'],
                    name='Dominance',
                    line=dict(color=self.series_colors[color_idx], width=2),
                    yaxis='y2',
                    hovertemplate='<b>Dominance</b><br>Time: %{x}<br>Value: %{y:.3f}<extra></extra>'
                ),
                row=row, col=1
            )
        
        fig.update_yaxes(title_text="Beta", row=row, col=1)
        fig.update_yaxes(title_text="Dominance", secondary_y=True, row=row, col=1)
    
    def _add_signal_strength(self, fig: go.Figure, row: int):
        """Add signal strength and confidence metrics"""
        color_idx = 0
        
        # Signal strength
        if 'signal_strength' in self.data.columns:
            self.add_feature_trace(
                fig, 'signal_strength', 'Signal Strength',
                color_index=color_idx, row=row, col=1
            )
            color_idx += 1
        
        # Signal confidence
        if 'signal_confidence' in self.data.columns:
            self.add_feature_trace(
                fig, 'signal_confidence', 'Signal Confidence',
                color_index=color_idx, row=row, col=1
            )
            color_idx += 1
        
        # Signal quality
        if 'signal_quality' in self.data.columns:
            self.add_feature_trace(
                fig, 'signal_quality', 'Signal Quality',
                color_index=color_idx, row=row, col=1
            )
        
        fig.update_yaxes(title_text="Signal Metrics", row=row, col=1)
    
    def _add_performance_analysis(self, fig: go.Figure, row: int):
        """Add signal performance analysis"""
        color_idx = 0
        
        # Signal consistency
        if 'signal_consistency' in self.data.columns:
            self.add_feature_trace(
                fig, 'signal_consistency', 'Signal Consistency',
                color_index=color_idx, row=row, col=1
            )
            color_idx += 1
        
        # Signal profitability (if available)
        if 'signal_profitability' in self.data.columns:
            self.add_feature_trace(
                fig, 'signal_profitability', 'Signal Profitability',
                color_index=color_idx, row=row, col=1
            )
        
        fig.update_yaxes(title_text="Performance Metrics", row=row, col=1)