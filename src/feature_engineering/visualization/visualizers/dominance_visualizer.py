"""
Dominance Visualizer
====================

Market dominance visualization using the unified framework.
Refactored from the original dominance_visualizations.py to inherit from BaseVisualizer.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Any

from ..core.base_visualizer import BaseVisualizer


class DominanceVisualizer(BaseVisualizer):
    """
    Dominance visualization - refactored to use unified framework
    Visualizes market dominance and regime analysis
    """
    
    def __init__(self, data: pd.DataFrame, theme_manager, interaction_manager):
        """Initialize dominance visualizer"""
        super().__init__(data, theme_manager, interaction_manager)
        self.feature_name = "Market Dominance Analysis"
    
    def create_charts(self, title: Optional[str] = None, **kwargs) -> go.Figure:
        """
        Create dominance-specific visualizations
        
        Args:
            title: Optional title override
            **kwargs: Additional parameters
            
        Returns:
            Plotly figure with dominance visualizations
        """
        # Check required columns
        if not self.validate_required_columns(['time']):
            return self.create_empty_figure("Missing required time column for dominance visualization")
        
        # Create subplot structure
        fig = self.create_subplot_figure(
            rows=3,
            cols=1,
            subplot_titles=[
                'BTC Price with Market Dominance Coloring',
                'Dominance Score & Classification',
                'Market Regime Analysis'
            ],
            shared_xaxes=True,
            vertical_spacing=0.06,
            row_heights=[0.4, 0.3, 0.3]
        )
        
        # Row 1: Price with dominance context
        self._add_price_with_dominance(fig, row=1)
        
        # Row 2: Dominance metrics
        self._add_dominance_metrics(fig, row=2)
        
        # Row 3: Market regime analysis
        self._add_regime_analysis(fig, row=3)
        
        # Update layout
        fig.update_layout(
            title=self.format_title(title),
            height=900,
            showlegend=True
        )
        
        return fig
    
    def _add_price_with_dominance(self, fig: go.Figure, row: int):
        """Add price chart with dominance-based background coloring"""
        if 'price' in self.data.columns:
            self.add_price_trace(fig, row=row, col=1)
            
            # Add dominance background if available
            if 'dominance_class' in self.data.columns:
                self._add_dominance_background(fig, row)
        
        fig.update_yaxes(title_text="BTC Price ($)", row=row, col=1)
    
    def _add_dominance_background(self, fig: go.Figure, row: int):
        """Add background coloring based on dominance classification"""
        dominance_colors = {
            'bull': self.colors['success'],
            'bear': self.colors['danger'],
            'neutral': self.colors['warning']
        }
        
        # Add background rectangles for different dominance periods
        current_class = None
        start_time = None
        
        for idx, row_data in self.data.iterrows():
            dom_class = str(row_data.get('dominance_class', 'neutral')).lower()
            time_val = row_data[self.time_col]
            
            if dom_class != current_class:
                # End previous period
                if current_class is not None and start_time is not None:
                    fig.add_vrect(
                        x0=start_time, x1=time_val,
                        fillcolor=dominance_colors.get(current_class, dominance_colors['neutral']),
                        opacity=0.1,
                        layer="below",
                        line_width=0,
                        row=row, col=1
                    )
                
                # Start new period
                current_class = dom_class
                start_time = time_val
        
        # Handle the last period
        if current_class is not None and start_time is not None:
            fig.add_vrect(
                x0=start_time, x1=self.data[self.time_col].iloc[-1],
                fillcolor=dominance_colors.get(current_class, dominance_colors['neutral']),
                opacity=0.1,
                layer="below",
                line_width=0,
                row=row, col=1
            )
    
    def _add_dominance_metrics(self, fig: go.Figure, row: int):
        """Add dominance score and related metrics"""
        color_idx = 0
        
        # Main dominance score
        if 'dominance' in self.data.columns:
            self.add_feature_trace(
                fig, 'dominance', 'Dominance Score',
                color_index=color_idx, row=row, col=1
            )
            color_idx += 1
        
        # Dominance strength
        if 'dominance_strength' in self.data.columns:
            self.add_feature_trace(
                fig, 'dominance_strength', 'Dominance Strength',
                color_index=color_idx, row=row, col=1
            )
            color_idx += 1
        
        # Dominance momentum
        if 'dominance_momentum' in self.data.columns:
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=self.data['dominance_momentum'],
                    name='Dominance Momentum',
                    line=dict(color=self.series_colors[color_idx], width=1.5, dash='dot'),
                    yaxis='y2',
                    hovertemplate='<b>Dominance Momentum</b><br>Time: %{x}<br>Momentum: %{y:.3f}<extra></extra>'
                ),
                row=row, col=1
            )
        
        # Add horizontal line at zero
        fig.add_hline(y=0, line_dash="dash", line_color=self.colors['text_muted'], opacity=0.5, row=row, col=1)
        
        fig.update_yaxes(title_text="Dominance Score", row=row, col=1)
        fig.update_yaxes(title_text="Momentum", secondary_y=True, row=row, col=1)
    
    def _add_regime_analysis(self, fig: go.Figure, row: int):
        """Add market regime analysis"""
        color_idx = 0
        
        # Market regime indicators
        regime_features = [
            ('bull_time_ratio', 'Bull Time Ratio'),
            ('bear_time_ratio', 'Bear Time Ratio'),
            ('congestion_time_ratio', 'Congestion Time Ratio')
        ]
        
        for col_name, display_name in regime_features:
            if col_name in self.data.columns:
                self.add_feature_trace(
                    fig, col_name, display_name,
                    color_index=color_idx, row=row, col=1
                )
                color_idx += 1
        
        # Regime duration if available
        if 'regime_duration' in self.data.columns:
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=self.data['regime_duration'],
                    name='Regime Duration',
                    line=dict(color=self.series_colors[color_idx], width=2),
                    yaxis='y2',
                    hovertemplate='<b>Regime Duration</b><br>Time: %{x}<br>Duration: %{y:.0f} periods<extra></extra>'
                ),
                row=row, col=1
            )
        
        fig.update_yaxes(title_text="Time Ratio", row=row, col=1)
        fig.update_yaxes(title_text="Duration", secondary_y=True, row=row, col=1)