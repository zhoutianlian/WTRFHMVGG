"""
PLIE Visualizer
===============

Pure Liquidation-driven Impact Echo (PLIE) visualization using the unified framework.
Provides comprehensive visualization of PLIE market impact analysis including:
- PLIE signals and predictions
- Market pressure analysis
- Kalman-filtered trends  
- Signal level analysis
- Market state transitions
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Any

from ..core.base_visualizer import BaseVisualizer


class PLIEVisualizer(BaseVisualizer):
    """
    PLIE visualization for Pure Liquidation-driven Impact Echo analysis
    Provides comprehensive market impact visualization with advanced filtering
    """
    
    def __init__(self, data: pd.DataFrame, theme_manager, interaction_manager):
        """Initialize PLIE visualizer"""
        super().__init__(data, theme_manager, interaction_manager)
        self.feature_name = "Pure Liquidation-driven Impact Echo (PLIE) Analysis"
    
    def create_charts(self, title: Optional[str] = None, **kwargs) -> go.Figure:
        """
        Create PLIE-specific visualizations
        
        Args:
            title: Optional title override
            **kwargs: Additional parameters
            
        Returns:
            Plotly figure with PLIE visualizations
        """
        # Check required columns
        if not self.validate_required_columns(['time']):
            return self.create_empty_figure("Missing required time column for PLIE visualization")
        
        # Create subplot structure
        fig = self.create_subplot_figure(
            rows=5,
            cols=1,
            subplot_titles=[
                'BTC Price with PLIE Signal Levels',
                'PLIE Impact Analysis (Real vs Predicted)', 
                'Kalman-Filtered PLIE Trends',
                'Market Pressure Components',
                'PLIE Signal Level Classification'
            ],
            shared_xaxes=True,
            vertical_spacing=0.04,
            row_heights=[0.25, 0.2, 0.2, 0.2, 0.15]
        )
        
        # Row 1: Price with PLIE signal levels
        self._add_price_with_plie_signals(fig, row=1)
        
        # Row 2: PLIE impact analysis
        self._add_plie_impact_analysis(fig, row=2)
        
        # Row 3: Kalman-filtered trends
        self._add_kalman_filtered_trends(fig, row=3)
        
        # Row 4: Market pressure analysis
        self._add_market_pressure_analysis(fig, row=4)
        
        # Row 5: Signal level classification
        self._add_signal_level_analysis(fig, row=5)
        
        # Update layout
        fig.update_layout(
            title=self.format_title(title),
            height=1200,
            showlegend=True
        )
        
        return fig
    
    def _add_price_with_plie_signals(self, fig: go.Figure, row: int):
        """Add price chart with PLIE signal level background coloring"""
        if 'price' in self.data.columns:
            # Add price trace
            self.add_price_trace(fig, row=row, col=1)
            
            # Add PLIE signal level background coloring
            if 'plie_level' in self.data.columns:
                self._add_plie_level_background(fig, row)
    
    def _add_plie_level_background(self, fig: go.Figure, row: int):
        """Add background coloring based on PLIE signal levels"""
        if 'plie_level' in self.data.columns:
            # Define signal level colors
            level_colors = {
                -2: 'rgba(255, 0, 0, 0.1)',    # Strong bearish (red)
                -1: 'rgba(255, 165, 0, 0.1)',  # Moderate bearish (orange)
                 0: 'rgba(128, 128, 128, 0.05)', # Neutral (gray)
                 1: 'rgba(0, 255, 0, 0.1)',    # Moderate bullish (green)
                 2: 'rgba(0, 128, 0, 0.1)'     # Strong bullish (dark green)
            }
            
            # Create background shapes for different signal levels
            current_level = None
            start_time = None
            
            for i, (time, level) in enumerate(zip(self.data['time'], self.data['plie_level'])):
                if pd.isna(level):
                    continue
                    
                level = int(level)
                
                if current_level != level:
                    # End previous region
                    if current_level is not None and start_time is not None:
                        fig.add_shape(
                            type="rect",
                            x0=start_time,
                            x1=time,
                            y0=0,
                            y1=1,
                            xref=f"x{row}",
                            yref=f"y{row} domain",
                            fillcolor=level_colors.get(current_level, 'rgba(128, 128, 128, 0.05)'),
                            line=dict(width=0),
                            layer="below"
                        )
                    
                    # Start new region
                    current_level = level
                    start_time = time
            
            # End final region
            if current_level is not None and start_time is not None:
                fig.add_shape(
                    type="rect",
                    x0=start_time,
                    x1=self.data['time'].iloc[-1],
                    y0=0,
                    y1=1,
                    xref=f"x{row}",
                    yref=f"y{row} domain",
                    fillcolor=level_colors.get(current_level, 'rgba(128, 128, 128, 0.05)'),
                    line=dict(width=0),
                    layer="below"
                )
    
    def _add_plie_impact_analysis(self, fig: go.Figure, row: int):
        """Add PLIE real vs predicted impact comparison"""
        if 'PLIE_real' in self.data.columns:
            fig.add_trace(
                go.Scatter(
                    x=self.data['time'],
                    y=self.data['PLIE_real'],
                    mode='lines',
                    name='PLIE Real Impact',
                    line=dict(color='#1f77b4', width=1.5),
                    opacity=0.8
                ),
                row=row, col=1
            )
        
        if 'PLIE' in self.data.columns:
            fig.add_trace(
                go.Scatter(
                    x=self.data['time'],
                    y=self.data['PLIE'],
                    mode='lines',
                    name='PLIE Predicted Impact',
                    line=dict(color='#ff7f0e', width=1.5, dash='dash'),
                    opacity=0.8
                ),
                row=row, col=1
            )
        
        # Add zero line
        fig.add_hline(
            y=0, 
            line_dash="dot", 
            line_color="gray",
            opacity=0.5,
            row=row, col=1
        )
        
        fig.update_yaxes(title_text="Impact Magnitude", row=row, col=1)
    
    def _add_kalman_filtered_trends(self, fig: go.Figure, row: int):
        """Add Kalman-filtered PLIE trend analysis"""
        if 'PLIE_kalman' in self.data.columns:
            fig.add_trace(
                go.Scatter(
                    x=self.data['time'],
                    y=self.data['PLIE_kalman'],
                    mode='lines',
                    name='PLIE Kalman Filtered',
                    line=dict(color='#2ca02c', width=2),
                    opacity=0.9
                ),
                row=row, col=1
            )
        
        if 'PLIE_real_kalman' in self.data.columns:
            fig.add_trace(
                go.Scatter(
                    x=self.data['time'],
                    y=self.data['PLIE_real_kalman'],
                    mode='lines',
                    name='Real Impact Kalman Filtered',
                    line=dict(color='#d62728', width=2),
                    opacity=0.9
                ),
                row=row, col=1
            )
        
        if 'PLIE_diff_kalman' in self.data.columns:
            fig.add_trace(
                go.Scatter(
                    x=self.data['time'],
                    y=self.data['PLIE_diff_kalman'],
                    mode='lines',
                    name='PLIE Difference (Kalman)',
                    line=dict(color='#9467bd', width=1.5, dash='dashdot'),
                    opacity=0.7
                ),
                row=row, col=1
            )
        
        # Add zero line
        fig.add_hline(
            y=0, 
            line_dash="dot", 
            line_color="gray",
            opacity=0.5,
            row=row, col=1
        )
        
        fig.update_yaxes(title_text="Kalman Filtered Values", row=row, col=1)
    
    def _add_market_pressure_analysis(self, fig: go.Figure, row: int):
        """Add market pressure component analysis"""
        # Check for pressure-related columns that might exist
        pressure_cols = [col for col in self.data.columns if any(keyword in col.lower() for keyword in 
                        ['p_eff', 'pressure', 'liquidation', 'fll_cwt_kf', 'fsl_cwt_kf'])]
        
        if 'fll_cwt_kf' in self.data.columns:
            fig.add_trace(
                go.Scatter(
                    x=self.data['time'],
                    y=self.data['fll_cwt_kf'],
                    mode='lines',
                    name='Long Liquidation Pressure',
                    line=dict(color='#ff7f0e', width=1.2),
                    opacity=0.7
                ),
                row=row, col=1
            )
        
        if 'fsl_cwt_kf' in self.data.columns:
            fig.add_trace(
                go.Scatter(
                    x=self.data['time'],
                    y=self.data['fsl_cwt_kf'],
                    mode='lines',
                    name='Short Liquidation Pressure',
                    line=dict(color='#1f77b4', width=1.2),
                    opacity=0.7
                ),
                row=row, col=1
            )
        
        # If we have other pressure columns, add them
        for col in pressure_cols[:3]:  # Limit to first 3 to avoid clutter
            if col not in ['fll_cwt_kf', 'fsl_cwt_kf'] and col in self.data.columns:
                fig.add_trace(
                    go.Scatter(
                        x=self.data['time'],
                        y=self.data[col],
                        mode='lines',
                        name=col.replace('_', ' ').title(),
                        line=dict(width=1),
                        opacity=0.6
                    ),
                    row=row, col=1
                )
        
        fig.update_yaxes(title_text="Pressure Components", row=row, col=1)
    
    def _add_signal_level_analysis(self, fig: go.Figure, row: int):
        """Add PLIE signal level classification analysis"""
        if 'plie_level' in self.data.columns:
            # Create discrete signal level plot
            fig.add_trace(
                go.Scatter(
                    x=self.data['time'],
                    y=self.data['plie_level'],
                    mode='markers+lines',
                    name='PLIE Signal Level',
                    marker=dict(
                        size=4,
                        colorscale=[
                            [0, 'red'],      # -2: Strong bearish
                            [0.25, 'orange'], # -1: Moderate bearish
                            [0.5, 'gray'],   # 0: Neutral
                            [0.75, 'green'], # 1: Moderate bullish
                            [1, 'darkgreen'] # 2: Strong bullish
                        ],
                        cmin=-2,
                        cmax=2,
                        color=self.data['plie_level'],
                        showscale=True,
                        colorbar=dict(
                            title="Signal Level",
                            tickmode="array",
                            tickvals=[-2, -1, 0, 1, 2],
                            ticktext=["Strong Bear", "Bear", "Neutral", "Bull", "Strong Bull"]
                        )
                    ),
                    line=dict(color='#8c564b', width=1),
                    opacity=0.8
                ),
                row=row, col=1
            )
            
            # Add horizontal grid lines for signal levels
            for level in [-2, -1, 0, 1, 2]:
                fig.add_hline(
                    y=level,
                    line_dash="dot",
                    line_color="gray",
                    opacity=0.3,
                    row=row, col=1
                )
        
        fig.update_yaxes(
            title_text="Signal Level", 
            tickmode='array',
            tickvals=[-2, -1, 0, 1, 2],
            ticktext=['-2', '-1', '0', '1', '2'],
            row=row, col=1
        )
    
    def get_feature_summary(self) -> Dict[str, Any]:
        """
        Get summary statistics for PLIE features
        
        Returns:
            Dictionary with PLIE feature summaries
        """
        summary = super().get_feature_summary()
        
        # Add PLIE-specific metrics
        plie_cols = ['PLIE_real', 'PLIE', 'PLIE_kalman', 'PLIE_real_kalman', 'PLIE_diff_kalman', 'plie_level']
        
        for col in plie_cols:
            if col in self.data.columns:
                series = self.data[col].dropna()
                if len(series) > 0:
                    summary[f'{col}_stats'] = {
                        'mean': float(series.mean()),
                        'std': float(series.std()),
                        'min': float(series.min()),
                        'max': float(series.max()),
                        'positive_ratio': float((series > 0).mean()) if col != 'plie_level' else None,
                        'signal_distribution': series.value_counts().to_dict() if col == 'plie_level' else None
                    }
        
        return summary
    
    def get_visualization_config(self) -> Dict[str, Any]:
        """
        Get PLIE-specific visualization configuration
        
        Returns:
            Configuration dictionary for PLIE visualizations
        """
        config = super().get_visualization_config()
        
        config.update({
            'feature_type': 'plie',
            'supports_signal_levels': 'plie_level' in self.data.columns,
            'supports_kalman_filtering': any(col in self.data.columns for col in ['PLIE_kalman', 'PLIE_real_kalman']),
            'supports_pressure_analysis': any(col in self.data.columns for col in ['fll_cwt_kf', 'fsl_cwt_kf']),
            'chart_sections': {
                'price_signals': 'BTC Price with PLIE Signal Level Background',
                'impact_analysis': 'Real vs Predicted Impact Comparison', 
                'kalman_trends': 'Kalman-Filtered Trend Analysis',
                'pressure_analysis': 'Market Pressure Components',
                'signal_levels': 'Discrete Signal Level Classification'
            }
        })
        
        return config