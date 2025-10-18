"""
RPN Visualizer
==============

Risk Priority Number visualization using the unified framework.
Refactored from the original rpn_visualizations.py to inherit from BaseVisualizer.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Any

from ..core.base_visualizer import BaseVisualizer


class RPNVisualizer(BaseVisualizer):
    """
    RPN visualization - refactored to use unified framework
    Preserves all existing visualization logic while inheriting unified design
    """
    
    def __init__(self, data: pd.DataFrame, theme_manager, interaction_manager):
        """Initialize RPN visualizer"""
        super().__init__(data, theme_manager, interaction_manager)
        self.feature_name = "Risk Priority Number Analysis"
    
    def create_charts(self, title: Optional[str] = None, **kwargs) -> go.Figure:
        """
        Create RPN-specific visualizations
        
        Args:
            title: Optional title override
            **kwargs: Additional parameters
            
        Returns:
            Plotly figure with RPN visualizations
        """
        # Check if we have the required data
        required_cols = ['time']  # Minimum requirement
        if not self.validate_required_columns(required_cols):
            return self.create_empty_figure("Missing required time column for RPN visualization")
        
        # Create subplot structure
        fig = self.create_subplot_figure(
            rows=4,
            cols=1,
            subplot_titles=[
                'BTC Price with RPN Extremes',
                'Risk Priority Number Components',
                'CWT-Kalman Filtered Features',
                'Correlation & Market State'
            ],
            shared_xaxes=True,
            vertical_spacing=0.04,
            row_heights=[0.3, 0.25, 0.25, 0.2]
        )
        
        # Row 1: Price with RPN extremes
        self._add_price_and_extremes(fig, row=1)
        
        # Row 2: RPN components
        self._add_rpn_components(fig, row=2)
        
        # Row 3: CWT-Kalman filtered features
        self._add_filtered_features(fig, row=3)
        
        # Row 4: Correlation and market state
        self._add_correlation_analysis(fig, row=4)
        
        # Update layout
        fig.update_layout(
            title=self.format_title(title),
            height=1000,
            showlegend=True,
            legend=dict(
                orientation="v",
                yanchor="top",
                y=0.98,
                xanchor="left",
                x=1.02
            )
        )
        
        return fig
    
    def _add_price_and_extremes(self, fig: go.Figure, row: int):
        """Add price chart with RPN extreme markers"""
        # Add price trace if available
        if 'price' in self.data.columns:
            self.add_price_trace(fig, row=row, col=1)
            
            # Add RPN extreme markers
            if 'is_rpn_extreme' in self.data.columns:
                extremes = self.data[self.data['is_rpn_extreme'] == 1]
                if not extremes.empty:
                    fig.add_trace(
                        go.Scatter(
                            x=extremes[self.time_col],
                            y=extremes['price'],
                            mode='markers',
                            name='RPN Extremes',
                            marker=dict(
                                color=self.colors['danger'],
                                size=12,
                                symbol='diamond',
                                line=dict(color='white', width=1)
                            ),
                            hovertemplate='<b>RPN Extreme</b><br>Time: %{x}<br>Price: $%{y:,.2f}<extra></extra>'
                        ),
                        row=row, col=1
                    )
        
        # Update y-axis title
        fig.update_yaxes(title_text="BTC Price ($)", row=row, col=1)
    
    def _add_rpn_components(self, fig: go.Figure, row: int):
        """Add RPN components visualization"""
        color_idx = 0
        
        # Main RPN value
        if 'risk_priority_number' in self.data.columns:
            self.add_feature_trace(
                fig, 'risk_priority_number', 'Risk Priority Number',
                color_index=color_idx, row=row, col=1
            )
            color_idx += 1
        
        # LLD Kalman filtered (preferred over lld_normal)
        if 'lld_cwt_kf' in self.data.columns:
            self.add_feature_trace(
                fig, 'lld_cwt_kf', 'RPN (LLD CWT-KF)',
                color_index=color_idx, row=row, col=1
            )
            color_idx += 1
        elif 'lld_normal' in self.data.columns:
            self.add_feature_trace(
                fig, 'lld_normal', 'LLD Normal',
                color_index=color_idx, row=row, col=1
            )
            color_idx += 1
        
        # Update y-axis
        fig.update_yaxes(title_text="RPN Value", row=row, col=1)
    
    def _add_filtered_features(self, fig: go.Figure, row: int):
        """Add CWT-Kalman filtered features"""
        color_idx = 0
        
        # Kalman filtered features with clear naming
        filtered_features = [
            ('lld_cwt_kf', 'LLD CWT-KF'),
            ('fll_cwt_kf', 'FLL CWT-KF'),
            ('fsl_cwt_kf', 'FSL CWT-KF'),
            ('diff_ls_cwt_kf', 'Diff LS CWT-KF')
        ]
        
        for col_name, display_name in filtered_features:
            if col_name in self.data.columns:
                self.add_feature_trace(
                    fig, col_name, display_name,
                    color_index=color_idx, row=row, col=1
                )
                color_idx += 1
        
        # Update y-axis
        fig.update_yaxes(title_text="Filtered Values", row=row, col=1)
    
    def _add_correlation_analysis(self, fig: go.Figure, row: int):
        """Add correlation analysis and market state indicators"""
        color_idx = 0
        
        # Correlation between FLL and FSL
        if 'fl_fs_correlation' in self.data.columns:
            self.add_feature_trace(
                fig, 'fl_fs_correlation', 'FL-FS Correlation',
                color_index=color_idx, row=row, col=1
            )
            color_idx += 1
        
        # Smoothed difference
        if 'diff_ls_smooth' in self.data.columns:
            self.add_feature_trace(
                fig, 'diff_ls_smooth', 'Smooth Difference',
                color_index=color_idx, row=row, col=1
            )
            color_idx += 1
        
        # Add horizontal line at zero for correlation
        if 'fl_fs_correlation' in self.data.columns:
            fig.add_hline(
                y=0, line_dash="dash", 
                line_color=self.colors['text_muted'],
                opacity=0.5,
                row=row, col=1
            )
        
        # Update y-axis
        fig.update_yaxes(title_text="Correlation / Difference", row=row, col=1)
    
    def create_rpn_dominance_plot(self) -> go.Figure:
        """
        Create comprehensive RPN and dominance analysis plot
        (Alternative visualization focusing on dominance relationship)
        """
        if not self.validate_required_columns(['time']):
            return self.create_empty_figure("Missing required data for RPN dominance plot")
        
        # Create subplots
        fig = self.create_subplot_figure(
            rows=3,
            cols=1,
            subplot_titles=[
                'BTC Price with Market Dominance',
                'Risk Priority Number & Components',
                'Dominance Classification & Signals'
            ],
            shared_xaxes=True,
            vertical_spacing=0.06,
            row_heights=[0.4, 0.3, 0.3]
        )
        
        # Row 1: Price with dominance background
        if 'price' in self.data.columns:
            self.add_price_trace(fig, row=1, col=1)
            
            # Add dominance background coloring if available
            if 'dominance_class' in self.data.columns:
                self._add_dominance_background(fig, row=1)
        
        # Row 2: RPN and components
        rpn_features = ['risk_priority_number', 'lld_cwt_kf']
        color_idx = 0
        for feature in rpn_features:
            if feature in self.data.columns:
                self.add_feature_trace(
                    fig, feature, feature.replace('_', ' ').title(),
                    color_index=color_idx, row=2, col=1
                )
                color_idx += 1
        
        # Row 3: Dominance classification
        if 'dominance' in self.data.columns:
            self.add_feature_trace(
                fig, 'dominance', 'Market Dominance',
                color_index=0, row=3, col=1
            )
        
        # Update layout
        fig.update_layout(
            title=self.format_title("RPN Dominance Analysis"),
            height=900,
            showlegend=True
        )
        
        return fig
    
    def _add_dominance_background(self, fig: go.Figure, row: int):
        """Add background coloring based on dominance classification"""
        if 'dominance_class' not in self.data.columns:
            return
        
        # Define colors for different dominance states
        dominance_colors = {
            'bull': self.colors['success'],
            'bear': self.colors['danger'],
            'neutral': self.colors['warning']
        }
        
        # Group consecutive periods by dominance class
        current_class = None
        start_time = None
        
        for idx, row_data in self.data.iterrows():
            dom_class = row_data.get('dominance_class', 'neutral')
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
    
    def create_rpn_statistical_analysis(self) -> go.Figure:
        """
        Create statistical analysis of RPN features
        """
        if not self.validate_required_columns(['time']):
            return self.create_empty_figure("Missing required data for RPN statistical analysis")
        
        # Create subplots for statistical analysis
        fig = self.create_subplot_figure(
            rows=2,
            cols=2,
            subplot_titles=[
                'RPN Distribution',
                'RPN Rolling Statistics',
                'Feature Correlation Heatmap',
                'Extreme Events Timeline'
            ],
            vertical_spacing=0.1
        )
        
        # Distribution plot (Row 1, Col 1)
        if 'risk_priority_number' in self.data.columns:
            fig.add_trace(
                go.Histogram(
                    x=self.data['risk_priority_number'].dropna(),
                    name='RPN Distribution',
                    marker_color=self.colors['primary'],
                    opacity=0.7,
                    nbinsx=50
                ),
                row=1, col=1
            )
        
        # Rolling statistics (Row 1, Col 2)
        if 'risk_priority_number' in self.data.columns:
            rpn_rolling_mean = self.data['risk_priority_number'].rolling(window=24*7).mean()
            rpn_rolling_std = self.data['risk_priority_number'].rolling(window=24*7).std()
            
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=rpn_rolling_mean,
                    name='RPN Rolling Mean (7d)',
                    line=dict(color=self.colors['primary'])
                ),
                row=1, col=2
            )
            
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=rpn_rolling_std,
                    name='RPN Rolling Std (7d)',
                    line=dict(color=self.colors['secondary']),
                    yaxis='y2'
                ),
                row=1, col=2
            )
        
        # Correlation heatmap would go in Row 2, Col 1
        # (This would need correlation matrix calculation)
        
        # Extreme events timeline (Row 2, Col 2)
        if 'is_rpn_extreme' in self.data.columns:
            extreme_data = self.data[self.data['is_rpn_extreme'] == 1]
            if not extreme_data.empty:
                fig.add_trace(
                    go.Scatter(
                        x=extreme_data[self.time_col],
                        y=extreme_data['risk_priority_number'],
                        mode='markers',
                        name='Extreme Events',
                        marker=dict(
                            color=self.colors['danger'],
                            size=10,
                            symbol='diamond'
                        )
                    ),
                    row=2, col=2
                )
        
        fig.update_layout(
            title=self.format_title("RPN Statistical Analysis"),
            height=800
        )
        
        return fig