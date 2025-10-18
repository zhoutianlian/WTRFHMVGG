"""
Binning Visualizer
==================

Market state binning visualization using the unified framework.
Refactored from the original binning_visualizations.py to inherit from BaseVisualizer.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import plotly.express as px
from typing import Dict, List, Optional, Any

from ..core.base_visualizer import BaseVisualizer


class BinningVisualizer(BaseVisualizer):
    """
    Binning visualization - refactored to use unified framework
    Visualizes market state clustering and binning analysis
    """
    
    def __init__(self, data: pd.DataFrame, theme_manager, interaction_manager):
        """Initialize binning visualizer"""
        super().__init__(data, theme_manager, interaction_manager)
        self.feature_name = "Market State Binning Analysis"
        
        # Get bin colors from theme
        self.bin_colors = self.theme_manager.get_bin_colors()
    
    def create_charts(self, title: Optional[str] = None, **kwargs) -> go.Figure:
        """
        Create binning-specific visualizations
        
        Args:
            title: Optional title override
            **kwargs: Additional parameters
            
        Returns:
            Plotly figure with binning visualizations
        """
        # Check required columns
        if not self.validate_required_columns(['time']):
            return self.create_empty_figure("Missing required time column for binning visualization")
        
        # Create subplot structure
        fig = self.create_subplot_figure(
            rows=4,
            cols=1,
            subplot_titles=[
                'BTC Price Colored by Market State (Bin)',
                'Bin Evolution & Momentum',
                'Bin Distribution & Statistics',
                'Bin Transition Analysis'
            ],
            shared_xaxes=True,
            vertical_spacing=0.05,
            row_heights=[0.35, 0.25, 0.2, 0.2]
        )
        
        # Row 1: Price colored by bins
        self._add_price_with_bin_coloring(fig, row=1)
        
        # Row 2: Bin evolution
        self._add_bin_evolution(fig, row=2)
        
        # Row 3: Bin distribution
        self._add_bin_distribution(fig, row=3)
        
        # Row 4: Transition analysis
        self._add_transition_analysis(fig, row=4)
        
        # Update layout
        fig.update_layout(
            title=self.format_title(title),
            height=1100,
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
    
    def _add_price_with_bin_coloring(self, fig: go.Figure, row: int):
        """Add price chart with bin-based coloring"""
        if 'price' not in self.data.columns:
            fig.add_annotation(
                text="Price data not available",
                xref='paper', yref='paper',
                x=0.5, y=0.5, showarrow=False,
                row=row, col=1
            )
            return
        
        # Add base price line
        self.add_price_trace(fig, name='BTC Price', color_index=0, row=row, col=1)
        
        # Add colored scatter points for each bin
        if 'bin_index' in self.data.columns:
            for bin_idx in range(9):  # 0-8 bins
                bin_data = self.data[self.data['bin_index'] == bin_idx]
                if not bin_data.empty:
                    fig.add_trace(
                        go.Scatter(
                            x=bin_data[self.time_col],
                            y=bin_data['price'],
                            mode='markers',
                            name=f'Bin {bin_idx}',
                            marker=dict(
                                color=self.bin_colors[bin_idx],
                                size=4,
                                opacity=0.8
                            ),
                            hovertemplate=f'<b>Bin {bin_idx}</b><br>Time: %{{x}}<br>Price: $%{{y:,.2f}}<extra></extra>',
                            showlegend=True
                        ),
                        row=row, col=1
                    )
        
        fig.update_yaxes(title_text="BTC Price ($)", row=row, col=1)
    
    def _add_bin_evolution(self, fig: go.Figure, row: int):
        """Add bin evolution and momentum indicators"""
        color_idx = 0
        
        # Bin index evolution
        if 'bin_index' in self.data.columns:
            self.add_feature_trace(
                fig, 'bin_index', 'Bin Index',
                color_index=color_idx, row=row, col=1
            )
            color_idx += 1
        
        # Bin momentum
        if 'bin_momentum' in self.data.columns:
            # Use secondary y-axis for momentum
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=self.data['bin_momentum'],
                    name='Bin Momentum',
                    line=dict(color=self.series_colors[color_idx], width=2),
                    yaxis='y2',
                    hovertemplate='<b>Bin Momentum</b><br>Time: %{x}<br>Momentum: %{y:.3f}<extra></extra>'
                ),
                row=row, col=1
            )
            color_idx += 1
        
        # Bin velocity if available
        if 'bin_velocity' in self.data.columns:
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=self.data['bin_velocity'],
                    name='Bin Velocity',
                    line=dict(color=self.series_colors[color_idx], width=1.5, dash='dot'),
                    yaxis='y2',
                    hovertemplate='<b>Bin Velocity</b><br>Time: %{x}<br>Velocity: %{y:.3f}<extra></extra>'
                ),
                row=row, col=1
            )
        
        # Update y-axes
        fig.update_yaxes(title_text="Bin Index", row=row, col=1)
        fig.update_yaxes(title_text="Momentum/Velocity", secondary_y=True, row=row, col=1)
    
    def _add_bin_distribution(self, fig: go.Figure, row: int):
        """Add bin distribution analysis"""
        if 'bin_index' not in self.data.columns:
            return
        
        # Calculate bin distribution
        bin_counts = self.data['bin_index'].value_counts().sort_index()
        
        # Create bar chart for bin distribution
        fig.add_trace(
            go.Bar(
                x=bin_counts.index,
                y=bin_counts.values,
                name='Bin Distribution',
                marker=dict(
                    color=[self.bin_colors[i] for i in bin_counts.index],
                    opacity=0.8
                ),
                hovertemplate='<b>Bin %{x}</b><br>Count: %{y}<br>Percentage: %{customdata:.1f}%<extra></extra>',
                customdata=100 * bin_counts.values / len(self.data)
            ),
            row=row, col=1
        )
        
        fig.update_xaxes(title_text="Bin Index", row=row, col=1)
        fig.update_yaxes(title_text="Frequency", row=row, col=1)
    
    def _add_transition_analysis(self, fig: go.Figure, row: int):
        """Add bin transition analysis"""
        color_idx = 0
        
        # Bin changes indicator
        if 'bin_changed' in self.data.columns:
            # Show bin changes as impulses
            change_data = self.data[self.data['bin_changed'] == 1]
            if not change_data.empty:
                fig.add_trace(
                    go.Scatter(
                        x=change_data[self.time_col],
                        y=change_data['bin_index'],
                        mode='markers',
                        name='Bin Changes',
                        marker=dict(
                            color=self.colors['warning'],
                            size=8,
                            symbol='diamond'
                        ),
                        hovertemplate='<b>Bin Change</b><br>Time: %{x}<br>New Bin: %{y}<extra></extra>'
                    ),
                    row=row, col=1
                )
        
        # Bin stability indicator
        if 'bin_stability' in self.data.columns:
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=self.data['bin_stability'],
                    name='Bin Stability',
                    line=dict(color=self.series_colors[color_idx], width=2),
                    yaxis='y2',
                    hovertemplate='<b>Bin Stability</b><br>Time: %{x}<br>Stability: %{y:.3f}<extra></extra>'
                ),
                row=row, col=1
            )
        
        # Turning points
        if 'bin_turn' in self.data.columns:
            turn_data = self.data[self.data['bin_turn'] > 0]
            if not turn_data.empty:
                fig.add_trace(
                    go.Scatter(
                        x=turn_data[self.time_col],
                        y=turn_data['bin_index'],
                        mode='markers',
                        name='Turning Points',
                        marker=dict(
                            color=self.colors['danger'],
                            size=10,
                            symbol='star'
                        ),
                        hovertemplate='<b>Turning Point</b><br>Time: %{x}<br>Bin: %{y}<br>Intensity: %{customdata}<extra></extra>',
                        customdata=turn_data['bin_turn']
                    ),
                    row=row, col=1
                )
        
        fig.update_yaxes(title_text="Bin Index", row=row, col=1)
        fig.update_yaxes(title_text="Stability", secondary_y=True, row=row, col=1)
    
    def create_bin_heatmap(self) -> go.Figure:
        """
        Create bin transition heatmap
        """
        if not self.validate_required_columns(['time', 'bin_index']):
            return self.create_empty_figure("Missing required data for bin heatmap")
        
        # Calculate transition matrix
        transitions = self._calculate_transition_matrix()
        
        fig = go.Figure()
        
        # Create heatmap
        fig.add_trace(
            go.Heatmap(
                z=transitions.values,
                x=transitions.columns,
                y=transitions.index,
                colorscale=self.theme_manager.get_gradient_colors(),
                hovertemplate='From Bin %{y} → Bin %{x}<br>Transitions: %{z}<extra></extra>',
                showscale=True,
                colorbar=dict(
                    title="Transitions",
                    titleside="right"
                )
            )
        )
        
        fig.update_layout(
            title=self.format_title("Bin Transition Matrix"),
            xaxis_title="To Bin",
            yaxis_title="From Bin",
            height=600
        )
        
        return fig
    
    def _calculate_transition_matrix(self) -> pd.DataFrame:
        """Calculate bin transition matrix"""
        if 'bin_index' not in self.data.columns:
            return pd.DataFrame()
        
        # Create transition pairs
        current_bins = self.data['bin_index'].iloc[:-1].values
        next_bins = self.data['bin_index'].iloc[1:].values
        
        # Count transitions
        transitions = pd.DataFrame({
            'from': current_bins,
            'to': next_bins
        })
        
        # Create matrix
        transition_counts = transitions.groupby(['from', 'to']).size().unstack(fill_value=0)
        
        # Ensure all bins are represented
        all_bins = list(range(9))
        transition_counts = transition_counts.reindex(
            index=all_bins, columns=all_bins, fill_value=0
        )
        
        return transition_counts
    
    def create_bin_analysis_dashboard(self) -> go.Figure:
        """
        Create comprehensive bin analysis dashboard
        """
        if not self.validate_required_columns(['time']):
            return self.create_empty_figure("Missing required data for bin analysis")
        
        # Create 2x2 subplot grid
        fig = self.create_subplot_figure(
            rows=2,
            cols=2,
            subplot_titles=[
                'Bin Time Series',
                'Bin Distribution',
                'Momentum vs Stability',
                'Confidence Analysis'
            ],
            vertical_spacing=0.1,
            horizontal_spacing=0.1
        )
        
        # Bin time series (Row 1, Col 1)
        if 'bin_index' in self.data.columns:
            # Create filled area plot showing bin transitions
            for bin_idx in range(9):
                bin_mask = self.data['bin_index'] == bin_idx
                if bin_mask.any():
                    fig.add_trace(
                        go.Scatter(
                            x=self.data[self.time_col],
                            y=bin_mask.astype(int) + bin_idx,
                            fill='tonexty' if bin_idx > 0 else 'tozeroy',
                            mode='none',
                            name=f'Bin {bin_idx}',
                            fillcolor=f'rgba{tuple(list(int(self.bin_colors[bin_idx][1:][i:i+2], 16) for i in (0, 2, 4)) + [0.3])}',
                            line=dict(width=0),
                            showlegend=False
                        ),
                        row=1, col=1
                    )
        
        # Bin distribution (Row 1, Col 2)
        if 'bin_index' in self.data.columns:
            bin_counts = self.data['bin_index'].value_counts().sort_index()
            fig.add_trace(
                go.Bar(
                    x=bin_counts.index,
                    y=bin_counts.values,
                    marker_color=[self.bin_colors[i] for i in bin_counts.index],
                    showlegend=False
                ),
                row=1, col=2
            )
        
        # Momentum vs Stability scatter (Row 2, Col 1)
        if 'bin_momentum' in self.data.columns and 'bin_stability' in self.data.columns:
            fig.add_trace(
                go.Scatter(
                    x=self.data['bin_momentum'],
                    y=self.data['bin_stability'],
                    mode='markers',
                    marker=dict(
                        color=self.data.get('bin_index', 0),
                        colorscale=[[i/8, self.bin_colors[i]] for i in range(9)],
                        size=6,
                        opacity=0.7,
                        showscale=False
                    ),
                    hovertemplate='Momentum: %{x:.3f}<br>Stability: %{y:.3f}<extra></extra>',
                    showlegend=False
                ),
                row=2, col=1
            )
        
        # Confidence analysis (Row 2, Col 2)
        if 'bin_confidence' in self.data.columns:
            self.add_feature_trace(
                fig, 'bin_confidence', 'Bin Confidence',
                color_index=0, row=2, col=2
            )
        
        fig.update_layout(
            title=self.format_title("Comprehensive Bin Analysis"),
            height=800
        )
        
        return fig