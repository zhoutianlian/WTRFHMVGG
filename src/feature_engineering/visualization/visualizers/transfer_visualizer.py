"""
Transfer Volume Visualizer
==========================

Transfer volume visualization using the unified framework.
Refactored from the original transfer_volume_interactive.py to inherit from BaseVisualizer.
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Any

from ..core.base_visualizer import BaseVisualizer


class TransferVolumeVisualizer(BaseVisualizer):
    """
    Transfer volume visualization - refactored to use unified framework
    Visualizes LTH/STH transfer volumes in profit/loss states
    """
    
    def __init__(self, data: pd.DataFrame, theme_manager, interaction_manager):
        """Initialize transfer volume visualizer"""
        super().__init__(data, theme_manager, interaction_manager)
        self.feature_name = "Transfer Volume Analysis"
    
    def create_charts(self, title: Optional[str] = None, **kwargs) -> go.Figure:
        """
        Create transfer volume visualizations
        
        Args:
            title: Optional title override
            **kwargs: Additional parameters
            
        Returns:
            Plotly figure with transfer volume visualizations
        """
        # Check required columns
        if not self.validate_required_columns(['time']):
            return self.create_empty_figure("Missing required time column for transfer volume visualization")
        
        # Create subplot structure
        fig = self.create_subplot_figure(
            rows=4,
            cols=1,
            subplot_titles=[
                'BTC Price with Transfer Volume Context',
                'LTH Transfer Volumes (Profit vs Loss)',
                'STH Transfer Volumes (Profit vs Loss)',
                'Filtered vs Raw Transfer Volumes'
            ],
            shared_xaxes=True,
            vertical_spacing=0.05,
            row_heights=[0.3, 0.25, 0.25, 0.2]
        )
        
        # Row 1: Price context
        self._add_price_context(fig, row=1)
        
        # Row 2: LTH transfers
        self._add_lth_transfers(fig, row=2)
        
        # Row 3: STH transfers
        self._add_sth_transfers(fig, row=3)
        
        # Row 4: Filtered vs raw comparison
        self._add_filtered_comparison(fig, row=4)
        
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
    
    def _add_price_context(self, fig: go.Figure, row: int):
        """Add price chart with transfer volume context"""
        if 'price' in self.data.columns:
            self.add_price_trace(fig, row=row, col=1)
        
        # Add transfer volume background if available
        if 'transfers_volume_lth_loss_cwt_kf' in self.data.columns:
            # Normalize transfer volume for background intensity
            transfer_vol = self.data['transfers_volume_lth_loss_cwt_kf']
            normalized_vol = (transfer_vol - transfer_vol.min()) / (transfer_vol.max() - transfer_vol.min())
            
            # Add as secondary trace for context
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=normalized_vol * self.data['price'].max() * 0.1,  # Scale to price range
                    name='Transfer Volume Context',
                    line=dict(color=self.colors['text_muted'], width=1),
                    opacity=0.3,
                    yaxis='y2',
                    hovertemplate='<b>Transfer Context</b><br>Time: %{x}<br>Normalized Volume: %{y:.3f}<extra></extra>'
                ),
                row=row, col=1
            )
        
        fig.update_yaxes(title_text="BTC Price ($)", row=row, col=1)
    
    def _add_lth_transfers(self, fig: go.Figure, row: int):
        """Add LTH (Long-Term Holder) transfer volumes"""
        color_idx = 0
        
        # LTH Loss transfers
        if 'transfers_volume_lth_loss' in self.data.columns:
            self.add_feature_trace(
                fig, 'transfers_volume_lth_loss', 'LTH Loss (Raw)',
                color_index=color_idx, row=row, col=1
            )
            color_idx += 1
        
        # LTH Loss filtered
        if 'transfers_volume_lth_loss_cwt_kf' in self.data.columns:
            self.add_feature_trace(
                fig, 'transfers_volume_lth_loss_cwt_kf', 'LTH Loss (Filtered)',
                color_index=color_idx, row=row, col=1
            )
            color_idx += 1
        
        # LTH Profit transfers
        if 'transfers_volume_lth_profit' in self.data.columns:
            self.add_feature_trace(
                fig, 'transfers_volume_lth_profit', 'LTH Profit (Raw)',
                color_index=color_idx, row=row, col=1
            )
            color_idx += 1
        
        # LTH Profit filtered
        if 'transfers_volume_lth_profit_cwt_kf' in self.data.columns:
            self.add_feature_trace(
                fig, 'transfers_volume_lth_profit_cwt_kf', 'LTH Profit (Filtered)',
                color_index=color_idx, row=row, col=1
            )
        
        fig.update_yaxes(title_text="LTH Transfer Volume (BTC)", row=row, col=1)
    
    def _add_sth_transfers(self, fig: go.Figure, row: int):
        """Add STH (Short-Term Holder) transfer volumes"""
        color_idx = 0
        
        # STH Loss transfers
        if 'transfers_volume_sth_loss' in self.data.columns:
            self.add_feature_trace(
                fig, 'transfers_volume_sth_loss', 'STH Loss (Raw)',
                color_index=color_idx, row=row, col=1
            )
            color_idx += 1
        
        # STH Loss filtered
        if 'transfers_volume_sth_loss_cwt_kf' in self.data.columns:
            self.add_feature_trace(
                fig, 'transfers_volume_sth_loss_cwt_kf', 'STH Loss (Filtered)',
                color_index=color_idx, row=row, col=1
            )
            color_idx += 1
        
        # STH Profit transfers
        if 'transfers_volume_sth_profit' in self.data.columns:
            self.add_feature_trace(
                fig, 'transfers_volume_sth_profit', 'STH Profit (Raw)',
                color_index=color_idx, row=row, col=1
            )
            color_idx += 1
        
        # STH Profit filtered
        if 'transfers_volume_sth_profit_cwt_kf' in self.data.columns:
            self.add_feature_trace(
                fig, 'transfers_volume_sth_profit_cwt_kf', 'STH Profit (Filtered)',
                color_index=color_idx, row=row, col=1
            )
        
        fig.update_yaxes(title_text="STH Transfer Volume (BTC)", row=row, col=1)
    
    def _add_filtered_comparison(self, fig: go.Figure, row: int):
        """Add comparison between filtered and raw transfer volumes"""
        # Compare one representative metric: LTH Loss
        if 'transfers_volume_lth_loss' in self.data.columns and 'transfers_volume_lth_loss_cwt_kf' in self.data.columns:
            # Raw data
            self.add_feature_trace(
                fig, 'transfers_volume_lth_loss', 'Raw LTH Loss',
                color_index=0, row=row, col=1
            )
            
            # Filtered data
            self.add_feature_trace(
                fig, 'transfers_volume_lth_loss_cwt_kf', 'Filtered LTH Loss',
                color_index=1, row=row, col=1
            )
            
            # Calculate and show noise reduction
            raw_data = self.data['transfers_volume_lth_loss'].dropna()
            filtered_data = self.data['transfers_volume_lth_loss_cwt_kf'].dropna()
            
            if len(raw_data) > 0 and len(filtered_data) > 0:
                noise_reduction = 1 - (filtered_data.std() / raw_data.std())
                fig.add_annotation(
                    text=f"Noise Reduction: {noise_reduction:.1%}",
                    xref='paper', yref='paper',
                    x=0.02, y=0.98,
                    bgcolor=self.colors['surface'],
                    bordercolor=self.colors['primary'],
                    row=row, col=1
                )
        
        fig.update_yaxes(title_text="Transfer Volume (BTC)", row=row, col=1)
    
    def create_transfer_correlation_analysis(self) -> go.Figure:
        """
        Create correlation analysis between different transfer types
        """
        if not self.validate_required_columns(['time']):
            return self.create_empty_figure("Missing required data for correlation analysis")
        
        # Create subplot for correlation analysis
        fig = self.create_subplot_figure(
            rows=2,
            cols=2,
            subplot_titles=[
                'LTH vs STH Loss Transfers',
                'Profit vs Loss Transfers',
                'Transfer Volume vs Price',
                'Transfer Volume Distribution'
            ],
            vertical_spacing=0.1,
            horizontal_spacing=0.1
        )
        
        # LTH vs STH scatter (Row 1, Col 1)
        if 'transfers_volume_lth_loss_cwt_kf' in self.data.columns and 'transfers_volume_sth_loss_cwt_kf' in self.data.columns:
            fig.add_trace(
                go.Scatter(
                    x=self.data['transfers_volume_lth_loss_cwt_kf'],
                    y=self.data['transfers_volume_sth_loss_cwt_kf'],
                    mode='markers',
                    name='LTH vs STH Loss',
                    marker=dict(
                        color=self.colors['primary'],
                        size=4,
                        opacity=0.6
                    ),
                    hovertemplate='LTH Loss: %{x:.2f}<br>STH Loss: %{y:.2f}<extra></extra>',
                    showlegend=False
                ),
                row=1, col=1
            )
        
        # Profit vs Loss scatter (Row 1, Col 2)
        if 'transfers_volume_lth_profit_cwt_kf' in self.data.columns and 'transfers_volume_lth_loss_cwt_kf' in self.data.columns:
            fig.add_trace(
                go.Scatter(
                    x=self.data['transfers_volume_lth_profit_cwt_kf'],
                    y=self.data['transfers_volume_lth_loss_cwt_kf'],
                    mode='markers',
                    name='Profit vs Loss',
                    marker=dict(
                        color=self.colors['secondary'],
                        size=4,
                        opacity=0.6
                    ),
                    hovertemplate='LTH Profit: %{x:.2f}<br>LTH Loss: %{y:.2f}<extra></extra>',
                    showlegend=False
                ),
                row=1, col=2
            )
        
        # Transfer vs Price (Row 2, Col 1)
        if 'price' in self.data.columns and 'transfers_volume_lth_loss_cwt_kf' in self.data.columns:
            fig.add_trace(
                go.Scatter(
                    x=self.data['price'],
                    y=self.data['transfers_volume_lth_loss_cwt_kf'],
                    mode='markers',
                    name='Price vs Transfer',
                    marker=dict(
                        color=self.colors['tertiary'],
                        size=4,
                        opacity=0.6
                    ),
                    hovertemplate='Price: $%{x:,.0f}<br>Transfer Volume: %{y:.2f}<extra></extra>',
                    showlegend=False
                ),
                row=2, col=1
            )
        
        # Distribution (Row 2, Col 2)
        if 'transfers_volume_lth_loss_cwt_kf' in self.data.columns:
            fig.add_trace(
                go.Histogram(
                    x=self.data['transfers_volume_lth_loss_cwt_kf'].dropna(),
                    name='Transfer Distribution',
                    marker_color=self.colors['success'],
                    opacity=0.7,
                    nbinsx=50,
                    showlegend=False
                ),
                row=2, col=2
            )
        
        fig.update_layout(
            title=self.format_title("Transfer Volume Correlation Analysis"),
            height=800
        )
        
        return fig
    
    def create_transfer_metrics_dashboard(self) -> go.Figure:
        """
        Create comprehensive transfer metrics dashboard
        """
        if not self.validate_required_columns(['time']):
            return self.create_empty_figure("Missing required data for transfer metrics")
        
        # Create main time series plot
        fig = go.Figure()
        
        # Define transfer metrics and their colors
        metrics = [
            ('transfers_volume_lth_loss_cwt_kf', 'LTH Loss', self.colors['danger']),
            ('transfers_volume_lth_profit_cwt_kf', 'LTH Profit', self.colors['success']),
            ('transfers_volume_sth_loss_cwt_kf', 'STH Loss', self.colors['warning']),
            ('transfers_volume_sth_profit_cwt_kf', 'STH Profit', self.colors['info'])
        ]
        
        for col_name, label, color in metrics:
            if col_name in self.data.columns:
                fig.add_trace(
                    go.Scatter(
                        x=self.data[self.time_col],
                        y=self.data[col_name],
                        name=label,
                        line=dict(color=color, width=2),
                        hovertemplate=f'<b>{label}</b><br>Time: %{{x}}<br>Volume: %{{y:.2f}} BTC<extra></extra>'
                    )
                )
        
        fig.update_layout(
            title=self.format_title("Transfer Volume Metrics Dashboard"),
            xaxis_title="Time",
            yaxis_title="Transfer Volume (BTC)",
            height=600,
            hovermode='x unified'
        )
        
        return fig