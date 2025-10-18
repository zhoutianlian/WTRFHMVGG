"""
Interaction Manager
===================

Manages all user interactions consistently across visualizations.
Provides time range selectors, crosshair hover, zoom controls, and more.
"""

import plotly.graph_objects as go
from typing import Dict, List, Any, Optional


class InteractionManager:
    """
    Manages all interactive features consistently across visualizations
    """
    
    def __init__(self):
        """Initialize interaction manager with default settings"""
        self.default_hover_mode = 'x unified'
        self.default_drag_mode = 'zoom'
        self.spike_settings = {
            'color': 'rgba(75, 85, 99, 0.5)',
            'thickness': 1,
            'dash': 'dot',
            'mode': 'across'
        }
    
    def add_time_range_selector(self, fig: go.Figure) -> go.Figure:
        """
        Add interactive time range selector with preset buttons
        
        Args:
            fig: Plotly figure
            
        Returns:
            Figure with time range selector
        """
        # Add range slider
        fig.update_xaxes(
            rangeslider=dict(
                visible=True,
                bgcolor='#141B35',
                bordercolor='#2D3561',
                borderwidth=1,
                thickness=0.08,
                # Style the range slider handles
                range=None,  # Use full range by default
                yaxis=dict(rangemode='match')
            )
        )
        
        # Add range selector buttons
        fig.update_xaxes(
            rangeselector=dict(
                buttons=list([
                    dict(
                        count=1,
                        label="1D",
                        step="day",
                        stepmode="backward"
                    ),
                    dict(
                        count=7,
                        label="1W",
                        step="day",
                        stepmode="backward"
                    ),
                    dict(
                        count=1,
                        label="1M",
                        step="month",
                        stepmode="backward"
                    ),
                    dict(
                        count=3,
                        label="3M",
                        step="month",
                        stepmode="backward"
                    ),
                    dict(
                        count=6,
                        label="6M",
                        step="month",
                        stepmode="backward"
                    ),
                    dict(
                        count=1,
                        label="1Y",
                        step="year",
                        stepmode="backward"
                    ),
                    dict(
                        count=1,
                        label="YTD",
                        step="year",
                        stepmode="todate"
                    ),
                    dict(
                        step="all",
                        label="ALL"
                    )
                ]),
                bgcolor='rgba(26, 31, 58, 0.9)',
                activecolor='#00D4FF',
                bordercolor='#2D3561',
                borderwidth=1,
                font=dict(
                    color='#E4E7EB',
                    size=11,
                    family='Inter, -apple-system, BlinkMacSystemFont, sans-serif'
                ),
                x=0,
                xanchor='left',
                y=1.06,
                yanchor='bottom'
            )
        )
        
        return fig
    
    def add_crosshair_hover(self, fig: go.Figure) -> go.Figure:
        """
        Add crosshair with coordinate display on hover
        
        Args:
            fig: Plotly figure
            
        Returns:
            Figure with crosshair hover
        """
        # Update layout for unified hover mode
        fig.update_layout(
            hovermode=self.default_hover_mode,
            hoverdistance=100,
            spikedistance=1000,
            
            # Style hover labels
            hoverlabel=dict(
                bgcolor='rgba(26, 31, 58, 0.95)',
                font=dict(
                    color='#E4E7EB',
                    size=13,
                    family='Inter, -apple-system, BlinkMacSystemFont, sans-serif'
                ),
                bordercolor='#00D4FF',
                namelength=-1,  # Don't truncate trace names
                align='left'
            )
        )
        
        # Add spike lines for crosshair effect
        fig.update_xaxes(
            showspikes=True,
            spikecolor=self.spike_settings['color'],
            spikethickness=self.spike_settings['thickness'],
            spikedash=self.spike_settings['dash'],
            spikemode=self.spike_settings['mode'],
            spikesnap='cursor'
        )
        
        fig.update_yaxes(
            showspikes=True,
            spikecolor=self.spike_settings['color'],
            spikethickness=self.spike_settings['thickness'],
            spikedash=self.spike_settings['dash'],
            spikemode=self.spike_settings['mode'],
            spikesnap='cursor'
        )
        
        # Update hover templates for all traces
        for i, trace in enumerate(fig.data):
            if not hasattr(trace, 'hovertemplate') or trace.hovertemplate is None:
                # Create default hover template
                trace_name = trace.name if hasattr(trace, 'name') else f'Trace {i}'
                
                if hasattr(trace, 'x') and hasattr(trace, 'y'):
                    # For scatter/line traces
                    trace.hovertemplate = (
                        f'<b>{trace_name}</b><br>'
                        'Time: %{x|%Y-%m-%d %H:%M}<br>'
                        'Value: %{y:,.2f}<br>'
                        '<extra></extra>'
                    )
                elif hasattr(trace, 'z'):
                    # For heatmap/surface traces
                    trace.hovertemplate = (
                        'X: %{x}<br>'
                        'Y: %{y}<br>'
                        'Value: %{z:,.2f}<br>'
                        '<extra></extra>'
                    )
        
        return fig
    
    def add_modebar_config(self, fig: go.Figure) -> go.Figure:
        """
        Customize modebar with useful buttons and settings
        
        Args:
            fig: Plotly figure
            
        Returns:
            Figure with customized modebar
        """
        # Style the modebar
        fig.update_layout(
            modebar=dict(
                bgcolor='rgba(26, 31, 58, 0.8)',
                color='#9CA3AF',
                activecolor='#00D4FF',
                orientation='h'
            )
        )
        
        # Note: The actual config is applied when saving/showing the figure
        # This method just updates the layout styling
        
        return fig
    
    def get_config(self) -> Dict[str, Any]:
        """
        Get configuration for displaying/saving figures
        
        Returns:
            Configuration dictionary for Plotly
        """
        return {
            'displayModeBar': True,
            'displaylogo': False,
            'modeBarButtonsToAdd': [
                'drawline',
                'drawopenpath',
                'drawclosedpath',
                'drawcircle',
                'drawrect',
                'eraseshape'
            ],
            'modeBarButtonsToRemove': [
                'lasso2d',
                'select2d',
                'autoScale2d'
            ],
            'toImageButtonOptions': {
                'format': 'png',
                'filename': 'btc_feature_analysis',
                'height': 1080,
                'width': 1920,
                'scale': 2
            },
            'scrollZoom': True,
            'doubleClick': 'reset',
            'showTips': True,
            'showAxisDragHandles': True,
            'showAxisRangeEntryBoxes': True
        }
    
    def add_zoom_controls(self, fig: go.Figure) -> go.Figure:
        """
        Add zoom and pan controls
        
        Args:
            fig: Plotly figure
            
        Returns:
            Figure with zoom controls
        """
        fig.update_layout(
            dragmode=self.default_drag_mode,
            selectdirection='diagonal',
            
            # Enable uirevision to maintain zoom state
            uirevision='constant',
            
            # Add zoom buttons as annotations
            updatemenus=[
                dict(
                    type='buttons',
                    showactive=True,
                    x=0.98,
                    y=0.98,
                    xanchor='right',
                    yanchor='top',
                    buttons=list([
                        dict(
                            label='Reset',
                            method='relayout',
                            args=['xaxis.autorange', True]
                        ),
                        dict(
                            label='Zoom In',
                            method='relayout',
                            args=['xaxis.range', None]
                        ),
                        dict(
                            label='Pan',
                            method='relayout',
                            args=['dragmode', 'pan']
                        ),
                        dict(
                            label='Zoom',
                            method='relayout',
                            args=['dragmode', 'zoom']
                        )
                    ]),
                    bgcolor='rgba(26, 31, 58, 0.9)',
                    bordercolor='#2D3561',
                    borderwidth=1,
                    font=dict(color='#E4E7EB', size=11)
                )
            ]
        )
        
        return fig
    
    def add_annotations_controls(self, fig: go.Figure) -> go.Figure:
        """
        Add annotation and drawing controls
        
        Args:
            fig: Plotly figure
            
        Returns:
            Figure with annotation controls
        """
        # Enable drawing mode
        fig.update_layout(
            newshape=dict(
                line=dict(
                    color='#00D4FF',
                    width=2
                ),
                fillcolor='rgba(0, 212, 255, 0.1)',
                opacity=0.8
            ),
            
            # Style for annotations
            annotations_defaults=dict(
                font=dict(
                    color='#E4E7EB',
                    size=12
                ),
                bgcolor='rgba(26, 31, 58, 0.9)',
                bordercolor='#00D4FF',
                borderwidth=1,
                borderpad=4
            )
        )
        
        return fig
    
    def add_responsive_layout(self, fig: go.Figure) -> go.Figure:
        """
        Make the figure responsive to window size
        
        Args:
            fig: Plotly figure
            
        Returns:
            Figure with responsive layout
        """
        fig.update_layout(
            autosize=True,
            height=None,  # Let it be determined by container
            
            # Responsive margins
            margin=dict(
                l=60,
                r=30,
                t=80,
                b=60,
                pad=5,
                autoexpand=True
            ),
            
            # Responsive legend
            legend=dict(
                orientation='v',
                yanchor='top',
                y=0.98,
                xanchor='left',
                x=1.01,
                # Move to bottom on small screens
                traceorder='normal',
                itemsizing='constant'
            )
        )
        
        return fig
    
    def add_data_export_button(self, fig: go.Figure) -> go.Figure:
        """
        Add button to export visible data
        
        Args:
            fig: Plotly figure
            
        Returns:
            Figure with export button
        """
        fig.update_layout(
            updatemenus=[
                dict(
                    type='buttons',
                    showactive=False,
                    x=0.02,
                    y=0.98,
                    xanchor='left',
                    yanchor='top',
                    buttons=list([
                        dict(
                            label='📊 Export Data',
                            method='relayout',
                            args=[{}, {}]  # Placeholder - actual export handled by JavaScript
                        )
                    ]),
                    bgcolor='rgba(26, 31, 58, 0.9)',
                    bordercolor='#2D3561',
                    borderwidth=1,
                    font=dict(color='#E4E7EB', size=11)
                )
            ]
        )
        
        return fig
    
    def enhance_subplot_interaction(self, fig: go.Figure) -> go.Figure:
        """
        Enhance interaction for figures with subplots
        
        Args:
            fig: Plotly figure with subplots
            
        Returns:
            Enhanced figure
        """
        # Link x-axes for synchronized zooming
        fig.update_xaxes(matches='x')
        
        # Add shared crosshair across subplots
        fig.update_layout(hovermode='x unified')
        
        # Ensure all subplots have consistent styling
        for i in range(1, 10):  # Support up to 10 subplots
            try:
                fig.update_xaxes(
                    showspikes=True,
                    spikecolor=self.spike_settings['color'],
                    spikethickness=self.spike_settings['thickness'],
                    spikedash=self.spike_settings['dash'],
                    spikemode=self.spike_settings['mode'],
                    row=i, col=1
                )
                
                fig.update_yaxes(
                    showspikes=True,
                    spikecolor=self.spike_settings['color'],
                    spikethickness=self.spike_settings['thickness'],
                    spikedash=self.spike_settings['dash'],
                    spikemode='toaxis',
                    row=i, col=1
                )
            except:
                break  # No more subplots
        
        return fig