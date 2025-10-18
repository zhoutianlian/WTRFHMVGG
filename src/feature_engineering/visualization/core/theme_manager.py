"""
Unified Theme Manager
=====================

Single source of truth for all visual styling across the visualization system.
Implements a dark technology-finance theme with cyan/purple accents.
"""

import plotly.graph_objects as go
from typing import Dict, List, Any, Optional


class UnifiedThemeManager:
    """
    Centralized theme management for all visualizations
    Ensures consistent dark tech-finance aesthetic across all charts
    """
    
    def __init__(self):
        """Initialize with dark tech-finance theme"""
        self.theme = self._load_dark_tech_theme()
        self.colors = self.theme['colors']
        self.layout = self.theme['layout']
        self.typography = self.theme['typography']
    
    def _load_dark_tech_theme(self) -> Dict[str, Any]:
        """Load the unified dark technology-finance theme"""
        return {
            'colors': {
                # Background colors
                'background': '#0A0E27',        # Deep dark blue background
                'paper': '#141B35',            # Slightly lighter for chart areas
                'surface': '#1A1F3A',          # Card/panel surface
                'border': '#2D3561',           # Border color
                
                # Grid and axis
                'grid': 'rgba(45, 53, 97, 0.3)',      # Subtle grid lines
                'axis': '#4B5563',             # Axis lines
                'tick': '#6B7280',             # Tick marks
                
                # Text hierarchy
                'text_primary': '#E4E7EB',     # Main text (light)
                'text_secondary': '#9CA3AF',   # Secondary text
                'text_muted': '#6B7280',       # Muted/disabled text
                
                # Primary accent colors (tech-finance palette)
                'primary': '#00D4FF',          # Cyan - main accent
                'secondary': '#7B61FF',        # Purple - secondary accent
                'tertiary': '#FF6B9D',         # Pink - tertiary accent
                
                # Status/semantic colors
                'success': '#00F5A0',          # Green - bullish/positive
                'warning': '#FFB800',          # Gold - neutral/caution
                'danger': '#FF3366',           # Red - bearish/negative
                'info': '#3B82F6',             # Blue - informational
                
                # Data series colors (for multiple traces)
                'series': [
                    '#00D4FF',  # Cyan
                    '#7B61FF',  # Purple
                    '#FF6B9D',  # Pink
                    '#00F5A0',  # Green
                    '#FFB800',  # Gold
                    '#FF3366',  # Red
                    '#3B82F6',  # Blue
                    '#10B981',  # Emerald
                    '#F59E0B',  # Amber
                    '#EC4899'   # Rose
                ],
                
                # Gradient colors for heatmaps
                'heatmap_scale': [
                    [0.0, '#FF3366'],    # Red (low)
                    [0.25, '#FF6B9D'],   # Pink
                    [0.5, '#FFB800'],    # Gold (medium)
                    [0.75, '#00D4FF'],   # Cyan
                    [1.0, '#00F5A0']     # Green (high)
                ],
                
                # Bin colors (9 levels for market states)
                'bin_colors': [
                    '#FF3366',  # Bin 0 - Extreme bearish
                    '#FF4D7D',  # Bin 1
                    '#FF6B9D',  # Bin 2
                    '#FFB800',  # Bin 3
                    '#FFC947',  # Bin 4 - Neutral
                    '#FFDA6B',  # Bin 5
                    '#7B61FF',  # Bin 6
                    '#00D4FF',  # Bin 7
                    '#00F5A0'   # Bin 8 - Extreme bullish
                ],
                
                # Special effects
                'glow': 'rgba(0, 212, 255, 0.3)',     # Cyan glow
                'shadow': 'rgba(0, 0, 0, 0.3)',       # Dark shadow
                'highlight': 'rgba(0, 212, 255, 0.1)', # Highlight overlay
            },
            
            'typography': {
                'font_family': 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
                'title_size': 24,
                'subtitle_size': 18,
                'label_size': 14,
                'tick_size': 12,
                'legend_size': 12,
                'annotation_size': 11,
            },
            
            'layout': {
                # Background settings
                'paper_bgcolor': '#0A0E27',
                'plot_bgcolor': '#141B35',
                
                # Font settings
                'font': {
                    'family': 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
                    'size': 14,
                    'color': '#E4E7EB'
                },
                
                # Margins
                'margin': {
                    'l': 70,
                    'r': 40,
                    't': 80,
                    'b': 70,
                    'pad': 5
                },
                
                # Title styling
                'title': {
                    'font': {
                        'size': 24,
                        'color': '#E4E7EB',
                        'family': 'Inter, -apple-system, BlinkMacSystemFont, sans-serif'
                    },
                    'x': 0.5,
                    'xanchor': 'center',
                    'y': 0.98,
                    'yanchor': 'top'
                },
                
                # Legend styling
                'showlegend': True,
                'legend': {
                    'bgcolor': 'rgba(26, 31, 58, 0.8)',
                    'bordercolor': '#2D3561',
                    'borderwidth': 1,
                    'font': {
                        'color': '#E4E7EB',
                        'size': 12
                    },
                    'orientation': 'v',
                    'yanchor': 'top',
                    'y': 0.98,
                    'xanchor': 'left',
                    'x': 1.02
                },
                
                # Axis styling
                'xaxis': {
                    'gridcolor': 'rgba(45, 53, 97, 0.3)',
                    'gridwidth': 1,
                    'linecolor': '#2D3561',
                    'linewidth': 1,
                    'tickfont': {
                        'color': '#9CA3AF',
                        'size': 11
                    },
                    'title': {
                        'font': {
                            'color': '#E4E7EB',
                            'size': 14
                        }
                    },
                    'zerolinecolor': '#4B5563',
                    'zerolinewidth': 1
                },
                
                'yaxis': {
                    'gridcolor': 'rgba(45, 53, 97, 0.3)',
                    'gridwidth': 1,
                    'linecolor': '#2D3561',
                    'linewidth': 1,
                    'tickfont': {
                        'color': '#9CA3AF',
                        'size': 11
                    },
                    'title': {
                        'font': {
                            'color': '#E4E7EB',
                            'size': 14
                        }
                    },
                    'zerolinecolor': '#4B5563',
                    'zerolinewidth': 1
                },
                
                # Hover label styling
                'hoverlabel': {
                    'bgcolor': 'rgba(26, 31, 58, 0.95)',
                    'font': {
                        'color': '#E4E7EB',
                        'size': 13,
                        'family': 'Inter, -apple-system, BlinkMacSystemFont, sans-serif'
                    },
                    'bordercolor': '#00D4FF',
                    'namelength': -1
                },
                
                # Colorway (default colors for traces)
                'colorway': [
                    '#00D4FF',  # Cyan
                    '#7B61FF',  # Purple
                    '#FF6B9D',  # Pink
                    '#00F5A0',  # Green
                    '#FFB800',  # Gold
                    '#FF3366',  # Red
                    '#3B82F6',  # Blue
                    '#10B981',  # Emerald
                ]
            }
        }
    
    def apply_dark_tech_theme(self, fig: go.Figure) -> go.Figure:
        """
        Apply unified dark tech theme to any figure
        
        Args:
            fig: Plotly figure to theme
            
        Returns:
            Themed figure
        """
        # Apply base layout
        fig.update_layout(**self.layout)
        
        # Apply to all subplots if they exist
        fig.update_xaxes(
            gridcolor=self.colors['grid'],
            linecolor=self.colors['border'],
            tickfont_color=self.colors['text_secondary'],
            title_font_color=self.colors['text_primary']
        )
        
        fig.update_yaxes(
            gridcolor=self.colors['grid'],
            linecolor=self.colors['border'],
            tickfont_color=self.colors['text_secondary'],
            title_font_color=self.colors['text_primary']
        )
        
        return fig
    
    def get_color(self, color_name: str) -> str:
        """
        Get a specific color from the theme
        
        Args:
            color_name: Name of the color (e.g., 'primary', 'success')
            
        Returns:
            Hex color code
        """
        return self.colors.get(color_name, '#FFFFFF')
    
    def get_series_colors(self, n: Optional[int] = None) -> List[str]:
        """
        Get color sequence for multiple data series
        
        Args:
            n: Number of colors needed (None for all)
            
        Returns:
            List of hex color codes
        """
        colors = self.colors['series']
        if n is None:
            return colors
        
        # Repeat colors if needed
        if n > len(colors):
            return (colors * ((n // len(colors)) + 1))[:n]
        
        return colors[:n]
    
    def get_bin_colors(self) -> List[str]:
        """Get colors for binning visualizations (9 levels)"""
        return self.colors['bin_colors']
    
    def get_gradient_colors(self, gradient_name: str = 'heatmap') -> List:
        """
        Get gradient color scale
        
        Args:
            gradient_name: Name of gradient ('heatmap', 'diverging', etc.)
            
        Returns:
            Color scale for Plotly
        """
        if gradient_name == 'heatmap':
            return self.colors['heatmap_scale']
        elif gradient_name == 'diverging':
            return [
                [0, self.colors['danger']],
                [0.5, self.colors['warning']],
                [1, self.colors['success']]
            ]
        else:
            return self.colors['heatmap_scale']
    
    def style_trace(self, trace_data: Dict[str, Any], color_index: int = 0) -> Dict[str, Any]:
        """
        Apply consistent styling to a trace
        
        Args:
            trace_data: Trace configuration dictionary
            color_index: Index for color selection
            
        Returns:
            Styled trace configuration
        """
        colors = self.get_series_colors()
        color = colors[color_index % len(colors)]
        
        # Apply color if not specified
        if 'line' in trace_data and 'color' not in trace_data['line']:
            trace_data['line']['color'] = color
        elif 'marker' in trace_data and 'color' not in trace_data['marker']:
            trace_data['marker']['color'] = color
        
        # Apply standard line width
        if 'line' in trace_data and 'width' not in trace_data['line']:
            trace_data['line']['width'] = 2
        
        # Apply standard marker size
        if 'marker' in trace_data and 'size' not in trace_data['marker']:
            trace_data['marker']['size'] = 8
        
        return trace_data
    
    def get_annotation_style(self) -> Dict[str, Any]:
        """Get consistent annotation styling"""
        return {
            'font': {
                'color': self.colors['text_primary'],
                'size': self.typography['annotation_size']
            },
            'bgcolor': 'rgba(26, 31, 58, 0.8)',
            'bordercolor': self.colors['border'],
            'borderwidth': 1
        }
    
    def get_button_style(self) -> Dict[str, Any]:
        """Get consistent button styling for controls"""
        return {
            'bgcolor': 'rgba(26, 31, 58, 0.9)',
            'activecolor': self.colors['primary'],
            'bordercolor': self.colors['border'],
            'borderwidth': 1,
            'font': {
                'color': self.colors['text_primary'],
                'size': 11
            }
        }
    
    def format_number(self, value: float, precision: int = 2) -> str:
        """
        Format number for display with consistent styling
        
        Args:
            value: Numeric value
            precision: Decimal precision
            
        Returns:
            Formatted string
        """
        if abs(value) >= 1e9:
            return f"{value/1e9:.{precision}f}B"
        elif abs(value) >= 1e6:
            return f"{value/1e6:.{precision}f}M"
        elif abs(value) >= 1e3:
            return f"{value/1e3:.{precision}f}K"
        else:
            return f"{value:.{precision}f}"