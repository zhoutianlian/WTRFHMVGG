"""
Base Visualizer Classes
======================

Provides the foundation for all feature visualization components
in the BTC quantitative trading dashboard.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Tuple, Union
from datetime import datetime
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from dataclasses import dataclass
import json

from ...utils.logging import get_logger
from ...utils.helpers.time_utils import TimeRangeCalculator, get_chart_title_with_range

@dataclass
class ChartConfig:
    """Configuration for chart appearance and behavior"""
    title: str
    height: int = 400
    width: Optional[int] = None
    show_legend: bool = True
    show_tools: bool = True
    theme: str = "dark_tech_finance"
    responsive: bool = True
    
class ThemeManager:
    """Manages consistent tech-finance theming across all charts"""
    
    TECH_FINANCE_THEME = {
        'layout': {
            'paper_bgcolor': '#0f1419',
            'plot_bgcolor': '#161b22', 
            'font': {
                'family': 'Inter, system-ui, -apple-system, sans-serif',
                'color': '#e6edf3',
                'size': 12
            },
            'title': {
                'font': {
                    'size': 18,
                    'color': '#e6edf3',
                    'family': 'Inter, system-ui, sans-serif'
                },
                'x': 0.5,
                'xanchor': 'center'
            },
            'xaxis': {
                'gridcolor': '#30363d',
                'linecolor': '#30363d',
                'tickcolor': '#8b949e',
                'tickfont': {'color': '#8b949e'},
                'title': {'font': {'color': '#8b949e'}}
            },
            'yaxis': {
                'gridcolor': '#30363d',
                'linecolor': '#30363d', 
                'tickcolor': '#8b949e',
                'tickfont': {'color': '#8b949e'},
                'title': {'font': {'color': '#8b949e'}}
            },
            'legend': {
                'bgcolor': 'rgba(22, 27, 34, 0.8)',
                'bordercolor': '#30363d',
                'font': {'color': '#e6edf3'}
            },
            'hovermode': 'x unified',
            'hoverlabel': {
                'bgcolor': '#161b22',
                'bordercolor': '#f7931a',
                'font': {'color': '#e6edf3'}
            }
        },
        'colors': {
            'primary': '#f7931a',      # Bitcoin orange
            'profit': '#00ff88',       # Green for gains
            'loss': '#ff4757',         # Red for losses  
            'neutral': '#8b949e',      # Grey for neutral
            'background': '#0f1419',   # Deep background
            'surface': '#161b22',      # Card background
            'border': '#30363d',       # Subtle borders
            'text_primary': '#e6edf3', # White text
            'text_secondary': '#8b949e' # Grey text
        }
    }
    
    @classmethod
    def apply_theme(cls, fig: go.Figure, config: ChartConfig) -> go.Figure:
        """Apply tech-finance theme to a plotly figure"""
        theme = cls.TECH_FINANCE_THEME
        
        # Apply layout theme
        fig.update_layout(**theme['layout'])
        
        # Set title
        if config.title:
            fig.update_layout(title=config.title)
        
        # Set dimensions
        if config.height:
            fig.update_layout(height=config.height)
        if config.width:
            fig.update_layout(width=config.width)
            
        # Configure legend
        if not config.show_legend:
            fig.update_layout(showlegend=False)
        
        # Configure responsiveness
        if config.responsive:
            fig.update_layout(
                autosize=True,
                margin=dict(l=20, r=20, t=40, b=20)
            )
        
        return fig
    
    @classmethod
    def get_color(cls, color_name: str) -> str:
        """Get color from theme palette"""
        return cls.TECH_FINANCE_THEME['colors'].get(color_name, '#8b949e')

class BaseVisualizer(ABC):
    """
    Abstract base class for all feature visualizers
    """
    
    def __init__(self, category: str):
        """
        Initialize base visualizer
        
        Args:
            category: Feature category this visualizer handles
        """
        self.category = category
        self.logger = get_logger('charts')
        self.theme_manager = ThemeManager()
    
    def prepare_data(self, data: pd.DataFrame, 
                    time_range: Tuple[Optional[datetime], datetime]) -> pd.DataFrame:
        """
        Prepare and filter data for visualization
        
        Args:
            data: Raw data
            time_range: Time range to filter
            
        Returns:
            Filtered and prepared data
        """
        if data.empty:
            return data
        
        # Ensure time column exists
        if 'time' not in data.columns and 'timestamp' not in data.columns:
            self.logger.warning(f"No time column found in data for {self.category}")
            return data
        
        # Standardize time column name
        time_col = 'time' if 'time' in data.columns else 'timestamp'
        if time_col != 'time':
            data = data.rename(columns={time_col: 'time'})
        
        # Convert to datetime if needed
        if not pd.api.types.is_datetime64_any_dtype(data['time']):
            data['time'] = pd.to_datetime(data['time'])
        
        # Apply time filtering
        start_time, end_time = time_range
        if start_time is not None:
            data = data[(data['time'] >= start_time) & (data['time'] <= end_time)]
        else:
            data = data[data['time'] <= end_time]
        
        # Sort by time
        data = data.sort_values('time').reset_index(drop=True)
        
        self.logger.debug(f"Prepared {len(data)} data points for {self.category} visualization")
        
        return data
    
    def create_empty_chart(self, message: str = "No data available") -> go.Figure:
        """
        Create an empty chart with a message
        
        Args:
            message: Message to display
            
        Returns:
            Empty plotly figure
        """
        fig = go.Figure()
        fig.add_annotation(
            text=message,
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=16, color=self.theme_manager.get_color('text_secondary'))
        )
        
        config = ChartConfig(title=f"{self.category.title()} - {message}")
        return self.theme_manager.apply_theme(fig, config)
    
    def add_time_selector_features(self, fig: go.Figure) -> go.Figure:
        """
        Add interactive time selector features to chart
        
        Args:
            fig: Plotly figure
            
        Returns:
            Enhanced figure with time controls
        """
        fig.update_layout(
            xaxis=dict(
                rangeselector=dict(
                    buttons=list([
                        dict(count=1, label="1H", step="hour", stepmode="backward"),
                        dict(count=24, label="1D", step="hour", stepmode="backward"), 
                        dict(count=7, label="1W", step="day", stepmode="backward"),
                        dict(count=30, label="1M", step="day", stepmode="backward"),
                        dict(step="all")
                    ]),
                    bgcolor=self.theme_manager.get_color('surface'),
                    activecolor=self.theme_manager.get_color('primary'),
                    bordercolor=self.theme_manager.get_color('border'),
                    font=dict(color=self.theme_manager.get_color('text_primary'))
                ),
                rangeslider=dict(
                    visible=True,
                    bgcolor=self.theme_manager.get_color('surface'),
                    bordercolor=self.theme_manager.get_color('border')
                ),
                type="date"
            )
        )
        return fig
    
    def add_crosshair_cursor(self, fig: go.Figure) -> go.Figure:
        """
        Add crosshair cursor for precise data reading
        
        Args:
            fig: Plotly figure
            
        Returns:
            Enhanced figure with crosshair
        """
        fig.update_layout(
            hovermode='x unified',
            hoverdistance=10,
        )
        
        # Add custom JavaScript for crosshair (will be handled by frontend)
        fig.update_layout(
            annotations=[
                dict(
                    text="",
                    showarrow=False,
                    xref="paper", yref="paper",
                    x=0, y=0,
                    bgcolor="rgba(0,0,0,0)",
                    bordercolor="rgba(0,0,0,0)"
                )
            ]
        )
        
        return fig
    
    @abstractmethod
    def create_chart(self, data: pd.DataFrame, 
                    time_range: Tuple[Optional[datetime], datetime],
                    config: Optional[ChartConfig] = None) -> go.Figure:
        """
        Create the main chart for this feature category
        
        Args:
            data: Feature data
            time_range: Time range for filtering
            config: Chart configuration
            
        Returns:
            Plotly figure
        """
        pass
    
    def create_summary_metrics(self, data: pd.DataFrame) -> Dict[str, Any]:
        """
        Create summary metrics for the dashboard
        
        Args:
            data: Feature data
            
        Returns:
            Dictionary of summary metrics
        """
        if data.empty:
            return {}
        
        metrics = {
            'data_points': len(data),
            'time_range': {
                'start': data['time'].min().isoformat() if 'time' in data.columns else None,
                'end': data['time'].max().isoformat() if 'time' in data.columns else None
            },
            'category': self.category
        }
        
        return metrics
    
    def create_chart_with_controls(self, data: pd.DataFrame,
                                  time_range: Tuple[Optional[datetime], datetime],
                                  config: Optional[ChartConfig] = None) -> Dict[str, Any]:
        """
        Create chart with full dashboard integration
        
        Args:
            data: Feature data
            time_range: Time range for filtering
            config: Chart configuration
            
        Returns:
            Dictionary with chart and metadata
        """
        start_time = datetime.now()
        
        try:
            # Prepare data
            prepared_data = self.prepare_data(data, time_range)
            
            if prepared_data.empty:
                fig = self.create_empty_chart("No data available for selected time range")
            else:
                # Create main chart
                fig = self.create_chart(prepared_data, time_range, config)
                
                # Add interactive features
                fig = self.add_time_selector_features(fig)
                fig = self.add_crosshair_cursor(fig)
            
            # Calculate processing time
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            # Log chart creation
            self.logger.info(
                f"Chart created for {self.category}",
                extra={
                    'category': 'charts',
                    'component': 'visualizer',
                    'chart_category': self.category,
                    'data_points': len(prepared_data),
                    'duration_ms': duration_ms
                }
            )
            
            # Create response
            response = {
                'chart': json.loads(fig.to_json()),
                'metadata': {
                    'category': self.category,
                    'data_points': len(prepared_data),
                    'time_range': {
                        'start': time_range[0].isoformat() if time_range[0] else None,
                        'end': time_range[1].isoformat()
                    },
                    'processing_time_ms': duration_ms,
                    'generated_at': datetime.now().isoformat()
                },
                'summary_metrics': self.create_summary_metrics(prepared_data),
                'status': 'success'
            }
            
            return response
            
        except Exception as e:
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            self.logger.error(
                f"Chart creation failed for {self.category}: {str(e)}",
                extra={
                    'category': 'charts',
                    'component': 'visualizer', 
                    'chart_category': self.category,
                    'duration_ms': duration_ms,
                    'error': str(e)
                }
            )
            
            # Return error response
            error_fig = self.create_empty_chart(f"Error: {str(e)}")
            return {
                'chart': json.loads(error_fig.to_json()),
                'metadata': {
                    'category': self.category,
                    'error': str(e),
                    'processing_time_ms': duration_ms,
                    'generated_at': datetime.now().isoformat()
                },
                'status': 'error',
                'message': str(e)
            }

class MultiPanelVisualizer(BaseVisualizer):
    """Base class for visualizers that create multiple chart panels"""
    
    def create_subplot_figure(self, rows: int, cols: int = 1,
                             subplot_titles: Optional[List[str]] = None,
                             config: Optional[ChartConfig] = None) -> go.Figure:
        """
        Create a subplot figure with consistent theming
        
        Args:
            rows: Number of subplot rows
            cols: Number of subplot columns
            subplot_titles: Titles for each subplot
            config: Chart configuration
            
        Returns:
            Subplot figure
        """
        fig = make_subplots(
            rows=rows, cols=cols,
            subplot_titles=subplot_titles,
            vertical_spacing=0.08,
            horizontal_spacing=0.05
        )
        
        # Apply theme
        if config is None:
            config = ChartConfig(title=f"{self.category.title()} Analysis")
        
        fig = self.theme_manager.apply_theme(fig, config)
        
        return fig