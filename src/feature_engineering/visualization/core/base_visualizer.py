"""
Base Visualizer
===============

Abstract base class that all specific visualizers must inherit.
Ensures unified structure while allowing custom implementation.
"""

from abc import ABC, abstractmethod
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from typing import Dict, List, Any, Optional, Union
import logging


class BaseVisualizer(ABC):
    """
    Abstract base class for all visualizers
    
    Provides common functionality and enforces consistent structure
    while allowing specific implementations to define their unique logic.
    """
    
    def __init__(self, 
                 data: pd.DataFrame,
                 theme_manager,
                 interaction_manager,
                 time_col: str = 'time'):
        """
        Initialize base visualizer
        
        Args:
            data: DataFrame with feature data
            theme_manager: UnifiedThemeManager instance
            interaction_manager: InteractionManager instance
            time_col: Name of time column
        """
        self.data = data.copy()
        self.theme_manager = theme_manager
        self.interaction_manager = interaction_manager
        self.time_col = time_col
        
        # Set up logging
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        
        # Prepare data
        self._prepare_data()
        
        # Get theme colors and styles
        self.colors = self.theme_manager.colors
        self.series_colors = self.theme_manager.get_series_colors()
        
        # Feature name (to be set by subclasses)
        self.feature_name = "Base Feature"
        
        self.logger.debug(f"Initialized {self.__class__.__name__} with {len(self.data)} rows")
    
    def _prepare_data(self):
        """Prepare and validate data for visualization"""
        # Ensure time column is datetime
        if self.time_col in self.data.columns:
            self.data[self.time_col] = pd.to_datetime(self.data[self.time_col])
            self.data = self.data.sort_values(self.time_col).reset_index(drop=True)
        
        # Handle missing values
        numeric_columns = self.data.select_dtypes(include=[np.number]).columns
        for col in numeric_columns:
            if self.data[col].isnull().sum() > 0:
                self.data[col] = self.data[col].interpolate(method='linear').fillna(method='bfill').fillna(method='ffill')
    
    @abstractmethod
    def create_charts(self, title: Optional[str] = None, **kwargs) -> go.Figure:
        """
        Create the main visualization
        
        This method must be implemented by all subclasses.
        It should return a Plotly figure with the specific visualization logic.
        The figure will be enhanced with unified theme and interactions by the agent.
        
        Args:
            title: Optional title for the visualization
            **kwargs: Additional parameters specific to the visualizer
            
        Returns:
            Plotly figure with the visualization
        """
        pass
    
    def get_layout_template(self) -> Dict[str, Any]:
        """Get unified layout template from theme manager"""
        return dict(self.theme_manager.layout)
    
    def get_color_palette(self) -> Dict[str, str]:
        """Get unified color palette from theme manager"""
        return self.theme_manager.colors
    
    def add_trace_with_theme(self, 
                           fig: go.Figure,
                           trace_type: str,
                           x: Union[List, np.ndarray, pd.Series],
                           y: Union[List, np.ndarray, pd.Series],
                           name: str,
                           color_index: int = 0,
                           row: Optional[int] = None,
                           col: Optional[int] = None,
                           **kwargs) -> go.Figure:
        """
        Add a trace with unified styling
        
        Args:
            fig: Plotly figure
            trace_type: Type of trace ('scatter', 'bar', 'histogram', etc.)
            x: X-axis data
            y: Y-axis data
            name: Trace name
            color_index: Index for color selection
            row: Subplot row (for subplots)
            col: Subplot column (for subplots)
            **kwargs: Additional trace parameters
            
        Returns:
            Figure with added trace
        """
        color = self.series_colors[color_index % len(self.series_colors)]
        
        # Create trace based on type
        if trace_type == 'scatter' or trace_type == 'line':
            trace = go.Scatter(
                x=x,
                y=y,
                name=name,
                line=dict(color=color, width=kwargs.get('line_width', 2)),
                mode=kwargs.get('mode', 'lines'),
                hovertemplate=kwargs.get('hovertemplate'),
                **{k: v for k, v in kwargs.items() if k not in ['line_width', 'mode', 'hovertemplate']}
            )
        elif trace_type == 'bar':
            trace = go.Bar(
                x=x,
                y=y,
                name=name,
                marker=dict(color=color),
                hovertemplate=kwargs.get('hovertemplate'),
                **{k: v for k, v in kwargs.items() if k != 'hovertemplate'}
            )
        elif trace_type == 'histogram':
            trace = go.Histogram(
                x=x,
                name=name,
                marker=dict(color=color),
                **kwargs
            )
        elif trace_type == 'heatmap':
            trace = go.Heatmap(
                x=x,
                y=y,
                z=kwargs.get('z'),
                name=name,
                colorscale=self.theme_manager.get_gradient_colors(),
                **{k: v for k, v in kwargs.items() if k != 'z'}
            )
        else:
            # Generic trace
            trace_class = getattr(go, trace_type.capitalize(), go.Scatter)
            trace = trace_class(
                x=x,
                y=y,
                name=name,
                **kwargs
            )
        
        # Add to figure (with or without subplot)
        if row is not None and col is not None:
            fig.add_trace(trace, row=row, col=col)
        else:
            fig.add_trace(trace)
        
        return fig
    
    def create_subplot_figure(self,
                            rows: int,
                            cols: int = 1,
                            subplot_titles: Optional[List[str]] = None,
                            shared_xaxes: bool = True,
                            vertical_spacing: float = 0.05,
                            row_heights: Optional[List[float]] = None) -> go.Figure:
        """
        Create subplot figure with consistent styling
        
        Args:
            rows: Number of subplot rows
            cols: Number of subplot columns
            subplot_titles: List of subplot titles
            shared_xaxes: Whether to share x-axes
            vertical_spacing: Spacing between rows
            row_heights: Relative heights of rows
            
        Returns:
            Subplot figure with theme applied
        """
        fig = make_subplots(
            rows=rows,
            cols=cols,
            shared_xaxes=shared_xaxes,
            vertical_spacing=vertical_spacing,
            row_heights=row_heights,
            subplot_titles=subplot_titles
        )
        
        # Apply subplot title styling after creation
        if subplot_titles:
            for i, annotation in enumerate(fig.layout.annotations):
                annotation.update(
                    font=dict(
                        size=16,
                        color=self.colors['text_primary'],
                        family=self.theme_manager.typography['font_family']
                    )
                )
        
        return fig
    
    def add_price_trace(self,
                       fig: go.Figure,
                       name: str = "BTC Price",
                       color_index: int = 0,
                       row: Optional[int] = None,
                       col: Optional[int] = None) -> go.Figure:
        """
        Add BTC price trace if available in data
        
        Args:
            fig: Plotly figure
            name: Trace name
            color_index: Color index
            row: Subplot row
            col: Subplot column
            
        Returns:
            Figure with price trace
        """
        if 'price' not in self.data.columns:
            self.logger.warning("Price column not found in data")
            return fig
        
        return self.add_trace_with_theme(
            fig=fig,
            trace_type='scatter',
            x=self.data[self.time_col],
            y=self.data['price'],
            name=name,
            color_index=color_index,
            row=row,
            col=col,
            hovertemplate=f'<b>{name}</b><br>Time: %{{x}}<br>Price: $%{{y:,.2f}}<extra></extra>'
        )
    
    def add_feature_trace(self,
                         fig: go.Figure,
                         feature_col: str,
                         name: Optional[str] = None,
                         color_index: int = 1,
                         row: Optional[int] = None,
                         col: Optional[int] = None,
                         trace_type: str = 'scatter') -> go.Figure:
        """
        Add a feature trace if the column exists
        
        Args:
            fig: Plotly figure
            feature_col: Column name for the feature
            name: Trace name (defaults to column name)
            color_index: Color index
            row: Subplot row
            col: Subplot column
            trace_type: Type of trace
            
        Returns:
            Figure with feature trace
        """
        if feature_col not in self.data.columns:
            self.logger.warning(f"Feature column '{feature_col}' not found in data")
            return fig
        
        if name is None:
            name = feature_col.replace('_', ' ').title()
        
        return self.add_trace_with_theme(
            fig=fig,
            trace_type=trace_type,
            x=self.data[self.time_col],
            y=self.data[feature_col],
            name=name,
            color_index=color_index,
            row=row,
            col=col,
            hovertemplate=f'<b>{name}</b><br>Time: %{{x}}<br>Value: %{{y:,.3f}}<extra></extra>'
        )
    
    def add_marker_trace(self,
                        fig: go.Figure,
                        condition_col: str,
                        marker_name: str,
                        marker_symbol: str = 'diamond',
                        color_index: int = 5,
                        row: Optional[int] = None,
                        col: Optional[int] = None) -> go.Figure:
        """
        Add markers for specific conditions
        
        Args:
            fig: Plotly figure
            condition_col: Column with boolean conditions
            marker_name: Name for the markers
            marker_symbol: Symbol type for markers
            color_index: Color index
            row: Subplot row
            col: Subplot column
            
        Returns:
            Figure with markers
        """
        if condition_col not in self.data.columns:
            self.logger.warning(f"Condition column '{condition_col}' not found in data")
            return fig
        
        # Filter data for condition
        condition_data = self.data[self.data[condition_col] == 1]
        if condition_data.empty:
            self.logger.info(f"No data points found for condition '{condition_col}'")
            return fig
        
        # Use price if available, otherwise use the condition column
        y_col = 'price' if 'price' in self.data.columns else condition_col
        
        color = self.series_colors[color_index % len(self.series_colors)]
        
        trace = go.Scatter(
            x=condition_data[self.time_col],
            y=condition_data[y_col],
            mode='markers',
            name=marker_name,
            marker=dict(
                color=color,
                size=10,
                symbol=marker_symbol,
                line=dict(color='white', width=1)
            ),
            hovertemplate=f'<b>{marker_name}</b><br>Time: %{{x}}<br>Value: %{{y:,.2f}}<extra></extra>'
        )
        
        if row is not None and col is not None:
            fig.add_trace(trace, row=row, col=col)
        else:
            fig.add_trace(trace)
        
        return fig
    
    def create_empty_figure(self, message: str = "No data available") -> go.Figure:
        """
        Create an empty figure with a message
        
        Args:
            message: Message to display
            
        Returns:
            Empty figure with message
        """
        fig = go.Figure()
        
        fig.add_annotation(
            text=message,
            xref='paper',
            yref='paper',
            x=0.5,
            y=0.5,
            xanchor='center',
            yanchor='middle',
            font=dict(
                size=18,
                color=self.colors['text_secondary']
            ),
            bgcolor=self.colors['surface'],
            bordercolor=self.colors['border'],
            borderwidth=1,
            borderpad=20
        )
        
        return fig
    
    def validate_required_columns(self, required_columns: List[str]) -> bool:
        """
        Validate that required columns exist in the data
        
        Args:
            required_columns: List of required column names
            
        Returns:
            True if all columns exist, False otherwise
        """
        missing_columns = [col for col in required_columns if col not in self.data.columns]
        
        if missing_columns:
            self.logger.error(f"Missing required columns: {missing_columns}")
            return False
        
        return True
    
    def get_data_stats(self, column: str) -> Dict[str, float]:
        """
        Get statistics for a data column
        
        Args:
            column: Column name
            
        Returns:
            Dictionary with statistics
        """
        if column not in self.data.columns:
            return {}
        
        series = self.data[column].dropna()
        
        if len(series) == 0:
            return {}
        
        return {
            'count': len(series),
            'mean': float(series.mean()),
            'std': float(series.std()),
            'min': float(series.min()),
            'max': float(series.max()),
            'median': float(series.median()),
            'q25': float(series.quantile(0.25)),
            'q75': float(series.quantile(0.75))
        }
    
    def format_title(self, title: Optional[str] = None) -> str:
        """
        Format title with consistent styling
        
        Args:
            title: Optional title override
            
        Returns:
            Formatted title
        """
        if title is None:
            title = f"{self.feature_name} Analysis"
        
        return f"🔮 {title}"