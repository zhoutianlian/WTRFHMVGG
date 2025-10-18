"""
General Purpose Visualizer
==========================

A flexible visualizer that can handle any feature data by auto-detecting
column types and creating appropriate time series visualizations.
Used as fallback for features without specialized visualizers.
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from typing import Dict, List, Any, Optional, Union, Tuple
import logging
from datetime import datetime

from ..core.base_visualizer import BaseVisualizer
from .enhanced_general_visualizer import EnhancedGeneralVisualizer


class GeneralVisualizer(BaseVisualizer):
    """
    General purpose visualizer that can handle any feature data
    
    Features:
    - Auto-detects numeric columns for visualization
    - Creates appropriate chart types based on data characteristics
    - Handles multiple metrics with subplots or secondary axes
    - Applies consistent dark tech-finance theme
    - Supports categorical and continuous variables
    """
    
    def __init__(self, 
                 data: pd.DataFrame,
                 theme_manager,
                 interaction_manager,
                 time_col: str = 'time',
                 **kwargs):
        """Initialize general visualizer with feature data"""
        
        super().__init__(data, theme_manager, interaction_manager, time_col)
        
        # Configuration for different chart types
        self.chart_configs = {
            'continuous': {'type': 'line', 'mode': 'lines'},
            'discrete': {'type': 'scatter', 'mode': 'markers'},
            'categorical': {'type': 'scatter', 'mode': 'markers'},
            'binary': {'type': 'scatter', 'mode': 'markers'},
            'percentage': {'type': 'line', 'mode': 'lines'},
            'ratio': {'type': 'line', 'mode': 'lines'}
        }
    
    def _prepare_data(self):
        """Prepare data for visualization by analyzing column types"""
        super()._prepare_data()
        
        # Analyze columns to determine visualization approach
        self.feature_columns = self._get_numeric_columns()
        self.column_analysis = self._analyze_columns()
        
        self.logger.info(
            f"📊 Prepared general visualization",
            total_columns=len(self.data.columns),
            numeric_columns=len(self.feature_columns),
            analysis_summary=len(self.column_analysis)
        )
    
    def _get_numeric_columns(self) -> List[str]:
        """Get numeric columns excluding time and index columns"""
        
        # Columns to exclude from visualization
        exclude_cols = {
            self.time_col, 'time', 'timestamp', 'date',
            'id', 'index', 'created_at', 'updated_at'
        }
        
        numeric_cols = []
        for col in self.data.columns:
            if col.lower() not in exclude_cols and pd.api.types.is_numeric_dtype(self.data[col]):
                # Skip columns that are all NaN or have no variation
                if not self.data[col].isna().all() and self.data[col].nunique() > 1:
                    numeric_cols.append(col)
        
        return numeric_cols
    
    def _analyze_columns(self) -> Dict[str, Dict[str, Any]]:
        """Analyze each column to determine optimal visualization approach"""
        
        analysis = {}
        
        for col in self.feature_columns:
            series = self.data[col].dropna()
            
            if len(series) == 0:
                continue
            
            col_analysis = {
                'name': col,
                'type': self._determine_column_type(series),
                'min': series.min(),
                'max': series.max(),
                'mean': series.mean(),
                'std': series.std(),
                'unique_count': series.nunique(),
                'null_percentage': self.data[col].isna().sum() / len(self.data) * 100
            }
            
            # Determine optimal chart configuration
            col_analysis['chart_config'] = self._get_chart_config(col, series, col_analysis)
            
            analysis[col] = col_analysis
        
        return analysis
    
    def _determine_column_type(self, series: pd.Series) -> str:
        """Determine the semantic type of a column"""
        
        unique_count = series.nunique()
        total_count = len(series)
        
        # Binary variables
        if unique_count == 2:
            return 'binary'
        
        # Categorical variables (low cardinality)
        if unique_count < 10 and total_count > 50:
            return 'categorical'
        
        # Check for percentages (values between 0 and 1)
        if series.min() >= 0 and series.max() <= 1:
            return 'percentage'
        
        # Check for ratios (positive values with some variation)
        if series.min() >= 0 and series.std() > 0:
            range_ratio = (series.max() - series.min()) / (series.mean() + 1e-8)
            if 0.1 < range_ratio < 10:
                return 'ratio'
        
        # Check for discrete values (integers with limited range)
        if series.dtype in ['int64', 'int32'] and unique_count < total_count * 0.1:
            return 'discrete'
        
        # Default to continuous
        return 'continuous'
    
    def _get_chart_config(self, col_name: str, series: pd.Series, analysis: Dict) -> Dict:
        """Get chart configuration based on column analysis"""
        
        base_config = self.chart_configs.get(analysis['type'], self.chart_configs['continuous']).copy()
        
        # Customize based on column name patterns
        col_lower = col_name.lower()
        
        if any(keyword in col_lower for keyword in ['volume', 'count', 'frequency']):
            base_config.update({'fill': 'tonexty', 'fillcolor': 'rgba(0, 212, 255, 0.1)'})
        
        elif any(keyword in col_lower for keyword in ['ratio', 'percentage', 'rate']):
            base_config.update({'mode': 'lines+markers', 'marker_size': 4})
        
        elif any(keyword in col_lower for keyword in ['signal', 'flag', 'alert', 'trigger']):
            base_config.update({'mode': 'markers', 'marker_size': 8})
        
        elif analysis['type'] == 'binary':
            base_config.update({'mode': 'markers', 'marker_size': 6, 'marker_symbol': 'diamond'})
        
        return base_config
    
    def create_enhanced_overview(self, db_manager, duration_months: Optional[int] = None) -> go.Figure:
        """Create enhanced overview dashboard using the new system"""
        try:
            enhanced_viz = EnhancedGeneralVisualizer(db_manager, self.theme_manager)
            return enhanced_viz.create_overview_dashboard(duration_months)
        except Exception as e:
            self.logger.error(f"Enhanced overview failed, falling back to standard: {e}")
            return self.create_charts(title="General Features - Fallback View")
    
    def create_charts(self, title: Optional[str] = None, **kwargs) -> go.Figure:
        """
        Create general purpose visualization charts
        
        Args:
            title: Optional title for the charts
            **kwargs: Additional configuration options
        """
        
        if not self.feature_columns:
            # Create empty figure with message
            fig = go.Figure()
            fig.add_annotation(
                text="No numeric features found for visualization",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16, color=self.theme_manager.get_text_color())
            )
            return fig
        
        # Determine subplot layout
        n_features = len(self.feature_columns)
        subplot_layout = self._determine_subplot_layout(n_features)
        
        # Create subplots
        fig = make_subplots(
            rows=subplot_layout['rows'],
            cols=subplot_layout['cols'],
            subplot_titles=[self._format_column_name(col) for col in self.feature_columns[:subplot_layout['total']]],
            vertical_spacing=0.08,
            horizontal_spacing=0.05
        )
        
        # Add traces for each feature
        for i, col in enumerate(self.feature_columns[:subplot_layout['total']]):
            row, col_pos = self._get_subplot_position(i, subplot_layout['cols'])
            self._add_feature_trace(fig, col, row, col_pos)
        
        # Apply layout and styling
        self._apply_layout(fig, title or "General Feature Visualization", subplot_layout)
        
        return fig
    
    def _determine_subplot_layout(self, n_features: int) -> Dict[str, int]:
        """Determine optimal subplot layout based on number of features"""
        
        if n_features == 1:
            return {'rows': 1, 'cols': 1, 'total': 1}
        elif n_features <= 2:
            return {'rows': 2, 'cols': 1, 'total': 2}
        elif n_features <= 4:
            return {'rows': 2, 'cols': 2, 'total': 4}
        elif n_features <= 6:
            return {'rows': 3, 'cols': 2, 'total': 6}
        elif n_features <= 9:
            return {'rows': 3, 'cols': 3, 'total': 9}
        else:
            # For many features, limit to 9 subplots and show most important ones
            return {'rows': 3, 'cols': 3, 'total': 9}
    
    def _get_subplot_position(self, index: int, cols: int) -> Tuple[int, int]:
        """Get subplot row and column position from flat index"""
        row = (index // cols) + 1
        col = (index % cols) + 1
        return row, col
    
    def _add_feature_trace(self, fig: go.Figure, col_name: str, row: int, col: int):
        """Add a trace for a specific feature column"""
        
        analysis = self.column_analysis[col_name]
        config = analysis['chart_config']
        
        # Get data for this column
        y_data = self.data[col_name].fillna(method='ffill').fillna(0)
        
        # Choose appropriate trace type
        if config['type'] == 'line':
            trace = go.Scatter(
                x=self.data[self.time_col],
                y=y_data,
                mode=config.get('mode', 'lines'),
                name=self._format_column_name(col_name),
                line=dict(
                    color=self._get_feature_color(col_name, analysis['type']),
                    width=2
                ),
                fill=config.get('fill'),
                fillcolor=config.get('fillcolor'),
                hovertemplate=self._get_hover_template(col_name, analysis)
            )
        else:
            trace = go.Scatter(
                x=self.data[self.time_col],
                y=y_data,
                mode=config.get('mode', 'markers'),
                name=self._format_column_name(col_name),
                marker=dict(
                    color=self._get_feature_color(col_name, analysis['type']),
                    size=config.get('marker_size', 6),
                    symbol=config.get('marker_symbol', 'circle')
                ),
                hovertemplate=self._get_hover_template(col_name, analysis)
            )
        
        fig.add_trace(trace, row=row, col=col)
    
    def _get_feature_color(self, col_name: str, col_type: str) -> str:
        """Get appropriate color for feature based on name and type"""
        
        # Color scheme based on feature type
        type_colors = {
            'binary': '#FF6B9D',      # Pink for binary
            'categorical': '#7B61FF',  # Purple for categorical
            'percentage': '#00F5A0',   # Green for percentages
            'ratio': '#FFB800',        # Orange for ratios
            'discrete': '#3B82F6',     # Blue for discrete
            'continuous': '#00D4FF'    # Cyan for continuous
        }
        
        # Special colors based on column name patterns
        col_lower = col_name.lower()
        if any(keyword in col_lower for keyword in ['price', 'value', 'amount']):
            return '#00F5A0'  # Green for financial values
        elif any(keyword in col_lower for keyword in ['volume', 'count']):
            return '#FFB800'  # Orange for volumes
        elif any(keyword in col_lower for keyword in ['signal', 'alert', 'flag']):
            return '#FF3366'  # Red for signals
        elif any(keyword in col_lower for keyword in ['ratio', 'percentage']):
            return '#7B61FF'  # Purple for ratios
        
        return type_colors.get(col_type, '#00D4FF')
    
    def _get_hover_template(self, col_name: str, analysis: Dict) -> str:
        """Get hover template for feature"""
        
        # Format values based on type
        if analysis['type'] == 'percentage':
            value_format = '.2%'
        elif analysis['type'] == 'ratio':
            value_format = '.3f'
        elif analysis['type'] in ['discrete', 'binary']:
            value_format = 'd'
        else:
            value_format = '.2f'
        
        return f"""
        <b>{self._format_column_name(col_name)}</b><br>
        Time: %{{x}}<br>
        Value: %{{y:{value_format}}}<br>
        Type: {analysis['type'].title()}
        <extra></extra>
        """
    
    def _format_column_name(self, col_name: str) -> str:
        """Format column name for display"""
        
        # Convert snake_case to Title Case
        formatted = col_name.replace('_', ' ').title()
        
        # Handle common abbreviations
        abbreviations = {
            'Rpn': 'RPN',
            'Cwt': 'CWT',
            'Kf': 'KF',
            'Fll': 'FLL',
            'Fsl': 'FSL',
            'Lld': 'LLD',
            'Rsi': 'RSI',
            'Macd': 'MACD',
            'Kama': 'KAMA',
            'Ema': 'EMA',
            'Garch': 'GARCH',
            'Roc': 'ROC'
        }
        
        for abbr, replacement in abbreviations.items():
            formatted = formatted.replace(abbr, replacement)
        
        return formatted
    
    def _apply_layout(self, fig: go.Figure, title: str, subplot_layout: Dict):
        """Apply layout and styling to the figure"""
        
        fig.update_layout(
            title=dict(
                text=title,
                font=dict(size=24, color=self.theme_manager.get_text_color()),
                x=0.5
            ),
            showlegend=False,  # Hide legend for subplots to save space
            plot_bgcolor=self.theme_manager.get_background_color(),
            paper_bgcolor=self.theme_manager.get_background_color(),
            font=dict(color=self.theme_manager.get_text_color()),
            height=200 + (subplot_layout['rows'] * 300),  # Dynamic height based on rows
            margin=dict(t=80, b=50, l=60, r=50)
        )
        
        # Update axes for all subplots
        for i in range(1, subplot_layout['total'] + 1):
            row, col = self._get_subplot_position(i - 1, subplot_layout['cols'])
            
            # Update x-axes
            fig.update_xaxes(
                gridcolor=self.theme_manager.get_grid_color(),
                gridwidth=1,
                tickfont=dict(color=self.theme_manager.get_text_color()),
                row=row, col=col
            )
            
            # Update y-axes  
            fig.update_yaxes(
                gridcolor=self.theme_manager.get_grid_color(),
                gridwidth=1,
                tickfont=dict(color=self.theme_manager.get_text_color()),
                row=row, col=col
            )
        
        # Update subplot titles styling
        fig.update_annotations(
            font=dict(size=14, color=self.theme_manager.get_text_color())
        )
    
    def get_chart_type(self) -> str:
        """Return the chart type identifier"""
        return "general"
    
    def get_required_columns(self) -> List[str]:
        """Return required columns (just time column)"""
        return [self.time_col]
    
    def validate_data(self) -> bool:
        """Validate that data is suitable for visualization"""
        
        if self.data.empty:
            self.logger.warning("Empty dataset for general visualization")
            return False
        
        if self.time_col not in self.data.columns:
            self.logger.warning(f"Time column '{self.time_col}' not found")
            return False
        
        if not self.feature_columns:
            self.logger.warning("No numeric columns found for visualization")
            return False
        
        return True