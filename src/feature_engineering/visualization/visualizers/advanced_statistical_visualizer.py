"""
Advanced Statistical Visualizer
===============================

Specialized visualizer for statistical features including statistical moments,
spike ratios, Kalman slope estimation, and other advanced statistical measures
with distribution analysis and significance testing.
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
import logging
from scipy import stats

from ..core.base_visualizer import BaseVisualizer


class AdvancedStatisticalVisualizer(BaseVisualizer):
    """
    Specialized visualizer for advanced statistical features
    
    Features:
    - Statistical moments visualization (skewness, kurtosis)
    - Distribution analysis and normality tests
    - Spike ratio analysis with threshold highlighting
    - Kalman filter slope estimation
    - Correlation matrices and statistical relationships
    - Confidence intervals and statistical significance
    """
    
    def __init__(self, 
                 data: pd.DataFrame,
                 theme_manager,
                 interaction_manager,
                 time_col: str = 'time',
                 **kwargs):
        """Initialize advanced statistical visualizer"""
        
        super().__init__(data, theme_manager, interaction_manager, time_col)
        
        # Statistical feature patterns
        self.statistical_patterns = {
            'moments': ['skewness', 'kurtosis', 'jarque_bera'],
            'spike_ratios': ['spike', 'ratio'],
            'slopes': ['slope', 'trend', 'kalman_slope'],
            'distributions': ['percentile', 'quantile', 'distribution'],
            'tests': ['test', 'p_value', 'statistic'],
            'correlations': ['corr', 'correlation']
        }
        
    def _prepare_data(self):
        """Prepare statistical data for visualization"""
        super()._prepare_data()
        
        # Categorize statistical features
        self.statistical_features = self._categorize_statistical_features()
        
        # Calculate additional statistical metrics
        self._calculate_additional_statistics()
        
        # Detect statistical anomalies
        self._detect_statistical_anomalies()
        
        self.logger.info(
            f"📊 Prepared advanced statistical visualization",
            feature_categories=len(self.statistical_features),
            total_features=sum(len(features) for features in self.statistical_features.values()),
            total_records=len(self.data)
        )
    
    def _categorize_statistical_features(self) -> Dict[str, List[str]]:
        """Categorize columns by statistical feature type"""
        
        categorized = {category: [] for category in self.statistical_patterns.keys()}
        
        for col in self.data.columns:
            if col == self.time_col or not pd.api.types.is_numeric_dtype(self.data[col]):
                continue
            
            col_lower = col.lower()
            
            # Check each pattern category
            for category, patterns in self.statistical_patterns.items():
                if any(pattern in col_lower for pattern in patterns):
                    if not self.data[col].isna().all():
                        categorized[category].append(col)
                    break
            
            # Default category for unmatched numeric columns
            else:
                if not self.data[col].isna().all():
                    # Try to infer type from data characteristics
                    series = self.data[col].dropna()
                    if len(series) > 10:
                        # Check for bounded values (might be ratios/percentiles)
                        if series.min() >= 0 and series.max() <= 1:
                            categorized['distributions'].append(col)
                        elif series.min() >= -1 and series.max() <= 1:
                            categorized['correlations'].append(col)
                        elif 'spike' in col_lower or 'ratio' in col_lower:
                            categorized['spike_ratios'].append(col)
        
        # Remove empty categories
        return {k: v for k, v in categorized.items() if v}
    
    def _calculate_additional_statistics(self):
        """Calculate additional statistical metrics"""
        
        # Find numeric columns for analysis
        numeric_cols = []
        for col in self.data.columns:
            if col != self.time_col and pd.api.types.is_numeric_dtype(self.data[col]):
                if not self.data[col].isna().all() and self.data[col].nunique() > 5:
                    numeric_cols.append(col)
        
        if len(numeric_cols) < 2:
            return
        
        # Calculate rolling correlation matrix
        window = min(60, len(self.data) // 4)
        if window > 10:
            # Calculate pairwise correlations for key variables
            key_cols = numeric_cols[:5]  # Limit to avoid too many combinations
            
            for i, col1 in enumerate(key_cols):
                for col2 in key_cols[i+1:]:
                    corr_name = f'corr_{col1}_{col2}'
                    self.data[corr_name] = (
                        self.data[col1].rolling(window)
                        .corr(self.data[col2])
                    )
                    
                    if 'correlations' not in self.statistical_features:
                        self.statistical_features['correlations'] = []
                    
                    if corr_name not in self.statistical_features['correlations']:
                        self.statistical_features['correlations'].append(corr_name)
        
        # Calculate rolling statistical moments if not present
        if 'moments' not in self.statistical_features or not self.statistical_features['moments']:
            primary_col = numeric_cols[0]
            
            if len(self.data) > 30:
                rolling_window = min(30, len(self.data) // 3)
                
                rolling_data = self.data[primary_col].rolling(rolling_window)
                self.data[f'{primary_col}_skewness'] = rolling_data.skew()
                self.data[f'{primary_col}_kurtosis'] = rolling_data.kurt()
                
                if 'moments' not in self.statistical_features:
                    self.statistical_features['moments'] = []
                
                self.statistical_features['moments'].extend([
                    f'{primary_col}_skewness',
                    f'{primary_col}_kurtosis'
                ])
    
    def _detect_statistical_anomalies(self):
        """Detect statistical anomalies and outliers"""
        
        # Detect outliers in statistical features
        for category, features in self.statistical_features.items():
            for feature in features:
                if feature in self.data.columns:
                    series = self.data[feature].dropna()
                    
                    if len(series) > 10:
                        # Calculate z-score based outliers
                        z_scores = np.abs(stats.zscore(series))
                        outliers = z_scores > 3
                        
                        self.data[f'{feature}_outlier'] = False
                        self.data.loc[series.index[outliers], f'{feature}_outlier'] = True
                        
                        # Calculate statistical significance
                        if category == 'moments':
                            # For moments, check if significantly different from normal
                            if 'skewness' in feature:
                                # Skewness test (should be close to 0 for normal)
                                self.data[f'{feature}_significant'] = np.abs(series) > 0.5
                            elif 'kurtosis' in feature:
                                # Kurtosis test (should be close to 3 for normal)
                                self.data[f'{feature}_significant'] = np.abs(series - 3) > 1
    
    def create_charts(self, title: Optional[str] = None, **kwargs) -> go.Figure:
        """
        Create comprehensive advanced statistical visualization
        
        Args:
            title: Optional title for the visualization
            **kwargs: Additional configuration
        """
        
        if not self.statistical_features:
            # Create empty figure with message
            fig = go.Figure()
            fig.add_annotation(
                text="No statistical features found for visualization",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16, color=self.theme_manager.get_text_color())
            )
            return fig
        
        # Determine subplot layout
        subplot_config = self._determine_subplot_layout()
        
        fig = make_subplots(
            rows=subplot_config['rows'],
            cols=subplot_config['cols'],
            subplot_titles=subplot_config['titles'],
            specs=subplot_config['specs'],
            vertical_spacing=0.08,
            horizontal_spacing=0.1
        )
        
        current_row = 1
        
        # Add statistical moments
        if 'moments' in self.statistical_features:
            self._add_moments_visualization(fig, current_row, 1)
            if subplot_config['cols'] > 1:
                self._add_moments_distribution(fig, current_row, 2)
            current_row += 1
        
        # Add spike ratios
        if 'spike_ratios' in self.statistical_features:
            col = 1 if subplot_config['cols'] == 1 else 1
            self._add_spike_ratios_visualization(fig, current_row, col)
            if subplot_config['cols'] > 1 and len(self.statistical_features['spike_ratios']) > 1:
                self._add_spike_ratios_comparison(fig, current_row, 2)
            current_row += 1
        
        # Add slope analysis
        if 'slopes' in self.statistical_features:
            self._add_slopes_visualization(fig, current_row, 1)
            current_row += 1
        
        # Add correlation analysis
        if 'correlations' in self.statistical_features:
            self._add_correlations_visualization(fig, current_row, 1)
            if subplot_config['cols'] > 1:
                self._add_correlation_heatmap(fig, current_row, 2)
            current_row += 1
        
        # Add distribution analysis
        if 'distributions' in self.statistical_features:
            self._add_distributions_visualization(fig, current_row, 1)
        
        # Apply layout and styling
        self._apply_layout(fig, title or "Advanced Statistical Analysis", subplot_config)
        
        return fig
    
    def _determine_subplot_layout(self) -> Dict[str, Any]:
        """Determine optimal subplot layout"""
        
        subplot_count = len(self.statistical_features)
        
        if subplot_count == 1:
            return {
                'rows': 1, 'cols': 2,
                'titles': ['Time Series', 'Distribution'],
                'specs': [[{"secondary_y": False}, {"secondary_y": False}]]
            }
        elif subplot_count <= 2:
            return {
                'rows': 2, 'cols': 2,
                'titles': ['Moments Time Series', 'Moments Distribution', 
                          'Secondary Analysis', ''],
                'specs': [[{"secondary_y": False}, {"secondary_y": False}],
                         [{"secondary_y": False}, {"secondary_y": False}]]
            }
        elif subplot_count <= 4:
            return {
                'rows': 3, 'cols': 2,
                'titles': ['Moments', 'Distributions', 
                          'Spike Ratios', 'Correlations',
                          'Slopes', 'Statistical Tests'],
                'specs': [[{"secondary_y": False}, {"secondary_y": False}],
                         [{"secondary_y": False}, {"secondary_y": False}],
                         [{"secondary_y": False}, {"secondary_y": False}]]
            }
        else:
            return {
                'rows': 3, 'cols': 2,
                'titles': ['Primary Analysis', 'Secondary Analysis',
                          'Correlations', 'Distributions', 
                          'Combined View', ''],
                'specs': [[{"secondary_y": False}, {"secondary_y": False}],
                         [{"secondary_y": False}, {"secondary_y": False}],
                         [{"colspan": 2, "secondary_y": False}, None]]
            }
    
    def _add_moments_visualization(self, fig: go.Figure, row: int, col: int):
        """Add statistical moments time series"""
        
        if 'moments' not in self.statistical_features:
            return
        
        colors = ['#FF6B9D', '#7B61FF', '#FFB800']
        
        for i, moment_col in enumerate(self.statistical_features['moments']):
            
            # Determine line style based on moment type
            line_style = {}
            if 'skewness' in moment_col.lower():
                line_style = {'width': 2, 'dash': 'solid'}
            elif 'kurtosis' in moment_col.lower():
                line_style = {'width': 2, 'dash': 'dot'}
            else:
                line_style = {'width': 1.5}
            
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=self.data[moment_col],
                    mode='lines',
                    name=self._format_column_name(moment_col),
                    line=dict(color=colors[i % len(colors)], **line_style),
                    hovertemplate=f"""
                    <b>{self._format_column_name(moment_col)}</b><br>
                    Time: %{{x}}<br>
                    Value: %{{y:.3f}}<br>
                    <extra></extra>
                    """
                ),
                row=row, col=col
            )
            
            # Add significance highlighting if available
            if f'{moment_col}_significant' in self.data.columns:
                significant_points = self.data[self.data[f'{moment_col}_significant']]
                if not significant_points.empty:
                    fig.add_trace(
                        go.Scatter(
                            x=significant_points[self.time_col],
                            y=significant_points[moment_col],
                            mode='markers',
                            name=f'{self._format_column_name(moment_col)} Significant',
                            marker=dict(
                                color='rgba(255, 51, 102, 0.8)',
                                size=8,
                                symbol='diamond'
                            ),
                            showlegend=False
                        ),
                        row=row, col=col
                    )
        
        # Add reference lines for moments
        if any('skewness' in col.lower() for col in self.statistical_features['moments']):
            fig.add_hline(y=0, line=dict(color='rgba(255, 255, 255, 0.3)', width=1), 
                         annotation_text="Normal Skewness", row=row, col=col)
        
        if any('kurtosis' in col.lower() for col in self.statistical_features['moments']):
            fig.add_hline(y=3, line=dict(color='rgba(255, 255, 255, 0.3)', width=1), 
                         annotation_text="Normal Kurtosis", row=row, col=col)
    
    def _add_moments_distribution(self, fig: go.Figure, row: int, col: int):
        """Add distribution analysis for moments"""
        
        if 'moments' not in self.statistical_features:
            return
        
        for moment_col in self.statistical_features['moments'][:2]:  # Limit to avoid clutter
            
            data_clean = self.data[moment_col].dropna()
            
            if len(data_clean) > 10:
                # Create histogram
                fig.add_trace(
                    go.Histogram(
                        x=data_clean,
                        name=f'{self._format_column_name(moment_col)} Dist',
                        opacity=0.7,
                        nbinsx=30,
                        hovertemplate="""
                        <b>%{fullData.name}</b><br>
                        Value: %{x:.3f}<br>
                        Count: %{y}<br>
                        <extra></extra>
                        """
                    ),
                    row=row, col=col
                )
    
    def _add_spike_ratios_visualization(self, fig: go.Figure, row: int, col: int):
        """Add spike ratios time series"""
        
        if 'spike_ratios' not in self.statistical_features:
            return
        
        colors = ['#00D4FF', '#FFB800', '#00F5A0']
        
        for i, spike_col in enumerate(self.statistical_features['spike_ratios']):
            
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=self.data[spike_col],
                    mode='lines',
                    name=self._format_column_name(spike_col),
                    line=dict(color=colors[i % len(colors)], width=2),
                    hovertemplate=f"""
                    <b>{self._format_column_name(spike_col)}</b><br>
                    Time: %{{x}}<br>
                    Ratio: %{{y:.3f}}<br>
                    <extra></extra>
                    """
                ),
                row=row, col=col
            )
        
        # Add threshold lines for spike detection
        fig.add_hline(y=1, line=dict(color='rgba(255, 255, 255, 0.4)', width=1), 
                     annotation_text="Baseline", row=row, col=col)
        
        # Add spike thresholds
        for threshold, color, name in [(1.5, '#FFB800', 'Moderate'), (2.0, '#FF3366', 'High')]:
            fig.add_hline(y=threshold, 
                         line=dict(color=color, width=1, dash='dash'),
                         annotation_text=f'{name} Spike', row=row, col=col)
    
    def _add_spike_ratios_comparison(self, fig: go.Figure, row: int, col: int):
        """Add spike ratios comparison scatter plot"""
        
        if 'spike_ratios' not in self.statistical_features or len(self.statistical_features['spike_ratios']) < 2:
            return
        
        spike1 = self.statistical_features['spike_ratios'][0]
        spike2 = self.statistical_features['spike_ratios'][1]
        
        fig.add_trace(
            go.Scatter(
                x=self.data[spike1],
                y=self.data[spike2],
                mode='markers',
                name=f'{self._format_column_name(spike2)} vs {self._format_column_name(spike1)}',
                marker=dict(
                    color=self.data.index,
                    colorscale='Viridis',
                    size=6,
                    opacity=0.7
                ),
                hovertemplate=f"""
                <b>Spike Comparison</b><br>
                {self._format_column_name(spike1)}: %{{x:.3f}}<br>
                {self._format_column_name(spike2)}: %{{y:.3f}}<br>
                <extra></extra>
                """
            ),
            row=row, col=col
        )
        
        # Add diagonal reference line
        max_val = max(self.data[spike1].max(), self.data[spike2].max())
        min_val = min(self.data[spike1].min(), self.data[spike2].min())
        
        fig.add_trace(
            go.Scatter(
                x=[min_val, max_val],
                y=[min_val, max_val],
                mode='lines',
                name='Equal Spikes',
                line=dict(color='rgba(255, 255, 255, 0.4)', width=1, dash='dash'),
                showlegend=False
            ),
            row=row, col=col
        )
    
    def _add_slopes_visualization(self, fig: go.Figure, row: int, col: int):
        """Add slope estimation visualization"""
        
        if 'slopes' not in self.statistical_features:
            return
        
        for slope_col in self.statistical_features['slopes']:
            
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=self.data[slope_col],
                    mode='lines',
                    name=self._format_column_name(slope_col),
                    line=dict(color='#7B61FF', width=2),
                    hovertemplate=f"""
                    <b>{self._format_column_name(slope_col)}</b><br>
                    Time: %{{x}}<br>
                    Slope: %{{y:.4f}}<br>
                    <extra></extra>
                    """
                ),
                row=row, col=col
            )
        
        # Add zero line for slope interpretation
        fig.add_hline(y=0, line=dict(color='rgba(255, 255, 255, 0.3)', width=1), 
                     annotation_text="No Trend", row=row, col=col)
    
    def _add_correlations_visualization(self, fig: go.Figure, row: int, col: int):
        """Add correlation time series"""
        
        if 'correlations' not in self.statistical_features:
            return
        
        colors = ['#00F5A0', '#FF6B9D', '#FFB800']
        
        for i, corr_col in enumerate(self.statistical_features['correlations'][:3]):  # Limit display
            
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=self.data[corr_col],
                    mode='lines',
                    name=self._format_column_name(corr_col),
                    line=dict(color=colors[i % len(colors)], width=2),
                    hovertemplate=f"""
                    <b>{self._format_column_name(corr_col)}</b><br>
                    Time: %{{x}}<br>
                    Correlation: %{{y:.3f}}<br>
                    <extra></extra>
                    """
                ),
                row=row, col=col
            )
        
        # Add correlation strength reference lines
        for level, name in [(0.7, 'Strong+'), (-0.7, 'Strong-'), (0, 'No Correlation')]:
            fig.add_hline(y=level, 
                         line=dict(color='rgba(255, 255, 255, 0.3)', width=1, dash='dot'),
                         annotation_text=name, row=row, col=col)
    
    def _add_correlation_heatmap(self, fig: go.Figure, row: int, col: int):
        """Add correlation heatmap if multiple correlations exist"""
        
        if 'correlations' not in self.statistical_features or len(self.statistical_features['correlations']) < 2:
            return
        
        # Get correlation matrix for the last time point
        corr_data = self.data[self.statistical_features['correlations']].iloc[-1:]
        
        if not corr_data.empty:
            fig.add_trace(
                go.Bar(
                    x=[self._format_column_name(col) for col in self.statistical_features['correlations']],
                    y=corr_data.iloc[0].values,
                    name='Latest Correlations',
                    marker=dict(
                        color=corr_data.iloc[0].values,
                        colorscale='RdBu',
                        cmin=-1,
                        cmax=1,
                        colorbar=dict(title="Correlation")
                    ),
                    hovertemplate="""
                    <b>%{x}</b><br>
                    Correlation: %{y:.3f}<br>
                    <extra></extra>
                    """
                ),
                row=row, col=col
            )
    
    def _add_distributions_visualization(self, fig: go.Figure, row: int, col: int):
        """Add distribution analysis"""
        
        if 'distributions' not in self.statistical_features:
            return
        
        for dist_col in self.statistical_features['distributions']:
            
            fig.add_trace(
                go.Scatter(
                    x=self.data[self.time_col],
                    y=self.data[dist_col],
                    mode='lines',
                    name=self._format_column_name(dist_col),
                    line=dict(color='#3B82F6', width=2),
                    hovertemplate=f"""
                    <b>{self._format_column_name(dist_col)}</b><br>
                    Time: %{{x}}<br>
                    Value: %{{y:.3f}}<br>
                    <extra></extra>
                    """
                ),
                row=row, col=col
            )
    
    def _format_column_name(self, col_name: str) -> str:
        """Format column name for display"""
        
        formatted = col_name.replace('_', ' ').title()
        
        replacements = {
            'Jarque Bera': 'Jarque-Bera',
            'P Value': 'p-value',
            'Corr': 'Correlation',
            'Kalman': 'Kalman',
            'Roc': 'ROC'
        }
        
        for old, new in replacements.items():
            formatted = formatted.replace(old, new)
        
        return formatted
    
    def _apply_layout(self, fig: go.Figure, title: str, subplot_config: Dict):
        """Apply layout and styling"""
        
        fig.update_layout(
            title=dict(
                text=title,
                font=dict(size=24, color=self.theme_manager.get_text_color()),
                x=0.5
            ),
            plot_bgcolor=self.theme_manager.get_background_color(),
            paper_bgcolor=self.theme_manager.get_background_color(),
            font=dict(color=self.theme_manager.get_text_color()),
            showlegend=True,
            legend=dict(
                bgcolor='rgba(26, 31, 58, 0.8)',
                bordercolor=self.theme_manager.get_border_color(),
                borderwidth=1
            ),
            height=300 + (subplot_config['rows'] * 250)
        )
        
        # Update axes
        fig.update_xaxes(
            gridcolor=self.theme_manager.get_grid_color(),
            gridwidth=1,
            tickfont=dict(color=self.theme_manager.get_text_color())
        )
        
        fig.update_yaxes(
            gridcolor=self.theme_manager.get_grid_color(),
            gridwidth=1,
            tickfont=dict(color=self.theme_manager.get_text_color())
        )
    
    def get_chart_type(self) -> str:
        """Return chart type identifier"""
        return "advanced_statistical"
    
    def get_required_columns(self) -> List[str]:
        """Return required columns"""
        all_features = []
        for features in self.statistical_features.values():
            all_features.extend(features)
        return [self.time_col] + all_features
    
    def validate_data(self) -> bool:
        """Validate data for statistical visualization"""
        
        if self.data.empty:
            self.logger.warning("Empty dataset for statistical visualization")
            return False
        
        if not self.statistical_features:
            self.logger.warning("No statistical features found")
            return False
        
        return True