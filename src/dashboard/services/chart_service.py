"""
Chart Generation Service
=======================

Service for generating interactive charts and visualizations
for the BTC dashboard using the feature visualization system.
"""

import asyncio
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
import json
import pandas as pd

from ...utils.logging import get_logger
from ...feature_engineering.base.visualizer import BaseVisualizer, ThemeManager, ChartConfig
from ...utils.helpers.time_utils import TimeRangeCalculator

class ChartService:
    """
    Service for generating dashboard charts and visualizations
    """
    
    def __init__(self):
        """Initialize chart service"""
        self.logger = get_logger('charts')
        self.theme_manager = ThemeManager()
        
        # Chart cache
        self._chart_cache = {}
        self._cache_ttl = 180  # 3 minutes for charts
        self._cache_timestamps = {}
        
        # Registered visualizers by category
        self._visualizers = {}
        
        # Performance metrics
        self._chart_metrics = {
            'total_generated': 0,
            'total_time_ms': 0,
            'cache_hits': 0,
            'cache_misses': 0
        }
        
    async def initialize(self) -> Dict[str, Any]:
        """
        Initialize chart service and register visualizers
        
        Returns:
            Initialization status
        """
        start_time = datetime.now()
        
        try:
            # Register visualizers for each category
            await self._register_visualizers()
            
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            self.logger.info(
                f"Chart service initialized with {len(self._visualizers)} visualizers in {duration_ms:.2f}ms",
                extra={
                    'category': 'charts',
                    'component': 'chart_service',
                    'duration_ms': duration_ms,
                    'visualizers_count': len(self._visualizers)
                }
            )
            
            return {
                'success': True,
                'duration_ms': duration_ms,
                'visualizers_count': len(self._visualizers)
            }
            
        except Exception as e:
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            self.logger.error(
                f"Chart service initialization failed: {str(e)}",
                extra={
                    'category': 'charts',
                    'component': 'chart_service',
                    'duration_ms': duration_ms,
                    'error': str(e)
                }
            )
            
            return {
                'success': False,
                'error': str(e),
                'duration_ms': duration_ms
            }
    
    async def _register_visualizers(self):
        """Register visualizers for different categories"""
        # For now, create mock visualizers
        # In a real implementation, these would be imported from the visualizers directory
        
        categories = ['rpn', 'binning', 'dominance', 'signals', 'advanced', 'transfer_volume']
        
        for category in categories:
            self._visualizers[category] = MockVisualizer(category)
        
        self.logger.info(f"Registered {len(self._visualizers)} visualizers")
    
    def _get_cache_key(self, category: str, chart_type: str, time_range: Tuple, **kwargs) -> str:
        """Generate cache key for chart"""
        key_parts = [category, chart_type]
        key_parts.append(f"start={time_range[0]}")
        key_parts.append(f"end={time_range[1]}")
        for k, v in sorted(kwargs.items()):
            key_parts.append(f"{k}={v}")
        return "|".join(str(p) for p in key_parts)
    
    def _is_cache_valid(self, cache_key: str) -> bool:
        """Check if cache entry is still valid"""
        if cache_key not in self._cache_timestamps:
            return False
        
        cache_time = self._cache_timestamps[cache_key]
        return (datetime.now() - cache_time).total_seconds() < self._cache_ttl
    
    def _set_cache(self, cache_key: str, chart_data: Dict[str, Any]):
        """Store chart in cache"""
        self._chart_cache[cache_key] = chart_data
        self._cache_timestamps[cache_key] = datetime.now()
    
    def _get_cache(self, cache_key: str) -> Optional[Dict[str, Any]]:
        """Retrieve chart from cache"""
        if self._is_cache_valid(cache_key):
            self._chart_metrics['cache_hits'] += 1
            return self._chart_cache[cache_key]
        
        self._chart_metrics['cache_misses'] += 1
        return None
    
    async def generate_category_charts(self, category: str, data: Dict[str, Any],
                                      time_range: Tuple[Optional[datetime], datetime]) -> Dict[str, Dict[str, Any]]:
        """
        Generate all charts for a specific category
        
        Args:
            category: Feature category name
            data: Category data
            time_range: Time range tuple
            
        Returns:
            Dictionary of generated charts
        """
        start_time = datetime.now()
        
        try:
            if category not in self._visualizers:
                raise ValueError(f"No visualizer registered for category: {category}")
            
            visualizer = self._visualizers[category]
            
            # Generate main category chart
            main_chart_key = self._get_cache_key(category, 'main', time_range)
            main_chart = self._get_cache(main_chart_key)
            
            if main_chart is None:
                # Convert data to DataFrame
                df = self._prepare_data_for_visualization(data)
                
                # Create chart configuration
                config = ChartConfig(
                    title=f"{category.title()} Features Analysis",
                    height=400,
                    responsive=True
                )
                
                # Generate chart
                main_chart = visualizer.create_chart_with_controls(df, time_range, config)
                self._set_cache(main_chart_key, main_chart)
            
            charts = {
                'main': main_chart
            }
            
            # Generate additional charts based on category
            additional_charts = await self._generate_additional_charts(category, data, time_range)
            charts.update(additional_charts)
            
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            self._chart_metrics['total_generated'] += len(charts)
            self._chart_metrics['total_time_ms'] += duration_ms
            
            self.logger.info(
                f"Generated {len(charts)} charts for {category} in {duration_ms:.2f}ms",
                extra={
                    'category': 'charts',
                    'component': 'chart_service',
                    'feature_category': category,
                    'charts_count': len(charts),
                    'duration_ms': duration_ms
                }
            )
            
            return charts
            
        except Exception as e:
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            self.logger.error(
                f"Failed to generate charts for {category}: {str(e)}",
                extra={
                    'category': 'charts',
                    'component': 'chart_service',
                    'feature_category': category,
                    'duration_ms': duration_ms,
                    'error': str(e)
                }
            )
            
            return {'error': str(e)}
    
    def _prepare_data_for_visualization(self, data: Dict[str, Any]) -> pd.DataFrame:
        """Convert category data to DataFrame for visualization"""
        if not data or 'timestamps' not in data or 'features' not in data:
            return pd.DataFrame()
        
        try:
            # Create DataFrame from timestamps and features
            df_data = {'time': pd.to_datetime(data['timestamps'])}
            
            # Add feature columns
            for feature_name, values in data['features'].items():
                df_data[feature_name] = values
            
            df = pd.DataFrame(df_data)
            
            # Ensure time column is properly sorted
            df = df.sort_values('time').reset_index(drop=True)
            
            return df
            
        except Exception as e:
            self.logger.error(f"Failed to prepare data for visualization: {str(e)}")
            return pd.DataFrame()
    
    async def _generate_additional_charts(self, category: str, data: Dict[str, Any],
                                         time_range: Tuple[Optional[datetime], datetime]) -> Dict[str, Dict[str, Any]]:
        """Generate additional charts specific to each category"""
        additional_charts = {}
        
        try:
            # Category-specific additional charts
            if category == 'rpn':
                # Risk analysis chart
                additional_charts['risk_analysis'] = await self._create_mock_chart(
                    f"{category}_risk_analysis", time_range
                )
            
            elif category == 'binning':
                # Cluster distribution chart
                additional_charts['cluster_distribution'] = await self._create_mock_chart(
                    f"{category}_clusters", time_range
                )
            
            elif category == 'dominance':
                # Market regime chart
                additional_charts['market_regime'] = await self._create_mock_chart(
                    f"{category}_regime", time_range
                )
            
            elif category == 'signals':
                # Signal performance chart
                additional_charts['signal_performance'] = await self._create_mock_chart(
                    f"{category}_performance", time_range
                )
            
            elif category == 'advanced':
                # Technical indicators panel
                additional_charts['indicators_panel'] = await self._create_mock_chart(
                    f"{category}_indicators", time_range
                )
            
            elif category == 'transfer_volume':
                # Flow analysis chart
                additional_charts['flow_analysis'] = await self._create_mock_chart(
                    f"{category}_flow", time_range
                )
            
            return additional_charts
            
        except Exception as e:
            self.logger.warning(f"Failed to generate additional charts for {category}: {str(e)}")
            return {}
    
    async def _create_mock_chart(self, chart_id: str, 
                                time_range: Tuple[Optional[datetime], datetime]) -> Dict[str, Any]:
        """Create a mock chart for demonstration"""
        import plotly.graph_objects as go
        import numpy as np
        
        # Generate sample data
        start_date = time_range[0] or (time_range[1] - pd.Timedelta(days=30))
        date_range = pd.date_range(start=start_date, end=time_range[1], freq='1H')
        
        # Create sample time series data
        np.random.seed(hash(chart_id) % 2**32)  # Consistent data for same chart_id
        values = np.cumsum(np.random.normal(0, 1, len(date_range))) + 100
        
        # Create plotly figure
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=date_range,
            y=values,
            mode='lines',
            name=chart_id.replace('_', ' ').title(),
            line=dict(color=self.theme_manager.get_color('primary'), width=2)
        ))
        
        # Apply theme
        config = ChartConfig(title=f"{chart_id.replace('_', ' ').title()} Chart")
        fig = self.theme_manager.apply_theme(fig, config)
        
        return {
            'chart': json.loads(fig.to_json()),
            'metadata': {
                'chart_id': chart_id,
                'data_points': len(date_range),
                'time_range': {
                    'start': start_date.isoformat(),
                    'end': time_range[1].isoformat()
                },
                'generated_at': datetime.now().isoformat()
            },
            'status': 'success'
        }
    
    async def generate_single_chart(self, category: str, chart_type: str, data: Dict[str, Any],
                                   time_range: Tuple[Optional[datetime], datetime],
                                   config: Optional[ChartConfig] = None) -> Dict[str, Any]:
        """
        Generate a single chart
        
        Args:
            category: Feature category
            chart_type: Type of chart to generate
            data: Chart data
            time_range: Time range tuple
            config: Chart configuration
            
        Returns:
            Generated chart data
        """
        start_time = datetime.now()
        
        try:
            cache_key = self._get_cache_key(category, chart_type, time_range)
            cached_chart = self._get_cache(cache_key)
            
            if cached_chart:
                return cached_chart
            
            if category not in self._visualizers:
                raise ValueError(f"No visualizer registered for category: {category}")
            
            visualizer = self._visualizers[category]
            df = self._prepare_data_for_visualization(data)
            
            if config is None:
                config = ChartConfig(title=f"{category.title()} - {chart_type.title()}")
            
            chart_result = visualizer.create_chart_with_controls(df, time_range, config)
            self._set_cache(cache_key, chart_result)
            
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            self._chart_metrics['total_generated'] += 1
            self._chart_metrics['total_time_ms'] += duration_ms
            
            self.logger.info(
                f"Generated {chart_type} chart for {category} in {duration_ms:.2f}ms",
                extra={
                    'category': 'charts',
                    'component': 'chart_service',
                    'feature_category': category,
                    'chart_type': chart_type,
                    'duration_ms': duration_ms
                }
            )
            
            return chart_result
            
        except Exception as e:
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            self.logger.error(
                f"Failed to generate {chart_type} chart for {category}: {str(e)}",
                extra={
                    'category': 'charts',
                    'component': 'chart_service',
                    'feature_category': category,
                    'chart_type': chart_type,
                    'duration_ms': duration_ms,
                    'error': str(e)
                }
            )
            
            return {
                'status': 'error',
                'error': str(e),
                'processing_time_ms': duration_ms
            }
    
    async def get_performance_metrics(self) -> Dict[str, Any]:
        """Get chart service performance metrics"""
        return {
            'chart_metrics': self._chart_metrics.copy(),
            'cache_metrics': {
                'cache_size': len(self._chart_cache),
                'cache_hit_rate': (
                    self._chart_metrics['cache_hits'] / 
                    (self._chart_metrics['cache_hits'] + self._chart_metrics['cache_misses'])
                    if (self._chart_metrics['cache_hits'] + self._chart_metrics['cache_misses']) > 0
                    else 0
                ),
                'cache_ttl': self._cache_ttl
            },
            'average_chart_time_ms': (
                self._chart_metrics['total_time_ms'] / self._chart_metrics['total_generated']
                if self._chart_metrics['total_generated'] > 0
                else 0
            ),
            'visualizers_count': len(self._visualizers)
        }
    
    async def health_check(self) -> Dict[str, Any]:
        """
        Perform health check on chart service
        
        Returns:
            Health status and diagnostic information
        """
        start_time = datetime.now()
        
        try:
            # Test chart generation with mock data
            test_data = {
                'timestamps': pd.date_range(datetime.now() - pd.Timedelta(hours=24), 
                                          datetime.now(), freq='1H').tolist(),
                'features': {
                    'test_feature': [1, 2, 3, 4, 5] * 5  # 25 values
                }
            }
            
            time_range = (datetime.now() - pd.Timedelta(hours=24), datetime.now())
            
            # Try to generate a test chart
            await self._create_mock_chart('health_check', time_range)
            
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            return {
                'status': 'healthy',
                'response_time_ms': duration_ms,
                'visualizers_count': len(self._visualizers),
                'cache_size': len(self._chart_cache),
                'total_charts_generated': self._chart_metrics['total_generated'],
                'checked_at': datetime.now().isoformat()
            }
            
        except Exception as e:
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            self.logger.error(f"Chart service health check failed: {str(e)}")
            
            return {
                'status': 'unhealthy',
                'error': str(e),
                'response_time_ms': duration_ms,
                'checked_at': datetime.now().isoformat()
            }
    
    def clear_cache(self):
        """Clear chart cache"""
        cache_size = len(self._chart_cache)
        self._chart_cache.clear()
        self._cache_timestamps.clear()
        
        self.logger.info(f"Cleared chart cache ({cache_size} items)")
    
    async def shutdown(self):
        """Shutdown chart service"""
        self.logger.info("Shutting down chart service")
        
        # Clear cache
        self.clear_cache()
        
        # Clear visualizers
        self._visualizers.clear()
        
        self.logger.info("Chart service shutdown completed")
    
    async def generate_dashboard_chart(self, chart_type: str, data: Dict[str, Any], time_range: str = "all") -> Dict[str, Any]:
        """
        Generate dashboard-level aggregate chart
        
        Args:
            chart_type: Type of chart (overview, performance, system)
            data: Raw data for chart
            time_range: Time range for chart
            
        Returns:
            Chart data in JSON format
        """
        try:
            start_time = datetime.now()
            
            # Create basic chart based on type
            fig = go.Figure()
            
            if chart_type == 'overview':
                # Create overview chart with key metrics
                if 'categories' in data and isinstance(data['categories'], dict):
                    categories = list(data['categories'].keys())
                    values = [1] * len(categories)  # Placeholder values
                    
                    fig.add_trace(go.Bar(
                        x=categories,
                        y=values,
                        name='Feature Categories',
                        marker_color='#f7931a'
                    ))
                    
                    fig.update_layout(
                        title='Dashboard Overview - Feature Categories',
                        xaxis_title='Categories',
                        yaxis_title='Status',
                        showlegend=False
                    )
            
            elif chart_type == 'performance':
                # Create performance metrics chart
                if 'metrics' in data:
                    metrics = data['metrics']
                    metric_names = list(metrics.keys())
                    metric_values = list(metrics.values())
                    
                    fig.add_trace(go.Scatter(
                        x=metric_names,
                        y=metric_values,
                        mode='markers+lines',
                        name='Performance Metrics',
                        line=dict(color='#ff6b35', width=3),
                        marker=dict(size=10)
                    ))
                    
                    fig.update_layout(
                        title='System Performance Metrics',
                        xaxis_title='Metrics',
                        yaxis_title='Values',
                        showlegend=False
                    )
            
            elif chart_type == 'system':
                # Create system status chart
                if 'components' in data:
                    components = data['components']
                    comp_names = list(components.keys())
                    comp_status = [1 if comp.get('status') == 'healthy' else 0 for comp in components.values()]
                    
                    fig.add_trace(go.Bar(
                        x=comp_names,
                        y=comp_status,
                        name='System Components',
                        marker_color=['green' if status else 'red' for status in comp_status]
                    ))
                    
                    fig.update_layout(
                        title='System Component Status',
                        xaxis_title='Components',
                        yaxis_title='Status (1=Healthy, 0=Unhealthy)',
                        showlegend=False
                    )
            
            # Apply dashboard theme
            fig = self._apply_theme(fig)
            
            # Generate chart JSON
            chart_json = fig.to_json()
            
            generation_time = (datetime.now() - start_time).total_seconds() * 1000
            
            self.logger.info(
                f"Generated dashboard {chart_type} chart in {generation_time:.2f}ms",
                extra={
                    'category': 'charts',
                    'component': 'chart_service',
                    'chart_type': chart_type,
                    'generation_time_ms': generation_time
                }
            )
            
            return {
                'chart_json': chart_json,
                'metadata': {
                    'chart_type': chart_type,
                    'time_range': time_range,
                    'generation_time_ms': generation_time,
                    'timestamp': datetime.now().isoformat()
                }
            }
            
        except Exception as e:
            self.logger.error(f"Error generating dashboard {chart_type} chart: {e}")
            # Return empty chart on error
            fig = go.Figure()
            fig.add_annotation(
                x=0.5, y=0.5,
                text=f"Error generating {chart_type} chart",
                showarrow=False,
                font=dict(size=16, color="red")
            )
            fig = self._apply_theme(fig)
            
            return {
                'chart_json': fig.to_json(),
                'error': str(e),
                'metadata': {
                    'chart_type': chart_type,
                    'time_range': time_range,
                    'error': True
                }
            }

class MockVisualizer(BaseVisualizer):
    """Mock visualizer for testing and development"""
    
    def __init__(self, category: str):
        super().__init__(category)
    
    def create_chart(self, data: pd.DataFrame, 
                    time_range: Tuple[Optional[datetime], datetime],
                    config: Optional[ChartConfig] = None) -> Any:
        """Create a mock chart"""
        import plotly.graph_objects as go
        import numpy as np
        
        if data.empty:
            return self.create_empty_chart("No data available")
        
        # Create a simple line chart with the data
        fig = go.Figure()
        
        # Add traces for numeric columns (excluding time)
        numeric_cols = data.select_dtypes(include=[np.number]).columns
        colors = ['#f7931a', '#00d4ff', '#ff6b6b', '#4ecdc4', '#6c5ce7']
        
        for i, col in enumerate(numeric_cols[:5]):  # Limit to 5 series
            fig.add_trace(go.Scatter(
                x=data['time'] if 'time' in data.columns else range(len(data)),
                y=data[col],
                mode='lines',
                name=col,
                line=dict(color=colors[i % len(colors)], width=2)
            ))
        
        # Apply theme
        if config is None:
            config = ChartConfig(title=f"{self.category.title()} Analysis")
        
        fig = self.theme_manager.apply_theme(fig, config)
        
        return fig