"""
Dashboard Manager
================

Central orchestrator for the BTC quantitative trading dashboard.
Coordinates data flow between database, features, and visualization components.
"""

from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime, timedelta
import asyncio
from dataclasses import dataclass
import json

from ...utils.logging import get_logger
from ...utils.helpers.time_utils import TimeRangeCalculator, TimeRangePresets
from ...feature_engineering.base.feature import FeatureCategory
from ..services.data_service import DataService
from ..services.chart_service import ChartService
from ..services.realtime_service import RealtimeService
from ..integrations.feature_visualizations import VisualizationIntegrator

@dataclass
class DashboardState:
    """Current state of the dashboard"""
    selected_time_range: str = "all"
    active_category: Optional[str] = None
    connected_clients: int = 0
    last_update: Optional[datetime] = None
    system_status: str = "initializing"

class DashboardManager:
    """
    Central manager for dashboard operations and coordination
    """
    
    def __init__(self, database_config: Optional[Dict[str, Any]] = None):
        """
        Initialize dashboard manager
        
        Args:
            database_config: Database configuration
        """
        self.logger = get_logger('dashboard')
        self.state = DashboardState()
        
        # Initialize services
        self.data_service = DataService(database_config)
        self.chart_service = ChartService()
        self.realtime_service = RealtimeService(self.data_service, self.chart_service)
        self.visualization_integrator = None  # Will be initialized after chart_service is ready
        
        # Category configurations
        self.category_configs = self._load_category_configs()
        
        # Cache for frequently accessed data
        self._data_cache = {}
        self._cache_ttl = 300  # 5 minutes
        
        self.logger.info("Dashboard manager initialized")
    
    def _load_category_configs(self) -> Dict[str, Dict[str, Any]]:
        """Load feature category configurations"""
        return {
            'rpn': {
                'name': 'Risk Priority',
                'icon': '🎯',
                'color': '#ff6b6b',
                'description': 'Risk Priority Number and base liquidation analysis',
                'features': ['cwt_detrending', 'kalman_filtering', 'rpn_calculation'],
                'charts': ['risk_timeline', 'liquidation_heatmap']
            },
            'binning': {
                'name': 'Market Classification', 
                'icon': '📊',
                'color': '#4ecdc4',
                'description': 'K-means clustering and market classification',
                'features': ['kmeans_binning', 'bin_momentum', 'bin_analysis'],
                'charts': ['cluster_map', 'regime_timeline']
            },
            'dominance': {
                'name': 'Market Dominance',
                'icon': '👑', 
                'color': '#45b7d1',
                'description': 'Market dominance and regime identification',
                'features': ['dominance_calculation', 'dominance_status'],
                'charts': ['dominance_overlay', 'regime_classification']
            },
            'signals': {
                'name': 'Trading Signals',
                'icon': '📡',
                'color': '#f9ca24',
                'description': 'Multi-level trading signal generation and analysis',
                'features': ['signal_generation', 'signal_analysis'],
                'charts': ['signal_timeline', 'performance_metrics']
            },
            'advanced': {
                'name': 'Technical Analysis',
                'icon': '🚀',
                'color': '#6c5ce7',
                'description': 'Advanced technical indicators and statistical analysis',
                'features': ['momentum_indicators', 'macd_price', 'statistical_moments'],
                'charts': ['indicators_panel', 'volatility_analysis']
            },
            'transfer_volume': {
                'name': 'Transfer Volume',
                'icon': '💱',
                'color': '#fd79a8', 
                'description': 'On-chain transfer volume analysis from Glassnode API',
                'features': ['transfer_volume'],
                'charts': ['flow_analysis', 'on_chain_metrics']
            }
        }
    
    async def initialize(self) -> Dict[str, Any]:
        """
        Initialize dashboard components and verify system health
        
        Returns:
            Initialization status and system information
        """
        start_time = datetime.now()
        
        try:
            self.logger.info("Starting dashboard initialization")
            
            # Initialize data service
            data_init = await self.data_service.initialize()
            if not data_init['success']:
                raise Exception(f"Data service initialization failed: {data_init.get('error')}")
            
            # Initialize chart service  
            chart_init = await self.chart_service.initialize()
            if not chart_init['success']:
                raise Exception(f"Chart service initialization failed: {chart_init.get('error')}")
            
            # Initialize visualization integrator
            self.visualization_integrator = VisualizationIntegrator()
            
            # Initialize real-time service (no initialize method needed)
            self.logger.info("Real-time service initialized successfully")
            # Real-time service is ready to handle WebSocket connections
            
            # Get system status
            system_status = await self.get_system_status()
            
            # Update dashboard state
            self.state.system_status = "operational"
            self.state.last_update = datetime.now()
            
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            self.logger.info(
                "Dashboard initialization completed successfully",
                extra={
                    'category': 'dashboard',
                    'component': 'manager',
                    'duration_ms': duration_ms,
                    'system_status': system_status
                }
            )
            
            return {
                'success': True,
                'duration_ms': duration_ms,
                'system_status': system_status,
                'categories': self.get_category_list(),
                'time_presets': TimeRangePresets.get_preset_list()
            }
            
        except Exception as e:
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            self.state.system_status = "error"
            
            self.logger.error(
                f"Dashboard initialization failed: {str(e)}",
                extra={
                    'category': 'dashboard',
                    'component': 'manager',
                    'duration_ms': duration_ms,
                    'error': str(e)
                }
            )
            
            return {
                'success': False,
                'error': str(e),
                'duration_ms': duration_ms
            }
    
    async def get_dashboard_data(self, time_range: str = "all") -> Dict[str, Any]:
        """
        Get comprehensive dashboard data for the main view
        
        Args:
            time_range: Time range for data filtering
            
        Returns:
            Complete dashboard data package
        """
        start_time = datetime.now()
        
        try:
            # Calculate actual time range
            time_tuple = TimeRangeCalculator.get_time_range(time_range)
            
            # Get summary metrics for all categories
            summary_metrics = {}
            for category in self.category_configs.keys():
                try:
                    metrics = await self.data_service.get_category_summary(category, time_tuple)
                    summary_metrics[category] = metrics
                except Exception as e:
                    self.logger.warning(f"Failed to get summary for {category}: {str(e)}")
                    summary_metrics[category] = {'error': str(e)}
            
            # Get latest system metrics
            system_metrics = await self.get_system_metrics()
            
            # Get recent activity
            recent_activity = await self.get_recent_activity()
            
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            # Update state
            self.state.selected_time_range = time_range
            self.state.last_update = datetime.now()
            
            # Log dashboard access
            self.logger.info(
                "Dashboard data generated",
                extra={
                    'category': 'dashboard',
                    'component': 'manager',
                    'time_range': time_range,
                    'categories_included': len(summary_metrics),
                    'duration_ms': duration_ms
                }
            )
            
            return {
                'success': True,
                'data': {
                    'summary_metrics': summary_metrics,
                    'system_metrics': system_metrics,
                    'recent_activity': recent_activity,
                    'time_range': {
                        'selected': time_range,
                        'actual': {
                            'start': time_tuple[0].isoformat() if time_tuple[0] else None,
                            'end': time_tuple[1].isoformat()
                        }
                    },
                    'categories': self.category_configs,
                    'state': {
                        'system_status': self.state.system_status,
                        'connected_clients': self.state.connected_clients,
                        'last_update': self.state.last_update.isoformat()
                    }
                },
                'metadata': {
                    'generated_at': datetime.now().isoformat(),
                    'processing_time_ms': duration_ms
                }
            }
            
        except Exception as e:
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            self.logger.error(
                f"Failed to generate dashboard data: {str(e)}",
                extra={
                    'category': 'dashboard',
                    'component': 'manager',
                    'time_range': time_range,
                    'duration_ms': duration_ms,
                    'error': str(e)
                }
            )
            
            return {
                'success': False,
                'error': str(e),
                'duration_ms': duration_ms
            }
    
    async def get_category_page_data(self, category: str, time_range: str = "all") -> Dict[str, Any]:
        """
        Get detailed data for a specific category page
        
        Args:
            category: Feature category name
            time_range: Time range for data filtering
            
        Returns:
            Category-specific data and charts
        """
        start_time = datetime.now()
        
        try:
            if category not in self.category_configs:
                raise ValueError(f"Unknown category: {category}")
            
            # Calculate time range
            time_tuple = TimeRangeCalculator.get_time_range(time_range)
            
            # Get category data
            category_data = await self.data_service.get_category_data(category, time_tuple)
            
            # Generate charts
            charts = await self.chart_service.generate_category_charts(category, category_data, time_tuple)
            
            # Get detailed metrics
            detailed_metrics = await self.data_service.get_detailed_category_metrics(category, time_tuple)
            
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            # Update state
            self.state.active_category = category
            self.state.selected_time_range = time_range
            self.state.last_update = datetime.now()
            
            # Log category access
            self.logger.info(
                f"Category page data generated for {category}",
                extra={
                    'category': 'dashboard',
                    'component': 'manager',
                    'feature_category': category,
                    'time_range': time_range,
                    'charts_generated': len(charts),
                    'duration_ms': duration_ms
                }
            )
            
            return {
                'success': True,
                'data': {
                    'category_info': self.category_configs[category],
                    'charts': charts,
                    'raw_data': category_data,
                    'metrics': detailed_metrics,
                    'time_range': {
                        'selected': time_range,
                        'actual': {
                            'start': time_tuple[0].isoformat() if time_tuple[0] else None,
                            'end': time_tuple[1].isoformat()
                        }
                    }
                },
                'metadata': {
                    'category': category,
                    'generated_at': datetime.now().isoformat(),
                    'processing_time_ms': duration_ms
                }
            }
            
        except Exception as e:
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            self.logger.error(
                f"Failed to generate category page data for {category}: {str(e)}",
                extra={
                    'category': 'dashboard',
                    'component': 'manager',
                    'feature_category': category,
                    'time_range': time_range,
                    'duration_ms': duration_ms,
                    'error': str(e)
                }
            )
            
            return {
                'success': False,
                'error': str(e),
                'category': category,
                'duration_ms': duration_ms
            }
    
    async def get_system_status(self) -> Dict[str, Any]:
        """
        Get comprehensive system health status
        
        Returns:
            System status information
        """
        try:
            # Check data service
            data_status = await self.data_service.health_check()
            
            # Check chart service
            chart_status = await self.chart_service.health_check()
            
            # Check real-time service
            realtime_status = await self.realtime_service.health_check()
            
            # Overall status
            all_healthy = all([
                data_status.get('status') == 'healthy',
                chart_status.get('status') == 'healthy',
                # Real-time is optional
            ])
            
            return {
                'overall': 'healthy' if all_healthy else 'degraded',
                'components': {
                    'data_service': data_status,
                    'chart_service': chart_status,
                    'realtime_service': realtime_status
                },
                'dashboard_state': {
                    'system_status': self.state.system_status,
                    'connected_clients': self.state.connected_clients,
                    'active_category': self.state.active_category,
                    'selected_time_range': self.state.selected_time_range,
                    'last_update': self.state.last_update.isoformat() if self.state.last_update else None
                },
                'checked_at': datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"System status check failed: {str(e)}")
            return {
                'overall': 'error',
                'error': str(e),
                'checked_at': datetime.now().isoformat()
            }
    
    async def get_system_metrics(self) -> Dict[str, Any]:
        """Get key system performance metrics"""
        try:
            # Get data metrics
            data_metrics = await self.data_service.get_performance_metrics()
            
            # Add dashboard-specific metrics
            dashboard_metrics = {
                'categories_available': len(self.category_configs),
                'active_category': self.state.active_category,
                'connected_clients': self.state.connected_clients,
                'uptime_hours': (datetime.now() - self.state.last_update).total_seconds() / 3600 if self.state.last_update else 0,
                'cache_size': len(self._data_cache)
            }
            
            return {
                'data_service': data_metrics,
                'dashboard': dashboard_metrics,
                'timestamp': datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Failed to get system metrics: {str(e)}")
            return {'error': str(e)}
    
    async def get_recent_activity(self) -> List[Dict[str, Any]]:
        """Get recent system activity for dashboard display"""
        try:
            # This would typically read from logs or activity table
            # For now, return mock recent activity
            return [
                {
                    'timestamp': datetime.now().isoformat(),
                    'type': 'feature_update',
                    'description': 'RPN features updated',
                    'category': 'rpn'
                },
                {
                    'timestamp': (datetime.now() - timedelta(minutes=5)).isoformat(),
                    'type': 'chart_generated',
                    'description': 'Dominance chart generated',
                    'category': 'dominance'
                }
            ]
            
        except Exception as e:
            self.logger.error(f"Failed to get recent activity: {str(e)}")
            return []
    
    def get_category_list(self) -> List[Dict[str, Any]]:
        """Get list of available feature categories"""
        return [
            {
                'key': key,
                'name': config['name'],
                'icon': config['icon'],
                'color': config['color'],
                'description': config['description'],
                'feature_count': len(config['features'])
            }
            for key, config in self.category_configs.items()
        ]
    
    async def update_client_count(self, count: int):
        """Update connected client count"""
        self.state.connected_clients = count
        
        # Broadcast to real-time service if available
        if self.realtime_service:
            await self.realtime_service.broadcast_system_update({
                'type': 'client_count_update',
                'connected_clients': count,
                'timestamp': datetime.now().isoformat()
            })
    
    async def shutdown(self):
        """Gracefully shutdown dashboard manager"""
        self.logger.info("Shutting down dashboard manager")
        
        # Shutdown services
        if self.realtime_service:
            await self.realtime_service.shutdown()
        
        if self.chart_service:
            await self.chart_service.shutdown()
            
        if self.data_service:
            await self.data_service.shutdown()
        
        self.state.system_status = "shutdown"
        self.logger.info("Dashboard manager shutdown completed")
    
    async def get_feature_visualization(self, category: str, time_range: str = "all") -> Dict[str, Any]:
        """
        Get feature visualization for a specific category
        
        Args:
            category: Feature category name
            time_range: Time range for visualization
            
        Returns:
            Feature visualization data
        """
        if not self.visualization_integrator:
            return {
                'success': False,
                'error': 'Visualization integrator not available'
            }
        
        try:
            # Get sample data for visualization
            sample_data = await self.data_service.get_sample_data_for_visualization(category, time_range)
            
            if sample_data.empty:
                return {
                    'success': False,
                    'error': f'No data available for {category}'
                }
            
            # Generate visualization
            result = await self.visualization_integrator.create_category_visualization(
                category, sample_data, time_range
            )
            
            return {
                'success': True,
                'data': result
            }
            
        except Exception as e:
            self.logger.error(f"Error getting feature visualization for {category}: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    async def get_all_feature_visualizations(self, time_range: str = "all", categories: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Get all feature visualizations
        
        Args:
            time_range: Time range for visualizations
            categories: Specific categories to include (None for all)
            
        Returns:
            All feature visualization data
        """
        if not self.visualization_integrator:
            return {
                'success': False,
                'error': 'Visualization integrator not available'
            }
        
        try:
            # Get available categories if not specified
            if categories is None:
                categories = self.visualization_integrator.get_available_categories()
            
            # Get sample data for all categories
            sample_data = await self.data_service.get_sample_data_for_visualization("all", time_range)
            
            if sample_data.empty:
                return {
                    'success': False,
                    'error': 'No data available for visualizations'
                }
            
            # Generate all visualizations
            results = await self.visualization_integrator.create_all_category_visualizations(
                sample_data, time_range, categories
            )
            
            return {
                'success': True,
                'data': results
            }
            
        except Exception as e:
            self.logger.error(f"Error getting all feature visualizations: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def get_available_feature_categories(self) -> List[Dict[str, Any]]:
        """
        Get list of available feature visualization categories
        
        Returns:
            List of available categories with metadata
        """
        if not self.visualization_integrator:
            return []
        
        categories_info = []
        for category in self.visualization_integrator.get_available_categories():
            info = self.visualization_integrator.get_category_info(category)
            if info:
                categories_info.append(info)
        
        return categories_info