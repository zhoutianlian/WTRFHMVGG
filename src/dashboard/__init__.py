"""
Dashboard Module
===============

Unified BTC quantitative trading dashboard with real-time capabilities.
"""

# Core components
from .core.manager import DashboardManager

# Services  
from .services.data_service import DataService
from .services.chart_service import ChartService
from .services.realtime_service import RealtimeService

# Integrations
from .integrations.feature_visualizations import VisualizationIntegrator

__all__ = [
    'DashboardManager',
    'DataService', 
    'ChartService',
    'RealtimeService',
    'VisualizationIntegrator'
]