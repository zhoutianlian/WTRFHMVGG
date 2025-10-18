"""
Database Dependencies
====================

FastAPI dependencies for database connections and dashboard manager access.
"""

from typing import Optional
from fastapi import Depends, HTTPException, status, Request

from ...dashboard.core.manager import DashboardManager
from ...utils.logging import get_logger

logger = get_logger('api')

# Global dashboard manager instance (set by main app)
_dashboard_manager: Optional[DashboardManager] = None

def set_dashboard_manager(manager: DashboardManager):
    """Set the global dashboard manager instance"""
    global _dashboard_manager
    _dashboard_manager = manager

def get_dashboard_manager(request: Request = None) -> DashboardManager:
    """
    Dependency to get dashboard manager instance
    
    Args:
        request: FastAPI request object
        
    Returns:
        Dashboard manager instance
        
    Raises:
        HTTPException: If dashboard manager is not available
    """
    # Try to get from app state first (preferred)
    if request and hasattr(request.app.state, 'dashboard_manager'):
        return request.app.state.dashboard_manager
    
    # Fallback to global instance
    if _dashboard_manager is not None:
        return _dashboard_manager
    
    logger.error("Dashboard manager not available")
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail="Dashboard service is not available. Please try again later."
    )

def get_database_manager(dashboard_manager: DashboardManager = Depends(get_dashboard_manager)):
    """
    Dependency to get database manager from dashboard manager
    
    Args:
        dashboard_manager: Dashboard manager instance
        
    Returns:
        Database manager instance
    """
    if not hasattr(dashboard_manager, 'data_service') or dashboard_manager.data_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database service is not available"
        )
    
    return dashboard_manager.data_service

def get_chart_service(dashboard_manager: DashboardManager = Depends(get_dashboard_manager)):
    """
    Dependency to get chart service from dashboard manager
    
    Args:
        dashboard_manager: Dashboard manager instance
        
    Returns:
        Chart service instance
    """
    if not hasattr(dashboard_manager, 'chart_service') or dashboard_manager.chart_service is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Chart service is not available"
        )
    
    return dashboard_manager.chart_service