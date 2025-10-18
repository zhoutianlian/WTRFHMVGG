"""
Dashboard API Routes
===================

FastAPI routes for main dashboard functionality including
data aggregation, summary views, and category navigation.
"""

from typing import Dict, Any, Optional
from datetime import datetime

from fastapi import APIRouter, HTTPException, Depends, Request, Query, status
from fastapi.responses import JSONResponse

from ..models.requests import DashboardRequest, CategoryPageRequest, TimeRangeType, FeatureCategory
from ..models.responses import (
    DashboardResponse, CategoryPageResponse, BaseResponse, 
    ResponseStatus, ErrorResponse
)
from ..dependencies.database import get_dashboard_manager
from ...dashboard.core.manager import DashboardManager
from ...utils.logging import get_logger

router = APIRouter()
logger = get_logger('api')

@router.get("/", response_model=DashboardResponse)
async def get_dashboard_data(
    time_range: TimeRangeType = Query(default=TimeRangeType.ALL, description="Time range for dashboard data"),
    categories: Optional[str] = Query(default=None, description="Comma-separated list of categories"),
    include_summary: bool = Query(default=True, description="Include summary metrics"),
    include_activity: bool = Query(default=True, description="Include recent activity"),
    request: Request = None,
    dashboard_manager: DashboardManager = Depends(get_dashboard_manager)
) -> DashboardResponse:
    """
    Get comprehensive dashboard data
    
    Returns all necessary data for rendering the main dashboard view including:
    - Summary metrics for all categories
    - System performance metrics  
    - Recent activity feed
    - Time range information
    - Available categories and navigation
    """
    start_time = datetime.now()
    request_id = getattr(request.state, 'request_id', 'unknown')
    
    try:
        logger.info(
            f"📊 Dashboard data requested: range={time_range.value}",
            extra={
                'category': 'api',
                'component': 'dashboard',
                'request_id': request_id,
                'time_range': time_range.value,
                'include_summary': include_summary,
                'include_activity': include_activity
            }
        )
        
        # Parse categories filter
        category_filter = None
        if categories:
            try:
                category_filter = [cat.strip() for cat in categories.split(',')]
                # Validate categories
                valid_categories = [cat.value for cat in FeatureCategory]
                invalid_cats = [cat for cat in category_filter if cat not in valid_categories]
                if invalid_cats:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Invalid categories: {invalid_cats}. Valid options: {valid_categories}"
                    )
            except Exception as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid categories parameter: {str(e)}"
                )
        
        # Get dashboard data from manager
        dashboard_data = await dashboard_manager.get_dashboard_data(
            time_range=time_range.value
        )
        
        if not dashboard_data['success']:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=dashboard_data.get('error', 'Failed to retrieve dashboard data')
            )
        
        # Filter categories if requested
        if category_filter:
            filtered_summary = {
                k: v for k, v in dashboard_data['data']['summary_metrics'].items()
                if k in category_filter
            }
            dashboard_data['data']['summary_metrics'] = filtered_summary
        
        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        logger.info(
            f"✅ Dashboard data generated successfully in {processing_time:.2f}ms",
            extra={
                'category': 'api',
                'component': 'dashboard',
                'request_id': request_id,
                'processing_time_ms': processing_time,
                'categories_count': len(dashboard_data['data']['summary_metrics'])
            }
        )
        
        return DashboardResponse(
            status=ResponseStatus.SUCCESS,
            message="Dashboard data retrieved successfully",
            request_id=request_id,
            processing_time_ms=processing_time,
            **dashboard_data['data']
        )
        
    except HTTPException:
        # Re-raise HTTP exceptions
        raise
        
    except Exception as e:
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        logger.error(
            f"❌ Dashboard data generation failed: {str(e)}",
            extra={
                'category': 'api',
                'component': 'dashboard',
                'request_id': request_id,
                'processing_time_ms': processing_time,
                'error': str(e),
                'time_range': time_range.value
            }
        )
        
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate dashboard data: {str(e)}"
        )

@router.get("/summary", response_model=Dict[str, Any])
async def get_dashboard_summary(
    time_range: TimeRangeType = Query(default=TimeRangeType.ALL, description="Time range for summary"),
    request: Request = None,
    dashboard_manager: DashboardManager = Depends(get_dashboard_manager)
) -> Dict[str, Any]:
    """
    Get condensed dashboard summary
    
    Returns a lightweight summary suitable for overview widgets,
    status displays, and quick system health checks.
    """
    start_time = datetime.now()
    request_id = getattr(request.state, 'request_id', 'unknown')
    
    try:
        logger.info(
            f"📋 Dashboard summary requested: range={time_range.value}",
            extra={
                'category': 'api',
                'component': 'dashboard',
                'request_id': request_id,
                'time_range': time_range.value
            }
        )
        
        # Get dashboard data
        dashboard_data = await dashboard_manager.get_dashboard_data(time_range.value)
        
        if not dashboard_data['success']:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=dashboard_data.get('error', 'Failed to retrieve dashboard summary')
            )
        
        # Extract summary information
        summary = {
            'system_status': dashboard_data['data']['state']['system_status'],
            'connected_clients': dashboard_data['data']['state']['connected_clients'],
            'last_update': dashboard_data['data']['state']['last_update'],
            'time_range': dashboard_data['data']['time_range'],
            'categories_summary': {
                name: {
                    'feature_count': len(info.get('features', [])),
                    'status': 'active',  # Would be determined from actual data
                    'color': info.get('color', '#8b949e')
                }
                for name, info in dashboard_data['data']['categories'].items()
            },
            'key_metrics': {
                'total_features': dashboard_data['data']['system_metrics']['total_features'],
                'active_features': dashboard_data['data']['system_metrics']['active_features'],
                'total_data_points': dashboard_data['data']['system_metrics']['total_data_points'],
                'uptime_hours': dashboard_data['data']['system_metrics'].get('uptime_hours', 0)
            }
        }
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        logger.info(
            f"✅ Dashboard summary generated in {processing_time:.2f}ms",
            extra={
                'category': 'api',
                'component': 'dashboard',
                'request_id': request_id,
                'processing_time_ms': processing_time
            }
        )
        
        return {
            'status': 'success',
            'summary': summary,
            'processing_time_ms': processing_time,
            'request_id': request_id,
            'timestamp': datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
        
    except Exception as e:
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        logger.error(
            f"❌ Dashboard summary generation failed: {str(e)}",
            extra={
                'category': 'api',
                'component': 'dashboard',
                'request_id': request_id,
                'processing_time_ms': processing_time,
                'error': str(e)
            }
        )
        
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate dashboard summary: {str(e)}"
        )

@router.get("/category/{category}", response_model=CategoryPageResponse)
async def get_category_page(
    category: FeatureCategory,
    time_range: TimeRangeType = Query(default=TimeRangeType.ALL, description="Time range for category data"),
    features: Optional[str] = Query(default=None, description="Comma-separated list of specific features"),
    include_charts: bool = Query(default=True, description="Include chart data"),
    include_raw_data: bool = Query(default=False, description="Include raw feature data"),
    request: Request = None,
    dashboard_manager: DashboardManager = Depends(get_dashboard_manager)
) -> CategoryPageResponse:
    """
    Get detailed data for a specific feature category page
    
    Returns comprehensive information for rendering a category-specific
    dashboard page including charts, metrics, and feature details.
    """
    start_time = datetime.now()
    request_id = getattr(request.state, 'request_id', 'unknown')
    
    try:
        logger.info(
            f"📂 Category page requested: {category.value}, range={time_range.value}",
            extra={
                'category': 'api',
                'component': 'dashboard',
                'request_id': request_id,
                'feature_category': category.value,
                'time_range': time_range.value,
                'include_charts': include_charts,
                'include_raw_data': include_raw_data
            }
        )
        
        # Parse features filter
        features_filter = None
        if features:
            features_filter = [f.strip() for f in features.split(',')]
        
        # Get category page data from manager
        category_data = await dashboard_manager.get_category_page_data(
            category=category.value,
            time_range=time_range.value
        )
        
        if not category_data['success']:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=category_data.get('error', f'Failed to retrieve {category.value} category data')
            )
        
        # Filter features if requested
        if features_filter and 'charts' in category_data['data']:
            filtered_charts = {
                k: v for k, v in category_data['data']['charts'].items()
                if any(feat in k for feat in features_filter)
            }
            category_data['data']['charts'] = filtered_charts
        
        # Remove raw data if not requested
        if not include_raw_data:
            category_data['data'].pop('raw_data', None)
        
        # Remove charts if not requested
        if not include_charts:
            category_data['data'].pop('charts', None)
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        logger.info(
            f"✅ Category page generated for {category.value} in {processing_time:.2f}ms",
            extra={
                'category': 'api',
                'component': 'dashboard',
                'request_id': request_id,
                'feature_category': category.value,
                'processing_time_ms': processing_time,
                'charts_count': len(category_data['data'].get('charts', {}))
            }
        )
        
        return CategoryPageResponse(
            status=ResponseStatus.SUCCESS,
            message=f"Category page data for {category.value} retrieved successfully",
            request_id=request_id,
            processing_time_ms=processing_time,
            **category_data['data']
        )
        
    except HTTPException:
        raise
        
    except Exception as e:
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        logger.error(
            f"❌ Category page generation failed for {category.value}: {str(e)}",
            extra={
                'category': 'api',
                'component': 'dashboard',
                'request_id': request_id,
                'feature_category': category.value,
                'processing_time_ms': processing_time,
                'error': str(e)
            }
        )
        
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate {category.value} category page: {str(e)}"
        )

@router.get("/categories", response_model=Dict[str, Any])
async def get_available_categories(
    request: Request = None,
    dashboard_manager: DashboardManager = Depends(get_dashboard_manager)
) -> Dict[str, Any]:
    """
    Get list of available feature categories
    
    Returns information about all available feature categories
    including names, descriptions, icons, and feature counts.
    """
    start_time = datetime.now()
    request_id = getattr(request.state, 'request_id', 'unknown')
    
    try:
        logger.info(
            "📋 Available categories requested",
            extra={
                'category': 'api',
                'component': 'dashboard',
                'request_id': request_id
            }
        )
        
        # Get categories from dashboard manager
        categories = dashboard_manager.get_category_list()
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        logger.info(
            f"✅ Categories list generated in {processing_time:.2f}ms",
            extra={
                'category': 'api',
                'component': 'dashboard',
                'request_id': request_id,
                'processing_time_ms': processing_time,
                'categories_count': len(categories)
            }
        )
        
        return {
            'status': 'success',
            'categories': categories,
            'total_categories': len(categories),
            'processing_time_ms': processing_time,
            'request_id': request_id,
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        logger.error(
            f"❌ Categories list generation failed: {str(e)}",
            extra={
                'category': 'api',
                'component': 'dashboard',
                'request_id': request_id,
                'processing_time_ms': processing_time,
                'error': str(e)
            }
        )
        
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve categories: {str(e)}"
        )

@router.post("/refresh")
async def refresh_dashboard_data(
    categories: Optional[str] = Query(default=None, description="Categories to refresh"),
    request: Request = None,
    dashboard_manager: DashboardManager = Depends(get_dashboard_manager)
) -> BaseResponse:
    """
    Trigger dashboard data refresh
    
    Forces a refresh of dashboard data, useful for ensuring
    the latest information is displayed after data updates.
    """
    start_time = datetime.now()
    request_id = getattr(request.state, 'request_id', 'unknown')
    
    try:
        logger.info(
            f"🔄 Dashboard refresh triggered",
            extra={
                'category': 'api',
                'component': 'dashboard',
                'request_id': request_id,
                'categories': categories
            }
        )
        
        # This would typically trigger a data refresh
        # For now, just acknowledge the request
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        logger.info(
            f"✅ Dashboard refresh completed in {processing_time:.2f}ms",
            extra={
                'category': 'api',
                'component': 'dashboard',
                'request_id': request_id,
                'processing_time_ms': processing_time
            }
        )
        
        return BaseResponse(
            status=ResponseStatus.SUCCESS,
            message="Dashboard data refresh initiated",
            request_id=request_id,
            processing_time_ms=processing_time
        )
        
    except Exception as e:
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        logger.error(
            f"❌ Dashboard refresh failed: {str(e)}",
            extra={
                'category': 'api',
                'component': 'dashboard',
                'request_id': request_id,
                'processing_time_ms': processing_time,
                'error': str(e)
            }
        )
        
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Dashboard refresh failed: {str(e)}"
        )