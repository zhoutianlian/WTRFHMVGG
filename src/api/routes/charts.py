"""
Charts API Routes
=================

FastAPI routes for chart generation and visualization data.
"""

from datetime import datetime
from typing import Dict, Any, List, Optional

from fastapi import APIRouter, Depends, HTTPException, status, Query
from fastapi.responses import JSONResponse

from ..dependencies.database import get_dashboard_manager
from ..dependencies.logging import get_request_logger
from ..dependencies.auth import get_current_user
from ..models.responses import BaseResponse, DataResponse, ResponseStatus
from ...dashboard.core.manager import DashboardManager

router = APIRouter()
logger = get_request_logger('charts')

@router.get("/", response_model=DataResponse, summary="Get charts overview")
async def get_charts_overview(
    dashboard_manager: DashboardManager = Depends(get_dashboard_manager),
    current_user: Dict[str, Any] = Depends(get_current_user)
) -> DataResponse:
    """
    Get overview of available chart types and categories
    
    Returns:
        Charts overview data
    """
    try:
        # Get available chart categories
        categories = dashboard_manager.get_available_feature_categories()
        
        chart_types = {
            'feature_visualizations': {
                'description': 'Feature-specific visualizations',
                'categories': [cat['category'] for cat in categories],
                'endpoint': '/category/{category}'
            },
            'dashboard_charts': {
                'description': 'Dashboard-level aggregate charts',
                'categories': ['overview', 'performance', 'system'],
                'endpoint': '/dashboard/{type}'
            }
        }
        
        return DataResponse(
            status=ResponseStatus.SUCCESS,
            message="Charts overview retrieved successfully",
            data={
                'available_types': chart_types,
                'total_categories': len(categories),
                'supported_time_ranges': ['1d', '7d', '30d', '90d', 'all']
            }
        )
        
    except Exception as e:
        logger.error(f"Error getting charts overview: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve charts overview: {str(e)}"
        )

@router.get("/category/{category}", summary="Get charts for feature category")
async def get_category_charts(
    category: str,
    time_range: str = Query("all", description="Time range for charts"),
    chart_types: Optional[str] = Query(None, description="Comma-separated chart types"),
    dashboard_manager: DashboardManager = Depends(get_dashboard_manager),
    current_user: Dict[str, Any] = Depends(get_current_user)
) -> Dict[str, Any]:
    """
    Get charts for a specific feature category
    
    Args:
        category: Feature category name
        time_range: Time range for charts
        chart_types: Optional specific chart types to generate
        
    Returns:
        Category charts data
    """
    try:
        start_time = datetime.now()
        
        # Check if category is available
        available_categories = [cat['category'] for cat in dashboard_manager.get_available_feature_categories()]
        if category not in available_categories:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Category '{category}' not found. Available categories: {available_categories}"
            )
        
        # Get visualization for the category (which contains charts)
        result = await dashboard_manager.get_feature_visualization(category, time_range)
        
        if not result.get('success'):
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=result.get('error', f'Failed to generate charts for {category}')
            )
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return {
            'status': 'success',
            'message': f'Charts for {category} generated successfully',
            'data': {
                'category': category,
                'charts': result['data'],
                'metadata': {
                    'time_range': time_range,
                    'processing_time_ms': processing_time,
                    'timestamp': datetime.now().isoformat()
                }
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating charts for {category}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate charts for {category}: {str(e)}"
        )

@router.post("/batch", summary="Generate multiple charts")
async def generate_batch_charts(
    request: Dict[str, Any],
    dashboard_manager: DashboardManager = Depends(get_dashboard_manager),
    current_user: Dict[str, Any] = Depends(get_current_user)
) -> Dict[str, Any]:
    """
    Generate charts for multiple categories in batch
    
    Args:
        request: Batch request with categories and options
        
    Returns:
        Batch charts generation result
    """
    try:
        start_time = datetime.now()
        
        categories = request.get('categories', [])
        time_range = request.get('time_range', 'all')
        
        if not categories:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="No categories specified for batch generation"
            )
        
        # Generate all visualizations
        result = await dashboard_manager.get_all_feature_visualizations(time_range, categories)
        
        if not result.get('success'):
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=result.get('error', 'Batch chart generation failed')
            )
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        # Count successful generations
        successful_count = len([v for v in result['data'].values() if v and v.get('success')])
        
        return {
            'status': 'success',
            'message': f'Batch generation completed: {successful_count}/{len(categories)} successful',
            'data': {
                'charts': result['data'],
                'metadata': {
                    'requested_categories': categories,
                    'time_range': time_range,
                    'total_requested': len(categories),
                    'successful_generations': successful_count,
                    'processing_time_ms': processing_time,
                    'timestamp': datetime.now().isoformat()
                }
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in batch chart generation: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch chart generation failed: {str(e)}"
        )

@router.get("/dashboard/{chart_type}", summary="Get dashboard-level charts")
async def get_dashboard_charts(
    chart_type: str,
    time_range: str = Query("all", description="Time range for charts"),
    dashboard_manager: DashboardManager = Depends(get_dashboard_manager),
    current_user: Dict[str, Any] = Depends(get_current_user)
) -> Dict[str, Any]:
    """
    Get dashboard-level aggregate charts
    
    Args:
        chart_type: Type of dashboard chart (overview, performance, system)
        time_range: Time range for charts
        
    Returns:
        Dashboard charts data
    """
    try:
        start_time = datetime.now()
        
        if chart_type not in ['overview', 'performance', 'system']:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid chart type '{chart_type}'. Valid types: overview, performance, system"
            )
        
        # Get dashboard data based on chart type
        if chart_type == 'overview':
            data = await dashboard_manager.get_dashboard_data(time_range)
        elif chart_type == 'performance':
            data = await dashboard_manager.get_system_metrics()
        elif chart_type == 'system':
            data = await dashboard_manager.get_system_status()
        
        # Generate basic chart using chart service
        chart_data = await dashboard_manager.chart_service.generate_dashboard_chart(chart_type, data, time_range)
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return {
            'status': 'success',
            'message': f'Dashboard {chart_type} chart generated successfully',
            'data': {
                'chart_type': chart_type,
                'chart_data': chart_data,
                'raw_data': data,
                'metadata': {
                    'time_range': time_range,
                    'processing_time_ms': processing_time,
                    'timestamp': datetime.now().isoformat()
                }
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating dashboard {chart_type} chart: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate dashboard {chart_type} chart: {str(e)}"
        )

@router.get("/export/{category}", summary="Export chart data")
async def export_chart_data(
    category: str,
    format: str = Query("json", description="Export format (json, csv)"),
    time_range: str = Query("all", description="Time range for export"),
    dashboard_manager: DashboardManager = Depends(get_dashboard_manager),
    current_user: Dict[str, Any] = Depends(get_current_user)
):
    """
    Export chart data in various formats
    
    Args:
        category: Feature category
        format: Export format (json or csv)
        time_range: Time range for export
        
    Returns:
        Exported data in specified format
    """
    try:
        # Get raw data for the category
        data = await dashboard_manager.data_service.get_sample_data_for_visualization(category, time_range)
        
        if data.empty:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No data available for category '{category}'"
            )
        
        if format.lower() == 'json':
            return {
                'status': 'success',
                'data': data.to_dict('records'),
                'metadata': {
                    'category': category,
                    'time_range': time_range,
                    'records_count': len(data),
                    'export_format': 'json',
                    'timestamp': datetime.now().isoformat()
                }
            }
        elif format.lower() == 'csv':
            from fastapi.responses import StreamingResponse
            import io
            
            # Convert to CSV
            csv_buffer = io.StringIO()
            data.to_csv(csv_buffer, index=False)
            csv_buffer.seek(0)
            
            # Return as streaming response
            return StreamingResponse(
                io.BytesIO(csv_buffer.getvalue().encode()),
                media_type="text/csv",
                headers={"Content-Disposition": f"attachment; filename={category}_{time_range}_data.csv"}
            )
        else:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Unsupported export format '{format}'. Supported formats: json, csv"
            )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error exporting {category} data: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to export {category} data: {str(e)}"
        )