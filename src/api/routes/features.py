"""
Features API Routes
==================

FastAPI routes for feature data access and management.
"""

import sys
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
import pandas as pd
import plotly.graph_objects as go

from fastapi import APIRouter, Depends, HTTPException, status, Query, Body
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ..dependencies.database import get_dashboard_manager
from ..dependencies.logging import get_request_logger
from ..dependencies.auth import get_current_user
from ..models.requests import FeatureDataRequest, TimeRangeType, FeatureCategory
from ..models.responses import (
    BaseResponse, ResponseStatus, 
    FeatureDataResponse, FeaturesListResponse
)
from ...dashboard.core.manager import DashboardManager

# Import database and configuration management
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))
from src.data_management.database_manager import DatabaseManager
from src.data_management.config_manager import ConfigManager

# Visualization imports moved to individual endpoints to handle errors gracefully

router = APIRouter()
logger = get_request_logger('features')

# Request/Response Models for RPN Visualization
class CustomRangeRequest(BaseModel):
    start_date: str = Field(..., description="Start date in YYYY-MM-DD format")
    end_date: str = Field(..., description="End date in YYYY-MM-DD format") 
    use_cache: bool = Field(default=True, description="Whether to use cached data")

class RPNVisualizationResponse(BaseModel):
    status: str
    message: str
    data: Any  # Plotly chart data
    layout: Any  # Plotly chart layout
    metadata: Dict[str, Any]

# Global database manager instance
_db_manager = None
_config_manager = None

def get_db_manager() -> DatabaseManager:
    """Get database manager instance"""
    global _db_manager, _config_manager
    if _db_manager is None:
        _config_manager = ConfigManager()
        _db_manager = DatabaseManager(_config_manager.get_database_config())
    return _db_manager

def parse_time_range(time_window: str) -> tuple:
    """Parse time window string to start/end dates"""
    now = datetime.now()
    
    if time_window == "all":
        return None, None
    elif time_window == "24h":
        return now - timedelta(hours=24), now
    elif time_window == "7d":
        return now - timedelta(days=7), now
    elif time_window == "30d":
        return now - timedelta(days=30), now
    elif time_window == "90d":
        return now - timedelta(days=90), now
    elif time_window == "1y":
        return now - timedelta(days=365), now
    else:
        return None, None

# RPN Visualization Endpoints
@router.get("/api/v1/visualizations/rpn/live", summary="Get RPN live visualization")
async def get_rpn_live_visualization(
    time_window: str = Query("all", description="Time window for data"),
    use_cache: bool = Query(True, description="Use cached data if available")
) -> Dict[str, Any]:
    """
    Get live RPN visualization data from database
    """
    try:
        start_time = datetime.now()
        logger.info(f"Getting RPN visualization for time_window: {time_window}")
        
        # Get database manager
        db_manager = get_db_manager()
        
        # Parse time range
        start_date, end_date = parse_time_range(time_window)
        
        # Build query based on time range
        if start_date and end_date:
            query = """
            SELECT * FROM btc_features_rpn 
            WHERE time BETWEEN %s AND %s 
            ORDER BY time ASC
            """
            params = (start_date, end_date)
        else:
            query = """
            SELECT * FROM btc_features_rpn 
            ORDER BY time ASC
            """
            params = None
            
        # Execute query
        if params:
            data = db_manager.read_data(query, params)
        else:
            data = db_manager.read_data(query)
        
        logger.info(f"Retrieved {len(data)} records from btc_features_rpn")
        
        if data.empty:
            return {
                "status": "success",
                "message": "No RPN data available for the selected time range",
                "data": [],
                "layout": {},
                "metadata": {
                    "data_points": 0,
                    "time_range": time_window,
                    "generated_at": datetime.now().isoformat(),
                    "table_source": "btc_features_rpn"
                }
            }
        
        # Initialize theme and interaction managers with error handling
        try:
            from ...feature_engineering.visualization.visualizers.rpn_visualizer import RPNVisualizer
            from ...feature_engineering.visualization.core.theme_manager import UnifiedThemeManager
            from ...feature_engineering.visualization.core.interaction_manager import InteractionManager
            
            theme_manager = UnifiedThemeManager()
            interaction_manager = InteractionManager()
            
            # Create RPN visualizer
            rpn_visualizer = RPNVisualizer(data, theme_manager, interaction_manager)
        except Exception as init_error:
            logger.error(f"Error initializing RPN visualizer: {init_error}", exc_info=True)
            return {
                "status": "error",
                "message": f"Failed to initialize RPN visualizer: {str(init_error)}",
                "data": [],
                "layout": {},
                "metadata": {"error": str(init_error)}
            }
        
        # Generate the chart
        fig = rpn_visualizer.create_charts(title=f"RPN Analysis - {time_window.upper()}")
        
        # Convert to Plotly JSON
        chart_data = fig.to_dict()
        
        # Enhance layout for finance style
        chart_data['layout'].update({
            'paper_bgcolor': '#0d1117',
            'plot_bgcolor': '#161b22',
            'font': {
                'color': '#f0f6fc',
                'family': '-apple-system, BlinkMacSystemFont, "Segoe UI", "Roboto", sans-serif'
            },
            'colorway': ['#58a6ff', '#f85149', '#a5f3fc', '#fbbf24', '#34d399', '#f472b6', '#c084fc', '#fb7185'],
            'title': {
                'font': {'size': 20, 'color': '#58a6ff'},
                'x': 0.5,
                'xanchor': 'center'
            }
        })
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return {
            "status": "success", 
            "message": "RPN visualization generated successfully",
            "data": chart_data['data'],
            "layout": chart_data['layout'],
            "metadata": {
                "data_points": len(data),
                "time_range": time_window,
                "date_range": {
                    "start": data['time'].min().isoformat() if not data.empty else None,
                    "end": data['time'].max().isoformat() if not data.empty else None
                },
                "generated_at": datetime.now().isoformat(),
                "processing_time_ms": processing_time,
                "table_source": "btc_features_rpn",
                "features_available": list(data.columns)
            }
        }
        
    except Exception as e:
        logger.error(f"Error generating RPN visualization: {str(e)}", exc_info=True)
        return {
            "status": "error",
            "message": f"Failed to generate RPN visualization: {str(e)}",
            "data": [],
            "layout": {},
            "metadata": {
                "error": str(e),
                "generated_at": datetime.now().isoformat()
            }
        }

@router.post("/api/v1/visualizations/rpn/custom-range", summary="Get RPN visualization for custom date range")
async def get_rpn_custom_range_visualization(
    request: CustomRangeRequest
) -> Dict[str, Any]:
    """
    Get RPN visualization for custom date range
    """
    try:
        start_time = datetime.now()
        logger.info(f"Getting RPN visualization for custom range: {request.start_date} to {request.end_date}")
        
        # Get database manager
        db_manager = get_db_manager()
        
        # Query with custom date range
        query = """
        SELECT * FROM btc_features_rpn 
        WHERE time BETWEEN %s AND %s 
        ORDER BY time ASC
        """
        params = (request.start_date, request.end_date)
        
        # Execute query
        data = db_manager.read_data(query, params)
        
        logger.info(f"Retrieved {len(data)} records for custom date range")
        
        if data.empty:
            return {
                "status": "success",
                "message": "No RPN data available for the selected date range",
                "data": [],
                "layout": {},
                "metadata": {
                    "data_points": 0,
                    "date_range": {"start": request.start_date, "end": request.end_date},
                    "generated_at": datetime.now().isoformat(),
                    "table_source": "btc_features_rpn"
                }
            }
        
        # Initialize theme and interaction managers with error handling
        try:
            from ...feature_engineering.visualization.visualizers.rpn_visualizer import RPNVisualizer
            from ...feature_engineering.visualization.core.theme_manager import UnifiedThemeManager
            from ...feature_engineering.visualization.core.interaction_manager import InteractionManager
            
            theme_manager = UnifiedThemeManager()
            interaction_manager = InteractionManager()
            
            # Create RPN visualizer
            rpn_visualizer = RPNVisualizer(data, theme_manager, interaction_manager)
        except Exception as init_error:
            logger.error(f"Error initializing RPN visualizer: {init_error}", exc_info=True)
            return {
                "status": "error",
                "message": f"Failed to initialize RPN visualizer: {str(init_error)}",
                "data": [],
                "layout": {},
                "metadata": {"error": str(init_error)}
            }
        
        # Generate the chart
        fig = rpn_visualizer.create_charts(title=f"RPN Analysis - {request.start_date} to {request.end_date}")
        
        # Convert to Plotly JSON
        chart_data = fig.to_dict()
        
        # Enhance layout for finance style
        chart_data['layout'].update({
            'paper_bgcolor': '#0d1117',
            'plot_bgcolor': '#161b22',
            'font': {
                'color': '#f0f6fc',
                'family': '-apple-system, BlinkMacSystemFont, "Segoe UI", "Roboto", sans-serif'
            },
            'colorway': ['#58a6ff', '#f85149', '#a5f3fc', '#fbbf24', '#34d399', '#f472b6', '#c084fc', '#fb7185'],
            'title': {
                'font': {'size': 20, 'color': '#58a6ff'},
                'x': 0.5,
                'xanchor': 'center'
            }
        })
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return {
            "status": "success",
            "message": "RPN custom range visualization generated successfully",
            "data": chart_data['data'],
            "layout": chart_data['layout'],
            "metadata": {
                "data_points": len(data),
                "date_range": {
                    "requested_start": request.start_date,
                    "requested_end": request.end_date,
                    "actual_start": data['time'].min().isoformat() if not data.empty else None,
                    "actual_end": data['time'].max().isoformat() if not data.empty else None
                },
                "generated_at": datetime.now().isoformat(),
                "processing_time_ms": processing_time,
                "table_source": "btc_features_rpn",
                "features_available": list(data.columns)
            }
        }
        
    except Exception as e:
        logger.error(f"Error generating custom range RPN visualization: {str(e)}", exc_info=True)
        return {
            "status": "error",
            "message": f"Failed to generate RPN visualization for custom range: {str(e)}",
            "data": [],
            "layout": {},
            "metadata": {
                "error": str(e),
                "date_range": {"start": request.start_date, "end": request.end_date},
                "generated_at": datetime.now().isoformat()
            }
        }

@router.get("/", response_model=BaseResponse, summary="Get features overview")
async def get_features_overview(
    time_range: str = Query("all", description="Time range for data"),
    dashboard_manager: DashboardManager = Depends(get_dashboard_manager),
    current_user: Dict[str, Any] = Depends(get_current_user)
) -> BaseResponse:
    """
    Get overview of all available features with basic metrics
    
    Returns:
        Features overview data
    """
    try:
        start_time = datetime.now()
        
        # Get available feature categories
        categories = dashboard_manager.get_available_feature_categories()
        
        # Get basic metrics for each category
        features_data = {}
        for category_info in categories:
            category = category_info['category']
            try:
                viz_result = await dashboard_manager.get_feature_visualization(category, time_range)
                features_data[category] = {
                    'info': category_info,
                    'available': viz_result.get('success', False),
                    'last_updated': datetime.now().isoformat()
                }
            except Exception as e:
                logger.warning(f"Error getting data for category {category}: {e}")
                features_data[category] = {
                    'info': category_info,
                    'available': False,
                    'error': str(e)
                }
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return BaseResponse(
            status=ResponseStatus.SUCCESS,
            message="Features overview retrieved successfully",
            processing_time_ms=processing_time
        )
        
    except Exception as e:
        logger.error(f"Error getting features overview: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve features overview: {str(e)}"
        )

@router.get("/categories", response_model=FeaturesListResponse, summary="Get available feature categories")
async def get_feature_categories(
    dashboard_manager: DashboardManager = Depends(get_dashboard_manager),
    current_user: Dict[str, Any] = Depends(get_current_user)
) -> FeaturesListResponse:
    """
    Get list of available feature categories with metadata
    
    Returns:
        List of feature categories
    """
    try:
        categories = dashboard_manager.get_available_feature_categories()
        
        return FeatureListResponse(
            status=ResponseStatus.SUCCESS,
            message="Feature categories retrieved successfully",
            categories=categories,
            total_categories=len(categories)
        )
        
    except Exception as e:
        logger.error(f"Error getting feature categories: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve feature categories: {str(e)}"
        )

@router.get("/category/{category}/visualization", summary="Get feature visualization for category")
async def get_category_visualization(
    category: str,
    time_range: str = Query("all", description="Time range for visualization"),
    dashboard_manager: DashboardManager = Depends(get_dashboard_manager),
    current_user: Dict[str, Any] = Depends(get_current_user)
) -> Dict[str, Any]:
    """
    Get visualization for a specific feature category
    
    Args:
        category: Feature category name
        time_range: Time range for visualization
        
    Returns:
        Visualization data
    """
    try:
        start_time = datetime.now()
        
        # Get visualization
        result = await dashboard_manager.get_feature_visualization(category, time_range)
        
        if not result.get('success'):
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=result.get('error', f'Visualization not available for {category}')
            )
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        # Add request metadata
        result['data']['request_info'] = {
            'category': category,
            'time_range': time_range,
            'processing_time_ms': processing_time,
            'timestamp': datetime.now().isoformat()
        }
        
        return {
            'status': 'success',
            'message': f'Visualization for {category} generated successfully',
            'data': result['data']
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating visualization for {category}: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate visualization for {category}: {str(e)}"
        )

@router.get("/visualizations", summary="Get all feature visualizations")
async def get_all_visualizations(
    time_range: str = Query("all", description="Time range for visualizations"),
    categories: Optional[str] = Query(None, description="Comma-separated list of categories"),
    dashboard_manager: DashboardManager = Depends(get_dashboard_manager),
    current_user: Dict[str, Any] = Depends(get_current_user)
) -> Dict[str, Any]:
    """
    Get visualizations for all or specified feature categories
    
    Args:
        time_range: Time range for visualizations
        categories: Optional comma-separated list of categories
        
    Returns:
        All visualization data
    """
    try:
        start_time = datetime.now()
        
        # Parse categories
        category_list = None
        if categories:
            category_list = [cat.strip() for cat in categories.split(',')]
        
        # Get all visualizations
        result = await dashboard_manager.get_all_feature_visualizations(time_range, category_list)
        
        if not result.get('success'):
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=result.get('error', 'Failed to generate visualizations')
            )
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        # Count successful visualizations
        visualizations = result['data']
        successful_count = len([v for v in visualizations.values() if v and v.get('success')])
        
        return {
            'status': 'success',
            'message': f'Generated {successful_count} visualizations successfully',
            'data': {
                'visualizations': visualizations,
                'metadata': {
                    'time_range': time_range,
                    'requested_categories': category_list,
                    'total_visualizations': len(visualizations),
                    'successful_visualizations': successful_count,
                    'processing_time_ms': processing_time,
                    'timestamp': datetime.now().isoformat()
                }
            }
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating all visualizations: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate visualizations: {str(e)}"
        )

@router.get("/data", response_model=FeatureDataResponse, summary="Get raw feature data")
async def get_feature_data(
    category: Optional[str] = Query(None, description="Feature category"),
    time_range: str = Query("all", description="Time range for data"),
    limit: int = Query(1000, ge=1, le=10000, description="Maximum number of records"),
    dashboard_manager: DashboardManager = Depends(get_dashboard_manager),
    current_user: Dict[str, Any] = Depends(get_current_user)
) -> FeatureDataResponse:
    """
    Get raw feature data without visualization
    
    Args:
        category: Optional feature category filter
        time_range: Time range for data
        limit: Maximum number of records
        
    Returns:
        Raw feature data
    """
    try:
        start_time = datetime.now()
        
        # Get sample data (in production, this would be actual feature data)
        category_name = category or "all"
        data = await dashboard_manager.data_service.get_sample_data_for_visualization(category_name, time_range)
        
        if data.empty:
            return FeatureDataResponse(
                status=ResponseStatus.SUCCESS,
                message="No data available for the specified criteria",
                data=[],
                total_records=0,
                category=category_name,
                time_range=time_range
            )
        
        # Apply limit
        if len(data) > limit:
            data = data.tail(limit)
        
        # Convert to records format
        records = data.to_dict('records')
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return FeatureDataResponse(
            status=ResponseStatus.SUCCESS,
            message=f"Feature data retrieved successfully",
            data=records,
            total_records=len(records),
            category=category_name,
            time_range=time_range,
            processing_time_ms=processing_time
        )
        
    except Exception as e:
        logger.error(f"Error getting feature data: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to retrieve feature data: {str(e)}"
        )

# Enhanced RPN Visualization Endpoints Using Proper Visualizer Classes

@router.get("/api/v1/visualizations/rpn/binning", summary="Get RPN binning analysis using BinningVisualizer")
async def get_rpn_binning_visualization(
    time_window: str = Query("all", description="Time window for data"),
    use_cache: bool = Query(True, description="Use cached data if available")
) -> Dict[str, Any]:
    """
    Get RPN binning analysis using the BinningVisualizer class
    """
    try:
        start_time = datetime.now()
        logger.info(f"Getting RPN binning visualization for time_window: {time_window}")
        
        # Get database manager and data
        db_manager = get_db_manager()
        start_date, end_date = parse_time_range(time_window)
        
        # Build query for all RPN data (binning visualizer needs comprehensive data)
        if start_date and end_date:
            query = """
            SELECT * FROM btc_features_rpn 
            WHERE time BETWEEN %s AND %s 
            ORDER BY time ASC
            """
            params = (start_date, end_date)
        else:
            query = "SELECT * FROM btc_features_rpn ORDER BY time ASC"
            params = None
            
        # Execute query
        if params:
            data = db_manager.read_data(query, params)
        else:
            data = db_manager.read_data(query)
        
        if data.empty:
            return {
                "status": "success",
                "message": "No RPN data available for binning analysis",
                "data": [],
                "layout": {},
                "metadata": {"data_points": 0, "time_range": time_window}
            }
        
        # Import binning visualizer with error handling
        try:
            from ...feature_engineering.visualization.visualizers.binning_visualizer import BinningVisualizer
            from ...feature_engineering.visualization.core.theme_manager import UnifiedThemeManager
            from ...feature_engineering.visualization.core.interaction_manager import InteractionManager
        except ImportError as import_error:
            logger.error(f"Import error for binning visualizer: {import_error}")
            return {
                "status": "error",
                "message": f"Failed to import binning visualizer: {str(import_error)}",
                "data": [],
                "layout": {},
                "metadata": {"error": str(import_error)}
            }
        
        # Initialize visualizer components with error handling
        try:
            theme_manager = UnifiedThemeManager()
            interaction_manager = InteractionManager()
        except Exception as init_error:
            logger.error(f"Error initializing theme/interaction managers: {init_error}")
            return {
                "status": "error", 
                "message": f"Failed to initialize managers: {str(init_error)}",
                "data": [],
                "layout": {},
                "metadata": {"error": str(init_error)}
            }
        
        # Check if required binning columns exist
        required_binning_columns = ['bin_index']
        available_columns = list(data.columns)
        missing_columns = [col for col in required_binning_columns if col not in available_columns]
        
        if missing_columns:
            logger.info(f"Binning analysis not available - missing columns: {missing_columns}")
            logger.info(f"Available columns: {available_columns}")
            return {
                "status": "success",
                "message": "Binning analysis not available for this dataset",
                "data": [],
                "layout": {
                    "title": {"text": "Binning Analysis Not Available"},
                    "annotations": [{
                        "text": f"This dataset does not contain binning features.<br><br>Required: {required_binning_columns}<br>Available: {', '.join(available_columns)}<br><br>This analysis requires market state binning data.",
                        "xref": "paper",
                        "yref": "paper", 
                        "x": 0.5,
                        "y": 0.5,
                        "xanchor": "center",
                        "yanchor": "middle",
                        "showarrow": False,
                        "font": {"size": 14, "color": "#f0f6fc"},
                        "bgcolor": "#161b22",
                        "bordercolor": "#30363d",
                        "borderwidth": 2
                    }],
                    "paper_bgcolor": "#0d1117",
                    "plot_bgcolor": "#161b22",
                    "font": {"color": "#f0f6fc"},
                    "height": 500
                },
                "metadata": {
                    "data_points": len(data),
                    "time_range": time_window,
                    "missing_features": missing_columns,
                    "available_features": available_columns,
                    "chart_type": "binning_unavailable"
                }
            }
        
        # Create BinningVisualizer instance with error handling
        try:
            binning_visualizer = BinningVisualizer(data, theme_manager, interaction_manager)
            
            # Create comprehensive binning analysis
            fig = binning_visualizer.create_charts(title=f"Market State Binning Analysis - {time_window.upper()}")
            chart_data = fig.to_dict()
        except Exception as viz_error:
            logger.error(f"Error creating binning visualization: {viz_error}", exc_info=True)
            return {
                "status": "error",
                "message": f"Failed to create binning visualization: {str(viz_error)}",
                "data": [],
                "layout": {},
                "metadata": {"error": str(viz_error)}
            }
        
        # Enhance with finance styling and full width
        chart_data['layout'].update({
            'paper_bgcolor': '#0d1117',
            'plot_bgcolor': '#161b22',
            'font': {'color': '#f0f6fc', 'family': 'SF Pro Display, system-ui'},
            'colorway': ['#58a6ff', '#f85149', '#a5f3fc', '#fbbf24', '#34d399', '#f472b6', '#c084fc', '#fb7185'],
            'title': {'font': {'size': 24, 'color': '#58a6ff'}, 'x': 0.5},
            'width': None,  # Let it use full width
            'autosize': True,
            'margin': {'l': 60, 'r': 60, 't': 80, 'b': 60}
        })
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return {
            "status": "success",
            "message": "RPN binning visualization generated successfully", 
            "data": chart_data['data'],
            "layout": chart_data['layout'],
            "metadata": {
                "data_points": len(data),
                "time_range": time_window,
                "processing_time_ms": processing_time,
                "chart_type": "binning_analysis",
                "visualization_method": "BinningVisualizer.create_charts()",
                "features_available": list(data.columns)
            }
        }
        
    except Exception as e:
        logger.error(f"Error generating RPN binning visualization: {str(e)}", exc_info=True)
        return {
            "status": "error",
            "message": f"Failed to generate binning visualization: {str(e)}",
            "data": [],
            "layout": {},
            "metadata": {"error": str(e)}
        }

@router.get("/api/v1/visualizations/rpn/dominance", summary="Get RPN dominance analysis using DominanceVisualizer")
async def get_rpn_dominance_visualization(
    time_window: str = Query("all", description="Time window for data"),
    use_cache: bool = Query(True, description="Use cached data if available")
) -> Dict[str, Any]:
    """
    Get RPN dominance analysis using the DominanceVisualizer class
    """
    try:
        start_time = datetime.now()
        logger.info(f"Getting RPN dominance visualization for time_window: {time_window}")
        
        # Get database manager and data
        db_manager = get_db_manager()
        start_date, end_date = parse_time_range(time_window)
        
        # Build query
        if start_date and end_date:
            query = """
            SELECT * FROM btc_features_rpn 
            WHERE time BETWEEN %s AND %s 
            ORDER BY time ASC
            """
            params = (start_date, end_date)
        else:
            query = "SELECT * FROM btc_features_rpn ORDER BY time ASC"
            params = None
            
        # Execute query
        if params:
            data = db_manager.read_data(query, params)
        else:
            data = db_manager.read_data(query)
        
        if data.empty:
            return {
                "status": "success",
                "message": "No RPN data available for dominance analysis",
                "data": [],
                "layout": {},
                "metadata": {"data_points": 0, "time_range": time_window}
            }
        
        # Import dominance visualizer with error handling
        try:
            from ...feature_engineering.visualization.visualizers.dominance_visualizer import DominanceVisualizer
            from ...feature_engineering.visualization.core.theme_manager import UnifiedThemeManager
            from ...feature_engineering.visualization.core.interaction_manager import InteractionManager
        except ImportError as import_error:
            logger.error(f"Import error for dominance visualizer: {import_error}")
            return {
                "status": "error",
                "message": f"Failed to import dominance visualizer: {str(import_error)}",
                "data": [],
                "layout": {},
                "metadata": {"error": str(import_error)}
            }
        
        # Initialize visualizer components with error handling
        try:
            theme_manager = UnifiedThemeManager()
            interaction_manager = InteractionManager()
        except Exception as init_error:
            logger.error(f"Error initializing theme/interaction managers: {init_error}")
            return {
                "status": "error", 
                "message": f"Failed to initialize managers: {str(init_error)}",
                "data": [],
                "layout": {},
                "metadata": {"error": str(init_error)}
            }
        
        # Check if required dominance columns exist
        required_dominance_columns = ['dominance']
        available_columns = list(data.columns)
        missing_columns = [col for col in required_dominance_columns if col not in available_columns]
        
        if missing_columns:
            logger.info(f"Dominance analysis not available - missing columns: {missing_columns}")
            logger.info(f"Available columns: {available_columns}")
            return {
                "status": "success",
                "message": "Dominance analysis not available for this dataset",
                "data": [],
                "layout": {
                    "title": {"text": "Dominance Analysis Not Available"},
                    "annotations": [{
                        "text": f"This dataset does not contain dominance features.<br><br>Required: {required_dominance_columns}<br>Available: {', '.join(available_columns)}<br><br>This analysis requires market dominance classification data.",
                        "xref": "paper",
                        "yref": "paper", 
                        "x": 0.5,
                        "y": 0.5,
                        "xanchor": "center",
                        "yanchor": "middle",
                        "showarrow": False,
                        "font": {"size": 14, "color": "#f0f6fc"},
                        "bgcolor": "#161b22",
                        "bordercolor": "#30363d",
                        "borderwidth": 2
                    }],
                    "paper_bgcolor": "#0d1117",
                    "plot_bgcolor": "#161b22",
                    "font": {"color": "#f0f6fc"},
                    "height": 500
                },
                "metadata": {
                    "data_points": len(data),
                    "time_range": time_window,
                    "missing_features": missing_columns,
                    "available_features": available_columns,
                    "chart_type": "dominance_unavailable"
                }
            }
        
        # Create DominanceVisualizer instance with error handling
        try:
            dominance_visualizer = DominanceVisualizer(data, theme_manager, interaction_manager)
            
            # Create comprehensive dominance analysis
            fig = dominance_visualizer.create_charts(title=f"Market Dominance Analysis - {time_window.upper()}")
            chart_data = fig.to_dict()
        except Exception as viz_error:
            logger.error(f"Error creating dominance visualization: {viz_error}", exc_info=True)
            return {
                "status": "error",
                "message": f"Failed to create dominance visualization: {str(viz_error)}",
                "data": [],
                "layout": {},
                "metadata": {"error": str(viz_error)}
            }
        
        # Enhance with finance styling and full width
        chart_data['layout'].update({
            'paper_bgcolor': '#0d1117',
            'plot_bgcolor': '#161b22',
            'font': {'color': '#f0f6fc', 'family': 'SF Pro Display, system-ui'},
            'colorway': ['#58a6ff', '#f85149', '#a5f3fc', '#fbbf24', '#34d399', '#f472b6', '#c084fc', '#fb7185'],
            'title': {'font': {'size': 24, 'color': '#58a6ff'}, 'x': 0.5},
            'width': None,  # Let it use full width
            'autosize': True,
            'margin': {'l': 60, 'r': 60, 't': 80, 'b': 60}
        })
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return {
            "status": "success",
            "message": "RPN dominance visualization generated successfully", 
            "data": chart_data['data'],
            "layout": chart_data['layout'],
            "metadata": {
                "data_points": len(data),
                "time_range": time_window,
                "processing_time_ms": processing_time,
                "chart_type": "dominance_analysis",
                "visualization_method": "DominanceVisualizer.create_charts()",
                "features_available": list(data.columns)
            }
        }
        
    except Exception as e:
        logger.error(f"Error generating RPN dominance visualization: {str(e)}", exc_info=True)
        return {
            "status": "error",
            "message": f"Failed to generate dominance visualization: {str(e)}",
            "data": [],
            "layout": {},
            "metadata": {"error": str(e)}
        }

@router.get("/api/v1/visualizations/rpn/statistical", summary="Get RPN statistical analysis using RPNVisualizer")
async def get_rpn_statistical_visualization(
    time_window: str = Query("all", description="Time window for data"),
    use_cache: bool = Query(True, description="Use cached data if available")
) -> Dict[str, Any]:
    """
    Get RPN statistical analysis using the RPNVisualizer statistical analysis method
    """
    try:
        start_time = datetime.now()
        logger.info(f"Getting RPN statistical visualization for time_window: {time_window}")
        
        # Get database manager and data
        db_manager = get_db_manager()
        start_date, end_date = parse_time_range(time_window)
        
        # Build query
        if start_date and end_date:
            query = """
            SELECT * FROM btc_features_rpn 
            WHERE time BETWEEN %s AND %s 
            ORDER BY time ASC
            """
            params = (start_date, end_date)
        else:
            query = "SELECT * FROM btc_features_rpn ORDER BY time ASC"
            params = None
            
        # Execute query
        if params:
            data = db_manager.read_data(query, params)
        else:
            data = db_manager.read_data(query)
        
        if data.empty:
            return {
                "status": "success",
                "message": "No RPN data available for statistical analysis",
                "data": [],
                "layout": {},
                "metadata": {"data_points": 0, "time_range": time_window}
            }
        
        # Initialize visualizer components with error handling
        try:
            theme_manager = UnifiedThemeManager()
            interaction_manager = InteractionManager()
            rpn_visualizer = RPNVisualizer(data, theme_manager, interaction_manager)
        except Exception as init_error:
            logger.error(f"Error initializing statistical visualizer: {init_error}", exc_info=True)
            return {
                "status": "error",
                "message": f"Failed to initialize statistical visualizer: {str(init_error)}",
                "data": [],
                "layout": {},
                "metadata": {"error": str(init_error)}
            }
        
        # Create statistical analysis visualization using RPNVisualizer method
        try:
            fig = rpn_visualizer.create_rpn_statistical_analysis()
            chart_data = fig.to_dict()
        except Exception as viz_error:
            logger.error(f"Error creating statistical visualization: {viz_error}", exc_info=True)
            return {
                "status": "error",
                "message": f"Failed to create statistical visualization: {str(viz_error)}",
                "data": [],
                "layout": {},
                "metadata": {"error": str(viz_error)}
            }
        
        # Enhance with finance styling and full width
        chart_data['layout'].update({
            'paper_bgcolor': '#0d1117',
            'plot_bgcolor': '#161b22',
            'font': {'color': '#f0f6fc', 'family': 'SF Pro Display, system-ui'},
            'colorway': ['#58a6ff', '#f85149', '#a5f3fc', '#fbbf24', '#34d399', '#f472b6', '#c084fc', '#fb7185'],
            'title': {'font': {'size': 24, 'color': '#58a6ff'}, 'x': 0.5},
            'width': None,  # Let it use full width
            'autosize': True,
            'margin': {'l': 60, 'r': 60, 't': 80, 'b': 60}
        })
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return {
            "status": "success",
            "message": "RPN statistical visualization generated successfully",
            "data": chart_data['data'],
            "layout": chart_data['layout'],
            "metadata": {
                "data_points": len(data),
                "time_range": time_window,
                "processing_time_ms": processing_time,
                "chart_type": "statistical_analysis",
                "visualization_method": "RPNVisualizer.create_rpn_statistical_analysis()",
                "features_available": list(data.columns)
            }
        }
        
    except Exception as e:
        logger.error(f"Error generating RPN statistical visualization: {str(e)}", exc_info=True)
        return {
            "status": "error",
            "message": f"Failed to generate statistical visualization: {str(e)}",
            "data": [],
            "layout": {},
            "metadata": {"error": str(e)}
        }

# Update the main RPN endpoint to use RPNVisualizer.create_charts()
@router.get("/api/v1/visualizations/rpn/live", summary="Get RPN live visualization using RPNVisualizer")
async def get_rpn_live_visualization(
    time_window: str = Query("all", description="Time window for data"),
    use_cache: bool = Query(True, description="Use cached data if available")
) -> Dict[str, Any]:
    """
    Get live RPN visualization using the RPNVisualizer.create_charts() method
    """
    try:
        start_time = datetime.now()
        logger.info(f"Getting RPN visualization for time_window: {time_window}")
        
        # Get database manager
        db_manager = get_db_manager()
        
        # Parse time range
        start_date, end_date = parse_time_range(time_window)
        
        # Build query based on time range
        if start_date and end_date:
            query = """
            SELECT * FROM btc_features_rpn 
            WHERE time BETWEEN %s AND %s 
            ORDER BY time ASC
            """
            params = (start_date, end_date)
        else:
            query = """
            SELECT * FROM btc_features_rpn 
            ORDER BY time ASC
            """
            params = None
            
        # Execute query
        if params:
            data = db_manager.read_data(query, params)
        else:
            data = db_manager.read_data(query)
        
        logger.info(f"Retrieved {len(data)} records from btc_features_rpn")
        
        if data.empty:
            return {
                "status": "success",
                "message": "No RPN data available for the selected time range",
                "data": [],
                "layout": {},
                "metadata": {
                    "data_points": 0,
                    "time_range": time_window,
                    "generated_at": datetime.now().isoformat(),
                    "table_source": "btc_features_rpn"
                }
            }
        
        # Initialize theme and interaction managers with error handling
        try:
            from ...feature_engineering.visualization.visualizers.rpn_visualizer import RPNVisualizer
            from ...feature_engineering.visualization.core.theme_manager import UnifiedThemeManager
            from ...feature_engineering.visualization.core.interaction_manager import InteractionManager
            
            theme_manager = UnifiedThemeManager()
            interaction_manager = InteractionManager()
            
            # Create RPN visualizer using the proper RPNVisualizer class
            rpn_visualizer = RPNVisualizer(data, theme_manager, interaction_manager)
        except Exception as init_error:
            logger.error(f"Error initializing RPN live visualizer: {init_error}", exc_info=True)
            return {
                "status": "error",
                "message": f"Failed to initialize RPN live visualizer: {str(init_error)}",
                "data": [],
                "layout": {},
                "metadata": {"error": str(init_error)}
            }
        
        # Generate the chart using the main create_charts method
        fig = rpn_visualizer.create_charts(title=f"RPN Comprehensive Analysis - {time_window.upper()}")
        
        # Convert to Plotly JSON
        chart_data = fig.to_dict()
        
        # Enhance layout for finance style and full width
        chart_data['layout'].update({
            'paper_bgcolor': '#0d1117',
            'plot_bgcolor': '#161b22',
            'font': {
                'color': '#f0f6fc',
                'family': 'SF Pro Display, -apple-system, BlinkMacSystemFont, "Segoe UI", "Roboto", sans-serif'
            },
            'colorway': ['#58a6ff', '#f85149', '#a5f3fc', '#fbbf24', '#34d399', '#f472b6', '#c084fc', '#fb7185'],
            'title': {
                'font': {'size': 24, 'color': '#58a6ff'},
                'x': 0.5,
                'xanchor': 'center'
            },
            'width': None,  # Let it use full width
            'autosize': True,
            'margin': {'l': 60, 'r': 60, 't': 80, 'b': 60}
        })
        
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        return {
            "status": "success", 
            "message": "RPN visualization generated successfully",
            "data": chart_data['data'],
            "layout": chart_data['layout'],
            "metadata": {
                "data_points": len(data),
                "time_range": time_window,
                "date_range": {
                    "start": data['time'].min().isoformat() if not data.empty else None,
                    "end": data['time'].max().isoformat() if not data.empty else None
                },
                "generated_at": datetime.now().isoformat(),
                "processing_time_ms": processing_time,
                "table_source": "btc_features_rpn",
                "visualization_method": "RPNVisualizer.create_charts()",
                "features_available": list(data.columns)
            }
        }
        
    except Exception as e:
        logger.error(f"Error generating RPN visualization: {str(e)}", exc_info=True)
        return {
            "status": "error",
            "message": f"Failed to generate RPN visualization: {str(e)}",
            "data": [],
            "layout": {},
            "metadata": {
                "error": str(e),
                "generated_at": datetime.now().isoformat()
            }
        }

@router.post("/refresh", response_model=BaseResponse, summary="Refresh feature data")
async def refresh_feature_data(
    categories: Optional[List[str]] = None,
    dashboard_manager: DashboardManager = Depends(get_dashboard_manager),
    current_user: Dict[str, Any] = Depends(get_current_user)
) -> BaseResponse:
    """
    Manually trigger feature data refresh
    
    Args:
        categories: Optional list of categories to refresh
        
    Returns:
        Refresh operation result
    """
    try:
        # Trigger data update notification
        await dashboard_manager.data_service.trigger_feature_update(categories or ['all'])
        
        return BaseResponse(
            status=ResponseStatus.SUCCESS,
            message=f"Feature data refresh triggered for categories: {categories or ['all']}"
        )
        
    except Exception as e:
        logger.error(f"Error refreshing feature data: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to refresh feature data: {str(e)}"
        )