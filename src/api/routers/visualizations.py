"""
Visualizations API Router
========================

Provides REST API endpoints for dashboard visualizations.
Serves Plotly figures as JSON for frontend consumption.
"""

from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any
from fastapi import APIRouter, HTTPException, Depends, Query, BackgroundTasks
from fastapi.responses import Response
from pydantic import BaseModel
import logging

from ...database.schema import get_engine
from ...dashboard.visualization_service import VisualizationService
from ...data_management import DatabaseManager, ConfigManager, BTCDataReader

router = APIRouter()
logger = logging.getLogger(__name__)

# Global visualization service instance
visualization_service = None

class VisualizationRequest(BaseModel):
    feature_type: str
    time_window: Optional[str] = "30d"
    use_cache: Optional[bool] = True
    parameters: Optional[Dict[str, Any]] = {}

class BatchVisualizationRequest(BaseModel):
    feature_types: List[str]
    time_window: Optional[str] = "30d"
    
class ExportRequest(BaseModel):
    feature_type: str
    format: str = "json"  # json, csv, html
    time_window: Optional[str] = "30d"

def get_db_engine():
    """Dependency to get database engine"""
    from ...database.schema import get_engine
    return get_engine()

def get_visualization_service():
    """Dependency to get visualization service"""
    global visualization_service
    if visualization_service is None:
        try:
            # Initialize database components
            config_manager = ConfigManager('src/data_management/default_config.yaml')
            db_manager = DatabaseManager(config_manager.get_database_config())
            data_reader = BTCDataReader(db_manager, config_manager, logger)
            
            # Create visualization service
            visualization_service = VisualizationService(
                db_manager=db_manager,
                data_reader=data_reader,
                cache_ttl=300  # 5 minutes cache
            )
            logger.info("Visualization service initialized")
            
        except Exception as e:
            logger.error(f"Failed to initialize visualization service: {e}")
            # Create basic service without database
            visualization_service = VisualizationService()
    
    return visualization_service

@router.get("/")
async def list_available_visualizations(viz_service=Depends(get_visualization_service)):
    """
    Get list of available visualization types
    
    Returns:
        Dictionary with available visualizations and their metadata
    """
    try:
        return viz_service.get_available_visualizations()
    except Exception as e:
        logger.error(f"Error listing visualizations: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get available visualizations: {str(e)}")

@router.get("/{feature_type}")
async def get_visualization(
    feature_type: str,
    time_window: str = Query(default="30d", description="Time window for data (24h, 7d, 30d, 90d, 1y, all)"),
    use_cache: bool = Query(default=True, description="Whether to use cached results"),
    viz_service=Depends(get_visualization_service)
):
    """
    Get visualization data for specific feature type
    
    Args:
        feature_type: Type of feature to visualize
        time_window: Time window for data
        use_cache: Whether to use cached results
        
    Returns:
        Plotly figure data as JSON
    """
    try:
        result = viz_service.get_visualization(
            feature_type=feature_type,
            time_window=time_window,
            use_cache=use_cache
        )
        
        if result.get("status") == "error":
            raise HTTPException(status_code=400, detail=result["message"])
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting visualization for {feature_type}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate visualization: {str(e)}")

@router.post("/generate")
async def generate_visualization(
    request: VisualizationRequest,
    viz_service=Depends(get_visualization_service)
):
    """
    Generate visualization with custom parameters
    
    Args:
        request: Visualization request with parameters
        
    Returns:
        Plotly figure data as JSON
    """
    try:
        result = viz_service.get_visualization(
            feature_type=request.feature_type,
            time_window=request.time_window,
            use_cache=request.use_cache,
            **request.parameters
        )
        
        if result.get("status") == "error":
            raise HTTPException(status_code=400, detail=result["message"])
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating custom visualization: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate visualization: {str(e)}")

@router.post("/batch")
async def get_batch_visualizations(
    request: BatchVisualizationRequest,
    viz_service=Depends(get_visualization_service)
):
    """
    Generate multiple visualizations in batch
    
    Args:
        request: Batch visualization request
        
    Returns:
        Dictionary with all requested visualizations
    """
    try:
        if not request.feature_types:
            raise HTTPException(status_code=400, detail="feature_types cannot be empty")
        
        result = viz_service.get_batch_visualizations(
            feature_types=request.feature_types,
            time_window=request.time_window
        )
        
        if result.get("status") == "error":
            raise HTTPException(status_code=400, detail=result["message"])
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating batch visualizations: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate batch visualizations: {str(e)}")

@router.get("/{feature_type}/realtime")
async def get_realtime_data(
    feature_type: str,
    last_timestamp: Optional[str] = Query(default=None, description="Last timestamp client has (ISO format)"),
    viz_service=Depends(get_visualization_service)
):
    """
    Get real-time data updates for specific feature type
    
    Args:
        feature_type: Type of feature
        last_timestamp: Last data timestamp client has
        
    Returns:
        New data points since last_timestamp
    """
    try:
        result = viz_service.get_realtime_data(
            feature_type=feature_type,
            last_timestamp=last_timestamp
        )
        
        if result.get("status") == "error":
            raise HTTPException(status_code=400, detail=result["message"])
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting realtime data for {feature_type}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get realtime data: {str(e)}")

@router.post("/export")
async def export_visualization(
    request: ExportRequest,
    viz_service=Depends(get_visualization_service)
):
    """
    Export visualization in specified format
    
    Args:
        request: Export request with format and parameters
        
    Returns:
        Export data in requested format
    """
    try:
        if request.format not in ["json", "csv", "html"]:
            raise HTTPException(status_code=400, detail="Supported formats: json, csv, html")
        
        result = viz_service.export_visualization(
            feature_type=request.feature_type,
            format=request.format,
            time_window=request.time_window
        )
        
        if result.get("status") == "error":
            raise HTTPException(status_code=400, detail=result["message"])
        
        # Return appropriate response based on format
        if request.format == "json":
            return result
        elif request.format in ["csv", "html"]:
            content = result.get("content", "")
            filename = result.get("filename", f"export.{request.format}")
            media_type = "text/csv" if request.format == "csv" else "text/html"
            
            return Response(
                content=content,
                media_type=media_type,
                headers={"Content-Disposition": f"attachment; filename={filename}"}
            )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error exporting visualization: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to export visualization: {str(e)}")

@router.delete("/cache")
async def clear_visualization_cache(viz_service=Depends(get_visualization_service)):
    """
    Clear visualization cache
    
    Returns:
        Success message
    """
    try:
        viz_service.clear_cache()
        return {
            "message": "Visualization cache cleared successfully",
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error clearing cache: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to clear cache: {str(e)}")

@router.get("/cache/status")
async def get_cache_status(viz_service=Depends(get_visualization_service)):
    """
    Get visualization cache status
    
    Returns:
        Cache statistics
    """
    try:
        return {
            "cached_items": len(viz_service.cache),
            "cache_ttl": viz_service.cache_ttl,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error getting cache status: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get cache status: {str(e)}")

@router.get("/{feature_type}/config")
async def get_visualization_config(
    feature_type: str,
    viz_service=Depends(get_visualization_service)
):
    """
    Get configuration options for specific visualization type
    
    Args:
        feature_type: Type of feature
        
    Returns:
        Configuration options and metadata
    """
    try:
        # Check if visualization type exists
        available = viz_service.get_available_visualizations()
        if feature_type not in available["visualizations"]:
            raise HTTPException(status_code=404, detail=f"Visualization type '{feature_type}' not found")
        
        # Get configuration for this visualization type
        viz_info = available["visualizations"][feature_type]
        
        # Add additional configuration options
        config = {
            "feature_type": feature_type,
            "name": viz_info["name"],
            "description": viz_info["description"],
            "supported_time_windows": viz_info["supported_time_windows"],
            "has_data": viz_info["has_data"],
            "parameters": {
                "time_window": {
                    "type": "select",
                    "options": viz_info["supported_time_windows"],
                    "default": "30d",
                    "description": "Time window for data analysis"
                },
                "use_cache": {
                    "type": "boolean",
                    "default": True,
                    "description": "Use cached data when available"
                }
            },
            "export_formats": ["json", "csv", "html"],
            "realtime_supported": True
        }
        
        return config
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting config for {feature_type}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get visualization config: {str(e)}")

@router.get("/category/{category_name}")
async def get_category_visualization(
    category_name: str,
    time_window: str = Query(default="30d", description="Time window for data (24h, 7d, 30d, 90d, 1y, all)"),
    use_cache: bool = Query(default=True, description="Whether to use cached results"),
    viz_service=Depends(get_visualization_service)
):
    """
    Get visualization for an entire feature category
    
    Args:
        category_name: Name of the feature category
        time_window: Time window for data
        use_cache: Whether to use cached results
        
    Returns:
        Combined visualization for all features in the category
    """
    try:
        # Load category configuration
        import json
        from pathlib import Path
        
        config_path = Path(__file__).parent.parent.parent.parent / 'config' / 'feature_categories.json'
        
        if not config_path.exists():
            raise HTTPException(status_code=404, detail="Feature categories configuration not found")
        
        with open(config_path) as f:
            categories = json.load(f)
        
        if category_name not in categories:
            raise HTTPException(status_code=404, detail=f"Category not found: {category_name}")
        
        category_info = categories[category_name]
        visualizer_name = category_info.get('visualizer')
        
        if not visualizer_name:
            raise HTTPException(status_code=400, detail=f"No visualizer configured for category: {category_name}")
        
        # Map category name to visualization service feature type
        # The visualization service expects feature types that match the visualizer classes
        feature_type_mapping = {
            "rpn_features": "rpn",
            "binning_features": "binning", 
            "dominance_features": "dominance",
            "signal_features": "signals",
            "statistical_features": "statistical",
            "momentum_features": "momentum",
            "volatility_features": "volatility",
            "transfer_volume_features": "transfer_volume"
        }
        
        feature_type = feature_type_mapping.get(category_name)
        if not feature_type:
            raise HTTPException(status_code=400, detail=f"No visualization mapping for category: {category_name}")
        
        # Get visualization from service
        result = viz_service.get_visualization(
            feature_type=feature_type,
            time_window=time_window,
            use_cache=use_cache
        )
        
        if result.get("status") == "error":
            raise HTTPException(status_code=400, detail=result["message"])
        
        # Enhance result with category metadata
        result["category_info"] = category_info
        result["category_name"] = category_name
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting category visualization for {category_name}: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate category visualization: {str(e)}")

@router.get("/categories/list")
async def list_category_visualizations():
    """
    Get list of available category visualizations
    
    Returns:
        Dictionary with available category visualizations and their metadata
    """
    try:
        import json
        from pathlib import Path
        
        config_path = Path(__file__).parent.parent.parent.parent / 'config' / 'feature_categories.json'
        
        if not config_path.exists():
            raise HTTPException(status_code=404, detail="Feature categories configuration not found")
        
        with open(config_path) as f:
            categories = json.load(f)
        
        # Return enhanced category info for visualizations
        category_visualizations = []
        for name, info in categories.items():
            viz_info = {
                "category_name": name,
                "title": info.get("title", name.title()),
                "icon": info.get("icon", "📊"),
                "description": info.get("description", ""),
                "color": info.get("color", "#666666"),
                "visualizer": info.get("visualizer", ""),
                "database_table": info.get("database_table", ""),
                "data_sources": info.get("data_sources", []),
                "feature_count": len(info.get("features", [])),
                "features": info.get("features", [])
            }
            category_visualizations.append(viz_info)
        
        return {
            "categories": category_visualizations,
            "count": len(category_visualizations),
            "timestamp": datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error listing category visualizations: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list category visualizations: {str(e)}")

class CustomDateRangeRequest(BaseModel):
    start_date: str
    end_date: str
    feature_type: str = "rpn"
    use_cache: Optional[bool] = True

@router.get("/rpn/live")
async def get_rpn_live_visualization(
    time_window: str = Query(default="30d", description="Time window for data (24h, 7d, 30d, 90d, 1y, all)"),
    use_cache: bool = Query(default=True, description="Whether to use cached results"),
    viz_service=Depends(get_visualization_service)
):
    """
    Get live RPN visualization from database
    
    Args:
        time_window: Time window for data
        use_cache: Whether to use cached results
        
    Returns:
        Live RPN visualization data from database
    """
    try:
        # Get RPN data from database and generate visualization
        result = viz_service.get_rpn_visualization_from_database(
            time_window=time_window,
            use_cache=use_cache
        )
        
        if result.get("status") == "error":
            raise HTTPException(status_code=400, detail=result["message"])
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting live RPN visualization: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate live RPN visualization: {str(e)}")

@router.post("/rpn/custom-range")
async def get_rpn_custom_date_range(
    request: CustomDateRangeRequest,
    viz_service=Depends(get_visualization_service)
):
    """
    Get RPN visualization for custom date range
    
    Args:
        request: Custom date range request with start/end dates
        
    Returns:
        RPN visualization data for custom date range
    """
    try:
        # Validate date format
        from datetime import datetime
        try:
            start_dt = datetime.fromisoformat(request.start_date.replace('Z', '+00:00'))
            end_dt = datetime.fromisoformat(request.end_date.replace('Z', '+00:00'))
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid date format. Use ISO format (YYYY-MM-DD or YYYY-MM-DDTHH:MM:SS)")
        
        if start_dt >= end_dt:
            raise HTTPException(status_code=400, detail="Start date must be before end date")
        
        # Get custom range RPN data
        result = viz_service.get_rpn_visualization_custom_range(
            start_date=request.start_date,
            end_date=request.end_date,
            use_cache=request.use_cache
        )
        
        if result.get("status") == "error":
            raise HTTPException(status_code=400, detail=result["message"])
        
        return result
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting custom range RPN visualization: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate custom range RPN visualization: {str(e)}")

@router.get("/rpn/data-info")
async def get_rpn_data_info(viz_service=Depends(get_visualization_service)):
    """
    Get information about available RPN data (date range, row count, etc.)
    
    Returns:
        Information about RPN data availability
    """
    try:
        result = viz_service.get_rpn_data_info()
        return result
        
    except Exception as e:
        logger.error(f"Error getting RPN data info: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get RPN data info: {str(e)}")

@router.get("/rpn/validate-data")
async def validate_rpn_data(viz_service=Depends(get_visualization_service)):
    """
    Validate RPN data for common issues (constant values, missing data, etc.)
    
    Returns:
        Data validation report
    """
    try:
        result = viz_service.validate_rpn_data()
        return result
        
    except Exception as e:
        logger.error(f"Error validating RPN data: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to validate RPN data: {str(e)}")

@router.get("/rpn/binning")
async def get_rpn_binning_visualization(
    time_window: str = Query(default="all", description="Time window for data (24h, 7d, 30d, 90d, 1y, all)"),
    use_cache: bool = Query(default=True, description="Whether to use cached results")
):
    """
    Get RPN binning analysis visualization
    
    Returns:
        RPN binning analysis data - graceful handling for missing binning features
    """
    try:
        logger.info(f"Getting RPN binning visualization for time_window: {time_window}")
        
        # Return informative message for missing binning data
        return {
            "status": "success",
            "message": "Binning analysis not available for this dataset",
            "data": [],
            "layout": {
                "title": "Binning Analysis - No Data Available",
                "annotations": [{
                    "text": "Binning features not available in current RPN dataset.<br>This analysis requires bin_index, bin_momentum, and related features.",
                    "xref": "paper", "yref": "paper",
                    "x": 0.5, "y": 0.5, "showarrow": False,
                    "font": {"size": 16, "color": "#8b949e"}
                }],
                "paper_bgcolor": "#0d1117",
                "plot_bgcolor": "#161b22",
                "font": {"color": "#f0f6fc"}
            },
            "metadata": {
                "data_points": 0,
                "time_range": time_window,
                "visualization_method": "binning",
                "error_reason": "missing_binning_features"
            }
        }
        
    except Exception as e:
        logger.error(f"Error getting RPN binning visualization: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate RPN binning visualization: {str(e)}")

@router.get("/rpn/dominance")
async def get_rpn_dominance_visualization(
    time_window: str = Query(default="all", description="Time window for data (24h, 7d, 30d, 90d, 1y, all)"),
    use_cache: bool = Query(default=True, description="Whether to use cached results")
):
    """
    Get RPN dominance analysis visualization
    
    Returns:
        RPN dominance analysis data - graceful handling for missing dominance features
    """
    try:
        logger.info(f"Getting RPN dominance visualization for time_window: {time_window}")
        
        # Return informative message for missing dominance data
        return {
            "status": "success",
            "message": "Dominance analysis not available for this dataset",
            "data": [],
            "layout": {
                "title": "Dominance Analysis - No Data Available",
                "annotations": [{
                    "text": "Dominance features not available in current RPN dataset.<br>This analysis requires dominance, dominance_class, and related features.",
                    "xref": "paper", "yref": "paper",
                    "x": 0.5, "y": 0.5, "showarrow": False,
                    "font": {"size": 16, "color": "#8b949e"}
                }],
                "paper_bgcolor": "#0d1117",
                "plot_bgcolor": "#161b22",
                "font": {"color": "#f0f6fc"}
            },
            "metadata": {
                "data_points": 0,
                "time_range": time_window,
                "visualization_method": "dominance",
                "error_reason": "missing_dominance_features"
            }
        }
        
    except Exception as e:
        logger.error(f"Error getting RPN dominance visualization: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate RPN dominance visualization: {str(e)}")

@router.get("/rpn/statistical")
async def get_rpn_statistical_visualization(
    time_window: str = Query(default="all", description="Time window for data (24h, 7d, 30d, 90d, 1y, all)"),
    use_cache: bool = Query(default=True, description="Whether to use cached results")
):
    """
    Get RPN statistical analysis visualization
    
    Returns:
        RPN statistical analysis data - graceful handling for limited statistical features
    """
    try:
        logger.info(f"Getting RPN statistical visualization for time_window: {time_window}")
        
        # Return informative message for missing statistical analysis
        return {
            "status": "success",
            "message": "Statistical analysis not available for this dataset",
            "data": [],
            "layout": {
                "title": "Statistical Analysis - No Data Available",
                "annotations": [{
                    "text": "Advanced statistical analysis not available for current RPN dataset.<br>This would require correlation matrices, distribution analysis, and statistical metrics.",
                    "xref": "paper", "yref": "paper",
                    "x": 0.5, "y": 0.5, "showarrow": False,
                    "font": {"size": 16, "color": "#8b949e"}
                }],
                "paper_bgcolor": "#0d1117",
                "plot_bgcolor": "#161b22",
                "font": {"color": "#f0f6fc"}
            },
            "metadata": {
                "data_points": 0,
                "time_range": time_window,
                "visualization_method": "statistical",
                "error_reason": "missing_statistical_features"
            }
        }
        
    except Exception as e:
        logger.error(f"Error getting RPN statistical visualization: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate RPN statistical visualization: {str(e)}")

@router.get("/health/check")
async def health_check(viz_service=Depends(get_visualization_service)):
    """
    Health check for visualization service
    
    Returns:
        Health status and service information
    """
    try:
        # Test basic functionality
        available = viz_service.get_available_visualizations()
        
        return {
            "status": "healthy",
            "service": "visualization_service",
            "database_enabled": viz_service.viz_agent.database_enabled,
            "available_visualizations": len(available["visualizations"]),
            "cache_enabled": True,
            "cached_items": len(viz_service.cache),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Visualization service health check failed: {e}")
        return {
            "status": "unhealthy",
            "service": "visualization_service",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }