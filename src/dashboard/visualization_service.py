"""
Visualization Service Layer
===========================

Converts visualization agent outputs to API-compatible JSON responses.
Provides caching and optimization for dashboard visualizations.
"""

import json
import logging
from typing import Dict, Any, Optional, List
from datetime import datetime, timedelta
import pandas as pd
from pathlib import Path
import hashlib
from functools import lru_cache

from ..feature_engineering.visualization.visualization_agent import VisualizationAgent
from ..data_management import DatabaseManager, ConfigManager, BTCDataReader

logger = logging.getLogger(__name__)

def json_serializer(obj):
    """JSON serializer function that handles datetime, numpy objects, and special floats"""
    import math
    
    if isinstance(obj, (datetime, pd.Timestamp)):
        return obj.isoformat()
    elif isinstance(obj, float):
        # Handle special float values
        if math.isnan(obj):
            return None
        elif math.isinf(obj):
            return None if obj > 0 else None  # Both +inf and -inf become None
        return obj
    elif hasattr(obj, 'dtype'):  # numpy arrays and scalars
        if obj.dtype.kind in ['i', 'f']:  # integer or float
            if hasattr(obj, 'tolist'):
                # Convert array to list and handle special values
                arr_list = obj.tolist()
                return _clean_special_floats(arr_list)
            else:
                # Single numpy scalar
                val = float(obj)
                if math.isnan(val) or math.isinf(val):
                    return None
                return val
        elif obj.dtype.kind in ['U', 'S']:  # unicode or string
            return str(obj)
        else:
            return obj.tolist() if hasattr(obj, 'tolist') else str(obj)
    elif hasattr(obj, '__array__'):  # array-like objects
        return _clean_special_floats(obj.tolist())
    elif hasattr(obj, 'item'):  # numpy scalars
        val = obj.item()
        if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
            return None
        return val
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")

def _clean_special_floats(obj):
    """Recursively clean special float values from nested structures"""
    import math
    
    if isinstance(obj, list):
        return [_clean_special_floats(item) for item in obj]
    elif isinstance(obj, dict):
        return {k: _clean_special_floats(v) for k, v in obj.items()}
    elif isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    return obj

class VisualizationService:
    """
    Service layer for converting visualizations to API responses
    """
    
    def __init__(self, db_manager: Optional[DatabaseManager] = None, 
                 data_reader: Optional[BTCDataReader] = None,
                 cache_ttl: int = 300):
        """
        Initialize visualization service
        
        Args:
            db_manager: Database manager instance
            data_reader: Data reader instance
            cache_ttl: Cache time-to-live in seconds
        """
        self.logger = logger
        self.cache_ttl = cache_ttl
        self.cache = {}
        self.cache_timestamps = {}
        
        # Initialize visualization agent
        self.viz_agent = VisualizationAgent(
            db_manager=db_manager,
            data_reader=data_reader
        )
        
        # Store database components as instance attributes
        self.db_manager = db_manager
        self.data_reader = data_reader
        
        # Initialize database components if not provided
        if db_manager is None or data_reader is None:
            try:
                config_manager = ConfigManager('src/data_management/default_config.yaml')
                if db_manager is None:
                    self.db_manager = DatabaseManager(config_manager.get_database_config())
                    
                if data_reader is None:
                    self.data_reader = BTCDataReader(self.db_manager, config_manager, self.logger)
                    
                # Update viz agent with database components
                self.viz_agent.db_manager = self.db_manager
                self.viz_agent.data_reader = self.data_reader
                self.viz_agent.database_enabled = True
                
            except Exception as e:
                self.logger.warning(f"Could not initialize database: {e}")
                self.db_manager = None
                self.data_reader = None
    
    def get_visualization(self, 
                         feature_type: str,
                         time_window: str = "30d",
                         use_cache: bool = True,
                         **kwargs) -> Dict[str, Any]:
        """
        Get visualization data as JSON for API response
        
        Args:
            feature_type: Type of feature to visualize
            time_window: Time window for data
            use_cache: Whether to use cached results
            **kwargs: Additional parameters for visualization
            
        Returns:
            Dictionary with visualization data for API response
        """
        # Generate cache key
        cache_key = self._generate_cache_key(feature_type, time_window, **kwargs)
        
        # Check cache
        if use_cache and self._is_cache_valid(cache_key):
            self.logger.info(f"Returning cached visualization for {feature_type}")
            return self.cache[cache_key]
        
        try:
            # For RPN feature type, use direct database query
            if feature_type == "rpn":
                return self.get_rpn_visualization_from_database(time_window=time_window, use_cache=use_cache)
            
            # Get data from database
            data = self.viz_agent.get_data_from_database(time_window=time_window)
            
            if data.empty:
                return {
                    "status": "error",
                    "message": "No data available for visualization",
                    "feature_type": feature_type
                }
            
            # Create visualization
            fig = self.viz_agent.visualize(data, feature_type, **kwargs)
            
            # Convert to JSON-serializable format
            viz_data = self._figure_to_json(fig, feature_type)
            
            # Add metadata
            viz_data["metadata"] = {
                "feature_type": feature_type,
                "time_window": time_window,
                "data_points": len(data),
                "generated_at": datetime.now().isoformat(),
                "cache_ttl": self.cache_ttl
            }
            
            # Cache result
            if use_cache:
                self._update_cache(cache_key, viz_data)
            
            return viz_data
            
        except Exception as e:
            self.logger.error(f"Error generating visualization for {feature_type}: {e}")
            return {
                "status": "error",
                "message": str(e),
                "feature_type": feature_type
            }
    
    def get_available_visualizations(self) -> Dict[str, Any]:
        """
        Get list of available visualization types
        
        Returns:
            Dictionary with available visualizations and their metadata
        """
        visualizations = {}
        
        for viz_type in self.viz_agent.registered_visualizers.keys():
            visualizations[viz_type] = {
                "name": viz_type.replace('_', ' ').title(),
                "description": self._get_visualization_description(viz_type),
                "supported_time_windows": ["24h", "7d", "30d", "90d", "1y", "all"],
                "has_data": self._check_data_availability(viz_type)
            }
        
        return {
            "visualizations": visualizations,
            "total": len(visualizations),
            "database_enabled": self.viz_agent.database_enabled
        }
    
    def get_batch_visualizations(self,
                                feature_types: List[str],
                                time_window: str = "30d") -> Dict[str, Any]:
        """
        Generate multiple visualizations in batch
        
        Args:
            feature_types: List of feature types to visualize
            time_window: Time window for data
            
        Returns:
            Dictionary with all requested visualizations
        """
        results = {}
        
        # Get data once for all visualizations
        data = self.viz_agent.get_data_from_database(time_window=time_window)
        
        if data.empty:
            return {
                "status": "error",
                "message": "No data available for visualizations",
                "requested_types": feature_types
            }
        
        for feature_type in feature_types:
            if feature_type in self.viz_agent.registered_visualizers:
                try:
                    if self.viz_agent._has_feature_data(data, feature_type):
                        fig = self.viz_agent.visualize(data, feature_type)
                        results[feature_type] = self._figure_to_json(fig, feature_type)
                    else:
                        results[feature_type] = {
                            "status": "no_data",
                            "message": f"No data available for {feature_type}"
                        }
                except Exception as e:
                    self.logger.error(f"Error generating {feature_type}: {e}")
                    results[feature_type] = {
                        "status": "error",
                        "message": str(e)
                    }
            else:
                results[feature_type] = {
                    "status": "error",
                    "message": f"Unknown visualization type: {feature_type}"
                }
        
        return {
            "visualizations": results,
            "time_window": time_window,
            "generated_at": datetime.now().isoformat()
        }
    
    def get_realtime_data(self, 
                         feature_type: str,
                         last_timestamp: Optional[str] = None) -> Dict[str, Any]:
        """
        Get real-time data updates for a specific feature type
        
        Args:
            feature_type: Type of feature
            last_timestamp: Last data timestamp client has
            
        Returns:
            Dictionary with new data points since last_timestamp
        """
        try:
            # Parse last timestamp
            if last_timestamp:
                last_dt = pd.to_datetime(last_timestamp)
                start_time = last_dt
            else:
                start_time = datetime.now() - timedelta(minutes=5)
            
            # Get recent data
            data = self.viz_agent.get_data_from_database(time_window="5m")
            
            if not data.empty and 'time' in data.columns:
                # Filter data after last timestamp
                if last_timestamp:
                    data = data[data['time'] > last_dt]
                
                # Get relevant columns for feature type
                relevant_cols = self._get_relevant_columns(data, feature_type)
                
                if relevant_cols:
                    # Prepare update data
                    update_data = {
                        "feature_type": feature_type,
                        "data": data[['time'] + relevant_cols].to_dict('records'),
                        "timestamp": datetime.now().isoformat(),
                        "has_more": False
                    }
                    return update_data
            
            return {
                "feature_type": feature_type,
                "data": [],
                "timestamp": datetime.now().isoformat(),
                "has_more": False
            }
            
        except Exception as e:
            self.logger.error(f"Error getting realtime data: {e}")
            return {
                "status": "error",
                "message": str(e),
                "feature_type": feature_type
            }
    
    def export_visualization(self,
                           feature_type: str,
                           format: str = "json",
                           time_window: str = "30d") -> Dict[str, Any]:
        """
        Export visualization data in specified format
        
        Args:
            feature_type: Type of feature to export
            format: Export format (json, csv, html)
            time_window: Time window for data
            
        Returns:
            Dictionary with export data or file path
        """
        try:
            # Get visualization data
            viz_data = self.get_visualization(feature_type, time_window)
            
            if viz_data.get("status") == "error":
                return viz_data
            
            if format == "json":
                return viz_data
            
            elif format == "csv":
                # Get raw data for CSV export
                data = self.viz_agent.get_data_from_database(time_window=time_window)
                relevant_cols = self._get_relevant_columns(data, feature_type)
                
                if relevant_cols:
                    export_data = data[['time'] + relevant_cols]
                    csv_content = export_data.to_csv(index=False)
                    
                    return {
                        "format": "csv",
                        "content": csv_content,
                        "filename": f"{feature_type}_{time_window}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                    }
            
            elif format == "html":
                # Generate standalone HTML
                fig = self.viz_agent.visualize(
                    self.viz_agent.get_data_from_database(time_window=time_window),
                    feature_type
                )
                html_content = fig.to_html(include_plotlyjs='cdn')
                
                return {
                    "format": "html",
                    "content": html_content,
                    "filename": f"{feature_type}_{time_window}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
                }
            
            else:
                return {
                    "status": "error",
                    "message": f"Unsupported export format: {format}"
                }
                
        except Exception as e:
            self.logger.error(f"Error exporting visualization: {e}")
            return {
                "status": "error",
                "message": str(e)
            }
    
    # Private helper methods
    
    def _figure_to_json(self, fig, feature_type: str) -> Dict[str, Any]:
        """Convert Plotly figure to JSON-serializable format"""
        try:
            # Convert figure to dictionary and serialize with custom encoder
            fig_dict = fig.to_dict()
            
            # Clean data and layout to ensure JSON serialization
            data = json.loads(json.dumps(fig_dict.get("data", []), default=json_serializer))
            layout = json.loads(json.dumps(fig_dict.get("layout", {}), default=json_serializer))
            
            return {
                "data": data,
                "layout": layout,
                "config": {
                    "displayModeBar": True,
                    "displaylogo": False,
                    "modeBarButtonsToAdd": ["drawline", "drawopenpath", "eraseshape"],
                    "modeBarButtonsToRemove": ["lasso2d", "select2d"],
                    "toImageButtonOptions": {
                        "format": "png",
                        "filename": feature_type,
                        "height": 1080,
                        "width": 1920,
                        "scale": 2
                    }
                }
            }
        except Exception as e:
            self.logger.error(f"Error converting figure to JSON: {e}")
            return {
                "data": [],
                "layout": {},
                "config": {},
                "error": f"Figure conversion failed: {str(e)}"
            }
    
    def get_rpn_visualization_from_database(self, 
                                           time_window: str = "30d",
                                           use_cache: bool = True) -> Dict[str, Any]:
        """
        Get RPN visualization data directly from database
        
        Args:
            time_window: Time window for data
            use_cache: Whether to use cached results
            
        Returns:
            Dictionary with RPN visualization data
        """
        # Generate cache key
        cache_key = self._generate_cache_key("rpn", time_window, source="database")
        
        # Check cache
        if use_cache and self._is_cache_valid(cache_key):
            self.logger.info("Returning cached RPN visualization from database")
            return self.cache[cache_key]
        
        try:
            # Ensure database connection is available
            if not hasattr(self, 'db_manager') or not self.db_manager:
                return {
                    "status": "error", 
                    "message": "Database connection not available for RPN visualization",
                    "feature_type": "rpn"
                }
            
            # Query RPN data from btc_features_rpn table
            rpn_data = self._get_rpn_data_from_database(time_window)
            
            if rpn_data is None or rpn_data.empty:
                return {
                    "status": "error", 
                    "message": "No RPN data available in database",
                    "feature_type": "rpn"
                }
            
            # Initialize RPNVisualizer with database data
            from ..feature_engineering.visualization.core.theme_manager import UnifiedThemeManager
            from ..feature_engineering.visualization.core.interaction_manager import InteractionManager
            from ..feature_engineering.visualization.visualizers.rpn_visualizer import RPNVisualizer
            
            theme_manager = UnifiedThemeManager()
            interaction_manager = InteractionManager()
            
            visualizer = RPNVisualizer(
                data=rpn_data,
                theme_manager=theme_manager, 
                interaction_manager=interaction_manager
            )
            
            # Generate RPN visualization
            fig = visualizer.create_charts(title="Live RPN Analysis from Database")
            
            # Convert to JSON-serializable format
            viz_data = self._figure_to_json(fig, "rpn")
            
            # Add metadata
            viz_data["metadata"] = {
                "feature_type": "rpn",
                "source": "database", 
                "table": "btc_features_rpn",
                "time_window": time_window,
                "data_points": len(rpn_data),
                "columns": list(rpn_data.columns),
                "generated_at": datetime.now().isoformat(),
                "cache_ttl": self.cache_ttl
            }
            
            # Cache result
            if use_cache:
                self._update_cache(cache_key, viz_data)
            
            return viz_data
            
        except Exception as e:
            self.logger.error(f"Error generating RPN visualization from database: {e}")
            return {
                "status": "error",
                "message": str(e),
                "feature_type": "rpn"
            }
    
    def _get_rpn_data_from_database(self, time_window: str = None, start_date: str = None, end_date: str = None) -> pd.DataFrame:
        """Get RPN data from btc_features_rpn table"""
        if not hasattr(self, 'db_manager') or not self.db_manager:
            self.logger.warning("No database manager available for RPN data query")
            return pd.DataFrame()
        
        # Build WHERE clause
        if start_date and end_date:
            # Custom date range
            time_condition = f"time >= '{start_date}' AND time <= '{end_date}'"
        elif time_window:
            # Predefined time window
            time_condition = self._get_time_condition(time_window)
        else:
            # Get all data
            time_condition = "1=1"
        
        query = f"""
        SELECT 
            time,
            price,
            risk_priority_number,
            lld_cwt_kf,
            fll_cwt_kf,
            fsl_cwt_kf,
            diff_ls_cwt_kf,
            lld_cwt_kf_smooth,
            diff_ls_smooth,
            corr_case,
            delta_fll,
            delta_fsl,
            is_rpn_extreme
        FROM btc_features_rpn
        WHERE {time_condition}
        ORDER BY time ASC
        """
        
        try:
            data = self.db_manager.read_data(query)
            
            # Ensure proper data types and handle missing columns
            if not data.empty:
                # Rename timestamp column to time for visualizer compatibility
                if 'timestamp' in data.columns and 'time' not in data.columns:
                    data = data.rename(columns={'timestamp': 'time'})
                
                # Ensure required columns exist (with defaults if missing)
                required_cols = {
                    'time': pd.Timestamp.now(),
                    'price': 0.0,
                    'risk_priority_number': 0.0,
                    'is_rpn_extreme': 0
                }
                
                for col, default_val in required_cols.items():
                    if col not in data.columns:
                        data[col] = default_val
                
                # Convert data types
                numeric_cols = ['price', 'risk_priority_number', 'lld_cwt_kf', 
                               'fll_cwt_kf', 'fsl_cwt_kf', 'diff_ls_cwt_kf',
                               'lld_cwt_kf_smooth', 'diff_ls_smooth', 'delta_fll', 'delta_fsl']
                
                for col in numeric_cols:
                    if col in data.columns:
                        data[col] = pd.to_numeric(data[col], errors='coerce')
                
                # Convert time column
                data['time'] = pd.to_datetime(data['time'])
                
                # Handle is_rpn_extreme column
                if 'is_rpn_extreme' in data.columns:
                    data['is_rpn_extreme'] = pd.to_numeric(data['is_rpn_extreme'], errors='coerce').fillna(0)
                
                self.logger.info(f"Loaded {len(data)} RPN records from database for time condition: {time_condition}")
            
            return data
            
        except Exception as e:
            self.logger.error(f"Error querying RPN data from database: {e}")
            return pd.DataFrame()
    
    def _get_time_condition(self, time_window: str) -> str:
        """Convert time window to SQL WHERE condition"""
        if time_window == "all":
            return "1=1"
        
        # Parse time window
        time_mapping = {
            "24h": "INTERVAL '24 hours'",
            "7d": "INTERVAL '7 days'", 
            "30d": "INTERVAL '30 days'",
            "90d": "INTERVAL '90 days'",
            "1y": "INTERVAL '1 year'"
        }
        
        interval = time_mapping.get(time_window, "INTERVAL '30 days'")
        return f"time >= NOW() - {interval}"
    
    def _generate_cache_key(self, feature_type: str, time_window: str, **kwargs) -> str:
        """Generate cache key for visualization"""
        key_parts = [feature_type, time_window]
        key_parts.extend([f"{k}={v}" for k, v in sorted(kwargs.items())])
        key_string = "_".join(key_parts)
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def _is_cache_valid(self, cache_key: str) -> bool:
        """Check if cached data is still valid"""
        if cache_key not in self.cache:
            return False
        
        cache_time = self.cache_timestamps.get(cache_key)
        if not cache_time:
            return False
        
        age = (datetime.now() - cache_time).total_seconds()
        return age < self.cache_ttl
    
    def _update_cache(self, cache_key: str, data: Dict[str, Any]):
        """Update cache with new data"""
        self.cache[cache_key] = data
        self.cache_timestamps[cache_key] = datetime.now()
        
        # Clean old cache entries
        self._clean_cache()
    
    def _clean_cache(self):
        """Remove expired cache entries"""
        current_time = datetime.now()
        expired_keys = []
        
        for key, timestamp in self.cache_timestamps.items():
            age = (current_time - timestamp).total_seconds()
            if age > self.cache_ttl:
                expired_keys.append(key)
        
        for key in expired_keys:
            del self.cache[key]
            del self.cache_timestamps[key]
    
    def _get_visualization_description(self, viz_type: str) -> str:
        """Get description for visualization type"""
        descriptions = {
            'rpn': 'Risk Priority Number analysis with CWT, Kalman, and combined metrics',
            'binning': 'Price binning analysis with momentum and distribution metrics',
            'dominance': 'Market dominance and regime detection analysis',
            'signal': 'Trading signal generation and analysis',
            'transfer': 'Bitcoin transfer volume analysis with LTH/STH metrics',
            'volatility': 'Volatility analysis with GARCH and adaptive metrics',
            'momentum': 'Momentum indicators including RSI, MACD, and Stochastic',
            'statistical': 'Statistical metrics including skewness, kurtosis, and correlations',
            'trend': 'Trend analysis with adaptive moving averages and KAMA',
            'general': 'General feature visualization and analysis'
        }
        return descriptions.get(viz_type, f'Analysis for {viz_type} features')
    
    def _check_data_availability(self, viz_type: str) -> bool:
        """Check if data is available for visualization type"""
        try:
            # Get sample data to check availability
            data = self.viz_agent.get_data_from_database(time_window="1d")
            return self.viz_agent._has_feature_data(data, viz_type) if not data.empty else False
        except:
            return False
    
    def _get_relevant_columns(self, data: pd.DataFrame, feature_type: str) -> List[str]:
        """Get relevant columns for a feature type"""
        feature_groups = self.viz_agent._detect_feature_groups(data)
        return feature_groups.get(feature_type, [])
    
    def get_rpn_visualization_custom_range(self, 
                                          start_date: str,
                                          end_date: str,
                                          use_cache: bool = True) -> Dict[str, Any]:
        """
        Get RPN visualization for custom date range
        
        Args:
            start_date: Start date in ISO format
            end_date: End date in ISO format
            use_cache: Whether to use cached results
            
        Returns:
            Dictionary with RPN visualization data for custom date range
        """
        # Generate cache key
        cache_key = self._generate_cache_key("rpn", f"custom_{start_date}_{end_date}")
        
        # Check cache
        if use_cache and self._is_cache_valid(cache_key):
            self.logger.info("Returning cached custom range RPN visualization")
            return self.cache[cache_key]
        
        try:
            # Ensure database connection is available
            if not hasattr(self, 'db_manager') or not self.db_manager:
                return {
                    "status": "error", 
                    "message": "Database connection not available for RPN visualization",
                    "feature_type": "rpn"
                }
            
            # Query RPN data for custom date range
            rpn_data = self._get_rpn_data_from_database(start_date=start_date, end_date=end_date)
            
            if rpn_data is None or rpn_data.empty:
                return {
                    "status": "error", 
                    "message": f"No RPN data available for date range {start_date} to {end_date}",
                    "feature_type": "rpn"
                }
            
            # Initialize RPNVisualizer with database data
            from ..feature_engineering.visualization.core.theme_manager import UnifiedThemeManager
            from ..feature_engineering.visualization.core.interaction_manager import InteractionManager
            from ..feature_engineering.visualization.visualizers.rpn_visualizer import RPNVisualizer
            
            theme_manager = UnifiedThemeManager()
            interaction_manager = InteractionManager()
            
            visualizer = RPNVisualizer(
                data=rpn_data,
                theme_manager=theme_manager, 
                interaction_manager=interaction_manager
            )
            
            # Generate RPN visualization
            title = f"RPN Analysis ({start_date} to {end_date})"
            fig = visualizer.create_charts(title=title)
            
            # Convert to JSON-serializable format
            viz_data = self._figure_to_json(fig, "rpn")
            
            # Add metadata
            viz_data["metadata"] = {
                "feature_type": "rpn",
                "source": "database", 
                "table": "btc_features_rpn",
                "date_range": {
                    "start": start_date,
                    "end": end_date
                },
                "data_points": len(rpn_data),
                "columns": list(rpn_data.columns),
                "generated_at": datetime.now().isoformat(),
                "cache_ttl": self.cache_ttl
            }
            
            # Cache result
            if use_cache:
                self._update_cache(cache_key, viz_data)
            
            return viz_data
            
        except Exception as e:
            self.logger.error(f"Error generating custom range RPN visualization: {e}")
            return {
                "status": "error",
                "message": str(e),
                "feature_type": "rpn"
            }
    
    def get_rpn_data_info(self) -> Dict[str, Any]:
        """
        Get information about available RPN data
        
        Returns:
            Dictionary with RPN data information
        """
        try:
            if not hasattr(self, 'db_manager') or not self.db_manager:
                return {
                    "status": "error",
                    "message": "Database connection not available"
                }
            
            # Get data range and count
            info_query = """
            SELECT 
                COUNT(*) as total_rows,
                MIN(time) as earliest_date,
                MAX(time) as latest_date,
                COUNT(DISTINCT DATE(time)) as unique_dates
            FROM btc_features_rpn
            WHERE time IS NOT NULL
            """
            
            info_data = self.db_manager.read_data(info_query)
            
            if info_data.empty:
                return {
                    "status": "error",
                    "message": "No RPN data found"
                }
            
            # Get column information
            columns_query = """
            SELECT column_name, data_type, is_nullable
            FROM information_schema.columns
            WHERE table_name = 'btc_features_rpn'
            ORDER BY ordinal_position
            """
            
            columns_data = self.db_manager.read_data(columns_query)
            
            # Get data quality statistics
            quality_query = """
            SELECT 
                COUNT(CASE WHEN fsl_cwt_kf IS NOT NULL THEN 1 END) as fsl_non_null,
                COUNT(CASE WHEN fll_cwt_kf IS NOT NULL THEN 1 END) as fll_non_null,
                COUNT(CASE WHEN risk_priority_number IS NOT NULL THEN 1 END) as rpn_non_null,
                AVG(CASE WHEN fsl_cwt_kf IS NOT NULL THEN fsl_cwt_kf END) as fsl_avg,
                AVG(CASE WHEN fll_cwt_kf IS NOT NULL THEN fll_cwt_kf END) as fll_avg,
                STDDEV(CASE WHEN fsl_cwt_kf IS NOT NULL THEN fsl_cwt_kf END) as fsl_std,
                STDDEV(CASE WHEN fll_cwt_kf IS NOT NULL THEN fll_cwt_kf END) as fll_std
            FROM btc_features_rpn
            """
            
            quality_data = self.db_manager.read_data(quality_query)
            
            result = {
                "status": "success",
                "data_info": {
                    "total_rows": int(info_data.iloc[0]['total_rows']),
                    "earliest_date": info_data.iloc[0]['earliest_date'].isoformat() if info_data.iloc[0]['earliest_date'] else None,
                    "latest_date": info_data.iloc[0]['latest_date'].isoformat() if info_data.iloc[0]['latest_date'] else None,
                    "unique_dates": int(info_data.iloc[0]['unique_dates']),
                    "columns": columns_data.to_dict('records') if not columns_data.empty else []
                },
                "data_quality": {
                    "fsl_coverage": int(quality_data.iloc[0]['fsl_non_null']) if not quality_data.empty else 0,
                    "fll_coverage": int(quality_data.iloc[0]['fll_non_null']) if not quality_data.empty else 0,
                    "rpn_coverage": int(quality_data.iloc[0]['rpn_non_null']) if not quality_data.empty else 0,
                    "fsl_stats": {
                        "mean": float(quality_data.iloc[0]['fsl_avg']) if not quality_data.empty and quality_data.iloc[0]['fsl_avg'] is not None else None,
                        "std": float(quality_data.iloc[0]['fsl_std']) if not quality_data.empty and quality_data.iloc[0]['fsl_std'] is not None else None
                    },
                    "fll_stats": {
                        "mean": float(quality_data.iloc[0]['fll_avg']) if not quality_data.empty and quality_data.iloc[0]['fll_avg'] is not None else None,
                        "std": float(quality_data.iloc[0]['fll_std']) if not quality_data.empty and quality_data.iloc[0]['fll_std'] is not None else None
                    }
                },
                "generated_at": datetime.now().isoformat()
            }
            
            return result
            
        except Exception as e:
            self.logger.error(f"Error getting RPN data info: {e}")
            return {
                "status": "error",
                "message": str(e)
            }
    
    def validate_rpn_data(self) -> Dict[str, Any]:
        """
        Validate RPN data for common issues
        
        Returns:
            Dictionary with validation results
        """
        try:
            if not hasattr(self, 'db_manager') or not self.db_manager:
                return {
                    "status": "error",
                    "message": "Database connection not available"
                }
            
            validation_results = {
                "status": "success",
                "validations": [],
                "issues_found": [],
                "summary": {},
                "validated_at": datetime.now().isoformat()
            }
            
            # Check for constant values in FSL/FLL
            constant_check_query = """
            SELECT 
                'fsl_cwt_kf' as column_name,
                COUNT(DISTINCT fsl_cwt_kf) as unique_values,
                MIN(fsl_cwt_kf) as min_val,
                MAX(fsl_cwt_kf) as max_val,
                COUNT(*) as total_rows
            FROM btc_features_rpn
            WHERE fsl_cwt_kf IS NOT NULL
            UNION ALL
            SELECT 
                'fll_cwt_kf' as column_name,
                COUNT(DISTINCT fll_cwt_kf) as unique_values,
                MIN(fll_cwt_kf) as min_val,
                MAX(fll_cwt_kf) as max_val,
                COUNT(*) as total_rows
            FROM btc_features_rpn
            WHERE fll_cwt_kf IS NOT NULL
            """
            
            constant_data = self.db_manager.read_data(constant_check_query)
            
            for _, row in constant_data.iterrows():
                col_name = row['column_name']
                unique_vals = row['unique_values']
                total_rows = row['total_rows']
                
                if unique_vals == 1:
                    validation_results["issues_found"].append({
                        "type": "constant_values",
                        "column": col_name,
                        "description": f"{col_name} has only 1 unique value across {total_rows} rows",
                        "severity": "high"
                    })
                elif unique_vals < 10:
                    validation_results["issues_found"].append({
                        "type": "limited_variation",
                        "column": col_name,
                        "description": f"{col_name} has only {unique_vals} unique values across {total_rows} rows",
                        "severity": "medium"
                    })
                
                validation_results["validations"].append({
                    "check": "value_variation",
                    "column": col_name,
                    "unique_values": int(unique_vals),
                    "total_rows": int(total_rows),
                    "variation_ratio": float(unique_vals) / float(total_rows),
                    "status": "pass" if unique_vals > 10 else "fail"
                })
            
            # Check for missing data patterns
            missing_check_query = """
            SELECT 
                COUNT(*) as total_rows,
                COUNT(CASE WHEN fsl_cwt_kf IS NULL THEN 1 END) as fsl_missing,
                COUNT(CASE WHEN fll_cwt_kf IS NULL THEN 1 END) as fll_missing,
                COUNT(CASE WHEN risk_priority_number IS NULL THEN 1 END) as rpn_missing,
                COUNT(CASE WHEN price IS NULL THEN 1 END) as price_missing
            FROM btc_features_rpn
            """
            
            missing_data = self.db_manager.read_data(missing_check_query)
            
            if not missing_data.empty:
                total_rows = missing_data.iloc[0]['total_rows']
                for col in ['fsl', 'fll', 'rpn', 'price']:
                    missing_count = missing_data.iloc[0][f'{col}_missing']
                    missing_pct = (missing_count / total_rows) * 100 if total_rows > 0 else 0
                    
                    validation_results["validations"].append({
                        "check": "missing_data",
                        "column": col,
                        "missing_count": int(missing_count),
                        "missing_percentage": round(missing_pct, 2),
                        "status": "pass" if missing_pct < 10 else "fail"
                    })
                    
                    if missing_pct > 50:
                        validation_results["issues_found"].append({
                            "type": "high_missing_data",
                            "column": col,
                            "description": f"{col} has {missing_pct:.1f}% missing values",
                            "severity": "high"
                        })
            
            # Summary
            validation_results["summary"] = {
                "total_checks": len(validation_results["validations"]),
                "passed_checks": len([v for v in validation_results["validations"] if v["status"] == "pass"]),
                "failed_checks": len([v for v in validation_results["validations"] if v["status"] == "fail"]),
                "issues_count": len(validation_results["issues_found"]),
                "overall_status": "healthy" if len(validation_results["issues_found"]) == 0 else "issues_detected"
            }
            
            return validation_results
            
        except Exception as e:
            self.logger.error(f"Error validating RPN data: {e}")
            return {
                "status": "error",
                "message": str(e)
            }
    
    def clear_cache(self):
        """Clear all cached visualizations"""
        self.cache.clear()
        self.cache_timestamps.clear()
        self.logger.info("Visualization cache cleared")