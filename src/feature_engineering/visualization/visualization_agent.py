"""
Visualization Agent Framework
==============================

General visualization framework that unifies all design elements
while allowing specific implementations for different feature types.
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import logging
from typing import Dict, List, Optional, Any, Type
from pathlib import Path
import json
import sys
from datetime import datetime, timedelta

from .core.theme_manager import UnifiedThemeManager
from .core.interaction_manager import InteractionManager
from .core.html_output_manager import HTMLOutputManager
from .core.base_visualizer import BaseVisualizer

# Import database components if available
try:
    sys.path.append(str(Path(__file__).parent.parent.parent))
    from data_management import DatabaseManager, ConfigManager, BTCDataReader
    DATABASE_AVAILABLE = True
except ImportError:
    DATABASE_AVAILABLE = False
    
# Import logging utilities if available
try:
    from ..utils import get_logger
except ImportError:
    def get_logger(name):
        return logging.getLogger(name)


class VisualizationAgent:
    """
    General visualization framework that unifies all design elements
    while allowing specific implementations
    """
    
    def __init__(self, 
                 output_dir: str = None,
                 db_manager=None,
                 data_reader=None):
        """
        Initialize the visualization agent with database integration
        
        Args:
            output_dir: Directory for HTML output files
            db_manager: Database manager instance (optional)
            data_reader: Data reader instance (optional)
        """
        self.logger = get_logger('visualization_agent')
        
        # Database integration
        self.db_manager = db_manager
        self.data_reader = data_reader
        
        # Initialize database components if not provided
        if DATABASE_AVAILABLE and (db_manager is None or data_reader is None):
            try:
                config_manager = ConfigManager('src/data_management/default_config.yaml')
                if db_manager is None:
                    self.db_manager = DatabaseManager(config_manager.get_database_config())
                if data_reader is None:
                    self.data_reader = BTCDataReader(self.db_manager, config_manager, self.logger)
                    
                self.logger.info("Database integration initialized")
            except Exception as e:
                self.logger.warning(f"Could not initialize database integration: {e}")
                self.db_manager = None
                self.data_reader = None
        
        self.database_enabled = self.db_manager is not None and self.data_reader is not None
        
        # Initialize core managers
        self.theme_manager = UnifiedThemeManager()
        self.interaction_manager = InteractionManager()
        self.output_manager = HTMLOutputManager()
        
        # Set output directory
        if output_dir is None:
            output_dir = "src/feature_engineering/visualization/output"
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Registry for visualizers
        self.registered_visualizers = {}
        self._register_default_visualizers()
        
        # Initialize API bridge for API integration
        self.api_bridge = None
        self._initialize_api_bridge()
        
        self.logger.info(f"VisualizationAgent initialized with output directory: {self.output_dir}")
    
    def _register_default_visualizers(self):
        """Register all default visualizers"""
        try:
            from .visualizers.rpn_visualizer import RPNVisualizer
            from .visualizers.binning_visualizer import BinningVisualizer
            from .visualizers.dominance_visualizer import DominanceVisualizer
            from .visualizers.signal_visualizer import SignalVisualizer
            from .visualizers.transfer_visualizer import TransferVolumeVisualizer
            from .visualizers.general_visualizer import GeneralVisualizer
            from .visualizers.volatility_visualizer import VolatilityVisualizer
            from .visualizers.momentum_visualizer import MomentumVisualizer
            from .visualizers.advanced_statistical_visualizer import AdvancedStatisticalVisualizer
            from .visualizers.trend_visualizer import TrendVisualizer
            
            self.registered_visualizers = {
                # Navigation mapping (10 categories)
                'overview': GeneralVisualizer,      # General overview
                'rpn': RPNVisualizer,               # RPN Analysis  
                'transfer': TransferVolumeVisualizer, # Transfer Volume
                'binning': BinningVisualizer,       # Price Binning
                'dominance': DominanceVisualizer,   # Market Dominance
                'signals': SignalVisualizer,        # Trading Signals
                'volatility': VolatilityVisualizer, # Volatility
                'momentum': MomentumVisualizer,     # Momentum
                'statistical': AdvancedStatisticalVisualizer, # Statistical
                'trend': TrendVisualizer,           # Trend Analysis
                
                # Legacy aliases for backward compatibility
                'general': GeneralVisualizer,
                'signal': SignalVisualizer
            }
            
            self.logger.info(f"Registered {len(self.registered_visualizers)} visualizers")
        except ImportError as e:
            self.logger.warning(f"Some visualizers could not be imported: {e}")
    
    def register_visualizer(self, feature_type: str, visualizer_class: Type[BaseVisualizer]):
        """
        Register a custom visualizer
        
        Args:
            feature_type: Type identifier for the feature
            visualizer_class: Class that inherits from BaseVisualizer
        """
        if not issubclass(visualizer_class, BaseVisualizer):
            raise ValueError(f"Visualizer must inherit from BaseVisualizer")
        
        self.registered_visualizers[feature_type] = visualizer_class
        self.logger.info(f"Registered visualizer for feature type: {feature_type}")
    
    def visualize(self, 
                  data: pd.DataFrame,
                  feature_type: str,
                  title: Optional[str] = None,
                  **kwargs) -> go.Figure:
        """
        Create visualization with unified design
        
        Args:
            data: DataFrame with feature data
            feature_type: Type of feature to visualize
            title: Optional title for the visualization
            **kwargs: Additional arguments passed to visualizer
            
        Returns:
            Enhanced Plotly figure with unified design
        """
        # Validate feature type
        if feature_type not in self.registered_visualizers:
            available = ", ".join(self.registered_visualizers.keys())
            raise ValueError(f"Unknown feature type: {feature_type}. Available types: {available}")
        
        # Get visualizer class
        visualizer_class = self.registered_visualizers[feature_type]
        
        # Initialize visualizer with unified components
        visualizer = visualizer_class(
            data=data,
            theme_manager=self.theme_manager,
            interaction_manager=self.interaction_manager
        )
        
        # Create base figure with specific logic
        self.logger.info(f"Creating {feature_type} visualization")
        fig = visualizer.create_charts(title=title, **kwargs)
        
        # Apply unified enhancements
        fig = self.enhance_figure(fig)
        
        return fig
    
    def enhance_figure(self, fig: go.Figure) -> go.Figure:
        """
        Apply all unified enhancements to a figure
        
        Args:
            fig: Base Plotly figure
            
        Returns:
            Enhanced figure with unified theme and interactions
        """
        # Apply dark tech theme
        fig = self.theme_manager.apply_dark_tech_theme(fig)
        
        # Add time range selector for time series
        if self._is_time_series(fig):
            fig = self.interaction_manager.add_time_range_selector(fig)
        
        # Add crosshair hover interaction
        fig = self.interaction_manager.add_crosshair_hover(fig)
        
        # Customize modebar
        fig = self.interaction_manager.add_modebar_config(fig)
        
        return fig
    
    def _is_time_series(self, fig: go.Figure) -> bool:
        """Check if figure contains time series data"""
        for trace in fig.data:
            if hasattr(trace, 'x') and trace.x is not None:
                # Check if x-axis looks like dates
                sample = str(trace.x[0]) if len(trace.x) > 0 else ""
                if any(char in sample for char in ['-', '/', 'T', ':']):
                    return True
        return False
    
    def get_data_from_database(self, 
                              time_window: str = "30d",
                              features: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Get feature data directly from database for visualization
        
        Args:
            time_window: Time window for data ("30d", "90d", "1y", "all")
            features: Specific features to retrieve (None for all)
            
        Returns:
            DataFrame with feature data from database
        """
        
        if not self.database_enabled:
            self.logger.error("Database not available for data retrieval")
            return pd.DataFrame()
        
        try:
            # Calculate time range
            end_time = datetime.now()
            if time_window == "30d":
                start_time = end_time - timedelta(days=30)
            elif time_window == "90d":
                start_time = end_time - timedelta(days=90)
            elif time_window == "1y":
                start_time = end_time - timedelta(days=365)
            else:  # "all"
                start_time = None
            
            # Get data from database
            self.logger.info(
                f"📊 Retrieving data from database",
                time_window=time_window,
                start_time=start_time.isoformat() if start_time else 'all',
                specific_features=len(features) if features else 'all'
            )
            
            data = self.data_reader.get_all_features(start_time=start_time)
            
            # Filter specific features if requested
            if features and not data.empty:
                available_features = [f for f in features if f in data.columns]
                if 'time' not in available_features:
                    available_features.insert(0, 'time')
                data = data[available_features]
            
            self.logger.info(
                f"✅ Retrieved data from database",
                records=len(data),
                features=len(data.columns) - 1,  # Exclude time column
                date_range=f"{data['time'].min()} to {data['time'].max()}" if not data.empty and 'time' in data.columns else 'N/A'
            )
            
            return data
            
        except Exception as e:
            self.logger.error(f"Error retrieving data from database: {e}")
            return pd.DataFrame()
    
    def create_unified_dashboard(self,
                                data: Optional[pd.DataFrame] = None,
                                time_window: str = "30d",
                                feature_groups: Optional[Dict[str, List[str]]] = None,
                                output_filename: str = "dashboard.html") -> str:
        """
        Generate complete HTML dashboard with all visualizations
        
        Args:
            data: DataFrame with feature data (optional, will read from database if None)
            time_window: Time window for data if reading from database
            feature_groups: Optional grouping of features
            output_filename: Name of output HTML file
            
        Returns:
            Path to generated HTML file
        """
        self.logger.info(
            "🎨 Creating unified dashboard",
            data_provided=data is not None,
            time_window=time_window,
            database_enabled=self.database_enabled
        )
        
        # Get data from database if not provided
        if data is None:
            if self.database_enabled:
                self.logger.info(f"Reading data from database (window: {time_window})")
                data = self.get_data_from_database(time_window=time_window)
                
                if data.empty:
                    self.logger.error("No data available from database for visualization")
                    return None
            else:
                self.logger.error("No data provided and database not available")
                return None
        
        # Default feature groups if not provided
        if feature_groups is None:
            feature_groups = self._detect_feature_groups(data)
        
        # Generate visualizations for each feature group
        figures = {}
        for feature_type in self.registered_visualizers.keys():
            try:
                # Check if we have data for this feature type
                if self._has_feature_data(data, feature_type):
                    fig = self.visualize(data, feature_type)
                    figures[feature_type] = fig
                    self.logger.info(f"Created {feature_type} visualization")
            except Exception as e:
                self.logger.warning(f"Could not create {feature_type} visualization: {e}")
        
        # Generate HTML dashboard
        output_path = self.output_dir / output_filename
        html_path = self.output_manager.create_dashboard(
            data=data,
            figures=figures,
            output_path=str(output_path)
        )
        
        self.logger.info(f"Dashboard saved to: {html_path}")
        return html_path
    
    def _detect_feature_groups(self, data: pd.DataFrame) -> Dict[str, List[str]]:
        """Detect available feature groups from data columns"""
        feature_groups = {}
        
        # RPN features
        rpn_cols = [col for col in data.columns if any(x in col.lower() for x in ['rpn', 'cwt', 'kalman', 'lld', 'fll', 'fsl'])]
        if rpn_cols:
            feature_groups['rpn'] = rpn_cols
        
        # Binning features
        bin_cols = [col for col in data.columns if 'bin' in col.lower()]
        if bin_cols:
            feature_groups['binning'] = bin_cols
        
        # Dominance features
        dom_cols = [col for col in data.columns if 'dominance' in col.lower() or 'regime' in col.lower()]
        if dom_cols:
            feature_groups['dominance'] = dom_cols
        
        # Signal features
        sig_cols = [col for col in data.columns if 'signal' in col.lower() or 'ceiling' in col.lower() or 'reversal' in col.lower()]
        if sig_cols:
            feature_groups['signal'] = sig_cols
        
        # Transfer volume features
        trans_cols = [col for col in data.columns if 'transfer' in col.lower()]
        if trans_cols:
            feature_groups['transfer'] = trans_cols
        
        # Volatility features
        vol_cols = [col for col in data.columns if any(x in col.lower() for x in ['volatility', 'garch', 'adaptive_volatility'])]
        if vol_cols:
            feature_groups['volatility'] = vol_cols
        
        # Momentum features
        mom_cols = [col for col in data.columns if any(x in col.lower() for x in ['rsi', 'macd', 'roc', 'stochastic', 'momentum'])]
        if mom_cols:
            feature_groups['momentum'] = mom_cols
        
        # Statistical features
        stat_cols = [col for col in data.columns if any(x in col.lower() for x in ['skewness', 'kurtosis', 'correlation', 'spike_ratio', 'statistical'])]
        if stat_cols:
            feature_groups['statistical'] = stat_cols
        
        # Trend features
        trend_cols = [col for col in data.columns if any(x in col.lower() for x in ['kama', 'trend', 'adaptive_ma', 'kaufman'])]
        if trend_cols:
            feature_groups['trend'] = trend_cols
        
        # General features (anything not categorized)
        all_categorized = set()
        for feature_list in feature_groups.values():
            all_categorized.update(feature_list)
        
        numeric_cols = [col for col in data.columns if col != 'time' and pd.api.types.is_numeric_dtype(data[col])]
        uncategorized = [col for col in numeric_cols if col not in all_categorized]
        
        if uncategorized:
            feature_groups['general'] = uncategorized
        
        return feature_groups
    
    def _has_feature_data(self, data: pd.DataFrame, feature_type: str) -> bool:
        """Check if DataFrame has data for specific feature type"""
        feature_indicators = {
            'rpn': ['risk_priority_number', 'lld_cwt_kf', 'rpn', 'cwt', 'kalman', 'lld', 'fll', 'fsl'],
            'binning': ['bin_index', 'bin_momentum', 'bin_'],
            'dominance': ['dominance', 'market_regime', 'dominance_'],
            'signal': ['signal_class', 'ceiling_bottom', 'reversal', 'signal_'],
            'transfer': ['transfer', 'lth', 'sth'],
            'volatility': ['volatility', 'garch', 'adaptive_volatility'],
            'momentum': ['rsi', 'macd', 'roc', 'stochastic', 'momentum'],
            'statistical': ['skewness', 'kurtosis', 'correlation', 'spike_ratio', 'statistical'],
            'trend': ['kama', 'trend', 'adaptive_ma', 'kaufman'],
            'general': []  # General handles any numeric columns
        }
        
        indicators = feature_indicators.get(feature_type, [])
        
        # For general visualizer, check if there are any numeric columns
        if feature_type == 'general':
            numeric_cols = [col for col in data.columns if col != 'time' and pd.api.types.is_numeric_dtype(data[col])]
            return len(numeric_cols) > 0
        
        # For other types, check for specific indicators
        for indicator in indicators:
            if any(indicator in col.lower() for col in data.columns):
                return True
        return False
    
    def save_visualization(self, 
                          fig: go.Figure,
                          filename: str,
                          include_plotlyjs: str = 'cdn') -> str:
        """
        Save a single visualization to HTML file
        
        Args:
            fig: Plotly figure to save
            filename: Output filename
            include_plotlyjs: How to include plotly.js ('cdn', 'inline', 'directory')
            
        Returns:
            Path to saved file
        """
        output_path = self.output_dir / filename
        
        # Save as HTML
        fig.write_html(
            str(output_path),
            include_plotlyjs=include_plotlyjs,
            config={
                'displayModeBar': True,
                'displaylogo': False,
                'modeBarButtonsToAdd': ['drawline', 'drawopenpath', 'eraseshape'],
                'modeBarButtonsToRemove': ['lasso2d', 'select2d'],
                'toImageButtonOptions': {
                    'format': 'png',
                    'filename': filename.replace('.html', ''),
                    'height': 1080,
                    'width': 1920,
                    'scale': 2
                }
            }
        )
        
        self.logger.info(f"Visualization saved to: {output_path}")
        return str(output_path)
    
    def batch_generate_visualizations(self, 
                                    data: pd.DataFrame,
                                    feature_types: Optional[List[str]] = None) -> Dict[str, str]:
        """
        Generate multiple visualizations in batch
        
        Args:
            data: DataFrame with feature data
            feature_types: List of feature types to generate (None for all)
            
        Returns:
            Dictionary mapping feature type to file path
        """
        if feature_types is None:
            feature_types = list(self.registered_visualizers.keys())
        
        output_paths = {}
        
        for feature_type in feature_types:
            if feature_type in self.registered_visualizers:
                try:
                    # Check if we have data for this feature
                    if self._has_feature_data(data, feature_type):
                        fig = self.visualize(data, feature_type)
                        filename = f"{feature_type}_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
                        path = self.save_visualization(fig, filename)
                        output_paths[feature_type] = path
                except Exception as e:
                    self.logger.error(f"Failed to generate {feature_type} visualization: {e}")
        
        self.logger.info(f"Generated {len(output_paths)} visualizations")
        return output_paths
    
    # =============================================================================
    # DATABASE-SPECIFIC METHODS
    # =============================================================================
    
    def create_dashboard_from_database(self, 
                                      time_window: str = "30d",
                                      output_filename: str = None) -> Optional[str]:
        """
        Create dashboard directly from database without requiring data input
        
        Args:
            time_window: Time window for data retrieval
            output_filename: Output filename (auto-generated if None)
            
        Returns:
            Path to generated dashboard or None if failed
        """
        
        if not self.database_enabled:
            self.logger.error("Database not enabled - cannot create dashboard from database")
            return None
        
        # Auto-generate filename if not provided
        if output_filename is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_filename = f"dashboard_{time_window}_{timestamp}.html"
        
        self.logger.info(
            f"📊 Creating dashboard from database",
            time_window=time_window,
            output_filename=output_filename
        )
        
        try:
            # Get data from database
            data = self.get_data_from_database(time_window=time_window)
            
            if data.empty:
                self.logger.warning("No data available in database for visualization")
                return None
            
            # Create dashboard with database data
            return self.create_unified_dashboard(
                data=data,
                time_window=time_window,
                output_filename=output_filename
            )
            
        except Exception as e:
            self.logger.error(f"Failed to create dashboard from database: {e}")
            return None
    
    def get_available_features(self) -> Dict[str, List[str]]:
        """
        Get list of available features from database
        
        Returns:
            Dictionary mapping feature categories to feature lists
        """
        
        if not self.database_enabled:
            self.logger.warning("Database not enabled - cannot get available features")
            return {}
        
        try:
            # Get a small sample of data to determine available features
            sample_data = self.data_reader.get_all_features(
                start_time=datetime.now() - timedelta(days=1)
            )
            
            if sample_data.empty:
                # Try getting any data if recent data not available
                sample_data = self.data_reader.get_all_features()
                
            if sample_data.empty:
                self.logger.warning("No data available to determine features")
                return {}
            
            return self._detect_feature_groups(sample_data)
            
        except Exception as e:
            self.logger.error(f"Error getting available features: {e}")
            return {}
    
    def get_data_summary(self) -> Dict[str, Any]:
        """
        Get summary of available data in database
        
        Returns:
            Summary statistics of available data
        """
        
        if not self.database_enabled:
            return {'error': 'Database not enabled'}
        
        try:
            summary = self.data_reader.get_data_summary()
            
            # Add visualization-specific info
            sample_data = self.data_reader.get_all_features(
                start_time=datetime.now() - timedelta(days=1)
            )
            
            if not sample_data.empty:
                summary['visualization_ready'] = True
                summary['available_features'] = len(sample_data.columns) - 1  # Exclude time
                summary['latest_data'] = sample_data['time'].max().isoformat() if 'time' in sample_data.columns else 'N/A'
            else:
                summary['visualization_ready'] = False
                summary['available_features'] = 0
                summary['latest_data'] = 'N/A'
            
            return summary
            
        except Exception as e:
            return {'error': str(e)}
    
    # =============================================================================
    # API INTEGRATION METHODS
    # =============================================================================
    
    def _initialize_api_bridge(self):
        """Initialize API bridge for API integration"""
        try:
            from .api_bridge import APIBridge
            self.api_bridge = APIBridge(self)
            self.logger.info("API bridge initialized successfully")
        except ImportError as e:
            self.logger.warning(f"API bridge not available: {e}")
            self.api_bridge = None
        except Exception as e:
            self.logger.error(f"Error initializing API bridge: {e}")
            self.api_bridge = None
    
    def to_plotly_json(self, fig: go.Figure, feature_type: str) -> Dict[str, Any]:
        """
        Convert Plotly figure to JSON-serializable format for API response
        
        Args:
            fig: Plotly figure
            feature_type: Type of feature visualization
            
        Returns:
            JSON-serializable dictionary with figure data
        """
        if self.api_bridge:
            return self.api_bridge.to_plotly_json(fig, feature_type)
        else:
            # Fallback implementation without API bridge
            return {
                "data": fig.to_dict().get("data", []),
                "layout": fig.to_dict().get("layout", {}),
                "config": {
                    "displayModeBar": True,
                    "displaylogo": False
                },
                "metadata": {
                    "feature_type": feature_type,
                    "generated_at": datetime.now().isoformat()
                }
            }
    
    def create_api_visualization(self, 
                                data: pd.DataFrame,
                                feature_type: str,
                                time_window: str = "30d",
                                **kwargs) -> Dict[str, Any]:
        """
        Create visualization optimized for API response
        
        Args:
            data: DataFrame with feature data
            feature_type: Type of feature to visualize
            time_window: Time window for data
            **kwargs: Additional parameters
            
        Returns:
            Complete API response with visualization data
        """
        if self.api_bridge:
            return self.api_bridge.create_api_visualization(
                data, feature_type, time_window, **kwargs
            )
        else:
            # Fallback implementation
            try:
                fig = self.visualize(data, feature_type, **kwargs)
                return self.to_plotly_json(fig, feature_type)
            except Exception as e:
                return {
                    "status": "error",
                    "message": str(e),
                    "feature_type": feature_type
                }
    
    def create_batch_api_visualizations(self,
                                      data: pd.DataFrame,
                                      feature_types: List[str],
                                      time_window: str = "30d") -> Dict[str, Any]:
        """
        Create multiple visualizations for API response
        
        Args:
            data: DataFrame with feature data
            feature_types: List of feature types to visualize
            time_window: Time window for data
            
        Returns:
            Dictionary with all visualizations
        """
        if self.api_bridge:
            return self.api_bridge.create_batch_visualizations(
                data, feature_types, time_window
            )
        else:
            # Fallback implementation
            results = {}
            for feature_type in feature_types:
                try:
                    if self._has_feature_data(data, feature_type):
                        fig = self.visualize(data, feature_type)
                        results[feature_type] = self.to_plotly_json(fig, feature_type)
                    else:
                        results[feature_type] = {
                            "status": "no_data",
                            "message": f"No data available for {feature_type}"
                        }
                except Exception as e:
                    results[feature_type] = {
                        "status": "error",
                        "message": str(e)
                    }
            
            return {
                "visualizations": results,
                "time_window": time_window,
                "generated_at": datetime.now().isoformat()
            }
    
    def get_realtime_update(self,
                           feature_type: str,
                           new_data: pd.DataFrame,
                           last_timestamp: Optional[str] = None) -> Dict[str, Any]:
        """
        Generate real-time update for existing visualization
        
        Args:
            feature_type: Type of feature
            new_data: New data points
            last_timestamp: Last timestamp client has
            
        Returns:
            Real-time update data
        """
        if self.api_bridge:
            return self.api_bridge.get_realtime_update(
                feature_type, new_data, last_timestamp
            )
        else:
            # Fallback implementation
            try:
                if new_data.empty:
                    return {
                        "status": "no_update",
                        "feature_type": feature_type,
                        "message": "No new data available"
                    }
                
                # Get relevant columns
                feature_groups = self._detect_feature_groups(new_data)
                relevant_features = feature_groups.get(feature_type, [])
                
                if not relevant_features:
                    return {
                        "status": "no_update",
                        "feature_type": feature_type,
                        "message": "No relevant features found"
                    }
                
                # Return latest data points
                update_data = []
                for _, row in new_data.tail(10).iterrows():  # Last 10 points
                    data_point = {
                        "timestamp": row.get('time', datetime.now()).isoformat()
                    }
                    for feature in relevant_features:
                        if feature in row:
                            data_point[feature] = float(row[feature]) if pd.notna(row[feature]) else None
                    update_data.append(data_point)
                
                return {
                    "status": "success",
                    "feature_type": feature_type,
                    "data": update_data,
                    "generated_at": datetime.now().isoformat()
                }
                
            except Exception as e:
                return {
                    "status": "error",
                    "message": str(e),
                    "feature_type": feature_type
                }
    
    def export_for_api(self,
                      data: pd.DataFrame,
                      feature_type: str,
                      export_format: str = "json") -> Dict[str, Any]:
        """
        Export visualization data in specified format for API
        
        Args:
            data: DataFrame with feature data
            feature_type: Type of feature
            export_format: Export format (json, csv, html)
            
        Returns:
            Export data in requested format
        """
        if self.api_bridge:
            return self.api_bridge.export_visualization_data(
                data, feature_type, export_format
            )
        else:
            # Fallback implementation
            try:
                if export_format == "json":
                    fig = self.visualize(data, feature_type)
                    return {
                        "format": "json",
                        "data": self.to_plotly_json(fig, feature_type),
                        "filename": f"{feature_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                    }
                elif export_format == "html":
                    fig = self.visualize(data, feature_type)
                    html_content = fig.to_html(include_plotlyjs='cdn')
                    return {
                        "format": "html",
                        "content": html_content,
                        "filename": f"{feature_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
                    }
                else:
                    return {
                        "status": "error",
                        "message": f"Unsupported export format: {export_format}"
                    }
            except Exception as e:
                return {
                    "status": "error",
                    "message": str(e)
                }
    
    def get_api_bridge_status(self) -> Dict[str, Any]:
        """Get API bridge status"""
        if self.api_bridge:
            return self.api_bridge.get_status()
        else:
            return {
                "bridge_active": False,
                "message": "API bridge not initialized",
                "fallback_mode": True
            }