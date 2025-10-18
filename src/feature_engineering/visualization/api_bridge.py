"""
API Bridge for Visualization Agent
==================================

Connects the visualization agent to API endpoints, enabling seamless
integration between the visualization system and the dashboard API.
"""

import json
import logging
from typing import Dict, Any, Optional, List, Union
from datetime import datetime
import pandas as pd
from pathlib import Path
import plotly.graph_objects as go
from plotly.utils import PlotlyJSONEncoder

from .visualization_agent import VisualizationAgent

logger = logging.getLogger(__name__)

class APIBridge:
    """
    Bridge between VisualizationAgent and API endpoints
    """
    
    def __init__(self, visualization_agent: VisualizationAgent):
        """
        Initialize API bridge with visualization agent
        
        Args:
            visualization_agent: VisualizationAgent instance
        """
        self.viz_agent = visualization_agent
        self.logger = logger
        
    def to_plotly_json(self, fig: go.Figure, feature_type: str) -> Dict[str, Any]:
        """
        Convert Plotly figure to JSON-serializable format for API response
        
        Args:
            fig: Plotly figure
            feature_type: Type of feature visualization
            
        Returns:
            JSON-serializable dictionary with figure data
        """
        try:
            # Convert figure to dictionary
            fig_dict = fig.to_dict()
            
            # Ensure all data is JSON serializable
            serializable_dict = json.loads(json.dumps(fig_dict, cls=PlotlyJSONEncoder))
            
            return {
                "data": serializable_dict.get("data", []),
                "layout": serializable_dict.get("layout", {}),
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
                },
                "metadata": {
                    "feature_type": feature_type,
                    "chart_type": self._detect_chart_type(fig),
                    "traces_count": len(fig.data),
                    "generated_at": datetime.now().isoformat()
                }
            }
            
        except Exception as e:
            self.logger.error(f"Error converting figure to JSON: {e}")
            return {
                "error": f"Failed to convert figure to JSON: {str(e)}",
                "feature_type": feature_type,
                "generated_at": datetime.now().isoformat()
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
        try:
            # Validate inputs
            if data.empty:
                return {
                    "status": "error",
                    "message": "No data provided for visualization",
                    "feature_type": feature_type
                }
            
            if feature_type not in self.viz_agent.registered_visualizers:
                available_types = list(self.viz_agent.registered_visualizers.keys())
                return {
                    "status": "error",
                    "message": f"Unknown feature type: {feature_type}. Available: {available_types}",
                    "feature_type": feature_type
                }
            
            # Create visualization
            fig = self.viz_agent.visualize(data, feature_type, **kwargs)
            
            # Convert to API-friendly format
            api_response = self.to_plotly_json(fig, feature_type)
            
            # Add additional metadata
            api_response["metadata"].update({
                "time_window": time_window,
                "data_points": len(data),
                "data_range": {
                    "start": data.index.min().isoformat() if hasattr(data.index, 'min') else None,
                    "end": data.index.max().isoformat() if hasattr(data.index, 'max') else None
                } if not data.empty else None,
                "features_included": self._get_relevant_features(data, feature_type)
            })
            
            # Add status
            api_response["status"] = "success"
            
            return api_response
            
        except Exception as e:
            self.logger.error(f"Error creating API visualization for {feature_type}: {e}")
            return {
                "status": "error",
                "message": str(e),
                "feature_type": feature_type,
                "generated_at": datetime.now().isoformat()
            }
    
    def create_batch_visualizations(self,
                                  data: pd.DataFrame,
                                  feature_types: List[str],
                                  time_window: str = "30d") -> Dict[str, Any]:
        """
        Create multiple visualizations in batch for API response
        
        Args:
            data: DataFrame with feature data
            feature_types: List of feature types to visualize
            time_window: Time window for data
            
        Returns:
            Dictionary with all visualizations
        """
        results = {}
        
        if data.empty:
            return {
                "status": "error",
                "message": "No data provided for visualizations",
                "requested_types": feature_types
            }
        
        for feature_type in feature_types:
            try:
                if self.viz_agent._has_feature_data(data, feature_type):
                    results[feature_type] = self.create_api_visualization(
                        data, feature_type, time_window
                    )
                else:
                    results[feature_type] = {
                        "status": "no_data",
                        "message": f"No relevant data found for {feature_type}",
                        "feature_type": feature_type
                    }
            except Exception as e:
                self.logger.error(f"Error creating visualization for {feature_type}: {e}")
                results[feature_type] = {
                    "status": "error",
                    "message": str(e),
                    "feature_type": feature_type
                }
        
        return {
            "visualizations": results,
            "time_window": time_window,
            "total_requested": len(feature_types),
            "successful": len([r for r in results.values() if r.get("status") == "success"]),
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
        try:
            if new_data.empty:
                return {
                    "status": "no_update",
                    "feature_type": feature_type,
                    "message": "No new data available"
                }
            
            # Filter data if last_timestamp provided
            if last_timestamp and 'time' in new_data.columns:
                last_dt = pd.to_datetime(last_timestamp)
                new_data = new_data[new_data['time'] > last_dt]
            
            if new_data.empty:
                return {
                    "status": "no_update",
                    "feature_type": feature_type,
                    "message": "No new data since last timestamp"
                }
            
            # Get relevant features for this type
            relevant_features = self._get_relevant_features(new_data, feature_type)
            
            if not relevant_features:
                return {
                    "status": "no_update",
                    "feature_type": feature_type,
                    "message": "No relevant features in new data"
                }
            
            # Prepare update data
            update_data = []
            for _, row in new_data.iterrows():
                data_point = {
                    "timestamp": row.get('time', datetime.now()).isoformat(),
                }
                
                # Add relevant feature values
                for feature in relevant_features:
                    if feature in row:
                        data_point[feature] = float(row[feature]) if pd.notna(row[feature]) else None
                
                update_data.append(data_point)
            
            return {
                "status": "success",
                "feature_type": feature_type,
                "update_type": "data_points",
                "data": update_data,
                "count": len(update_data),
                "generated_at": datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"Error generating realtime update for {feature_type}: {e}")
            return {
                "status": "error",
                "message": str(e),
                "feature_type": feature_type
            }
    
    def export_visualization_data(self,
                                 data: pd.DataFrame,
                                 feature_type: str,
                                 export_format: str = "json") -> Dict[str, Any]:
        """
        Export visualization data in specified format
        
        Args:
            data: DataFrame with feature data
            feature_type: Type of feature
            export_format: Export format (json, csv, html)
            
        Returns:
            Export data in requested format
        """
        try:
            if export_format == "json":
                # Create visualization and return as JSON
                result = self.create_api_visualization(data, feature_type)
                return {
                    "format": "json",
                    "data": result,
                    "filename": f"{feature_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                }
            
            elif export_format == "csv":
                # Export raw data as CSV
                relevant_features = self._get_relevant_features(data, feature_type)
                
                if relevant_features:
                    # Include time column if available
                    columns = ['time'] if 'time' in data.columns else []
                    columns.extend(relevant_features)
                    export_data = data[columns]
                    csv_content = export_data.to_csv(index=False)
                    
                    return {
                        "format": "csv",
                        "content": csv_content,
                        "filename": f"{feature_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                    }
                else:
                    return {
                        "status": "error",
                        "message": f"No relevant features found for {feature_type}"
                    }
            
            elif export_format == "html":
                # Create visualization and export as HTML
                fig = self.viz_agent.visualize(data, feature_type)
                html_content = fig.to_html(
                    include_plotlyjs='cdn',
                    config={
                        "displayModeBar": True,
                        "displaylogo": False
                    }
                )
                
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
            self.logger.error(f"Error exporting visualization: {e}")
            return {
                "status": "error",
                "message": str(e)
            }
    
    def get_visualization_config(self, feature_type: str) -> Dict[str, Any]:
        """
        Get configuration information for a visualization type
        
        Args:
            feature_type: Type of feature
            
        Returns:
            Configuration information
        """
        try:
            if feature_type not in self.viz_agent.registered_visualizers:
                return {
                    "status": "error",
                    "message": f"Unknown visualization type: {feature_type}"
                }
            
            visualizer_class = self.viz_agent.registered_visualizers[feature_type]
            
            # Get basic configuration
            config = {
                "feature_type": feature_type,
                "name": feature_type.replace('_', ' ').title(),
                "class_name": visualizer_class.__name__,
                "description": self._get_feature_description(feature_type),
                "supported_parameters": {
                    "title": {
                        "type": "string",
                        "description": "Custom title for the visualization",
                        "optional": True
                    },
                    "time_window": {
                        "type": "string",
                        "description": "Time window for data analysis",
                        "options": ["24h", "7d", "30d", "90d", "1y", "all"],
                        "default": "30d"
                    }
                },
                "output_types": ["interactive", "static"],
                "export_formats": ["json", "csv", "html"],
                "realtime_capable": True,
                "chart_types": self._get_chart_types(feature_type)
            }
            
            return config
            
        except Exception as e:
            self.logger.error(f"Error getting config for {feature_type}: {e}")
            return {
                "status": "error",
                "message": str(e)
            }
    
    # Private helper methods
    
    def _detect_chart_type(self, fig: go.Figure) -> str:
        """Detect the primary chart type from a Plotly figure"""
        if not fig.data:
            return "empty"
        
        trace_types = [trace.type for trace in fig.data]
        
        if "scatter" in trace_types:
            return "line_chart"
        elif "bar" in trace_types:
            return "bar_chart"
        elif "heatmap" in trace_types:
            return "heatmap"
        elif "histogram" in trace_types:
            return "histogram"
        elif "box" in trace_types:
            return "box_plot"
        elif "violin" in trace_types:
            return "violin_plot"
        else:
            return trace_types[0] if trace_types else "unknown"
    
    def _get_relevant_features(self, data: pd.DataFrame, feature_type: str) -> List[str]:
        """Get list of relevant features for a specific feature type"""
        feature_groups = self.viz_agent._detect_feature_groups(data)
        return feature_groups.get(feature_type, [])
    
    def _get_feature_description(self, feature_type: str) -> str:
        """Get description for a feature type"""
        descriptions = {
            'rpn': 'Risk Priority Number analysis with CWT, Kalman filtering, and combined risk metrics',
            'binning': 'Price binning analysis with momentum and distribution statistics',
            'dominance': 'Market dominance and regime detection for trend analysis',
            'signal': 'Trading signal generation and technical analysis indicators',
            'transfer': 'Bitcoin on-chain transfer volume analysis with holder classifications',
            'volatility': 'Volatility analysis using GARCH models and adaptive indicators',
            'momentum': 'Momentum indicators including RSI, MACD, and stochastic oscillators',
            'statistical': 'Statistical analysis including skewness, kurtosis, and correlation metrics',
            'trend': 'Trend analysis using adaptive moving averages and Kaufman indicators',
            'general': 'General purpose feature visualization and analysis'
        }
        return descriptions.get(feature_type, f'Analysis and visualization for {feature_type} features')
    
    def _get_chart_types(self, feature_type: str) -> List[str]:
        """Get possible chart types for a feature type"""
        chart_mapping = {
            'rpn': ['line_chart', 'heatmap', 'scatter'],
            'binning': ['bar_chart', 'histogram', 'heatmap'],
            'dominance': ['line_chart', 'bar_chart', 'area_chart'],
            'signal': ['line_chart', 'scatter', 'bar_chart'],
            'transfer': ['line_chart', 'area_chart', 'bar_chart'],
            'volatility': ['line_chart', 'area_chart'],
            'momentum': ['line_chart', 'oscillator'],
            'statistical': ['histogram', 'box_plot', 'scatter'],
            'trend': ['line_chart', 'area_chart'],
            'general': ['line_chart', 'bar_chart', 'scatter']
        }
        return chart_mapping.get(feature_type, ['line_chart'])
    
    def get_status(self) -> Dict[str, Any]:
        """Get API bridge status"""
        return {
            "bridge_active": True,
            "visualization_agent": {
                "database_enabled": self.viz_agent.database_enabled,
                "registered_visualizers": len(self.viz_agent.registered_visualizers),
                "available_types": list(self.viz_agent.registered_visualizers.keys())
            },
            "supported_formats": ["json", "csv", "html"],
            "realtime_capable": True,
            "last_check": datetime.now().isoformat()
        }