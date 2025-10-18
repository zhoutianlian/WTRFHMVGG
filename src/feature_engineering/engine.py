"""
Enhanced Feature Engineering Engine with Advanced Features Integration

This module integrates the sophisticated feature engineering pipeline with dependency-aware
calculation, advanced features registry, and the new trading system architecture.

Combines:
- Original advanced features system (RPN, Binning, Dominance, Signals)
- New simplified architecture with PostgreSQL integration
- Dependency management and incremental calculation
- Error handling and logging
"""

import configparser
import logging
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Set
from pathlib import Path
import networkx as nx
from sqlalchemy import text
import sys
import os
import time
from contextlib import contextmanager

# Note: Advanced features now organized in proper module structure

# Create basic logger first (will be enhanced later if utils available)
logger = logging.getLogger(__name__)

# Import enhanced logging and utilities
try:
    from .utils import (
        get_logger, DataPipelineLogger, PerformanceProfiler, 
        ErrorContextLogger, PipelineStateManager, 
        DataQualityValidator, validate_dataframe
    )
except ImportError:
    # Fallback to basic logging if utils not available
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger(__name__)
    
    # Create dummy classes for compatibility
    class DataPipelineLogger:
        def __init__(self, *args, **kwargs): pass
        def log_data_operation(self, *args, **kwargs): pass
    
    class PerformanceProfiler:
        def __init__(self, *args, **kwargs): pass
        def profile_operation(self, *args, **kwargs):
            from contextlib import nullcontext
            return nullcontext()
    
    class ErrorContextLogger:
        def __init__(self, *args, **kwargs): pass
        def log_error_with_context(self, *args, **kwargs): pass
    
    class PipelineStateManager:
        def __init__(self, *args, **kwargs): pass
        def stage_context(self, *args, **kwargs):
            from contextlib import nullcontext
            return nullcontext()
    
    def validate_dataframe(*args, **kwargs): return True, {}
    def get_logger(name): return logging.getLogger(name)

# Handle imports based on execution context
try:
    from ..database.schema import get_engine, get_session
except ImportError:
    # If relative imports fail, try absolute imports
    sys.path.append(str(Path(__file__).parent.parent))
    from database.schema import get_engine, get_session

# Try importing advanced features, handle gracefully if not available
try:
    try:
        from .pipeline.registry import get_registry, ADVANCED_FEATURES_REGISTRY
        from .features.base import BaseAdvancedFeature
    except ImportError:
        # Try direct import if relative fails
        from pipeline.registry import get_registry, ADVANCED_FEATURES_REGISTRY
        from features.base import BaseAdvancedFeature
    ADVANCED_FEATURES_AVAILABLE = True
    logger.info("Advanced features registry loaded successfully")
except ImportError as e:
    logger.warning(f"Advanced features not available: {e}")
    ADVANCED_FEATURES_AVAILABLE = False
    
    # Create dummy registry
    class DummyRegistry:
        def list_features(self): return []
        def get_feature(self, name): return None
        def get_execution_order(self, features): return []
    
    def get_registry():
        return DummyRegistry()


class EnhancedFeatureEngine:
    """
    Enhanced feature engineering engine that integrates:
    1. Original advanced features system (orig/feature_engineer)
    2. New architecture database integration
    3. Dependency-aware incremental calculation
    """
    
    def __init__(self):
        self.config = self._load_config()
        
        # Initialize enhanced logging and utilities
        try:
            self.logger = get_logger('enhanced_feature_engine')
            self.pipeline_logger = DataPipelineLogger(self.logger)
            self.profiler = PerformanceProfiler(self.logger)
            self.error_logger = ErrorContextLogger(self.logger)
            self.validator = DataQualityValidator(self.logger)
        except:
            self.logger = logging.getLogger('enhanced_feature_engine')
            self.pipeline_logger = DataPipelineLogger()
            self.profiler = PerformanceProfiler()
            self.error_logger = ErrorContextLogger()
            self.validator = None
        
        # Database connections
        try:
            self.engine = get_engine()
            self.session = get_session()
        except:
            # Import data management if schema not available
            try:
                sys.path.append(str(Path(__file__).parent.parent))
                from data_management import DatabaseManager, ConfigManager, BTCDataDownloader, DataPreprocessor, BTCDataReader
                
                config_manager = ConfigManager('src/data_management/default_config.yaml')
                self.db_manager = DatabaseManager(config_manager.get_database_config())
                self.config_manager = config_manager
                self.data_downloader = BTCDataDownloader(self.db_manager, config_manager, self.logger)
                self.data_preprocessor = DataPreprocessor(self.db_manager, config_manager, self.logger)
                self.data_reader = BTCDataReader(self.db_manager, config_manager, self.logger)
                
                # Initialize state manager
                try:
                    self.state_manager = PipelineStateManager(self.db_manager, 'feature_pipeline', self.logger)
                except:
                    self.state_manager = None
                
            except ImportError as e:
                self.logger.error(f"Could not initialize data management components: {e}")
                self.db_manager = None
                self.config_manager = None
        
        # Integration with advanced features system
        self.advanced_registry = get_registry()
        
        # Only initialize feature pipeline if advanced features are available
        if ADVANCED_FEATURES_AVAILABLE:
            try:
                try:
                    from .pipeline.feature_pipeline import FeatureEngineeringPipeline
                except ImportError:
                    from pipeline.feature_pipeline import FeatureEngineeringPipeline
                # Only instantiate if a db_manager is available at init time
                if hasattr(self, 'db_manager') and self.db_manager is not None:
                    self.feature_pipeline = FeatureEngineeringPipeline(self.db_manager, self.logger, self.config_manager)
                else:
                    self.feature_pipeline = None
            except ImportError:
                self.feature_pipeline = None
        else:
            self.feature_pipeline = None
        
        # Traditional feature registry (simpler features)
        self.basic_feature_registry = self._initialize_basic_feature_registry()
        
        # Combined feature registry
        self.all_features = self._build_combined_feature_registry()
        
        self.logger.info(
            f"🚀 Enhanced Feature Engine initialized",
            total_features=len(self.all_features),
            advanced_features=len(self.advanced_registry.list_features()),
            basic_features=len(self.basic_feature_registry),
            database_available=hasattr(self, 'db_manager') and self.db_manager is not None
        )
        
    def _load_config(self):
        """Load configuration from config.ini"""
        config = configparser.ConfigParser()
        config_path = Path(__file__).parent.parent.parent / 'config' / 'config.ini'
        config.read(config_path)
        return config
    
    def _initialize_basic_feature_registry(self):
        """Initialize basic feature registry for simpler technical indicators"""
        return {
            # Raw price extraction (foundation for all other features)
            'price_usd': {
                'dependencies': [],
                'calculation': self._extract_price_data,
                'description': 'Extract BTC price data from raw_data table',
                'priority': 0,
                'category': 'basic'
            },
            
            # Volume features
            'volume_usd': {
                'dependencies': [],
                'calculation': self._extract_volume_data,
                'description': 'Extract BTC volume data from raw_data table',
                'priority': 0,
                'category': 'basic'
            },
            
            # Liquidation data (required for advanced features)
            'liquidation_lld': {
                'dependencies': [],
                'calculation': self._extract_liquidation_data,
                'description': 'Extract liquidation dominance data',
                'priority': 0,
                'category': 'basic',
                'params': {'metric': 'liquidation_dominance'}
            },
            
            'liquidation_fll': {
                'dependencies': [],
                'calculation': self._extract_liquidation_data,
                'description': 'Extract futures long liquidations data',
                'priority': 0,
                'category': 'basic',
                'params': {'metric': 'futures_long_liquidations'}
            },
            
            'liquidation_fsl': {
                'dependencies': [],
                'calculation': self._extract_liquidation_data,
                'description': 'Extract futures short liquidations data',
                'priority': 0,
                'category': 'basic',
                'params': {'metric': 'futures_short_liquidations'}
            },
            
            # Simple technical indicators (lower priority than advanced features)
            'price_sma_20': {
                'dependencies': ['price_usd'],
                'calculation': self._calculate_simple_sma,
                'description': '20-period Simple Moving Average of price',
                'priority': 10,
                'category': 'basic',
                'params': {'period': 20, 'source_column': 'price_usd'}
            },
            
            'price_ema_12': {
                'dependencies': ['price_usd'],
                'calculation': self._calculate_simple_ema,
                'description': '12-period Exponential Moving Average of price',
                'priority': 10,
                'category': 'basic',
                'params': {'period': 12, 'source_column': 'price_usd'}
            },
            
            'volume_sma_20': {
                'dependencies': ['volume_usd'],
                'calculation': self._calculate_simple_sma,
                'description': '20-period Simple Moving Average of volume',
                'priority': 10,
                'category': 'basic',
                'params': {'period': 20, 'source_column': 'volume_usd'}
            }
        }
    
    def _build_combined_feature_registry(self):
        """Build combined registry of all features (basic + advanced)"""
        combined = {}
        
        # Add basic features
        for name, config in self.basic_feature_registry.items():
            combined[name] = {
                'type': 'basic',
                'dependencies': config['dependencies'],
                'priority': config['priority'],
                'category': config['category'],
                'calculation': config['calculation'],
                'description': config['description'],
                'params': config.get('params', {})
            }
        
        # Add advanced features from registry
        for feature_name in self.advanced_registry.list_features():
            feature = self.advanced_registry.get_feature(feature_name)
            if feature:
                # Get priority from registry execution order
                priority_mapping = {
                    # Priority 0: RPN Features (base processing)
                    'cwt_detrending': 1, 'kalman_filtering': 1, 'ema_smoothing': 1,
                    'rpn_extreme': 1, 'correlation_analysis': 1, 'rpn_calculation': 1,
                    
                    # Priority 1: Binning Features
                    'kmeans_binning': 2, 'bin_momentum': 2, 'bin_analysis': 2,
                    
                    # Priority 2: Dominance Features
                    'dominance_calculation': 3, 'dominance_status': 3,
                    'dominance_classification': 3, 'market_regime': 3,
                    
                    # Priority 3: Signal Features
                    'beta_calculation': 4, 'ceiling_bottom': 4, 'reversal_signal': 4,
                    'signal_generation': 4, 'signal_analysis': 4,
                    
                    # Priority 4+: Advanced Features
                    'adaptive_volatility': 5, 'garch_volatility': 5, 'kalman_slope': 5,
                    # Priority 5: PLIE Features
                    'plie_calculation': 5,
                    'kama_fll': 6, 'kama_fsl': 6, 'kama_price': 6,
                    'momentum_indicators': 7, 'macd_price': 7,
                    'spike_ratio_fll': 8, 'spike_ratio_fsl': 8, 'spike_ratio_price': 8,
                    'roc_dynamics_fll': 9, 'roc_dynamics_price': 9,
                    'statistical_moments': 10
                }
                
                combined[feature_name] = {
                    'type': 'advanced',
                    'dependencies': feature.required_columns if hasattr(feature, 'required_columns') else [],
                    'priority': priority_mapping.get(feature_name, 5),
                    'category': 'advanced',
                    'feature_instance': feature,
                    'description': f"Advanced feature: {feature.feature_name}"
                }
        
        return combined
    
    def get_calculation_order(self, features: List[str]) -> List[str]:
        """Get optimal calculation order based on dependencies and priorities"""
        # Filter to only requested features that exist
        valid_features = [f for f in features if f in self.all_features]
        
        # Build dependency graph
        graph = nx.DiGraph()
        
        for feature in valid_features:
            graph.add_node(feature)
            feature_config = self.all_features[feature]
            
            for dependency in feature_config['dependencies']:
                if dependency in self.all_features:
                    graph.add_edge(dependency, feature)
        
        # Check for cycles
        if not nx.is_directed_acyclic_graph(graph):
            cycles = list(nx.simple_cycles(graph))
            raise ValueError(f"Circular dependencies detected: {cycles}")
        
        # Get topological order
        topo_order = list(nx.topological_sort(graph))
        
        # Sort by priority within topological constraints
        def sort_key(feature_name):
            feature_config = self.all_features.get(feature_name, {})
            return (feature_config.get('priority', 999), feature_name)
        
        # Group by priority levels and sort within each level
        priority_groups = {}
        for feature in topo_order:
            priority = self.all_features[feature]['priority']
            if priority not in priority_groups:
                priority_groups[priority] = []
            priority_groups[priority].append(feature)
        
        # Return features ordered by priority, maintaining topological constraints
        ordered_features = []
        for priority in sorted(priority_groups.keys()):
            ordered_features.extend(sorted(priority_groups[priority]))
        
        return ordered_features
    
    def prepare_dataframe_for_advanced_features(self) -> pd.DataFrame:
        """
        Prepare a DataFrame with the required data structure for advanced features
        This creates the base data that advanced features expect
        """
        try:
            # Load basic data that advanced features need
            with self.engine.connect() as conn:
                # Get the latest available data
                query = """
                    SELECT DISTINCT timestamp 
                    FROM raw_data 
                    ORDER BY timestamp DESC 
                    LIMIT 10000
                """
                timestamps_df = pd.read_sql(query, conn)
                
                if timestamps_df.empty:
                    logger.warning("No raw data available for feature engineering")
                    return pd.DataFrame()
                
                # Get time range
                latest_time = timestamps_df['timestamp'].max()
                earliest_time = latest_time - timedelta(days=90)  # 90 days of data
                
                # Load all required raw data
                base_query = """
                    SELECT 
                        timestamp as time,
                        source,
                        metric,
                        value
                    FROM raw_data 
                    WHERE timestamp >= %s AND timestamp <= %s
                    ORDER BY timestamp ASC
                """
                
                raw_data = pd.read_sql(base_query, conn, params=[earliest_time, latest_time])
                
                if raw_data.empty:
                    logger.warning("No raw data in specified time range")
                    return pd.DataFrame()
                
                # Pivot to get columns for each metric
                pivot_data = raw_data.pivot_table(
                    index='time', 
                    columns=['source', 'metric'], 
                    values='value', 
                    aggfunc='first'
                )
                
                # Flatten column names
                pivot_data.columns = [f"{source}_{metric}" for source, metric in pivot_data.columns]
                pivot_data.reset_index(inplace=True)
                
                # Create the expected column structure for advanced features
                df = pd.DataFrame()
                df['time'] = pivot_data['time']
                
                # Map to expected column names (based on original feature system)
                column_mapping = {
                    'price': ['price', 'btc_price', 'price_usd'],
                    'lld_normal': ['liquidation_dominance', 'lld', 'liquidation_dominance_normal'],
                    'fll_normal': ['futures_long_liquidations', 'fll', 'futures_long_liquidations_normal'],
                    'fsl_normal': ['futures_short_liquidations', 'fsl', 'futures_short_liquidations_normal']
                }
                
                # Try to find and map columns
                for expected_col, possible_names in column_mapping.items():
                    value_found = False
                    for possible_name in possible_names:
                        matching_cols = [col for col in pivot_data.columns if possible_name.lower() in col.lower()]
                        if matching_cols:
                            df[expected_col] = pivot_data[matching_cols[0]]
                            value_found = True
                            break
                    
                    if not value_found:
                        logger.warning(f"Could not find data for {expected_col}")
                        df[expected_col] = 0  # Fill with zeros as fallback
                
                # Add price column if found
                price_cols = [col for col in pivot_data.columns if 'price' in col.lower()]
                if price_cols:
                    df['price'] = pivot_data[price_cols[0]]
                else:
                    logger.warning("No price data found")
                    df['price'] = 50000  # Fallback price
                
                # Sort by time and clean up
                df = df.sort_values('time').reset_index(drop=True)
                df['time'] = pd.to_datetime(df['time'])
                
                # Fill NaN values
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                df[numeric_cols] = df[numeric_cols].fillna(method='ffill').fillna(0)
                
                logger.info(f"Prepared DataFrame with {len(df)} rows and columns: {list(df.columns)}")
                return df
                
        except Exception as e:
            logger.error(f"Error preparing DataFrame for advanced features: {e}")
            return pd.DataFrame()
    
    def calculate_advanced_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calculate advanced features using the original system"""
        try:
            if df.empty:
                logger.warning("Empty DataFrame provided for advanced feature calculation")
                return df
            
            # Get all advanced features in execution order
            advanced_feature_names = [name for name, config in self.all_features.items() 
                                    if config['type'] == 'advanced']
            
            execution_order = self.advanced_registry.get_execution_order(advanced_feature_names)
            
            logger.info(f"Calculating {len(execution_order)} advanced features")
            
            current_df = df.copy()
            
            # Execute features in dependency order
            for feature_name in execution_order:
                feature = self.advanced_registry.get_feature(feature_name)
                if feature is None:
                    continue
                
                try:
                    logger.debug(f"Calculating advanced feature: {feature_name}")
                    
                    # Check dependencies
                    is_valid, missing_deps = feature.validate_dependencies(current_df)
                    if not is_valid:
                        logger.warning(f"Feature {feature_name} missing dependencies: {missing_deps}")
                        continue
                    
                    # Calculate feature
                    current_df = feature.calculate(current_df)
                    
                    logger.debug(f"Successfully calculated {feature_name}")
                    
                except Exception as e:
                    logger.error(f"Error calculating advanced feature {feature_name}: {e}")
                    continue
            
            return current_df
            
        except Exception as e:
            logger.error(f"Error in advanced feature calculation: {e}")
            return df
    
    def store_features_to_database(self, df: pd.DataFrame):
        """Store calculated features to the database"""
        try:
            if df.empty or 'time' not in df.columns:
                logger.warning("No valid feature data to store")
                return
            
            with self.engine.connect() as conn:
                # Store each feature column
                for column in df.columns:
                    if column == 'time':
                        continue
                    
                    # Clean column name to be a valid feature name
                    feature_name = column.replace('_', '_').lower()
                    
                    for _, row in df.iterrows():
                        if pd.isna(row[column]):
                            continue
                        
                        try:
                            conn.execute(text("""
                                INSERT INTO features (timestamp, feature_name, value, metadata)
                                VALUES (:timestamp, :feature_name, :value, :metadata)
                                ON CONFLICT (timestamp, feature_name) 
                                DO UPDATE SET 
                                    value = EXCLUDED.value,
                                    metadata = EXCLUDED.metadata
                            """), {
                                'timestamp': row['time'],
                                'feature_name': feature_name,
                                'value': float(row[column]),
                                'metadata': json.dumps({'source': 'enhanced_feature_engine'})
                            })
                        except Exception as e:
                            logger.error(f"Error storing feature {feature_name} at {row['time']}: {e}")
                            continue
                
                conn.commit()
                logger.info(f"Stored features for {len(df)} time periods")
                
        except Exception as e:
            logger.error(f"Error storing features to database: {e}")
            raise
    
    def run_full_feature_engineering(self):
        """Run the complete feature engineering pipeline"""
        try:
            logger.info("Starting enhanced feature engineering pipeline")
            
            # Step 1: Prepare base data
            logger.info("Step 1: Preparing base DataFrame")
            base_df = self.prepare_dataframe_for_advanced_features()
            
            if base_df.empty:
                logger.error("No base data available, cannot proceed with feature engineering")
                return
            
            # Step 2: Calculate advanced features
            logger.info("Step 2: Calculating advanced features")
            enhanced_df = self.calculate_advanced_features(base_df)
            
            # Step 3: Store results
            logger.info("Step 3: Storing features to database")
            self.store_features_to_database(enhanced_df)
            
            # Step 4: Update feature metadata
            logger.info("Step 4: Updating feature metadata")
            self._update_feature_metadata()
            
            logger.info("Enhanced feature engineering pipeline completed successfully")
            
            return {
                'success': True,
                'features_calculated': len(enhanced_df.columns) - 1,  # Exclude time column
                'data_points': len(enhanced_df),
                'time_range': {
                    'start': enhanced_df['time'].min().isoformat() if not enhanced_df.empty else None,
                    'end': enhanced_df['time'].max().isoformat() if not enhanced_df.empty else None
                }
            }
            
        except Exception as e:
            logger.error(f"Enhanced feature engineering pipeline failed: {e}")
            return {
                'success': False,
                'error': str(e)
            }
    
    def _update_feature_metadata(self):
        """Update feature metadata table"""
        try:
            with self.engine.connect() as conn:
                # Update metadata for all features
                for feature_name, config in self.all_features.items():
                    conn.execute(text("""
                        INSERT INTO feature_metadata 
                        (feature_name, description, data_type, dependencies, calculation_method, updated_at)
                        VALUES (:feature_name, :description, :data_type, :dependencies, :calculation_method, NOW())
                        ON CONFLICT (feature_name) 
                        DO UPDATE SET 
                            description = EXCLUDED.description,
                            data_type = EXCLUDED.data_type,
                            dependencies = EXCLUDED.dependencies,
                            calculation_method = EXCLUDED.calculation_method,
                            updated_at = EXCLUDED.updated_at
                    """), {
                        'feature_name': feature_name,
                        'description': config['description'],
                        'data_type': 'float',
                        'dependencies': json.dumps(config['dependencies']),
                        'calculation_method': config['type']
                    })
                
                conn.commit()
                logger.info("Feature metadata updated successfully")
                
        except Exception as e:
            logger.error(f"Error updating feature metadata: {e}")
    
    # Basic feature calculation methods
    
    def _extract_price_data(self, **kwargs) -> pd.DataFrame:
        """Extract price data from raw_data table"""
        try:
            with self.engine.connect() as conn:
                query = """
                    SELECT timestamp, value 
                    FROM raw_data 
                    WHERE metric ILIKE '%price%' 
                    ORDER BY timestamp DESC 
                    LIMIT 10000
                """
                df = pd.read_sql(query, conn)
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                return df.set_index('timestamp').sort_index()
        except Exception as e:
            logger.error(f"Error extracting price data: {e}")
            return pd.DataFrame()
    
    def _extract_volume_data(self, **kwargs) -> pd.DataFrame:
        """Extract volume data from raw_data table"""
        try:
            with self.engine.connect() as conn:
                query = """
                    SELECT timestamp, value 
                    FROM raw_data 
                    WHERE metric ILIKE '%volume%' 
                    ORDER BY timestamp DESC 
                    LIMIT 10000
                """
                df = pd.read_sql(query, conn)
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                return df.set_index('timestamp').sort_index()
        except Exception as e:
            logger.error(f"Error extracting volume data: {e}")
            return pd.DataFrame()
    
    def _extract_liquidation_data(self, metric: str, **kwargs) -> pd.DataFrame:
        """Extract liquidation data from raw_data table"""
        try:
            with self.engine.connect() as conn:
                query = """
                    SELECT timestamp, value 
                    FROM raw_data 
                    WHERE metric ILIKE %s
                    ORDER BY timestamp DESC 
                    LIMIT 10000
                """
                df = pd.read_sql(query, conn, params=[f"%{metric}%"])
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                return df.set_index('timestamp').sort_index()
        except Exception as e:
            logger.error(f"Error extracting liquidation data for {metric}: {e}")
            return pd.DataFrame()
    
    def _calculate_simple_sma(self, period: int, source_column: str, **kwargs) -> pd.DataFrame:
        """Calculate Simple Moving Average"""
        try:
            # Load source data from features table
            with self.engine.connect() as conn:
                query = """
                    SELECT timestamp, value 
                    FROM features 
                    WHERE feature_name = %s 
                    ORDER BY timestamp ASC
                """
                df = pd.read_sql(query, conn, params=[source_column])
                
                if df.empty:
                    return pd.DataFrame()
                
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df.set_index('timestamp', inplace=True)
                
                # Calculate SMA
                df['value'] = df['value'].rolling(window=period).mean()
                
                return df.dropna()
        except Exception as e:
            logger.error(f"Error calculating SMA: {e}")
            return pd.DataFrame()
    
    def _calculate_simple_ema(self, period: int, source_column: str, **kwargs) -> pd.DataFrame:
        """Calculate Exponential Moving Average"""
        try:
            # Load source data from features table
            with self.engine.connect() as conn:
                query = """
                    SELECT timestamp, value 
                    FROM features 
                    WHERE feature_name = %s 
                    ORDER BY timestamp ASC
                """
                df = pd.read_sql(query, conn, params=[source_column])
                
                if df.empty:
                    return pd.DataFrame()
                
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df.set_index('timestamp', inplace=True)
                
                # Calculate EMA
                df['value'] = df['value'].ewm(span=period).mean()
                
                return df.dropna()
        except Exception as e:
            logger.error(f"Error calculating EMA: {e}")
            return pd.DataFrame()

    # =============================================================================
    # COMPREHENSIVE ONE-STEP EXECUTION METHOD
    # =============================================================================
    
    def update_all_features_and_visualize(self, 
                                         incremental: bool = True,
                                         visualization_window: str = "30d",
                                         force_refresh: bool = False) -> Dict[str, Any]:
        """
        Complete one-step update and visualization with comprehensive logging
        
        This method performs:
        1. Incremental data download from external sources
        2. Data preprocessing and validation
        3. Feature engineering with all registered features
        4. Database persistence with conflict resolution
        5. Visualization generation from database
        6. Comprehensive logging with before/after counts
        
        Args:
            incremental: Whether to use incremental processing (default: True)
            visualization_window: Time window for visualization ("30d", "90d", "1y", "all")
            force_refresh: Force refresh all data regardless of checkpoints
            
        Returns:
            Dict with comprehensive results including counts, file paths, and status
        """
        
        if not hasattr(self, 'db_manager') or self.db_manager is None:
            self.logger.error("Database manager not available. Cannot proceed with pipeline.")
            return {
                'success': False, 
                'error': 'Database manager not initialized'
            }
        
        # Initialize result structure
        results = {
            'success': False,
            'execution_id': None,
            'start_time': datetime.now(),
            'end_time': None,
            'duration_seconds': 0.0,
            'raw_data': {'before': 0, 'after': 0, 'change': 0},
            'processed_data': {'before': 0, 'after': 0, 'change': 0},
            'feature_data': {'before': 0, 'after': 0, 'change': 0},
            'stages_completed': [],
            'stages_failed': [],
            'visualizations': [],
            'data_quality': {},
            'performance_metrics': {},
            'errors': []
        }
        
        # Set execution ID
        if hasattr(self, 'state_manager') and self.state_manager:
            results['execution_id'] = self.state_manager.checkpoint_manager.execution_id
        
        with self.profiler.profile_operation('complete_pipeline', log_threshold_seconds=1.0):
            try:
                self.logger.info(
                    "🚀 Starting complete feature engineering and visualization pipeline",
                    incremental=incremental,
                    visualization_window=visualization_window,
                    force_refresh=force_refresh,
                    execution_id=results['execution_id']
                )
                
                # Stage 1: Get initial database counts
                with self._stage_context('initial_count') as stage:
                    # Aggregate raw data across actual raw tables
                    results['raw_data']['before'] = (
                        self._count_database_records('btc_price_data') +
                        self._count_database_records('btc_liquidations')
                    )
                    results['processed_data']['before'] = self._count_database_records('btc_processed_data')
                    results['feature_data']['before'] = self._count_all_feature_records()
                    
                    self.logger.info(
                        "📊 Initial database state",
                        raw_records=results['raw_data']['before'],
                        processed_records=results['processed_data']['before'],
                        feature_records=results['feature_data']['before']
                    )
                    
                    stage.records_processed = results['raw_data']['before']
                    results['stages_completed'].append('initial_count')
                
                # Stage 2: Download raw data
                with self._stage_context('data_download') as stage:
                    self.logger.info("📥 Starting data download...")
                    
                    download_start = time.time()
                    download_results = self.data_downloader.download_and_store_btc_data(
                        full_refresh=not incremental or force_refresh
                    )
                    
                    # Download PLIE-specific 10-minute price data if PLIE feature is registered
                    if 'plie_calculation' in self.advanced_registry.list_features():
                        try:
                            self.logger.info("📥 Downloading PLIE 10-minute price data...")
                            # For full refresh, download from earliest available date; otherwise incremental
                            plie_start_time = None
                            if (not incremental) or force_refresh:
                                # Try to use earliest time from price data; fallback to 2019-01-01
                                try:
                                    min_q = "SELECT MIN(time) as min_time FROM btc_price_data"
                                    min_df = self.db_manager.read_data(min_q)
                                    if not min_df.empty and min_df['min_time'].iloc[0] is not None:
                                        plie_start_time = pd.to_datetime(min_df['min_time'].iloc[0]).to_pydatetime()
                                    else:
                                        plie_start_time = datetime(2019, 1, 1)
                                except Exception:
                                    plie_start_time = datetime(2019, 1, 1)
                            plie_download_results = self.data_downloader.download_10min_price_data(
                                start_time=plie_start_time,
                                end_time=datetime.now()
                            )
                            # Combine PLIE data with liquidation features
                            plie_combined_results = self.data_downloader.combine_10min_liquidation_data()
                            
                            # Add PLIE results to download results
                            download_results['plie_10min_price'] = plie_download_results.get('records_stored', 0)
                            download_results['plie_combined_liquidation'] = plie_combined_results.get('records_stored', 0)
                            
                            self.logger.info("✅ PLIE data download completed", 
                                           price_records=plie_download_results.get('records_stored', 0),
                                           combined_records=plie_combined_results.get('records_stored', 0))
                        except Exception as e:
                            self.logger.warning(f"PLIE data download failed: {e}")
                    
                    download_duration = time.time() - download_start
                    
                    # Log download results
                    total_downloaded = sum(download_results.values())
                    self.pipeline_logger.log_data_operation(
                        operation='download',
                        table='raw_data',
                        records_before=results['raw_data']['before'],
                        records_after=results['raw_data']['before'] + total_downloaded,
                        duration=download_duration,
                        source='glassnode',
                        download_details=download_results
                    )
                    
                    stage.records_processed = total_downloaded
                    results['stages_completed'].append('data_download')
                
                # Stage 3: Data preprocessing
                with self._stage_context('data_preprocessing') as stage:
                    self.logger.info("⚙️ Starting data preprocessing...")
                    
                    preprocessing_start = time.time()
                    preprocessing_results = self.data_preprocessor.run_preprocessing()
                    preprocessing_duration = time.time() - preprocessing_start
                    
                    processed_count = preprocessing_results.get('processed_records', 0)
                    
                    self.pipeline_logger.log_data_operation(
                        operation='preprocessing',
                        table='btc_processed_data',
                        records_before=results['processed_data']['before'],
                        records_after=results['processed_data']['before'] + processed_count,
                        duration=preprocessing_duration
                    )
                    
                    stage.records_processed = processed_count
                    results['stages_completed'].append('data_preprocessing')
                
                # Stage 4: Feature engineering with validation
                with self._stage_context('feature_engineering') as stage:
                    self.logger.info("🔬 Starting feature engineering...")
                    
                    # Use the advanced features pipeline if available
                    if hasattr(self, 'feature_pipeline') and self.feature_pipeline:
                        feature_start = time.time()
                        # Use enhanced pipeline if available
                        if hasattr(self.feature_pipeline, 'run_feature_engineering_enhanced'):
                            enhanced_results = self.feature_pipeline.run_feature_engineering_enhanced(
                                incremental=incremental,
                                force_refresh=force_refresh
                            )
                            feature_results = enhanced_results.get('stage_results', {})
                        else:
                            feature_results = self.feature_pipeline.run_feature_engineering()
                        feature_duration = time.time() - feature_start
                        
                        total_features_processed = sum(feature_results.values())
                        
                        # Log each feature type
                        for feature_type, count in feature_results.items():
                            self.pipeline_logger.log_data_operation(
                                operation='feature_calculation',
                                table=f'btc_features_{feature_type}',
                                records_before=0,  # Would need to track individually
                                records_after=count,
                                duration=feature_duration / len(feature_results)
                            )
                    else:
                        # Fallback to legacy method
                        feature_results = self.run_full_feature_engineering()
                        total_features_processed = feature_results.get('data_points', 0)
                    
                    stage.records_processed = total_features_processed
                    results['stages_completed'].append('feature_engineering')

                # Stage 4b: Transfer volume update (API-based, handled separately)
                with self._stage_context('transfer_volume_update') as stage:
                    try:
                        # Only attempt if feature pipeline is available and configured with API key
                        if getattr(self, 'feature_pipeline', None) and getattr(self.feature_pipeline, 'transfer_volume_feature', None):
                            self.logger.info("🌊 Updating transfer volume features...")

                            # For incremental mode, resume from latest timestamp; for full, respect configured START_DATE
                            start_date_str = None
                            if incremental and not force_refresh:
                                try:
                                    latest_tv = self.db_manager.get_latest_timestamp('btc_transfer_volume_raw')
                                    if latest_tv:
                                        start_date_str = latest_tv.strftime('%Y-%m-%d')
                                except Exception:
                                    start_date_str = None

                            if start_date_str is None:
                                # Fallback to config START_DATE or a safe default
                                try:
                                    start_date_str = self.config.get('glassnode', 'START_DATE', fallback='2020-01-01')
                                except Exception:
                                    start_date_str = '2020-01-01'

                            tv_start = time.time()
                            tv_results = self.feature_pipeline.run_transfer_volume_pipeline(start_date=start_date_str)
                            tv_duration = time.time() - tv_start

                            # Estimate records processed from results
                            tv_records = int(tv_results.get('raw_records', 0)) + int(tv_results.get('feature_records', 0)) if isinstance(tv_results, dict) else 0

                            self.pipeline_logger.log_data_operation(
                                operation='transfer_volume_update',
                                table='btc_transfer_volume_features_causal',
                                records_before=0,
                                records_after=tv_records,
                                duration=tv_duration,
                                source='glassnode'
                            )

                            stage.records_processed = tv_records
                            results['stages_completed'].append('transfer_volume_update')
                        else:
                            self.logger.info("Transfer volume feature not configured; skipping")
                            results['stages_completed'].append('transfer_volume_update_skipped')
                    except Exception as e:
                        self.error_logger.log_error_with_context(
                            exception=e,
                            operation='transfer_volume_update',
                            state={'incremental': incremental, 'force_refresh': force_refresh}
                        )
                        results['errors'].append(f"Transfer volume update failed: {str(e)}")

                # Stage 4c: Absorption Ratio from PLIE
                with self._stage_context('absorption_ratio') as stage:
                    try:
                        if getattr(self, 'feature_pipeline', None):
                            self.logger.info("🌊 Calculating PLIE Absorption Ratio (10-min)...")
                            abs_start = time.time()
                            abs_results = self.feature_pipeline.run_absorption_ratio()
                            abs_duration = time.time() - abs_start
                            self.pipeline_logger.log_data_operation(
                                operation='absorption_ratio',
                                table='btc_abs',
                                records_before=0,
                                records_after=abs_results.get('records_processed', 0),
                                duration=abs_duration
                            )
                            stage.records_processed = abs_results.get('records_processed', 0)
                            results['stages_completed'].append('absorption_ratio')
                        else:
                            results['stages_completed'].append('absorption_ratio_skipped')
                    except Exception as e:
                        self.error_logger.log_error_with_context(
                            exception=e,
                            operation='absorption_ratio',
                            state={}
                        )
                        results['errors'].append(f"Absorption ratio failed: {str(e)}")

                # Stage 5: Data quality validation
                with self._stage_context('data_validation') as stage:
                    if self.validator:
                        self.logger.info("🔍 Starting data quality validation...")
                        
                        # Validate recent processed data
                        recent_data = self.data_reader.get_processed_data(
                            start_time=datetime.now() - timedelta(hours=24)
                        )
                        
                        if not recent_data.empty:
                            validation_passed, validation_results = validate_dataframe(
                                recent_data, 'btc_processed_data'
                            )
                            results['data_quality'] = validation_results
                            
                            if not validation_passed:
                                self.logger.warning(
                                    "⚠️ Data quality issues detected",
                                    validation_summary=validation_results
                                )
                    
                    results['stages_completed'].append('data_validation')
                
                # Stage 6: Get final database counts
                with self._stage_context('final_count') as stage:
                    # Aggregate raw data across actual raw tables
                    results['raw_data']['after'] = (
                        self._count_database_records('btc_price_data') +
                        self._count_database_records('btc_liquidations')
                    )
                    results['processed_data']['after'] = self._count_database_records('btc_processed_data')
                    results['feature_data']['after'] = self._count_all_feature_records()
                    
                    # Calculate changes
                    results['raw_data']['change'] = results['raw_data']['after'] - results['raw_data']['before']
                    results['processed_data']['change'] = results['processed_data']['after'] - results['processed_data']['before']
                    results['feature_data']['change'] = results['feature_data']['after'] - results['feature_data']['before']
                    
                    stage.records_processed = results['feature_data']['after']
                    results['stages_completed'].append('final_count')
                
                # Stage 7: Generate visualizations from database
                with self._stage_context('visualization_generation') as stage:
                    self.logger.info(f"🎨 Generating visualizations (window: {visualization_window})...")
                    
                    try:
                        # Import and initialize visualization agent
                        from .visualization import VisualizationAgent
                        
                        viz_agent = VisualizationAgent(
                            output_dir="src/feature_engineering/visualization/output"
                        )
                        
                        # Get data from database for visualization
                        viz_data = self._get_data_for_visualization(visualization_window)
                        
                        if not viz_data.empty:
                            # Generate unified dashboard
                            dashboard_path = viz_agent.create_unified_dashboard(
                                data=viz_data,
                                output_filename=f"dashboard_{visualization_window}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
                            )
                            results['visualizations'].append(dashboard_path)
                            
                            self.logger.info(
                                "✅ Dashboard generated",
                                path=dashboard_path,
                                data_points=len(viz_data)
                            )
                        else:
                            self.logger.warning("No data available for visualization")
                            
                    except ImportError as e:
                        self.logger.warning(f"Visualization not available: {e}")
                    except Exception as e:
                        self.error_logger.log_error_with_context(
                            exception=e,
                            operation='visualization_generation',
                            state={'visualization_window': visualization_window}
                        )
                        results['errors'].append(f"Visualization failed: {str(e)}")
                    
                    results['stages_completed'].append('visualization_generation')
                
                # Calculate final metrics
                results['end_time'] = datetime.now()
                results['duration_seconds'] = (results['end_time'] - results['start_time']).total_seconds()
                results['success'] = True
                
                # Get performance metrics
                if hasattr(self.profiler, 'get_performance_summary'):
                    results['performance_metrics'] = self.profiler.get_performance_summary()
                
                # Log comprehensive completion summary
                self._log_completion_summary(results)
                
                return results
                
            except Exception as e:
                results['end_time'] = datetime.now()
                results['duration_seconds'] = (results['end_time'] - results['start_time']).total_seconds()
                results['success'] = False
                results['error'] = str(e)
                
                # Log error with full context
                self.error_logger.log_error_with_context(
                    exception=e,
                    operation='complete_pipeline',
                    state={'results': results}
                )
                
                self.logger.error(
                    "❌ Complete pipeline failed",
                    error=str(e),
                    duration_seconds=results['duration_seconds'],
                    stages_completed=len(results['stages_completed'])
                )
                
                return results
    
    def _stage_context(self, stage_name: str):
        """Context manager for pipeline stages"""
        if hasattr(self, 'state_manager') and self.state_manager:
            return self.state_manager.stage_context(stage_name)
        else:
            # Fallback context manager that provides the attributes used in pipeline
            class _DummyStage:
                def __init__(self, name: str):
                    self.stage_name = name
                    self.records_processed = 0
                    self.metadata = {}
                def __enter__(self):
                    return self
                def __exit__(self, exc_type, exc, tb):
                    # Do not suppress exceptions
                    return False
            return _DummyStage(stage_name)
    
    def _count_database_records(self, table_name: str) -> int:
        """Count total records in a database table"""
        try:
            query = f"SELECT COUNT(*) as count FROM {table_name}"
            result = self.db_manager.read_data(query)
            return result.iloc[0]['count'] if not result.empty else 0
        except Exception as e:
            self.logger.warning(f"Could not count records in {table_name}: {e}")
            return 0
    
    def _count_all_feature_records(self) -> int:
        """Count records across all feature tables"""
        feature_tables = [
            'btc_features_rpn', 'btc_features_bin', 'btc_features_dominance', 
            'btc_features_signals', 'btc_features_advanced', 'btc_plie',
            # Include transfer volume causal features in feature totals
            'btc_transfer_volume_features_causal',
            # Include absorption ratio classifications
            'btc_abs'
        ]
        
        total = 0
        for table in feature_tables:
            count = self._count_database_records(table)
            total += count
        
        return total
    
    def _get_data_for_visualization(self, time_window: str) -> pd.DataFrame:
        """Get data from database for visualization"""
        try:
            # Calculate time range based on window
            end_time = datetime.now()
            if time_window == "30d":
                start_time = end_time - timedelta(days=30)
            elif time_window == "90d":
                start_time = end_time - timedelta(days=90)
            elif time_window == "1y":
                start_time = end_time - timedelta(days=365)
            else:  # "all"
                start_time = None
            
            # Get all features from database
            return self.data_reader.get_all_features(start_time=start_time)
            
        except Exception as e:
            self.logger.error(f"Error getting visualization data: {e}")
            return pd.DataFrame()
    
    def _log_completion_summary(self, results: Dict):
        """Log comprehensive completion summary"""
        
        self.logger.info(
            "🎉 Pipeline completed successfully!",
            duration_minutes=results['duration_seconds'] / 60,
            total_stages=len(results['stages_completed']),
            raw_data_change=results['raw_data']['change'],
            processed_data_change=results['processed_data']['change'],
            feature_data_change=results['feature_data']['change'],
            visualizations_created=len(results['visualizations'])
        )
        
        # Detailed breakdown
        self.logger.info("📊 Database changes summary:")
        self.logger.info(f"  📥 Raw Data: {results['raw_data']['before']:,} → {results['raw_data']['after']:,} (+{results['raw_data']['change']:,})")
        self.logger.info(f"  ⚙️ Processed Data: {results['processed_data']['before']:,} → {results['processed_data']['after']:,} (+{results['processed_data']['change']:,})")
        self.logger.info(f"  🔬 Feature Data: {results['feature_data']['before']:,} → {results['feature_data']['after']:,} (+{results['feature_data']['change']:,})")
        
        if results['visualizations']:
            self.logger.info("🎨 Generated visualizations:")
            for viz_path in results['visualizations']:
                self.logger.info(f"  📈 {viz_path}")
        
        # Performance metrics
        if results.get('performance_metrics'):
            self.logger.info("⚡ Performance summary:")
            for operation, metrics in results['performance_metrics'].items():
                self.logger.info(f"  {operation}: avg {metrics.get('mean_seconds', 0):.2f}s, max {metrics.get('max_seconds', 0):.2f}s")


# Compatibility alias for backward compatibility
FeatureEngineEngine = EnhancedFeatureEngine


def run_feature_engineering():
    """Main entry point for feature engineering"""
    engine = EnhancedFeatureEngine()
    result = engine.run_full_feature_engineering()
    return result


if __name__ == "__main__":
    result = run_feature_engineering()
    print(f"Feature engineering result: {result}")
