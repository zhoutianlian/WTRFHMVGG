"""
Feature Engineering Pipeline

This module provides the main pipeline orchestrator that uses the modular
advanced features system to process data in the correct execution order.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Dict, Any, List
import logging
import sys
import os
import time

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Import from data_management
from src.data_management.database_manager import DatabaseManager

# Import enhanced logging and utilities if available
try:
    from ..utils import (
        get_logger, DataPipelineLogger, PerformanceProfiler, 
        ErrorContextLogger, PipelineStateManager, 
        DataQualityValidator, validate_dataframe
    )
    ENHANCED_UTILS_AVAILABLE = True
except ImportError:
    ENHANCED_UTILS_AVAILABLE = False
    
    # Fallback implementations
    def get_logger(name):
        return logging.getLogger(name)
        
    class DataPipelineLogger:
        def __init__(self, *args): pass
        def log_data_operation(self, *args, **kwargs): pass
        
    class PerformanceProfiler:
        def __init__(self, *args): pass
        def profile_operation(self, *args, **kwargs):
            from contextlib import nullcontext
            return nullcontext()
    
    def validate_dataframe(*args, **kwargs): 
        return True, {}

from .registry import get_registry
from ..features.transfer_volume_features import TransferVolumeFeature


class FeatureEngineeringPipeline:
    """
    Main feature engineering pipeline using modular advanced features system
    
    This orchestrates the execution of all features in the proper order,
    from existing features (RPN, binning, dominance, signals) to advanced features.
    """
    
    def __init__(self, db_manager: DatabaseManager, logger: Optional[logging.Logger] = None, config_manager=None):
        self.db = db_manager
        self.config_manager = config_manager
        
        # Initialize enhanced logging
        if ENHANCED_UTILS_AVAILABLE:
            self.logger = get_logger('feature_pipeline')
            self.pipeline_logger = DataPipelineLogger(self.logger)
            self.profiler = PerformanceProfiler(self.logger)
            self.error_logger = ErrorContextLogger(self.logger)
            self.validator = DataQualityValidator(self.logger)
        else:
            self.logger = logger or logging.getLogger(__name__)
            self.pipeline_logger = DataPipelineLogger()
            self.profiler = PerformanceProfiler()
            self.error_logger = None
            self.validator = None
        
        # Initialize state management if available
        try:
            if ENHANCED_UTILS_AVAILABLE:
                self.state_manager = PipelineStateManager(db_manager, 'feature_pipeline', self.logger)
            else:
                self.state_manager = None
        except:
            self.state_manager = None
        
        self.registry = get_registry()
        
        # Initialize transfer volume feature if config available
        self.transfer_volume_feature = None
        if config_manager:
            try:
                glassnode_config = config_manager.get_glassnode_config()
                api_key = glassnode_config.get('api_key')
                if api_key:
                    self.transfer_volume_feature = TransferVolumeFeature(
                        api_key=api_key,
                        base_url=glassnode_config.get('base_url', 'https://api.glassnode.com/v1')
                    )
                    self.logger.info("Initialized transfer volume feature processor")
            except Exception as e:
                self.logger.warning(f"Could not initialize transfer volume feature: {e}")
        
        # Log available features
        available_features = self.registry.list_features()
        self.logger.info(f"Initialized feature pipeline with {len(available_features)} features")

    def _create_absorption_tables(self):
        """Create absorption ratio table if it doesn't exist"""
        sql = """
        CREATE TABLE IF NOT EXISTS btc_abs (
            id SERIAL PRIMARY KEY,
            time TIMESTAMP NOT NULL UNIQUE,
            abs_type VARCHAR(20) NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
        """
        try:
            with self.db.get_cursor() as cursor:
                cursor.execute(sql)
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_btc_abs_time ON btc_abs(time)")
            self.logger.info("Absorption table ensured: btc_abs")
        except Exception as e:
            self.logger.error(f"Error creating btc_abs table: {e}")
            raise

    def run_absorption_ratio(self) -> Dict[str, int]:
        """Compute AbsorptionRatio feature from btc_plie joined with 10-min price"""
        results = {'records_processed': 0}
        try:
            self._create_absorption_tables()

            # Join PLIE with 10-min price to get required inputs
            query = """
                SELECT p.time, p.plie_diff_kalman, liq.price
                FROM btc_plie p
                LEFT JOIN btc_10min_liquidation liq ON p.time = liq.time
                ORDER BY p.time
            """
            df = self.db.read_data(query)
            if df.empty:
                self.logger.warning("No PLIE/10min price data available for absorption ratio")
                return results

            from ..features.absorption_ratio import AbsorptionRatioFeature
            feat = AbsorptionRatioFeature()
            out = feat.calculate(df)
            if out.empty:
                return results

            # Persist
            self.db.insert_dataframe(out, 'btc_abs', conflict_resolution='update')
            results['records_processed'] = len(out)
            self.logger.info(f"Stored {len(out)} absorption rows in btc_abs")
            return results
        except Exception as e:
            self.logger.error(f"Absorption ratio computation failed: {e}")
            return results
    
    def run_feature_engineering(self, start_time: Optional[datetime] = None,
                              end_time: Optional[datetime] = None,
                              batch_size: int = 10000) -> Dict[str, int]:
        """
        Run complete feature engineering pipeline using modular system
        
        Args:
            start_time: Start of processing window
            end_time: End of processing window
            batch_size: Number of records to process at once
            
        Returns:
            Dictionary with counts of records processed per feature type
        """
        results = {}
        run_id = self.db.start_feature_run()
        
        try:
            # Determine processing window
            start_time, end_time = self._determine_processing_window(start_time, end_time)
            
            # Get processed data
            df = self.db.get_data_range('btc_processed_data', start_time, end_time)
            
            if df.empty:
                self.logger.warning("No processed data to engineer features from")
                return results
            
            self.logger.info(f"Engineering features for {len(df)} records from {df['time'].min()} to {df['time'].max()}")
            
            # Process in batches for memory efficiency
            total_records = 0
            for i in range(0, len(df), batch_size):
                batch_df = df.iloc[i:i+batch_size].copy()
                batch_num = i//batch_size + 1
                
                self.logger.info(f"Processing batch {batch_num} with {len(batch_df)} records")
                
                # Use modular pipeline
                batch_results = self._process_batch_with_modular_features(batch_df)
                
                # Aggregate results
                for feature_type, count in batch_results.items():
                    results[feature_type] = results.get(feature_type, 0) + count
                
                total_records += len(batch_df)
                self.logger.info(f"Completed batch {batch_num}")
            
            # Update run status
            self.db.end_feature_run(run_id, total_records, 'success')
            
            # Vacuum tables for performance
            self._vacuum_feature_tables()
            
            self.logger.info(f"Feature engineering complete: {results}")
            return results
            
        except Exception as e:
            self.logger.error(f"Error in feature engineering: {e}")
            self.db.end_feature_run(run_id, 0, 'failed', str(e))
            raise
    
    def _determine_processing_window(self, start_time: Optional[datetime], 
                                   end_time: Optional[datetime]) -> tuple:
        """Determine the processing time window"""
        
        if start_time is None:
            # Check what's already been processed
            latest_rpn = self.db.get_latest_timestamp('btc_features_rpn')
            if latest_rpn:
                start_time = latest_rpn - timedelta(days=7)  # Reprocess last week for continuity
            else:
                # No features yet, start from earliest processed data
                earliest_processed = self.db.read_data("SELECT MIN(time) as min_time FROM btc_processed_data")
                if not earliest_processed.empty and earliest_processed['min_time'].iloc[0]:
                    start_time = earliest_processed['min_time'].iloc[0]
                else:
                    raise ValueError("No processed data available for feature engineering")
        
        return start_time, end_time
    
    def _process_batch_with_modular_features(self, df: pd.DataFrame) -> Dict[str, int]:
        """
        Process a batch using the modular features system
        
        This executes all features in the correct order (existing features first, then advanced)
        """
        results = {}
        
        # Get all available features
        available_features = self.registry.list_features()
        
        # Get optimal execution order (existing features first, then advanced)
        execution_order = self.registry.get_execution_order(available_features)
        
        # Validate dependencies
        missing_deps = self.registry.validate_feature_dependencies(
            available_features, df.columns.tolist()
        )
        
        if missing_deps:
            self.logger.warning(f"Some features have missing dependencies: {missing_deps}")
            # Filter out features with missing dependencies
            valid_features = [f for f in execution_order if f not in missing_deps]
        else:
            valid_features = execution_order
        
        self.logger.debug(f"Processing {len(valid_features)} features in order: {valid_features}")
        
        # Process features in optimal order
        current_df = df.copy()
        
        # Group features by category for database storage
        feature_categories = {
            'rpn': [],
            'bin': [], 
            'dominance': [],
            'signals': [],
            'advanced': [],
            'plie': []
        }
        
        # Execute all features in order
        for feature_name in valid_features:
            feature = self.registry.get_feature(feature_name)
            if feature is None:
                continue
            
            try:
                self.logger.debug(f"Processing feature: {feature_name}")
                
                # Apply feature calculation
                current_df = feature.calculate(current_df)
                
                # Categorize by feature type for storage
                if any(keyword in feature_name for keyword in ['cwt', 'kalman', 'ema', 'rpn', 'correlation']):
                    feature_categories['rpn'].append(feature_name)
                elif any(keyword in feature_name for keyword in ['kmeans', 'bin']):
                    feature_categories['bin'].append(feature_name)
                elif any(keyword in feature_name for keyword in ['dominance', 'regime']):
                    feature_categories['dominance'].append(feature_name)
                elif any(keyword in feature_name for keyword in ['beta', 'ceiling', 'reversal', 'signal']):
                    feature_categories['signals'].append(feature_name)
                elif any(keyword in feature_name for keyword in ['plie']):
                    feature_categories['plie'].append(feature_name)
                else:
                    feature_categories['advanced'].append(feature_name)
                
            except Exception as e:
                self.logger.error(f"Error processing feature {feature_name}: {e}")
                continue
        
        # Store results by category
        results.update(self._store_features_by_category(current_df, feature_categories))
        
        return results
    
    def _store_features_by_category(self, df: pd.DataFrame, 
                                   feature_categories: Dict[str, List[str]]) -> Dict[str, int]:
        """Store features in appropriate database tables by category"""
        
        results = {}
        
        # RPN Features
        if feature_categories['rpn']:
            rpn_cols = ['time', 'price', 'risk_priority_number']
            rpn_feature_cols = [
                'lld_cwt_kf', 'fll_cwt_kf', 'fsl_cwt_kf', 'diff_ls_cwt_kf',
                'lld_cwt_kf_smooth', 'diff_ls_smooth', 'corr_case', 
                'delta_fll', 'delta_fsl', 'is_rpn_extreme'
            ]
            
            # Add available RPN feature columns
            for col in rpn_feature_cols:
                if col in df.columns:
                    rpn_cols.append(col)
            
            if len(rpn_cols) > 3:  # More than just time, price, risk_priority_number
                rpn_df = df[rpn_cols].copy()
                rpn_df = rpn_df.fillna(0)  # Fill NaN values
                
                self.db.insert_dataframe(rpn_df, 'btc_features_rpn', conflict_resolution='update')
                results['rpn'] = len(rpn_df)
                self.logger.debug(f"Stored {len(rpn_df)} RPN feature records")
        
        # Bin Features
        if feature_categories['bin'] and 'bin_index' in df.columns:
            bin_cols = ['time', 'bin_index', 'bin_momentum', 'bin_turn', 'bin_mm_direction']
            bin_cols = [col for col in bin_cols if col in df.columns]
            
            if len(bin_cols) > 1:
                bin_df = df[bin_cols].copy()
                bin_df = bin_df.fillna(0)
                
                self.db.insert_dataframe(bin_df, 'btc_features_bin', conflict_resolution='update')
                results['bin'] = len(bin_df)
                self.logger.debug(f"Stored {len(bin_df)} binning feature records")
        
        # Dominance Features
        if feature_categories['dominance'] and 'dominance' in df.columns:
            dom_cols = [
                'time', 'dominance', 'dominance_last', 'dominance_duration',
                'dominance_duration_total', 'dominance_time', 'dominance_class',
                'is_keep', 'is_strengthen'
            ]
            dom_cols = [col for col in dom_cols if col in df.columns]
            
            if len(dom_cols) > 1:
                dom_df = df[dom_cols].copy()
                dom_df = dom_df.fillna(0)
                
                # Fill categorical columns
                if 'dominance_class' in dom_df.columns:
                    dom_df['dominance_class'] = dom_df['dominance_class'].fillna('Congestion')
                
                self.db.insert_dataframe(dom_df, 'btc_features_dominance', conflict_resolution='update')
                results['dominance'] = len(dom_df)
                self.logger.debug(f"Stored {len(dom_df)} dominance feature records")
        
        # Signal Features
        if feature_categories['signals'] and 'signal_class' in df.columns:
            signal_cols = [
                'time', 'hit_ceiling_bottom', 'reverse_ceiling_bottom',
                'signal_l1', 'signal_l2', 'signal_l3', 'signal_class'
            ]
            signal_cols = [col for col in signal_cols if col in df.columns]
            
            if len(signal_cols) > 1:
                signal_df = df[signal_cols].copy()
                signal_df = signal_df.fillna(0)
                
                # Fill categorical columns
                if 'signal_class' in signal_df.columns:
                    signal_df['signal_class'] = signal_df['signal_class'].fillna('Neutral')
                
                self.db.insert_dataframe(signal_df, 'btc_features_signals', conflict_resolution='update')
                results['signals'] = len(signal_df)
                self.logger.debug(f"Stored {len(signal_df)} signal feature records")
        
        # Advanced Features
        if feature_categories['advanced']:
            # Get all advanced feature columns
            advanced_cols = ['time']
            for col in df.columns:
                if col not in ['time'] and any(keyword in col.lower() for keyword in [
                    'kama', 'spike', 'roc', 'velocity', 'acceleration', 'rsi', 'stoch', 
                    'macd', 'kalman_slope', 'skewness', 'kurtosis', 'jarque_bera', 
                    'vol_adaptive', 'vol_garch', 'cv', 'fat_tails', 'non_normal'
                ]):
                    advanced_cols.append(col)
            
            if len(advanced_cols) > 1:
                adv_df = df[advanced_cols].copy()
                adv_df = adv_df.fillna(0)
                
                self.db.insert_dataframe(adv_df, 'btc_features_advanced', conflict_resolution='update')
                results['advanced'] = len(adv_df)
                self.logger.debug(f"Stored {len(adv_df)} advanced feature records")
        
        # PLIE Features
        if feature_categories['plie']:
            plie_cols = ['time', 'PLIE_real', 'PLIE', 'PLIE_kalman', 'PLIE_real_kalman', 'PLIE_diff_kalman', 'plie_level']
            plie_cols = [col for col in plie_cols if col in df.columns]
            
            if len(plie_cols) > 1:
                plie_df = df[plie_cols].copy()
                plie_df = plie_df.fillna({
                    'PLIE_real': 0,
                    'PLIE': 0,
                    'PLIE_kalman': 0,
                    'PLIE_real_kalman': 0,
                    'PLIE_diff_kalman': 0,
                    'plie_level': 0
                })
                
                self.db.insert_dataframe(plie_df, 'btc_plie', conflict_resolution='update')
                results['plie'] = len(plie_df)
                self.logger.debug(f"Stored {len(plie_df)} PLIE feature records")
        
        return results
    
    def _get_feature_table_counts(self) -> Dict[str, int]:
        """Get current record counts for all feature tables"""
        feature_tables = [
            'btc_features_rpn', 'btc_features_bin', 'btc_features_dominance', 
            'btc_features_signals', 'btc_features_advanced', 'btc_plie',
            # Include transfer volume causal features in summary
            'btc_transfer_volume_features_causal',
            # Absorption ratio table
            'btc_abs'
        ]
        
        counts = {}
        for table in feature_tables:
            try:
                result = self.db.read_data(f"SELECT COUNT(*) as count FROM {table}")
                counts[table] = result['count'].iloc[0] if not result.empty else 0
            except Exception as e:
                self.logger.warning(f"Could not get count for {table}: {e}")
                counts[table] = 0
        
        return counts
    
    def _log_feature_changes(self, before_counts: Dict[str, int], after_counts: Dict[str, int]):
        """Log the changes in feature record counts"""
        self.pipeline_logger.log_data_operation(
            operation="feature_update",
            stage="feature_changes",
            records_before=sum(before_counts.values()),
            records_after=sum(after_counts.values())
        )
        
        for table in before_counts.keys():
            before = before_counts.get(table, 0)
            after = after_counts.get(table, 0)
            change = after - before
            
            if change != 0:
                self.logger.info(
                    f"📊 {table}: {before:,} → {after:,} ({change:+,})",
                    table=table,
                    before_count=before,
                    after_count=after,
                    change=change
                )
    
    def _determine_processing_window_enhanced(self, start_time: Optional[datetime], 
                                            end_time: Optional[datetime],
                                            incremental: bool = True) -> tuple:
        """Enhanced processing window determination with incremental support"""
        
        if start_time is None and incremental:
            # For incremental updates, start from latest processed time
            latest_timestamps = {}
            feature_tables = ['btc_features_rpn', 'btc_features_bin', 'btc_features_dominance', 
                             'btc_features_signals', 'btc_features_advanced', 'btc_plie']
            
            for table in feature_tables:
                try:
                    latest_timestamps[table] = self.db.get_latest_timestamp(table)
                except:
                    latest_timestamps[table] = None
            
            # Use the earliest latest timestamp to ensure consistency
            # Normalize timestamps to naive (strip timezone) to allow comparison
            valid_timestamps = []
            for ts in latest_timestamps.values():
                if ts is None:
                    continue
                try:
                    if hasattr(ts, 'tzinfo') and ts.tzinfo is not None:
                        valid_timestamps.append(ts.replace(tzinfo=None))
                    else:
                        valid_timestamps.append(ts)
                except Exception:
                    # Fallback: skip malformed timestamps
                    continue
            
            if valid_timestamps:
                start_time = min(valid_timestamps) - timedelta(hours=1)  # Small overlap for safety
                self.logger.info(
                    f"🔄 Incremental mode: processing from {start_time}",
                    mode="incremental",
                    latest_timestamps=latest_timestamps
                )
            else:
                # No existing features, process all available data
                earliest_processed = self.db.read_data("SELECT MIN(time) as min_time FROM btc_processed_data")
                if not earliest_processed.empty and earliest_processed['min_time'].iloc[0]:
                    start_time = earliest_processed['min_time'].iloc[0]
                    self.logger.info("🆕 First-time processing: starting from earliest data")
                else:
                    raise ValueError("No processed data available for feature engineering")
        elif start_time is None:
            # Non-incremental mode: use original logic
            return self._determine_processing_window(start_time, end_time)
        
        if end_time is None:
            end_time = datetime.now()
        
        return start_time, end_time
    
    def _process_batch_with_enhanced_features(self, df: pd.DataFrame, 
                                            stage_context=None) -> Dict[str, int]:
        """Enhanced batch processing with validation and comprehensive logging"""
        results = {}
        
        # Validate input data if validator available
        if self.validator and ENHANCED_UTILS_AVAILABLE:
            validation_results = self.validator.validate_pipeline_input(df, "feature_batch")
            for result in validation_results:
                if result.severity == "error":
                    raise ValueError(f"Data validation failed: {result.message}")
                elif result.severity == "warning":
                    self.logger.warning(f"Data validation warning: {result.message}")
        
        # Process with performance profiling
        with self.profiler.profile_operation("batch_feature_processing", batch_size=len(df)):
            # Use existing modular processing
            results = self._process_batch_with_modular_features(df)
        
        # Update stage context if available
        if stage_context:
            stage_context.records_processed += len(df)
            stage_context.metadata.update({
                'features_generated': sum(results.values()),
                'feature_categories': list(results.keys())
            })
        
        return results
    
    def _vacuum_feature_tables(self):
        """Vacuum feature tables for performance"""
        feature_tables = [
            'btc_features_rpn', 'btc_features_bin', 'btc_features_dominance', 
            'btc_features_signals', 'btc_features_advanced', 'btc_plie'
        ]
        
        for table in feature_tables:
            try:
                self.db.vacuum_analyze(table)
                self.logger.debug(f"Vacuumed table: {table}")
            except Exception as e:
                self.logger.warning(f"Failed to vacuum table {table}: {e}")
    
    def run_transfer_volume_pipeline(self, start_date: str = "2021-02-01", 
                                    end_date: Optional[str] = None) -> Dict[str, Any]:
        """
        Run transfer volume data download and feature engineering pipeline
        
        Args:
            start_date: Start date for data download
            end_date: End date for data download (defaults to today)
            
        Returns:
            Dictionary with download and processing results
        """
        if not self.transfer_volume_feature:
            raise ValueError("Transfer volume feature not initialized. Please provide config_manager with Glassnode API key.")
        
        results = {
            'raw_records': 0,
            'feature_records': 0,
            'status': 'failed'
        }
        
        try:
            self.logger.info(f"Starting transfer volume pipeline from {start_date} to {end_date or 'today'}")
            
            # Create transfer volume tables if not exist
            self._create_transfer_volume_tables()
            
            # Download transfer volume data
            self.logger.info("Downloading transfer volume data from Glassnode...")
            transfer_df = self.transfer_volume_feature.download_transfer_volume_data(start_date, end_date)
            results['raw_records'] = len(transfer_df)
            
            # Store raw data
            if not transfer_df.empty:
                raw_columns = ['time', 'transfers_volume_lth_loss', 'transfers_volume_lth_profit', 
                              'transfers_volume_sth_loss', 'transfers_volume_sth_profit']
                raw_data = transfer_df[[col for col in raw_columns if col in transfer_df.columns]].copy()
                self.db.insert_dataframe(raw_data, 'btc_transfer_volume_raw', conflict_resolution='update')
                self.logger.info(f"Stored {len(raw_data)} raw transfer volume records")
            
            # Apply CWT-Kalman filtering
            self.logger.info("Applying CWT-Kalman filtering to transfer volume data...")
            filtered_df = self.transfer_volume_feature.apply_cwt_kalman_filtering(transfer_df)
            
            # Calculate derived features
            self.logger.info("Calculating derived transfer volume features...")
            final_df = self.transfer_volume_feature.calculate_derived_features(filtered_df)
            results['feature_records'] = len(final_df)
            
            # Store processed features in causal table
            if not final_df.empty:
                feature_columns = [
                    'time',
                    'transfers_volume_lth_loss_cwt_kf',
                    'transfers_volume_lth_profit_cwt_kf',
                    'transfers_volume_sth_loss_cwt_kf',
                    'transfers_volume_sth_profit_cwt_kf',
                    'lth_sth_loss_ratio',
                    'lth_sth_profit_ratio',
                    'lth_profit_loss_ratio',
                    'sth_profit_loss_ratio',
                    'total_lth_transfers',
                    'total_sth_transfers',
                    'market_sentiment_score'
                ]
                feature_data = final_df[[col for col in feature_columns if col in final_df.columns]].copy()
                self.db.insert_dataframe(feature_data, 'btc_transfer_volume_features_causal', conflict_resolution='update')
                self.logger.info(f"Stored {len(feature_data)} transfer volume feature records")
            
            results['status'] = 'success'
            self.logger.info(f"Transfer volume pipeline completed: {results['raw_records']} raw, {results['feature_records']} features")
            
            return results
            
        except Exception as e:
            self.logger.error(f"Transfer volume pipeline failed: {e}")
            results['error'] = str(e)
            raise
    
    def run_incremental_feature_updates(self, feature_categories: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Run incremental updates for all feature categories
        
        Args:
            feature_categories: List of categories to update. If None, updates all categories.
            
        Returns:
            Dictionary with detailed processing results per category
        """
        if feature_categories is None:
            feature_categories = ['rpn', 'binning', 'dominance', 'signals', 'advanced', 'transfer_volume']
        
        results = {}
        
        for category in feature_categories:
            try:
                self.logger.info(f"🔄 Starting incremental update for {category} features")
                
                if category == 'transfer_volume':
                    # Handle transfer volume separately as it uses API
                    if self.transfer_volume_feature:
                        result = self.registry.run_incremental_updates(['transfer_volume'])
                        results[category] = result.get('transfer_volume', (0, 0))
                    else:
                        self.logger.warning(f"Transfer volume feature not available - skipping")
                        results[category] = (0, 0)
                else:
                    # Handle other categories through standard pipeline
                    category_results = self._run_incremental_category_update(category)
                    results[category] = category_results

                # After PLIE-related updates, compute absorption as well
                if category == 'plie':
                    try:
                        abs_res = self.run_absorption_ratio()
                        results['absorption'] = (abs_res.get('records_processed', 0),)
                    except Exception as e:
                        self.logger.warning(f"Absorption ratio update failed: {e}")
                    
            except Exception as e:
                self.logger.error(f"Incremental update failed for {category}: {e}")
                results[category] = (0, 0)
        
        self.logger.info(f"✅ Incremental updates completed: {results}")
        return results
    
    def _run_incremental_category_update(self, category: str) -> tuple:
        """Run incremental update for a specific feature category"""
        
        # Map categories to their feature names
        category_features = {
            'rpn': ['cwt_detrending', 'kalman_filtering', 'ema_smoothing', 'rpn_extreme', 'correlation_analysis', 'rpn_calculation'],
            'binning': ['kmeans_binning', 'bin_momentum', 'bin_analysis'],
            'dominance': ['dominance_calculation', 'dominance_status', 'dominance_classification', 'market_regime'],
            'signals': ['beta_calculation', 'ceiling_bottom', 'reversal_signal', 'signal_generation', 'signal_analysis'],
            'advanced': ['adaptive_volatility', 'kama_fll', 'kama_fsl', 'kama_price', 'spike_ratio_fll', 'spike_ratio_fsl', 
                        'spike_ratio_price', 'roc_dynamics_fll', 'roc_dynamics_price', 'momentum_indicators', 
                        'macd_price', 'kalman_slope', 'statistical_moments', 'garch_volatility'],
            'plie': ['plie_calculation']
        }
        
        # Map categories to their database tables
        category_tables = {
            'rpn': 'btc_features_rpn',
            'binning': 'btc_features_bin', 
            'dominance': 'btc_features_dominance',
            'signals': 'btc_features_signals',
            'advanced': 'btc_features_advanced',
            'plie': 'btc_plie'
        }
        
        if category not in category_features:
            self.logger.warning(f"Unknown category: {category}")
            return (0, 0)
        
        table_name = category_tables[category]
        features = category_features[category]
        
        # Get latest timestamp from this category's table
        try:
            latest_timestamp = self.db.get_latest_timestamp(table_name)
        except:
            latest_timestamp = None
        
        # Determine processing window
        if latest_timestamp:
            start_time = latest_timestamp - timedelta(hours=1)  # Small overlap for safety
        else:
            # First time processing - get earliest data
            earliest_processed = self.db.read_data("SELECT MIN(time) as min_time FROM btc_processed_data")
            if not earliest_processed.empty and earliest_processed['min_time'].iloc[0]:
                start_time = earliest_processed['min_time'].iloc[0]
            else:
                raise ValueError("No processed data available")
        
        end_time = datetime.now()
        
        # Get data for processing
        df = self.db.get_data_range('btc_processed_data', start_time, end_time)
        
        if df.empty:
            self.logger.info(f"No new data for {category} features")
            return (0, 0)
        
        self.logger.info(f"Processing {len(df)} records for {category} features")
        
        # Process features in dependency order
        execution_order = self.registry.get_execution_order(features)
        current_df = df.copy()
        
        for feature_name in execution_order:
            feature = self.registry.get_feature(feature_name)
            if feature is None:
                continue
                
            try:
                current_df = feature.calculate(current_df)
            except Exception as e:
                self.logger.error(f"Error processing feature {feature_name}: {e}")
                continue
        
        # Store results in appropriate table
        records_processed = self._store_category_features(current_df, category, table_name)
        
        return (len(df), records_processed)
    
    def _store_category_features(self, df: pd.DataFrame, category: str, table_name: str) -> int:
        """Store features for a specific category"""
        
        category_columns = {
            'rpn': ['time', 'price', 'risk_priority_number', 'lld_cwt_kf', 'fll_cwt_kf', 'fsl_cwt_kf', 
                   'diff_ls_cwt_kf', 'lld_cwt_kf_smooth', 'diff_ls_smooth', 'corr_case', 
                   'delta_fll', 'delta_fsl', 'is_rpn_extreme'],
            'binning': ['time', 'bin_index', 'bin_momentum', 'bin_turn', 'bin_mm_direction'],
            'dominance': ['time', 'dominance', 'dominance_last', 'dominance_duration',
                         'dominance_duration_total', 'dominance_time', 'dominance_class',
                         'is_keep', 'is_strengthen'],
            'signals': ['time', 'hit_ceiling_bottom', 'reverse_ceiling_bottom',
                       'signal_l1', 'signal_l2', 'signal_l3', 'signal_class'],
            'advanced': ['time'] + [col for col in df.columns if col not in ['time'] and any(keyword in col.lower() for keyword in [
                'kama', 'spike', 'roc', 'velocity', 'acceleration', 'rsi', 'stoch', 
                'macd', 'kalman_slope', 'skewness', 'kurtosis', 'jarque_bera', 
                'vol_adaptive', 'vol_garch', 'cv', 'fat_tails', 'non_normal'])],
            'plie': ['time', 'PLIE_real', 'PLIE', 'PLIE_kalman', 'PLIE_real_kalman', 'PLIE_diff_kalman', 'plie_level']
        }
        
        required_cols = category_columns.get(category, ['time'])
        available_cols = [col for col in required_cols if col in df.columns]
        
        if len(available_cols) <= 1:  # Only 'time' column
            self.logger.warning(f"No {category} features to store")
            return 0
        
        category_df = df[available_cols].copy()
        category_df = category_df.fillna(0)
        
        # Fill categorical columns with defaults
        if 'dominance_class' in category_df.columns:
            category_df['dominance_class'] = category_df['dominance_class'].fillna('Congestion')
        if 'signal_class' in category_df.columns:
            category_df['signal_class'] = category_df['signal_class'].fillna('Neutral')
        
        self.db.insert_dataframe(category_df, table_name, conflict_resolution='update')
        self.logger.info(f"Stored {len(category_df)} {category} feature records")
        
        return len(category_df)

    def run_feature_engineering_enhanced(self, start_time: Optional[datetime] = None,
                                       end_time: Optional[datetime] = None,
                                       batch_size: int = 10000,
                                       incremental: bool = True,
                                       force_refresh: bool = False) -> Dict[str, Any]:
        """
        Enhanced feature engineering pipeline with comprehensive logging, validation, and state management
        
        Args:
            start_time: Start of processing window
            end_time: End of processing window
            batch_size: Number of records to process at once
            incremental: Whether to use incremental processing
            force_refresh: Force refresh even if data exists
            
        Returns:
            Dictionary with detailed processing results and statistics
        """
        
        results = {
            'status': 'started',
            'stage_results': {},
            'total_records_processed': 0,
            'features_generated': 0,
            'processing_time_seconds': 0.0,
            'before_counts': {},
            'after_counts': {},
            'changes': {}
        }
        
        start_processing = time.time()
        
        # Use state management if available
        if self.state_manager and ENHANCED_UTILS_AVAILABLE:
            try:
                with self.state_manager.stage_context('feature_engineering_enhanced',
                                                     incremental=incremental,
                                                     batch_size=batch_size,
                                                     force_refresh=force_refresh) as stage:
                    
                    # Stage 1: Get initial counts
                    results['before_counts'] = self._get_feature_table_counts()
                    self.logger.info("📊 Initial feature counts", counts=results['before_counts'])
                    
                    # Stage 2: Determine processing window
                    start_time, end_time = self._determine_processing_window_enhanced(
                        start_time, end_time, incremental)
                    
                    # Stage 3: Process data
                    batch_results = self._execute_enhanced_processing(
                        start_time, end_time, batch_size, stage)
                    results['stage_results'] = batch_results
                    results['total_records_processed'] = sum(batch_results.get('batch_counts', []))
                    results['features_generated'] = batch_results.get('total_features', 0)
                    
                    # Stage 4: Final counts and comparison
                    results['after_counts'] = self._get_feature_table_counts()
                    
                    # Log changes
                    self._log_feature_changes(results['before_counts'], results['after_counts'])
                    
                    # Calculate changes
                    for table in results['before_counts'].keys():
                        before = results['before_counts'].get(table, 0)
                        after = results['after_counts'].get(table, 0)
                        results['changes'][table] = after - before
                    
                    results['status'] = 'completed'
                    
            except Exception as e:
                results['status'] = 'failed'
                results['error'] = str(e)
                self.logger.error(f"Enhanced feature engineering failed: {e}")
                raise
        else:
            # Fallback to standard processing
            self.logger.info("Using standard feature engineering (enhanced utils not available)")
            try:
                results['before_counts'] = self._get_feature_table_counts()
                standard_results = self.run_feature_engineering(start_time, end_time, batch_size)
                results['after_counts'] = self._get_feature_table_counts()
                results['stage_results'] = standard_results
                results['total_records_processed'] = sum(standard_results.values())
                results['status'] = 'completed'
                
                # Calculate changes
                for table in results['before_counts'].keys():
                    before = results['before_counts'].get(table, 0)
                    after = results['after_counts'].get(table, 0)
                    results['changes'][table] = after - before
                    
            except Exception as e:
                results['status'] = 'failed'
                results['error'] = str(e)
                raise
        
        # Final processing time
        results['processing_time_seconds'] = time.time() - start_processing
        
        # Log final summary
        self.logger.info(
            f"✅ Enhanced feature engineering completed",
            status=results['status'],
            total_records=results['total_records_processed'],
            processing_time_seconds=results['processing_time_seconds'],
            total_feature_changes=sum(results['changes'].values())
        )
        
        return results
    
    def _execute_enhanced_processing(self, start_time: datetime, end_time: datetime,
                                   batch_size: int, stage_context=None) -> Dict[str, Any]:
        """Execute the core enhanced processing logic"""
        
        batch_results = {
            'batch_counts': [],
            'batch_features': [],
            'total_features': 0,
            'processing_errors': []
        }
        
        # Get processed data
        df = self.db.get_data_range('btc_processed_data', start_time, end_time)
        
        if df.empty:
            self.logger.warning("No processed data to engineer features from")
            return batch_results
        
        self.logger.info(
            f"🔄 Processing {len(df)} records from {df['time'].min()} to {df['time'].max()}",
            total_records=len(df),
            time_range=(df['time'].min(), df['time'].max())
        )
        
        # Process in batches
        run_id = self.db.start_feature_run()
        total_records = 0
        
        try:
            for i in range(0, len(df), batch_size):
                batch_df = df.iloc[i:i+batch_size].copy()
                batch_num = i//batch_size + 1
                
                self.logger.debug(f"Processing batch {batch_num} with {len(batch_df)} records")
                
                try:
                    # Enhanced batch processing
                    batch_feature_results = self._process_batch_with_enhanced_features(
                        batch_df, stage_context)
                    
                    batch_results['batch_counts'].append(len(batch_df))
                    batch_results['batch_features'].append(sum(batch_feature_results.values()))
                    batch_results['total_features'] += sum(batch_feature_results.values())
                    
                    total_records += len(batch_df)
                    
                    self.logger.debug(
                        f"✅ Completed batch {batch_num}",
                        batch_records=len(batch_df),
                        batch_features=sum(batch_feature_results.values())
                    )
                    
                except Exception as e:
                    error_info = f"Batch {batch_num} failed: {str(e)}"
                    batch_results['processing_errors'].append(error_info)
                    self.logger.error(error_info)
                    continue
            
            # Update run status
            self.db.end_feature_run(run_id, total_records, 'success')
            
            # Vacuum tables for performance
            self._vacuum_feature_tables()
            
        except Exception as e:
            self.db.end_feature_run(run_id, total_records, 'failed', str(e))
            raise
        
        return batch_results
    
    def _create_transfer_volume_tables(self):
        """Create transfer volume tables if they don't exist"""
        
        # Raw transfer volume data table
        raw_table_sql = """
        CREATE TABLE IF NOT EXISTS btc_transfer_volume_raw (
            id SERIAL PRIMARY KEY,
            time TIMESTAMP NOT NULL,
            transfers_volume_lth_loss NUMERIC,
            transfers_volume_lth_profit NUMERIC,
            transfers_volume_sth_loss NUMERIC,
            transfers_volume_sth_profit NUMERIC,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(time)
        )
        """
        
        # Causal features table (for production use)
        causal_table_sql = """
        CREATE TABLE IF NOT EXISTS btc_transfer_volume_features_causal (
            id SERIAL PRIMARY KEY,
            time TIMESTAMP NOT NULL,
            transfers_volume_lth_loss_cwt_kf NUMERIC,
            transfers_volume_lth_profit_cwt_kf NUMERIC,
            transfers_volume_sth_loss_cwt_kf NUMERIC,
            transfers_volume_sth_profit_cwt_kf NUMERIC,
            lth_sth_loss_ratio NUMERIC,
            lth_sth_profit_ratio NUMERIC,
            lth_profit_loss_ratio NUMERIC,
            sth_profit_loss_ratio NUMERIC,
            total_lth_transfers NUMERIC,
            total_sth_transfers NUMERIC,
            market_sentiment_score NUMERIC,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(time)
        )
        """
        
        try:
            # Execute SQL to create tables using cursor
            with self.db.get_cursor() as cursor:
                cursor.execute(raw_table_sql)
                cursor.execute(causal_table_sql)
                
                # Create indexes for better query performance
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_transfer_raw_time ON btc_transfer_volume_raw(time)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_transfer_causal_time ON btc_transfer_volume_features_causal(time)")
            
            self.logger.info("Transfer volume tables created successfully")
        except Exception as e:
            self.logger.error(f"Error creating transfer volume tables: {e}")
            raise
    
    def _create_plie_tables(self):
        """Create PLIE-related tables if they don't exist"""
        
        # 10-minute price data table
        price_table_sql = """
        CREATE TABLE IF NOT EXISTS btc_price_10min (
            id SERIAL PRIMARY KEY,
            time TIMESTAMP NOT NULL,
            price NUMERIC NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(time)
        )
        """
        
        # Combined liquidation + price data table (10-minute price + hourly liquidation)
        combined_table_sql = """
        CREATE TABLE IF NOT EXISTS btc_10min_liquidation (
            id SERIAL PRIMARY KEY,
            time TIMESTAMP NOT NULL,
            price NUMERIC NOT NULL,
            fll_cwt_kf NUMERIC,
            fsl_cwt_kf NUMERIC,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(time)
        )
        """
        
        # PLIE features table
        plie_table_sql = """
        CREATE TABLE IF NOT EXISTS btc_plie (
            id SERIAL PRIMARY KEY,
            time TIMESTAMP NOT NULL,
            P_eff_L NUMERIC,
            P_eff_S NUMERIC,
            NetP_eff NUMERIC,
            TotalP_eff NUMERIC,
            NetP_eff_Bin VARCHAR(20),
            TotalP_eff_Bin VARCHAR(10),
            CompositeState VARCHAR(30),
            Future_Return NUMERIC,
            PLIE NUMERIC,
            PLIE_kalman NUMERIC,
            plie_level INTEGER,
            PLIE_real_kalman NUMERIC,
            PLIE_diff_kalman NUMERIC,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(time)
        )
        """
        
        try:
            # Execute SQL to create tables using cursor
            with self.db.get_cursor() as cursor:
                cursor.execute(price_table_sql)
                cursor.execute(combined_table_sql)
                cursor.execute(plie_table_sql)
                
                # Create indexes for better query performance
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_btc_price_10min_time ON btc_price_10min(time DESC)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_10min_liquidation_time ON btc_10min_liquidation(time DESC)")
                # Ensure required columns exist on legacy btc_plie tables
                cursor.execute("ALTER TABLE IF EXISTS btc_plie ADD COLUMN IF NOT EXISTS CompositeState VARCHAR(30)")
                cursor.execute("ALTER TABLE IF EXISTS btc_plie ADD COLUMN IF NOT EXISTS P_eff_L NUMERIC")
                cursor.execute("ALTER TABLE IF EXISTS btc_plie ADD COLUMN IF NOT EXISTS P_eff_S NUMERIC")
                cursor.execute("ALTER TABLE IF EXISTS btc_plie ADD COLUMN IF NOT EXISTS NetP_eff NUMERIC")
                cursor.execute("ALTER TABLE IF EXISTS btc_plie ADD COLUMN IF NOT EXISTS TotalP_eff NUMERIC")
                cursor.execute("ALTER TABLE IF EXISTS btc_plie ADD COLUMN IF NOT EXISTS NetP_eff_Bin VARCHAR(20)")
                cursor.execute("ALTER TABLE IF EXISTS btc_plie ADD COLUMN IF NOT EXISTS TotalP_eff_Bin VARCHAR(10)")
                cursor.execute("ALTER TABLE IF EXISTS btc_plie ADD COLUMN IF NOT EXISTS Future_Return NUMERIC")
                # Indexes
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_btc_plie_time ON btc_plie(time DESC)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_btc_plie_level ON btc_plie(plie_level)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_btc_plie_state ON btc_plie(CompositeState)")
            
            self.logger.info("PLIE tables created successfully")
        except Exception as e:
            self.logger.error(f"Error creating PLIE tables: {e}")
            raise
    
    def run_plie_pipeline(self, start_date: str = "2021-02-01", 
                         end_date: Optional[str] = None,
                         download_10min_price: bool = True) -> Dict[str, Any]:
        """
        Run complete PLIE pipeline including data download, combination, and feature calculation
        
        Args:
            start_date: Start date for processing
            end_date: End date for processing (defaults to current date)
            download_10min_price: Whether to download 10-minute price data
            
        Returns:
            Dictionary with processing results
        """
        results = {
            'price_records': 0,
            'combined_records': 0,
            'plie_records': 0,
            'status': 'failed'
        }
        
        try:
            self.logger.info(f"Starting PLIE pipeline from {start_date} to {end_date or 'current date'}")
            
            # Create PLIE tables if needed
            self._create_plie_tables()
            
            # Step 1: Download 10-minute price data if requested
            if download_10min_price and self.config_manager:
                try:
                    from ..features.plie_price_downloader import PLIEPriceDownloader
                    
                    glassnode_config = self.config_manager.get_glassnode_config()
                    api_key = glassnode_config.get('api_key')
                    
                    if api_key:
                        self.logger.info("Downloading 10-minute price data...")
                        price_downloader = PLIEPriceDownloader(api_key, self.db, self.logger)
                        price_result = price_downloader.run_incremental_update()
                        results['price_records'] = price_result.get('records_added', 0)
                        self.logger.info(f"Downloaded {results['price_records']} price records")
                    else:
                        self.logger.warning("No Glassnode API key available - skipping price download")
                        
                except Exception as e:
                    self.logger.warning(f"Could not download 10-minute price data: {e}")
            
            # Step 2: Combine liquidation and price data
            from ..features.plie_features import PLIEDataCombiner
            
            start_time = datetime.strptime(start_date, '%Y-%m-%d') if start_date else None
            end_time = datetime.strptime(end_date, '%Y-%m-%d') if end_date else None
            
            combiner = PLIEDataCombiner(self.db, self.logger)
            combined_df = combiner.combine_data(start_time, end_time)
            
            if not combined_df.empty:
                results['combined_records'] = combiner.store_combined_data(combined_df)
                self.logger.info(f"Combined {results['combined_records']} records")
            
            # Step 3: Calculate PLIE features
            if not combined_df.empty:
                from ..features.plie_features import PLIEFeature
                
                self.logger.info("Calculating PLIE features...")
                plie_feature = PLIEFeature()
                
                # Process in batches for memory efficiency
                batch_size = 10000
                total_plie_records = 0
                
                for i in range(0, len(combined_df), batch_size):
                    batch_df = combined_df.iloc[i:i+batch_size].copy()
                    self.logger.info(f"Processing PLIE batch {i//batch_size + 1}")
                    
                    # Calculate PLIE features
                    plie_df = plie_feature.calculate(batch_df)
                    
                    # Select columns for storage
                    plie_columns = [
                        'time', 'P_eff_L', 'P_eff_S', 'NetP_eff', 'TotalP_eff',
                        'NetP_eff_Bin', 'TotalP_eff_Bin', 'CompositeState',
                        'Future_Return', 'PLIE', 'PLIE_kalman', 'PLIE_real', 'plie_level'
                    ]
                    
                    # Add optional columns if they exist
                    if 'PLIE_real_kalman' in plie_df.columns:
                        plie_columns.append('PLIE_real_kalman')
                    if 'PLIE_diff_kalman' in plie_df.columns:
                        plie_columns.append('PLIE_diff_kalman')
                    
                    # Filter available columns
                    available_cols = [col for col in plie_columns if col in plie_df.columns]
                    plie_store = plie_df[available_cols].copy()
                    
                    # Handle NaN values
                    plie_store = plie_store.fillna({
                        'NetP_eff_Bin': 'Unknown',
                        'TotalP_eff_Bin': 'Unknown',
                        'CompositeState': 'Unknown_Unknown',
                        'plie_level': 0
                    })
                    
                    # Store batch
                    self.db.insert_dataframe(plie_store, 'btc_plie', conflict_resolution='update')
                    total_plie_records += len(plie_store)
                
                results['plie_records'] = total_plie_records
                self.logger.info(f"Stored {total_plie_records} PLIE feature records")
            
            results['status'] = 'success'
            self.logger.info(f"PLIE pipeline completed: {results}")
            
            return results
            
        except Exception as e:
            self.logger.error(f"PLIE pipeline failed: {e}")
            results['error'] = str(e)
            raise


# Create the FeatureEngineer alias for backward compatibility
FeatureEngineer = FeatureEngineeringPipeline


# Convenience function for command-line usage
def run_feature_engineering(db_config: Optional[dict] = None,
                           start_time: Optional[datetime] = None,
                           end_time: Optional[datetime] = None):
    """Run feature engineering pipeline"""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger(__name__)
    
    try:
        from src.data_management.config_manager import ConfigManager
        
        # Initialize config if not provided
        if db_config is None:
            config_manager = ConfigManager()
            db_config = config_manager.get_database_config()
        else:
            config_manager = None
        
        db = DatabaseManager(db_config)
        pipeline = FeatureEngineeringPipeline(db, logger, config_manager)
        
        results = pipeline.run_feature_engineering(start_time, end_time)
        logger.info(f"Feature engineering complete: {results}")
        
        return results
        
    except Exception as e:
        logger.error(f"Feature engineering failed: {e}")
        raise


if __name__ == "__main__":
    run_feature_engineering()
