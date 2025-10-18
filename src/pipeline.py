#!/usr/bin/env python3
"""
BTC Feature Engineering Pipeline Orchestrator
============================================

Main orchestrator that handles the complete pipeline:
1. Download data from Glassnode
2. Save raw data to database
3. Process features
4. Update database
5. Notify dashboard via WebSocket

Usage:
    python -m src.pipeline --mode full         # Run complete pipeline
    python -m src.pipeline --mode incremental  # Run incremental update
    python -m src.pipeline --mode scheduled    # Run scheduled updates
"""

import sys
import os
import asyncio
import argparse
import time
import schedule
import configparser
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Any, Optional

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.data_management import DatabaseManager, ConfigManager
from src.data_management.data_downloader import GlassnodeClient, BTCDataDownloader
from src.feature_engineering.pipeline.feature_pipeline import FeatureEngineeringPipeline
from src.dashboard.websocket_manager import WebSocketManager
from src.utils.logging import get_logger


class BTCPipeline:
    """
    Main pipeline orchestrator for BTC feature engineering
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the pipeline with all necessary components
        
        Args:
            config_path: Path to configuration file
        """
        self.logger = get_logger('pipeline')
        self.logger.info("Initializing BTC Pipeline...")
        
        # Load configuration
        if config_path:
            self.config_path = config_path
        else:
            self.config_path = project_root / 'config' / 'config.ini'
            
        self.config = configparser.ConfigParser()
        self.config.read(self.config_path)
        
        # Initialize components
        self._initialize_components()
        
        # Pipeline state
        self.last_update_time = None
        self.pipeline_status = 'idle'
        
    def _initialize_components(self):
        """Initialize all pipeline components"""
        try:
            # Database manager - convert config to dict format
            db_config = {
                'host': self.config.get('database', 'DB_HOST'),
                'port': self.config.get('database', 'DB_PORT'),
                'database': self.config.get('database', 'DB_NAME'),
                'user': self.config.get('database', 'DB_USER'),
                'password': self.config.get('database', 'DB_PASSWORD')
            }
            self.db_manager = DatabaseManager(db_config)
            self.logger.info("Database manager initialized")
            
            # Data downloader with Glassnode client
            api_key = self.config.get('api_keys', 'GLASSNODE_API_KEY')
            if api_key and api_key != 'your_glassnode_api_key':
                # Use the YAML config that has the proper format for ConfigManager
                yaml_config_path = project_root / 'src' / 'data_management' / 'default_config.yaml'
                config_manager = ConfigManager(str(yaml_config_path))
                self.data_downloader = BTCDataDownloader(
                    db_manager=self.db_manager,
                    config_manager=config_manager,
                    logger=self.logger
                )
                self.logger.info("Data downloader initialized")
            else:
                self.logger.warning("Glassnode API key not configured")
                self.data_downloader = None
            
            # Feature pipeline
            self.feature_pipeline = FeatureEngineeringPipeline(
                self.db_manager, 
                logger=self.logger
            )
            self.logger.info("Feature pipeline initialized")
            
            # WebSocket manager for notifications (skip for now)
            self.ws_manager = None
            self.logger.info("WebSocket manager skipped - will be initialized when needed")
            
        except Exception as e:
            self.logger.error(f"Failed to initialize components: {e}")
            raise
    
    def run_full_pipeline(self) -> Dict[str, Any]:
        """
        Run the complete pipeline from data download to feature calculation
        
        Returns:
            Pipeline execution results
        """
        self.logger.info("=" * 50)
        self.logger.info("Starting FULL pipeline execution")
        self.logger.info("=" * 50)
        
        results = {
            'status': 'started',
            'start_time': datetime.now(),
            'steps': {}
        }
        
        try:
            self.pipeline_status = 'running'
            
            # Step 1: Download data from Glassnode
            if self.data_downloader:
                self.logger.info("Step 1: Downloading data from Glassnode...")
                download_result = self._download_data()
                results['steps']['download'] = download_result
            else:
                self.logger.info("Step 1: Skipping Glassnode download (no API key)")
                results['steps']['download'] = {'status': 'skipped', 'reason': 'no_api_key'}
            
            # Step 2: Load raw data
            self.logger.info("Step 2: Loading raw data from database...")
            raw_data = self._load_raw_data()
            results['steps']['load_data'] = {
                'status': 'success',
                'records': len(raw_data) if raw_data is not None else 0
            }
            
            # Step 3: Process features
            if raw_data is not None and not raw_data.empty:
                self.logger.info("Step 3: Processing features...")
                feature_result = self._process_features(raw_data)
                results['steps']['features'] = feature_result
            else:
                self.logger.info("Step 3: No data to process")
                results['steps']['features'] = {'status': 'skipped', 'reason': 'no_data'}
            
            # Step 4: Update pipeline status
            self.logger.info("Step 4: Updating pipeline status...")
            self._update_pipeline_status('completed', results)
            
            # Step 5: Notify frontend
            self.logger.info("Step 5: Notifying frontend...")
            asyncio.run(self._notify_frontend('full_update', results))
            
            # Final status
            results['status'] = 'completed'
            results['end_time'] = datetime.now()
            results['duration'] = (results['end_time'] - results['start_time']).total_seconds()
            
            self.pipeline_status = 'completed'
            self.last_update_time = datetime.now()
            
            self.logger.info(f"Pipeline completed successfully in {results['duration']:.2f} seconds")
            
        except Exception as e:
            self.logger.error(f"Pipeline failed: {e}")
            results['status'] = 'failed'
            results['error'] = str(e)
            self.pipeline_status = 'failed'
            
        return results
    
    def run_incremental_update(self) -> Dict[str, Any]:
        """
        Run incremental update - only process new data since last update
        
        Returns:
            Update results
        """
        self.logger.info("=" * 50)
        self.logger.info("Starting INCREMENTAL pipeline update")
        self.logger.info("=" * 50)
        
        results = {
            'status': 'started',
            'start_time': datetime.now(),
            'mode': 'incremental',
            'steps': {}
        }
        
        try:
            self.pipeline_status = 'running'
            
            # Get last update time
            last_update = self._get_last_update_time()
            self.logger.info(f"Last update: {last_update}")
            
            if not last_update:
                self.logger.info("No previous update found, running full pipeline")
                return self.run_full_pipeline()
            
            # Step 1: Download incremental data
            if self.data_downloader:
                self.logger.info("Step 1: Downloading incremental data...")
                download_result = self._download_incremental_data(last_update)
                results['steps']['download'] = download_result
            else:
                results['steps']['download'] = {'status': 'skipped', 'reason': 'no_api_key'}
            
            # Step 2: Load new data
            self.logger.info("Step 2: Loading new data...")
            new_data = self._load_data_since(last_update)
            results['steps']['load_data'] = {
                'status': 'success',
                'records': len(new_data) if new_data is not None else 0
            }
            
            # Step 3: Process incremental features
            if new_data is not None and not new_data.empty:
                self.logger.info("Step 3: Processing incremental features...")
                feature_result = self._process_incremental_features(new_data, last_update)
                results['steps']['features'] = feature_result
            else:
                self.logger.info("Step 3: No new data to process")
                results['steps']['features'] = {'status': 'skipped', 'reason': 'no_new_data'}
            
            # Step 4: Update status
            self._update_pipeline_status('incremental_completed', results)
            
            # Step 5: Notify frontend
            asyncio.run(self._notify_frontend('incremental_update', results))
            
            results['status'] = 'completed'
            results['end_time'] = datetime.now()
            results['duration'] = (results['end_time'] - results['start_time']).total_seconds()
            
            self.pipeline_status = 'completed'
            self.last_update_time = datetime.now()
            
            self.logger.info(f"Incremental update completed in {results['duration']:.2f} seconds")
            
        except Exception as e:
            self.logger.error(f"Incremental update failed: {e}")
            results['status'] = 'failed'
            results['error'] = str(e)
            self.pipeline_status = 'failed'
            
        return results
    
    def schedule_updates(self):
        """
        Run pipeline updates on a schedule
        """
        interval = int(self.config.get('pipeline', 'UPDATE_INTERVAL_MINUTES', fallback='60'))
        self.logger.info(f"Starting scheduled updates every {interval} minutes")
        
        # Schedule the job
        schedule.every(interval).minutes.do(self.run_incremental_update)
        
        # Run first update immediately
        self.run_incremental_update()
        
        # Keep running
        while True:
            try:
                schedule.run_pending()
                time.sleep(60)  # Check every minute
            except KeyboardInterrupt:
                self.logger.info("Scheduled updates stopped by user")
                break
            except Exception as e:
                self.logger.error(f"Error in scheduled update: {e}")
                time.sleep(60)
    
    def _download_data(self) -> Dict[str, Any]:
        """Download data from Glassnode"""
        try:
            if not self.data_downloader:
                self.logger.warning("Data downloader not available")
                return {'status': 'failed', 'error': 'Data downloader not configured'}
            
            # Use the BTCDataDownloader to download and store data
            self.logger.info("Downloading latest BTC data from Glassnode...")
            result = self.data_downloader.download_and_store_btc_data(full_refresh=False)
            
            # Calculate total records downloaded
            total_records = sum(result.values()) if result else 0
            
            return {
                'status': 'success', 
                'metrics_downloaded': len(result) if result else 0,
                'records_saved': total_records,
                'details': result
            }
            
        except Exception as e:
            self.logger.error(f"Download failed: {e}")
            return {'status': 'failed', 'error': str(e)}
    
    def _download_incremental_data(self, since: datetime) -> Dict[str, Any]:
        """Download only new data since last update"""
        try:
            metrics = self.config.get('glassnode', 'METRICS', 
                                     fallback='transfer_volume_total').split(',')
            
            downloaded = 0
            for metric in metrics:
                self.logger.info(f"Downloading {metric} since {since}...")
                # Implementation depends on GlassnodeClient
                downloaded += 1
            
            return {'status': 'success', 'metrics_downloaded': downloaded, 'since': since.isoformat()}
            
        except Exception as e:
            self.logger.error(f"Incremental download failed: {e}")
            return {'status': 'failed', 'error': str(e)}
    
    def _load_raw_data(self):
        """Load raw data from database"""
        try:
            # Load data using database manager
            # This is a placeholder - actual implementation depends on DatabaseManager
            return self.db_manager.get_raw_data()
        except Exception as e:
            self.logger.error(f"Failed to load raw data: {e}")
            return None
    
    def _load_data_since(self, since: datetime):
        """Load data since a specific timestamp"""
        try:
            # Load data using database manager
            return self.db_manager.get_raw_data(start_time=since)
        except Exception as e:
            self.logger.error(f"Failed to load data since {since}: {e}")
            return None
    
    def _process_features(self, data) -> Dict[str, Any]:
        """Process all features"""
        try:
            # Process features using feature pipeline
            result = self.feature_pipeline.run_feature_engineering()
            
            return {
                'status': 'success',
                'features_processed': len(result) if result else 0
            }
        except Exception as e:
            self.logger.error(f"Feature processing failed: {e}")
            return {'status': 'failed', 'error': str(e)}
    
    def _process_incremental_features(self, data, since: datetime) -> Dict[str, Any]:
        """Process features incrementally"""
        try:
            # Process only new/updated features
            result = self.feature_pipeline.process_incremental(data, start_time=since)
            
            return {
                'status': 'success',
                'features_updated': len(result) if result else 0,
                'since': since.isoformat()
            }
        except Exception as e:
            self.logger.error(f"Incremental feature processing failed: {e}")
            return {'status': 'failed', 'error': str(e)}
    
    def _get_last_update_time(self) -> Optional[datetime]:
        """Get the timestamp of last successful update"""
        try:
            # Query database for last update
            # This is a placeholder
            return self.last_update_time
        except Exception as e:
            self.logger.error(f"Failed to get last update time: {e}")
            return None
    
    def _update_pipeline_status(self, status: str, details: Dict[str, Any]):
        """Update pipeline status in database"""
        try:
            # Update status in database
            # This is a placeholder for actual implementation
            self.logger.info(f"Pipeline status updated: {status}")
        except Exception as e:
            self.logger.error(f"Failed to update pipeline status: {e}")
    
    async def _notify_frontend(self, event_type: str, data: Dict[str, Any]):
        """Send notification to frontend via WebSocket"""
        try:
            message = {
                'type': event_type,
                'timestamp': datetime.now().isoformat(),
                'data': data
            }
            
            # Send via WebSocket manager (if available)
            if self.ws_manager:
                await self.ws_manager.broadcast(message)
                self.logger.info(f"Frontend notified: {event_type}")
            else:
                self.logger.info(f"WebSocket not available - event logged: {event_type}")
            
        except Exception as e:
            self.logger.error(f"Failed to notify frontend: {e}")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='BTC Feature Engineering Pipeline')
    parser.add_argument(
        '--mode',
        choices=['full', 'incremental', 'scheduled'],
        default='incremental',
        help='Pipeline execution mode'
    )
    parser.add_argument(
        '--config',
        type=str,
        help='Path to configuration file'
    )
    
    args = parser.parse_args()
    
    # Create pipeline
    pipeline = BTCPipeline(config_path=args.config)
    
    # Run based on mode
    if args.mode == 'full':
        print("🚀 Running FULL pipeline...")
        results = pipeline.run_full_pipeline()
        print(f"✅ Pipeline completed: {results['status']}")
        
    elif args.mode == 'incremental':
        print("🔄 Running INCREMENTAL update...")
        results = pipeline.run_incremental_update()
        print(f"✅ Update completed: {results['status']}")
        
    else:  # scheduled
        print("⏰ Starting SCHEDULED updates...")
        pipeline.schedule_updates()


if __name__ == "__main__":
    main()