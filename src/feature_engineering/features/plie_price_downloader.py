"""
10-Minute Price Data Downloader for PLIE Feature

This module provides functionality to download Bitcoin price data at 10-minute intervals
from Glassnode API and store it in the btc_price_10min table.
"""

import pandas as pd
import logging
from datetime import datetime, timedelta
from typing import Optional, Dict, Any
from pathlib import Path
import sys

# Add parent directories to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.data_management.data_downloader import GlassnodeClient, get_n_days_ago
from src.data_management.database_manager import DatabaseManager


class PLIEPriceDownloader:
    """
    Downloads 10-minute Bitcoin price data for PLIE feature calculation
    """
    
    def __init__(self, api_key: str, db_manager: DatabaseManager, logger: Optional[logging.Logger] = None):
        """
        Initialize PLIE Price Downloader
        
        Args:
            api_key: Glassnode API key
            db_manager: Database manager instance
            logger: Logger instance
        """
        self.db = db_manager
        self.logger = logger or logging.getLogger(__name__)
        self.gs_client = GlassnodeClient(api_key, logger)
        
        # Configure client for BTC 10-minute price data
        self.gs_client.endpoint = 'metrics/market/price_usd_close'
        self.gs_client.set_parameter('a', 'BTC')
        self.gs_client.set_parameter('i', '10m')  # 10-minute intervals
        
        self.logger.info("PLIE Price Downloader initialized")
    
    def create_price_table(self):
        """Create btc_price_10min table if it doesn't exist"""
        
        create_table_sql = """
        CREATE TABLE IF NOT EXISTS btc_price_10min (
            id SERIAL PRIMARY KEY,
            time TIMESTAMP NOT NULL,
            price NUMERIC NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(time)
        )
        """
        
        index_sql = """
        CREATE INDEX IF NOT EXISTS idx_btc_price_10min_time ON btc_price_10min(time DESC)
        """
        
        try:
            with self.db.get_cursor() as cursor:
                cursor.execute(create_table_sql)
                cursor.execute(index_sql)
                
            self.logger.info("Successfully created/verified btc_price_10min table")
            
        except Exception as e:
            self.logger.error(f"Error creating btc_price_10min table: {e}")
            raise
    
    def download_price_data(self, start_date: Optional[str] = None, 
                           end_date: Optional[str] = None) -> pd.DataFrame:
        """
        Download 10-minute Bitcoin price data
        
        Args:
            start_date: Start date (YYYY-MM-DD format)
            end_date: End date (YYYY-MM-DD format), defaults to current date
            
        Returns:
            DataFrame with time and price columns
        """
        self.logger.info("Downloading 10-minute Bitcoin price data...")
        
        # Reset parameters
        self.gs_client.reset_parameters()
        self.gs_client.set_parameter('a', 'BTC')
        self.gs_client.set_parameter('i', '10m')
        
        # Set time parameters
        if end_date is None:
            self.gs_client.set_parameter('u', get_n_days_ago(0))  # Current time
        else:
            end_timestamp = int(datetime.strptime(end_date, '%Y-%m-%d').timestamp())
            self.gs_client.set_parameter('u', end_timestamp)
        
        if start_date is not None:
            start_timestamp = int(datetime.strptime(start_date, '%Y-%m-%d').timestamp())
            self.gs_client.set_parameter('s', start_timestamp)
        
        # Download data
        df = self.gs_client.get_dataframe()
        
        if df is None or df.empty:
            self.logger.error("Failed to download 10-minute price data")
            return pd.DataFrame()
        
        # Rename columns for consistency
        df = df.rename(columns={'value': 'price'})
        
        # Data validation
        self.logger.info(f"Downloaded {len(df)} 10-minute price records")
        self.logger.info(f"Time range: {df['time'].min()} to {df['time'].max()}")
        
        # Check for missing values
        missing_count = df['price'].isna().sum()
        if missing_count > 0:
            self.logger.warning(f"Found {missing_count} missing price values")
            df = df.dropna()
        
        return df
    
    def store_price_data(self, df: pd.DataFrame) -> int:
        """
        Store 10-minute price data in database
        
        Args:
            df: DataFrame with time and price columns
            
        Returns:
            Number of records stored
        """
        if df.empty:
            self.logger.warning("No price data to store")
            return 0
        
        try:
            # Ensure table exists
            self.create_price_table()
            
            # Store data with conflict resolution
            self.db.insert_dataframe(df, 'btc_price_10min', conflict_resolution='update')
            
            self.logger.info(f"Successfully stored {len(df)} price records")
            return len(df)
            
        except Exception as e:
            self.logger.error(f"Error storing price data: {e}")
            raise
    
    def get_latest_price_timestamp(self) -> Optional[datetime]:
        """Get the latest timestamp from btc_price_10min table"""
        
        try:
            query = "SELECT MAX(time) as latest_time FROM btc_price_10min"
            result = self.db.read_data(query)
            
            if not result.empty and result['latest_time'].iloc[0] is not None:
                return result['latest_time'].iloc[0]
            else:
                return None
                
        except Exception as e:
            self.logger.warning(f"Could not get latest price timestamp: {e}")
            return None
    
    def run_incremental_update(self) -> Dict[str, Any]:
        """
        Run incremental update to download only new price data
        
        Returns:
            Dictionary with update results
        """
        self.logger.info("Starting incremental 10-minute price update...")
        
        # Get latest timestamp
        latest_time = self.get_latest_price_timestamp()
        
        if latest_time is None:
            # First time download - get last 30 days
            start_date = (datetime.now() - timedelta(days=30)).strftime('%Y-%m-%d')
            self.logger.info("First time download: getting last 30 days of data")
        else:
            # Incremental update - start from latest time minus 1 hour for overlap
            start_time = latest_time - timedelta(hours=1)
            start_date = start_time.strftime('%Y-%m-%d')
            self.logger.info(f"Incremental update: starting from {start_date}")
        
        # Download new data
        df = self.download_price_data(start_date=start_date)
        
        if df.empty:
            return {'status': 'no_new_data', 'records_added': 0}
        
        # Filter out existing records if doing incremental update
        if latest_time is not None:
            df = df[df['time'] > latest_time]
            
            if df.empty:
                self.logger.info("No new records to add")
                return {'status': 'no_new_data', 'records_added': 0}
        
        # Store data
        records_added = self.store_price_data(df)
        
        result = {
            'status': 'success',
            'records_added': records_added,
            'time_range': {
                'start': df['time'].min().isoformat() if not df.empty else None,
                'end': df['time'].max().isoformat() if not df.empty else None
            }
        }
        
        self.logger.info(f"Incremental update complete: {records_added} records added")
        return result


def download_btc_price_10min(api_key: str, db_manager: DatabaseManager, 
                            start_date: str = "2021-01-01", 
                            logger: Optional[logging.Logger] = None) -> Dict[str, Any]:
    """
    Convenience function to download 10-minute Bitcoin price data
    
    Args:
        api_key: Glassnode API key
        db_manager: Database manager instance
        start_date: Start date for download (YYYY-MM-DD)
        logger: Logger instance
        
    Returns:
        Dictionary with download results
    """
    if logger is None:
        logger = logging.getLogger(__name__)
    
    downloader = PLIEPriceDownloader(api_key, db_manager, logger)
    
    # Create table if needed
    downloader.create_price_table()
    
    # Download data
    df = downloader.download_price_data(start_date=start_date)
    
    if df.empty:
        return {'status': 'failed', 'records': 0, 'error': 'No data downloaded'}
    
    # Store data
    records_stored = downloader.store_price_data(df)
    
    return {
        'status': 'success',
        'records': records_stored,
        'time_range': {
            'start': df['time'].min().isoformat(),
            'end': df['time'].max().isoformat()
        }
    }