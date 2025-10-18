"""
Resilient data fetching for the BTC quantitative trading system.
Fetches data from various sources including Glassnode, CoinGecko, and other APIs.
"""

import configparser
import logging
import requests
import json
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from pathlib import Path
from tenacity import retry, wait_exponential, stop_after_attempt
from sqlalchemy import text

from ..database.schema import get_engine, get_session

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataIngestionManager:
    """Manages data ingestion from multiple sources"""
    
    def __init__(self):
        self.config = self._load_config()
        self.engine = get_engine()
        self.session = get_session()
        
    def _load_config(self):
        """Load configuration from config.ini"""
        config = configparser.ConfigParser()
        config_path = Path(__file__).parent.parent.parent / 'config' / 'config.ini'
        config.read(config_path)
        return config
    
    @retry(wait=wait_exponential(multiplier=1, min=4, max=10), stop=stop_after_attempt(5))
    def fetch_glassnode_data(self, metric: str, since: Optional[str] = None) -> Optional[List[Dict]]:
        """
        Fetches data from Glassnode API with retry logic.
        
        Args:
            metric: Glassnode metric (e.g., 'addresses/active_count')
            since: ISO timestamp for data start (optional)
        
        Returns:
            List of data points or None if failed
        """
        api_key = self.config['api_keys']['GLASSNODE_API_KEY']
        
        if api_key == 'your_glassnode_api_key':
            logger.warning("Glassnode API key not configured, skipping fetch")
            return None
            
        url = f"https://api.glassnode.com/v1/metrics/{metric}"
        
        params = {
            'a': 'BTC',
            'api_key': api_key,
            'f': 'json'
        }
        
        if since:
            params['s'] = since
            
        try:
            logger.info(f"Fetching Glassnode data for metric: {metric}")
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            logger.info(f"Successfully fetched {len(data)} data points for {metric}")
            return data
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to fetch Glassnode data for {metric}: {e}")
            raise
    
    @retry(wait=wait_exponential(multiplier=1, min=2, max=10), stop=stop_after_attempt(3))
    def fetch_coingecko_data(self, days: int = 30) -> Optional[Dict]:
        """
        Fetches Bitcoin price data from CoinGecko API.
        
        Args:
            days: Number of days of historical data
            
        Returns:
            Price data dictionary or None if failed
        """
        url = "https://api.coingecko.com/api/v3/coins/bitcoin/market_chart"
        
        params = {
            'vs_currency': 'usd',
            'days': days,
            'interval': 'hourly'
        }
        
        try:
            logger.info(f"Fetching CoinGecko price data for {days} days")
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            logger.info(f"Successfully fetched CoinGecko price data")
            return data
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to fetch CoinGecko data: {e}")
            raise
    
    @retry(wait=wait_exponential(multiplier=1, min=2, max=10), stop=stop_after_attempt(3))
    def fetch_binance_data(self, symbol: str = "BTCUSDT", interval: str = "1h", limit: int = 100) -> Optional[List]:
        """
        Fetches Bitcoin data from Binance API.
        
        Args:
            symbol: Trading symbol
            interval: Data interval
            limit: Number of data points
            
        Returns:
            OHLCV data or None if failed
        """
        url = "https://api.binance.com/api/v3/klines"
        
        params = {
            'symbol': symbol,
            'interval': interval,
            'limit': limit
        }
        
        try:
            logger.info(f"Fetching Binance data for {symbol}")
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            
            data = response.json()
            logger.info(f"Successfully fetched {len(data)} candles from Binance")
            return data
            
        except requests.exceptions.RequestException as e:
            logger.error(f"Failed to fetch Binance data: {e}")
            raise
    
    def store_raw_data(self, source: str, metric: str, data: List[Dict]):
        """
        Store raw data in the database.
        
        Args:
            source: Data source name
            metric: Metric name
            data: List of data points
        """
        try:
            with self.engine.connect() as conn:
                for point in data:
                    timestamp = datetime.fromtimestamp(point['t']) if 't' in point else datetime.now()
                    value = point['v'] if 'v' in point else point.get('value', 0)
                    
                    # Handle different data formats
                    if isinstance(point, list) and len(point) >= 2:  # Binance format
                        timestamp = datetime.fromtimestamp(point[0] / 1000)
                        value = float(point[4])  # Close price
                    
                    conn.execute(text("""
                        INSERT INTO raw_data (timestamp, source, metric, value, metadata)
                        VALUES (:timestamp, :source, :metric, :value, :metadata)
                        ON CONFLICT (timestamp, source, metric) 
                        DO UPDATE SET 
                            value = EXCLUDED.value,
                            metadata = EXCLUDED.metadata
                    """), {
                        'timestamp': timestamp,
                        'source': source,
                        'metric': metric,
                        'value': value,
                        'metadata': json.dumps(point) if isinstance(point, dict) else None
                    })
                
                conn.commit()
                logger.info(f"Stored {len(data)} data points for {source}/{metric}")
                
        except Exception as e:
            logger.error(f"Failed to store data for {source}/{metric}: {e}")
            raise
    
    def run_ingestion(self):
        """Main ingestion function that orchestrates data fetching from all sources"""
        
        # Glassnode metrics to fetch
        glassnode_metrics = [
            'addresses/active_count',
            'transactions/count',
            'transactions/transfers_volume_sum',
            'blockchain/utxo_created_count',
            'blockchain/utxo_spent_count',
            'market/price_usd_close',
            'market/marketcap_usd',
            'mining/hash_rate_mean',
            'mining/difficulty_latest',
            'indicators/sopr',
            'indicators/rhodl_ratio',
            'indicators/puell_multiple'
        ]
        
        # Fetch Glassnode data
        for metric in glassnode_metrics:
            try:
                # Get the latest timestamp for this metric to avoid duplicate fetches
                with self.engine.connect() as conn:
                    result = conn.execute(text("""
                        SELECT MAX(timestamp) as last_timestamp 
                        FROM raw_data 
                        WHERE source = 'glassnode' AND metric = :metric
                    """), {'metric': metric})
                    
                    last_timestamp = result.fetchone()
                    since = None
                    
                    if last_timestamp and last_timestamp[0]:
                        since = int(last_timestamp[0].timestamp())
                
                data = self.fetch_glassnode_data(metric, since=since)
                if data:
                    self.store_raw_data('glassnode', metric, data)
                    
            except Exception as e:
                logger.error(f"Failed to ingest Glassnode metric {metric}: {e}")
                continue
        
        # Fetch CoinGecko price data
        try:
            coingecko_data = self.fetch_coingecko_data(days=7)  # Last 7 days
            if coingecko_data:
                # Process price data
                prices = coingecko_data.get('prices', [])
                processed_prices = [
                    {'t': int(point[0] / 1000), 'v': point[1]} 
                    for point in prices
                ]
                self.store_raw_data('coingecko', 'price_usd', processed_prices)
                
                # Process volume data
                volumes = coingecko_data.get('total_volumes', [])
                processed_volumes = [
                    {'t': int(point[0] / 1000), 'v': point[1]} 
                    for point in volumes
                ]
                self.store_raw_data('coingecko', 'volume_usd', processed_volumes)
                
        except Exception as e:
            logger.error(f"Failed to ingest CoinGecko data: {e}")
        
        # Fetch Binance OHLCV data
        try:
            binance_data = self.fetch_binance_data()
            if binance_data:
                # Store OHLCV components separately
                ohlcv_metrics = ['open', 'high', 'low', 'close', 'volume']
                
                for i, metric in enumerate(ohlcv_metrics):
                    if i < 5:  # Ensure we don't go out of bounds
                        processed_data = [
                            [candle[0], candle[i + 1]]  # timestamp, value
                            for candle in binance_data
                        ]
                        self.store_raw_data('binance', f'btcusdt_{metric}', processed_data)
                        
        except Exception as e:
            logger.error(f"Failed to ingest Binance data: {e}")
        
        logger.info("Data ingestion cycle completed")
    
    def get_latest_data_timestamp(self, source: str, metric: str) -> Optional[datetime]:
        """Get the timestamp of the latest data point for a specific source/metric"""
        try:
            with self.engine.connect() as conn:
                result = conn.execute(text("""
                    SELECT MAX(timestamp) as latest_timestamp
                    FROM raw_data
                    WHERE source = :source AND metric = :metric
                """), {'source': source, 'metric': metric})
                
                row = result.fetchone()
                return row[0] if row and row[0] else None
                
        except Exception as e:
            logger.error(f"Failed to get latest timestamp for {source}/{metric}: {e}")
            return None
    
    def cleanup_old_data(self, days_to_keep: int = 365):
        """Remove data older than specified days to manage storage"""
        try:
            cutoff_date = datetime.now() - timedelta(days=days_to_keep)
            
            with self.engine.connect() as conn:
                result = conn.execute(text("""
                    DELETE FROM raw_data 
                    WHERE timestamp < :cutoff_date
                """), {'cutoff_date': cutoff_date})
                
                deleted_rows = result.rowcount
                conn.commit()
                
                logger.info(f"Cleaned up {deleted_rows} old data points older than {days_to_keep} days")
                
        except Exception as e:
            logger.error(f"Failed to cleanup old data: {e}")

if __name__ == "__main__":
    ingestion_manager = DataIngestionManager()
    ingestion_manager.run_ingestion()