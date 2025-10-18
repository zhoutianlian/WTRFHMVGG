"""
Dashboard Data Service
=====================

Service layer for data access and aggregation for the dashboard.
Handles database queries, data transformation, and caching.
"""

import asyncio
import weakref
from typing import Dict, List, Any, Optional, Tuple, Callable
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from sqlalchemy import text, create_engine
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from ...utils.logging import get_logger
from ...utils.helpers.time_utils import TimeRangeCalculator

class DataService:
    """
    Data access service for dashboard operations
    """
    
    def __init__(self, database_config: Optional[Dict[str, Any]] = None):
        """
        Initialize data service
        
        Args:
            database_config: Database configuration
        """
        self.logger = get_logger('database')
        self.config = database_config or self._get_default_config()
        
        # Database connections
        self.engine = None
        self.async_engine = None
        
        # Data cache
        self._cache = {}
        self._cache_ttl = 300  # 5 minutes
        self._cache_timestamps = {}
        
        # Performance tracking
        self._query_metrics = {
            'total_queries': 0,
            'total_time_ms': 0,
            'cache_hits': 0,
            'cache_misses': 0
        }
        
        # Change listeners for real-time updates
        self._change_listeners = weakref.WeakSet()
        
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default database configuration"""
        return {
            'host': 'localhost',
            'port': 5432,
            'database': 'btc_dashboard',
            'username': 'postgres',
            'password': 'password',
            'pool_size': 10,
            'max_overflow': 20,
            'pool_timeout': 30,
            'pool_recycle': 3600
        }
    
    async def initialize(self) -> Dict[str, Any]:
        """
        Initialize database connections and verify health
        
        Returns:
            Initialization status and connection info
        """
        start_time = datetime.now()
        
        try:
            # For now, skip database connection and use mock data
            # This allows the dashboard to start immediately while we work on data pipeline
            self.logger.info("Initializing data service with mock data (database connection skipped)")
            
            # TODO: Uncomment when database is properly configured
            # # Create database engines
            # sync_url = self._build_database_url(async_driver=False)
            # async_url = self._build_database_url(async_driver=True)
            # 
            # self.engine = create_engine(
            #     sync_url,
            #     pool_size=self.config['pool_size'],
            #     max_overflow=self.config['max_overflow'],
            #     pool_timeout=self.config['pool_timeout'],
            #     pool_recycle=self.config['pool_recycle'],
            #     echo=False  # Set to True for SQL logging
            # )
            # 
            # self.async_engine = create_async_engine(
            #     async_url,
            #     pool_size=self.config['pool_size'],
            #     max_overflow=self.config['max_overflow'],
            #     pool_timeout=self.config['pool_timeout'],
            #     pool_recycle=self.config['pool_recycle'],
            #     echo=False
            # )
            
            # Test connections
            await self._test_connections()
            
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            self.logger.info(
                f"Data service initialized successfully in {duration_ms:.2f}ms",
                extra={
                    'category': 'database',
                    'component': 'data_service',
                    'duration_ms': duration_ms,
                    'pool_size': self.config['pool_size']
                }
            )
            
            return {
                'success': True,
                'duration_ms': duration_ms,
                'pool_size': self.config['pool_size'],
                'database': self.config['database']
            }
            
        except Exception as e:
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            self.logger.error(
                f"Data service initialization failed: {str(e)}",
                extra={
                    'category': 'database',
                    'component': 'data_service',
                    'duration_ms': duration_ms,
                    'error': str(e)
                }
            )
            
            return {
                'success': False,
                'error': str(e),
                'duration_ms': duration_ms
            }
    
    def _build_database_url(self, async_driver: bool = False) -> str:
        """Build database URL from config"""
        driver = 'postgresql+asyncpg' if async_driver else 'postgresql+psycopg2'
        
        return (
            f"{driver}://{self.config['username']}:{self.config['password']}"
            f"@{self.config['host']}:{self.config['port']}/{self.config['database']}"
        )
    
    async def _test_connections(self):
        """Test database connections"""
        # Using mock data for now - skip actual database testing
        self.logger.info("Database connection testing skipped - using mock data mode")
        return True
        
        # TODO: Uncomment when database is properly configured
        # # Test sync connection
        # with self.engine.connect() as conn:
        #     result = conn.execute(text("SELECT 1 as test"))
        #     test_value = result.fetchone()[0]
        #     assert test_value == 1
        # 
        # # Test async connection  
        # async with self.async_engine.begin() as conn:
        #     result = await conn.execute(text("SELECT 1 as test"))
        #     row = result.fetchone()
        #     assert row[0] == 1
    
    def _get_cache_key(self, operation: str, **kwargs) -> str:
        """Generate cache key for operation"""
        key_parts = [operation]
        for k, v in sorted(kwargs.items()):
            key_parts.append(f"{k}={v}")
        return "|".join(key_parts)
    
    def _is_cache_valid(self, cache_key: str) -> bool:
        """Check if cache entry is still valid"""
        if cache_key not in self._cache_timestamps:
            return False
        
        cache_time = self._cache_timestamps[cache_key]
        return (datetime.now() - cache_time).total_seconds() < self._cache_ttl
    
    def _set_cache(self, cache_key: str, data: Any):
        """Store data in cache"""
        self._cache[cache_key] = data
        self._cache_timestamps[cache_key] = datetime.now()
    
    def _get_cache(self, cache_key: str) -> Optional[Any]:
        """Retrieve data from cache"""
        if self._is_cache_valid(cache_key):
            self._query_metrics['cache_hits'] += 1
            return self._cache[cache_key]
        
        self._query_metrics['cache_misses'] += 1
        return None
    
    async def execute_query(self, query: str, parameters: Optional[Dict[str, Any]] = None,
                           cache_key: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Execute database query with caching and metrics tracking
        
        Args:
            query: SQL query to execute
            parameters: Query parameters
            cache_key: Optional cache key
            
        Returns:
            Query results as list of dictionaries
        """
        start_time = datetime.now()
        
        # Check cache first
        if cache_key:
            cached_result = self._get_cache(cache_key)
            if cached_result is not None:
                self.logger.debug(f"Cache hit for query: {cache_key}")
                return cached_result
        
        try:
            async with self.async_engine.begin() as conn:
                result = await conn.execute(text(query), parameters or {})
                rows = result.fetchall()
                
                # Convert to list of dictionaries
                columns = result.keys()
                data = [dict(zip(columns, row)) for row in rows]
            
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            # Update metrics
            self._query_metrics['total_queries'] += 1
            self._query_metrics['total_time_ms'] += duration_ms
            
            # Cache result if cache key provided
            if cache_key:
                self._set_cache(cache_key, data)
            
            self.logger.debug(
                f"Query executed in {duration_ms:.2f}ms, {len(data)} rows",
                extra={
                    'category': 'database',
                    'component': 'data_service',
                    'duration_ms': duration_ms,
                    'rows_count': len(data),
                    'cached': cache_key is not None
                }
            )
            
            return data
            
        except Exception as e:
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            self.logger.error(
                f"Query execution failed in {duration_ms:.2f}ms: {str(e)}",
                extra={
                    'category': 'database',
                    'component': 'data_service',
                    'duration_ms': duration_ms,
                    'error': str(e),
                    'query': query[:100] + '...' if len(query) > 100 else query
                }
            )
            raise
    
    async def get_category_summary(self, category: str, 
                                  time_range: Tuple[Optional[datetime], datetime]) -> Dict[str, Any]:
        """
        Get summary metrics for a specific category
        
        Args:
            category: Feature category name
            time_range: Time range tuple (start, end)
            
        Returns:
            Category summary data
        """
        start_time = datetime.now()
        cache_key = self._get_cache_key('category_summary', category=category, 
                                       start=time_range[0], end=time_range[1])
        
        try:
            # Build time filter
            time_filter, time_params = TimeRangeCalculator.get_sql_where_clause(time_range)
            
            # Query for category features
            features_query = f"""
                SELECT COUNT(DISTINCT feature_name) as feature_count,
                       COUNT(*) as total_data_points,
                       MAX(timestamp) as latest_update,
                       MIN(timestamp) as earliest_data
                FROM features 
                WHERE feature_name LIKE '{category}_%' 
                AND {time_filter}
            """
            
            # Execute query
            results = await self.execute_query(
                features_query, 
                time_params, 
                cache_key=cache_key
            )
            
            if results:
                result = results[0]
                summary = {
                    'category': category,
                    'feature_count': result.get('feature_count', 0),
                    'data_points': result.get('total_data_points', 0),
                    'latest_update': result.get('latest_update'),
                    'earliest_data': result.get('earliest_data'),
                    'status': 'active' if result.get('feature_count', 0) > 0 else 'inactive',
                    'key_metrics': await self._get_category_key_metrics(category, time_range)
                }
            else:
                summary = {
                    'category': category,
                    'feature_count': 0,
                    'data_points': 0,
                    'latest_update': None,
                    'earliest_data': None,
                    'status': 'inactive',
                    'key_metrics': []
                }
            
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            self.logger.debug(
                f"Category summary for {category} generated in {duration_ms:.2f}ms",
                extra={
                    'category': 'database',
                    'component': 'data_service',
                    'feature_category': category,
                    'duration_ms': duration_ms
                }
            )
            
            return summary
            
        except Exception as e:
            self.logger.error(f"Failed to get category summary for {category}: {str(e)}")
            return {
                'category': category,
                'error': str(e),
                'status': 'error'
            }
    
    async def _get_category_key_metrics(self, category: str, 
                                       time_range: Tuple[Optional[datetime], datetime]) -> List[Dict[str, Any]]:
        """Get key metrics for a category"""
        try:
            # This would be customized per category
            # For now, return generic metrics
            time_filter, time_params = TimeRangeCalculator.get_sql_where_clause(time_range)
            
            metrics_query = f"""
                SELECT feature_name,
                       AVG(value) as avg_value,
                       MAX(value) as max_value,
                       MIN(value) as min_value,
                       COUNT(*) as data_points
                FROM features 
                WHERE feature_name LIKE '{category}_%' 
                AND {time_filter}
                GROUP BY feature_name
                LIMIT 5
            """
            
            results = await self.execute_query(metrics_query, time_params)
            
            return [
                {
                    'name': row['feature_name'],
                    'avg_value': float(row['avg_value']) if row['avg_value'] else 0,
                    'max_value': float(row['max_value']) if row['max_value'] else 0,
                    'min_value': float(row['min_value']) if row['min_value'] else 0,
                    'data_points': row['data_points']
                }
                for row in results
            ]
            
        except Exception as e:
            self.logger.warning(f"Failed to get key metrics for {category}: {str(e)}")
            return []
    
    async def get_category_data(self, category: str, 
                               time_range: Tuple[Optional[datetime], datetime]) -> Dict[str, Any]:
        """
        Get detailed data for a category
        
        Args:
            category: Feature category name
            time_range: Time range tuple
            
        Returns:
            Category data including features and values
        """
        start_time = datetime.now()
        cache_key = self._get_cache_key('category_data', category=category,
                                       start=time_range[0], end=time_range[1])
        
        try:
            time_filter, time_params = TimeRangeCalculator.get_sql_where_clause(time_range)
            
            # Get detailed feature data
            data_query = f"""
                SELECT timestamp, feature_name, value, metadata
                FROM features 
                WHERE feature_name LIKE '{category}_%' 
                AND {time_filter}
                ORDER BY timestamp, feature_name
            """
            
            results = await self.execute_query(data_query, time_params, cache_key=cache_key)
            
            # Convert to structured format
            if results:
                # Convert to pandas DataFrame for easier manipulation
                df = pd.DataFrame(results)
                
                # Pivot data to have features as columns
                pivot_data = df.pivot_table(
                    index='timestamp',
                    columns='feature_name', 
                    values='value',
                    aggfunc='mean'  # Handle duplicates
                ).reset_index()
                
                # Convert back to dict format
                category_data = {
                    'timestamps': pivot_data['timestamp'].dt.isoformat().tolist(),
                    'features': {
                        col: pivot_data[col].fillna(0).tolist() 
                        for col in pivot_data.columns if col != 'timestamp'
                    }
                }
            else:
                category_data = {
                    'timestamps': [],
                    'features': {}
                }
            
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            self.logger.debug(
                f"Category data for {category} retrieved in {duration_ms:.2f}ms",
                extra={
                    'category': 'database',
                    'component': 'data_service',
                    'feature_category': category,
                    'duration_ms': duration_ms,
                    'data_points': len(results)
                }
            )
            
            return category_data
            
        except Exception as e:
            self.logger.error(f"Failed to get category data for {category}: {str(e)}")
            return {'error': str(e)}
    
    async def get_detailed_category_metrics(self, category: str,
                                           time_range: Tuple[Optional[datetime], datetime]) -> Dict[str, Any]:
        """Get detailed metrics for a category"""
        try:
            # Get statistical metrics
            time_filter, time_params = TimeRangeCalculator.get_sql_where_clause(time_range)
            
            stats_query = f"""
                SELECT 
                    feature_name,
                    COUNT(*) as count,
                    AVG(value) as mean,
                    STDDEV(value) as std,
                    MIN(value) as min_val,
                    MAX(value) as max_val,
                    PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY value) as q25,
                    PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY value) as median,
                    PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY value) as q75
                FROM features 
                WHERE feature_name LIKE '{category}_%' 
                AND {time_filter}
                GROUP BY feature_name
            """
            
            results = await self.execute_query(stats_query, time_params)
            
            metrics = {}
            for row in results:
                feature_name = row['feature_name']
                metrics[feature_name] = {
                    'count': row['count'],
                    'mean': float(row['mean']) if row['mean'] else 0,
                    'std': float(row['std']) if row['std'] else 0,
                    'min': float(row['min_val']) if row['min_val'] else 0,
                    'max': float(row['max_val']) if row['max_val'] else 0,
                    'q25': float(row['q25']) if row['q25'] else 0,
                    'median': float(row['median']) if row['median'] else 0,
                    'q75': float(row['q75']) if row['q75'] else 0
                }
            
            return metrics
            
        except Exception as e:
            self.logger.error(f"Failed to get detailed metrics for {category}: {str(e)}")
            return {}
    
    async def get_performance_metrics(self) -> Dict[str, Any]:
        """Get data service performance metrics"""
        return {
            'query_metrics': self._query_metrics.copy(),
            'cache_metrics': {
                'cache_size': len(self._cache),
                'cache_hit_rate': (
                    self._query_metrics['cache_hits'] / 
                    (self._query_metrics['cache_hits'] + self._query_metrics['cache_misses'])
                    if (self._query_metrics['cache_hits'] + self._query_metrics['cache_misses']) > 0
                    else 0
                ),
                'cache_ttl': self._cache_ttl
            },
            'average_query_time_ms': (
                self._query_metrics['total_time_ms'] / self._query_metrics['total_queries']
                if self._query_metrics['total_queries'] > 0
                else 0
            )
        }
    
    async def health_check(self) -> Dict[str, Any]:
        """
        Perform health check on data service
        
        Returns:
            Health status and diagnostic information
        """
        start_time = datetime.now()
        
        try:
            # Test database connectivity
            test_query = "SELECT COUNT(*) as feature_count FROM features"
            result = await self.execute_query(test_query)
            
            feature_count = result[0]['feature_count'] if result else 0
            
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            return {
                'status': 'healthy',
                'response_time_ms': duration_ms,
                'feature_count': feature_count,
                'cache_size': len(self._cache),
                'total_queries': self._query_metrics['total_queries'],
                'checked_at': datetime.now().isoformat()
            }
            
        except Exception as e:
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            
            self.logger.error(f"Health check failed: {str(e)}")
            
            return {
                'status': 'unhealthy',
                'error': str(e),
                'response_time_ms': duration_ms,
                'checked_at': datetime.now().isoformat()
            }
    
    async def shutdown(self):
        """Shutdown data service and close connections"""
        self.logger.info("Shutting down data service")
        
        # Close database connections
        if self.async_engine:
            await self.async_engine.dispose()
        
        if self.engine:
            self.engine.dispose()
        
        # Clear cache
        self._cache.clear()
        self._cache_timestamps.clear()
        
        self.logger.info("Data service shutdown completed")
    
    def add_change_listener(self, listener: Callable[[Dict[str, Any]], None]):
        """
        Add a listener for data changes
        
        Args:
            listener: Async function to call when data changes
        """
        self._change_listeners.add(listener)
        self.logger.info(f"Added data change listener: {listener.__name__}")
    
    async def _notify_change_listeners(self, change_info: Dict[str, Any]):
        """
        Notify all change listeners about data updates
        
        Args:
            change_info: Information about the change
        """
        if not self._change_listeners:
            return
        
        tasks = []
        for listener in list(self._change_listeners):  # Create list to avoid iteration issues
            try:
                if asyncio.iscoroutinefunction(listener):
                    tasks.append(listener(change_info))
                else:
                    # Handle sync functions
                    listener(change_info)
            except Exception as e:
                self.logger.error(f"Error calling change listener: {e}")
        
        # Execute all async listeners concurrently
        if tasks:
            try:
                await asyncio.gather(*tasks, return_exceptions=True)
            except Exception as e:
                self.logger.error(f"Error in change listener execution: {e}")
    
    async def trigger_data_update(self, categories: Optional[List[str]] = None):
        """
        Manually trigger data update notification
        
        Args:
            categories: Categories that were updated
        """
        change_info = {
            'type': 'dashboard_data_updated',
            'categories': categories or ['all'],
            'timestamp': datetime.now().isoformat(),
            'source': 'manual_trigger'
        }
        
        await self._notify_change_listeners(change_info)
        self.logger.info(f"Triggered data update notification for categories: {categories}")
    
    async def trigger_feature_update(self, categories: List[str]):
        """
        Trigger feature update notification
        
        Args:
            categories: Feature categories that were updated
        """
        change_info = {
            'type': 'features_updated',
            'categories': categories,
            'timestamp': datetime.now().isoformat(),
            'source': 'feature_calculation'
        }
        
        await self._notify_change_listeners(change_info)
        self.logger.info(f"Triggered feature update notification for categories: {categories}")
    
    async def get_sample_data_for_visualization(self, category: str, time_range: str = "all") -> pd.DataFrame:
        """
        Get sample data for visualization purposes
        
        Args:
            category: Category name (or 'all' for general data)
            time_range: Time range for data
            
        Returns:
            DataFrame with sample data
        """
        try:
            # Create sample data based on category
            # In production, this would query actual database
            
            # Generate sample time series data
            import numpy as np
            from datetime import datetime, timedelta
            
            # Determine time range
            if time_range == "1d":
                days = 1
                frequency = '1H'  # Hourly data
            elif time_range == "7d":
                days = 7
                frequency = '4H'  # 4-hourly data
            elif time_range == "30d":
                days = 30
                frequency = '1D'  # Daily data
            elif time_range == "90d":
                days = 90
                frequency = '1D'  # Daily data
            else:  # "all"
                days = 365
                frequency = '1D'  # Daily data
            
            # Generate date range
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days)
            dates = pd.date_range(start=start_date, end=end_date, freq=frequency)
            
            # Generate BTC-like price data
            np.random.seed(42)  # For consistent sample data
            n_points = len(dates)
            
            # Start with a base price and add realistic volatility
            base_price = 45000
            returns = np.random.normal(0.001, 0.05, n_points)  # Daily returns with 5% volatility
            prices = [base_price]
            
            for i in range(1, n_points):
                new_price = prices[-1] * (1 + returns[i])
                # Add some trend and ensure price stays positive
                new_price = max(new_price, 10000)  # Minimum price
                prices.append(new_price)
            
            # Create DataFrame with OHLCV data
            data = pd.DataFrame({
                'time': dates,
                'open': prices,
                'high': [p * (1 + abs(np.random.normal(0, 0.02))) for p in prices],
                'low': [p * (1 - abs(np.random.normal(0, 0.02))) for p in prices],
                'close': prices,
                'volume': np.random.lognormal(15, 0.5, n_points)  # Log-normal volume
            })
            
            # Ensure high >= close >= low and open
            data['high'] = data[['high', 'close', 'open']].max(axis=1)
            data['low'] = data[['low', 'close', 'open']].min(axis=1)
            
            # Add category-specific features
            if category == "volatility" or category == "all":
                # Rolling volatility
                data['volatility'] = data['close'].pct_change().rolling(window=24).std() * np.sqrt(24)
                data['volatility_regime'] = np.where(data['volatility'] > data['volatility'].median(), 'High', 'Low')
            
            if category == "momentum" or category == "all":
                # Momentum indicators
                data['rsi'] = self._calculate_rsi(data['close'])
                data['momentum_score'] = data['close'].pct_change(periods=14).rolling(window=5).mean()
            
            if category == "market_dominance" or category == "all":
                # Mock dominance data
                data['btc_dominance'] = 40 + 20 * np.sin(np.arange(n_points) * 0.02) + np.random.normal(0, 2, n_points)
                data['dominance_trend'] = np.where(data['btc_dominance'] > 50, 'Increasing', 'Decreasing')
            
            if category == "transfer_analysis" or category == "all":
                # Transfer volumes and counts
                data['transfer_count'] = np.random.poisson(1000, n_points)
                data['transfer_volume'] = data['transfer_count'] * np.random.lognormal(3, 1, n_points)
            
            # Remove any NaN values
            data = data.fillna(method='bfill').fillna(method='ffill')
            
            self.logger.info(f"Generated sample data for {category}: {len(data)} points")
            return data
            
        except Exception as e:
            self.logger.error(f"Error generating sample data for {category}: {e}")
            return pd.DataFrame()  # Return empty DataFrame on error
    
    def _calculate_rsi(self, prices: pd.Series, window: int = 14) -> pd.Series:
        """Calculate RSI indicator"""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))