"""
Centralized Logging Configuration
=================================

Provides structured logging with different levels and formatters for
the BTC quantitative trading dashboard system.
"""

import logging
import logging.handlers
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
from enum import Enum

class LogLevel(Enum):
    """Log levels for different components"""
    DEBUG = "DEBUG"
    INFO = "INFO" 
    WARNING = "WARNING"
    ERROR = "ERROR"
    CRITICAL = "CRITICAL"

class LogCategory(Enum):
    """Log categories for different system components"""
    DASHBOARD = "dashboard"
    FEATURES = "features"
    CHARTS = "charts"
    API = "api"
    WEBSOCKET = "websocket"
    DATABASE = "database"
    PERFORMANCE = "performance"
    ERRORS = "errors"

class StructuredFormatter(logging.Formatter):
    """Custom formatter for structured JSON logging"""
    
    def format(self, record):
        """Format log record as structured JSON"""
        log_obj = {
            'timestamp': datetime.utcnow().isoformat(),
            'level': record.levelname,
            'category': getattr(record, 'category', 'general'),
            'component': getattr(record, 'component', record.name),
            'message': record.getMessage(),
        }
        
        # Add execution context
        if hasattr(record, 'user_id'):
            log_obj['user_id'] = record.user_id
        if hasattr(record, 'request_id'):
            log_obj['request_id'] = record.request_id
        if hasattr(record, 'duration_ms'):
            log_obj['duration_ms'] = record.duration_ms
        if hasattr(record, 'extra_data'):
            log_obj['data'] = record.extra_data
            
        # Add exception info if present
        if record.exc_info:
            log_obj['exception'] = {
                'type': record.exc_info[0].__name__,
                'message': str(record.exc_info[1]),
                'traceback': self.formatException(record.exc_info)
            }
            
        return json.dumps(log_obj)

class DashboardLogger:
    """Main logger class for the dashboard system"""
    
    def __init__(self, log_dir: str = "logs", log_level: str = "INFO"):
        """
        Initialize the logging system
        
        Args:
            log_dir: Directory to store log files
            log_level: Default log level
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        self.log_level = getattr(logging, log_level.upper())
        
        # Configure root logger
        self.root_logger = logging.getLogger()
        self.root_logger.setLevel(self.log_level)
        
        # Remove default handlers
        self.root_logger.handlers.clear()
        
        # Set up handlers
        self._setup_handlers()
        
        # Create category-specific loggers
        self.loggers = {}
        self._setup_category_loggers()
        
    def _setup_handlers(self):
        """Set up different log handlers"""
        
        # Console handler for development
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(self.log_level)
        console_formatter = logging.Formatter(
            '[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        console_handler.setFormatter(console_formatter)
        self.root_logger.addHandler(console_handler)
        
        # File handler for all logs (JSON format)
        file_handler = logging.handlers.RotatingFileHandler(
            self.log_dir / "dashboard.log",
            maxBytes=10*1024*1024,  # 10MB
            backupCount=5
        )
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(StructuredFormatter())
        self.root_logger.addHandler(file_handler)
        
        # Error file handler
        error_handler = logging.handlers.RotatingFileHandler(
            self.log_dir / "errors.log",
            maxBytes=5*1024*1024,   # 5MB
            backupCount=3
        )
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(StructuredFormatter())
        self.root_logger.addHandler(error_handler)
        
        # Performance log handler
        perf_handler = logging.handlers.RotatingFileHandler(
            self.log_dir / "performance.log",
            maxBytes=5*1024*1024,   # 5MB
            backupCount=3
        )
        perf_handler.setLevel(logging.INFO)
        perf_handler.setFormatter(StructuredFormatter())
        
        # Add filter to only log performance category
        perf_handler.addFilter(lambda record: getattr(record, 'category', '') == 'performance')
        self.root_logger.addHandler(perf_handler)
    
    def _setup_category_loggers(self):
        """Set up loggers for different categories"""
        for category in LogCategory:
            logger_name = f"dashboard.{category.value}"
            logger = logging.getLogger(logger_name)
            logger.setLevel(self.log_level)
            self.loggers[category.value] = logger
    
    def get_logger(self, category: str) -> logging.Logger:
        """
        Get logger for specific category
        
        Args:
            category: Log category name
            
        Returns:
            Configured logger instance
        """
        if category in self.loggers:
            return self.loggers[category]
        
        # Create new logger if not exists
        logger_name = f"dashboard.{category}"
        logger = logging.getLogger(logger_name)
        logger.setLevel(self.log_level)
        self.loggers[category] = logger
        return logger
    
    def log_performance(self, operation: str, duration_ms: float, 
                       component: str, extra_data: Optional[Dict[str, Any]] = None):
        """
        Log performance metrics
        
        Args:
            operation: Operation name
            duration_ms: Duration in milliseconds
            component: Component name
            extra_data: Additional data to log
        """
        logger = self.get_logger('performance')
        logger.info(
            f"{operation} completed in {duration_ms:.2f}ms",
            extra={
                'category': 'performance',
                'component': component,
                'duration_ms': duration_ms,
                'operation': operation,
                'extra_data': extra_data or {}
            }
        )
    
    def log_user_action(self, action: str, user_id: str = "anonymous", 
                       component: str = "dashboard", extra_data: Optional[Dict[str, Any]] = None):
        """
        Log user interactions
        
        Args:
            action: User action description
            user_id: User identifier
            component: Component where action occurred
            extra_data: Additional context data
        """
        logger = self.get_logger('dashboard')
        logger.info(
            f"User action: {action}",
            extra={
                'category': 'dashboard',
                'component': component,
                'user_id': user_id,
                'action': action,
                'extra_data': extra_data or {}
            }
        )
    
    def log_api_request(self, method: str, endpoint: str, status_code: int,
                       duration_ms: float, user_id: str = "anonymous"):
        """
        Log API requests
        
        Args:
            method: HTTP method
            endpoint: API endpoint
            status_code: Response status code
            duration_ms: Request duration
            user_id: User identifier
        """
        logger = self.get_logger('api')
        level = logging.ERROR if status_code >= 500 else logging.WARNING if status_code >= 400 else logging.INFO
        
        logger.log(
            level,
            f"{method} {endpoint} - {status_code} in {duration_ms:.2f}ms",
            extra={
                'category': 'api',
                'component': 'api_router',
                'user_id': user_id,
                'method': method,
                'endpoint': endpoint,
                'status_code': status_code,
                'duration_ms': duration_ms
            }
        )
    
    def log_database_query(self, query_type: str, table: str, duration_ms: float,
                          rows_affected: int = 0, extra_data: Optional[Dict[str, Any]] = None):
        """
        Log database operations
        
        Args:
            query_type: Type of query (SELECT, INSERT, UPDATE, etc.)
            table: Database table name
            duration_ms: Query duration
            rows_affected: Number of rows affected
            extra_data: Additional query data
        """
        logger = self.get_logger('database')
        logger.info(
            f"{query_type} on {table}: {rows_affected} rows in {duration_ms:.2f}ms",
            extra={
                'category': 'database',
                'component': 'database_manager',
                'query_type': query_type,
                'table': table,
                'duration_ms': duration_ms,
                'rows_affected': rows_affected,
                'extra_data': extra_data or {}
            }
        )
    
    def log_feature_calculation(self, feature_name: str, data_points: int, 
                              duration_ms: float, success: bool = True):
        """
        Log feature calculations
        
        Args:
            feature_name: Name of the feature
            data_points: Number of data points processed
            duration_ms: Calculation duration
            success: Whether calculation succeeded
        """
        logger = self.get_logger('features')
        level = logging.INFO if success else logging.ERROR
        
        logger.log(
            level,
            f"Feature {feature_name}: {data_points} points in {duration_ms:.2f}ms",
            extra={
                'category': 'features',
                'component': 'feature_engine',
                'feature_name': feature_name,
                'data_points': data_points,
                'duration_ms': duration_ms,
                'success': success
            }
        )
    
    def log_websocket_event(self, event_type: str, client_count: int, 
                           message_size: int = 0, extra_data: Optional[Dict[str, Any]] = None):
        """
        Log WebSocket events
        
        Args:
            event_type: Type of WebSocket event
            client_count: Number of connected clients
            message_size: Size of message in bytes
            extra_data: Additional event data
        """
        logger = self.get_logger('websocket')
        logger.info(
            f"WebSocket {event_type}: {client_count} clients, {message_size} bytes",
            extra={
                'category': 'websocket',
                'component': 'websocket_manager',
                'event_type': event_type,
                'client_count': client_count,
                'message_size': message_size,
                'extra_data': extra_data or {}
            }
        )

# Global logger instance
_dashboard_logger = None

def get_dashboard_logger() -> DashboardLogger:
    """Get the global dashboard logger instance"""
    global _dashboard_logger
    if _dashboard_logger is None:
        _dashboard_logger = DashboardLogger()
    return _dashboard_logger

def get_logger(category: str = "general") -> logging.Logger:
    """
    Convenience function to get a logger for specific category
    
    Args:
        category: Log category name
        
    Returns:
        Configured logger instance
    """
    return get_dashboard_logger().get_logger(category)