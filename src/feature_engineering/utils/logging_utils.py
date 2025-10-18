"""
Comprehensive Logging System for Feature Engineering Pipeline
=============================================================

Provides structured logging with execution tracing, performance profiling,
error context capture, and audit trails for debugging and monitoring.
"""

import logging
import logging.handlers
import json
import time
import traceback
import threading
import os
import sys
import gc
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, List, Union
from contextlib import contextmanager
from collections import defaultdict
import pandas as pd
import numpy as np

try:
    import psutil
    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False


class JsonFormatter(logging.Formatter):
    """Format logs as JSON for structured logging"""
    
    def format(self, record):
        log_obj = {
            'timestamp': datetime.utcnow().isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno,
            'thread_id': threading.current_thread().ident,
            'process_id': os.getpid()
        }
        
        # Add extra fields if present
        if hasattr(record, 'context'):
            log_obj['context'] = record.context
        if hasattr(record, 'data'):
            log_obj['data'] = record.data
            
        # Add exception info if present
        if record.exc_info:
            log_obj['exception'] = {
                'type': record.exc_info[0].__name__,
                'message': str(record.exc_info[1]),
                'traceback': traceback.format_exception(*record.exc_info)
            }
            
        return json.dumps(log_obj, default=str)


class ColoredConsoleFormatter(logging.Formatter):
    """Colored console output for better readability"""
    
    COLORS = {
        'DEBUG': '\033[36m',     # Cyan
        'INFO': '\033[32m',      # Green
        'WARNING': '\033[33m',   # Yellow
        'ERROR': '\033[31m',     # Red
        'CRITICAL': '\033[35m',  # Magenta
        'RESET': '\033[0m'
    }
    
    def format(self, record):
        color = self.COLORS.get(record.levelname, self.COLORS['RESET'])
        reset = self.COLORS['RESET']
        
        # Format message with colors
        formatted = f"{color}{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | {record.levelname:8} | {record.name} | {record.getMessage()}{reset}"
        
        # Add exception info if present
        if record.exc_info:
            formatted += f"\n{color}{''.join(traceback.format_exception(*record.exc_info))}{reset}"
            
        return formatted


class StructuredLogger:
    """Enhanced logger with structured JSON output and context management"""
    
    def __init__(self, name: str, log_dir: str = "logs", log_level: str = "INFO"):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, log_level))
        self.context = {}  # Persistent context for correlation
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        # Remove existing handlers to avoid duplicates
        self.logger.handlers = []
        
        # Setup handlers
        self._setup_handlers()
        
    def _setup_handlers(self):
        """Setup multiple log handlers for different purposes"""
        
        # 1. Main application log (JSON)
        app_handler = logging.handlers.RotatingFileHandler(
            self.log_dir / 'application.json',
            maxBytes=100*1024*1024,  # 100MB
            backupCount=10
        )
        app_handler.setFormatter(JsonFormatter())
        self.logger.addHandler(app_handler)
        
        # 2. Error log (detailed)
        error_handler = logging.handlers.RotatingFileHandler(
            self.log_dir / 'errors.log',
            maxBytes=50*1024*1024,  # 50MB
            backupCount=5
        )
        error_handler.setLevel(logging.ERROR)
        error_handler.setFormatter(logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(name)s | %(funcName)s:%(lineno)d | %(message)s'
        ))
        self.logger.addHandler(error_handler)
        
        # 3. Console output (colored)
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(ColoredConsoleFormatter())
        self.logger.addHandler(console_handler)
        
    def set_context(self, **kwargs):
        """Set persistent context for all logs"""
        self.context.update(kwargs)
        
    def clear_context(self):
        """Clear persistent context"""
        self.context = {}
        
    def log_with_context(self, level: str, message: str, **kwargs):
        """Log with additional context and data"""
        # Create log record with extra fields
        extra = {
            'context': self.context.copy(),
            'data': kwargs
        }
        
        # Log at specified level
        getattr(self.logger, level.lower())(message, extra=extra)
        
    def info(self, message: str, **kwargs):
        """Log info level message"""
        self.log_with_context('INFO', message, **kwargs)
        
    def error(self, message: str, **kwargs):
        """Log error level message"""
        self.log_with_context('ERROR', message, **kwargs)
        
    def warning(self, message: str, **kwargs):
        """Log warning level message"""
        self.log_with_context('WARNING', message, **kwargs)
        
    def debug(self, message: str, **kwargs):
        """Log debug level message"""
        self.log_with_context('DEBUG', message, **kwargs)


class ExecutionTraceLogger:
    """Detailed execution tracing for debugging complex pipelines"""
    
    def __init__(self, logger: StructuredLogger):
        self.logger = logger
        self.execution_id = str(uuid.uuid4())
        self.trace_stack = []
        
    @contextmanager
    def trace_execution(self, operation: str, **params):
        """Context manager for tracing execution blocks"""
        trace_id = str(uuid.uuid4())
        start_time = time.time()
        
        # Log entry
        self.logger.log_with_context(
            'DEBUG',
            f'⏵ Starting {operation}',
            trace_id=trace_id,
            execution_id=self.execution_id,
            operation=operation,
            parameters=params,
            stack_depth=len(self.trace_stack)
        )
        
        self.trace_stack.append({
            'operation': operation,
            'trace_id': trace_id,
            'start_time': start_time
        })
        
        try:
            yield trace_id
            
            # Log successful completion
            duration = time.time() - start_time
            self.logger.log_with_context(
                'DEBUG',
                f'✓ Completed {operation}',
                trace_id=trace_id,
                execution_id=self.execution_id,
                duration_ms=duration * 1000,
                status='success'
            )
            
        except Exception as e:
            # Log failure with full context
            duration = time.time() - start_time
            self.logger.log_with_context(
                'ERROR',
                f'✗ Failed {operation}',
                trace_id=trace_id,
                execution_id=self.execution_id,
                duration_ms=duration * 1000,
                status='failed',
                error_type=type(e).__name__,
                error_message=str(e),
                stack_trace=traceback.format_exc(),
                call_stack=[s['operation'] for s in self.trace_stack]
            )
            raise
        finally:
            self.trace_stack.pop()


class DataPipelineLogger:
    """Specialized logger for data pipeline operations"""
    
    def __init__(self, logger: Optional[StructuredLogger] = None):
        self.logger = logger or StructuredLogger('data_pipeline')
        self.tracer = ExecutionTraceLogger(self.logger)
        self.metrics = defaultdict(list)
        
    def log_data_operation(self, operation: str, table: str, 
                          records_before: int, records_after: int, 
                          duration: float, **kwargs):
        """Log data operation with before/after counts"""
        
        records_change = records_after - records_before
        
        self.logger.info(
            f"📊 {operation} on {table}: {records_before:,} → {records_after:,} (+{records_change:,})",
            operation=operation,
            table=table,
            records={
                'before': records_before,
                'after': records_after,
                'change': records_change,
                'change_percent': (records_change / records_before * 100) if records_before > 0 else 0
            },
            performance={
                'duration_seconds': duration,
                'records_per_second': records_change / duration if duration > 0 else 0
            },
            **kwargs
        )
        
        # Track metrics for analysis
        self.metrics[f"{operation}_{table}"].append({
            'timestamp': datetime.now(),
            'records_change': records_change,
            'duration': duration
        })
        
    def log_feature_calculation(self, feature_name: str, input_df: pd.DataFrame,
                              output_df: pd.DataFrame, duration: float):
        """Log feature calculation details"""
        
        # Calculate data quality metrics
        null_counts = output_df.isnull().sum()
        total_nulls = null_counts.sum()
        
        self.logger.info(
            f"🔬 Calculated feature: {feature_name}",
            feature=feature_name,
            data_quality={
                'input_records': len(input_df),
                'output_records': len(output_df),
                'total_nulls': int(total_nulls),
                'null_columns': null_counts[null_counts > 0].to_dict()
            },
            performance={
                'duration_seconds': duration,
                'records_per_second': len(input_df) / duration if duration > 0 else 0
            }
        )
        
    def get_metrics_summary(self) -> Dict:
        """Get summary of collected metrics"""
        summary = {}
        
        for key, values in self.metrics.items():
            durations = [v['duration'] for v in values]
            changes = [v['records_change'] for v in values]
            
            summary[key] = {
                'total_operations': len(values),
                'total_records_processed': sum(changes),
                'avg_duration_seconds': np.mean(durations) if durations else 0,
                'avg_records_per_operation': np.mean(changes) if changes else 0
            }
            
        return summary


class PerformanceProfiler:
    """Detailed performance profiling for optimization"""
    
    def __init__(self, logger: Optional[StructuredLogger] = None):
        self.logger = logger or StructuredLogger('performance')
        self.timings = defaultdict(list)
        self.memory_snapshots = []
        
    @contextmanager
    def profile_operation(self, operation_name: str, log_threshold_seconds: float = 5.0):
        """Profile CPU, memory, and timing for an operation"""
        
        # Capture initial state
        start_time = time.perf_counter()
        start_memory = self._get_memory_usage()
        
        if PSUTIL_AVAILABLE:
            process = psutil.Process()
            start_cpu = process.cpu_percent()
        else:
            start_cpu = 0
            
        try:
            yield
        finally:
            # Capture final state
            end_time = time.perf_counter()
            end_memory = self._get_memory_usage()
            
            if PSUTIL_AVAILABLE:
                end_cpu = process.cpu_percent()
            else:
                end_cpu = 0
                
            # Calculate metrics
            duration = end_time - start_time
            memory_delta = end_memory - start_memory
            
            # Store timing
            self.timings[operation_name].append(duration)
            
            # Log if exceeds threshold or uses significant resources
            if duration > log_threshold_seconds or abs(memory_delta) > 100:  # 100MB
                self.logger.warning(
                    f"⚠️ Performance concern in {operation_name}",
                    operation=operation_name,
                    performance={
                        'duration_seconds': duration,
                        'memory_delta_mb': memory_delta,
                        'cpu_percent': (start_cpu + end_cpu) / 2
                    }
                )
            else:
                self.logger.debug(
                    f"⏱️ Performance profile for {operation_name}",
                    operation=operation_name,
                    duration_seconds=duration,
                    memory_delta_mb=memory_delta
                )
                
    def _get_memory_usage(self) -> float:
        """Get current memory usage in MB"""
        if PSUTIL_AVAILABLE:
            return psutil.Process().memory_info().rss / 1024 / 1024
        return 0
        
    def get_performance_summary(self) -> Dict:
        """Get performance summary statistics"""
        summary = {}
        
        for operation, times in self.timings.items():
            if times:
                summary[operation] = {
                    'count': len(times),
                    'total_seconds': sum(times),
                    'mean_seconds': np.mean(times),
                    'median_seconds': np.median(times),
                    'p95_seconds': np.percentile(times, 95),
                    'max_seconds': max(times)
                }
                
        return summary


class ErrorContextLogger:
    """Capture comprehensive context when errors occur"""
    
    def __init__(self, logger: Optional[StructuredLogger] = None):
        self.logger = logger or StructuredLogger('errors')
        
    def log_error_with_context(self, exception: Exception, operation: str,
                              input_data: Optional[Any] = None,
                              state: Optional[Dict] = None):
        """Log error with full debugging context"""
        
        error_context = {
            'error': {
                'type': type(exception).__name__,
                'message': str(exception),
                'traceback': traceback.format_exc(),
                'cause': str(exception.__cause__) if exception.__cause__ else None
            },
            'operation': operation,
            'timestamp': datetime.utcnow().isoformat()
        }
        
        # Add system info if available
        if PSUTIL_AVAILABLE:
            error_context['system'] = {
                'memory_usage_mb': psutil.Process().memory_info().rss / 1024 / 1024,
                'cpu_percent': psutil.cpu_percent(),
                'disk_usage_percent': psutil.disk_usage('/').percent
            }
            
        # Add input data sample
        if input_data is not None:
            error_context['input_sample'] = self._safely_serialize(input_data)
            
        # Add current state
        if state:
            error_context['state'] = state
            
        self.logger.error(
            f"❌ Error in {operation}: {str(exception)}",
            **error_context
        )
        
    def _safely_serialize(self, data: Any, max_size: int = 1000) -> Any:
        """Safely serialize data for logging"""
        if isinstance(data, pd.DataFrame):
            return {
                'type': 'DataFrame',
                'shape': data.shape,
                'columns': list(data.columns),
                'head': data.head(3).to_dict() if len(data) > 0 else {}
            }
        elif isinstance(data, (list, tuple)):
            return data[:10] if len(data) > 10 else data
        elif isinstance(data, dict):
            return {k: v for i, (k, v) in enumerate(data.items()) if i < 10}
        else:
            str_repr = str(data)
            return str_repr[:max_size] if len(str_repr) > max_size else str_repr


class DataAuditLogger:
    """Track all data modifications for compliance and debugging"""
    
    def __init__(self, logger: Optional[StructuredLogger] = None):
        self.logger = logger or StructuredLogger('audit')
        
    def log_data_change(self, table: str, operation: str,
                       records_affected: int, user: Optional[str] = None,
                       metadata: Optional[Dict] = None):
        """Log data modifications"""
        
        audit_entry = {
            'audit_type': 'data_change',
            'table': table,
            'operation': operation,
            'records_affected': records_affected,
            'timestamp': datetime.utcnow().isoformat(),
            'user': user or 'system'
        }
        
        if metadata:
            audit_entry['metadata'] = metadata
            
        self.logger.info(
            f"📝 Data change: {operation} on {table} ({records_affected} records)",
            **audit_entry
        )


# Singleton logger instances
_loggers = {}

def get_logger(name: str = 'feature_engine', log_dir: str = "logs", 
               log_level: str = "INFO") -> StructuredLogger:
    """Get or create a logger instance"""
    
    if name not in _loggers:
        _loggers[name] = StructuredLogger(name, log_dir, log_level)
    
    return _loggers[name]


# Convenience functions for module-level logging
def setup_logging(log_dir: str = "logs", log_level: str = "INFO"):
    """Setup logging configuration for the entire application"""
    
    # Create log directory
    Path(log_dir).mkdir(exist_ok=True)
    
    # Set up root logger
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s'
    )
    
    # Create default loggers
    _loggers['main'] = StructuredLogger('main', log_dir, log_level)
    _loggers['pipeline'] = DataPipelineLogger(StructuredLogger('pipeline', log_dir, log_level))
    _loggers['performance'] = PerformanceProfiler(StructuredLogger('performance', log_dir, log_level))
    _loggers['errors'] = ErrorContextLogger(StructuredLogger('errors', log_dir, log_level))
    _loggers['audit'] = DataAuditLogger(StructuredLogger('audit', log_dir, log_level))
    
    return _loggers['main']
