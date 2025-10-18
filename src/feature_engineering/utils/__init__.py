"""
Feature Engineering Utilities
=============================

Utility modules for robust feature engineering pipeline including:
- Structured logging
- Data validation
- State management
- Error handling
"""

from .logging_utils import (
    StructuredLogger,
    ExecutionTraceLogger,
    DataPipelineLogger,
    PerformanceProfiler,
    ErrorContextLogger,
    DataAuditLogger,
    get_logger
)

from .data_validator import (
    DataQualityValidator,
    ValidationResult,
    validate_dataframe
)

from .state_manager import (
    PipelineStateManager,
    CheckpointManager,
    StateRecovery
)

__all__ = [
    # Logging
    'StructuredLogger',
    'ExecutionTraceLogger',
    'DataPipelineLogger',
    'PerformanceProfiler',
    'ErrorContextLogger',
    'DataAuditLogger',
    'get_logger',
    
    # Validation
    'DataQualityValidator',
    'ValidationResult',
    'validate_dataframe',
    
    # State Management
    'PipelineStateManager',
    'CheckpointManager',
    'StateRecovery'
]