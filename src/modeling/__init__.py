"""
Modeling module for the FHMV quantitative trading system.

This module provides comprehensive FHMV model training capabilities including:
- Unified FHMV training system combining all training approaches
- FHMV core engine for regime detection and mathematical implementation
- Standard HMM training for comparison and baseline models
- Production-ready features with quality assessment and monitoring

The module has been streamlined to eliminate redundancy while preserving
all functionality from the original implementations.
"""

try:
    from .fhmv_core_engine import FHMVCoreEngine
    from .fhmv_unified_trainer import FHMVUnifiedTrainer, create_trainer, quick_train
    from .train import HMMTrainer
    
    __all__ = [
        'FHMVCoreEngine',
        'FHMVUnifiedTrainer', 
        'HMMTrainer',
        'create_trainer',
        'quick_train'
    ]
    
    # Backward compatibility aliases (deprecated)
    import warnings
    
    class DeprecatedImport:
        """Wrapper for deprecated imports to provide warnings."""
        def __init__(self, new_class, old_name):
            self.new_class = new_class
            self.old_name = old_name
        
        def __call__(self, *args, **kwargs):
            warnings.warn(
                f"{self.old_name} is deprecated. Use FHMVUnifiedTrainer instead.",
                DeprecationWarning,
                stacklevel=2
            )
            return self.new_class(*args, **kwargs)
    
    # Provide deprecated aliases for backward compatibility
    FHMVTrainer = DeprecatedImport(FHMVUnifiedTrainer, 'FHMVTrainer')
    AdvancedFHMVTrainingPipeline = DeprecatedImport(FHMVUnifiedTrainer, 'AdvancedFHMVTrainingPipeline')
    LegacyFHMVTrainingPipeline = DeprecatedImport(FHMVUnifiedTrainer, 'LegacyFHMVTrainingPipeline')
    
    # Add deprecated names to __all__ for compatibility
    __all__.extend(['FHMVTrainer', 'AdvancedFHMVTrainingPipeline', 'LegacyFHMVTrainingPipeline'])

except ImportError as e:
    # Allow importing individual modules even if dependencies are missing
    import warnings
    warnings.warn(f"Some modeling components could not be imported: {e}", ImportWarning)
    __all__ = []