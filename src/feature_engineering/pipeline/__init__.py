"""
Pipeline Module

Pipeline orchestration, registry management, and execution logic.
Separated from pure feature engineering for better organization.
"""

from .registry import (
    get_registry,
    ADVANCED_FEATURES_REGISTRY,
    list_available_features,
    get_feature_by_name,
    get_features_by_category,
    run_incremental_updates,
    export_features_to_csv,
    generate_feature_visualizations,
    FEATURE_DESCRIPTIONS
)

from .feature_pipeline import (
    FeatureEngineeringPipeline,
    FeatureEngineer  # Backward compatibility alias
)

__version__ = "1.0.0"
__all__ = [
    # Registry
    "get_registry",
    "ADVANCED_FEATURES_REGISTRY",
    "list_available_features",
    "get_feature_by_name", 
    "get_features_by_category",
    "run_incremental_updates",
    "export_features_to_csv",
    "generate_feature_visualizations",
    "FEATURE_DESCRIPTIONS",
    
    # Pipeline
    "FeatureEngineeringPipeline",
    "FeatureEngineer"
]