"""Feature engineering module for the BTC quantitative trading system."""

from .pipeline.standard_pipeline import FeatureEngineeringPipeline

# Backwards compatibility alias for older imports
FeatureEngineEngine = FeatureEngineeringPipeline

__all__ = [
    "FeatureEngineeringPipeline",
    "FeatureEngineEngine",
]
