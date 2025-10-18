"""
Feature Engineering Module

Pure feature engineering logic separated from pipeline orchestration.
Contains all feature calculation classes and algorithms.
"""

# Import base class
from .base import BaseAdvancedFeature

# Import RPN features
from .rpn_features import (
    CWTDetrendingFeature,
    KalmanFilteringFeature, 
    EMAFeature,
    RPNExtremeFeature,
    CorrelationAnalysisFeature,
    RPNCalculationFeature
)

# Import binning features  
from .binning_features import (
    KMeansBinningFeature,
    BinMomentumFeature, 
    BinAnalysisFeature
)

# Import dominance features
from .dominance_features import (
    DominanceCalculationFeature,
    DominanceStatusFeature,
    DominanceClassificationFeature,
    MarketRegimeFeature
)

# Import signal features
from .signal_features import (
    BetaCalculationFeature,
    CeilingBottomFeature,
    ReversalSignalFeature,
    SignalGenerationFeature,
    SignalAnalysisFeature
)

# Import advanced features
from .momentum import (
    ROCDynamicsFeature,
    MomentumIndicatorsFeature,
    MACDFeature
)

from .advanced_statistical_features import (
    SpikeRatioFeature,
    KalmanSlopeFeature, 
    StatisticalMomentsFeature
)

from .volatility import (
    AdaptiveVolatilityFeature,
    KAMAFeature,
    GARCHVolatilityFeature
)

# Import transfer volume features
from .transfer_volume_features import TransferVolumeFeature

# Import configuration
from .config import COLORS, CHART_STYLE

__version__ = "1.0.0"
__all__ = [
    # Base
    "BaseAdvancedFeature",
    
    # RPN Features
    "CWTDetrendingFeature",
    "KalmanFilteringFeature", 
    "EMAFeature",
    "RPNExtremeFeature",
    "CorrelationAnalysisFeature",
    "RPNCalculationFeature",
    
    # Binning Features
    "KMeansBinningFeature",
    "BinMomentumFeature", 
    "BinAnalysisFeature",
    
    # Dominance Features
    "DominanceCalculationFeature",
    "DominanceStatusFeature",
    "DominanceClassificationFeature",
    "MarketRegimeFeature",
    
    # Signal Features
    "BetaCalculationFeature",
    "CeilingBottomFeature",
    "ReversalSignalFeature",
    "SignalGenerationFeature",
    "SignalAnalysisFeature",
    
    # Advanced Features
    "ROCDynamicsFeature",
    "MomentumIndicatorsFeature",
    "MACDFeature",
    "SpikeRatioFeature",
    "KalmanSlopeFeature", 
    "StatisticalMomentsFeature",
    "AdaptiveVolatilityFeature",
    "KAMAFeature",
    "GARCHVolatilityFeature",
    
    # Transfer Volume Features
    "TransferVolumeFeature",
    
    # Configuration
    "COLORS",
    "CHART_STYLE"
]