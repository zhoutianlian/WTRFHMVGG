"""
Base Feature Classes
===================

Provides the foundation for all feature calculations and management
in the BTC quantitative trading dashboard.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional, Tuple, Union
from datetime import datetime
import pandas as pd
import numpy as np
from dataclasses import dataclass
from enum import Enum

from ...utils.logging import get_logger

class FeatureCategory(Enum):
    """Feature categories for organization"""
    RPN = "rpn"
    BINNING = "binning" 
    DOMINANCE = "dominance"
    SIGNALS = "signals"
    ADVANCED = "advanced"
    TRANSFER_VOLUME = "transfer_volume"

class FeaturePriority(Enum):
    """Feature calculation priority levels"""
    PRIORITY_0 = 0  # Base features (RPN)
    PRIORITY_1 = 1  # Classification features (Binning)
    PRIORITY_2 = 2  # Market analysis features (Dominance)
    PRIORITY_3 = 3  # Signal generation features
    PRIORITY_4 = 4  # Advanced technical features
    PRIORITY_5 = 5  # Extended analysis features
    PRIORITY_10 = 10  # External data features (Transfer Volume)

@dataclass
class FeatureMetadata:
    """Metadata for feature descriptions and configuration"""
    name: str
    description: str
    category: FeatureCategory
    priority: FeaturePriority
    required_columns: List[str]
    output_columns: List[str]
    parameters: Dict[str, Any]
    dependencies: List[str] = None
    
    def __post_init__(self):
        if self.dependencies is None:
            self.dependencies = []

class BaseFeature(ABC):
    """
    Abstract base class for all feature calculations
    """
    
    def __init__(self, metadata: FeatureMetadata):
        """
        Initialize base feature
        
        Args:
            metadata: Feature metadata and configuration
        """
        self.metadata = metadata
        self.logger = get_logger('features')
        self._is_calculated = False
        self._last_calculation_time = None
    
    @property
    def name(self) -> str:
        """Feature name"""
        return self.metadata.name
    
    @property
    def category(self) -> FeatureCategory:
        """Feature category"""
        return self.metadata.category
    
    @property
    def priority(self) -> FeaturePriority:
        """Feature priority"""
        return self.metadata.priority
    
    @property
    def required_columns(self) -> List[str]:
        """Required input columns"""
        return self.metadata.required_columns
    
    @property
    def output_columns(self) -> List[str]:
        """Output columns produced by this feature"""
        return self.metadata.output_columns
    
    @property
    def dependencies(self) -> List[str]:
        """Feature dependencies"""
        return self.metadata.dependencies
    
    def validate_input_data(self, data: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate input data for feature calculation
        
        Args:
            data: Input dataframe
            
        Returns:
            Tuple of (is_valid, missing_columns)
        """
        missing_columns = []
        for col in self.required_columns:
            if col not in data.columns:
                missing_columns.append(col)
        
        return len(missing_columns) == 0, missing_columns
    
    def validate_output_data(self, data: pd.DataFrame) -> Tuple[bool, List[str]]:
        """
        Validate output data after feature calculation
        
        Args:
            data: Output dataframe
            
        Returns:
            Tuple of (is_valid, issues)
        """
        issues = []
        
        # Check if required output columns exist
        for col in self.output_columns:
            if col not in data.columns:
                issues.append(f"Missing output column: {col}")
        
        # Check for excessive NaN values
        for col in self.output_columns:
            if col in data.columns:
                nan_ratio = data[col].isnull().sum() / len(data)
                if nan_ratio > 0.5:  # More than 50% NaN
                    issues.append(f"High NaN ratio ({nan_ratio:.2%}) in {col}")
        
        return len(issues) == 0, issues
    
    @abstractmethod
    def calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate feature values
        
        Args:
            data: Input dataframe with required columns
            
        Returns:
            Dataframe with calculated feature columns added
        """
        pass
    
    def calculate_with_validation(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate feature with input/output validation and logging
        
        Args:
            data: Input dataframe
            
        Returns:
            Dataframe with calculated features
            
        Raises:
            ValueError: If input validation fails
        """
        start_time = datetime.now()
        
        # Input validation
        is_valid, missing_cols = self.validate_input_data(data)
        if not is_valid:
            error_msg = f"Missing required columns for {self.name}: {missing_cols}"
            self.logger.error(error_msg, extra={
                'category': 'features',
                'component': 'feature_calculation',
                'feature_name': self.name,
                'error_type': 'input_validation',
                'missing_columns': missing_cols
            })
            raise ValueError(error_msg)
        
        # Calculate features
        try:
            result_data = self.calculate(data)
            
            # Output validation
            is_valid, issues = self.validate_output_data(result_data)
            if not is_valid:
                self.logger.warning(
                    f"Output validation issues for {self.name}: {issues}",
                    extra={
                        'category': 'features',
                        'component': 'feature_calculation',
                        'feature_name': self.name,
                        'validation_issues': issues
                    }
                )
            
            # Success logging
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            self.logger.info(
                f"Feature {self.name} calculated successfully",
                extra={
                    'category': 'features',
                    'component': 'feature_calculation',
                    'feature_name': self.name,
                    'data_points': len(result_data),
                    'duration_ms': duration_ms,
                    'success': True
                }
            )
            
            self._is_calculated = True
            self._last_calculation_time = datetime.now()
            
            return result_data
            
        except Exception as e:
            duration_ms = (datetime.now() - start_time).total_seconds() * 1000
            self.logger.error(
                f"Feature {self.name} calculation failed: {str(e)}",
                extra={
                    'category': 'features',
                    'component': 'feature_calculation',
                    'feature_name': self.name,
                    'duration_ms': duration_ms,
                    'success': False,
                    'error': str(e)
                }
            )
            raise
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get comprehensive feature information
        
        Returns:
            Dictionary with feature metadata and status
        """
        return {
            'name': self.name,
            'description': self.metadata.description,
            'category': self.category.value,
            'priority': self.priority.value,
            'required_columns': self.required_columns,
            'output_columns': self.output_columns,
            'dependencies': self.dependencies,
            'parameters': self.metadata.parameters,
            'is_calculated': self._is_calculated,
            'last_calculation': self._last_calculation_time.isoformat() if self._last_calculation_time else None
        }

class FeatureGroup(ABC):
    """
    Abstract base class for groups of related features
    """
    
    def __init__(self, category: FeatureCategory):
        """
        Initialize feature group
        
        Args:
            category: Feature category for this group
        """
        self.category = category
        self.features: Dict[str, BaseFeature] = {}
        self.logger = get_logger('features')
    
    def add_feature(self, feature: BaseFeature):
        """
        Add a feature to this group
        
        Args:
            feature: Feature instance to add
        """
        if feature.category != self.category:
            raise ValueError(f"Feature category mismatch: {feature.category} != {self.category}")
        
        self.features[feature.name] = feature
        self.logger.debug(f"Added feature {feature.name} to {self.category.value} group")
    
    def get_feature(self, name: str) -> Optional[BaseFeature]:
        """
        Get feature by name
        
        Args:
            name: Feature name
            
        Returns:
            Feature instance or None if not found
        """
        return self.features.get(name)
    
    def list_features(self) -> List[str]:
        """
        Get list of feature names in this group
        
        Returns:
            List of feature names
        """
        return list(self.features.keys())
    
    def calculate_all_features(self, data: pd.DataFrame, 
                              feature_subset: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Calculate all features in this group
        
        Args:
            data: Input dataframe
            feature_subset: Optional list of specific features to calculate
            
        Returns:
            Dataframe with all calculated features
        """
        result_data = data.copy()
        
        features_to_calculate = feature_subset or list(self.features.keys())
        
        # Sort features by priority
        sorted_features = sorted(
            [self.features[name] for name in features_to_calculate if name in self.features],
            key=lambda f: f.priority.value
        )
        
        for feature in sorted_features:
            try:
                result_data = feature.calculate_with_validation(result_data)
            except Exception as e:
                self.logger.error(f"Failed to calculate feature {feature.name}: {str(e)}")
                # Continue with other features
                continue
        
        return result_data
    
    def get_execution_order(self, feature_names: Optional[List[str]] = None) -> List[str]:
        """
        Get optimal execution order for features based on dependencies
        
        Args:
            feature_names: Optional list of specific features
            
        Returns:
            Ordered list of feature names
        """
        if feature_names is None:
            feature_names = list(self.features.keys())
        
        # Simple priority-based ordering for now
        # TODO: Implement proper dependency graph resolution
        available_features = [
            self.features[name] for name in feature_names 
            if name in self.features
        ]
        
        sorted_features = sorted(available_features, key=lambda f: f.priority.value)
        return [f.name for f in sorted_features]

class SimpleFeature(BaseFeature):
    """
    Simple feature implementation for basic calculations
    """
    
    def __init__(self, name: str, description: str, category: FeatureCategory,
                 priority: FeaturePriority, required_columns: List[str],
                 output_columns: List[str], calculation_func: callable,
                 parameters: Optional[Dict[str, Any]] = None):
        """
        Initialize simple feature with calculation function
        
        Args:
            name: Feature name
            description: Feature description
            category: Feature category
            priority: Feature priority
            required_columns: Required input columns
            output_columns: Output columns
            calculation_func: Function that performs the calculation
            parameters: Optional parameters
        """
        metadata = FeatureMetadata(
            name=name,
            description=description,
            category=category,
            priority=priority,
            required_columns=required_columns,
            output_columns=output_columns,
            parameters=parameters or {}
        )
        super().__init__(metadata)
        self.calculation_func = calculation_func
    
    def calculate(self, data: pd.DataFrame) -> pd.DataFrame:
        """Calculate feature using the provided function"""
        return self.calculation_func(data, **self.metadata.parameters)