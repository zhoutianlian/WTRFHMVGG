#!/usr/bin/env python3
"""
FHMV Test Configuration System
==============================

Centralized configuration management for FHMV test suite.
Provides test parameters, data scenarios, and environment-specific settings.

Author: FHMV Development Team
"""

import os
import yaml
from typing import Dict, List, Any, Optional
from pathlib import Path
from dataclasses import dataclass, field


@dataclass
class DataScenarioConfig:
    """Configuration for synthetic data scenarios."""
    name: str
    description: str
    n_samples: int
    regime_distribution: Dict[str, float]
    noise_level: float = 0.1
    feature_correlations: Dict[str, float] = field(default_factory=dict)
    temporal_pattern: str = 'random'  # 'random', 'cyclic', 'trending'
    volatility_profile: str = 'normal'  # 'normal', 'high', 'low', 'variable'


@dataclass
class TrainingTestConfig:
    """Configuration for training tests."""
    max_iterations: int
    convergence_tolerance: float
    num_random_starts: int
    validation_split: float
    min_quality_score: float
    timeout_seconds: int


@dataclass
class PerformanceConfig:
    """Configuration for performance benchmarks."""
    data_sizes: List[int]
    time_limits: Dict[str, float]  # operation -> max_seconds
    memory_limits: Dict[str, int]  # operation -> max_mb
    repetitions: int


class TestConfig:
    """Centralized test configuration manager."""

    # Default test parameters
    DEFAULT_CONFIGS = {
        'quick': {
            'description': 'Quick 5-minute test suite',
            'data_scenarios': ['small_normal', 'small_volatile'],
            'training': {
                'max_iterations': 10,
                'convergence_tolerance': 1e-3,
                'num_random_starts': 2,
                'validation_split': 0.2,
                'min_quality_score': 60,
                'timeout_seconds': 60
            },
            'performance': {
                'data_sizes': [100, 500],
                'time_limits': {'training': 30, 'prediction': 1},
                'memory_limits': {'training': 500, 'prediction': 100},
                'repetitions': 3
            }
        },
        'full': {
            'description': 'Comprehensive test suite',
            'data_scenarios': ['normal', 'volatile', 'trending', 'crisis', 'mixed'],
            'training': {
                'max_iterations': 50,
                'convergence_tolerance': 1e-4,
                'num_random_starts': 3,
                'validation_split': 0.3,
                'min_quality_score': 70,
                'timeout_seconds': 300
            },
            'performance': {
                'data_sizes': [100, 500, 1000, 5000],
                'time_limits': {'training': 120, 'prediction': 5},
                'memory_limits': {'training': 2000, 'prediction': 500},
                'repetitions': 5
            }
        },
        'stress': {
            'description': 'Stress testing configuration',
            'data_scenarios': ['extreme_volatile', 'regime_shifts', 'noisy', 'sparse'],
            'training': {
                'max_iterations': 100,
                'convergence_tolerance': 1e-5,
                'num_random_starts': 5,
                'validation_split': 0.2,
                'min_quality_score': 50,
                'timeout_seconds': 600
            },
            'performance': {
                'data_sizes': [10000, 50000],
                'time_limits': {'training': 600, 'prediction': 10},
                'memory_limits': {'training': 8000, 'prediction': 2000},
                'repetitions': 3
            }
        },
        'benchmark': {
            'description': 'Performance benchmarking configuration',
            'data_scenarios': ['benchmark_normal'],
            'training': {
                'max_iterations': 30,
                'convergence_tolerance': 1e-4,
                'num_random_starts': 3,
                'validation_split': 0.2,
                'min_quality_score': 65,
                'timeout_seconds': 180
            },
            'performance': {
                'data_sizes': [100, 250, 500, 1000, 2500, 5000, 10000],
                'time_limits': {'training': 300, 'prediction': 10},
                'memory_limits': {'training': 4000, 'prediction': 1000},
                'repetitions': 10
            }
        }
    }

    # Data scenario definitions
    DATA_SCENARIOS = {
        # Small scenarios for quick testing
        'small_normal': DataScenarioConfig(
            name='small_normal',
            description='Small normal market scenario',
            n_samples=100,
            regime_distribution={'ST': 0.3, 'VT': 0.2, 'RC': 0.2, 'RHA': 0.1, 'HPEM': 0.1, 'AMB': 0.1},
            noise_level=0.1,
            temporal_pattern='random',
            volatility_profile='normal'
        ),
        'small_volatile': DataScenarioConfig(
            name='small_volatile',
            description='Small volatile market scenario',
            n_samples=100,
            regime_distribution={'ST': 0.1, 'VT': 0.4, 'RC': 0.1, 'RHA': 0.2, 'HPEM': 0.2, 'AMB': 0.0},
            noise_level=0.2,
            temporal_pattern='random',
            volatility_profile='high'
        ),

        # Normal scenarios
        'normal': DataScenarioConfig(
            name='normal',
            description='Normal market conditions',
            n_samples=1000,
            regime_distribution={'ST': 0.3, 'VT': 0.2, 'RC': 0.2, 'RHA': 0.15, 'HPEM': 0.1, 'AMB': 0.05},
            noise_level=0.1,
            temporal_pattern='random',
            volatility_profile='normal'
        ),
        'volatile': DataScenarioConfig(
            name='volatile',
            description='High volatility market',
            n_samples=1000,
            regime_distribution={'ST': 0.1, 'VT': 0.35, 'RC': 0.15, 'RHA': 0.2, 'HPEM': 0.15, 'AMB': 0.05},
            noise_level=0.15,
            temporal_pattern='random',
            volatility_profile='high'
        ),
        'trending': DataScenarioConfig(
            name='trending',
            description='Trending market with persistence',
            n_samples=1000,
            regime_distribution={'ST': 0.5, 'VT': 0.1, 'RC': 0.2, 'RHA': 0.1, 'HPEM': 0.05, 'AMB': 0.05},
            noise_level=0.08,
            temporal_pattern='trending',
            volatility_profile='low'
        ),
        'crisis': DataScenarioConfig(
            name='crisis',
            description='Crisis/crash scenario',
            n_samples=1000,
            regime_distribution={'ST': 0.05, 'VT': 0.25, 'RC': 0.1, 'RHA': 0.3, 'HPEM': 0.25, 'AMB': 0.05},
            noise_level=0.25,
            temporal_pattern='random',
            volatility_profile='variable'
        ),
        'mixed': DataScenarioConfig(
            name='mixed',
            description='Mixed market conditions',
            n_samples=1000,
            regime_distribution={'ST': 0.2, 'VT': 0.2, 'RC': 0.2, 'RHA': 0.15, 'HPEM': 0.15, 'AMB': 0.1},
            noise_level=0.12,
            temporal_pattern='cyclic',
            volatility_profile='normal'
        ),

        # Stress test scenarios
        'extreme_volatile': DataScenarioConfig(
            name='extreme_volatile',
            description='Extreme volatility stress test',
            n_samples=5000,
            regime_distribution={'ST': 0.02, 'VT': 0.4, 'RC': 0.08, 'RHA': 0.25, 'HPEM': 0.25, 'AMB': 0.0},
            noise_level=0.5,
            temporal_pattern='random',
            volatility_profile='variable'
        ),
        'regime_shifts': DataScenarioConfig(
            name='regime_shifts',
            description='Rapid regime transitions',
            n_samples=5000,
            regime_distribution={'ST': 0.17, 'VT': 0.17, 'RC': 0.16, 'RHA': 0.17, 'HPEM': 0.17, 'AMB': 0.16},
            noise_level=0.2,
            temporal_pattern='random',
            volatility_profile='high'
        ),
        'noisy': DataScenarioConfig(
            name='noisy',
            description='High noise stress test',
            n_samples=5000,
            regime_distribution={'ST': 0.2, 'VT': 0.2, 'RC': 0.2, 'RHA': 0.2, 'HPEM': 0.15, 'AMB': 0.05},
            noise_level=1.0,
            temporal_pattern='random',
            volatility_profile='high'
        ),
        'sparse': DataScenarioConfig(
            name='sparse',
            description='Sparse regime representation',
            n_samples=5000,
            regime_distribution={'ST': 0.7, 'VT': 0.05, 'RC': 0.15, 'RHA': 0.05, 'HPEM': 0.03, 'AMB': 0.02},
            noise_level=0.15,
            temporal_pattern='trending',
            volatility_profile='low'
        ),

        # Benchmark scenario
        'benchmark_normal': DataScenarioConfig(
            name='benchmark_normal',
            description='Standardized benchmark scenario',
            n_samples=1000,
            regime_distribution={'ST': 0.25, 'VT': 0.2, 'RC': 0.2, 'RHA': 0.15, 'HPEM': 0.15, 'AMB': 0.05},
            noise_level=0.1,
            temporal_pattern='random',
            volatility_profile='normal'
        )
    }

    def __init__(self, config_name: str = 'full',
                 custom_config_path: Optional[str] = None):
        """
        Initialize test configuration.

        Args:
            config_name: Configuration name ('quick', 'full', 'stress', 'benchmark')
            custom_config_path: Path to custom configuration file
        """
        self.config_name = config_name
        self.custom_config_path = custom_config_path

        # Load configuration
        if custom_config_path and os.path.exists(custom_config_path):
            self.config = self._load_custom_config(custom_config_path)
        else:
            self.config = self.DEFAULT_CONFIGS.get(config_name, self.DEFAULT_CONFIGS['full'])

        # Initialize components
        self.data_scenarios = self._load_data_scenarios()
        self.training_config = TrainingTestConfig(**self.config['training'])
        self.performance_config = PerformanceConfig(**self.config['performance'])

    def _load_custom_config(self, config_path: str) -> Dict[str, Any]:
        """Load custom configuration from YAML file."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)

    def _load_data_scenarios(self) -> List[DataScenarioConfig]:
        """Load data scenarios for this configuration."""
        scenario_names = self.config.get('data_scenarios', [])
        scenarios = []

        for name in scenario_names:
            if name in self.DATA_SCENARIOS:
                scenarios.append(self.DATA_SCENARIOS[name])
            else:
                print(f"⚠️ Unknown data scenario: {name}")

        return scenarios

    def get_test_data_params(self, scenario_name: str) -> Dict[str, Any]:
        """Get parameters for synthetic data generation."""
        scenario = self.DATA_SCENARIOS.get(scenario_name)
        if not scenario:
            raise ValueError(f"Unknown scenario: {scenario_name}")

        return {
            'n_samples': scenario.n_samples,
            'regime_distribution': scenario.regime_distribution,
            'noise_level': scenario.noise_level,
            'temporal_pattern': scenario.temporal_pattern,
            'volatility_profile': scenario.volatility_profile,
            'feature_correlations': scenario.feature_correlations
        }

    def get_training_params(self) -> Dict[str, Any]:
        """Get training test parameters."""
        return {
            'max_iterations': self.training_config.max_iterations,
            'convergence_tolerance': self.training_config.convergence_tolerance,
            'num_random_starts': self.training_config.num_random_starts,
            'validation_split': self.training_config.validation_split,
            'min_quality_score': self.training_config.min_quality_score,
            'timeout_seconds': self.training_config.timeout_seconds
        }

    def get_performance_params(self) -> Dict[str, Any]:
        """Get performance test parameters."""
        return {
            'data_sizes': self.performance_config.data_sizes,
            'time_limits': self.performance_config.time_limits,
            'memory_limits': self.performance_config.memory_limits,
            'repetitions': self.performance_config.repetitions
        }

    def save_config(self, output_path: str):
        """Save current configuration to file."""
        config_dict = {
            'name': self.config_name,
            'config': self.config,
            'data_scenarios': [
                {
                    'name': s.name,
                    'description': s.description,
                    'n_samples': s.n_samples,
                    'regime_distribution': s.regime_distribution,
                    'noise_level': s.noise_level,
                    'temporal_pattern': s.temporal_pattern,
                    'volatility_profile': s.volatility_profile
                }
                for s in self.data_scenarios
            ]
        }

        with open(output_path, 'w') as f:
            yaml.dump(config_dict, f, default_flow_style=False)

    @classmethod
    def create_custom_config(cls, name: str, description: str,
                           data_scenarios: List[str],
                           training_params: Dict[str, Any],
                           performance_params: Dict[str, Any]) -> 'TestConfig':
        """Create a custom test configuration."""
        custom_config = {
            'description': description,
            'data_scenarios': data_scenarios,
            'training': training_params,
            'performance': performance_params
        }

        # Create instance with custom config
        instance = cls.__new__(cls)
        instance.config_name = name
        instance.custom_config_path = None
        instance.config = custom_config
        instance.data_scenarios = instance._load_data_scenarios()
        instance.training_config = TrainingTestConfig(**training_params)
        instance.performance_config = PerformanceConfig(**performance_params)

        return instance