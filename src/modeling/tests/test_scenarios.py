#!/usr/bin/env python3
"""
FHMV Advanced Test Scenarios
============================

Advanced synthetic data scenarios for comprehensive FHMV testing.
Provides realistic market scenarios, regime patterns, and stress conditions.

Author: FHMV Development Team
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime, timedelta
import sys
from pathlib import Path

# Add project root to path
current_dir = Path(__file__).parent
project_root = current_dir.parent.parent.parent
sys.path.insert(0, str(project_root))

from modeling.synthetic_data_generator import FHMVSyntheticDataGenerator
from modeling.tests.test_config import TestConfig


class AdvancedTestScenarios:
    """Advanced test scenarios for FHMV model testing."""

    def __init__(self, random_seed: int = 42):
        """Initialize advanced test scenarios."""
        self.random_seed = random_seed
        self.base_generator = FHMVSyntheticDataGenerator(random_seed)
        self.test_config = TestConfig()

    def generate_market_crash_scenario(self, n_samples: int = 1000,
                                     crash_start: float = 0.3,
                                     crash_duration: float = 0.2) -> pd.DataFrame:
        """
        Generate market crash scenario with specific regime patterns.

        Args:
            n_samples: Total number of samples
            crash_start: Fraction of samples before crash starts
            crash_duration: Fraction of samples for crash duration
        """
        # Calculate sample indices
        pre_crash = int(n_samples * crash_start)
        crash = int(n_samples * crash_duration)
        post_crash = n_samples - pre_crash - crash

        # Generate different phases
        data_parts = []

        # Pre-crash: Normal/trending market
        pre_data = self.base_generator.generate_market_scenario('trending', pre_crash)
        data_parts.append(pre_data)

        # Crash phase: High volatility and extreme moves
        crash_data = self.base_generator.generate_market_scenario('crisis', crash)
        # Amplify negative movements
        for feature in ['RoC', 'T', 'Delta']:
            if feature in crash_data.columns:
                crash_data[feature] *= -2  # Amplify downward movements

        data_parts.append(crash_data)

        # Post-crash: Recovery or continued volatility
        post_data = self.base_generator.generate_market_scenario('volatile', post_crash)
        data_parts.append(post_data)

        # Combine all phases
        full_data = pd.concat(data_parts, ignore_index=True)

        # Ensure proper regime distribution during crash
        crash_mask = (full_data.index >= pre_crash) & (full_data.index < pre_crash + crash)
        full_data.loc[crash_mask, 'regime'] = np.random.choice([3, 4], size=crash_mask.sum(), p=[0.6, 0.4])

        # Add crash indicator
        full_data['is_crash'] = 0
        full_data.loc[crash_mask, 'is_crash'] = 1

        # Smooth transitions
        full_data = self._smooth_transitions(full_data)

        return full_data

    def generate_regime_cycle_scenario(self, n_samples: int = 1200,
                                     cycle_length: int = 200) -> pd.DataFrame:
        """
        Generate cyclic regime transitions for testing model's ability to capture patterns.

        Args:
            n_samples: Total number of samples
            cycle_length: Length of each regime cycle
        """
        num_cycles = n_samples // cycle_length
        regime_sequence = [0, 1, 2, 3, 4, 5]  # Complete regime cycle

        # Generate data with cyclic regimes
        data_parts = []

        for cycle in range(num_cycles):
            for i, regime in enumerate(regime_sequence):
                segment_length = cycle_length // len(regime_sequence)
                if i == len(regime_sequence) - 1:  # Last segment gets remaining samples
                    segment_length = cycle_length - (len(regime_sequence) - 1) * segment_length

                # Generate segment with specific regime tendency
                segment_data = self._generate_regime_specific_data(regime, segment_length)
                data_parts.append(segment_data)

        # Handle remaining samples
        remaining = n_samples - len(pd.concat(data_parts))
        if remaining > 0:
            extra_data = self.base_generator.generate_market_scenario('normal', remaining)
            data_parts.append(extra_data)

        # Combine all data
        full_data = pd.concat(data_parts, ignore_index=True)
        full_data['cycle_position'] = np.arange(n_samples) % cycle_length / cycle_length

        return full_data[:n_samples]

    def generate_feature_correlation_scenario(self, n_samples: int = 1000,
                                           correlation_matrix: Optional[np.ndarray] = None) -> pd.DataFrame:
        """
        Generate data with specific feature correlations for testing.

        Args:
            n_samples: Number of samples
            correlation_matrix: Desired correlation matrix for features
        """
        num_features = len(self.base_generator.feature_names)

        # Default correlation matrix if not provided
        if correlation_matrix is None:
            # Create block correlation structure
            correlation_matrix = np.eye(num_features)
            # Add some correlations
            correlation_matrix[0:3, 0:3] = 0.8  # First 3 features highly correlated
            correlation_matrix[3:6, 3:6] = 0.6  # Next 3 moderately correlated
            np.fill_diagonal(correlation_matrix, 1.0)

        # Generate correlated normal data
        mean = np.zeros(num_features)
        correlated_data = np.random.multivariate_normal(mean, correlation_matrix, n_samples)

        # Transform to realistic ranges for each feature
        df = pd.DataFrame(correlated_data, columns=self.base_generator.feature_names)

        # Apply feature-specific transformations
        df['Vol'] = np.abs(df['Vol']) * 0.3 + 0.1  # Volatility always positive
        df['P'] = 100 * np.exp(df['P'] * 0.1)  # Price always positive
        df['RoC2'] = df['RoC'] ** 2  # Ensure RoC2 is RoC squared

        # Add regime based on feature patterns
        df['regime'] = self._assign_regimes_by_features(df)

        # Add standard columns
        df['timestamp'] = pd.date_range(start=datetime.now(), periods=n_samples, freq='H')
        df['scenario'] = 'correlated_features'

        return df

    def generate_sparse_regime_scenario(self, n_samples: int = 1000,
                                      dominant_regime: int = 0,
                                      dominant_ratio: float = 0.8) -> pd.DataFrame:
        """
        Generate scenario with one dominant regime for testing model robustness.

        Args:
            n_samples: Number of samples
            dominant_regime: The regime that dominates
            dominant_ratio: Fraction of samples in dominant regime
        """
        # Generate base data
        data = self.base_generator.generate_market_scenario('normal', n_samples)

        # Reassign regimes with sparse distribution
        dominant_count = int(n_samples * dominant_ratio)
        other_count = n_samples - dominant_count

        # Create regime array
        regimes = np.array([dominant_regime] * dominant_count)

        # Add other regimes
        other_regimes = [r for r in range(6) if r != dominant_regime]
        other_regime_samples = np.random.choice(other_regimes, other_count)
        regimes = np.concatenate([regimes, other_regime_samples])

        # Shuffle and assign
        np.random.shuffle(regimes)
        data['regime'] = regimes

        # Adjust features to match dominant regime characteristics
        data = self._adjust_features_for_regime(data, dominant_regime)

        return data

    def generate_missing_data_scenario(self, n_samples: int = 1000,
                                     missing_ratio: float = 0.1,
                                     missing_pattern: str = 'random') -> pd.DataFrame:
        """
        Generate scenario with missing data patterns.

        Args:
            n_samples: Number of samples
            missing_ratio: Fraction of data to be missing
            missing_pattern: 'random', 'systematic', or 'burst'
        """
        # Generate complete data
        data = self.base_generator.generate_market_scenario('normal', n_samples)

        # Create missing data mask
        if missing_pattern == 'random':
            # Random missing data
            mask = np.random.random((n_samples, len(self.base_generator.feature_names))) < missing_ratio

        elif missing_pattern == 'systematic':
            # Systematic missing (e.g., every nth observation)
            mask = np.zeros((n_samples, len(self.base_generator.feature_names)), dtype=bool)
            step = int(1 / missing_ratio)
            mask[::step, :] = True

        elif missing_pattern == 'burst':
            # Burst missing (consecutive missing values)
            mask = np.zeros((n_samples, len(self.base_generator.feature_names)), dtype=bool)
            burst_length = int(n_samples * missing_ratio / 5)  # 5 bursts
            for _ in range(5):
                start = np.random.randint(0, n_samples - burst_length)
                mask[start:start + burst_length, :] = True

        # Apply missing data
        for i, feature in enumerate(self.base_generator.feature_names):
            data.loc[mask[:, i], feature] = np.nan

        # Add missing data indicator
        data['has_missing'] = mask.any(axis=1).astype(int)

        return data

    def generate_extreme_outlier_scenario(self, n_samples: int = 1000,
                                        outlier_ratio: float = 0.05,
                                        outlier_magnitude: float = 10) -> pd.DataFrame:
        """
        Generate scenario with extreme outliers for robustness testing.

        Args:
            n_samples: Number of samples
            outlier_ratio: Fraction of outliers
            outlier_magnitude: Standard deviations for outlier values
        """
        # Generate base data
        data = self.base_generator.generate_market_scenario('normal', n_samples)

        # Add outliers
        num_outliers = int(n_samples * outlier_ratio)
        outlier_indices = np.random.choice(n_samples, num_outliers, replace=False)

        for feature in self.base_generator.feature_names:
            if feature in ['Vol', 'RoC', 'Delta']:  # Features prone to outliers
                # Calculate feature statistics
                mean = data[feature].mean()
                std = data[feature].std()

                # Create outliers
                outlier_values = mean + np.random.choice([-1, 1], num_outliers) * outlier_magnitude * std
                data.loc[outlier_indices, feature] = outlier_values

        # Mark outlier samples
        data['is_outlier'] = 0
        data.loc[outlier_indices, 'is_outlier'] = 1

        return data

    def generate_regime_persistence_scenario(self, n_samples: int = 1000,
                                           min_persistence: int = 50,
                                           max_persistence: int = 200) -> pd.DataFrame:
        """
        Generate scenario with controlled regime persistence for testing.

        Args:
            n_samples: Number of samples
            min_persistence: Minimum samples per regime
            max_persistence: Maximum samples per regime
        """
        regimes = []
        current_pos = 0

        while current_pos < n_samples:
            # Choose regime
            regime = np.random.randint(0, 6)

            # Choose persistence length
            persistence = np.random.randint(min_persistence, max_persistence)

            # Don't exceed total samples
            persistence = min(persistence, n_samples - current_pos)

            # Add regime segment
            regimes.extend([regime] * persistence)
            current_pos += persistence

        # Generate data
        data = self.base_generator.generate_market_scenario('normal', n_samples)
        data['regime'] = regimes[:n_samples]

        # Adjust features for regime consistency
        for regime in range(6):
            mask = data['regime'] == regime
            data.loc[mask] = self._adjust_features_for_regime(data.loc[mask], regime)

        # Add persistence metrics
        data['regime_duration'] = self._calculate_regime_duration(data['regime'].values)

        return data

    def generate_multi_timeframe_scenario(self, n_samples: int = 1000) -> Dict[str, pd.DataFrame]:
        """
        Generate data at multiple timeframes for testing.

        Returns:
            Dictionary with timeframe -> data mapping
        """
        # Base hourly data
        hourly_data = self.base_generator.generate_market_scenario('normal', n_samples * 24)

        # Aggregate to different timeframes
        timeframes = {
            '1H': hourly_data,
            '4H': self._aggregate_to_timeframe(hourly_data, 4),
            '1D': self._aggregate_to_timeframe(hourly_data, 24),
            '1W': self._aggregate_to_timeframe(hourly_data, 24 * 7)
        }

        return timeframes

    # Helper methods
    def _generate_regime_specific_data(self, regime: int, n_samples: int) -> pd.DataFrame:
        """Generate data with specific regime characteristics."""
        # Map regimes to scenarios
        regime_scenario_map = {
            0: 'trending',    # ST - Stable Trend
            1: 'volatile',    # VT - Volatile Trend
            2: 'sideways',    # RC - Range Consolidation
            3: 'volatile',    # RHA - Reversal/High Absorption
            4: 'crisis',      # HPEM - High Pressure/Extreme Move
            5: 'normal'       # AMB - Ambiguous
        }

        scenario = regime_scenario_map.get(regime, 'normal')
        data = self.base_generator.generate_market_scenario(scenario, n_samples)

        # Force specific regime
        data['regime'] = regime

        return data

    def _smooth_transitions(self, data: pd.DataFrame, window: int = 10) -> pd.DataFrame:
        """Smooth feature transitions between regime changes."""
        features = self.base_generator.feature_names

        for feature in features:
            if feature in data.columns:
                data[feature] = data[feature].rolling(window=window, center=True).mean().fillna(data[feature])

        return data

    def _assign_regimes_by_features(self, df: pd.DataFrame) -> np.ndarray:
        """Assign regimes based on feature patterns."""
        regimes = np.zeros(len(df), dtype=int)

        # Simple rule-based assignment
        high_vol = df['Vol'] > df['Vol'].quantile(0.7)
        trending = abs(df['T']) > df['T'].abs().quantile(0.7)
        reversing = abs(df['Delta']) > df['Delta'].abs().quantile(0.7)

        # Assign regimes
        regimes[trending & ~high_vol] = 0  # ST
        regimes[trending & high_vol] = 1   # VT
        regimes[~trending & ~high_vol] = 2 # RC
        regimes[reversing] = 3              # RHA
        regimes[high_vol & reversing] = 4  # HPEM

        return regimes

    def _adjust_features_for_regime(self, data: pd.DataFrame, regime: int) -> pd.DataFrame:
        """Adjust features to match regime characteristics."""
        regime_adjustments = {
            0: {'Vol': 0.5, 'T': 2.0},      # ST - Low vol, strong trend
            1: {'Vol': 2.0, 'T': 1.5},      # VT - High vol, moderate trend
            2: {'Vol': 0.7, 'T': 0.3},      # RC - Low vol, low trend
            3: {'Vol': 1.5, 'Delta': 2.0},  # RHA - Moderate vol, high reversal
            4: {'Vol': 3.0, 'RoC': 2.0},    # HPEM - Extreme vol and movement
            5: {'Vol': 1.0, 'T': 1.0}       # AMB - Normal
        }

        adjustments = regime_adjustments.get(regime, {})

        for feature, factor in adjustments.items():
            if feature in data.columns:
                data[feature] *= factor

        return data

    def _calculate_regime_duration(self, regimes: np.ndarray) -> np.ndarray:
        """Calculate duration of current regime for each sample."""
        duration = np.zeros_like(regimes)
        current_regime = regimes[0]
        current_duration = 1

        for i in range(len(regimes)):
            if regimes[i] == current_regime:
                duration[i] = current_duration
                current_duration += 1
            else:
                current_regime = regimes[i]
                current_duration = 1
                duration[i] = current_duration

        return duration

    def _aggregate_to_timeframe(self, data: pd.DataFrame, periods: int) -> pd.DataFrame:
        """Aggregate data to lower timeframe."""
        # Ensure we have enough data
        if len(data) < periods:
            return data

        # Calculate number of aggregated samples
        n_aggregated = len(data) // periods

        # Aggregation rules
        agg_rules = {
            'Vol': 'mean',
            'RoC': 'sum',
            'T': 'mean',
            'P': 'last',
            'regime': lambda x: x.mode()[0] if len(x.mode()) > 0 else x.iloc[0]
        }

        # Apply aggregation
        aggregated_data = []
        for i in range(n_aggregated):
            start_idx = i * periods
            end_idx = start_idx + periods
            segment = data.iloc[start_idx:end_idx]

            agg_row = {}
            for col in data.columns:
                if col in agg_rules:
                    agg_row[col] = segment[col].agg(agg_rules[col])
                elif col == 'timestamp':
                    agg_row[col] = segment[col].iloc[-1]
                else:
                    agg_row[col] = segment[col].mean()

            aggregated_data.append(agg_row)

        return pd.DataFrame(aggregated_data)


# Convenience functions for test usage
def generate_test_scenarios(config_name: str = 'full') -> Dict[str, pd.DataFrame]:
    """Generate all test scenarios based on configuration."""
    scenarios = AdvancedTestScenarios()
    test_config = TestConfig(config_name)

    generated_scenarios = {}

    for scenario_config in test_config.data_scenarios:
        if scenario_config.name == 'extreme_volatile':
            data = scenarios.generate_market_crash_scenario(scenario_config.n_samples)
        elif scenario_config.temporal_pattern == 'cyclic':
            data = scenarios.generate_regime_cycle_scenario(scenario_config.n_samples)
        else:
            # Use base generator for standard scenarios
            data = scenarios.base_generator.generate_market_scenario(
                scenario_config.volatility_profile,
                scenario_config.n_samples
            )

        generated_scenarios[scenario_config.name] = data

    return generated_scenarios


def generate_comprehensive_test_suite() -> Dict[str, pd.DataFrame]:
    """Generate comprehensive test suite with all scenario types."""
    scenarios = AdvancedTestScenarios()

    return {
        'market_crash': scenarios.generate_market_crash_scenario(1000),
        'regime_cycle': scenarios.generate_regime_cycle_scenario(1200),
        'correlated_features': scenarios.generate_feature_correlation_scenario(1000),
        'sparse_regime': scenarios.generate_sparse_regime_scenario(1000),
        'missing_data': scenarios.generate_missing_data_scenario(1000),
        'extreme_outliers': scenarios.generate_extreme_outlier_scenario(1000),
        'regime_persistence': scenarios.generate_regime_persistence_scenario(1000)
    }