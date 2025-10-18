#!/usr/bin/env python3
"""
FHMV Synthetic Data Generator
============================

Advanced synthetic data generation module for FHMV model testing.
Provides multiple market scenarios and regime patterns for comprehensive testing.

Features:
- Multiple market scenarios (trending, volatile, sideways, crisis)
- Regime-specific feature generation with realistic correlations
- Time-series persistence and autocorrelation
- Market microstructure simulation
- Noise injection and stress testing

Author: FHMV Development Team
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')


class FHMVSyntheticDataGenerator:
    """
    Advanced synthetic data generator for FHMV model testing.
    """
    
    def __init__(self, random_seed: int = 42):
        """
        Initialize synthetic data generator.
        
        Args:
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
        # FHMV feature names (standard set)
        self.feature_names = [
            'LM', 'SR', 'Abs', 'RoC', 'RoC2', 
            'P', 'T', 'Vol', 'RPN', 'Delta'
        ]
        
        # Regime names and characteristics
        self.regime_names = ['ST', 'VT', 'RC', 'RHA', 'HPEM', 'AMB']
        
        # Market scenario parameters
        self.market_scenarios = {
            'trending': {'volatility_multiplier': 1.0, 'trend_strength': 1.2, 'regime_persistence': 0.88},
            'volatile': {'volatility_multiplier': 2.5, 'trend_strength': 0.6, 'regime_persistence': 0.75},
            'sideways': {'volatility_multiplier': 0.7, 'trend_strength': 0.3, 'regime_persistence': 0.92},
            'crisis': {'volatility_multiplier': 4.0, 'trend_strength': 0.8, 'regime_persistence': 0.65},
            'recovery': {'volatility_multiplier': 1.8, 'trend_strength': 1.0, 'regime_persistence': 0.80},
            'normal': {'volatility_multiplier': 1.0, 'trend_strength': 0.8, 'regime_persistence': 0.85}
        }
        
        print(f"🎯 FHMV Synthetic Data Generator initialized (seed: {random_seed})")
    
    def generate_market_scenario(self, 
                                scenario: str = 'normal',
                                n_samples: int = 1000,
                                start_date: str = '2020-01-01',
                                freq: str = '1H') -> pd.DataFrame:
        """
        Generate synthetic data for a specific market scenario.
        
        Args:
            scenario: Market scenario type
            n_samples: Number of samples to generate
            start_date: Starting date for time series
            freq: Frequency of data points
            
        Returns:
            DataFrame with synthetic market data
        """
        if scenario not in self.market_scenarios:
            raise ValueError(f"Unknown scenario: {scenario}. Available: {list(self.market_scenarios.keys())}")
        
        params = self.market_scenarios[scenario]
        print(f"🔄 Generating {scenario} market scenario ({n_samples} samples)")
        
        # Generate regime sequence with scenario-specific persistence
        regimes = self._generate_regime_sequence(
            n_samples, 
            persistence=params['regime_persistence'],
            scenario=scenario
        )
        
        # Generate features based on regimes and scenario
        features_data = []
        market_state = self._initialize_market_state()
        
        for t in range(n_samples):
            regime = regimes[t]
            features = self._generate_scenario_features(
                regime, t, market_state, params, scenario
            )
            features_data.append(features)
            
            # Update market state for next iteration
            market_state = self._update_market_state(market_state, features, regime)
        
        # Create DataFrame
        df = pd.DataFrame(features_data, columns=self.feature_names)
        df['regime'] = regimes
        df['timestamp'] = pd.date_range(start=start_date, periods=n_samples, freq=freq)
        df['scenario'] = scenario
        
        # Add derived features
        df = self._add_derived_features(df)
        
        self._print_scenario_summary(df, scenario)
        return df
    
    def generate_stress_test_data(self, 
                                 base_scenario: str = 'normal',
                                 n_samples: int = 500,
                                 noise_levels: List[float] = [0.1, 0.5, 1.0, 2.0]) -> Dict[str, pd.DataFrame]:
        """
        Generate stress test data with different noise levels.
        
        Args:
            base_scenario: Base scenario to add noise to
            n_samples: Number of samples per noise level
            noise_levels: List of noise multipliers to test
            
        Returns:
            Dictionary of DataFrames for each noise level
        """
        print(f"🧪 Generating stress test data from {base_scenario} scenario")
        
        stress_test_data = {}
        base_data = self.generate_market_scenario(base_scenario, n_samples)
        
        for noise_level in noise_levels:
            print(f"   Adding noise level: {noise_level}x")
            
            # Copy base data
            noisy_data = base_data.copy()
            
            # Add noise to features (excluding regime and metadata)
            for feature in self.feature_names:
                if feature in noisy_data.columns:
                    noise = np.random.normal(0, noise_level * noisy_data[feature].std(), len(noisy_data))
                    noisy_data[feature] += noise
            
            # Update derived features
            noisy_data['RoC2'] = noisy_data['RoC'] ** 2
            
            stress_test_data[f'noise_{noise_level}x'] = noisy_data
        
        print(f"✅ Generated stress test data with {len(noise_levels)} noise levels")
        return stress_test_data
    
    def generate_regime_transition_test(self, 
                                      n_samples: int = 1000,
                                      transition_type: str = 'sequential') -> pd.DataFrame:
        """
        Generate data with specific regime transition patterns for testing.
        
        Args:
            n_samples: Number of samples
            transition_type: Type of transitions ('sequential', 'random', 'clustered')
            
        Returns:
            DataFrame with specific transition patterns
        """
        print(f"🔀 Generating regime transition test data ({transition_type})")
        
        if transition_type == 'sequential':
            # Cycle through all regimes sequentially
            samples_per_regime = n_samples // 6
            regimes = []
            for regime in range(6):
                regimes.extend([regime] * samples_per_regime)
            # Fill remaining samples
            while len(regimes) < n_samples:
                regimes.append(len(regimes) % 6)
                
        elif transition_type == 'clustered':
            # Create distinct clusters of each regime
            regimes = []
            cluster_sizes = np.random.randint(50, 200, 6)  # Random cluster sizes
            cluster_sizes = (cluster_sizes * n_samples / cluster_sizes.sum()).astype(int)
            
            for regime, cluster_size in enumerate(cluster_sizes):
                regimes.extend([regime] * cluster_size)
            
            # Adjust to exact length
            while len(regimes) < n_samples:
                regimes.append(np.random.choice(6))
            regimes = regimes[:n_samples]
            
        else:  # random
            regimes = np.random.choice(6, n_samples)
        
        regimes = np.array(regimes)
        
        # Generate features based on regimes
        features_data = []
        for t in range(n_samples):
            regime = regimes[t]
            features = self._generate_base_regime_features(regime, t)
            features_data.append(features)
        
        # Create DataFrame
        df = pd.DataFrame(features_data, columns=self.feature_names)
        df['regime'] = regimes
        df['timestamp'] = pd.date_range(start='2020-01-01', periods=n_samples, freq='1H')
        df['transition_type'] = transition_type
        
        self._print_transition_summary(df, transition_type)
        return df
    
    def _generate_regime_sequence(self, n_samples: int, persistence: float, scenario: str) -> np.ndarray:
        """Generate regime sequence with scenario-specific characteristics."""
        regimes = []
        
        # Scenario-specific starting regime preferences
        scenario_start_probs = {
            'trending': [0.3, 0.3, 0.1, 0.1, 0.1, 0.1],  # Favor ST, VT
            'volatile': [0.1, 0.4, 0.1, 0.2, 0.1, 0.1],  # Favor VT, RHA
            'sideways': [0.2, 0.1, 0.5, 0.1, 0.05, 0.05],  # Favor RC
            'crisis': [0.05, 0.1, 0.05, 0.3, 0.4, 0.1],  # Favor RHA, HPEM
            'recovery': [0.2, 0.2, 0.2, 0.1, 0.2, 0.1],  # Balanced
            'normal': [1/6] * 6  # Equal probability
        }
        
        start_probs = scenario_start_probs.get(scenario, [1/6] * 6)
        current_regime = np.random.choice(6, p=start_probs)
        regimes.append(current_regime)
        
        for i in range(1, n_samples):
            if np.random.random() < persistence:
                # Stay in current regime
                regimes.append(current_regime)
            else:
                # Transition to new regime
                transition_probs = self._get_scenario_transition_probs(current_regime, scenario)
                current_regime = np.random.choice(6, p=transition_probs)
                regimes.append(current_regime)
        
        return np.array(regimes)
    
    def _get_scenario_transition_probs(self, current_regime: int, scenario: str) -> np.ndarray:
        """Get transition probabilities based on scenario."""
        # Base transition probabilities
        base_probs = np.full(6, 0.15)  # Base probability for all transitions
        base_probs[current_regime] = 0.25  # Lower probability to stay (already handled by persistence)
        
        # Scenario-specific adjustments
        if scenario == 'crisis':
            # Crisis tends to move toward high volatility regimes
            if current_regime in [0, 2]:  # ST, RC -> more likely to go to VT, RHA, HPEM
                base_probs[[1, 3, 4]] *= 1.5
        elif scenario == 'trending':
            # Trending markets favor ST and VT
            if current_regime in [2, 5]:  # RC, AMB -> more likely to go to ST, VT
                base_probs[[0, 1]] *= 1.3
        elif scenario == 'sideways':
            # Sideways markets favor RC
            if current_regime in [1, 4]:  # VT, HPEM -> more likely to go to RC
                base_probs[2] *= 1.5
        
        # Normalize
        return base_probs / base_probs.sum()
    
    def _generate_scenario_features(self, regime: int, t: int, market_state: Dict, 
                                   params: Dict, scenario: str) -> List[float]:
        """Generate features for a specific scenario and regime."""
        vol_mult = params['volatility_multiplier']
        trend_mult = params['trend_strength']
        
        # Get base features for regime
        features = self._generate_base_regime_features(regime, t)
        
        # Apply scenario modifications
        features[7] *= vol_mult  # Vol
        features[6] *= trend_mult  # T
        features[3] *= trend_mult  # RoC
        
        # Scenario-specific adjustments
        if scenario == 'crisis':
            features[2] *= 1.5  # Increase Abs (absorption)
            features[9] += np.random.normal(0, 0.1)  # Add Delta noise
        elif scenario == 'sideways':
            features[3] *= 0.3  # Reduce RoC significantly
            features[6] *= 0.2  # Reduce T significantly
        elif scenario == 'volatile':
            features[1] *= 1.8  # Increase SR
            features[0] *= 1.3  # Increase LM
        
        # Add market state persistence
        if t > 0:
            alpha = 0.1  # Persistence factor
            features[5] = alpha * market_state['prev_price'] + (1 - alpha) * features[5]  # P
            features[8] += alpha * market_state['prev_rpn']  # RPN
        
        # Update RoC2 based on modified RoC
        features[4] = features[3] ** 2
        
        return features
    
    def _generate_base_regime_features(self, regime: int, t: int) -> List[float]:
        """Generate base features for a specific regime."""
        if regime == 0:  # ST (Stable Trend)
            LM = np.exp(np.random.normal(0.5, 0.3))
            SR = np.exp(np.random.normal(0.3, 0.2))
            Abs = np.random.normal(1.0, 0.2)
            RoC = np.random.normal(0.02, 0.01)
            Vol = np.random.gamma(1.5, 0.1)
            P = np.random.normal(100, 2)
            T = np.random.normal(0.5, 0.1)
            
        elif regime == 1:  # VT (Volatile Trend)
            LM = np.exp(np.random.normal(1.5, 0.4))
            SR = np.exp(np.random.normal(1.0, 0.3))
            Abs = np.random.normal(0.7, 0.3)
            RoC = np.random.normal(0.05, 0.03)
            Vol = np.random.gamma(3, 0.2)
            P = np.random.normal(100, 5)
            T = np.random.normal(0.8, 0.2)
            
        elif regime == 2:  # RC (Range-bound Consolidation)
            LM = np.exp(np.random.normal(0.8, 0.3))
            SR = np.exp(np.random.normal(0.6, 0.2))
            Abs = np.random.normal(1.2, 0.4)
            RoC = np.random.normal(0.0, 0.005)
            Vol = np.random.gamma(2, 0.15)
            P = np.random.normal(100, 1)
            T = np.random.normal(0.0, 0.1)
            
        elif regime == 3:  # RHA (Reversal/High Absorption)
            LM = np.exp(np.random.normal(2.0, 0.5))
            SR = np.exp(np.random.normal(1.5, 0.4))
            Abs = np.random.normal(2.5, 0.5)
            RoC = np.random.normal(-0.03, 0.02)
            Vol = np.random.gamma(2.5, 0.2)
            P = np.random.normal(100, 3)
            T = np.random.normal(-0.5, 0.2)
            
        elif regime == 4:  # HPEM (High Pressure/Extreme Move)
            LM = np.exp(np.random.normal(3.0, 0.6))
            SR = np.exp(np.random.normal(2.5, 0.5))
            Abs = np.random.normal(0.3, 0.15)
            RoC = np.random.normal(0.08, 0.04)
            Vol = np.random.gamma(4, 0.3)
            P = np.random.normal(100, 8)
            T = np.random.normal(1.2, 0.3)
            
        else:  # regime == 5: AMB (Ambiguous)
            LM = np.exp(np.random.normal(1.0, 0.5))
            SR = np.exp(np.random.normal(0.8, 0.4))
            Abs = np.random.normal(1.0, 0.5)
            RoC = np.random.normal(0.0, 0.02)
            Vol = np.random.gamma(2, 0.25)
            P = np.random.normal(100, 4)
            T = np.random.normal(0.0, 0.3)
        
        # Generate remaining features
        RoC2 = RoC**2
        RPN = np.random.normal(0, 0.1)
        Delta = np.random.normal(0, 0.05)
        
        return [LM, SR, Abs, RoC, RoC2, P, T, Vol, RPN, Delta]
    
    def _initialize_market_state(self) -> Dict:
        """Initialize market state for persistence tracking."""
        return {
            'prev_price': 100.0,
            'prev_rpn': 0.0,
            'trend_momentum': 0.0
        }
    
    def _update_market_state(self, state: Dict, features: List, regime: int) -> Dict:
        """Update market state based on current features."""
        return {
            'prev_price': features[5],  # P
            'prev_rpn': features[8],    # RPN
            'trend_momentum': 0.9 * state['trend_momentum'] + 0.1 * features[6]  # T
        }
    
    def _add_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add derived features to the dataset."""
        # Moving averages
        df['LM_ma'] = df['LM'].rolling(window=5, min_periods=1).mean()
        df['Vol_ma'] = df['Vol'].rolling(window=3, min_periods=1).mean()
        
        # Volatility of volatility
        df['Vol_vol'] = df['Vol'].rolling(window=10, min_periods=1).std()
        
        # Regime transition indicator
        df['regime_changed'] = (df['regime'] != df['regime'].shift(1)).astype(int)
        
        return df
    
    def _print_scenario_summary(self, df: pd.DataFrame, scenario: str):
        """Print summary statistics for generated scenario."""
        print(f"✅ Generated {scenario} scenario:")
        print(f"   Samples: {len(df)}")
        print(f"   Time span: {df['timestamp'].iloc[0]} to {df['timestamp'].iloc[-1]}")
        
        regime_counts = df['regime'].value_counts().sort_index()
        print("   Regime distribution:")
        for regime, count in regime_counts.items():
            regime_name = self.regime_names[regime] if regime < len(self.regime_names) else f'R{regime}'
            print(f"     {regime_name}: {count} ({count/len(df)*100:.1f}%)")
        
        # Feature statistics
        print("   Key feature ranges:")
        print(f"     Vol: {df['Vol'].min():.3f} - {df['Vol'].max():.3f} (mean: {df['Vol'].mean():.3f})")
        print(f"     RoC: {df['RoC'].min():.4f} - {df['RoC'].max():.4f} (mean: {df['RoC'].mean():.4f})")
        print(f"     T: {df['T'].min():.3f} - {df['T'].max():.3f} (mean: {df['T'].mean():.3f})")
    
    def _print_transition_summary(self, df: pd.DataFrame, transition_type: str):
        """Print summary for transition test data."""
        print(f"✅ Generated {transition_type} transition test:")
        print(f"   Samples: {len(df)}")
        
        regime_counts = df['regime'].value_counts().sort_index()
        print("   Regime distribution:")
        for regime, count in regime_counts.items():
            regime_name = self.regime_names[regime]
            print(f"     {regime_name}: {count} ({count/len(df)*100:.1f}%)")
        
        # Transition frequency
        transitions = (df['regime'] != df['regime'].shift(1)).sum() - 1  # Exclude first sample
        print(f"   Regime transitions: {transitions} ({transitions/(len(df)-1)*100:.1f}% of steps)")


# Convenience functions
def generate_test_scenarios(n_samples: int = 500) -> Dict[str, pd.DataFrame]:
    """Generate all standard test scenarios."""
    generator = FHMVSyntheticDataGenerator()
    scenarios = {}
    
    for scenario_name in generator.market_scenarios.keys():
        scenarios[scenario_name] = generator.generate_market_scenario(scenario_name, n_samples)
    
    return scenarios

def generate_comprehensive_test_suite(base_samples: int = 1000) -> Dict[str, pd.DataFrame]:
    """Generate comprehensive test suite for FHMV testing."""
    generator = FHMVSyntheticDataGenerator()
    test_suite = {}
    
    # Standard scenarios
    for scenario in ['normal', 'trending', 'volatile', 'sideways', 'crisis']:
        test_suite[f'scenario_{scenario}'] = generator.generate_market_scenario(scenario, base_samples)
    
    # Transition tests
    for trans_type in ['sequential', 'clustered', 'random']:
        test_suite[f'transitions_{trans_type}'] = generator.generate_regime_transition_test(
            base_samples, trans_type
        )
    
    # Stress tests
    stress_data = generator.generate_stress_test_data('normal', base_samples // 2)
    test_suite.update(stress_data)
    
    return test_suite


if __name__ == "__main__":
    # Demo usage
    print("🚀 FHMV Synthetic Data Generator Demo")
    
    generator = FHMVSyntheticDataGenerator(random_seed=42)
    
    # Generate different scenarios
    normal_data = generator.generate_market_scenario('normal', 500)
    crisis_data = generator.generate_market_scenario('crisis', 500)
    
    # Generate stress test
    stress_data = generator.generate_stress_test_data('normal', 300, [0.5, 1.0])
    
    # Generate transition test
    transition_data = generator.generate_regime_transition_test(400, 'sequential')
    
    print(f"\n📊 Generated datasets:")
    print(f"   Normal scenario: {len(normal_data)} samples")
    print(f"   Crisis scenario: {len(crisis_data)} samples") 
    print(f"   Stress tests: {len(stress_data)} variants")
    print(f"   Transition test: {len(transition_data)} samples")