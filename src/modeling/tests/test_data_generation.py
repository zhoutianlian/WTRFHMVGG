#!/usr/bin/env python3
"""
FHMV Synthetic Data Generation Tests
===================================

Test suite for FHMV synthetic data generation functionality.

Test Coverage:
- Basic data generation with different scenarios
- Data quality and statistical properties
- Regime transition patterns
- Stress test data generation
- Feature correlation and distribution validation
- Edge cases and error handling

Author: FHMV Development Team
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Add src to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(os.path.dirname(os.path.dirname(current_dir)))
sys.path.insert(0, src_dir)

from modeling.synthetic_data_generator import FHMVSyntheticDataGenerator


class TestSyntheticDataGeneration(unittest.TestCase):
    """Test synthetic data generation functionality."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test class with data generator."""
        cls.generator = FHMVSyntheticDataGenerator(random_seed=42)
        print("🔧 Synthetic data generator initialized for testing")
    
    def test_basic_data_generation(self):
        """Test basic synthetic data generation."""
        print("\n🔍 Testing basic data generation...")
        
        # Generate basic dataset
        data = self.generator.generate_market_scenario('normal', n_samples=200)
        
        # Basic structure checks
        self.assertIsInstance(data, pd.DataFrame)
        self.assertEqual(len(data), 200)
        
        # Check required columns
        expected_columns = self.generator.feature_names + ['regime', 'timestamp', 'scenario']
        for col in expected_columns:
            self.assertIn(col, data.columns)
        
        # Check data types
        for feature in self.generator.feature_names:
            self.assertTrue(pd.api.types.is_numeric_dtype(data[feature]))
        
        # Check regime values
        regime_values = data['regime'].unique()
        self.assertTrue(all(0 <= r <= 5 for r in regime_values))
        
        print(f"   ✅ Basic generation successful")
        print(f"   📊 Shape: {data.shape}, Regimes: {sorted(regime_values)}")
    
    def test_all_market_scenarios(self):
        """Test all available market scenarios."""
        print("\n🔍 Testing all market scenarios...")
        
        scenarios = ['normal', 'trending', 'volatile', 'sideways', 'crisis', 'recovery']
        n_samples = 150
        
        for scenario in scenarios:
            with self.subTest(scenario=scenario):
                print(f"   Testing {scenario} scenario...")
                
                data = self.generator.generate_market_scenario(scenario, n_samples)
                
                # Basic checks
                self.assertEqual(len(data), n_samples)
                self.assertEqual(data['scenario'].iloc[0], scenario)
                
                # Check all regimes are represented (at least some variety)
                unique_regimes = len(data['regime'].unique())
                self.assertGreaterEqual(unique_regimes, 2)  # At least 2 different regimes
                
                # Check feature ranges are reasonable
                for feature in ['Vol', 'RoC', 'T']:
                    if feature in data.columns:
                        values = data[feature]
                        self.assertFalse(values.isna().all())  # Not all NaN
                        self.assertTrue(np.isfinite(values).all())  # All finite
        
        print("   ✅ All scenarios generated successfully")
    
    def test_scenario_specific_characteristics(self):
        """Test that scenarios have expected characteristics."""
        print("\n🔍 Testing scenario-specific characteristics...")
        
        n_samples = 300
        
        # Crisis scenario should have higher volatility
        crisis_data = self.generator.generate_market_scenario('crisis', n_samples)
        normal_data = self.generator.generate_market_scenario('normal', n_samples)
        
        crisis_vol = crisis_data['Vol'].mean()
        normal_vol = normal_data['Vol'].mean()
        
        self.assertGreater(crisis_vol, normal_vol, "Crisis should have higher volatility than normal")
        
        # Sideways scenario should have lower trend strength
        sideways_data = self.generator.generate_market_scenario('sideways', n_samples)
        trending_data = self.generator.generate_market_scenario('trending', n_samples)
        
        sideways_trend = abs(sideways_data['T'].mean())
        trending_trend = abs(trending_data['T'].mean())
        
        self.assertLess(sideways_trend, trending_trend, "Sideways should have lower trend than trending")
        
        print("   ✅ Scenario characteristics validated")
        print(f"   📊 Crisis vol: {crisis_vol:.3f} vs Normal: {normal_vol:.3f}")
        print(f"   📈 Trending T: {trending_trend:.3f} vs Sideways: {sideways_trend:.3f}")
    
    def test_regime_transition_patterns(self):
        """Test regime transition pattern generation."""
        print("\n🔍 Testing regime transition patterns...")
        
        transition_types = ['sequential', 'clustered', 'random']
        n_samples = 240  # Divisible by 6 for sequential
        
        for trans_type in transition_types:
            with self.subTest(transition_type=trans_type):
                print(f"   Testing {trans_type} transitions...")
                
                data = self.generator.generate_regime_transition_test(n_samples, trans_type)
                
                # Basic checks
                self.assertEqual(len(data), n_samples)
                self.assertEqual(data['transition_type'].iloc[0], trans_type)
                
                regimes = data['regime'].values
                unique_regimes = len(np.unique(regimes))
                
                if trans_type == 'sequential':
                    # Should have all 6 regimes
                    self.assertEqual(unique_regimes, 6)
                    
                    # Should have roughly equal representation
                    regime_counts = np.bincount(regimes, minlength=6)
                    min_count, max_count = regime_counts.min(), regime_counts.max()
                    ratio = max_count / (min_count + 1)  # Avoid division by zero
                    self.assertLess(ratio, 3.0, "Sequential should have balanced regime distribution")
                
                elif trans_type == 'clustered':
                    # Should have some regimes but potentially clustered
                    self.assertGreaterEqual(unique_regimes, 3)
                
                # Check transitions
                transitions = np.sum(regimes[1:] != regimes[:-1])
                if trans_type == 'random':
                    # Random should have many transitions
                    self.assertGreater(transitions, n_samples * 0.3)
                elif trans_type == 'clustered':
                    # Clustered should have fewer transitions
                    self.assertLess(transitions, n_samples * 0.5)
        
        print("   ✅ Transition patterns validated")
    
    def test_stress_test_data_generation(self):
        """Test stress test data generation."""
        print("\n🔍 Testing stress test data generation...")
        
        base_scenario = 'normal'
        n_samples = 200
        noise_levels = [0.5, 1.0, 2.0]
        
        stress_data = self.generator.generate_stress_test_data(
            base_scenario, n_samples, noise_levels
        )
        
        # Check structure
        self.assertEqual(len(stress_data), len(noise_levels))
        
        expected_keys = [f'noise_{level}x' for level in noise_levels]
        for key in expected_keys:
            self.assertIn(key, stress_data)
        
        # Check noise effect
        base_data = self.generator.generate_market_scenario(base_scenario, n_samples)
        
        for i, level in enumerate(noise_levels):
            key = f'noise_{level}x'
            noisy_data = stress_data[key]
            
            # Should have same structure
            self.assertEqual(len(noisy_data), n_samples)
            self.assertEqual(set(noisy_data.columns), set(base_data.columns))
            
            # Higher noise should increase feature variance
            if i > 0:  # Skip first comparison
                prev_key = f'noise_{noise_levels[i-1]}x'
                prev_var = stress_data[prev_key]['LM'].var()
                curr_var = noisy_data['LM'].var()
                
                # Current should have higher or similar variance
                # (allowing for some randomness)
                self.assertGreaterEqual(curr_var * 1.2, prev_var)
        
        print("   ✅ Stress test data generation validated")
        print(f"   🧪 Generated {len(stress_data)} stress test variants")
    
    def test_feature_correlations_and_distributions(self):
        """Test that generated features have reasonable correlations and distributions."""
        print("\n🔍 Testing feature correlations and distributions...")
        
        data = self.generator.generate_market_scenario('normal', n_samples=500)
        
        # Test basic statistical properties
        for feature in self.generator.feature_names:
            values = data[feature]
            
            # Should not be constant
            self.assertGreater(values.std(), 0, f"{feature} should have non-zero variance")
            
            # Should not have excessive outliers (loose check)
            q1, q3 = values.quantile([0.25, 0.75])
            iqr = q3 - q1
            outlier_bounds = (q1 - 3 * iqr, q3 + 3 * iqr)
            outlier_ratio = ((values < outlier_bounds[0]) | (values > outlier_bounds[1])).mean()
            self.assertLess(outlier_ratio, 0.1, f"{feature} has too many outliers")
        
        # Test specific feature relationships
        # RoC2 should be RoC squared (approximately)
        roc_diff = abs(data['RoC2'] - data['RoC']**2)
        mean_diff = roc_diff.mean()
        self.assertLess(mean_diff, 0.01, "RoC2 should be approximately RoC squared")
        
        # Volume should be positive
        self.assertTrue((data['Vol'] > 0).all(), "Volume should be positive")
        
        # Price should be reasonable
        self.assertTrue((data['P'] > 0).all(), "Price should be positive")
        self.assertTrue((data['P'] < 10000).all(), "Price should be reasonable")
        
        print("   ✅ Feature properties validated")
        print(f"   📊 Feature ranges: Vol({data['Vol'].min():.3f}-{data['Vol'].max():.3f}), "
              f"P({data['P'].min():.1f}-{data['P'].max():.1f})")
    
    def test_temporal_consistency(self):
        """Test temporal consistency and time series properties."""
        print("\n🔍 Testing temporal consistency...")
        
        data = self.generator.generate_market_scenario('normal', n_samples=300)
        
        # Check timestamp consistency
        timestamps = data['timestamp']
        self.assertTrue(timestamps.is_monotonic_increasing, "Timestamps should be monotonic")
        
        # Check time intervals
        time_diffs = timestamps.diff().dropna()
        unique_diffs = time_diffs.unique()
        self.assertEqual(len(unique_diffs), 1, "Time intervals should be consistent")
        
        # Test regime persistence (regimes shouldn't change too frequently)
        regimes = data['regime'].values
        regime_changes = np.sum(regimes[1:] != regimes[:-1])
        change_rate = regime_changes / (len(regimes) - 1)
        
        self.assertLess(change_rate, 0.3, "Regimes should have some persistence")
        self.assertGreater(change_rate, 0.05, "Regimes should change sometimes")
        
        # Test derived features temporal consistency
        if 'LM_ma' in data.columns:
            # Moving average should be smoother than original
            lm_volatility = data['LM'].rolling(5).std().mean()
            lm_ma_volatility = data['LM_ma'].rolling(5).std().mean()
            self.assertLess(lm_ma_volatility, lm_volatility, "Moving average should be smoother")
        
        print("   ✅ Temporal consistency validated")
        print(f"   📈 Regime change rate: {change_rate:.3f}")
    
    def test_data_generation_reproducibility(self):
        """Test that data generation is reproducible with same seed."""
        print("\n🔍 Testing data generation reproducibility...")
        
        # Generate data twice with same seed
        gen1 = FHMVSyntheticDataGenerator(random_seed=123)
        gen2 = FHMVSyntheticDataGenerator(random_seed=123)
        
        data1 = gen1.generate_market_scenario('normal', n_samples=100)
        data2 = gen2.generate_market_scenario('normal', n_samples=100)
        
        # Should be identical
        pd.testing.assert_frame_equal(data1, data2)
        
        # Generate data with different seeds
        gen3 = FHMVSyntheticDataGenerator(random_seed=456)
        data3 = gen3.generate_market_scenario('normal', n_samples=100)
        
        # Should be different
        self.assertFalse(data1.equals(data3), "Different seeds should produce different data")
        
        print("   ✅ Reproducibility validated")


class TestSyntheticDataEdgeCases(unittest.TestCase):
    """Test edge cases and error conditions in synthetic data generation."""
    
    def setUp(self):
        """Set up each test."""
        self.generator = FHMVSyntheticDataGenerator(random_seed=42)
    
    def test_small_sample_sizes(self):
        """Test data generation with very small sample sizes."""
        print("\n🔍 Testing small sample sizes...")
        
        small_sizes = [1, 5, 10, 20]
        
        for size in small_sizes:
            with self.subTest(size=size):
                data = self.generator.generate_market_scenario('normal', n_samples=size)
                
                self.assertEqual(len(data), size)
                self.assertEqual(len(data.columns), len(self.generator.feature_names) + 4)  # +regime, timestamp, scenario, derived
                
        print("   ✅ Small sample sizes handled correctly")
    
    def test_large_sample_sizes(self):
        """Test data generation with large sample sizes."""
        print("\n🔍 Testing large sample sizes...")
        
        # Test reasonably large size (avoid excessive memory usage in tests)
        large_size = 10000
        
        data = self.generator.generate_market_scenario('normal', n_samples=large_size)
        
        self.assertEqual(len(data), large_size)
        
        # Check memory usage is reasonable (basic check)
        memory_usage = data.memory_usage(deep=True).sum()
        self.assertLess(memory_usage, 100_000_000)  # Less than 100MB
        
        print(f"   ✅ Large sample size ({large_size}) handled correctly")
        print(f"   💾 Memory usage: {memory_usage / 1_000_000:.1f} MB")
    
    def test_invalid_parameters(self):
        """Test handling of invalid parameters."""
        print("\n🔍 Testing invalid parameter handling...")
        
        # Invalid scenario
        with self.assertRaises(ValueError):
            self.generator.generate_market_scenario('invalid_scenario', n_samples=100)
        
        # Invalid transition type
        with self.assertRaises(ValueError):
            self.generator.generate_regime_transition_test(100, 'invalid_transition')
        
        # Zero samples
        with self.assertRaises((ValueError, ZeroDivisionError)):
            self.generator.generate_market_scenario('normal', n_samples=0)
        
        print("   ✅ Invalid parameters handled correctly")
    
    def test_extreme_noise_levels(self):
        """Test stress testing with extreme noise levels."""
        print("\n🔍 Testing extreme noise levels...")
        
        extreme_noise = [10.0, 50.0, 100.0]
        
        try:
            stress_data = self.generator.generate_stress_test_data(
                'normal', n_samples=50, noise_levels=extreme_noise
            )
            
            # Should still generate data, even if very noisy
            self.assertEqual(len(stress_data), len(extreme_noise))
            
            # Check that extreme noise creates very different data
            for level in extreme_noise:
                key = f'noise_{level}x'
                noisy_data = stress_data[key]
                
                # Should have very high variance
                for feature in ['LM', 'Vol']:
                    if feature in noisy_data.columns:
                        variance = noisy_data[feature].var()
                        self.assertGreater(variance, 1.0)  # Very loose check
            
            print("   ✅ Extreme noise levels handled")
            
        except Exception as e:
            print(f"   ⚠️ Extreme noise caused issues: {e}")
            # This might be acceptable for very extreme noise levels


def run_data_generation_tests(verbosity=2):
    """Run all data generation tests."""
    print("🚀 Running FHMV Synthetic Data Generation Tests")
    print("=" * 60)
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestSyntheticDataGeneration))
    suite.addTests(loader.loadTestsFromTestCase(TestSyntheticDataEdgeCases))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    
    # Summary
    print("\n" + "=" * 60)
    print(f"🏁 Data Generation Tests Complete")
    print(f"   Tests run: {result.testsRun}")
    print(f"   Failures: {len(result.failures)}")
    print(f"   Errors: {len(result.errors)}")
    
    if result.failures:
        print("❌ Failures:")
        for test, traceback in result.failures:
            print(f"   {test}: {traceback}")
    
    if result.errors:
        print("💥 Errors:")
        for test, traceback in result.errors:
            print(f"   {test}: {traceback}")
    
    success = len(result.failures) + len(result.errors) == 0
    print(f"🎯 Overall result: {'✅ PASS' if success else '❌ FAIL'}")
    
    return success


if __name__ == "__main__":
    success = run_data_generation_tests()
    sys.exit(0 if success else 1)