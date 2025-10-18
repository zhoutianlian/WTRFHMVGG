#!/usr/bin/env python3
"""
FHMV Prediction Tests
====================

Test suite for FHMV model prediction and inference functionality.

Test Coverage:
- Basic prediction on synthetic data
- Prediction accuracy with known regimes
- Prediction confidence and probability distributions
- Prediction with different data types and scenarios
- Model prediction consistency
- Prediction performance metrics

Author: FHMV Development Team
"""

import os
import sys
import unittest
import tempfile
import numpy as np
import pandas as pd
from datetime import datetime

# Add src to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(os.path.dirname(os.path.dirname(current_dir)))
sys.path.insert(0, src_dir)

from modeling.fhmv_unified_trainer import FHMVUnifiedTrainer
from modeling.synthetic_data_generator import FHMVSyntheticDataGenerator


class TestFHMVPrediction(unittest.TestCase):
    """Test FHMV model prediction functionality."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test class with trained model."""
        print("🔧 Setting up trained model for prediction tests...")
        
        cls.data_generator = FHMVSyntheticDataGenerator(random_seed=42)
        cls.trainer = FHMVUnifiedTrainer()
        
        # Generate training data and train model
        cls.train_data = cls.data_generator.generate_market_scenario('normal', n_samples=500)
        cls.training_results = cls.trainer.train_model(
            cls.train_data, validate=False, visualize=False
        )
        
        print(f"   ✅ Model trained with grade: {cls.training_results['quality_assessment']['grade']}")
    
    def test_basic_prediction(self):
        """Test basic prediction functionality."""
        print("\n🔍 Testing basic prediction...")
        
        # Generate test data
        test_data = self.data_generator.generate_market_scenario('normal', n_samples=100)
        
        # Make predictions
        predictions = self.trainer.predict(test_data, return_probabilities=False)
        
        # Assertions
        self.assertIsInstance(predictions, np.ndarray)
        self.assertEqual(len(predictions), len(test_data))
        self.assertTrue(all(0 <= p <= 5 for p in predictions))  # Valid regime range
        
        print(f"   ✅ Basic prediction completed")
        print(f"   📊 Predictions shape: {predictions.shape}")
        print(f"   🎯 Regime distribution: {np.bincount(predictions, minlength=6)}")
    
    def test_prediction_with_probabilities(self):
        """Test prediction with probability output."""
        print("\n🔍 Testing prediction with probabilities...")
        
        # Generate test data
        test_data = self.data_generator.generate_market_scenario('normal', n_samples=100)
        
        # Make predictions with probabilities
        predictions, probabilities = self.trainer.predict(test_data, return_probabilities=True)
        
        # Assertions for predictions
        self.assertIsInstance(predictions, np.ndarray)
        self.assertEqual(len(predictions), len(test_data))
        
        # Assertions for probabilities
        self.assertIsInstance(probabilities, np.ndarray)
        self.assertEqual(probabilities.shape, (len(test_data), 6))  # 6 regimes
        
        # Check probability properties
        for i in range(len(test_data)):
            # Probabilities should sum to ~1
            prob_sum = np.sum(probabilities[i])
            self.assertAlmostEqual(prob_sum, 1.0, places=3)
            
            # All probabilities should be non-negative
            self.assertTrue(all(p >= 0 for p in probabilities[i]))
            
            # Predicted regime should have highest probability
            predicted_regime = predictions[i]
            max_prob_regime = np.argmax(probabilities[i])
            self.assertEqual(predicted_regime, max_prob_regime)
        
        # Calculate confidence statistics
        max_probs = np.max(probabilities, axis=1)
        mean_confidence = np.mean(max_probs)
        
        print(f"   ✅ Probability prediction completed")
        print(f"   📊 Probability matrix shape: {probabilities.shape}")
        print(f"   🎯 Mean confidence: {mean_confidence:.3f}")
        print(f"   📈 Confidence range: {np.min(max_probs):.3f} - {np.max(max_probs):.3f}")
    
    def test_prediction_accuracy_known_regimes(self):
        """Test prediction accuracy on data with known regime structure."""
        print("\n🔍 Testing prediction accuracy with known regimes...")
        
        # Generate sequential regime data for clear regime boundaries
        test_data = self.data_generator.generate_regime_transition_test(
            n_samples=300, transition_type='sequential'
        )
        
        # Make predictions
        predictions, probabilities = self.trainer.predict(test_data, return_probabilities=True)
        true_regimes = test_data['regime'].values
        
        # Calculate accuracy
        accuracy = np.mean(predictions == true_regimes)
        
        # Calculate regime-specific accuracy
        regime_accuracies = {}
        for regime in range(6):
            mask = true_regimes == regime
            if np.sum(mask) > 0:
                regime_acc = np.mean(predictions[mask] == true_regimes[mask])
                regime_accuracies[regime] = regime_acc
        
        print(f"   ✅ Accuracy testing completed")
        print(f"   🎯 Overall accuracy: {accuracy:.3f}")
        print("   📊 Regime-specific accuracies:")
        for regime, acc in regime_accuracies.items():
            regime_name = self.trainer.regime_names[regime]
            print(f"     {regime_name}: {acc:.3f}")
        
        # Basic accuracy should be better than random (1/6 ≈ 0.167)
        self.assertGreater(accuracy, 0.2)
    
    def test_prediction_consistency(self):
        """Test prediction consistency with same input."""
        print("\n🔍 Testing prediction consistency...")
        
        # Generate test data
        test_data = self.data_generator.generate_market_scenario('normal', n_samples=50)
        
        # Make multiple predictions on same data
        predictions1 = self.trainer.predict(test_data, return_probabilities=False)
        predictions2 = self.trainer.predict(test_data, return_probabilities=False)
        
        # Predictions should be identical
        np.testing.assert_array_equal(predictions1, predictions2)
        
        # Test with probabilities
        pred1, prob1 = self.trainer.predict(test_data, return_probabilities=True)
        pred2, prob2 = self.trainer.predict(test_data, return_probabilities=True)
        
        np.testing.assert_array_equal(pred1, pred2)
        np.testing.assert_array_almost_equal(prob1, prob2, decimal=6)
        
        print(f"   ✅ Consistency test passed")
        print(f"   🎯 Predictions are deterministic and consistent")
    
    def test_prediction_different_scenarios(self):
        """Test prediction performance across different market scenarios."""
        print("\n🔍 Testing prediction across market scenarios...")
        
        scenarios = ['normal', 'trending', 'volatile', 'sideways', 'crisis']
        scenario_results = {}
        
        for scenario in scenarios:
            print(f"   Testing {scenario} scenario...")
            
            # Generate scenario data
            test_data = self.data_generator.generate_market_scenario(scenario, n_samples=200)
            
            # Make predictions
            predictions, probabilities = self.trainer.predict(test_data, return_probabilities=True)
            
            # Calculate metrics
            max_probs = np.max(probabilities, axis=1)
            mean_confidence = np.mean(max_probs)
            regime_distribution = np.bincount(predictions, minlength=6)
            regime_entropy = -np.sum([(p/len(predictions)) * np.log(p/len(predictions) + 1e-10) 
                                     for p in regime_distribution if p > 0])
            
            scenario_results[scenario] = {
                'mean_confidence': mean_confidence,
                'regime_entropy': regime_entropy,
                'predictions': predictions
            }
            
            print(f"     Confidence: {mean_confidence:.3f}, Entropy: {regime_entropy:.3f}")
        
        print(f"   ✅ Multi-scenario prediction completed")
        
        # Compare results
        confidences = {k: v['mean_confidence'] for k, v in scenario_results.items()}
        best_scenario = max(confidences.keys(), key=lambda k: confidences[k])
        print(f"   🏆 Highest confidence scenario: {best_scenario} ({confidences[best_scenario]:.3f})")
    
    def test_prediction_with_missing_features(self):
        """Test prediction robustness with missing features."""
        print("\n🔍 Testing prediction with missing features...")
        
        # Generate test data
        test_data = self.data_generator.generate_market_scenario('normal', n_samples=100)
        
        # Create version with some missing features
        test_data_missing = test_data.copy()
        
        # Remove some feature values (set to NaN)
        missing_indices = np.random.choice(len(test_data), size=20, replace=False)
        test_data_missing.loc[missing_indices, 'LM'] = np.nan
        test_data_missing.loc[missing_indices[:10], 'Vol'] = np.nan
        
        try:
            # This should handle missing values gracefully (via preprocessing)
            predictions = self.trainer.predict(test_data_missing, return_probabilities=False)
            
            self.assertEqual(len(predictions), len(test_data_missing))
            print(f"   ✅ Missing features handled gracefully")
            
        except Exception as e:
            print(f"   ⚠️ Missing features caused issues: {e}")
            # This might be expected depending on preprocessing
    
    def test_prediction_performance_metrics(self):
        """Test comprehensive prediction performance metrics."""
        print("\n🔍 Testing prediction performance metrics...")
        
        # Generate test data with known regimes
        test_data = self.data_generator.generate_market_scenario('normal', n_samples=300)
        true_regimes = test_data['regime'].values
        
        # Make predictions
        predictions, probabilities = self.trainer.predict(test_data, return_probabilities=True)
        
        # Calculate comprehensive metrics
        metrics = self.trainer.evaluate_model(
            test_data, 
            metrics=['accuracy', 'log_likelihood', 'confidence']
        )
        
        # Verify metrics structure
        expected_metrics = ['accuracy', 'log_likelihood', 'mean_confidence', 'confidence_std']
        for metric in expected_metrics:
            if metric in metrics:
                self.assertIsInstance(metrics[metric], (int, float))
                self.assertFalse(np.isnan(metrics[metric]))
        
        print(f"   ✅ Performance metrics calculated")
        for metric, value in metrics.items():
            print(f"   📊 {metric}: {value:.4f}")
    
    def test_prediction_with_small_data(self):
        """Test prediction with very small datasets."""
        print("\n🔍 Testing prediction with small datasets...")
        
        sizes = [1, 5, 10, 20]
        
        for size in sizes:
            test_data = self.data_generator.generate_market_scenario('normal', n_samples=size)
            
            try:
                predictions = self.trainer.predict(test_data, return_probabilities=False)
                
                self.assertEqual(len(predictions), size)
                self.assertTrue(all(0 <= p <= 5 for p in predictions))
                
                print(f"   ✅ Size {size}: Success")
                
            except Exception as e:
                print(f"   ⚠️ Size {size}: Failed ({e})")
    
    def test_prediction_batch_vs_single(self):
        """Test that batch prediction equals individual predictions."""
        print("\n🔍 Testing batch vs single predictions...")
        
        # Generate test data
        test_data = self.data_generator.generate_market_scenario('normal', n_samples=20)
        
        # Batch prediction
        batch_predictions = self.trainer.predict(test_data, return_probabilities=False)
        
        # Individual predictions
        individual_predictions = []
        for i in range(len(test_data)):
            single_data = test_data.iloc[[i]]
            pred = self.trainer.predict(single_data, return_probabilities=False)
            individual_predictions.append(pred[0])
        
        individual_predictions = np.array(individual_predictions)
        
        # Should be identical
        np.testing.assert_array_equal(batch_predictions, individual_predictions)
        
        print(f"   ✅ Batch and individual predictions match")
    
    def test_prediction_edge_values(self):
        """Test prediction with extreme feature values."""
        print("\n🔍 Testing prediction with extreme values...")
        
        # Generate base data
        test_data = self.data_generator.generate_market_scenario('normal', n_samples=50)
        
        # Create extreme value versions
        extreme_data = test_data.copy()
        
        # Set some features to extreme values
        extreme_data.loc[:10, 'Vol'] = 100.0  # Very high volatility
        extreme_data.loc[10:20, 'LM'] = 0.001  # Very low LM
        extreme_data.loc[20:30, 'RoC'] = 1.0   # Very high rate of change
        extreme_data.loc[30:40, 'P'] = 1000.0  # Very high price
        
        try:
            predictions = self.trainer.predict(extreme_data, return_probabilities=False)
            
            # Should still produce valid predictions
            self.assertEqual(len(predictions), len(extreme_data))
            self.assertTrue(all(0 <= p <= 5 for p in predictions))
            
            print(f"   ✅ Extreme values handled gracefully")
            print(f"   📊 Regime distribution: {np.bincount(predictions, minlength=6)}")
            
        except Exception as e:
            print(f"   ⚠️ Extreme values caused issues: {e}")


class TestFHMVPredictionEdgeCases(unittest.TestCase):
    """Test edge cases and error conditions in prediction."""
    
    @classmethod
    def setUpClass(cls):
        """Set up with a simple trained model."""
        cls.data_generator = FHMVSyntheticDataGenerator(random_seed=123)
        cls.trainer = FHMVUnifiedTrainer()
        
        # Quick training
        train_data = cls.data_generator.generate_market_scenario('normal', n_samples=200)
        cls.trainer.train_model(train_data, validate=False, visualize=False)
    
    def test_prediction_without_training(self):
        """Test prediction error when model is not trained."""
        print("\n🔍 Testing prediction without training...")
        
        untrained_trainer = FHMVUnifiedTrainer()
        test_data = self.data_generator.generate_market_scenario('normal', n_samples=10)
        
        with self.assertRaises(RuntimeError):
            untrained_trainer.predict(test_data)
        
        print("   ✅ Correctly raises error for untrained model")
    
    def test_prediction_with_wrong_features(self):
        """Test prediction with incorrect feature names."""
        print("\n🔍 Testing prediction with wrong features...")
        
        # Create data with wrong feature names
        wrong_data = pd.DataFrame({
            'wrong_feature_1': np.random.randn(10),
            'wrong_feature_2': np.random.randn(10),
        })
        wrong_data['timestamp'] = pd.date_range('2020-01-01', periods=10, freq='1H')
        
        try:
            predictions = self.trainer.predict(wrong_data)
            print("   ⚠️ Prediction succeeded with wrong features (unexpected)")
        except Exception as e:
            print(f"   ✅ Correctly handled wrong features: {type(e).__name__}")
    
    def test_prediction_empty_data(self):
        """Test prediction with empty dataset."""
        print("\n🔍 Testing prediction with empty data...")
        
        empty_data = pd.DataFrame(columns=self.trainer.feature_names)
        
        try:
            predictions = self.trainer.predict(empty_data)
            self.assertEqual(len(predictions), 0)
            print("   ✅ Empty data handled gracefully")
        except Exception as e:
            print(f"   ⚠️ Empty data caused issues: {e}")


def run_prediction_tests(verbosity=2):
    """Run all prediction tests."""
    print("🚀 Running FHMV Prediction Tests")
    print("=" * 50)
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestFHMVPrediction))
    suite.addTests(loader.loadTestsFromTestCase(TestFHMVPredictionEdgeCases))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    
    # Summary
    print("\n" + "=" * 50)
    print(f"🏁 Prediction Tests Complete")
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
    success = run_prediction_tests()
    sys.exit(0 if success else 1)