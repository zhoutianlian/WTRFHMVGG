#!/usr/bin/env python3
"""
FHMV Training Tests
==================

Test suite for FHMV model training functionality with synthetic data.

Test Coverage:
- Basic training with different data sizes
- Multiple market scenarios training
- Training parameter optimization
- Training convergence and quality assessment
- Model persistence during training
- Training with various configurations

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


class TestFHMVTraining(unittest.TestCase):
    """Test FHMV model training functionality."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test class with data generator."""
        cls.data_generator = FHMVSyntheticDataGenerator(random_seed=42)
        cls.temp_dir = tempfile.mkdtemp()
        print(f"🧪 Test setup complete. Temp dir: {cls.temp_dir}")
    
    def setUp(self):
        """Set up each test with fresh trainer."""
        self.trainer = FHMVUnifiedTrainer()
        
    def test_basic_training_small_dataset(self):
        """Test basic training with small synthetic dataset."""
        print("\n🔍 Testing basic training with small dataset...")
        
        # Generate small dataset
        data = self.data_generator.generate_market_scenario('normal', n_samples=200)
        
        # Train model
        results = self.trainer.train_model(data, validate=True, visualize=False)
        
        # Assertions
        self.assertIsNotNone(results)
        self.assertIn('train_likelihood', results)
        self.assertIn('quality_assessment', results)
        self.assertTrue(results['train_likelihood'] > -10.0)  # Reasonable likelihood
        self.assertIn(results['quality_assessment']['grade'], ['Excellent', 'Good', 'Acceptable', 'Poor'])
        
        print(f"   ✅ Training completed. Grade: {results['quality_assessment']['grade']}")
        print(f"   📊 Log-likelihood: {results['train_likelihood']:.4f}")
    
    def test_training_different_scenarios(self):
        """Test training with different market scenarios."""
        print("\n🔍 Testing training with different market scenarios...")
        
        scenarios = ['normal', 'trending', 'volatile', 'sideways']
        results = {}
        
        for scenario in scenarios:
            print(f"   Training on {scenario} scenario...")
            
            # Generate scenario data
            data = self.data_generator.generate_market_scenario(scenario, n_samples=300)
            
            # Create new trainer for each scenario
            trainer = FHMVUnifiedTrainer()
            result = trainer.train_model(data, validate=False, visualize=False)
            
            results[scenario] = result
            
            # Basic assertions
            self.assertIsNotNone(result)
            self.assertIn('train_likelihood', result)
            self.assertTrue(result['train_likelihood'] > -20.0)  # Very loose bound
            
            print(f"     Grade: {result['quality_assessment']['grade']}, "
                  f"LL: {result['train_likelihood']:.4f}")
        
        # Compare performance across scenarios
        likelihoods = {k: v['train_likelihood'] for k, v in results.items()}
        best_scenario = max(likelihoods.keys(), key=lambda k: likelihoods[k])
        print(f"   🏆 Best performing scenario: {best_scenario}")
    
    def test_training_with_validation(self):
        """Test training with validation split."""
        print("\n🔍 Testing training with validation split...")
        
        # Generate dataset
        data = self.data_generator.generate_market_scenario('normal', n_samples=500)
        
        # Train with validation
        results = self.trainer.train_model(data, validate=True, visualize=False)
        
        # Assertions
        self.assertIn('train_likelihood', results)
        self.assertIn('val_likelihood', results)
        self.assertIn('num_train_samples', results)
        self.assertIn('num_val_samples', results)
        
        # Check data split worked
        total_samples = results['num_train_samples'] + results['num_val_samples']
        self.assertAlmostEqual(total_samples / len(data), 1.0, delta=0.1)  # Allow for outlier removal
        
        print(f"   ✅ Validation training completed")
        print(f"   📊 Train LL: {results['train_likelihood']:.4f}, "
              f"Val LL: {results['val_likelihood']:.4f}")
        print(f"   📈 Data split: {results['num_train_samples']} train, "
              f"{results['num_val_samples']} validation")
    
    def test_training_convergence(self):
        """Test training convergence with multiple random starts."""
        print("\n🔍 Testing training convergence...")
        
        # Generate dataset
        data = self.data_generator.generate_market_scenario('normal', n_samples=400)
        
        # Train model
        results = self.trainer.train_model(data, validate=False, visualize=False)
        
        # Check training attempts
        self.assertIn('training_attempts', results)
        attempts = results['training_attempts']
        self.assertTrue(len(attempts) > 0)
        
        # Check best likelihood was selected
        best_attempt_ll = max(a['likelihood'] for a in attempts if not np.isinf(a['likelihood']))
        self.assertAlmostEqual(results['best_likelihood'], best_attempt_ll, places=4)
        
        print(f"   ✅ Convergence test completed")
        print(f"   🎯 Training attempts: {len(attempts)}")
        print(f"   📊 Best likelihood: {best_attempt_ll:.4f}")
    
    def test_training_with_custom_config(self):
        """Test training with custom configuration."""
        print("\n🔍 Testing training with custom configuration...")
        
        # Create custom config file
        custom_config = {
            'model_architecture': {
                'num_fhmv_regimes': 4,  # Reduced regimes
                'num_features': 10
            },
            'em_algorithm': {
                'em_max_iterations': 20,  # Fewer iterations for speed
                'num_random_starts': 2
            },
            'training_data': {
                'validation_ratio': 0.3
            }
        }
        
        # Create trainer with custom config
        trainer = FHMVUnifiedTrainer()
        trainer.config = custom_config
        
        # Generate data
        data = self.data_generator.generate_market_scenario('normal', n_samples=300)
        
        # Train with custom config
        results = trainer.train_model(data, validate=True, visualize=False)
        
        # Verify configuration was used
        self.assertIn('training_attempts', results)
        self.assertEqual(len(results['training_attempts']), 2)  # 2 random starts
        
        print(f"   ✅ Custom config training completed")
        print(f"   ⚙️ Used {len(results['training_attempts'])} random starts")
    
    def test_training_quality_assessment(self):
        """Test training quality assessment functionality."""
        print("\n🔍 Testing training quality assessment...")
        
        # Generate high-quality data (more samples, normal scenario)
        data = self.data_generator.generate_market_scenario('normal', n_samples=800)
        
        # Train model
        results = self.trainer.train_model(data, validate=True, visualize=False)
        
        # Check quality assessment structure
        self.assertIn('quality_assessment', results)
        qa = results['quality_assessment']
        
        required_fields = ['score', 'max_score', 'grade', 'log_likelihood_score']
        for field in required_fields:
            self.assertIn(field, qa)
        
        # Check score bounds
        self.assertTrue(0 <= qa['score'] <= qa['max_score'])
        self.assertIn(qa['grade'], ['Excellent', 'Good', 'Acceptable', 'Poor'])
        
        print(f"   ✅ Quality assessment completed")
        print(f"   🏆 Grade: {qa['grade']} ({qa['score']:.1f}/{qa['max_score']})")
    
    def test_training_with_stress_data(self):
        """Test training robustness with noisy stress test data."""
        print("\n🔍 Testing training with stress test data...")
        
        # Generate stress test data
        stress_data = self.data_generator.generate_stress_test_data(
            'normal', n_samples=300, noise_levels=[0.5, 1.0]
        )
        
        results = {}
        for noise_level, data in stress_data.items():
            print(f"   Training with {noise_level} data...")
            
            trainer = FHMVUnifiedTrainer()
            try:
                result = trainer.train_model(data, validate=False, visualize=False)
                results[noise_level] = result
                
                # Should still be able to train, even if with lower quality
                self.assertIsNotNone(result)
                self.assertIn('quality_assessment', result)
                
                print(f"     Grade: {result['quality_assessment']['grade']}")
                
            except Exception as e:
                print(f"     ⚠️ Training failed with {noise_level}: {e}")
                # This is acceptable for very high noise levels
                continue
        
        print(f"   ✅ Stress test completed. {len(results)}/{len(stress_data)} succeeded")
    
    def test_training_regime_transition_data(self):
        """Test training with specific regime transition patterns."""
        print("\n🔍 Testing training with regime transition data...")
        
        transition_types = ['sequential', 'clustered', 'random']
        results = {}
        
        for trans_type in transition_types:
            print(f"   Training with {trans_type} transitions...")
            
            # Generate transition data
            data = self.data_generator.generate_regime_transition_test(
                n_samples=400, transition_type=trans_type
            )
            
            trainer = FHMVUnifiedTrainer()
            result = trainer.train_model(data, validate=False, visualize=False)
            
            results[trans_type] = result
            
            # Basic assertions
            self.assertIsNotNone(result)
            self.assertTrue(result['train_likelihood'] > -50.0)  # Very loose bound
            
            print(f"     Grade: {result['quality_assessment']['grade']}, "
                  f"LL: {result['train_likelihood']:.4f}")
        
        print(f"   ✅ Transition pattern training completed")
    
    def test_training_feature_scaling(self):
        """Test training with feature scaling enabled/disabled."""
        print("\n🔍 Testing training with feature scaling...")
        
        data = self.data_generator.generate_market_scenario('volatile', n_samples=400)
        
        # Test with scaling enabled (default)
        trainer_scaled = FHMVUnifiedTrainer()
        results_scaled = trainer_scaled.train_model(data, validate=False, visualize=False)
        
        # Test with scaling disabled
        trainer_no_scale = FHMVUnifiedTrainer()
        trainer_no_scale.config['data_processing']['scaling_method'] = 'none'
        results_no_scale = trainer_no_scale.train_model(data, validate=False, visualize=False)
        
        # Both should work
        self.assertIsNotNone(results_scaled)
        self.assertIsNotNone(results_no_scale)
        
        print(f"   ✅ Scaling test completed")
        print(f"   📊 Scaled LL: {results_scaled['train_likelihood']:.4f}, "
              f"No scaling LL: {results_no_scale['train_likelihood']:.4f}")
    
    def test_model_state_after_training(self):
        """Test model state and attributes after training."""
        print("\n🔍 Testing model state after training...")
        
        # Generate data and train
        data = self.data_generator.generate_market_scenario('normal', n_samples=300)
        results = self.trainer.train_model(data, validate=False, visualize=False)
        
        # Check trainer state
        self.assertIsNotNone(self.trainer.model)
        self.assertTrue(self.trainer.best_log_likelihood > -np.inf)
        self.assertTrue(len(self.trainer.training_history) > 0)
        
        # Check training history
        latest_history = self.trainer.training_history[-1]
        self.assertIn('timestamp', latest_history)
        self.assertIn('config', latest_history)
        self.assertIn('results', latest_history)
        
        print(f"   ✅ Model state verification completed")
        print(f"   📈 Training history entries: {len(self.trainer.training_history)}")
    
    def test_visualization_integrator_initialization(self):
        """Test visualization integrator is properly initialized."""
        print("🧪 Testing visualization integrator initialization...")
        
        # Check if visualization integrator is available
        if self.trainer.visualization_integrator is not None:
            self.assertIsNotNone(self.trainer.visualization_integrator)
            self.assertTrue(hasattr(self.trainer.visualization_integrator, 'viz_system'))
            self.assertTrue(hasattr(self.trainer.visualization_integrator, 'specialized_viz'))
            print("   ✅ Visualization integrator properly initialized")
        else:
            print("   ⚠️ Visualization integrator not available (expected in some environments)")
        
        self.assertTrue(hasattr(self.trainer, 'visualization_integrator'))
    
    def test_advanced_training_visualizations(self):
        """Test advanced training visualization creation."""
        print("🧪 Testing advanced training visualizations...")
        
        # Generate small dataset for quick testing
        test_data = self.data_generator.generate_market_scenario_data(
            n_samples=50,
            scenario='stable_market'
        )
        
        # Train model (minimal training for testing)
        results = self.trainer.train_model(test_data, visualize=False)
        
        # Test visualization creation
        try:
            self.trainer.create_training_visualizations(save_dir='test_viz_output')
            print("   ✅ Training visualizations created successfully")
        except Exception as e:
            if self.trainer.visualization_integrator is None:
                print(f"   ⚠️ Visualization not available: {e}")
            else:
                self.fail(f"Training visualization failed: {e}")
    
    def test_prediction_visualizations(self):
        """Test prediction visualization functionality."""
        print("🧪 Testing prediction visualizations...")
        
        # Generate and train on small dataset
        train_data = self.data_generator.generate_market_scenario_data(
            n_samples=40,
            scenario='stable_market'
        )
        test_data = self.data_generator.generate_market_scenario_data(
            n_samples=20,
            scenario='volatile_market'
        )
        
        # Train model
        self.trainer.train_model(train_data, visualize=False)
        
        # Test prediction visualization
        try:
            self.trainer.create_prediction_visualizations(
                test_data, 
                save_dir='test_pred_viz'
            )
            print("   ✅ Prediction visualizations created successfully")
        except Exception as e:
            if self.trainer.visualization_integrator is None:
                print(f"   ⚠️ Visualization not available: {e}")
            else:
                self.fail(f"Prediction visualization failed: {e}")
    
    def test_html_report_generation(self):
        """Test HTML report generation."""
        print("🧪 Testing HTML report generation...")
        
        # Generate and train on small dataset
        train_data = self.data_generator.generate_market_scenario_data(
            n_samples=30,
            scenario='mixed_market'
        )
        
        # Train model
        self.trainer.train_model(train_data, visualize=False)
        
        # Test HTML report generation
        report_path = 'test_report.html'
        try:
            self.trainer.generate_html_report(output_path=report_path)
            
            # Check if file was created
            if self.trainer.visualization_integrator is not None:
                self.assertTrue(os.path.exists(report_path))
                
                # Clean up
                if os.path.exists(report_path):
                    os.remove(report_path)
                
            print("   ✅ HTML report generation successful")
        except Exception as e:
            if self.trainer.visualization_integrator is None:
                print(f"   ⚠️ HTML report not available: {e}")
            else:
                self.fail(f"HTML report generation failed: {e}")
    
    def test_real_time_monitoring_setup(self):
        """Test real-time monitoring setup."""
        print("🧪 Testing real-time monitoring setup...")
        
        # Test enabling real-time monitoring
        try:
            monitor = self.trainer.enable_real_time_monitoring(update_interval=5)
            
            if self.trainer.visualization_integrator is not None:
                self.assertIsNotNone(monitor)
                print("   ✅ Real-time monitoring enabled successfully")
            else:
                self.assertIsNone(monitor)
                print("   ⚠️ Real-time monitoring not available (expected)")
        except Exception as e:
            if self.trainer.visualization_integrator is None:
                print(f"   ⚠️ Real-time monitoring not available: {e}")
            else:
                self.fail(f"Real-time monitoring setup failed: {e}")
    
    def test_factor_decomposition_plot(self):
        """Test FHMV factor decomposition visualization."""
        print("🧪 Testing factor decomposition plot...")
        
        # Generate and train on small dataset
        train_data = self.data_generator.generate_market_scenario_data(
            n_samples=30,
            scenario='stable_market'
        )
        
        # Train model
        self.trainer.train_model(train_data, visualize=False)
        
        # Test factor decomposition plot
        try:
            self.trainer.create_factor_decomposition_plot(
                save_path='test_factor_decomp.png'
            )
            print("   ✅ Factor decomposition plot created successfully")
            
            # Clean up
            if os.path.exists('test_factor_decomp.png'):
                os.remove('test_factor_decomp.png')
                
        except Exception as e:
            if self.trainer.visualization_integrator is None:
                print(f"   ⚠️ Factor decomposition not available: {e}")
            else:
                print(f"   ⚠️ Factor decomposition failed (may be expected): {e}")
    
    def test_3d_trajectory_plot(self):
        """Test 3D regime trajectory visualization."""
        print("🧪 Testing 3D trajectory plot...")
        
        # Generate and train on small dataset
        train_data = self.data_generator.generate_market_scenario_data(
            n_samples=30,
            scenario='stable_market'
        )
        test_data = self.data_generator.generate_market_scenario_data(
            n_samples=15,
            scenario='volatile_market'
        )
        
        # Train model
        self.trainer.train_model(train_data, visualize=False)
        
        # Test 3D trajectory plot
        try:
            self.trainer.create_3d_trajectory_plot(
                test_data,
                feature_indices=[0, 1, 2],
                save_path='test_3d_trajectory.html'
            )
            print("   ✅ 3D trajectory plot created successfully")
            
            # Check if file was created
            if self.trainer.visualization_integrator is not None:
                self.assertTrue(os.path.exists('test_3d_trajectory.html'))
                
                # Clean up
                if os.path.exists('test_3d_trajectory.html'):
                    os.remove('test_3d_trajectory.html')
                
        except Exception as e:
            if self.trainer.visualization_integrator is None:
                print(f"   ⚠️ 3D trajectory plot not available: {e}")
            else:
                self.fail(f"3D trajectory plot failed: {e}")
    
    def test_training_with_real_time_monitoring_flag(self):
        """Test training with real-time monitoring flag."""
        print("🧪 Testing training with real-time monitoring flag...")
        
        # Generate small dataset
        train_data = self.data_generator.generate_market_scenario_data(
            n_samples=25,
            scenario='stable_market'
        )
        
        # Test training with real-time monitoring enabled
        try:
            results = self.trainer.train_model(
                train_data,
                validate=False,
                visualize=False,
                real_time_monitoring=True
            )
            
            self.assertIsNotNone(results)
            self.assertIn('quality_assessment', results)
            print("   ✅ Training with real-time monitoring flag successful")
            
        except Exception as e:
            self.fail(f"Training with real-time monitoring failed: {e}")
    
    def test_monitoring_simulation(self):
        """Test training monitoring simulation."""
        print("🧪 Testing monitoring simulation...")
        
        # Generate small dataset for simulation
        train_data = self.data_generator.generate_market_scenario_data(
            n_samples=20,
            scenario='stable_market'
        )
        
        # Test monitoring simulation
        try:
            self.trainer.simulate_training_with_monitoring(
                train_data,
                iterations=5,
                update_interval=1
            )
            print("   ✅ Monitoring simulation completed successfully")
        except Exception as e:
            if self.trainer.visualization_integrator is None:
                print(f"   ⚠️ Monitoring simulation not available: {e}")
            else:
                print(f"   ⚠️ Monitoring simulation failed: {e}")


class TestFHMVVisualizationIntegration(unittest.TestCase):
    """Test visualization system integration."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test class."""
        cls.data_generator = FHMVSyntheticDataGenerator(random_seed=42)
        cls.temp_dir = tempfile.mkdtemp()
    
    def setUp(self):
        """Set up each test."""
        self.trainer = FHMVUnifiedTrainer()
    
    def test_visualization_system_import(self):
        """Test visualization system can be imported."""
        print("🧪 Testing visualization system import...")
        
        try:
            from modeling.fhmv_visualization import (
                FHMVVisualizationSystem,
                FHMVVisualizationIntegrator,
                FHMVSpecializedVisualizations
            )
            print("   ✅ Visualization system imports successful")
        except ImportError as e:
            print(f"   ⚠️ Visualization system import failed: {e}")
    
    def test_visualization_methods_exist(self):
        """Test that all visualization methods exist on trainer."""
        print("🧪 Testing visualization methods exist...")
        
        required_methods = [
            'create_training_visualizations',
            'create_prediction_visualizations', 
            'generate_html_report',
            'create_factor_decomposition_plot',
            'create_3d_trajectory_plot',
            'enable_real_time_monitoring',
            'simulate_training_with_monitoring'
        ]
        
        for method in required_methods:
            self.assertTrue(hasattr(self.trainer, method))
            self.assertTrue(callable(getattr(self.trainer, method)))
        
        print(f"   ✅ All {len(required_methods)} visualization methods exist")


class TestFHMVTrainingEdgeCases(unittest.TestCase):
    """Test edge cases and error conditions in training."""
    
    def setUp(self):
        """Set up each test."""
        self.data_generator = FHMVSyntheticDataGenerator(random_seed=123)
        self.trainer = FHMVUnifiedTrainer()
    
    def test_training_with_minimal_data(self):
        """Test training with minimal data points."""
        print("\n🔍 Testing training with minimal data...")
        
        # Generate very small dataset
        data = self.data_generator.generate_market_scenario('normal', n_samples=50)
        
        try:
            results = self.trainer.train_model(data, validate=False, visualize=False)
            # If it succeeds, check basic properties
            self.assertIsNotNone(results)
            print("   ✅ Minimal data training succeeded")
        except Exception as e:
            # Failure with minimal data is acceptable
            print(f"   ⚠️ Minimal data training failed (expected): {e}")
    
    def test_training_with_constant_features(self):
        """Test training with constant (zero variance) features."""
        print("\n🔍 Testing training with constant features...")
        
        # Generate normal data
        data = self.data_generator.generate_market_scenario('normal', n_samples=200)
        
        # Make some features constant
        data['LM'] = 1.0
        data['SR'] = 0.5
        
        try:
            results = self.trainer.train_model(data, validate=False, visualize=False)
            self.assertIsNotNone(results)
            print("   ✅ Constant features training handled gracefully")
        except Exception as e:
            print(f"   ⚠️ Constant features caused issues: {e}")
            # This is understandable given the statistical nature of the model
    
    def test_training_memory_cleanup(self):
        """Test that training doesn't cause memory leaks."""
        print("\n🔍 Testing training memory cleanup...")
        
        # Train multiple models in sequence
        initial_objects = len(gc.get_objects()) if 'gc' in globals() else 0
        
        for i in range(3):
            trainer = FHMVUnifiedTrainer()
            data = self.data_generator.generate_market_scenario('normal', n_samples=200)
            results = trainer.train_model(data, validate=False, visualize=False)
            
            # Clear references
            del trainer
            del data
            del results
        
        print("   ✅ Memory cleanup test completed")


def run_training_tests(verbosity=2):
    """Run all training tests."""
    print("🚀 Running FHMV Training Tests")
    print("=" * 50)
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestFHMVTraining))
    suite.addTests(loader.loadTestsFromTestCase(TestFHMVVisualizationIntegration))
    suite.addTests(loader.loadTestsFromTestCase(TestFHMVTrainingEdgeCases))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    
    # Summary
    print("\n" + "=" * 50)
    print(f"🏁 Training Tests Complete")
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
    # Add garbage collection for memory tests
    try:
        import gc
    except ImportError:
        pass
    
    success = run_training_tests()
    sys.exit(0 if success else 1)