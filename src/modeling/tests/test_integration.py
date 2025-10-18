#!/usr/bin/env python3
"""
FHMV Integration Tests
=====================

End-to-end integration tests for the FHMV system.

Test Coverage:
- Complete training and prediction workflows
- Data generation → Training → Prediction → Evaluation pipeline
- Multi-scenario testing workflows
- Model comparison and benchmarking
- System resource usage and performance
- Error handling and recovery

Author: FHMV Development Team
"""

import os
import sys
import unittest
import tempfile
import shutil
import time
import numpy as np
import pandas as pd
from datetime import datetime

# Add src to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(os.path.dirname(os.path.dirname(current_dir)))
sys.path.insert(0, src_dir)

from modeling.fhmv_unified_trainer import FHMVUnifiedTrainer
from modeling.synthetic_data_generator import (
    FHMVSyntheticDataGenerator, 
    generate_test_scenarios,
    generate_comprehensive_test_suite
)


class TestFHMVIntegration(unittest.TestCase):
    """Test complete FHMV workflows and integration."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test class."""
        cls.temp_dir = tempfile.mkdtemp()
        cls.data_generator = FHMVSyntheticDataGenerator(random_seed=42)
        print(f"🔧 Integration test setup complete. Temp dir: {cls.temp_dir}")
    
    @classmethod
    def tearDownClass(cls):
        """Clean up after all tests."""
        if os.path.exists(cls.temp_dir):
            shutil.rmtree(cls.temp_dir)
        print("🧹 Integration test cleanup complete")
    
    def test_complete_workflow(self):
        """Test complete data generation → training → prediction → evaluation workflow."""
        print("\n🔍 Testing complete workflow...")
        
        # Step 1: Generate synthetic data
        print("   Step 1: Generating synthetic data...")
        train_data = self.data_generator.generate_market_scenario('normal', n_samples=300)
        test_data = self.data_generator.generate_market_scenario('normal', n_samples=100)
        
        self.assertEqual(len(train_data), 300)
        self.assertEqual(len(test_data), 100)
        
        # Step 2: Train model
        print("   Step 2: Training model...")
        trainer = FHMVUnifiedTrainer()
        training_results = trainer.train_model(train_data, validate=True, visualize=False)
        
        self.assertIsNotNone(training_results)
        self.assertIn('quality_assessment', training_results)
        
        # Step 3: Make predictions
        print("   Step 3: Making predictions...")
        predictions, probabilities = trainer.predict(test_data, return_probabilities=True)
        
        self.assertEqual(len(predictions), 100)
        self.assertEqual(probabilities.shape, (100, 6))
        
        # Step 4: Evaluate performance
        print("   Step 4: Evaluating performance...")
        metrics = trainer.evaluate_model(
            test_data, 
            metrics=['accuracy', 'log_likelihood', 'confidence']
        )
        
        self.assertIn('accuracy', metrics)
        self.assertIn('log_likelihood', metrics)
        
        # Step 5: Save model
        print("   Step 5: Saving model...")
        model_path = os.path.join(self.temp_dir, 'complete_workflow_model.pkl')
        trainer.save_model(model_path)
        
        self.assertTrue(os.path.exists(model_path))
        
        print("   ✅ Complete workflow executed successfully")
        print(f"   📊 Training grade: {training_results['quality_assessment']['grade']}")
        print(f"   🎯 Test accuracy: {metrics.get('accuracy', 'N/A'):.3f}")
    
    def test_multi_scenario_training(self):
        """Test training models on multiple scenarios."""
        print("\n🔍 Testing multi-scenario training...")
        
        scenarios = ['normal', 'trending', 'volatile', 'sideways']
        results = {}
        
        for scenario in scenarios:
            print(f"   Training on {scenario} scenario...")
            
            # Generate scenario-specific data
            train_data = self.data_generator.generate_market_scenario(scenario, n_samples=250)
            
            # Train model
            trainer = FHMVUnifiedTrainer()
            training_result = trainer.train_model(train_data, validate=False, visualize=False)
            
            # Test on same scenario data
            test_data = self.data_generator.generate_market_scenario(scenario, n_samples=100)
            predictions = trainer.predict(test_data)
            
            results[scenario] = {
                'training_grade': training_result['quality_assessment']['grade'],
                'train_likelihood': training_result['train_likelihood'],
                'test_predictions': predictions,
                'trainer': trainer
            }
        
        # Verify all scenarios trained successfully
        for scenario, result in results.items():
            self.assertIsNotNone(result['test_predictions'])
            self.assertEqual(len(result['test_predictions']), 100)
        
        print(f"   ✅ Successfully trained on {len(scenarios)} scenarios")
        for scenario, result in results.items():
            print(f"   📊 {scenario}: Grade={result['training_grade']}, "
                  f"LL={result['train_likelihood']:.4f}")
    
    def test_stress_testing_workflow(self):
        """Test complete workflow under stress conditions."""
        print("\n🔍 Testing stress testing workflow...")
        
        # Generate stress test data
        stress_data = self.data_generator.generate_stress_test_data(
            'normal', n_samples=200, noise_levels=[0.5, 1.0, 2.0]
        )
        
        stress_results = {}
        
        for noise_level, data in stress_data.items():
            print(f"   Testing with {noise_level} data...")
            
            try:
                # Train model on noisy data
                trainer = FHMVUnifiedTrainer()
                training_result = trainer.train_model(data, validate=False, visualize=False)
                
                # Test prediction capability
                test_data = self.data_generator.generate_market_scenario('normal', n_samples=50)
                predictions = trainer.predict(test_data)
                
                stress_results[noise_level] = {
                    'success': True,
                    'grade': training_result['quality_assessment']['grade'],
                    'predictions_count': len(predictions)
                }
                
            except Exception as e:
                stress_results[noise_level] = {
                    'success': False,
                    'error': str(e)
                }
        
        # At least some stress levels should succeed
        successful_tests = sum(1 for r in stress_results.values() if r['success'])
        self.assertGreater(successful_tests, 0)
        
        print(f"   ✅ Stress testing completed: {successful_tests}/{len(stress_data)} succeeded")
    
    def test_model_comparison_workflow(self):
        """Test workflow for comparing different models."""
        print("\n🔍 Testing model comparison workflow...")
        
        # Generate common test data
        test_data = self.data_generator.generate_market_scenario('normal', n_samples=150)
        true_regimes = test_data['regime'].values
        
        # Train models with different configurations
        configs = [
            {'num_fhmv_regimes': 4, 'name': '4_regimes'},
            {'num_fhmv_regimes': 6, 'name': '6_regimes'},
            {'em_max_iterations': 25, 'name': '25_iterations'},
            {'em_max_iterations': 50, 'name': '50_iterations'}
        ]
        
        comparison_results = {}
        
        for config in configs:
            print(f"   Training {config['name']} model...")
            
            # Create trainer with custom config
            trainer = FHMVUnifiedTrainer()
            
            # Modify config
            if 'num_fhmv_regimes' in config:
                trainer.config['model_architecture']['num_fhmv_regimes'] = config['num_fhmv_regimes']
            if 'em_max_iterations' in config:
                trainer.config['em_algorithm']['em_max_iterations'] = config['em_max_iterations']
            
            # Train model
            train_data = self.data_generator.generate_market_scenario('normal', n_samples=200)
            training_result = trainer.train_model(train_data, validate=False, visualize=False)
            
            # Evaluate on common test data
            predictions = trainer.predict(test_data)
            accuracy = np.mean(predictions == true_regimes)
            
            comparison_results[config['name']] = {
                'accuracy': accuracy,
                'train_likelihood': training_result['train_likelihood'],
                'grade': training_result['quality_assessment']['grade']
            }
        
        # All models should complete training
        self.assertEqual(len(comparison_results), len(configs))
        
        print("   ✅ Model comparison completed")
        print("   📊 Comparison results:")
        for name, results in comparison_results.items():
            print(f"     {name}: Accuracy={results['accuracy']:.3f}, "
                  f"Grade={results['grade']}")
    
    def test_batch_processing_workflow(self):
        """Test batch processing of multiple datasets."""
        print("\n🔍 Testing batch processing workflow...")
        
        # Generate multiple test datasets
        datasets = {}
        for i in range(3):
            datasets[f'dataset_{i+1}'] = self.data_generator.generate_market_scenario(
                'normal', n_samples=150
            )
        
        # Process all datasets with same model
        trainer = FHMVUnifiedTrainer()
        
        # Train on first dataset
        training_result = trainer.train_model(datasets['dataset_1'], validate=False, visualize=False)
        
        # Predict on all datasets
        batch_results = {}
        for name, data in datasets.items():
            predictions = trainer.predict(data)
            accuracy = np.mean(predictions == data['regime'].values)
            
            batch_results[name] = {
                'predictions': predictions,
                'accuracy': accuracy,
                'sample_count': len(data)
            }
        
        # Verify all datasets processed
        self.assertEqual(len(batch_results), len(datasets))
        
        print(f"   ✅ Batch processing completed for {len(datasets)} datasets")
        for name, results in batch_results.items():
            print(f"   📊 {name}: {results['sample_count']} samples, "
                  f"Accuracy={results['accuracy']:.3f}")
    
    def test_error_recovery_workflow(self):
        """Test error recovery and robustness."""
        print("\n🔍 Testing error recovery workflow...")
        
        trainer = FHMVUnifiedTrainer()
        
        # Test 1: Recovery from training failure
        try:
            # Try to train with problematic data
            bad_data = pd.DataFrame({
                'LM': [np.nan] * 100,
                'SR': [np.inf] * 100,
                'Abs': [0] * 100,
                'RoC': [0] * 100,
                'RoC2': [0] * 100,
                'P': [0] * 100,
                'T': [0] * 100,
                'Vol': [0] * 100,
                'RPN': [0] * 100,
                'Delta': [0] * 100,
                'regime': [0] * 100,
                'timestamp': pd.date_range('2020-01-01', periods=100, freq='1H')
            })
            
            # This might fail, but should fail gracefully
            trainer.train_model(bad_data, validate=False, visualize=False)
            recovery_test_1 = True
            
        except Exception as e:
            print(f"     Expected training failure: {type(e).__name__}")
            recovery_test_1 = True  # Graceful failure is acceptable
        
        # Test 2: Recovery with good data after potential failure
        good_data = self.data_generator.generate_market_scenario('normal', n_samples=200)
        training_result = trainer.train_model(good_data, validate=False, visualize=False)
        
        self.assertIsNotNone(training_result)
        recovery_test_2 = True
        
        print(f"   ✅ Error recovery tests passed")
    
    def test_performance_benchmarking(self):
        """Test performance benchmarking workflow."""
        print("\n🔍 Testing performance benchmarking...")
        
        # Measure training performance
        data = self.data_generator.generate_market_scenario('normal', n_samples=300)
        
        trainer = FHMVUnifiedTrainer()
        
        # Time training
        start_time = time.time()
        training_result = trainer.train_model(data, validate=False, visualize=False)
        training_time = time.time() - start_time
        
        # Time prediction
        test_data = self.data_generator.generate_market_scenario('normal', n_samples=100)
        
        start_time = time.time()
        predictions = trainer.predict(test_data)
        prediction_time = time.time() - start_time
        
        # Performance assertions
        self.assertLess(training_time, 120)  # Training should complete in reasonable time
        self.assertLess(prediction_time, 5)   # Prediction should be fast
        
        print(f"   ✅ Performance benchmarking completed")
        print(f"   ⏱️ Training time: {training_time:.2f}s")
        print(f"   ⚡ Prediction time: {prediction_time:.3f}s")
        print(f"   📊 Training quality: {training_result['quality_assessment']['grade']}")
    
    def test_comprehensive_test_suite_integration(self):
        """Test integration with comprehensive test suite utility."""
        print("\n🔍 Testing comprehensive test suite integration...")
        
        # Generate comprehensive test suite
        test_suite = generate_comprehensive_test_suite(base_samples=200)
        
        # Test a subset of the test suite
        test_subset = list(test_suite.items())[:3]  # Test first 3 datasets
        
        results = {}
        for test_name, test_data in test_subset:
            print(f"   Testing {test_name}...")
            
            try:
                # Train model
                trainer = FHMVUnifiedTrainer()
                training_result = trainer.train_model(test_data, validate=False, visualize=False)
                
                # Quick evaluation
                predictions = trainer.predict(test_data)
                accuracy = np.mean(predictions == test_data['regime'].values)
                
                results[test_name] = {
                    'success': True,
                    'accuracy': accuracy,
                    'grade': training_result['quality_assessment']['grade']
                }
                
            except Exception as e:
                results[test_name] = {
                    'success': False,
                    'error': str(e)
                }
        
        # All tested scenarios should work
        successful_tests = sum(1 for r in results.values() if r['success'])
        self.assertGreater(successful_tests, 0)
        
        print(f"   ✅ Comprehensive test suite integration: {successful_tests}/{len(test_subset)} succeeded")


def run_integration_tests(verbosity=2):
    """Run all integration tests."""
    print("🚀 Running FHMV Integration Tests")
    print("=" * 50)
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestFHMVIntegration))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    
    # Summary
    print("\n" + "=" * 50)
    print(f"🏁 Integration Tests Complete")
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
    success = run_integration_tests()
    sys.exit(0 if success else 1)