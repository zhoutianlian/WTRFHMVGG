#!/usr/bin/env python3
"""
FHMV End-to-End Test Workflows
==============================

Complete testing workflows that integrate data generation, training,
prediction, evaluation, and visualization.

Author: FHMV Development Team
"""

import os
import sys
import unittest
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from datetime import datetime
import tempfile
import json
from pathlib import Path

# Add project root to path
current_dir = Path(__file__).parent
project_root = current_dir.parent.parent.parent
sys.path.insert(0, str(project_root))

from modeling.fhmv_unified_trainer import FHMVUnifiedTrainer
from modeling.tests.test_scenarios import AdvancedTestScenarios, generate_comprehensive_test_suite
from modeling.tests.test_config import TestConfig
from modeling.tests.test_utils import TestUtils


class FHMVEndToEndWorkflows(unittest.TestCase):
    """End-to-end workflow tests for FHMV system."""

    @classmethod
    def setUpClass(cls):
        """Set up test class."""
        cls.test_config = TestConfig('full')
        cls.scenarios = AdvancedTestScenarios()
        cls.utils = TestUtils()
        cls.temp_dir = tempfile.mkdtemp()
        print(f"🔧 End-to-end workflow tests initialized. Temp dir: {cls.temp_dir}")

    def test_complete_pipeline_workflow(self):
        """Test complete pipeline: Generate → Train → Predict → Evaluate → Visualize."""
        print("\n🔄 Testing Complete Pipeline Workflow")
        print("=" * 60)

        workflow_results = {}

        # Step 1: Generate synthetic data
        print("\n📊 Step 1: Generating synthetic data...")
        with self.utils.timer("Data Generation"):
            train_data = self.scenarios.base_generator.generate_market_scenario('normal', 1000)
            test_data = self.scenarios.base_generator.generate_market_scenario('volatile', 300)

        self.assertEqual(len(train_data), 1000)
        self.assertEqual(len(test_data), 300)

        workflow_results['data_generation'] = {
            'train_samples': len(train_data),
            'test_samples': len(test_data),
            'train_regimes': train_data['regime'].value_counts().to_dict(),
            'test_regimes': test_data['regime'].value_counts().to_dict()
        }

        # Step 2: Train model
        print("\n🎯 Step 2: Training FHMV model...")
        trainer = FHMVUnifiedTrainer()

        with self.utils.timer("Model Training"):
            training_results = trainer.train_model(
                train_data,
                validate=True,
                visualize=False,
                real_time_monitoring=False
            )

        self.assertIsNotNone(training_results)
        self.assertIn('quality_assessment', training_results)

        workflow_results['training'] = {
            'quality_grade': training_results['quality_assessment']['grade'],
            'quality_score': training_results['quality_assessment']['score'],
            'train_likelihood': training_results.get('train_likelihood', None),
            'training_attempts': len(training_results.get('training_attempts', []))
        }

        print(f"   ✅ Training completed: Grade={training_results['quality_assessment']['grade']}")

        # Step 3: Make predictions
        print("\n🔮 Step 3: Making predictions on test data...")
        with self.utils.timer("Prediction"):
            predictions, probabilities = trainer.predict(test_data, return_probabilities=True)

        self.assertEqual(len(predictions), len(test_data))
        self.assertEqual(probabilities.shape, (len(test_data), 6))

        # Validate predictions
        valid, issues = self.utils.validate_regime_predictions(predictions)
        self.assertTrue(valid, f"Prediction validation failed: {issues}")

        workflow_results['prediction'] = {
            'num_predictions': len(predictions),
            'regime_distribution': np.bincount(predictions, minlength=6).tolist(),
            'mean_confidence': np.max(probabilities, axis=1).mean()
        }

        # Step 4: Evaluate model performance
        print("\n📈 Step 4: Evaluating model performance...")
        evaluation_results = trainer.evaluate_model(test_data)

        workflow_results['evaluation'] = evaluation_results

        print(f"   ✅ Evaluation completed: Accuracy={evaluation_results.get('accuracy', 'N/A'):.3f}")

        # Step 5: Generate visualizations
        print("\n🎨 Step 5: Generating visualizations...")
        viz_dir = os.path.join(self.temp_dir, 'pipeline_viz')
        os.makedirs(viz_dir, exist_ok=True)

        if trainer.visualization_integrator:
            try:
                trainer.visualization_integrator.visualize_training(save_dir=viz_dir)
                trainer.visualization_integrator.visualize_predictions(test_data, save_dir=viz_dir)
                print("   ✅ Visualizations generated successfully")
                workflow_results['visualization'] = {'status': 'success', 'output_dir': viz_dir}
            except Exception as e:
                print(f"   ⚠️ Visualization failed: {e}")
                workflow_results['visualization'] = {'status': 'failed', 'error': str(e)}
        else:
            print("   ⚠️ Visualization not available")
            workflow_results['visualization'] = {'status': 'not_available'}

        # Save workflow results
        results_path = os.path.join(self.temp_dir, 'pipeline_results.json')
        with open(results_path, 'w') as f:
            json.dump(workflow_results, f, indent=2, default=str)

        print(f"\n📋 Workflow results saved: {results_path}")
        print("=" * 60)

        # Final assertions
        self.assertGreater(workflow_results['evaluation'].get('accuracy', 0), 0.3)
        self.assertGreater(workflow_results['training']['quality_score'], 50)

    def test_multi_scenario_workflow(self):
        """Test workflow across multiple market scenarios."""
        print("\n🔄 Testing Multi-Scenario Workflow")
        print("=" * 60)

        scenarios_to_test = ['normal', 'volatile', 'trending', 'crisis']
        scenario_results = {}

        for scenario in scenarios_to_test:
            print(f"\n📊 Testing scenario: {scenario}")

            # Generate data
            data = self.scenarios.base_generator.generate_market_scenario(scenario, 800)

            # Split data
            train_size = int(0.7 * len(data))
            train_data = data[:train_size]
            test_data = data[train_size:]

            # Train model
            trainer = FHMVUnifiedTrainer()
            training_results = trainer.train_model(train_data, validate=False, visualize=False)

            # Evaluate on test data
            eval_results = trainer.evaluate_model(test_data)

            # Store results
            scenario_results[scenario] = {
                'training_quality': training_results['quality_assessment']['grade'],
                'training_score': training_results['quality_assessment']['score'],
                'test_accuracy': eval_results.get('accuracy', 0),
                'test_likelihood': eval_results.get('log_likelihood', -np.inf)
            }

            print(f"   Grade: {training_results['quality_assessment']['grade']}, "
                  f"Accuracy: {eval_results.get('accuracy', 0):.3f}")

        # Compare scenario performance
        print("\n📊 Scenario Comparison:")
        print("-" * 50)
        for scenario, results in scenario_results.items():
            print(f"{scenario:15} | Grade: {results['training_quality']:10} | "
                  f"Score: {results['training_score']:5.1f} | "
                  f"Accuracy: {results['test_accuracy']:5.3f}")

        # Find best performing scenario
        best_scenario = max(scenario_results.keys(),
                          key=lambda s: scenario_results[s]['training_score'])
        print(f"\n🏆 Best performing scenario: {best_scenario}")

    def test_stress_testing_workflow(self):
        """Test workflow under stress conditions."""
        print("\n🔄 Testing Stress Testing Workflow")
        print("=" * 60)

        stress_scenarios = {
            'extreme_outliers': self.scenarios.generate_extreme_outlier_scenario(500),
            'missing_data': self.scenarios.generate_missing_data_scenario(500, missing_ratio=0.2),
            'sparse_regime': self.scenarios.generate_sparse_regime_scenario(500, dominant_ratio=0.9),
            'market_crash': self.scenarios.generate_market_crash_scenario(500)
        }

        stress_results = {}

        for scenario_name, data in stress_scenarios.items():
            print(f"\n🧪 Testing stress scenario: {scenario_name}")

            try:
                # Train model
                trainer = FHMVUnifiedTrainer()
                training_results = trainer.train_model(data, validate=False, visualize=False)

                # Check if model trained successfully
                success = training_results is not None
                quality_grade = training_results.get('quality_assessment', {}).get('grade', 'Failed')

                stress_results[scenario_name] = {
                    'success': success,
                    'quality_grade': quality_grade,
                    'error': None
                }

                print(f"   ✅ Training successful: Grade={quality_grade}")

            except Exception as e:
                stress_results[scenario_name] = {
                    'success': False,
                    'quality_grade': 'Failed',
                    'error': str(e)
                }
                print(f"   ❌ Training failed: {e}")

        # Summary
        print("\n📊 Stress Test Summary:")
        print("-" * 50)
        successful = sum(1 for r in stress_results.values() if r['success'])
        print(f"Successful: {successful}/{len(stress_results)}")

        for scenario, result in stress_results.items():
            status = "✅" if result['success'] else "❌"
            print(f"{status} {scenario:20} | Grade: {result['quality_grade']}")

    def test_model_comparison_workflow(self):
        """Test workflow for comparing different model configurations."""
        print("\n🔄 Testing Model Comparison Workflow")
        print("=" * 60)

        # Generate common dataset
        data = self.scenarios.base_generator.generate_market_scenario('mixed', 1000)
        train_size = int(0.8 * len(data))
        train_data = data[:train_size]
        test_data = data[train_size:]

        # Different model configurations to compare
        model_configs = {
            'default': {},
            'reduced_regimes': {
                'model_architecture': {'num_fhmv_regimes': 4}
            },
            'more_iterations': {
                'em_algorithm': {'em_max_iterations': 100}
            },
            'strict_convergence': {
                'em_algorithm': {'em_tolerance': 1e-5}
            }
        }

        comparison_results = {}

        for config_name, custom_config in model_configs.items():
            print(f"\n🔧 Testing configuration: {config_name}")

            # Create trainer with custom config
            trainer = FHMVUnifiedTrainer()
            if custom_config:
                trainer.config.update(custom_config)

            # Train model
            with self.utils.timer(f"Training {config_name}"):
                training_results = trainer.train_model(train_data, validate=False, visualize=False)

            # Evaluate on test data
            eval_results = trainer.evaluate_model(test_data)

            # Store results
            comparison_results[config_name] = {
                'training_time': trainer.training_history[-1]['results'].get('training_attempts', [{}])[0].get('training_time', 0),
                'quality_score': training_results['quality_assessment']['score'],
                'test_accuracy': eval_results.get('accuracy', 0),
                'test_likelihood': eval_results.get('log_likelihood', -np.inf)
            }

            print(f"   Score: {training_results['quality_assessment']['score']:.1f}, "
                  f"Accuracy: {eval_results.get('accuracy', 0):.3f}")

        # Compare results
        print("\n📊 Model Configuration Comparison:")
        print("-" * 70)
        print(f"{'Config':20} | {'Score':>6} | {'Accuracy':>8} | {'Time (s)':>8}")
        print("-" * 70)

        for config_name, results in comparison_results.items():
            print(f"{config_name:20} | {results['quality_score']:6.1f} | "
                  f"{results['test_accuracy']:8.3f} | {results['training_time']:8.1f}")

    def test_incremental_learning_workflow(self):
        """Test workflow for incremental/online learning scenarios."""
        print("\n🔄 Testing Incremental Learning Workflow")
        print("=" * 60)

        # Generate data in batches
        batch_size = 200
        num_batches = 5
        total_samples = batch_size * num_batches

        # Generate all data
        all_data = self.scenarios.generate_regime_cycle_scenario(total_samples)

        # Initial training
        print("\n📊 Initial training on first batch...")
        trainer = FHMVUnifiedTrainer()
        initial_batch = all_data[:batch_size]
        trainer.train_model(initial_batch, validate=False, visualize=False)

        # Track performance over time
        incremental_results = []

        for batch_idx in range(1, num_batches):
            print(f"\n📊 Processing batch {batch_idx + 1}/{num_batches}...")

            # Get next batch
            start_idx = batch_idx * batch_size
            end_idx = start_idx + batch_size
            new_batch = all_data[start_idx:end_idx]

            # Evaluate on new data before retraining
            pre_eval = trainer.evaluate_model(new_batch)

            # Retrain on combined data (simple approach)
            combined_data = pd.concat([initial_batch, new_batch])
            trainer.train_model(combined_data, validate=False, visualize=False)

            # Evaluate after retraining
            post_eval = trainer.evaluate_model(new_batch)

            # Store results
            incremental_results.append({
                'batch': batch_idx + 1,
                'pre_accuracy': pre_eval.get('accuracy', 0),
                'post_accuracy': post_eval.get('accuracy', 0),
                'improvement': post_eval.get('accuracy', 0) - pre_eval.get('accuracy', 0)
            })

            print(f"   Pre-training accuracy: {pre_eval.get('accuracy', 0):.3f}")
            print(f"   Post-training accuracy: {post_eval.get('accuracy', 0):.3f}")

            # Update initial batch for next iteration
            initial_batch = combined_data

        # Summary
        print("\n📊 Incremental Learning Summary:")
        print("-" * 50)
        for result in incremental_results:
            print(f"Batch {result['batch']}: "
                  f"Pre={result['pre_accuracy']:.3f}, "
                  f"Post={result['post_accuracy']:.3f}, "
                  f"Improvement={result['improvement']:+.3f}")

    def test_visualization_workflow(self):
        """Test comprehensive visualization workflow."""
        print("\n🔄 Testing Visualization Workflow")
        print("=" * 60)

        # Generate data and train model
        data = self.scenarios.base_generator.generate_market_scenario('mixed', 500)
        trainer = FHMVUnifiedTrainer()
        trainer.train_model(data, validate=True, visualize=False)

        # Test different visualization capabilities
        viz_tests = {
            'training_dashboard': lambda: trainer.visualization_integrator.visualize_training()
                                         if trainer.visualization_integrator else None,
            'prediction_analysis': lambda: trainer.visualization_integrator.visualize_predictions(data)
                                          if trainer.visualization_integrator else None,
            'html_report': lambda: trainer.visualization_integrator.generate_full_report(data)
                                  if trainer.visualization_integrator else None
        }

        viz_results = {}

        for viz_name, viz_func in viz_tests.items():
            print(f"\n🎨 Testing {viz_name}...")
            try:
                viz_func()
                viz_results[viz_name] = 'success'
                print(f"   ✅ {viz_name} completed successfully")
            except Exception as e:
                viz_results[viz_name] = f'failed: {str(e)}'
                print(f"   ❌ {viz_name} failed: {e}")

        # Summary
        successful_viz = sum(1 for r in viz_results.values() if r == 'success')
        print(f"\n📊 Visualization Summary: {successful_viz}/{len(viz_results)} successful")


class FHMVWorkflowIntegration(unittest.TestCase):
    """Integration tests for workflow components."""

    def test_data_pipeline_integration(self):
        """Test data generation → preprocessing → training pipeline."""
        print("\n🔄 Testing Data Pipeline Integration")

        # Generate raw data
        scenarios = AdvancedTestScenarios()
        raw_data = scenarios.generate_feature_correlation_scenario(500)

        # Validate data structure
        required_columns = ['regime', 'timestamp'] + scenarios.base_generator.feature_names
        for col in required_columns:
            self.assertIn(col, raw_data.columns)

        # Train model
        trainer = FHMVUnifiedTrainer()
        results = trainer.train_model(raw_data, validate=False, visualize=False)

        # Verify successful training
        self.assertIsNotNone(results)
        self.assertGreater(results['quality_assessment']['score'], 0)

    def test_model_persistence_workflow(self):
        """Test model save → load → predict workflow."""
        print("\n🔄 Testing Model Persistence Workflow")

        # Train model
        data = AdvancedTestScenarios().base_generator.generate_market_scenario('normal', 500)
        trainer1 = FHMVUnifiedTrainer()
        trainer1.train_model(data, validate=False, visualize=False)

        # Save model
        with TestUtils.temporary_model_file() as model_path:
            trainer1.save_model(model_path)
            self.assertTrue(os.path.exists(model_path))

            # Load model in new trainer
            trainer2 = FHMVUnifiedTrainer()
            trainer2.load_model(model_path)

            # Compare predictions
            test_data = data.iloc[:100]
            pred1 = trainer1.predict(test_data)
            pred2 = trainer2.predict(test_data)

            np.testing.assert_array_equal(pred1, pred2)


def run_workflow_tests(verbosity=2):
    """Run all workflow tests."""
    print("🚀 Running FHMV End-to-End Workflow Tests")
    print("=" * 60)

    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(FHMVEndToEndWorkflows))
    suite.addTests(loader.loadTestsFromTestCase(FHMVWorkflowIntegration))

    # Run tests
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)

    # Summary
    print("\n" + "=" * 60)
    print(f"🏁 Workflow Tests Complete")
    print(f"   Tests run: {result.testsRun}")
    print(f"   Failures: {len(result.failures)}")
    print(f"   Errors: {len(result.errors)}")

    success = len(result.failures) + len(result.errors) == 0
    print(f"🎯 Overall result: {'✅ PASS' if success else '❌ FAIL'}")

    return success


if __name__ == "__main__":
    success = run_workflow_tests()
    sys.exit(0 if success else 1)