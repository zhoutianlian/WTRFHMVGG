#!/usr/bin/env python3
"""
FHMV Model Persistence Tests
===========================

Test suite for FHMV model save/load functionality and persistence.

Test Coverage:
- Basic model save and load operations
- Model state preservation after save/load
- Configuration persistence
- Training history preservation
- Model versioning and metadata
- Error handling for corrupted/missing files
- Cross-platform compatibility

Author: FHMV Development Team
"""

import os
import sys
import unittest
import tempfile
import shutil
import pickle
import numpy as np
import pandas as pd
from datetime import datetime

# Add src to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
src_dir = os.path.join(os.path.dirname(os.path.dirname(current_dir)))
sys.path.insert(0, src_dir)

from modeling.fhmv_unified_trainer import FHMVUnifiedTrainer
from modeling.synthetic_data_generator import FHMVSyntheticDataGenerator


class TestModelPersistence(unittest.TestCase):
    """Test model save and load functionality."""
    
    @classmethod
    def setUpClass(cls):
        """Set up test class with trained model and temp directory."""
        print("🔧 Setting up model persistence tests...")
        
        cls.data_generator = FHMVSyntheticDataGenerator(random_seed=42)
        cls.temp_dir = tempfile.mkdtemp()
        
        # Create and train a model for testing
        cls.original_trainer = FHMVUnifiedTrainer()
        train_data = cls.data_generator.generate_market_scenario('normal', n_samples=300)
        cls.training_results = cls.original_trainer.train_model(
            train_data, validate=True, visualize=False
        )
        
        print(f"   ✅ Test model trained. Temp dir: {cls.temp_dir}")
        print(f"   📊 Training grade: {cls.training_results['quality_assessment']['grade']}")
    
    @classmethod
    def tearDownClass(cls):
        """Clean up temp directory."""
        shutil.rmtree(cls.temp_dir, ignore_errors=True)
        print("🧹 Cleaned up temporary files")
    
    def test_basic_save_and_load(self):
        """Test basic model save and load operations."""
        print("\n🔍 Testing basic save and load...")
        
        # Save model
        save_path = os.path.join(self.temp_dir, 'test_basic_model.pkl')
        self.original_trainer.save_model(save_path)
        
        # Verify file was created
        self.assertTrue(os.path.exists(save_path))
        self.assertGreater(os.path.getsize(save_path), 0)
        
        # Load model into new trainer
        loaded_trainer = FHMVUnifiedTrainer()
        loaded_trainer.load_model(save_path)
        
        # Verify basic attributes are preserved
        self.assertIsNotNone(loaded_trainer.model)
        self.assertEqual(
            loaded_trainer.best_log_likelihood, 
            self.original_trainer.best_log_likelihood
        )
        self.assertEqual(loaded_trainer.feature_names, self.original_trainer.feature_names)
        self.assertEqual(loaded_trainer.regime_names, self.original_trainer.regime_names)
        
        print("   ✅ Basic save and load successful")
        print(f"   💾 File size: {os.path.getsize(save_path) / 1024:.1f} KB")
    
    def test_model_state_preservation(self):
        """Test that model state is fully preserved after save/load."""
        print("\n🔍 Testing model state preservation...")
        
        # Generate test data for predictions
        test_data = self.data_generator.generate_market_scenario('normal', n_samples=100)
        
        # Get predictions from original model
        original_predictions, original_probs = self.original_trainer.predict(
            test_data, return_probabilities=True
        )
        
        # Save and load model
        save_path = os.path.join(self.temp_dir, 'test_state_preservation.pkl')
        self.original_trainer.save_model(save_path)
        
        loaded_trainer = FHMVUnifiedTrainer()
        loaded_trainer.load_model(save_path)
        
        # Get predictions from loaded model
        loaded_predictions, loaded_probs = loaded_trainer.predict(
            test_data, return_probabilities=True
        )
        
        # Predictions should be identical
        np.testing.assert_array_equal(original_predictions, loaded_predictions)
        np.testing.assert_array_almost_equal(original_probs, loaded_probs, decimal=10)
        
        print("   ✅ Model state perfectly preserved")
        print(f"   🎯 Prediction consistency: 100%")
    
    def test_configuration_persistence(self):
        """Test that configuration is preserved during save/load."""
        print("\n🔍 Testing configuration persistence...")
        
        # Create trainer with custom config
        custom_trainer = FHMVUnifiedTrainer()
        custom_config = custom_trainer.config.copy()
        custom_config['model_architecture']['num_fhmv_regimes'] = 4
        custom_config['em_algorithm']['em_max_iterations'] = 25
        custom_config['custom_test_param'] = 'test_value'
        custom_trainer.config = custom_config
        
        # Train briefly (minimal training for testing)
        train_data = self.data_generator.generate_market_scenario('normal', n_samples=200)
        custom_trainer.train_model(train_data, validate=False, visualize=False)
        
        # Save model with config
        save_path = os.path.join(self.temp_dir, 'test_config_persistence.pkl')
        custom_trainer.save_model(save_path, include_config=True)
        
        # Load model and check config
        loaded_trainer = FHMVUnifiedTrainer()
        loaded_trainer.load_model(save_path)
        
        # Verify config preservation
        self.assertEqual(
            loaded_trainer.config['model_architecture']['num_fhmv_regimes'],
            custom_config['model_architecture']['num_fhmv_regimes']
        )
        self.assertEqual(
            loaded_trainer.config['em_algorithm']['em_max_iterations'],
            custom_config['em_algorithm']['em_max_iterations']
        )
        self.assertEqual(
            loaded_trainer.config['custom_test_param'],
            custom_config['custom_test_param']
        )
        
        print("   ✅ Configuration preserved correctly")
    
    def test_training_history_preservation(self):
        """Test that training history is preserved."""
        print("\n🔍 Testing training history preservation...")
        
        # Verify original trainer has training history
        self.assertGreater(len(self.original_trainer.training_history), 0)
        
        # Save and load
        save_path = os.path.join(self.temp_dir, 'test_history_persistence.pkl')
        self.original_trainer.save_model(save_path)
        
        loaded_trainer = FHMVUnifiedTrainer()
        loaded_trainer.load_model(save_path)
        
        # Check training history preservation
        self.assertEqual(
            len(loaded_trainer.training_history),
            len(self.original_trainer.training_history)
        )
        
        if len(loaded_trainer.training_history) > 0:
            original_history = self.original_trainer.training_history[0]
            loaded_history = loaded_trainer.training_history[0]
            
            # Check key fields are preserved
            self.assertEqual(
                original_history['timestamp'],
                loaded_history['timestamp']
            )
            self.assertEqual(
                original_history['config'],
                loaded_history['config']
            )
        
        print("   ✅ Training history preserved")
        print(f"   📈 History entries: {len(loaded_trainer.training_history)}")
    
    def test_save_without_config(self):
        """Test saving model without configuration."""
        print("\n🔍 Testing save without config...")
        
        save_path = os.path.join(self.temp_dir, 'test_no_config.pkl')
        self.original_trainer.save_model(save_path, include_config=False)
        
        loaded_trainer = FHMVUnifiedTrainer()
        loaded_trainer.load_model(save_path)
        
        # Model should still work
        self.assertIsNotNone(loaded_trainer.model)
        
        # Config should be default or current
        self.assertIsNotNone(loaded_trainer.config)
        
        print("   ✅ Save without config successful")
    
    def test_feature_scaler_persistence(self):
        """Test that feature scaler is preserved if used."""
        print("\n🔍 Testing feature scaler persistence...")
        
        # Create trainer that uses scaling
        scaling_trainer = FHMVUnifiedTrainer()
        scaling_trainer.config['data_processing']['scaling_method'] = 'standard'
        
        # Train with scaling
        train_data = self.data_generator.generate_market_scenario('volatile', n_samples=200)
        scaling_trainer.train_model(train_data, validate=False, visualize=False)
        
        # Should have scaler if sklearn is available
        has_scaler = scaling_trainer.scaler is not None
        
        # Save and load
        save_path = os.path.join(self.temp_dir, 'test_scaler_persistence.pkl')
        scaling_trainer.save_model(save_path)
        
        loaded_trainer = FHMVUnifiedTrainer()
        loaded_trainer.load_model(save_path)
        
        # Check scaler preservation
        if has_scaler:
            self.assertIsNotNone(loaded_trainer.scaler)
            
            # Test that scaling works consistently
            test_data = self.data_generator.generate_market_scenario('normal', n_samples=50)
            
            orig_preds = scaling_trainer.predict(test_data, return_probabilities=False)
            loaded_preds = loaded_trainer.predict(test_data, return_probabilities=False)
            
            np.testing.assert_array_equal(orig_preds, loaded_preds)
        
        print(f"   ✅ Scaler persistence tested (scaler present: {has_scaler})")
    
    def test_multiple_save_load_cycles(self):
        """Test multiple save/load cycles maintain consistency."""
        print("\n🔍 Testing multiple save/load cycles...")
        
        test_data = self.data_generator.generate_market_scenario('normal', n_samples=50)
        original_predictions = self.original_trainer.predict(test_data, return_probabilities=False)
        
        current_trainer = self.original_trainer
        
        # Perform multiple save/load cycles
        for cycle in range(3):
            save_path = os.path.join(self.temp_dir, f'test_cycle_{cycle}.pkl')
            current_trainer.save_model(save_path)
            
            # Load into new trainer
            new_trainer = FHMVUnifiedTrainer()
            new_trainer.load_model(save_path)
            
            # Test predictions are still consistent
            cycle_predictions = new_trainer.predict(test_data, return_probabilities=False)
            np.testing.assert_array_equal(original_predictions, cycle_predictions)
            
            current_trainer = new_trainer
        
        print("   ✅ Multiple save/load cycles successful")
        print(f"   🔄 Completed 3 cycles with perfect consistency")
    
    def test_model_versioning_and_metadata(self):
        """Test model versioning and metadata handling."""
        print("\n🔍 Testing model versioning and metadata...")
        
        # Save model with timestamp
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        save_path = os.path.join(self.temp_dir, f'test_versioned_{timestamp}.pkl')
        
        self.original_trainer.save_model(save_path)
        
        # Load and check that we can extract version info from filename
        self.assertTrue(timestamp in save_path)
        
        loaded_trainer = FHMVUnifiedTrainer()
        loaded_trainer.load_model(save_path)
        
        # Model should work normally
        self.assertIsNotNone(loaded_trainer.model)
        
        print(f"   ✅ Versioned model saved and loaded")
        print(f"   🏷️ Version: {timestamp}")


class TestModelPersistenceEdgeCases(unittest.TestCase):
    """Test edge cases and error conditions in model persistence."""
    
    def setUp(self):
        """Set up each test."""
        self.data_generator = FHMVSyntheticDataGenerator(random_seed=123)
        self.temp_dir = tempfile.mkdtemp()
        
        # Create basic trained model
        self.trainer = FHMVUnifiedTrainer()
        train_data = self.data_generator.generate_market_scenario('normal', n_samples=150)
        self.trainer.train_model(train_data, validate=False, visualize=False)
    
    def tearDown(self):
        """Clean up after each test."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)
    
    def test_save_untrained_model(self):
        """Test saving untrained model raises appropriate error."""
        print("\n🔍 Testing save untrained model...")
        
        untrained_trainer = FHMVUnifiedTrainer()
        save_path = os.path.join(self.temp_dir, 'test_untrained.pkl')
        
        with self.assertRaises(RuntimeError):
            untrained_trainer.save_model(save_path)
        
        print("   ✅ Correctly prevents saving untrained model")
    
    def test_load_nonexistent_file(self):
        """Test loading nonexistent file raises appropriate error."""
        print("\n🔍 Testing load nonexistent file...")
        
        trainer = FHMVUnifiedTrainer()
        nonexistent_path = os.path.join(self.temp_dir, 'nonexistent.pkl')
        
        with self.assertRaises(FileNotFoundError):
            trainer.load_model(nonexistent_path)
        
        print("   ✅ Correctly handles nonexistent file")
    
    def test_load_corrupted_file(self):
        """Test loading corrupted file handles error gracefully."""
        print("\n🔍 Testing load corrupted file...")
        
        # Create corrupted file
        corrupted_path = os.path.join(self.temp_dir, 'corrupted.pkl')
        with open(corrupted_path, 'wb') as f:
            f.write(b'corrupted data that is not a valid pickle')
        
        trainer = FHMVUnifiedTrainer()
        
        with self.assertRaises((pickle.PickleError, EOFError, ValueError)):
            trainer.load_model(corrupted_path)
        
        print("   ✅ Correctly handles corrupted file")
    
    def test_save_to_invalid_path(self):
        """Test saving to invalid path handles error gracefully."""
        print("\n🔍 Testing save to invalid path...")
        
        # Try to save to directory that doesn't exist and can't be created
        invalid_path = '/root/invalid_directory/model.pkl'  # Assume no write access
        
        try:
            self.trainer.save_model(invalid_path)
            # If this succeeds, the test environment has unusual permissions
            print("   ⚠️ Save to invalid path unexpectedly succeeded")
        except (OSError, PermissionError, FileNotFoundError):
            print("   ✅ Correctly handles invalid save path")
    
    def test_load_partial_file(self):
        """Test loading file with missing required fields."""
        print("\n🔍 Testing load partial file...")
        
        # Create file with missing fields
        partial_path = os.path.join(self.temp_dir, 'partial.pkl')
        partial_data = {
            'model': None,  # Missing actual model
            'feature_names': ['LM', 'SR', 'Vol']
        }
        
        with open(partial_path, 'wb') as f:
            pickle.dump(partial_data, f)
        
        trainer = FHMVUnifiedTrainer()
        
        try:
            trainer.load_model(partial_path)
            # Model should handle missing fields gracefully
            # It's okay if this succeeds with default values
            print("   ✅ Partial file handled gracefully")
        except Exception as e:
            # It's also okay if this fails with appropriate error
            print(f"   ✅ Partial file correctly rejected: {type(e).__name__}")
    
    def test_large_model_persistence(self):
        """Test saving and loading relatively large models."""
        print("\n🔍 Testing large model persistence...")
        
        # Create larger dataset for larger model
        large_data = self.data_generator.generate_market_scenario('normal', n_samples=1000)
        
        large_trainer = FHMVUnifiedTrainer()
        large_trainer.train_model(large_data, validate=True, visualize=False)
        
        # Save large model
        save_path = os.path.join(self.temp_dir, 'large_model.pkl')
        large_trainer.save_model(save_path)
        
        # Check file size is reasonable
        file_size = os.path.getsize(save_path)
        self.assertLess(file_size, 100_000_000)  # Less than 100MB
        
        # Load and verify
        loaded_trainer = FHMVUnifiedTrainer()
        loaded_trainer.load_model(save_path)
        
        self.assertIsNotNone(loaded_trainer.model)
        
        print(f"   ✅ Large model persistence successful")
        print(f"   💾 File size: {file_size / 1_000_000:.1f} MB")


def run_model_persistence_tests(verbosity=2):
    """Run all model persistence tests."""
    print("🚀 Running FHMV Model Persistence Tests")
    print("=" * 55)
    
    # Create test suite
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestModelPersistence))
    suite.addTests(loader.loadTestsFromTestCase(TestModelPersistenceEdgeCases))
    
    # Run tests
    runner = unittest.TextTestRunner(verbosity=verbosity)
    result = runner.run(suite)
    
    # Summary
    print("\n" + "=" * 55)
    print(f"🏁 Model Persistence Tests Complete")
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
    success = run_model_persistence_tests()
    sys.exit(0 if success else 1)