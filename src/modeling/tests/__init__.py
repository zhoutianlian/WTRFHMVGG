"""
FHMV Model Testing Suite
=======================

Comprehensive test suite for the FHMV unified training system.

Test modules:
- test_training.py: Training functionality tests
- test_prediction.py: Prediction and inference tests  
- test_data_generation.py: Synthetic data generation tests
- test_model_persistence.py: Model save/load tests
- test_integration.py: End-to-end integration tests

Usage:
    # Run all tests
    python src/modeling/tests/run_all_tests.py
    
    # Run specific test module
    python -m pytest src/modeling/tests/test_training.py
    
    # Run with coverage
    python -m pytest src/modeling/tests/ --cov=src.modeling
"""

__version__ = "1.0.0"
__author__ = "FHMV Development Team"