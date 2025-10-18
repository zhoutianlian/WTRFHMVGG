#!/usr/bin/env python3
"""
FHMV Test Utilities
==================

Common utilities, fixtures, and helper functions for FHMV test suite.

Author: FHMV Development Team
"""

import os
import sys
import time
import json
import pickle
import psutil
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any, Callable
from datetime import datetime, timedelta
from pathlib import Path
from contextlib import contextmanager
import tempfile
import shutil
from functools import wraps


class TestUtils:
    """Collection of utility functions for FHMV testing."""

    @staticmethod
    def set_random_seed(seed: int = 42):
        """Set random seed for reproducibility."""
        np.random.seed(seed)
        import random
        random.seed(seed)

        # Set seeds for other libraries if available
        try:
            import torch
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except ImportError:
            pass

    @staticmethod
    @contextmanager
    def timer(name: str = "Operation"):
        """Context manager for timing operations."""
        start_time = time.time()
        print(f"⏱️  Starting {name}...")

        yield

        elapsed = time.time() - start_time
        print(f"✅ {name} completed in {elapsed:.2f} seconds")

    @staticmethod
    def measure_memory_usage(func: Callable) -> Callable:
        """Decorator to measure memory usage of a function."""
        @wraps(func)
        def wrapper(*args, **kwargs):
            process = psutil.Process(os.getpid())

            # Get initial memory
            initial_memory = process.memory_info().rss / 1024 / 1024  # MB

            # Run function
            result = func(*args, **kwargs)

            # Get final memory
            final_memory = process.memory_info().rss / 1024 / 1024  # MB
            memory_used = final_memory - initial_memory

            print(f"💾 Memory usage for {func.__name__}: {memory_used:.2f} MB")

            return result

        return wrapper

    @staticmethod
    def profile_performance(func: Callable) -> Callable:
        """Decorator to profile function performance."""
        @wraps(func)
        def wrapper(*args, **kwargs):
            # Time measurement
            start_time = time.time()

            # Memory measurement
            process = psutil.Process(os.getpid())
            initial_memory = process.memory_info().rss / 1024 / 1024

            # CPU measurement
            initial_cpu = process.cpu_percent()

            # Run function
            result = func(*args, **kwargs)

            # Calculate metrics
            elapsed_time = time.time() - start_time
            final_memory = process.memory_info().rss / 1024 / 1024
            memory_used = final_memory - initial_memory
            avg_cpu = process.cpu_percent() / psutil.cpu_count()

            # Report
            print(f"\n📊 Performance Profile for {func.__name__}:")
            print(f"   ⏱️  Time: {elapsed_time:.2f} seconds")
            print(f"   💾 Memory: {memory_used:.2f} MB")
            print(f"   🖥️  CPU: {avg_cpu:.1f}%")

            return result

        return wrapper

    @staticmethod
    def compare_dataframes(df1: pd.DataFrame, df2: pd.DataFrame,
                          tolerance: float = 1e-6) -> Tuple[bool, List[str]]:
        """Compare two dataframes with tolerance for numerical values."""
        differences = []

        # Check shape
        if df1.shape != df2.shape:
            differences.append(f"Shape mismatch: {df1.shape} vs {df2.shape}")
            return False, differences

        # Check columns
        if not all(df1.columns == df2.columns):
            differences.append(f"Column mismatch: {list(df1.columns)} vs {list(df2.columns)}")
            return False, differences

        # Check values
        for col in df1.columns:
            if pd.api.types.is_numeric_dtype(df1[col]):
                # Numerical comparison with tolerance
                if not np.allclose(df1[col], df2[col], rtol=tolerance, equal_nan=True):
                    max_diff = np.max(np.abs(df1[col] - df2[col]))
                    differences.append(f"Column '{col}': max difference = {max_diff}")
            else:
                # Exact comparison for non-numeric
                if not df1[col].equals(df2[col]):
                    differences.append(f"Column '{col}': values differ")

        return len(differences) == 0, differences

    @staticmethod
    def generate_test_model_params(num_regimes: int = 6) -> Dict[str, Any]:
        """Generate test parameters for FHMV model."""
        return {
            'num_fhmv_regimes': num_regimes,
            'num_persistence_chains': 2,
            'num_jump_states': 2,
            'num_leverage_states': 2,
            'num_stmm_mix_components': 2,
            'em_max_iterations': 20,
            'em_tolerance': 1e-4,
            'num_features': 10
        }

    @staticmethod
    def validate_regime_predictions(predictions: np.ndarray,
                                   num_regimes: int = 6) -> Tuple[bool, List[str]]:
        """Validate regime predictions."""
        issues = []

        # Check range
        if np.min(predictions) < 0:
            issues.append(f"Negative regime values found: min={np.min(predictions)}")

        if np.max(predictions) >= num_regimes:
            issues.append(f"Regime values exceed maximum: max={np.max(predictions)}, num_regimes={num_regimes}")

        # Check for NaN or inf
        if np.any(np.isnan(predictions)):
            issues.append("NaN values found in predictions")

        if np.any(np.isinf(predictions)):
            issues.append("Inf values found in predictions")

        # Check regime distribution
        regime_counts = np.bincount(predictions.astype(int), minlength=num_regimes)
        if np.any(regime_counts == 0):
            missing_regimes = np.where(regime_counts == 0)[0]
            issues.append(f"Missing regimes in predictions: {missing_regimes}")

        return len(issues) == 0, issues

    @staticmethod
    def validate_probability_matrix(probabilities: np.ndarray,
                                   tolerance: float = 1e-6) -> Tuple[bool, List[str]]:
        """Validate probability matrix."""
        issues = []

        # Check shape
        if len(probabilities.shape) != 2:
            issues.append(f"Expected 2D array, got shape: {probabilities.shape}")
            return False, issues

        # Check range
        if np.min(probabilities) < 0:
            issues.append(f"Negative probabilities found: min={np.min(probabilities)}")

        if np.max(probabilities) > 1:
            issues.append(f"Probabilities exceed 1: max={np.max(probabilities)}")

        # Check row sums
        row_sums = np.sum(probabilities, axis=1)
        if not np.allclose(row_sums, 1.0, rtol=tolerance):
            bad_rows = np.where(np.abs(row_sums - 1.0) > tolerance)[0]
            issues.append(f"Rows don't sum to 1: rows {bad_rows}, sums={row_sums[bad_rows]}")

        return len(issues) == 0, issues

    @staticmethod
    @contextmanager
    def temporary_model_file():
        """Context manager for temporary model file."""
        temp_file = tempfile.NamedTemporaryFile(suffix='.pkl', delete=False)
        temp_path = temp_file.name
        temp_file.close()

        try:
            yield temp_path
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    @staticmethod
    def create_test_fixture(name: str, data: Any) -> str:
        """Create a test fixture file."""
        fixtures_dir = Path(__file__).parent / 'fixtures'
        os.makedirs(fixtures_dir, exist_ok=True)

        fixture_path = fixtures_dir / f"{name}.pkl"
        with open(fixture_path, 'wb') as f:
            pickle.dump(data, f)

        return str(fixture_path)

    @staticmethod
    def load_test_fixture(name: str) -> Any:
        """Load a test fixture file."""
        fixtures_dir = Path(__file__).parent / 'fixtures'
        fixture_path = fixtures_dir / f"{name}.pkl"

        if not fixture_path.exists():
            raise FileNotFoundError(f"Fixture not found: {name}")

        with open(fixture_path, 'rb') as f:
            return pickle.load(f)

    @staticmethod
    def calculate_model_metrics(predictions: np.ndarray,
                               true_labels: np.ndarray) -> Dict[str, float]:
        """Calculate model performance metrics."""
        from sklearn.metrics import accuracy_score, precision_recall_fscore_support

        # Basic accuracy
        accuracy = accuracy_score(true_labels, predictions)

        # Per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            true_labels, predictions, average=None, zero_division=0
        )

        # Macro averages
        macro_precision = np.mean(precision)
        macro_recall = np.mean(recall)
        macro_f1 = np.mean(f1)

        # Weighted averages
        weighted_precision = np.average(precision, weights=support)
        weighted_recall = np.average(recall, weights=support)
        weighted_f1 = np.average(f1, weights=support)

        return {
            'accuracy': accuracy,
            'macro_precision': macro_precision,
            'macro_recall': macro_recall,
            'macro_f1': macro_f1,
            'weighted_precision': weighted_precision,
            'weighted_recall': weighted_recall,
            'weighted_f1': weighted_f1,
            'per_class_precision': precision.tolist(),
            'per_class_recall': recall.tolist(),
            'per_class_f1': f1.tolist(),
            'per_class_support': support.tolist()
        }

    @staticmethod
    def generate_synthetic_time_series(n_samples: int,
                                      n_features: int,
                                      regime_pattern: str = 'random') -> pd.DataFrame:
        """Generate synthetic time series data for testing."""
        # Generate timestamps
        timestamps = pd.date_range(
            start=datetime.now() - timedelta(days=n_samples),
            periods=n_samples,
            freq='D'
        )

        # Generate features
        data = {'timestamp': timestamps}

        for i in range(n_features):
            if regime_pattern == 'random':
                data[f'feature_{i}'] = np.random.randn(n_samples).cumsum()
            elif regime_pattern == 'cyclic':
                t = np.linspace(0, 4 * np.pi, n_samples)
                data[f'feature_{i}'] = np.sin(t + i * np.pi / n_features) + 0.1 * np.random.randn(n_samples)
            elif regime_pattern == 'trending':
                trend = np.linspace(0, 10, n_samples)
                data[f'feature_{i}'] = trend + 0.5 * np.random.randn(n_samples)

        return pd.DataFrame(data)

    @staticmethod
    def assert_model_quality(quality_assessment: Dict[str, Any],
                           min_score: float = 70):
        """Assert model quality meets minimum requirements."""
        score = quality_assessment.get('score', 0)
        grade = quality_assessment.get('grade', 'Unknown')

        assert score >= min_score, (
            f"Model quality below threshold: {score:.1f} < {min_score} (Grade: {grade})"
        )

    @staticmethod
    def create_test_report(test_name: str,
                          results: Dict[str, Any],
                          output_dir: Optional[str] = None) -> str:
        """Create a simple test report."""
        if output_dir is None:
            output_dir = Path(__file__).parent / 'reports' / 'latest'

        os.makedirs(output_dir, exist_ok=True)

        report_path = Path(output_dir) / f"{test_name}_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        report = {
            'test_name': test_name,
            'timestamp': datetime.now().isoformat(),
            'results': results
        }

        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)

        return str(report_path)

    @staticmethod
    def benchmark_operation(operation: Callable,
                           *args,
                           repetitions: int = 10,
                           **kwargs) -> Dict[str, float]:
        """Benchmark an operation with multiple repetitions."""
        times = []

        for _ in range(repetitions):
            start = time.time()
            operation(*args, **kwargs)
            elapsed = time.time() - start
            times.append(elapsed)

        return {
            'mean': np.mean(times),
            'std': np.std(times),
            'min': np.min(times),
            'max': np.max(times),
            'median': np.median(times)
        }

    @staticmethod
    def plot_regime_distribution(predictions: np.ndarray,
                               save_path: Optional[str] = None):
        """Plot regime distribution (requires matplotlib)."""
        try:
            import matplotlib.pyplot as plt

            regime_counts = np.bincount(predictions, minlength=6)
            regime_names = ['ST', 'VT', 'RC', 'RHA', 'HPEM', 'AMB']

            plt.figure(figsize=(10, 6))
            bars = plt.bar(regime_names, regime_counts)

            # Color code bars
            colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6B2D5C', '#878787']
            for bar, color in zip(bars, colors):
                bar.set_color(color)

            plt.title('Regime Distribution')
            plt.xlabel('Regime')
            plt.ylabel('Count')

            # Add percentage labels
            total = len(predictions)
            for i, (bar, count) in enumerate(zip(bars, regime_counts)):
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width()/2., height,
                        f'{count/total:.1%}',
                        ha='center', va='bottom')

            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
                plt.close()
            else:
                plt.show()

        except ImportError:
            print("⚠️ Matplotlib not available for plotting")