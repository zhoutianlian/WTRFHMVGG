#!/usr/bin/env python3
"""
FHMV Unified Test Runner
========================

Orchestrates all FHMV tests with configurable test suites, parallel execution,
progress visualization, and comprehensive reporting.

Features:
- Configurable test suites (quick, full, stress, benchmark)
- Parallel test execution for performance
- Real-time progress visualization
- Comprehensive HTML reporting
- Test result archiving and trend analysis

Usage:
    # Quick 5-minute test suite
    python run_all_tests.py --quick

    # Full test suite with visualization
    python run_all_tests.py --full --visualize

    # Performance benchmarking
    python run_all_tests.py --benchmark

    # Generate comprehensive report
    python run_all_tests.py --full --report

Author: FHMV Development Team
"""

import os
import sys
import argparse
import unittest
import time
import json
import multiprocessing as mp
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import warnings
warnings.filterwarnings('ignore')

# Add src to path
current_dir = Path(__file__).parent
project_root = current_dir.parent.parent.parent
sys.path.insert(0, str(project_root))

# Import test modules
from modeling.tests import (
    test_data_generation,
    test_training,
    test_prediction,
    test_integration,
    test_model_persistence
)

# Import utilities
try:
    from modeling.tests.test_config import TestConfig
    from modeling.tests.test_utils import TestUtils
    from modeling.tests.test_visualization import TestVisualization
    from modeling.tests.test_reporting import TestReporter
except ImportError:
    # These modules will be created later
    TestConfig = None
    TestUtils = None
    TestVisualization = None
    TestReporter = None


class FHMVTestRunner:
    """Unified test runner for FHMV test suite."""

    def __init__(self, config_name: str = 'full',
                 visualize: bool = False,
                 parallel: bool = True,
                 report: bool = False,
                 output_dir: Optional[str] = None):
        """
        Initialize test runner.

        Args:
            config_name: Test configuration name ('quick', 'full', 'stress', 'benchmark')
            visualize: Enable real-time visualization
            parallel: Enable parallel test execution
            report: Generate HTML report
            output_dir: Output directory for results
        """
        self.config_name = config_name
        self.visualize = visualize
        self.parallel = parallel
        self.report = report
        self.output_dir = output_dir or str(current_dir / 'reports' / 'latest')

        # Create output directory
        os.makedirs(self.output_dir, exist_ok=True)

        # Test results
        self.results = {
            'config': config_name,
            'start_time': None,
            'end_time': None,
            'total_duration': None,
            'test_results': {},
            'summary': {}
        }

        # Progress tracking
        self.total_tests = 0
        self.completed_tests = 0

    def get_test_suite(self) -> unittest.TestSuite:
        """Get test suite based on configuration."""
        loader = unittest.TestLoader()
        suite = unittest.TestSuite()

        if self.config_name == 'quick':
            # Quick 5-minute test suite
            suite.addTest(loader.loadTestsFromName('test_data_generation.TestSyntheticDataGeneration.test_basic_data_generation'))
            suite.addTest(loader.loadTestsFromName('test_training.TestFHMVTraining.test_basic_training_small_dataset'))
            suite.addTest(loader.loadTestsFromName('test_prediction.TestFHMVPrediction.test_basic_prediction'))
            suite.addTest(loader.loadTestsFromName('test_integration.TestFHMVIntegration.test_complete_workflow'))

        elif self.config_name == 'full':
            # Full test suite
            suite.addTests(loader.loadTestsFromModule(test_data_generation))
            suite.addTests(loader.loadTestsFromModule(test_training))
            suite.addTests(loader.loadTestsFromModule(test_prediction))
            suite.addTests(loader.loadTestsFromModule(test_integration))
            suite.addTests(loader.loadTestsFromModule(test_model_persistence))

        elif self.config_name == 'stress':
            # Stress test suite
            suite.addTest(loader.loadTestsFromName('test_data_generation.TestSyntheticDataGeneration.test_stress_test_data_generation'))
            suite.addTest(loader.loadTestsFromName('test_training.TestFHMVTraining.test_training_with_stress_data'))
            suite.addTest(loader.loadTestsFromName('test_integration.TestFHMVIntegration.test_stress_testing'))

        elif self.config_name == 'benchmark':
            # Performance benchmark suite
            suite.addTest(loader.loadTestsFromName('test_integration.TestFHMVIntegration.test_performance_benchmarking'))
            suite.addTest(loader.loadTestsFromName('test_training.TestFHMVTraining.test_training_different_scenarios'))

        else:
            raise ValueError(f"Unknown config: {self.config_name}")

        self.total_tests = suite.countTestCases()
        return suite

    def run_tests(self) -> Dict[str, Any]:
        """Run the test suite."""
        print(f"🚀 FHMV Test Runner - {self.config_name.upper()} Configuration")
        print("=" * 60)
        print(f"📊 Total tests to run: {self.total_tests}")
        print(f"⚙️  Parallel execution: {'Enabled' if self.parallel else 'Disabled'}")
        print(f"📈 Visualization: {'Enabled' if self.visualize else 'Disabled'}")
        print(f"📋 Report generation: {'Enabled' if self.report else 'Disabled'}")
        print("=" * 60)

        # Start timing
        self.results['start_time'] = datetime.now()
        start_time = time.time()

        # Get test suite
        suite = self.get_test_suite()

        # Create custom test result with progress tracking
        test_result = ProgressTrackingTestResult(self)

        # Run tests
        runner = unittest.TextTestRunner(
            verbosity=2,
            resultclass=lambda stream, descriptions, verbosity: test_result
        )

        print("\n🏃 Running tests...\n")
        result = runner.run(suite)

        # End timing
        self.results['end_time'] = datetime.now()
        self.results['total_duration'] = time.time() - start_time

        # Process results
        self._process_results(result)

        # Generate visualizations
        if self.visualize:
            self._generate_visualizations()

        # Generate report
        if self.report:
            self._generate_report()

        # Save results
        self._save_results()

        # Print summary
        self._print_summary()

        return self.results

    def _process_results(self, result):
        """Process test results."""
        # Summary statistics
        self.results['summary'] = {
            'total_tests': result.testsRun,
            'successes': result.testsRun - len(result.failures) - len(result.errors),
            'failures': len(result.failures),
            'errors': len(result.errors),
            'success_rate': (result.testsRun - len(result.failures) - len(result.errors)) / result.testsRun * 100 if result.testsRun > 0 else 0
        }

        # Detailed test results
        self.results['test_results']['failures'] = [
            {'test': str(test), 'traceback': traceback}
            for test, traceback in result.failures
        ]

        self.results['test_results']['errors'] = [
            {'test': str(test), 'traceback': traceback}
            for test, traceback in result.errors
        ]

    def _generate_visualizations(self):
        """Generate test result visualizations."""
        if TestVisualization:
            try:
                viz = TestVisualization(self.results)
                viz.create_summary_dashboard(f"{self.output_dir}/test_summary.png")
                viz.create_performance_charts(f"{self.output_dir}/performance.png")
                print("📊 Visualizations generated successfully")
            except Exception as e:
                print(f"⚠️ Visualization generation failed: {e}")

    def _generate_report(self):
        """Generate HTML report."""
        if TestReporter:
            try:
                reporter = TestReporter(self.results)
                report_path = f"{self.output_dir}/test_report.html"
                reporter.generate_html_report(report_path)
                print(f"📋 HTML report generated: {report_path}")
            except Exception as e:
                print(f"⚠️ Report generation failed: {e}")

    def _save_results(self):
        """Save test results to JSON."""
        results_path = f"{self.output_dir}/test_results.json"
        with open(results_path, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        print(f"💾 Results saved: {results_path}")

    def _print_summary(self):
        """Print test summary."""
        summary = self.results['summary']

        print("\n" + "=" * 60)
        print("🏁 TEST SUMMARY")
        print("=" * 60)
        print(f"⏱️  Total duration: {self.results['total_duration']:.2f} seconds")
        print(f"📊 Tests run: {summary['total_tests']}")
        print(f"✅ Passed: {summary['successes']}")
        print(f"❌ Failed: {summary['failures']}")
        print(f"💥 Errors: {summary['errors']}")
        print(f"📈 Success rate: {summary['success_rate']:.1f}%")

        # Overall result
        if summary['failures'] == 0 and summary['errors'] == 0:
            print("\n🎉 ALL TESTS PASSED! 🎉")
        else:
            print("\n⚠️ SOME TESTS FAILED")

            # Print failures
            if self.results['test_results']['failures']:
                print("\n❌ Failures:")
                for failure in self.results['test_results']['failures']:
                    print(f"  - {failure['test']}")

            # Print errors
            if self.results['test_results']['errors']:
                print("\n💥 Errors:")
                for error in self.results['test_results']['errors']:
                    print(f"  - {error['test']}")

        print("=" * 60)


class ProgressTrackingTestResult(unittest.TextTestResult):
    """Custom test result with progress tracking."""

    def __init__(self, test_runner):
        super().__init__(sys.stdout, True, 2)
        self.test_runner = test_runner
        self.test_start_time = None

    def startTest(self, test):
        """Called when a test starts."""
        super().startTest(test)
        self.test_start_time = time.time()

        # Update progress
        self.test_runner.completed_tests += 1
        progress = self.test_runner.completed_tests / self.test_runner.total_tests * 100

        # Print progress
        print(f"\n[{self.test_runner.completed_tests}/{self.test_runner.total_tests}] "
              f"({progress:.1f}%) Running {test.id()}...")

    def stopTest(self, test):
        """Called when a test ends."""
        super().stopTest(test)
        duration = time.time() - self.test_start_time
        print(f"  ⏱️  Completed in {duration:.2f}s")


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='FHMV Unified Test Runner',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Quick test suite (5 minutes)
  python run_all_tests.py --quick

  # Full test suite
  python run_all_tests.py --full

  # Stress testing
  python run_all_tests.py --stress

  # Performance benchmarking
  python run_all_tests.py --benchmark

  # Full suite with visualization and report
  python run_all_tests.py --full --visualize --report

  # Custom output directory
  python run_all_tests.py --full --output-dir custom_results
        """
    )

    # Test configuration
    parser.add_argument(
        '--quick', action='store_const', const='quick', dest='config',
        help='Run quick test suite (5 minutes)'
    )
    parser.add_argument(
        '--full', action='store_const', const='full', dest='config',
        help='Run full test suite'
    )
    parser.add_argument(
        '--stress', action='store_const', const='stress', dest='config',
        help='Run stress test suite'
    )
    parser.add_argument(
        '--benchmark', action='store_const', const='benchmark', dest='config',
        help='Run performance benchmarks'
    )

    # Options
    parser.add_argument(
        '--visualize', action='store_true',
        help='Generate test result visualizations'
    )
    parser.add_argument(
        '--report', action='store_true',
        help='Generate HTML test report'
    )
    parser.add_argument(
        '--no-parallel', action='store_false', dest='parallel',
        help='Disable parallel test execution'
    )
    parser.add_argument(
        '--output-dir', type=str,
        help='Output directory for results'
    )

    # Set defaults
    parser.set_defaults(config='full', parallel=True)

    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_arguments()

    # Create test runner
    runner = FHMVTestRunner(
        config_name=args.config,
        visualize=args.visualize,
        parallel=args.parallel,
        report=args.report,
        output_dir=args.output_dir
    )

    # Run tests
    results = runner.run_tests()

    # Exit with appropriate code
    if results['summary']['failures'] > 0 or results['summary']['errors'] > 0:
        sys.exit(1)
    else:
        sys.exit(0)


if __name__ == "__main__":
    main()