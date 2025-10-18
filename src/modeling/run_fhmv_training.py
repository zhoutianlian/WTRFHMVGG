#!/usr/bin/env python3
"""
FHMV Model Training Command-Line Interface
==========================================

Enhanced command-line interface for FHMV model training using the unified trainer.
Provides comprehensive training options, quality assessment, and reporting.

Usage:
    python src/modeling/run_fhmv_training.py
    python src/modeling/run_fhmv_training.py --config custom_config.yaml
    python src/modeling/run_fhmv_training.py --data your_data.csv --samples 2000

Author: FHMV Development Team
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
import traceback

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

try:
    from src.modeling.fhmv_unified_trainer import FHMVUnifiedTrainer, create_trainer, quick_train
except ImportError:
    # Fallback for direct imports
    try:
        from fhmv_unified_trainer import FHMVUnifiedTrainer, create_trainer, quick_train
    except ImportError:
        print("❌ Error: Cannot import FHMVUnifiedTrainer. Please check your installation.")
        sys.exit(1)

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='FHMV Model Training - Unified Command Line Interface',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic training with default config
  python src/modeling/run_fhmv_training.py

  # Training with custom config
  python src/modeling/run_fhmv_training.py --config src/modeling/training_config.yaml

  # Training with your own data
  python src/modeling/run_fhmv_training.py --data your_data.csv

  # Generate more synthetic samples
  python src/modeling/run_fhmv_training.py --samples 2000

  # Multiple random starts for robustness
  python src/modeling/run_fhmv_training.py --random-starts 5

  # Production mode with quality gate
  python src/modeling/run_fhmv_training.py --mode production --min-quality 80

  # Real-time monitoring during training
  python src/modeling/run_fhmv_training.py --real-time-monitoring

  # Advanced visualizations with factor decomposition and 3D plots
  python src/modeling/run_fhmv_training.py --factor-plots --3d-trajectory

  # Complete training with all advanced features
  python src/modeling/run_fhmv_training.py --advanced-visualizations --html-report

  # Custom visualization output directory
  python src/modeling/run_fhmv_training.py --advanced-visualizations --viz-output-dir my_results

  # Quick demo with advanced visualizations
  python src/modeling/run_fhmv_training.py --quick --samples 500 --advanced-visualizations
        """
    )
    
    # Core options
    parser.add_argument('--config', type=str, 
                       default=None,
                       help='Path to YAML configuration file')
    parser.add_argument('--data', type=str, default=None,
                       help='Path to training data (CSV file)')
    parser.add_argument('--samples', type=int, default=1000,
                       help='Number of synthetic samples to generate (default: 1000)')
    parser.add_argument('--mode', type=str, default='production',
                       choices=['production', 'legacy', 'research'],
                       help='Training mode (default: production)')
    
    # Training options
    parser.add_argument('--random-starts', type=int, default=None,
                       help='Number of random initializations')
    parser.add_argument('--max-iterations', type=int, default=None,
                       help='Maximum EM iterations')
    parser.add_argument('--tolerance', type=float, default=None,
                       help='EM convergence tolerance')
    
    # Visualization and output
    parser.add_argument('--visualize', dest='visualize',
                       action='store_true', default=True,
                       help='Create training visualizations (default: True)')
    parser.add_argument('--no-visualize', dest='visualize',
                       action='store_false',
                       help='Skip training visualizations')

    # Advanced visualization options
    parser.add_argument('--real-time-monitoring', action='store_true', default=False,
                       help='Enable real-time training monitoring with live plots')
    parser.add_argument('--factor-plots', action='store_true', default=False,
                       help='Generate FHMV factor decomposition visualizations')
    parser.add_argument('--3d-trajectory', action='store_true', default=False,
                       help='Generate interactive 3D regime trajectory plots')
    parser.add_argument('--html-report', action='store_true', default=False,
                       help='Generate comprehensive HTML training report')
    parser.add_argument('--advanced-visualizations', action='store_true', default=False,
                       help='Enable all advanced visualization features')
    parser.add_argument('--viz-output-dir', type=str, default='visualizations',
                       help='Directory for saving visualization outputs (default: visualizations)')

    # Model and data output
    parser.add_argument('--save-model', type=str, default=None,
                       help='Path to save trained model')
    parser.add_argument('--save-data', action='store_true', default=False,
                       help='Save generated synthetic data')
    
    # Quality and validation
    parser.add_argument('--validate', dest='validate',
                       action='store_true', default=True,
                       help='Perform validation split (default: True)')
    parser.add_argument('--no-validate', dest='validate',
                       action='store_false',
                       help='Skip validation')
    parser.add_argument('--min-quality', type=float, default=None,
                       help='Minimum quality score (0-100) to accept model')
    
    # Convenience options
    parser.add_argument('--quick', action='store_true', default=False,
                       help='Quick training demo (overrides other settings)')
    parser.add_argument('--verbose', action='store_true', default=False,
                       help='Enable verbose output')
    parser.add_argument('--quiet', action='store_true', default=False,
                       help='Minimize output (only errors and final results)')
    parser.add_argument('--from-database', action='store_true', default=False,
                       help='Load training features directly from the database feature store')
    parser.add_argument('--db-start', type=str, default=None,
                       help='ISO timestamp for the start of database feature retrieval')
    parser.add_argument('--db-end', type=str, default=None,
                       help='ISO timestamp for the end of database feature retrieval')

    return parser.parse_args()

def validate_config_file(config_path: str) -> bool:
    """Validate configuration file exists and is readable."""
    if not os.path.exists(config_path):
        print(f"❌ Configuration file not found: {config_path}")
        return False
    
    try:
        import yaml
        with open(config_path, 'r') as f:
            yaml.safe_load(f)
        return True
    except Exception as e:
        print(f"❌ Invalid configuration file: {e}")
        return False

def load_training_data(data_path: str) -> pd.DataFrame:
    """Load training data from CSV file."""
    try:
        data = pd.read_csv(data_path)
        
        if not args.quiet:
            print(f"📊 Loaded data from: {data_path}")
            print(f"📈 Data shape: {data.shape}")
            print(f"🔍 Columns: {list(data.columns)}")
        
        return data
        
    except Exception as e:
        print(f"❌ Failed to load data from {data_path}: {e}")
        sys.exit(1)

def validate_data(data: pd.DataFrame, trainer: FHMVUnifiedTrainer) -> bool:
    """Validate that data contains required features."""
    required_features = trainer.feature_names
    missing_features = [f for f in required_features if f not in data.columns]
    
    if missing_features:
        print(f"❌ Missing required features: {missing_features}")
        print(f"📋 Required features: {required_features}")
        print(f"📋 Available columns: {list(data.columns)}")
        return False
    
    # Check for sufficient data
    if len(data) < 100:
        print(f"⚠️ Warning: Only {len(data)} samples available. Recommend at least 100.")
    
    # Check for missing values
    missing_count = data[required_features].isnull().sum().sum()
    if missing_count > 0:
        print(f"⚠️ Warning: {missing_count} missing values in feature columns.")
    
    return True

def apply_cli_overrides(trainer: FHMVUnifiedTrainer, args) -> None:
    """Apply command-line argument overrides to trainer configuration."""
    
    # Training parameters
    if args.random_starts is not None:
        trainer.config['em_algorithm']['num_random_starts'] = args.random_starts
        if not args.quiet:
            print(f"🔧 Override: num_random_starts = {args.random_starts}")
    
    if args.max_iterations is not None:
        trainer.config['em_algorithm']['em_max_iterations'] = args.max_iterations
        if not args.quiet:
            print(f"🔧 Override: em_max_iterations = {args.max_iterations}")
    
    if args.tolerance is not None:
        trainer.config['em_algorithm']['em_tolerance'] = args.tolerance
        if not args.quiet:
            print(f"🔧 Override: em_tolerance = {args.tolerance}")

def create_training_report(results: dict, args, training_time: float) -> str:
    """Create a comprehensive training report."""
    
    report_lines = [
        "=" * 60,
        "🎯 FHMV TRAINING RESULTS REPORT",
        "=" * 60,
        "",
        f"📅 Training Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"⏱️  Total Training Time: {training_time:.2f} seconds",
        f"🎮 Training Mode: {args.mode}",
        f"📊 Data Samples: {results.get('num_train_samples', 'N/A')}",
        ""
    ]
    
    # Quality Assessment
    if 'quality_assessment' in results:
        qa = results['quality_assessment']
        report_lines.extend([
            "📈 QUALITY ASSESSMENT",
            "-" * 30,
            f"Overall Grade: {qa['grade']} ⭐",
            f"Overall Score: {qa['score']:.1f}/100",
            f"Log-Likelihood Score: {qa.get('log_likelihood_score', 0):.1f}/40",
            f"Confidence Score: {qa.get('confidence_score', 0):.1f}/30", 
            f"Distribution Score: {qa.get('distribution_score', 0):.1f}/20",
            ""
        ])
    
    # Performance Metrics
    report_lines.extend([
        "📊 PERFORMANCE METRICS",
        "-" * 30,
        f"Training Log-Likelihood: {results.get('train_likelihood', 'N/A'):.4f}",
    ])
    
    if 'val_likelihood' in results:
        report_lines.append(f"Validation Log-Likelihood: {results['val_likelihood']:.4f}")
    
    if 'prediction_confidence' in results:
        conf = results['prediction_confidence']
        report_lines.extend([
            f"Mean Prediction Confidence: {conf['mean']:.3f}",
            f"Confidence Std Dev: {conf['std']:.3f}",
        ])
    
    report_lines.append("")
    
    # Training Attempts Summary
    if 'training_attempts' in results:
        attempts = results['training_attempts']
        successful_attempts = [a for a in attempts if not np.isinf(a['likelihood'])]
        
        report_lines.extend([
            "🔄 TRAINING ATTEMPTS",
            "-" * 30,
            f"Total Attempts: {len(attempts)}",
            f"Successful Attempts: {len(successful_attempts)}",
        ])
        
        if successful_attempts:
            likelihoods = [a['likelihood'] for a in successful_attempts]
            report_lines.extend([
                f"Best Log-Likelihood: {max(likelihoods):.4f}",
                f"Average Log-Likelihood: {np.mean(likelihoods):.4f}",
                f"Std Log-Likelihood: {np.std(likelihoods):.4f}",
            ])
        
        report_lines.append("")
    
    # Regime Distribution
    if 'regime_distribution' in results:
        regime_dist = results['regime_distribution']
        total_samples = np.sum(regime_dist)
        regime_names = ['ST', 'VT', 'RC', 'RHA', 'HPEM', 'AMB']
        
        report_lines.extend([
            "🎭 REGIME DISTRIBUTION",
            "-" * 30,
        ])
        
        for i, count in enumerate(regime_dist):
            percentage = (count / total_samples * 100) if total_samples > 0 else 0
            regime_name = regime_names[i] if i < len(regime_names) else f'R{i}'
            report_lines.append(f"{regime_name:>4}: {count:>4} samples ({percentage:>5.1f}%)")
        
        report_lines.append("")
    
    # Recommendations
    report_lines.extend([
        "💡 RECOMMENDATIONS",
        "-" * 30,
    ])
    
    if 'quality_assessment' in results:
        score = results['quality_assessment']['score']
        if score >= 90:
            report_lines.append("✅ Excellent model quality - ready for production deployment!")
        elif score >= 75:
            report_lines.append("✅ Good model quality - suitable for most applications.")
        elif score >= 60:
            report_lines.append("⚠️ Acceptable quality - consider parameter tuning for improvement.")
        else:
            report_lines.extend([
                "❌ Poor model quality - significant improvement needed:",
                "   • Try increasing --max-iterations",
                "   • Increase --random-starts for more robust training",
                "   • Check data quality and preprocessing",
                "   • Consider adjusting configuration parameters"
            ])
    
    report_lines.extend([
        "",
        "=" * 60
    ])
    
    return "\n".join(report_lines)

def save_results(results: dict, args, trainer: FHMVUnifiedTrainer, data: pd.DataFrame) -> None:
    """Save training results and artifacts."""
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save model if requested or high quality
    model_saved = False
    if args.save_model:
        model_path = args.save_model
    elif 'quality_assessment' in results and results['quality_assessment']['score'] >= 80:
        model_path = f"models/fhmv_model_{timestamp}.pkl"
    else:
        model_path = None
    
    if model_path:
        try:
            os.makedirs(os.path.dirname(model_path), exist_ok=True)
            trainer.save_model(model_path, include_config=True)
            print(f"💾 Model saved to: {model_path}")
            model_saved = True
        except Exception as e:
            print(f"⚠️ Failed to save model: {e}")
    
    # Save data if requested
    if args.save_data:
        try:
            data_path = f"data/synthetic_data_{timestamp}.csv"
            os.makedirs(os.path.dirname(data_path), exist_ok=True)
            data.to_csv(data_path, index=False)
            print(f"💾 Data saved to: {data_path}")
        except Exception as e:
            print(f"⚠️ Failed to save data: {e}")
    
    # Save training report
    if not args.quiet:
        try:
            report_path = f"reports/training_report_{timestamp}.txt"
            os.makedirs(os.path.dirname(report_path), exist_ok=True)
            
            training_time = sum(a.get('training_time', 0) for a in results.get('training_attempts', []))
            report_content = create_training_report(results, args, training_time)
            
            with open(report_path, 'w') as f:
                f.write(report_content)
            
            print(f"📋 Training report saved to: {report_path}")
        except Exception as e:
            print(f"⚠️ Failed to save report: {e}")

def main():
    """Main training execution function."""
    
    global args
    args = parse_arguments()
    
    # Handle quiet mode
    if args.quiet:
        import warnings
        warnings.filterwarnings('ignore')
    
    # Quick training mode
    if args.quick:
        if not args.quiet:
            print("🚀 Quick Training Demo Mode")
        
        try:
            trainer = quick_train(n_samples=args.samples, visualize=args.visualize)
            
            print("\n✅ Quick training completed successfully!")
            print(f"📊 Quality: {trainer.training_history[-1]['results']['quality_assessment']['grade']}")
            
            return trainer
            
        except Exception as e:
            print(f"❌ Quick training failed: {e}")
            if args.verbose:
                traceback.print_exc()
            sys.exit(1)
    
    # Standard training mode
    if not args.quiet:
        print("🎯 FHMV Model Training - Unified Interface")
        print("=" * 50)
    
    # Validate configuration file
    if args.config:
        if not validate_config_file(args.config):
            sys.exit(1)
        if not args.quiet:
            print(f"✅ Configuration validated: {args.config}")

    # Initialize trainer
    try:
        trainer = FHMVUnifiedTrainer(config_path=args.config, mode=args.mode)
        
        if not args.quiet:
            print(f"✅ Trainer initialized in {args.mode} mode")
        
    except Exception as e:
        print(f"❌ Failed to initialize trainer: {e}")
        if args.verbose:
            traceback.print_exc()
        sys.exit(1)
    
    # Apply CLI overrides
    apply_cli_overrides(trainer, args)

    if args.from_database and args.data:
        print("❌ Cannot use --data and --from-database simultaneously.")
        sys.exit(1)

    db_start = None
    db_end = None
    if args.db_start:
        try:
            db_start = datetime.fromisoformat(args.db_start)
        except ValueError:
            print(f"❌ Invalid --db-start value: {args.db_start}")
            sys.exit(1)
    if args.db_end:
        try:
            db_end = datetime.fromisoformat(args.db_end)
        except ValueError:
            print(f"❌ Invalid --db-end value: {args.db_end}")
            sys.exit(1)

    # Load or generate training data
    if args.from_database:
        data = None
        if not args.quiet:
            print("🗄️  Loading features from database feature store...")
    elif args.data:
        if not args.quiet:
            print(f"📂 Loading data from: {args.data}")
        data = load_training_data(args.data)
        if not validate_data(data, trainer):
            sys.exit(1)
    else:
        if not args.quiet:
            print(f"🔄 Generating {args.samples} synthetic samples...")
        try:
            data = trainer.generate_synthetic_data(n_samples=args.samples)
            if not args.quiet:
                print(f"✅ Generated {len(data)} samples")
        except Exception as e:
            print(f"❌ Failed to generate synthetic data: {e}")
            if args.verbose:
                traceback.print_exc()
            sys.exit(1)
    
    # Process advanced visualization options
    if args.advanced_visualizations:
        args.real_time_monitoring = True
        args.factor_plots = True
        setattr(args, '3d_trajectory', True)  # Handle the dash-to-underscore conversion
        args.html_report = True
        if not args.quiet:
            print("🎨 Advanced visualizations enabled: real-time monitoring, factor plots, 3D trajectories, HTML reports")

    # Train model
    if not args.quiet:
        print(f"🚀 Starting FHMV training...")
        start_time = datetime.now()

    try:
        results = trainer.train_model(
            data=data,
            validate=args.validate,
            visualize=args.visualize,
            real_time_monitoring=args.real_time_monitoring,
            use_database=args.from_database,
            start_time=db_start,
            end_time=db_end
        )
        
        if not args.quiet:
            training_time = (datetime.now() - start_time).total_seconds()
            print(f"⏱️  Training completed in {training_time:.2f} seconds")
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        if args.verbose:
            traceback.print_exc()
        sys.exit(1)

    if args.from_database:
        data = trainer.latest_training_dataset_

    # Quality gate check
    if args.min_quality is not None:
        quality_score = results['quality_assessment']['score']
        if quality_score < args.min_quality:
            print(f"❌ Model quality {quality_score:.1f} below minimum threshold {args.min_quality}")
            print("💡 Try adjusting training parameters or generating more data")
            sys.exit(1)
    
    # Display results
    if not args.quiet:
        quality = results['quality_assessment']
        print(f"\n🎉 Training Results:")
        print(f"   📊 Quality: {quality['grade']} ({quality['score']:.1f}/100)")
        print(f"   📈 Log-Likelihood: {results.get('train_likelihood', 'N/A'):.4f}")

        if 'prediction_confidence' in results:
            conf = results['prediction_confidence']['mean']
            print(f"   🎯 Confidence: {conf:.1%}")

    # Generate advanced visualizations if requested
    has_3d_trajectory = getattr(args, '3d_trajectory', False)
    if any([args.factor_plots, has_3d_trajectory, args.html_report]):
        try:
            print("\n🎨 Generating advanced visualizations...")

            # Create visualization output directory
            import os
            viz_dir = args.viz_output_dir
            os.makedirs(viz_dir, exist_ok=True)

            # Factor decomposition plots
            if args.factor_plots:
                print("   📊 Creating factor decomposition plots...")
                if trainer.visualization_integrator:
                    trainer.visualization_integrator.visualize_training(save_dir=viz_dir)
                else:
                    print("   ⚠️ Visualization integrator not available for factor plots")

            # 3D trajectory plots
            if has_3d_trajectory:
                print("   🎯 Creating 3D trajectory visualizations...")
                if trainer.visualization_integrator:
            trainer.visualization_integrator.visualize_predictions(trainer.latest_training_dataset_ if args.from_database else data, save_dir=viz_dir)
                else:
                    print("   ⚠️ Visualization integrator not available for 3D plots")

            # HTML report generation
            if args.html_report:
                print("   📋 Generating comprehensive HTML report...")
                report_path = f"{viz_dir}/fhmv_training_report.html"
                if trainer.visualization_integrator:
                    trainer.visualization_integrator.generate_full_report(
                        test_data=trainer.latest_training_dataset_ if args.from_database else data,
                        output_path=report_path
                    )
                    print(f"   📄 Report saved: {report_path}")
                else:
                    print("   ⚠️ Visualization integrator not available for HTML report")

            print(f"   📁 All visualizations saved to: {viz_dir}")

        except Exception as e:
            print(f"⚠️ Warning: Advanced visualization generation failed: {e}")
            if args.verbose:
                traceback.print_exc()

    # Save results and artifacts
    try:
        persisted_data = trainer.latest_training_dataset_ if args.from_database else data
        save_results(results, args, trainer, persisted_data)
    except Exception as e:
        print(f"⚠️ Warning: Failed to save some artifacts: {e}")
    
    # Final summary
    if not args.quiet:
        quality_grade = results['quality_assessment']['grade']
        if quality_grade in ['Excellent', 'Good']:
            print(f"\n✅ Training completed successfully! Model quality: {quality_grade}")
        else:
            print(f"\n⚠️ Training completed with {quality_grade} quality. Consider parameter tuning.")
    
    return trainer

if __name__ == "__main__":
    try:
        trainer = main()
        sys.exit(0)
    except KeyboardInterrupt:
        print(f"\n⚠️ Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
