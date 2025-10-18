#!/usr/bin/env python3
"""
Enhanced FHMV Training Demo with Advanced Visualization
=====================================================

Comprehensive demonstration of the FHMV model training system with 
the integrated advanced visualization capabilities.

Features demonstrated:
- Model training with advanced visualization
- Real-time training monitoring simulation
- Comprehensive prediction analysis
- HTML report generation
- 3D trajectory visualization
- FHMV factor decomposition analysis

Author: FHMV Development Team
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Add current directory to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from fhmv_unified_trainer import FHMVUnifiedTrainer
from synthetic_data_generator import FHMVSyntheticDataGenerator

def print_section(title: str):
    """Print a formatted section header."""
    print("\n" + "="*60)
    print(f"🎯 {title}")
    print("="*60)

def main():
    """Main demonstration function."""
    print("🚀 FHMV Enhanced Training Demo with Advanced Visualization")
    print(f"📅 Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # ==================== SETUP ====================
    print_section("1. Setup and Initialization")
    
    # Initialize trainer
    trainer = FHMVUnifiedTrainer(mode='research')
    print("✅ FHMV Unified Trainer initialized")
    
    # Check visualization system availability
    if trainer.visualization_integrator is not None:
        print("✅ Advanced visualization system available")
    else:
        print("⚠️ Advanced visualization system not available")
        print("   Continuing with basic visualization...")
    
    # Initialize data generator
    data_generator = FHMVSyntheticDataGenerator(random_seed=42)
    print("✅ Synthetic data generator initialized")
    
    # ==================== DATA GENERATION ====================
    print_section("2. Synthetic Data Generation")
    
    # Generate training data
    print("📊 Generating training data...")
    train_data = data_generator.generate_market_scenario_data(
        n_samples=1000,
        scenario='mixed_market',
        regime_persistence=0.95,
        noise_level=0.1
    )
    print(f"✅ Generated training data: {train_data.shape}")
    
    # Generate test data
    print("📊 Generating test data...")
    test_data = data_generator.generate_market_scenario_data(
        n_samples=300,
        scenario='volatile_market',
        regime_persistence=0.92,
        noise_level=0.12
    )
    print(f"✅ Generated test data: {test_data.shape}")
    
    # Display data summary
    print("\n📈 Data Summary:")
    print(f"   Training samples: {len(train_data)}")
    print(f"   Test samples: {len(test_data)}")
    print(f"   Features: {train_data.columns.tolist()}")
    
    # ==================== REAL-TIME MONITORING DEMO ====================
    print_section("3. Real-Time Training Monitoring Simulation")
    
    if trainer.visualization_integrator is not None:
        print("🎬 Demonstrating real-time training monitoring...")
        print("   (This simulates what would happen during actual EM algorithm training)")
        trainer.simulate_training_with_monitoring(
            train_data, 
            iterations=25, 
            update_interval=2
        )
    else:
        print("⚠️ Skipping real-time monitoring demo (visualization not available)")
    
    # ==================== MODEL TRAINING ====================
    print_section("4. Model Training with Advanced Visualization")
    
    print("🎯 Training FHMV model...")
    results = trainer.train_model(
        train_data,
        validate=True,
        visualize=True,
        real_time_monitoring=False  # Set to False since we already demonstrated it
    )
    
    print(f"✅ Training completed!")
    print(f"   Best log-likelihood: {results['best_likelihood']:.4f}")
    print(f"   Quality grade: {results['quality_assessment']['grade']}")
    print(f"   Quality score: {results['quality_assessment']['score']:.1f}/100")
    
    # ==================== ADVANCED TRAINING VISUALIZATIONS ====================
    print_section("5. Advanced Training Visualizations")
    
    if trainer.visualization_integrator is not None:
        print("📊 Creating advanced training visualizations...")
        trainer.create_training_visualizations(save_dir='demo_visualizations')
        print("✅ Advanced training visualizations created")
    else:
        print("⚠️ Advanced training visualizations not available")
    
    # ==================== PREDICTION ANALYSIS ====================
    print_section("6. Prediction Analysis and Visualization")
    
    print("🔮 Making predictions on test data...")
    predictions, probabilities = trainer.predict(test_data, return_probabilities=True)
    
    print(f"✅ Predictions completed for {len(predictions)} samples")
    print(f"   Unique regimes predicted: {sorted(set(predictions))}")
    print(f"   Average confidence: {np.mean(np.max(probabilities, axis=1)):.3f}")
    
    # Create prediction visualizations
    if trainer.visualization_integrator is not None:
        print("📊 Creating prediction visualizations...")
        trainer.create_prediction_visualizations(test_data, save_dir='demo_visualizations')
        print("✅ Prediction visualizations created")
    else:
        print("⚠️ Advanced prediction visualizations not available")
    
    # ==================== SPECIALIZED VISUALIZATIONS ====================
    print_section("7. Specialized FHMV Analysis")
    
    if trainer.visualization_integrator is not None:
        # Factor decomposition plot
        print("🔬 Creating FHMV factor decomposition plot...")
        trainer.create_factor_decomposition_plot(save_path='demo_visualizations/factor_decomposition.png')
        
        # 3D trajectory plot
        print("🌐 Creating 3D regime trajectory plot...")
        trainer.create_3d_trajectory_plot(
            test_data, 
            feature_indices=[0, 4, 8],  # LM, RoC2, RPN
            save_path='demo_visualizations/3d_trajectory.html'
        )
        
        print("✅ Specialized visualizations created")
    else:
        print("⚠️ Specialized visualizations not available")
    
    # ==================== HTML REPORT GENERATION ====================
    print_section("8. HTML Report Generation")
    
    if trainer.visualization_integrator is not None:
        print("📄 Generating comprehensive HTML report...")
        trainer.generate_html_report(
            test_data=test_data,
            output_path='demo_visualizations/fhmv_comprehensive_report.html'
        )
        print("✅ HTML report generated")
    else:
        print("⚠️ HTML report generation not available")
    
    # ==================== MODEL PERSISTENCE ====================
    print_section("9. Model Saving and Loading")
    
    model_path = 'demo_visualizations/trained_fhmv_model.pkl'
    print(f"💾 Saving trained model to: {model_path}")
    trainer.save_model(model_path, include_config=True)
    print("✅ Model saved successfully")
    
    # Test loading
    print("📂 Testing model loading...")
    trainer_loaded = FHMVUnifiedTrainer()
    trainer_loaded.load_model(model_path)
    print("✅ Model loaded successfully")
    
    # ==================== EVALUATION METRICS ====================
    print_section("10. Model Evaluation")
    
    print("📊 Evaluating model performance on test data...")
    evaluation_metrics = trainer.evaluate_model(
        test_data,
        metrics=['accuracy', 'log_likelihood', 'confidence']
    )
    
    print("✅ Evaluation completed:")
    for metric, value in evaluation_metrics.items():
        if isinstance(value, float):
            print(f"   {metric}: {value:.4f}")
        else:
            print(f"   {metric}: {value}")
    
    # ==================== TRAINING SUMMARY ====================
    print_section("11. Training Summary")
    
    training_summary = trainer.get_training_summary()
    print("📋 Training Session Summary:")
    print(f"   Number of training sessions: {training_summary['num_training_sessions']}")
    print(f"   Best log-likelihood achieved: {training_summary['best_log_likelihood']:.4f}")
    print(f"   Model architecture: {training_summary['model_architecture']['num_fhmv_regimes']} regimes")
    
    # ==================== DEMO COMPLETION ====================
    print_section("Demo Completed Successfully! 🎉")
    
    print("📁 Generated files and visualizations:")
    demo_dir = 'demo_visualizations'
    if os.path.exists(demo_dir):
        files = [f for f in os.listdir(demo_dir) if os.path.isfile(os.path.join(demo_dir, f))]
        for file in sorted(files):
            print(f"   📄 {file}")
    
    print(f"\n🎯 Demo completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("\n🔍 Key Features Demonstrated:")
    print("   ✅ Advanced training visualization system")
    print("   ✅ Real-time training monitoring simulation")
    print("   ✅ Comprehensive prediction analysis")
    print("   ✅ FHMV factor decomposition visualization")
    print("   ✅ 3D regime trajectory plotting")
    print("   ✅ HTML report generation")
    print("   ✅ Model persistence and loading")
    print("   ✅ Performance evaluation metrics")
    
    print("\n💡 Next Steps:")
    print("   • Check the 'demo_visualizations/' directory for all generated files")
    print("   • Open 'fhmv_comprehensive_report.html' for the full interactive report")
    print("   • View '3d_trajectory.html' for interactive 3D regime visualization")
    print("   • Use the saved model for further analysis or production deployment")

def quick_demo():
    """Quick demonstration with minimal output."""
    print("🚀 FHMV Quick Demo")
    
    trainer = FHMVUnifiedTrainer()
    data = trainer.generate_synthetic_data(500)
    
    print("Training model...")
    results = trainer.train_model(data, visualize=True)
    
    print(f"✅ Training completed with grade: {results['quality_assessment']['grade']}")
    
    if trainer.visualization_integrator is not None:
        print("Creating visualizations...")
        trainer.create_training_visualizations()
        trainer.generate_html_report(output_path='quick_demo_report.html')
        print("✅ Quick demo completed! Check 'quick_demo_report.html'")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='FHMV Enhanced Training Demo')
    parser.add_argument('--quick', action='store_true', 
                       help='Run quick demo instead of full demo')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Set random seed
    np.random.seed(args.seed)
    
    try:
        if args.quick:
            quick_demo()
        else:
            main()
    except KeyboardInterrupt:
        print("\n\n⚠️ Demo interrupted by user")
    except Exception as e:
        print(f"\n❌ Demo failed with error: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("\n👋 Thanks for trying the FHMV Enhanced Training Demo!")