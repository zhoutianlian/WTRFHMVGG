# FHMV Model Training Guide
## Complete Guide to Training Factor-based Hidden Markov Model Variants

---

## 📋 Table of Contents
- [Overview](#overview)
- [File Structure](#file-structure)
- [Quick Start](#quick-start)
- [Detailed Usage](#detailed-usage)
- [Configuration](#configuration)
- [API Reference](#api-reference)
- [Troubleshooting](#troubleshooting)
- [Advanced Features](#advanced-features)

---

## 🎯 Overview

The FHMV (Factor-based Hidden Markov Model Variant) modeling directory provides a comprehensive system for training sophisticated market regime detection models. The system has been **unified and streamlined** to eliminate redundancy while preserving all functionality from the original implementations.

### Key Features
- **Unified Training System**: Single interface combining all previous training approaches
- **Advanced Synthetic Data Generation**: Realistic market regime simulation
- **Production-Ready**: Model versioning, quality assessment, monitoring
- **Flexible Configuration**: YAML-based with programmatic override
- **Comprehensive Evaluation**: Multiple metrics and visualizations
- **Self-Contained**: No external dependencies (database integration optional)

### Model Architecture
The FHMV model identifies **6 market regimes**:
- **ST** (Stable Trend): Low volatility trending markets
- **VT** (Volatile Trend): High volatility trending markets  
- **RC** (Range-bound Consolidation): Sideways/range-bound markets
- **RHA** (Reversal/High Absorption): High absorption reversal patterns
- **HPEM** (High Pressure/Extreme Move): Extreme directional moves
- **AMB** (Ambiguous): Mixed/uncertain market conditions

### Internal Engine Structure
- `FHMVCoreEngine` parameterizes the latent state space directly from the training config—regime count, factorial persistence/jump/leverage chains, Student-t mixture size, and feature dimensionality—so inputs must supply the canonical 10-feature column set (`src/modeling/fhmv_core_engine.py:33`, `src/modeling/fhmv_core_engine.py:35`, `src/modeling/fhmv_core_engine.py:37`, `src/modeling/fhmv_core_engine.py:38`).
- Combined latent states are formed by the Cartesian product of factorial components and cached for transition/inference lookups, giving every state its own Student's t mixture whose base weights, means, covariances, and degrees of freedom initialize from KMeans clustering before EM refinement (`src/modeling/fhmv_core_engine.py:90`, `src/modeling/fhmv_core_engine.py:131`, `src/modeling/fhmv_core_engine.py:142`, `src/modeling/fhmv_core_engine.py:155`).
- Persistence, jump, leverage, and global variance magnitude parameters rescale each state's base covariance via `_calculate_fhmv_factors_for_state` and `_get_effective_covariance`, linking factorial activity to observation volatility (`src/modeling/fhmv_core_engine.py:184`, `src/modeling/fhmv_core_engine.py:207`).
- Inference helpers expose Viterbi-regime sequences and smoothed or filtered probabilities, optionally remapped to the six external regimes when a mapping is supplied (`src/modeling/fhmv_core_engine.py:891`, `src/modeling/fhmv_core_engine.py:897`).

---

## 📁 File Structure

```
src/modeling/
├── 🔧 fhmv_core_engine.py          # Mathematical FHMV implementation
├── 🚀 fhmv_unified_trainer.py      # Main training system (NEW)
├── 📊 train.py                     # HMM baseline for comparison
├── ⚙️ training_config.yaml         # Configuration parameters
├── 🎮 run_fhmv_training.py         # Command-line interface
├── 📚 TRAINING_GUIDE.md            # This guide
├── 📜 README.md                    # Original documentation
└── 🐍 __init__.py                  # Module imports
```

### Core Components

| File | Function | Keep/Update |
|------|----------|-------------|
| `fhmv_core_engine.py` | Mathematical foundation with EM algorithm, Student's t-distributions, and factor calculations | ✅ **KEEP** |
| `fhmv_unified_trainer.py` | **NEW** - Unified training system combining all previous implementations | 🆕 **NEW** |
| `train.py` | HMM baseline trainer for comparison and validation | ✅ **KEEP** |
| `training_config.yaml` | Comprehensive configuration with 150+ parameters | ✅ **KEEP** |
| `run_fhmv_training.py` | Command-line interface | 🔄 **UPDATE** |

### Removed Files (Redundant)
- ❌ `fhmv_trainer.py` - Database-integrated trainer (functionality merged)
- ❌ `advanced_training_pipeline.py` - Production pipeline (functionality merged)
- ❌ `legacy_training_pipeline.py` - Original methodology (functionality merged)

---

## 🚀 Quick Start

### 1. Basic Training (Python)
```python
from src.modeling import FHMVUnifiedTrainer

# Create trainer with default config
trainer = FHMVUnifiedTrainer()

# Generate synthetic data
data = trainer.generate_synthetic_data(n_samples=1000)

# Train model with visualization
results = trainer.train_model(data, visualize=True)

# Check quality
print(f"Training Quality: {results['quality_assessment']['grade']}")
```

### 2. Command-Line Training
```bash
# Basic training
python src/modeling/run_fhmv_training.py

# Custom configuration
python src/modeling/run_fhmv_training.py --config custom_config.yaml

# More samples with visualization
python src/modeling/run_fhmv_training.py --samples 2000 --visualize

# Multiple random starts for robustness
python src/modeling/run_fhmv_training.py --random-starts 5
```

### 3. Using Your Own Data
```python
import pandas as pd
from src.modeling import FHMVUnifiedTrainer

# Load your data (must have required features)
your_data = pd.read_csv('your_market_data.csv')

# Required columns: LM, SR, Abs, RoC, RoC2, P, T, Vol, RPN, Delta
trainer = FHMVUnifiedTrainer()
results = trainer.train_model(your_data, validate=True)
```

---

## 📖 Detailed Usage

### Training Modes

The unified trainer supports multiple training modes:

#### 1. Production Mode (Default)
```python
trainer = FHMVUnifiedTrainer(mode='production')
```
- Advanced monitoring and quality assessment
- Multiple random starts for robustness
- Comprehensive evaluation metrics
- Production-ready model versioning

#### 2. Legacy Mode
```python
trainer = FHMVUnifiedTrainer(mode='legacy')
```
- Preserves original methodology exactly
- Compatible with original configurations
- Simplified monitoring

#### 3. Research Mode
```python
trainer = FHMVUnifiedTrainer(mode='research')
```
- Extended logging and debugging
- Additional experimental features
- Detailed convergence analysis

### Loading Features from the Database
```python
from datetime import datetime

trainer = FHMVUnifiedTrainer()
results = trainer.train_model(
    use_database=True,
    start_time=datetime(2024, 1, 1),
    end_time=datetime(2024, 6, 1),
    visualize=False
)
```
- Reads records from the placeholder table `btc_fhmv_feature_store(feature_time, feature_name, feature_value)`.
- Merges hourly and 10-minute feeds onto a 10-minute grid using linear interpolation to fill gaps.
- The processed dataset is accessible after training via `trainer.latest_training_dataset_` for reporting or exports.

### Training Workflow
1. Preprocess data with forward/back fill, outlier filtering, and optional standard scaling to preserve feature distribution assumptions before any split (`src/modeling/fhmv_unified_trainer.py:520`).
2. Optionally split into train/validation folds, then build the engine configuration so both subsets share identical preprocessing (`src/modeling/fhmv_unified_trainer.py:371`, `src/modeling/fhmv_unified_trainer.py:379`).
3. For each configured random start, instantiate `FHMVCoreEngine`, run its EM loop (with optional live monitoring), log attempt metadata, and retain the best-likelihood model (`src/modeling/fhmv_unified_trainer.py:400`, `src/modeling/fhmv_unified_trainer.py:414`, `src/modeling/fhmv_unified_trainer.py:421`, `src/modeling/fhmv_unified_trainer.py:447`).
4. Re-evaluate the winning model, collect prediction/confidence diagnostics, score overall quality, and trigger visualization/reporting hooks to populate training history (`src/modeling/fhmv_unified_trainer.py:474`, `src/modeling/fhmv_unified_trainer.py:480`, `src/modeling/fhmv_unified_trainer.py:491`).

### Data Requirements

#### Required Features (10 columns):
1. **LM** - Long/Short Market pressure
2. **SR** - Short Ratio 
3. **Abs** - Absorption rate
4. **RoC** - Rate of Change
5. **RoC2** - Rate of Change squared
6. **P** - Price level
7. **T** - Trend indicator
8. **Vol** - Volatility measure
9. **RPN** - Regime prediction noise
10. **Delta** - Delta feature

#### Optional Columns:
- `regime` - True regime labels (for evaluation)
- `timestamp` - Time information

### Training Process

#### 1. Data Preprocessing
```python
# Automatic preprocessing includes:
# - Missing value handling (forward fill)
# - Outlier removal (3-sigma rule)
# - Feature scaling (standardization)
# - Data validation

trainer = FHMVUnifiedTrainer()
data = trainer.generate_synthetic_data(1000)
# Data is automatically preprocessed during training
```

#### 2. Model Training with Multiple Starts
```python
# Training with 3 random initializations (default)
results = trainer.train_model(data, validate=True)

# Access individual training attempts
for i, attempt in enumerate(results['training_attempts']):
    print(f"Attempt {i+1}: LL = {attempt['likelihood']:.4f}")
```

#### 3. Quality Assessment
```python
quality = results['quality_assessment']
print(f"Overall Grade: {quality['grade']}")
print(f"Score: {quality['score']}/100")
print(f"Log-likelihood Score: {quality['log_likelihood_score']}")
print(f"Confidence Score: {quality['confidence_score']}")
```

### Making Predictions

```python
# Generate test data
test_data = trainer.generate_synthetic_data(200)

# Get predictions and probabilities
predictions, probabilities = trainer.predict(test_data, return_probabilities=True)

# Regime predictions (0-5)
print(f"Predicted regimes: {predictions[:10]}")

# Confidence scores
confidence = np.max(probabilities, axis=1)
print(f"Mean confidence: {np.mean(confidence):.3f}")
```

### Model Persistence

```python
# Save trained model
trainer.save_model('models/fhmv_model_20241203.pkl')

# Load model later
new_trainer = FHMVUnifiedTrainer()
new_trainer.load_model('models/fhmv_model_20241203.pkl')

# Continue making predictions
predictions = new_trainer.predict(new_data)
```

---

## ⚙️ Configuration

### YAML Configuration File

The `training_config.yaml` file contains **150+ parameters** organized into logical sections:

```yaml
# Core model architecture
model_architecture:
  num_fhmv_regimes: 6          # Number of final regimes
  num_features: 10             # Input feature dimension
  num_mixture_components: 3    # Student's t-mixture complexity
  num_combined_states: 16      # Internal state granularity

# EM algorithm settings
em_algorithm:
  em_max_iterations: 50        # Maximum EM iterations
  em_tolerance: 1e-4          # Convergence threshold
  num_random_starts: 3        # Multiple initializations

# Student's t-distribution parameters
student_t_params:
  dof_bounds: {min: 2.1, max: 30.0}  # Degrees of freedom bounds
  initial_dof: 5.0                    # Starting DoF value

# Performance targets
performance_targets:
  min_log_likelihood: -2.0     # Minimum acceptable log-likelihood
  max_training_time: 60        # Maximum training time (minutes)
  target_confidence: 0.75      # Target prediction confidence
```

### Programmatic Configuration

```python
# Override specific parameters
config_updates = {
    'em_algorithm': {
        'em_max_iterations': 100,
        'num_random_starts': 5
    },
    'performance_targets': {
        'min_log_likelihood': -1.5
    }
}

# Apply to trainer
trainer = FHMVUnifiedTrainer()
trainer.config.update(config_updates)
```

### Key Configuration Sections

| Section | Purpose | Key Parameters |
|---------|---------|---------------|
| `model_architecture` | Model structure | `num_fhmv_regimes`, `num_features` |
| `em_algorithm` | Training algorithm | `em_max_iterations`, `em_tolerance` |
| `student_t_params` | Distribution parameters | `dof_bounds`, `initial_dof` |
| `numerical_stability` | Numerical settings | `regularization_strength`, `min_eigenvalue` |
| `data_processing` | Preprocessing | `scaling_method`, `outlier_threshold` |
| `monitoring` | Training monitoring | `log_interval`, `early_stopping_patience` |
| `performance_targets` | Quality thresholds | `min_log_likelihood`, `target_confidence` |

---

## 🔍 API Reference

### FHMVUnifiedTrainer Class

#### Constructor
```python
FHMVUnifiedTrainer(config_path=None, mode='production')
```

**Parameters:**
- `config_path` (str, optional): Path to YAML configuration file
- `mode` (str): Training mode - 'production', 'legacy', or 'research'

#### Core Methods

##### `generate_synthetic_data(n_samples, regime_params=None)`
Generate synthetic market data with realistic regime characteristics.

**Returns:** `pd.DataFrame` with features and regime labels

##### `train_model(data, validate=True, visualize=True)`
Train FHMV model with comprehensive monitoring.

**Parameters:**
- `data` (pd.DataFrame): Training data
- `validate` (bool): Perform validation split
- `visualize` (bool): Create training plots

**Returns:** `Dict` with training results and metrics

##### `predict(new_data, return_probabilities=True)`
Make regime predictions on new data.

**Returns:** 
- If `return_probabilities=True`: `(predictions, probabilities)`
- If `return_probabilities=False`: `predictions` only

##### `evaluate_model(test_data, metrics=['accuracy', 'log_likelihood'])`
Evaluate model performance on test data.

**Returns:** `Dict` with requested metrics

##### `save_model(path, include_config=True)`
Save trained model to disk.

##### `load_model(path)`
Load previously saved model.

### Utility Functions

```python
# Convenience functions
from src.modeling import create_trainer, quick_train

# Create trainer instance
trainer = create_trainer(config_path='config.yaml', mode='production')

# Quick training for demos
trainer = quick_train(n_samples=1000, visualize=True)
```

---

## 🔧 Troubleshooting

### Common Issues

#### 1. **Import Errors**
```python
# Error: ModuleNotFoundError: No module named 'src.modeling'
# Solution: Run from project root directory
import sys
sys.path.append('/path/to/project/root')
from src.modeling import FHMVUnifiedTrainer
```

#### 2. **Configuration Issues**
```python
# Error: Invalid configuration parameter
# Solution: Check parameter names in training_config.yaml
trainer = FHMVUnifiedTrainer()
print(trainer.config.keys())  # See available sections
```

#### 3. **Training Failures**
```python
# All training attempts failed
# Causes: 
# - Insufficient data (need at least 100 samples)
# - All NaN/invalid features
# - Extreme parameter bounds

# Solutions:
data = trainer.generate_synthetic_data(1000)  # Use more data
data = data.dropna()  # Remove NaN values
trainer.config['em_algorithm']['num_random_starts'] = 5  # More attempts
```

#### 4. **Memory Issues**
```python
# Large datasets causing memory errors
# Solutions:
trainer.config['training_data']['train_size'] = 2000  # Limit sample size
trainer.config['advanced']['num_threads'] = 2  # Reduce parallelization
```

#### 5. **Poor Model Quality**
```python
# Low quality assessment scores
# Solutions:
trainer.config['em_algorithm']['em_max_iterations'] = 100  # More iterations
trainer.config['em_algorithm']['num_random_starts'] = 5   # More attempts
trainer.config['student_t_params']['dof_bounds']['max'] = 50  # Relax bounds
```

### Performance Optimization

#### For Large Datasets:
```python
# Optimize for speed
config = {
    'em_algorithm': {'em_max_iterations': 30},
    'monitoring': {'log_interval': 10},
    'advanced': {'num_threads': 8}
}
trainer = FHMVUnifiedTrainer()
trainer.config.update(config)
```

#### For High Accuracy:
```python
# Optimize for quality
config = {
    'em_algorithm': {
        'em_max_iterations': 100,
        'num_random_starts': 10,
        'em_tolerance': 1e-6
    }
}
```

---

## 🚀 Advanced Features

### 1. Custom Regime Generation

```python
# Define custom regime parameters
regime_params = {
    'regime_persistence': 0.9,  # Higher persistence
    'volatility_scaling': 1.5,  # More volatile regimes
    'trend_strength': 0.8       # Stronger trends
}

data = trainer.generate_synthetic_data(
    n_samples=2000, 
    regime_params=regime_params
)
```

### 2. Hyperparameter Optimization

```python
# Using Optuna (if available)
import optuna

def objective(trial):
    # Suggest hyperparameters
    max_iter = trial.suggest_int('max_iter', 30, 100)
    tolerance = trial.suggest_float('tolerance', 1e-6, 1e-3, log=True)
    
    # Update config
    trainer.config['em_algorithm']['em_max_iterations'] = max_iter
    trainer.config['em_algorithm']['em_tolerance'] = tolerance
    
    # Train and return quality score
    results = trainer.train_model(data, visualize=False)
    return results['quality_assessment']['score']

# Run optimization
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50)
```

### 3. Incremental Training

```python
# Train on initial data
initial_data = trainer.generate_synthetic_data(800)
results = trainer.train_model(initial_data)

# Add new data and retrain (warm start)
new_data = trainer.generate_synthetic_data(200)
combined_data = pd.concat([initial_data, new_data])

# Enable warm start for faster retraining
trainer.config['advanced']['warm_start'] = True
updated_results = trainer.train_model(combined_data)
```

### 4. Model Ensemble

```python
# Train multiple models with different configurations
models = []
for i in range(5):
    trainer = FHMVUnifiedTrainer()
    trainer.config['advanced']['random_seed'] = i
    data = trainer.generate_synthetic_data(1000)
    results = trainer.train_model(data, visualize=False)
    models.append(trainer)

# Ensemble predictions
def ensemble_predict(models, data):
    all_probs = []
    for model in models:
        _, probs = model.predict(data, return_probabilities=True)
        all_probs.append(probs)
    
    # Average probabilities
    ensemble_probs = np.mean(all_probs, axis=0)
    ensemble_preds = np.argmax(ensemble_probs, axis=1)
    
    return ensemble_preds, ensemble_probs
```

### 5. Model Interpretation

```python
# Analyze regime characteristics
results = trainer.train_model(data)

# Feature importance per regime
feature_importance = {}
for regime in range(6):
    regime_data = data[data['regime'] == regime]
    importance = np.abs(regime_data[trainer.feature_names].mean())
    feature_importance[trainer.regime_names[regime]] = importance

# Transition analysis
predictions = trainer.predict(data, return_probabilities=False)[0]
transitions = np.column_stack([predictions[:-1], predictions[1:]])
transition_matrix = np.zeros((6, 6))
for prev, next in transitions:
    transition_matrix[prev, next] += 1

transition_matrix = transition_matrix / transition_matrix.sum(axis=1, keepdims=True)
```

---

## 📊 Quality Assessment Guide

### Quality Grades

| Grade | Score Range | Log-Likelihood | Confidence | Description |
|-------|-------------|----------------|------------|-------------|
| **Excellent** | 90-100 | > -2.0 | > 75% | Production-ready model |
| **Good** | 75-89 | > -3.0 | > 65% | Suitable for most applications |
| **Acceptable** | 60-74 | > -5.0 | > 55% | May need parameter tuning |
| **Poor** | < 60 | < -5.0 | < 55% | Requires significant improvement |

### Improvement Strategies

#### For Poor Log-Likelihood:
- Increase `em_max_iterations`
- Add more `num_random_starts`
- Adjust `student_t_params` bounds
- Check data quality and preprocessing

#### For Low Confidence:
- Increase model complexity (`num_mixture_components`)
- Improve data preprocessing
- Use more training data
- Check feature engineering

#### For Poor Regime Distribution:
- Adjust synthetic data generation parameters
- Check regime mapping configuration
- Validate input data balance

---

## 📚 Examples and Use Cases

### Example 1: Basic Research Workflow
```python
# Complete research workflow
from src.modeling import FHMVUnifiedTrainer
import numpy as np
import pandas as pd

# 1. Initialize trainer
trainer = FHMVUnifiedTrainer(mode='research')

# 2. Generate and inspect data
data = trainer.generate_synthetic_data(1500)
print(data.describe())
print(f"Regime distribution: {data['regime'].value_counts()}")

# 3. Train with validation
results = trainer.train_model(data, validate=True, visualize=True)

# 4. Analyze results
quality = results['quality_assessment']
print(f"Training Quality: {quality['grade']} ({quality['score']}/100)")

# 5. Test predictions
test_data = trainer.generate_synthetic_data(300)
predictions, probabilities = trainer.predict(test_data, return_probabilities=True)

# 6. Evaluate performance
metrics = trainer.evaluate_model(test_data, metrics=['accuracy', 'log_likelihood', 'confidence'])
print(f"Test Accuracy: {metrics.get('accuracy', 'N/A')}")
print(f"Test Log-Likelihood: {metrics['log_likelihood']:.4f}")

# 7. Save model
trainer.save_model(f"models/research_model_{datetime.now().strftime('%Y%m%d')}.pkl")
```

### Example 2: Production Deployment
```python
# Production-ready model training
def train_production_model(config_path='production_config.yaml'):
    # Initialize with production config
    trainer = FHMVUnifiedTrainer(config_path=config_path, mode='production')
    
    # Generate large dataset
    data = trainer.generate_synthetic_data(n_samples=5000)
    
    # Train with extensive validation
    results = trainer.train_model(data, validate=True, visualize=False)
    
    # Quality gate - only accept high-quality models
    quality = results['quality_assessment']
    if quality['score'] < 75:
        raise ValueError(f"Model quality too low: {quality['grade']} ({quality['score']}/100)")
    
    # Save with version info
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    model_path = f"models/production_fhmv_v{timestamp}.pkl"
    trainer.save_model(model_path)
    
    # Create deployment report
    report = {
        'model_path': model_path,
        'quality': quality,
        'performance': results.get('train_likelihood'),
        'config': trainer.config,
        'training_time': results.get('training_time')
    }
    
    return trainer, report

# Deploy model
try:
    model, report = train_production_model()
    print(f"✅ Production model deployed: {report['model_path']}")
    print(f"📊 Quality: {report['quality']['grade']}")
except ValueError as e:
    print(f"❌ Deployment failed: {e}")
```

### Example 3: Comparative Analysis
```python
# Compare different model configurations
configs = {
    'baseline': {'em_algorithm': {'em_max_iterations': 30}},
    'extended': {'em_algorithm': {'em_max_iterations': 100}},
    'robust': {'em_algorithm': {'num_random_starts': 10}}
}

results = {}
data = trainer.generate_synthetic_data(1000)

for name, config in configs.items():
    print(f"\n--- Training {name} model ---")
    trainer = FHMVUnifiedTrainer()
    trainer.config.update(config)
    
    result = trainer.train_model(data, visualize=False)
    results[name] = {
        'quality_score': result['quality_assessment']['score'],
        'log_likelihood': result['train_likelihood'],
        'training_time': result.get('training_time', 0)
    }

# Compare results
comparison = pd.DataFrame(results).T
print("\n📊 Model Comparison:")
print(comparison.round(3))

# Best model
best_model = comparison['quality_score'].idxmax()
print(f"\n🏆 Best model: {best_model}")
```

---

## 🎯 Conclusion

The unified FHMV training system provides a comprehensive, production-ready solution for market regime detection. By consolidating multiple implementations into a single, well-tested framework, it eliminates redundancy while preserving all functionality.

### Key Benefits:
- **Simplified Interface**: Single entry point for all training needs
- **Production Ready**: Quality assessment, monitoring, model versioning
- **Flexible Configuration**: Easy customization for different use cases
- **Comprehensive Evaluation**: Multiple metrics and visualizations
- **Self-Contained**: No external dependencies required

### Next Steps:
1. **Start with Quick Start** examples to familiarize yourself with the API
2. **Customize Configuration** based on your specific requirements
3. **Implement Quality Gates** for production deployments
4. **Explore Advanced Features** for research and optimization

For additional support or questions, refer to the troubleshooting section or examine the comprehensive docstrings in the code.

---

*Generated by FHMV Unified Training System - Version 1.0*
