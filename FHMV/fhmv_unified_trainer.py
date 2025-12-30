#!/usr/bin/env python3
"""
Unified FHMV Model Training System
=================================

This module consolidates all FHMV training functionality into a single,
comprehensive trainer that combines the best features from multiple
training implementations.

Features:
- Synthetic data generation with realistic market characteristics
- Advanced training pipeline with monitoring and quality assessment
- Flexible configuration system (YAML + programmatic)
- Production-ready features (model versioning, artifact management)
- Optional database integration (no hard dependencies)
- Comprehensive visualization and reporting

Author: FHMV Development Team
"""

import os
import sys
import yaml
import pickle
import numpy as np
import pandas as pd
import logging
# Optional visualization imports
try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    plt = None
    sns = None
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any, Union
import warnings
warnings.filterwarnings('ignore')

try:
    from .fhmv_core_engine import FHMVCoreEngine
except ImportError:
    # Fallback for direct imports
    import sys
    import os
    current_dir = os.path.dirname(os.path.abspath(__file__))
    sys.path.append(current_dir)
    from fhmv_core_engine import FHMVCoreEngine

# Optional imports with graceful fallback
try:
    import optuna
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    optuna = None

try:
    from sklearn.preprocessing import StandardScaler
    from sklearn.model_selection import train_test_split
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# Advanced visualization system imports
try:
    from .fhmv_visualization import (
        FHMVVisualizationSystem, 
        FHMVVisualizationIntegrator,
        FHMVSpecializedVisualizations
    )
    ADVANCED_VIZ_AVAILABLE = True
except ImportError:
    # Fallback for direct imports
    try:
        from fhmv_visualization import (
            FHMVVisualizationSystem, 
            FHMVVisualizationIntegrator,
            FHMVSpecializedVisualizations
        )
        ADVANCED_VIZ_AVAILABLE = True
    except ImportError:
        ADVANCED_VIZ_AVAILABLE = False
        FHMVVisualizationSystem = None
        FHMVVisualizationIntegrator = None
        FHMVSpecializedVisualizations = None

class FHMVUnifiedTrainer:
    """
    Unified FHMV training system combining advanced pipeline, legacy methodology,
    and database integration capabilities.
    """
    
    # Mocked database source identifiers – replace with actual schema when ready
    FEATURE_STORE_TABLE = "btc_fhmv_feature_store"
    FEATURE_STORE_TIME_COLUMN = "feature_time"
    FEATURE_STORE_NAME_COLUMN = "feature_name"
    FEATURE_STORE_VALUE_COLUMN = "feature_value"
    RESAMPLE_FREQUENCY = '10T'

    def __init__(self, config_path: Optional[str] = None, mode: str = 'production'):
        """
        Initialize the unified FHMV trainer.
        
        Args:
            config_path: Path to YAML config file. If None, uses default config.
            mode: Training mode ('production', 'legacy', 'research')
        """
        self.mode = mode
        self.config = self._load_config(config_path)
        self.model = None
        self.training_history = []
        self.best_log_likelihood = -np.inf
        self.scaler = None
        self.logger = logging.getLogger(__name__)
        self.latest_training_dataset_: Optional[pd.DataFrame] = None
        
        # FHMV feature names (standard set)
        self.feature_names = [
            'LM', 'SR', 'Abs', 'RoC', 'RoC2', 
            'P', 'T', 'Vol', 'RPN', 'Delta'
        ]
        self.regime_names = ['ST', 'VT', 'RC', 'RHA', 'HPEM', 'AMB']
        
        # Initialize advanced visualization system
        self.visualization_integrator = None
        if ADVANCED_VIZ_AVAILABLE:
            try:
                self.visualization_integrator = FHMVVisualizationIntegrator(self)
                print("🎨 Advanced visualization system initialized")
            except Exception as e:
                print(f"⚠️ Failed to initialize visualization system: {e}")
                self.visualization_integrator = None
        
        # Set random seed for reproducibility
        if 'random_seed' in self.config.get('advanced', {}):
            np.random.seed(self.config['advanced']['random_seed'])
        
        print(f"🚀 FHMV Unified Trainer Initialized (Mode: {mode})")
        print(f"📊 Model: {self.config['model_architecture']['num_fhmv_regimes']} regimes, "
              f"{self.config['model_architecture']['num_features']} features")

    def _load_config(self, config_path: Optional[str]) -> Dict[str, Any]:
        """Load configuration from YAML file or use defaults."""
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r') as f:
                config = yaml.safe_load(f)
            print(f"✅ Loaded config from: {config_path}")
            return config
        
        # Default comprehensive configuration
        default_config = {
            'model_architecture': {
                'num_fhmv_regimes': 6,
                'num_features': 10,
                'num_mixture_components': 3,
                'num_combined_states': 16,
                'num_persistence_chains': 2,
                'num_jump_states': 2,
                'num_leverage_states': 2,
                'num_stmm_mix_components': 2
            },
            'em_algorithm': {
                'em_max_iterations': 50,
                'em_tolerance': 1e-4,
                'num_random_starts': 3,
                'min_em_iterations': 10
            },
            'student_t_params': {
                'dof_bounds': {'min': 2.1, 'max': 30.0},
                'initial_dof': 5.0,
                'dof_tolerance': 1e-4,
                'max_dof_iterations': 100
            },
            'numerical_stability': {
                'min_eigenvalue': 1e-6,
                'log_prob_clip': {'min': -500, 'max': 500},
                'regularization_strength': 1e-6,
                'cholesky_tolerance': 1e-8
            },
            'factor_structure': {
                'persistence_weight': 0.7,
                'jump_weight': 0.2,
                'leverage_weight': 0.1
            },
            'data_processing': {
                'scaling_method': 'standard',
                'missing_value_method': 'forward_fill',
                'outlier_threshold': 3.0,
                'smoothing_window': 3
            },
            'training_data': {
                'train_size': 1000,
                'validation_ratio': 0.2,
                'test_ratio': 0.2
            },
            'regime_mapping': {
                'combined_to_final': {
                    0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 0, 7: 1,
                    8: 2, 9: 3, 10: 4, 11: 5, 12: 0, 13: 1, 14: 2, 15: 3
                }
            },
            'monitoring': {
                'log_interval': 5,
                'checkpoint_interval': 20,
                'early_stopping_patience': 25,
                'validation_metric': 'log_likelihood'
            },
            'advanced': {
                'warm_start': False,
                'num_threads': 4,
                'random_seed': 42,
                'debug_mode': False
            },
            'performance_targets': {
                'min_log_likelihood': -2.0,
                'max_training_time': 60,
                'target_confidence': 0.75
            }
        }
        
        print("✅ Using default configuration")
        return default_config
    
    def generate_synthetic_data(self, n_samples: Optional[int] = None, 
                              regime_params: Optional[Dict] = None) -> pd.DataFrame:
        """
        Generate synthetic FHMV-compatible data with realistic market characteristics.
        Combines methodologies from legacy and advanced pipelines.
        
        Args:
            n_samples: Number of samples to generate
            regime_params: Custom regime generation parameters
            
        Returns:
            DataFrame with synthetic market data
        """
        if n_samples is None:
            n_samples = self.config['training_data']['train_size']
        
        print(f"🔄 Generating {n_samples} synthetic samples...")
        
        # Enhanced regime generation with persistence
        regime_persistence = 0.85  # 85% chance of staying in same regime
        regimes = []
        current_regime = np.random.choice(6)  # Start with random regime
        
        for i in range(n_samples):
            if np.random.random() < regime_persistence and i > 0:
                # Stay in current regime
                regimes.append(current_regime)
            else:
                # Switch to new regime (with transition probabilities)
                transition_probs = self._get_regime_transition_probs(current_regime)
                current_regime = np.random.choice(6, p=transition_probs)
                regimes.append(current_regime)
        
        regimes = np.array(regimes)
        
        # Generate features based on regime-specific characteristics
        features_data = []
        
        for t in range(n_samples):
            regime = regimes[t]
            features = self._generate_regime_specific_features(regime, t)
            features_data.append(features)
        
        # Create DataFrame
        df = pd.DataFrame(features_data, columns=self.feature_names)
        df['regime'] = regimes
        df['timestamp'] = pd.date_range(start='2020-01-01', periods=n_samples, freq='1H')
        
        print(f"✅ Generated {n_samples} samples with regime distribution:")
        regime_counts = pd.Series(regimes).value_counts().sort_index()
        for i, count in regime_counts.items():
            regime_name = self.regime_names[i] if i < len(self.regime_names) else f'R{i}'
            print(f"   {regime_name}: {count} ({count/n_samples*100:.1f}%)")
        
        return df
    
    def _get_regime_transition_probs(self, current_regime: int) -> np.ndarray:
        """Get transition probabilities from current regime to all regimes."""
        # Base transition matrix (can be customized)
        transitions = np.full(6, 0.1)  # Base probability for all transitions
        transitions[current_regime] = 0.4  # Higher probability to stay
        
        # Normalize
        transitions = transitions / np.sum(transitions)
        return transitions
    
    def _generate_regime_specific_features(self, regime: int, t: int) -> List[float]:
        """Generate features based on regime characteristics."""
        
        if regime == 0:  # ST (Stable Trend)
            LM = np.exp(np.random.normal(0.5, 0.3))
            SR = np.exp(np.random.normal(0.3, 0.2))
            Abs = np.random.normal(1.0, 0.2)
            RoC = np.random.normal(0.02, 0.01)
            Vol = np.random.gamma(1.5, 0.1)
            P = np.random.normal(100, 2)
            T = np.random.normal(0.5, 0.1)  # Slight positive trend
            
        elif regime == 1:  # VT (Volatile Trend)
            LM = np.exp(np.random.normal(1.5, 0.4))
            SR = np.exp(np.random.normal(1.0, 0.3))
            Abs = np.random.normal(0.7, 0.3)
            RoC = np.random.normal(0.05, 0.03)
            Vol = np.random.gamma(3, 0.2)
            P = np.random.normal(100, 5)
            T = np.random.normal(0.8, 0.2)  # Strong trend
            
        elif regime == 2:  # RC (Range-bound Consolidation)
            LM = np.exp(np.random.normal(0.8, 0.3))
            SR = np.exp(np.random.normal(0.6, 0.2))
            Abs = np.random.normal(1.2, 0.4)
            RoC = np.random.normal(0.0, 0.005)
            Vol = np.random.gamma(2, 0.15)
            P = np.random.normal(100, 1)
            T = np.random.normal(0.0, 0.1)  # No trend
            
        elif regime == 3:  # RHA (Reversal/High Absorption)
            LM = np.exp(np.random.normal(2.0, 0.5))
            SR = np.exp(np.random.normal(1.5, 0.4))
            Abs = np.random.normal(2.5, 0.5)  # High absorption
            RoC = np.random.normal(-0.03, 0.02)  # Reversal
            Vol = np.random.gamma(2.5, 0.2)
            P = np.random.normal(100, 3)
            T = np.random.normal(-0.5, 0.2)  # Counter-trend
            
        elif regime == 4:  # HPEM (High Pressure/Extreme Move)
            LM = np.exp(np.random.normal(3.0, 0.6))
            SR = np.exp(np.random.normal(2.5, 0.5))
            Abs = np.random.normal(0.3, 0.15)  # Low absorption
            RoC = np.random.normal(0.08, 0.04)  # Extreme move
            Vol = np.random.gamma(4, 0.3)
            P = np.random.normal(100, 8)
            T = np.random.normal(1.2, 0.3)  # Extreme trend
            
        else:  # regime == 5: AMB (Ambiguous)
            LM = np.exp(np.random.normal(1.0, 0.5))
            SR = np.exp(np.random.normal(0.8, 0.4))
            Abs = np.random.normal(1.0, 0.5)
            RoC = np.random.normal(0.0, 0.02)
            Vol = np.random.gamma(2, 0.25)
            P = np.random.normal(100, 4)
            T = np.random.normal(0.0, 0.3)  # Ambiguous
        
        # Generate remaining features
        RoC2 = RoC**2  # Rate of change squared
        RPN = np.random.normal(0, 0.1)  # Regime prediction noise
        Delta = np.random.normal(0, 0.05)  # Delta feature
        
        # Add some temporal correlation
        if t > 0:
            RPN += np.random.normal(0, 0.02)  # Some persistence
        
        return [LM, SR, Abs, RoC, RoC2, P, T, Vol, RPN, Delta]
    
    def train_model(self, data: Optional[pd.DataFrame] = None, validate: bool = True, 
                   visualize: bool = True, real_time_monitoring: bool = False,
                   use_database: bool = False,
                   start_time: Optional[datetime] = None,
                   end_time: Optional[datetime] = None) -> Dict[str, Any]:
        """
        Train FHMV model with comprehensive monitoring and quality assessment.
        
        Args:
            data: Training data DataFrame
            validate: Whether to perform validation
            visualize: Whether to create training visualizations
            real_time_monitoring: Whether to enable real-time training monitoring
            
        Returns:
            Dictionary with training results and metrics
        """
        print("🎯 Starting FHMV Model Training...")

        if use_database or data is None:
            if data is not None and use_database:
                self.logger.warning("`use_database=True` supplied alongside DataFrame input; ignoring provided data and loading from database.")
            data = self.load_features_from_database(start_time=start_time, end_time=end_time)
        elif data is None:
            raise ValueError("No training data provided. Supply a DataFrame or set use_database=True.")

        # Data preprocessing
        processed_data = self._preprocess_data(data)
        self.latest_training_dataset_ = processed_data.copy()
        
        # Split data if validation requested
        if validate:
            train_data, val_data = self._split_data(processed_data)
            print(f"📊 Data split: Train={len(train_data)}, Validation={len(val_data)}")
        else:
            train_data = processed_data
            val_data = None
        
        # Configure FHMV engine
        fhmv_config = self._create_fhmv_config()
        
        # Initialize real-time monitoring if requested
        training_monitor = None
        if real_time_monitoring and self.visualization_integrator is not None:
            try:
                # Access the TrainingMonitor class from the visualization system
                from .fhmv_visualization import FHMVVisualizationSystem
                training_monitor = FHMVVisualizationSystem.TrainingMonitor()
                print("📈 Real-time training monitoring enabled")
            except Exception as e:
                print(f"⚠️ Failed to initialize real-time monitoring: {e}")
                training_monitor = None
        elif real_time_monitoring:
            print("⚠️ Real-time monitoring requested but advanced visualization not available")

        # Train with multiple random starts for robustness
        best_model = None
        best_likelihood = -np.inf
        training_attempts = []

        num_starts = self.config['em_algorithm']['num_random_starts']
        print(f"🔄 Training with {num_starts} random starts...")

        for start_idx in range(num_starts):
            print(f"\n--- Training Attempt {start_idx + 1}/{num_starts} ---")

            try:
                # Initialize new model
                model = FHMVCoreEngine(fhmv_config)

                # Train model with monitoring
                start_time = datetime.now()

                # Pass training monitor to the core engine for real-time updates
                model.train(train_data[self.feature_names], training_monitor=training_monitor)

                training_time = (datetime.now() - start_time).total_seconds()

                # Evaluate model
                likelihood = self._evaluate_model(model, train_data)

                # Enhanced attempt results with detailed training history
                attempt_results = {
                    'attempt_id': start_idx + 1,
                    'start_idx': start_idx,
                    'likelihood': likelihood,
                    'training_time': training_time,
                    'model': model,
                    'converged': getattr(model, 'converged_', False),
                    'final_iteration': getattr(model, 'final_iteration_', 0),
                    'total_training_time': getattr(model, 'total_training_time_', training_time)
                }

                # Add detailed training history if available
                if hasattr(model, 'log_likelihood_history_'):
                    attempt_results['log_likelihoods'] = model.log_likelihood_history_
                if hasattr(model, 'parameter_history_'):
                    attempt_results['parameter_history'] = model.parameter_history_

                training_attempts.append(attempt_results)

                print(f"   Log-likelihood: {likelihood:.4f}")
                print(f"   Training time: {training_time:.1f}s")
                print(f"   Converged: {attempt_results['converged']}")
                print(f"   Iterations: {attempt_results['final_iteration']}")

                # Keep best model
                if likelihood > best_likelihood:
                    best_likelihood = likelihood
                    best_model = model
                    print("   ⭐ New best model!")

            except Exception as e:
                print(f"   ❌ Training attempt {start_idx + 1} failed: {e}")
                # Still record failed attempts for analysis
                failed_attempt = {
                    'attempt_id': start_idx + 1,
                    'start_idx': start_idx,
                    'likelihood': -np.inf,
                    'training_time': 0,
                    'model': None,
                    'error': str(e),
                    'converged': False,
                    'final_iteration': 0
                }
                training_attempts.append(failed_attempt)
                continue
        
        if best_model is None:
            raise RuntimeError("All training attempts failed")
        
        self.model = best_model
        self.best_log_likelihood = best_likelihood
        
        # Comprehensive evaluation
        results = self._evaluate_training_results(best_model, train_data, val_data)
        results['training_attempts'] = training_attempts
        results['best_likelihood'] = best_likelihood
        
        # Quality assessment
        quality = self._assess_training_quality(results)
        results['quality_assessment'] = quality
        
        print(f"\n🎉 Training completed!")
        print(f"   Best log-likelihood: {best_likelihood:.4f}")
        print(f"   Quality assessment: {quality['grade']} ({quality['score']:.1f}/100)")
        
        # Generate visualizations
        if visualize:
            self._create_training_visualizations(results, train_data)
        
        # Save enhanced training history
        training_session = {
            'timestamp': datetime.now(),
            'config': self.config,
            'results': results,
            'training_metadata': {
                'real_time_monitoring_enabled': real_time_monitoring,
                'validation_enabled': validate,
                'visualization_enabled': visualize,
                'num_training_attempts': len(training_attempts),
                'successful_attempts': len([a for a in training_attempts if a.get('likelihood', -np.inf) > -np.inf]),
                'total_training_time': sum(a.get('training_time', 0) for a in training_attempts),
                'data_shape': train_data.shape,
                'feature_names': self.feature_names
            }
        }

        # Add monitoring-specific information if available
        if training_monitor is not None:
            training_session['training_metadata']['monitoring_data'] = {
                'iterations_monitored': len(training_monitor.data_buffer['iterations']),
                'final_log_likelihood': training_monitor.data_buffer['log_likelihoods'][-1] if training_monitor.data_buffer['log_likelihoods'] else None,
                'total_iterations': training_monitor.data_buffer['iterations'][-1] if training_monitor.data_buffer['iterations'] else 0
            }

        self.training_history.append(training_session)
        
        return results

    def load_features_from_database(self,
                                     start_time: Optional[datetime] = None,
                                     end_time: Optional[datetime] = None,
                                     frequency: str = RESAMPLE_FREQUENCY) -> pd.DataFrame:
        """Load FHMV feature set from the feature store and merge to uniform frequency."""
        try:
            from src.data_management.database_manager import DatabaseManager
        except ImportError as exc:
            raise ImportError("DatabaseManager is required to load features from the database.") from exc

        db_manager = DatabaseManager()

        conditions: List[str] = []
        params: List[Any] = []

        if start_time is not None:
            conditions.append(f"{self.FEATURE_STORE_TIME_COLUMN} >= %s")
            params.append(start_time)
        if end_time is not None:
            conditions.append(f"{self.FEATURE_STORE_TIME_COLUMN} <= %s")
            params.append(end_time)

        query = f"""
            SELECT
                {self.FEATURE_STORE_TIME_COLUMN} AS feature_time,
                {self.FEATURE_STORE_NAME_COLUMN} AS feature_name,
                {self.FEATURE_STORE_VALUE_COLUMN} AS feature_value
            FROM {self.FEATURE_STORE_TABLE}
        """

        if conditions:
            query += " WHERE " + " AND ".join(conditions)
        query += " ORDER BY feature_time ASC"

        feature_records = db_manager.read_data(query, tuple(params) if params else None)

        if feature_records.empty:
            raise ValueError(
                f"No feature data returned from table '{self.FEATURE_STORE_TABLE}'. "
                "Ensure the mock feature store is populated before training."
            )

        feature_records['feature_time'] = pd.to_datetime(feature_records['feature_time'], utc=True)
        merged = self._merge_feature_snapshots(feature_records, frequency=frequency)

        missing = [col for col in self.feature_names if col not in merged.columns]
        if missing:
            self.logger.warning(
                "Missing features %s in database payload; columns will be created as NaN for downstream compatibility.",
                missing
            )
            for col in missing:
                merged[col] = np.nan

        ordered = merged.set_index('timestamp')
        ordered = ordered[self.feature_names]
        ordered = ordered.reset_index()
        return ordered

    def _merge_feature_snapshots(self, feature_records: pd.DataFrame, frequency: str = RESAMPLE_FREQUENCY) -> pd.DataFrame:
        """Pivot, resample, and linearly interpolate feature snapshots to a uniform frequency."""
        if feature_records.empty:
            raise ValueError("feature_records is empty; cannot merge feature snapshots.")

        pivot = (feature_records
                 .pivot_table(index='feature_time', columns='feature_name', values='feature_value', aggfunc='last'))

        pivot = pivot.sort_index()
        pivot = pivot.apply(pd.to_numeric, errors='coerce')

        resampled = pivot.resample(frequency).mean()
        resampled = resampled.interpolate(method='time', limit_direction='both')
        resampled = resampled.ffill().bfill()

        resampled.index.name = 'timestamp'
        merged = resampled.reset_index()
        return merged
    
    def _preprocess_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Preprocess training data."""
        processed_data = data.copy()
        
        # Handle missing values
        if self.config['data_processing']['missing_value_method'] == 'forward_fill':
            processed_data = processed_data.fillna(method='ffill').fillna(method='bfill')
        
        # Remove outliers
        outlier_threshold = self.config['data_processing']['outlier_threshold']
        for col in self.feature_names:
            if col in processed_data.columns:
                z_scores = np.abs((processed_data[col] - processed_data[col].mean()) / processed_data[col].std())
                processed_data = processed_data[z_scores < outlier_threshold]
        
        # Feature scaling
        if self.config['data_processing']['scaling_method'] == 'standard' and SKLEARN_AVAILABLE:
            feature_cols = [col for col in self.feature_names if col in processed_data.columns]
            self.scaler = StandardScaler()
            processed_data[feature_cols] = self.scaler.fit_transform(processed_data[feature_cols])
        
        return processed_data
    
    def _split_data(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Split data into training and validation sets."""
        val_ratio = self.config['training_data']['validation_ratio']
        
        if SKLEARN_AVAILABLE:
            train_data, val_data = train_test_split(data, test_size=val_ratio, shuffle=False)
        else:
            split_idx = int(len(data) * (1 - val_ratio))
            train_data = data.iloc[:split_idx]
            val_data = data.iloc[split_idx:]
        
        return train_data, val_data
    
    def _create_fhmv_config(self) -> Dict:
        """Create configuration dictionary for FHMVCoreEngine."""
        config = {
            'num_fhmv_regimes': self.config['model_architecture']['num_fhmv_regimes'],
            'num_persistence_chains': self.config['model_architecture']['num_persistence_chains'],
            'num_jump_states': self.config['model_architecture']['num_jump_states'],
            'num_leverage_states': self.config['model_architecture']['num_leverage_states'],
            'num_stmm_mix_components': self.config['model_architecture']['num_stmm_mix_components'],
            'num_features': self.config['model_architecture']['num_features'],
            
            'em_max_iterations': self.config['em_algorithm']['em_max_iterations'],
            'em_tolerance': self.config['em_algorithm']['em_tolerance'],
            'dof_min': self.config['student_t_params']['dof_bounds']['min'],
            'dof_max': self.config['student_t_params']['dof_bounds']['max'],
            
            'combined_to_final_regime_mapping': self.config['regime_mapping']['combined_to_final'],
            
            # FHMV parameter bounds
            'c1_bounds': [1.001, 3.0],
            'theta_c_bounds': [0.1, 0.99],
            'm1_bounds': [1.001, 5.0],
            'theta_m_bounds': [0.1, 0.99],
            'l1_bounds': [1.001, 3.0],
            'theta_l_bounds': [0.1, 0.99],
            'sigma_sq_bounds': [1e-4, 10.0]
        }
        
        return config
    
    def _evaluate_model(self, model: FHMVCoreEngine, data: pd.DataFrame) -> float:
        """Evaluate model performance."""
        try:
            # Get state probabilities (this triggers forward pass)
            probs = model.get_state_probabilities(data[self.feature_names])
            
            # Calculate likelihood approximation
            log_probs = np.log(np.maximum(probs, 1e-10))
            likelihood = np.mean(np.max(log_probs, axis=1))
            
            return likelihood
            
        except Exception as e:
            print(f"Warning: Model evaluation failed: {e}")
            return -np.inf
    
    def _evaluate_training_results(self, model: FHMVCoreEngine, 
                                  train_data: pd.DataFrame, 
                                  val_data: Optional[pd.DataFrame]) -> Dict[str, Any]:
        """Comprehensive evaluation of training results."""
        results = {}
        
        # Basic metrics
        results['train_likelihood'] = self._evaluate_model(model, train_data)
        results['num_train_samples'] = len(train_data)
        
        if val_data is not None:
            results['val_likelihood'] = self._evaluate_model(model, val_data)
            results['num_val_samples'] = len(val_data)
        
        # Get predictions
        try:
            train_predictions = model.get_most_likely_state_sequence(train_data[self.feature_names])
            train_probs = model.get_state_probabilities(train_data[self.feature_names])
            
            results['train_predictions'] = train_predictions
            results['train_probabilities'] = train_probs
            results['regime_distribution'] = np.bincount(train_predictions, minlength=6)
            
            # Confidence metrics
            max_probs = np.max(train_probs, axis=1)
            results['prediction_confidence'] = {
                'mean': np.mean(max_probs),
                'std': np.std(max_probs),
                'min': np.min(max_probs),
                'max': np.max(max_probs)
            }
            
        except Exception as e:
            print(f"Warning: Prediction evaluation failed: {e}")
            results['prediction_error'] = str(e)
        
        return results
    
    def _assess_training_quality(self, results: Dict[str, Any]) -> Dict[str, Any]:
        """Assess training quality based on performance metrics."""
        targets = self.config['performance_targets']
        
        score = 0
        max_score = 100
        
        # Log-likelihood assessment (40 points)
        train_ll = results.get('train_likelihood', -np.inf)
        if train_ll > targets['min_log_likelihood']:
            ll_score = min(40, 40 * (train_ll - targets['min_log_likelihood']) / 2.0)
        else:
            ll_score = 0
        score += ll_score
        
        # Confidence assessment (30 points)
        if 'prediction_confidence' in results:
            conf = results['prediction_confidence']['mean']
            if conf > targets['target_confidence']:
                conf_score = 30
            else:
                conf_score = 30 * (conf / targets['target_confidence'])
            score += conf_score
        
        # Regime distribution assessment (20 points)
        if 'regime_distribution' in results:
            regime_dist = results['regime_distribution'] / np.sum(results['regime_distribution'])
            # Penalize if any regime has < 5% or > 40% of samples
            dist_score = 20
            for prob in regime_dist:
                if prob < 0.05 or prob > 0.40:
                    dist_score -= 5
            dist_score = max(0, dist_score)
            score += dist_score
        
        # Convergence assessment (10 points)
        # This would need to be based on training attempts info
        score += 10  # Default for now
        
        # Determine grade
        if score >= 90:
            grade = "Excellent"
        elif score >= 75:
            grade = "Good" 
        elif score >= 60:
            grade = "Acceptable"
        else:
            grade = "Poor"
        
        return {
            'score': score,
            'max_score': max_score,
            'grade': grade,
            'log_likelihood_score': ll_score,
            'confidence_score': conf_score if 'prediction_confidence' in results else 0,
            'distribution_score': dist_score if 'regime_distribution' in results else 0
        }
    
    def _create_training_visualizations(self, results: Dict[str, Any], data: pd.DataFrame):
        """Create comprehensive training visualizations using advanced system."""
        if self.visualization_integrator is not None:
            try:
                # Use advanced visualization system
                self.visualization_integrator.visualize_training()
                print("📊 Advanced training visualizations created successfully")
            except Exception as e:
                print(f"⚠️ Advanced visualization failed, falling back to basic: {e}")
                self._create_basic_training_visualizations(results, data)
        else:
            # Fallback to basic visualization
            self._create_basic_training_visualizations(results, data)
    
    def _create_basic_training_visualizations(self, results: Dict[str, Any], data: pd.DataFrame):
        """Create basic training visualizations (fallback)."""
        if not MATPLOTLIB_AVAILABLE:
            print("⚠️ Matplotlib not available - skipping visualizations")
            return
            
        try:
            plt.style.use('default')
            fig, axes = plt.subplots(2, 3, figsize=(18, 12))
            fig.suptitle('FHMV Training Results (Basic)', fontsize=16, fontweight='bold')
            
            # Plot 1: Regime predictions over time
            if 'train_predictions' in results:
                axes[0, 0].plot(results['train_predictions'], alpha=0.7)
                axes[0, 0].set_title('Predicted Regimes Over Time')
                axes[0, 0].set_xlabel('Time Step')
                axes[0, 0].set_ylabel('Regime')
                axes[0, 0].grid(True, alpha=0.3)
            
            # Plot 2: Regime distribution
            if 'regime_distribution' in results:
                regime_counts = results['regime_distribution']
                axes[0, 1].bar(range(len(regime_counts)), regime_counts, 
                              color='skyblue', alpha=0.7)
                axes[0, 1].set_title('Regime Distribution')
                axes[0, 1].set_xlabel('Regime')
                axes[0, 1].set_ylabel('Count')
                axes[0, 1].set_xticks(range(len(self.regime_names)))
                axes[0, 1].set_xticklabels(self.regime_names)
            
            # Plot 3: Prediction confidence
            if 'train_probabilities' in results:
                max_probs = np.max(results['train_probabilities'], axis=1)
                axes[0, 2].hist(max_probs, bins=30, alpha=0.7, color='lightgreen')
                axes[0, 2].set_title('Prediction Confidence Distribution')
                axes[0, 2].set_xlabel('Max Probability')
                axes[0, 2].set_ylabel('Frequency')
                axes[0, 2].axvline(np.mean(max_probs), color='red', linestyle='--', 
                                  label=f'Mean: {np.mean(max_probs):.3f}')
                axes[0, 2].legend()
            
            # Plot 4: Feature correlations
            feature_data = data[self.feature_names].corr()
            im = axes[1, 0].imshow(feature_data, cmap='coolwarm', aspect='auto')
            axes[1, 0].set_title('Feature Correlations')
            axes[1, 0].set_xticks(range(len(self.feature_names)))
            axes[1, 0].set_yticks(range(len(self.feature_names)))
            axes[1, 0].set_xticklabels(self.feature_names, rotation=45)
            axes[1, 0].set_yticklabels(self.feature_names)
            plt.colorbar(im, ax=axes[1, 0])
            
            # Plot 5: Training attempts comparison
            if 'training_attempts' in results:
                attempts = results['training_attempts']
                likelihoods = [a['likelihood'] for a in attempts if not np.isinf(a['likelihood'])]
                if likelihoods:
                    axes[1, 1].bar(range(len(likelihoods)), likelihoods, alpha=0.7)
                    axes[1, 1].set_title('Training Attempts Comparison')
                    axes[1, 1].set_xlabel('Attempt')
                    axes[1, 1].set_ylabel('Log-Likelihood')
                    axes[1, 1].axhline(max(likelihoods), color='red', linestyle='--', 
                                      label=f'Best: {max(likelihoods):.3f}')
                    axes[1, 1].legend()
            
            # Plot 6: Quality assessment
            if 'quality_assessment' in results:
                qa = results['quality_assessment']
                categories = ['Log-Likelihood', 'Confidence', 'Distribution', 'Overall']
                scores = [qa.get('log_likelihood_score', 0), 
                         qa.get('confidence_score', 0),
                         qa.get('distribution_score', 0), 
                         qa['score']]
                
                axes[1, 2].bar(categories, scores, alpha=0.7, color='orange')
                axes[1, 2].set_title(f'Quality Assessment: {qa["grade"]}')
                axes[1, 2].set_ylabel('Score')
                axes[1, 2].tick_params(axis='x', rotation=45)
            
            plt.tight_layout()
            
            # Save figure
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"fhmv_training_results_basic_{timestamp}.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            plt.show()
            
            print(f"📊 Basic training visualizations saved as: {filename}")
            
        except Exception as e:
            print(f"Warning: Basic visualization failed: {e}")
    
    def predict(self, new_data: pd.DataFrame, 
               return_probabilities: bool = True) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Make predictions on new data."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call train_model() first.")
        
        # Preprocess new data
        processed_data = self._preprocess_new_data(new_data)
        
        # Get predictions
        predictions = self.model.get_most_likely_state_sequence(processed_data[self.feature_names])
        
        if return_probabilities:
            probabilities = self.model.get_state_probabilities(processed_data[self.feature_names])
            return predictions, probabilities
        else:
            return predictions
    
    def _preprocess_new_data(self, data: pd.DataFrame) -> pd.DataFrame:
        """Preprocess new data for prediction."""
        processed_data = data.copy()
        
        # Apply same preprocessing as training data
        if self.scaler is not None:
            feature_cols = [col for col in self.feature_names if col in processed_data.columns]
            processed_data[feature_cols] = self.scaler.transform(processed_data[feature_cols])
        
        return processed_data
    
    def evaluate_model(self, test_data: pd.DataFrame, 
                      metrics: List[str] = ['accuracy', 'log_likelihood']) -> Dict[str, float]:
        """Evaluate model on test data."""
        if self.model is None:
            raise RuntimeError("Model not trained. Call train_model() first.")
        
        results = {}
        
        # Get predictions
        predictions, probabilities = self.predict(test_data, return_probabilities=True)
        
        # Calculate metrics
        if 'log_likelihood' in metrics:
            results['log_likelihood'] = self._evaluate_model(self.model, test_data)
        
        if 'accuracy' in metrics and 'regime' in test_data.columns:
            true_regimes = test_data['regime'].values
            accuracy = np.mean(predictions == true_regimes)
            results['accuracy'] = accuracy
        
        if 'confidence' in metrics:
            max_probs = np.max(probabilities, axis=1)
            results['mean_confidence'] = np.mean(max_probs)
            results['confidence_std'] = np.std(max_probs)
        
        return results
    
    def save_model(self, path: str, include_config: bool = True):
        """Save trained model and configuration."""
        if self.model is None:
            raise RuntimeError("No trained model to save.")
        
        # Create directory if needed
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        # Prepare save data
        save_data = {
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'regime_names': self.regime_names,
            'training_history': self.training_history,
            'best_log_likelihood': self.best_log_likelihood
        }
        
        if include_config:
            save_data['config'] = self.config
        
        # Save
        with open(path, 'wb') as f:
            pickle.dump(save_data, f)
        
        print(f"✅ Model saved to: {path}")
    
    def load_model(self, path: str):
        """Load saved model and configuration."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        
        with open(path, 'rb') as f:
            save_data = pickle.load(f)
        
        # Restore data
        self.model = save_data['model']
        self.scaler = save_data.get('scaler')
        self.feature_names = save_data.get('feature_names', self.feature_names)
        self.regime_names = save_data.get('regime_names', self.regime_names)
        self.training_history = save_data.get('training_history', [])
        self.best_log_likelihood = save_data.get('best_log_likelihood', -np.inf)
        
        if 'config' in save_data:
            self.config = save_data['config']
        
        print(f"✅ Model loaded from: {path}")
    
    def get_training_summary(self) -> Dict[str, Any]:
        """Get summary of training history and model performance."""
        if not self.training_history:
            return {"message": "No training history available"}
        
        latest_training = self.training_history[-1]
        
        summary = {
            'num_training_sessions': len(self.training_history),
            'latest_training_time': latest_training['timestamp'],
            'best_log_likelihood': self.best_log_likelihood,
            'model_architecture': self.config['model_architecture'],
            'latest_results': latest_training['results']
        }
        
        return summary

    # ==================== ADVANCED VISUALIZATION METHODS ====================
    
    def create_training_visualizations(self, save_dir: str = 'visualizations'):
        """
        Create comprehensive training visualizations using advanced system.
        
        Args:
            save_dir: Directory to save visualization files
        """
        if self.visualization_integrator is not None:
            try:
                self.visualization_integrator.visualize_training(save_dir)
                print(f"📊 Advanced training visualizations saved to: {save_dir}")
            except Exception as e:
                print(f"⚠️ Failed to create training visualizations: {e}")
        else:
            print("⚠️ Advanced visualization system not available")
    
    def create_prediction_visualizations(self, test_data: pd.DataFrame, 
                                       save_dir: str = 'visualizations'):
        """
        Create comprehensive prediction analysis visualizations.
        
        Args:
            test_data: Test data for prediction analysis
            save_dir: Directory to save visualization files
        """
        if self.visualization_integrator is not None:
            try:
                self.visualization_integrator.visualize_predictions(test_data, save_dir)
                print(f"🔮 Prediction visualizations saved to: {save_dir}")
            except Exception as e:
                print(f"⚠️ Failed to create prediction visualizations: {e}")
        else:
            print("⚠️ Advanced visualization system not available")
    
    def generate_html_report(self, test_data: Optional[pd.DataFrame] = None,
                           output_path: str = 'fhmv_report.html'):
        """
        Generate comprehensive HTML report with all visualizations.
        
        Args:
            test_data: Optional test data for prediction analysis
            output_path: Path for the output HTML report
        """
        if self.visualization_integrator is not None:
            try:
                self.visualization_integrator.generate_full_report(test_data, output_path)
                print(f"📄 HTML report generated: {output_path}")
            except Exception as e:
                print(f"⚠️ Failed to generate HTML report: {e}")
        else:
            print("⚠️ Advanced visualization system not available")
    
    def create_factor_decomposition_plot(self, save_path: Optional[str] = None):
        """
        Create FHMV factor decomposition visualization.
        
        Args:
            save_path: Optional path to save the plot
        """
        if self.visualization_integrator is not None and self.model is not None:
            try:
                if hasattr(self.model, 'fhmv_params_'):
                    fig = self.visualization_integrator.specialized_viz.plot_factor_decomposition(
                        self.model.fhmv_params_, save_path
                    )
                    plt.show()
                    print("🔬 Factor decomposition plot created")
                else:
                    print("⚠️ Model doesn't have FHMV parameters available")
            except Exception as e:
                print(f"⚠️ Failed to create factor decomposition plot: {e}")
        else:
            print("⚠️ Advanced visualization system or trained model not available")
    
    def create_3d_trajectory_plot(self, test_data: pd.DataFrame, 
                                feature_indices: List[int] = [0, 1, 2],
                                save_path: str = '3d_trajectory.html'):
        """
        Create 3D regime trajectory visualization.
        
        Args:
            test_data: Test data for trajectory analysis
            feature_indices: Indices of features to use for 3D plot
            save_path: Path to save the HTML plot
        """
        if self.visualization_integrator is not None:
            try:
                predictions, _ = self.predict(test_data)
                fig = self.visualization_integrator.specialized_viz.create_3d_regime_trajectory(
                    predictions, test_data[self.feature_names], feature_indices
                )
                fig.write_html(save_path)
                print(f"🌐 3D trajectory plot saved: {save_path}")
            except Exception as e:
                print(f"⚠️ Failed to create 3D trajectory plot: {e}")
        else:
            print("⚠️ Advanced visualization system not available")
    
    def enable_real_time_monitoring(self, update_interval: int = 1):
        """
        Enable real-time training monitoring for future training sessions.
        
        Args:
            update_interval: Update interval for monitoring plots
            
        Returns:
            TrainingMonitor instance or None if not available
        """
        if self.visualization_integrator is not None:
            try:
                from .fhmv_visualization import FHMVVisualizationSystem
                monitor = FHMVVisualizationSystem.TrainingMonitor(update_interval)
                print(f"📈 Real-time monitoring enabled (update every {update_interval} iteration(s))")
                return monitor
            except Exception as e:
                print(f"⚠️ Failed to enable real-time monitoring: {e}")
                return None
        else:
            print("⚠️ Advanced visualization system not available")
            return None
    
    def simulate_training_with_monitoring(self, data: pd.DataFrame, 
                                        iterations: int = 20,
                                        update_interval: int = 2):
        """
        Simulate training process with real-time monitoring (for demonstration).
        
        Args:
            data: Training data
            iterations: Number of iterations to simulate
            update_interval: How often to update monitoring plots
        """
        if self.visualization_integrator is None:
            print("⚠️ Advanced visualization system not available")
            return
        
        try:
            from .fhmv_visualization import FHMVVisualizationSystem
            import time
            
            monitor = FHMVVisualizationSystem.TrainingMonitor(update_interval)
            
            print(f"🎯 Simulating training with real-time monitoring ({iterations} iterations)")
            
            # Simulate training iterations
            base_likelihood = -1000
            for i in range(iterations):
                # Simulate iteration time and log-likelihood improvement
                iteration_time = np.random.uniform(0.5, 2.0)
                log_likelihood = base_likelihood + np.random.exponential(10) * i + np.random.normal(0, 5)
                
                # Simulate parameter changes
                parameters = {
                    'c1_persistence': np.random.uniform(1.1, 2.0),
                    'm1_jump': np.random.uniform(1.1, 3.0),
                    'sigma_sq_overall': np.random.uniform(0.01, 1.0)
                }
                
                # Update monitor
                monitor.update(i, log_likelihood, iteration_time, parameters)
                
                # Simulate processing time
                time.sleep(0.1)
                
                if (i + 1) % 5 == 0:
                    print(f"   Iteration {i+1}: LL={log_likelihood:.2f}, Time={iteration_time:.2f}s")
            
            print("✅ Training simulation completed")
            
        except Exception as e:
            print(f"⚠️ Failed to simulate training with monitoring: {e}")


# Utility functions for backward compatibility and convenience
def create_trainer(config_path: Optional[str] = None, mode: str = 'production') -> FHMVUnifiedTrainer:
    """Convenience function to create a trainer instance."""
    return FHMVUnifiedTrainer(config_path=config_path, mode=mode)

def quick_train(n_samples: int = 1000, visualize: bool = True) -> FHMVUnifiedTrainer:
    """Quick training function for testing and demos."""
    trainer = create_trainer()
    data = trainer.generate_synthetic_data(n_samples)
    results = trainer.train_model(data, visualize=visualize)
    print(f"Quick training completed with quality: {results['quality_assessment']['grade']}")
    return trainer


if __name__ == "__main__":
    # Demo usage
    print("🚀 FHMV Unified Trainer Demo")
    trainer = quick_train(n_samples=800, visualize=True)
    
    # Generate test data and evaluate
    test_data = trainer.generate_synthetic_data(200)
    metrics = trainer.evaluate_model(test_data, metrics=['log_likelihood', 'confidence'])
    print(f"📊 Test Results: {metrics}")
