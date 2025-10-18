"""
Model training and hyperparameter optimization for the HMM-based trading system.
Uses Optuna for hyperparameter tuning and implements model versioning.
"""

import configparser
import logging
import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

import optuna
import joblib
import pandas as pd
import numpy as np
from hmmlearn import hmm
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sqlalchemy import text

from ..database.schema import get_engine, get_session

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class HMMTrainer:
    """Manages HMM model training and hyperparameter optimization"""
    
    def __init__(self):
        self.config = self._load_config()
        self.engine = get_engine()
        self.session = get_session()
        self.model_dir = Path(self.config['paths']['MODEL_DIR'])
        
    def _load_config(self):
        """Load configuration from config.ini"""
        config = configparser.ConfigParser()
        config_path = Path(__file__).parent.parent.parent / 'config' / 'config.ini'
        config.read(config_path)
        return config
    
    def get_git_commit_hash(self) -> str:
        """Get the current git commit hash for reproducibility"""
        try:
            result = subprocess.run(
                ['git', 'rev-parse', 'HEAD'], 
                capture_output=True, 
                text=True,
                cwd=Path(__file__).parent.parent.parent
            )
            return result.stdout.strip() if result.returncode == 0 else 'unknown'
        except Exception:
            return 'unknown'
    
    def load_features_from_db(self, 
                            feature_names: List[str], 
                            start_date: Optional[datetime] = None,
                            end_date: Optional[datetime] = None,
                            limit: Optional[int] = None) -> pd.DataFrame:
        """
        Load feature data from the database for training
        
        Args:
            feature_names: List of feature names to load
            start_date: Start date for data
            end_date: End date for data
            limit: Maximum number of data points
            
        Returns:
            DataFrame with features as columns and timestamps as index
        """
        try:
            # Build query for multiple features
            placeholders = ','.join([f':feature_{i}' for i in range(len(feature_names))])
            query = f"""
                SELECT timestamp, feature_name, value 
                FROM features
                WHERE feature_name IN ({placeholders})
            """
            
            params = {f'feature_{i}': name for i, name in enumerate(feature_names)}
            
            if start_date:
                query += " AND timestamp >= :start_date"
                params['start_date'] = start_date
                
            if end_date:
                query += " AND timestamp <= :end_date"
                params['end_date'] = end_date
                
            query += " ORDER BY timestamp ASC"
            
            if limit:
                query += f" LIMIT {limit}"
            
            df = pd.read_sql(query, self.engine, params=params)
            
            if df.empty:
                logger.warning("No feature data loaded from database")
                return pd.DataFrame()
            
            # Pivot to get features as columns
            df_pivot = df.pivot(index='timestamp', columns='feature_name', values='value')
            df_pivot.index = pd.to_datetime(df_pivot.index)
            
            # Ensure all requested features are present
            missing_features = set(feature_names) - set(df_pivot.columns)
            if missing_features:
                logger.warning(f"Missing features from database: {missing_features}")
            
            # Forward fill missing values and drop rows with any NaN
            df_pivot = df_pivot.fillna(method='ffill').dropna()
            
            logger.info(f"Loaded {len(df_pivot)} data points with {len(df_pivot.columns)} features")
            return df_pivot
            
        except Exception as e:
            logger.error(f"Failed to load features from database: {e}")
            return pd.DataFrame()
    
    def prepare_training_data(self, features_df: pd.DataFrame) -> Tuple[np.ndarray, StandardScaler]:
        """
        Prepare and scale training data
        
        Args:
            features_df: DataFrame with feature data
            
        Returns:
            Tuple of (scaled_data, scaler)
        """
        if features_df.empty:
            raise ValueError("Empty features dataframe provided")
        
        # Remove any infinite or extremely large values
        features_df = features_df.replace([np.inf, -np.inf], np.nan)
        features_df = features_df.fillna(method='ffill').dropna()
        
        if features_df.empty:
            raise ValueError("No valid data after cleaning")
        
        # Scale the features
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(features_df.values)
        
        logger.info(f"Prepared training data with shape: {scaled_data.shape}")
        return scaled_data, scaler
    
    def evaluate_hmm_model(self, model: hmm.GaussianHMM, data: np.ndarray) -> Dict[str, float]:
        """
        Evaluate HMM model performance
        
        Args:
            model: Trained HMM model
            data: Test data
            
        Returns:
            Dictionary with evaluation metrics
        """
        try:
            # Calculate log-likelihood
            log_likelihood = model.score(data)
            
            # Calculate AIC and BIC
            n_params = (
                model.n_components * (model.n_components - 1) +  # Transition matrix
                model.n_components * data.shape[1] +  # Means
                model.n_components * data.shape[1]    # Covariances (diagonal)
            )
            
            aic = -2 * log_likelihood + 2 * n_params
            bic = -2 * log_likelihood + n_params * np.log(len(data))
            
            # Calculate state persistence (how often model stays in same state)
            states = model.predict(data)
            state_changes = np.sum(np.diff(states) != 0)
            persistence = 1 - (state_changes / len(states))
            
            metrics = {
                'log_likelihood': log_likelihood,
                'aic': aic,
                'bic': bic,
                'persistence': persistence,
                'n_params': n_params
            }
            
            logger.info(f"Model metrics: {metrics}")
            return metrics
            
        except Exception as e:
            logger.error(f"Failed to evaluate model: {e}")
            return {'log_likelihood': -np.inf, 'aic': np.inf, 'bic': np.inf, 'persistence': 0.0}
    
    def objective(self, trial: optuna.Trial, train_data: np.ndarray, val_data: np.ndarray) -> float:
        """
        Optuna objective function for HMM hyperparameter tuning
        
        Args:
            trial: Optuna trial object
            train_data: Training data
            val_data: Validation data
            
        Returns:
            Objective value (negative log-likelihood to minimize)
        """
        try:
            # Suggest hyperparameters
            n_components = trial.suggest_int('n_components', 2, 6)
            covariance_type = trial.suggest_categorical('covariance_type', ['spherical', 'diag', 'tied'])
            n_iter = trial.suggest_int('n_iter', 100, 500)
            tol = trial.suggest_float('tol', 1e-4, 1e-2, log=True)
            
            # Initialize and train model
            model = hmm.GaussianHMM(
                n_components=n_components,
                covariance_type=covariance_type,
                n_iter=n_iter,
                tol=tol,
                random_state=42
            )
            
            # Fit model
            model.fit(train_data)
            
            # Evaluate on validation data
            metrics = self.evaluate_hmm_model(model, val_data)
            
            # Use BIC as primary metric (lower is better, so negate for maximization)
            objective_value = -metrics['bic']
            
            # Add penalty for models that change states too frequently
            if metrics['persistence'] < 0.5:  # If model changes state more than 50% of the time
                objective_value -= 1000  # Large penalty
            
            # Log metrics for this trial
            for key, value in metrics.items():
                trial.set_user_attr(key, value)
            
            return objective_value
            
        except Exception as e:
            logger.error(f"Trial failed: {e}")
            return -np.inf
    
    def log_experiment(self, trial_id: str, hyperparameters: Dict, 
                      start_time: datetime, end_time: datetime, 
                      evaluation_score: float, metrics: Dict, 
                      model_path: str, status: str = 'completed', 
                      error_message: Optional[str] = None):
        """Log experiment results to database"""
        try:
            git_commit = self.get_git_commit_hash()
            
            with self.engine.connect() as conn:
                conn.execute(text("""
                    INSERT INTO experiment_logs 
                    (trial_id, start_time, end_time, hyperparameters, evaluation_score,
                     metrics, git_commit, model_path, status, error_message)
                    VALUES (:trial_id, :start_time, :end_time, :hyperparameters, 
                            :evaluation_score, :metrics, :git_commit, :model_path, 
                            :status, :error_message)
                    ON CONFLICT (trial_id) DO UPDATE SET
                        end_time = EXCLUDED.end_time,
                        evaluation_score = EXCLUDED.evaluation_score,
                        metrics = EXCLUDED.metrics,
                        status = EXCLUDED.status,
                        error_message = EXCLUDED.error_message
                """), {
                    'trial_id': trial_id,
                    'start_time': start_time,
                    'end_time': end_time,
                    'hyperparameters': json.dumps(hyperparameters),
                    'evaluation_score': evaluation_score,
                    'metrics': json.dumps(metrics),
                    'git_commit': git_commit,
                    'model_path': model_path,
                    'status': status,
                    'error_message': error_message
                })
                conn.commit()
                
        except Exception as e:
            logger.error(f"Failed to log experiment: {e}")
    
    def save_model_artifacts(self, model: hmm.GaussianHMM, scaler: StandardScaler,
                           version: str, hyperparameters: Dict, 
                           evaluation_metrics: Dict) -> str:
        """
        Save model artifacts with versioning
        
        Args:
            model: Trained HMM model
            scaler: Fitted data scaler
            version: Model version string
            hyperparameters: Model hyperparameters
            evaluation_metrics: Model evaluation metrics
            
        Returns:
            Path to saved model directory
        """
        try:
            # Create versioned directory
            model_name = 'btc_hmm_model'
            version_dir = self.model_dir / model_name / version
            version_dir.mkdir(parents=True, exist_ok=True)
            
            # Save model
            model_path = version_dir / 'model.joblib'
            joblib.dump(model, model_path)
            
            # Save scaler
            scaler_path = version_dir / 'scaler.joblib'
            joblib.dump(scaler, scaler_path)
            
            # Save metadata
            metadata = {
                'version': version,
                'model_type': 'GaussianHMM',
                'hyperparameters': hyperparameters,
                'evaluation_metrics': evaluation_metrics,
                'git_commit': self.get_git_commit_hash(),
                'created_at': datetime.now().isoformat(),
                'n_features': model.n_features,
                'n_components': model.n_components,
                'covariance_type': model.covariance_type
            }
            
            metadata_path = version_dir / 'metadata.json'
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            logger.info(f"Model artifacts saved to {version_dir}")
            return str(version_dir)
            
        except Exception as e:
            logger.error(f"Failed to save model artifacts: {e}")
            raise
    
    def update_production_link(self, version: str):
        """Update the production symbolic link to point to the specified version"""
        try:
            model_name = 'btc_hmm_model'
            prod_link = self.model_dir / model_name / 'prod_latest'
            version_dir = self.model_dir / model_name / version
            
            # Remove existing link if it exists
            if prod_link.is_symlink():
                prod_link.unlink()
            
            # Create new symbolic link
            prod_link.symlink_to(version, target_is_directory=True)
            
            logger.info(f"Production link updated to version {version}")
            
        except Exception as e:
            logger.error(f"Failed to update production link: {e}")
            raise
    
    def run_training(self, 
                    feature_names: Optional[List[str]] = None,
                    n_trials: int = 100,
                    auto_deploy: bool = False) -> Dict[str, Any]:
        """
        Run the complete training pipeline
        
        Args:
            feature_names: List of features to use for training
            n_trials: Number of optimization trials
            auto_deploy: Whether to automatically deploy best model to production
            
        Returns:
            Dictionary with training results
        """
        start_time = datetime.now()
        
        try:
            # Default feature set if none provided
            if feature_names is None:
                feature_names = [
                    'rsi_14', 'rsi_30', 'sma_20', 'sma_50', 
                    'volatility_7d', 'volatility_30d', 'volatility_ratio',
                    'volume_ratio', 'price_change_24h', 'momentum_12h'
                ]
            
            logger.info(f"Starting training with features: {feature_names}")
            
            # Load training data
            features_df = self.load_features_from_db(feature_names, limit=10000)
            if features_df.empty:
                raise ValueError("No training data available")
            
            # Prepare data
            scaled_data, scaler = self.prepare_training_data(features_df)
            
            # Split data for validation (use time series split to avoid lookahead bias)
            split_point = int(len(scaled_data) * 0.8)
            train_data = scaled_data[:split_point]
            val_data = scaled_data[split_point:]
            
            logger.info(f"Training on {len(train_data)} samples, validating on {len(val_data)} samples")
            
            # Create Optuna study
            study = optuna.create_study(
                direction='maximize',
                study_name=f"hmm_optimization_{start_time.strftime('%Y%m%d_%H%M%S')}"
            )
            
            # Define objective function with fixed data
            def objective_with_data(trial):
                return self.objective(trial, train_data, val_data)
            
            # Optimize hyperparameters
            logger.info(f"Starting hyperparameter optimization with {n_trials} trials")
            study.optimize(objective_with_data, n_trials=n_trials)
            
            # Get best parameters
            best_params = study.best_params
            best_score = study.best_value
            
            logger.info(f"Best parameters found: {best_params}")
            logger.info(f"Best score: {best_score}")
            
            # Train final model with best parameters
            final_model = hmm.GaussianHMM(
                n_components=best_params['n_components'],
                covariance_type=best_params['covariance_type'],
                n_iter=best_params['n_iter'],
                tol=best_params['tol'],
                random_state=42
            )
            
            # Fit on all available data
            final_model.fit(scaled_data)
            
            # Evaluate final model
            final_metrics = self.evaluate_hmm_model(final_model, scaled_data)
            
            # Generate version string
            version = f"v{start_time.strftime('%Y%m%d_%H%M%S')}"
            
            # Save model artifacts
            model_path = self.save_model_artifacts(
                final_model, scaler, version, best_params, final_metrics
            )
            
            # Log experiment
            end_time = datetime.now()
            trial_id = f"training_{version}"
            
            self.log_experiment(
                trial_id=trial_id,
                hyperparameters=best_params,
                start_time=start_time,
                end_time=end_time,
                evaluation_score=best_score,
                metrics=final_metrics,
                model_path=model_path,
                status='completed'
            )
            
            # Update production link if requested
            if auto_deploy:
                self.update_production_link(version)
                logger.info("Model deployed to production")
            
            results = {
                'version': version,
                'model_path': model_path,
                'best_params': best_params,
                'best_score': best_score,
                'final_metrics': final_metrics,
                'training_duration': (end_time - start_time).total_seconds(),
                'n_trials': n_trials,
                'deployed': auto_deploy
            }
            
            logger.info(f"Training completed successfully. Model version: {version}")
            return results
            
        except Exception as e:
            end_time = datetime.now()
            error_message = str(e)
            
            logger.error(f"Training failed: {error_message}")
            
            # Log failed experiment
            try:
                trial_id = f"training_failed_{start_time.strftime('%Y%m%d_%H%M%S')}"
                self.log_experiment(
                    trial_id=trial_id,
                    hyperparameters={},
                    start_time=start_time,
                    end_time=end_time,
                    evaluation_score=-np.inf,
                    metrics={},
                    model_path='',
                    status='failed',
                    error_message=error_message
                )
            except:
                pass  # Don't fail if logging fails
            
            raise
    
    def load_model(self, version: str = 'prod_latest') -> Tuple[hmm.GaussianHMM, StandardScaler, Dict]:
        """
        Load a trained model and its artifacts
        
        Args:
            version: Model version to load ('prod_latest' for production model)
            
        Returns:
            Tuple of (model, scaler, metadata)
        """
        try:
            model_name = 'btc_hmm_model'
            
            if version == 'prod_latest':
                model_path = self.model_dir / model_name / 'prod_latest'
            else:
                model_path = self.model_dir / model_name / version
            
            if not model_path.exists():
                raise FileNotFoundError(f"Model version {version} not found at {model_path}")
            
            # Load model
            model = joblib.load(model_path / 'model.joblib')
            
            # Load scaler
            scaler = joblib.load(model_path / 'scaler.joblib')
            
            # Load metadata
            with open(model_path / 'metadata.json', 'r') as f:
                metadata = json.load(f)
            
            logger.info(f"Loaded model version {version}")
            return model, scaler, metadata
            
        except Exception as e:
            logger.error(f"Failed to load model {version}: {e}")
            raise

if __name__ == "__main__":
    trainer = HMMTrainer()
    results = trainer.run_training(n_trials=50, auto_deploy=True)
    print(f"Training completed: {results}")