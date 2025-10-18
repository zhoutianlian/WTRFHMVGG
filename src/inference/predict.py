"""
Prediction service for the BTC quantitative trading system.
Loads trained HMM model and generates market state predictions from live features.
"""

import configparser
import logging
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple
from pathlib import Path
from sqlalchemy import text

from ..database.schema import get_engine, get_session
from ..modeling.train import HMMTrainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PredictionService:
    """Handles model inference and prediction generation"""
    
    def __init__(self):
        self.config = self._load_config()
        self.engine = get_engine()
        self.session = get_session()
        self.trainer = HMMTrainer()
        self.model = None
        self.scaler = None
        self.metadata = None
        self.feature_names = None
        
    def _load_config(self):
        """Load configuration from config.ini"""
        config = configparser.ConfigParser()
        config_path = Path(__file__).parent.parent.parent / 'config' / 'config.ini'
        config.read(config_path)
        return config
    
    def load_production_model(self) -> bool:
        """
        Load the current production model
        
        Returns:
            True if model loaded successfully, False otherwise
        """
        try:
            self.model, self.scaler, self.metadata = self.trainer.load_model('prod_latest')
            
            # Extract feature names used during training from metadata
            self.feature_names = self.metadata.get('feature_names', [
                'rsi_14', 'rsi_30', 'sma_20', 'sma_50', 
                'volatility_7d', 'volatility_30d', 'volatility_ratio',
                'volume_ratio', 'price_change_24h', 'momentum_12h'
            ])
            
            logger.info(f"Loaded production model version: {self.metadata.get('version', 'unknown')}")
            logger.info(f"Model components: {self.model.n_components}")
            logger.info(f"Features used: {self.feature_names}")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to load production model: {e}")
            return False
    
    def get_latest_features(self, feature_names: List[str], 
                          lookback_hours: int = 24) -> Optional[pd.DataFrame]:
        """
        Get the latest feature values from the database
        
        Args:
            feature_names: List of feature names to fetch
            lookback_hours: How many hours back to look for data
            
        Returns:
            DataFrame with latest feature values or None if insufficient data
        """
        try:
            cutoff_time = datetime.now() - timedelta(hours=lookback_hours)
            
            # Build query for multiple features
            placeholders = ','.join([f':feature_{i}' for i in range(len(feature_names))])
            
            query = f"""
                SELECT timestamp, feature_name, value 
                FROM features
                WHERE feature_name IN ({placeholders})
                AND timestamp >= :cutoff_time
                ORDER BY timestamp DESC
                LIMIT :limit
            """
            
            params = {f'feature_{i}': name for i, name in enumerate(feature_names)}
            params['cutoff_time'] = cutoff_time
            params['limit'] = len(feature_names) * 100  # Get enough data points
            
            df = pd.read_sql(query, self.engine, params=params)
            
            if df.empty:
                logger.warning(f"No recent feature data found (looking back {lookback_hours} hours)")
                return None
            
            # Pivot to get features as columns
            df_pivot = df.pivot(index='timestamp', columns='feature_name', values='value')
            df_pivot.index = pd.to_datetime(df_pivot.index)
            
            # Sort by timestamp and get the most recent complete row
            df_pivot = df_pivot.sort_index(ascending=False)
            
            # Check if we have all required features
            missing_features = set(feature_names) - set(df_pivot.columns)
            if missing_features:
                logger.warning(f"Missing features: {missing_features}")
            
            # Get the most recent row with all features available
            complete_rows = df_pivot.dropna()
            if complete_rows.empty:
                logger.warning("No complete feature rows found")
                return None
            
            # Return the most recent complete row
            latest_features = complete_rows.iloc[0:1]  # Keep as DataFrame
            
            logger.info(f"Retrieved latest features at {latest_features.index[0]}")
            return latest_features
            
        except Exception as e:
            logger.error(f"Failed to get latest features: {e}")
            return None
    
    def make_prediction(self, features_df: pd.DataFrame) -> Optional[Dict]:
        """
        Make a prediction using the loaded model
        
        Args:
            features_df: DataFrame with feature values
            
        Returns:
            Dictionary with prediction results or None if failed
        """
        try:
            if self.model is None or self.scaler is None:
                logger.error("Model not loaded. Call load_production_model() first.")
                return None
            
            if features_df.empty:
                logger.error("Empty features provided for prediction")
                return None
            
            # Ensure features are in the same order as training
            feature_values = features_df[self.feature_names].values
            
            # Scale features using the same scaler from training
            scaled_features = self.scaler.transform(feature_values)
            
            # Make prediction
            predicted_state = self.model.predict(scaled_features)[0]
            
            # Get state probabilities
            state_probs = self.model.predict_proba(scaled_features)[0]
            
            # Calculate confidence as the maximum probability
            confidence = float(np.max(state_probs))
            
            # Map state numbers to meaningful names
            state_names = {
                0: 'bearish',
                1: 'consolidation', 
                2: 'bullish'
            }
            
            # Add more states if model has more components
            for i in range(3, self.model.n_components):
                state_names[i] = f'state_{i}'
            
            prediction_result = {
                'timestamp': features_df.index[0],
                'predicted_state': int(predicted_state),
                'state_name': state_names.get(predicted_state, f'state_{predicted_state}'),
                'confidence': confidence,
                'state_probabilities': {
                    state_names.get(i, f'state_{i}'): float(prob) 
                    for i, prob in enumerate(state_probs)
                },
                'model_version': self.metadata.get('version', 'unknown'),
                'features_used': {
                    name: float(features_df[name].iloc[0]) 
                    for name in self.feature_names
                }
            }
            
            logger.info(f"Prediction: {state_names.get(predicted_state)} (confidence: {confidence:.3f})")
            
            return prediction_result
            
        except Exception as e:
            logger.error(f"Failed to make prediction: {e}")
            return None
    
    def store_prediction(self, prediction: Dict):
        """
        Store prediction results in the database
        
        Args:
            prediction: Dictionary with prediction results
        """
        try:
            with self.engine.connect() as conn:
                conn.execute(text("""
                    INSERT INTO model_predictions 
                    (timestamp, model_version, prediction_state, state_probabilities, 
                     confidence, features_used)
                    VALUES (:timestamp, :model_version, :prediction_state, 
                            :state_probabilities, :confidence, :features_used)
                    ON CONFLICT (timestamp, model_version) 
                    DO UPDATE SET
                        prediction_state = EXCLUDED.prediction_state,
                        state_probabilities = EXCLUDED.state_probabilities,
                        confidence = EXCLUDED.confidence,
                        features_used = EXCLUDED.features_used
                """), {
                    'timestamp': prediction['timestamp'],
                    'model_version': prediction['model_version'],
                    'prediction_state': prediction['predicted_state'],
                    'state_probabilities': json.dumps(prediction['state_probabilities']),
                    'confidence': prediction['confidence'],
                    'features_used': json.dumps(prediction['features_used'])
                })
                
                conn.commit()
                logger.info(f"Stored prediction for {prediction['timestamp']}")
                
        except Exception as e:
            logger.error(f"Failed to store prediction: {e}")
            raise
    
    def get_recent_predictions(self, hours: int = 24, limit: int = 100) -> pd.DataFrame:
        """
        Get recent predictions from the database
        
        Args:
            hours: Number of hours to look back
            limit: Maximum number of predictions to return
            
        Returns:
            DataFrame with recent predictions
        """
        try:
            cutoff_time = datetime.now() - timedelta(hours=hours)
            
            query = """
                SELECT timestamp, model_version, prediction_state, 
                       state_probabilities, confidence, features_used
                FROM model_predictions
                WHERE timestamp >= :cutoff_time
                ORDER BY timestamp DESC
                LIMIT :limit
            """
            
            df = pd.read_sql(query, self.engine, params={
                'cutoff_time': cutoff_time,
                'limit': limit
            })
            
            if not df.empty:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df.set_index('timestamp', inplace=True)
                
                # Parse JSON columns
                df['state_probabilities'] = df['state_probabilities'].apply(json.loads)
                df['features_used'] = df['features_used'].apply(json.loads)
            
            return df
            
        except Exception as e:
            logger.error(f"Failed to get recent predictions: {e}")
            return pd.DataFrame()
    
    def run_prediction_cycle(self) -> bool:
        """
        Run a complete prediction cycle: load features, predict, store results
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Ensure model is loaded
            if self.model is None:
                if not self.load_production_model():
                    return False
            
            # Get latest features
            latest_features = self.get_latest_features(self.feature_names)
            if latest_features is None:
                logger.warning("No recent features available for prediction")
                return False
            
            # Make prediction
            prediction = self.make_prediction(latest_features)
            if prediction is None:
                logger.error("Failed to generate prediction")
                return False
            
            # Store prediction
            self.store_prediction(prediction)
            
            logger.info("Prediction cycle completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"Prediction cycle failed: {e}")
            return False
    
    def get_prediction_accuracy(self, days: int = 7) -> Dict:
        """
        Calculate prediction accuracy metrics for recent predictions
        
        Args:
            days: Number of days to analyze
            
        Returns:
            Dictionary with accuracy metrics
        """
        try:
            cutoff_time = datetime.now() - timedelta(days=days)
            
            # Get predictions and actual price movements
            query = """
                SELECT 
                    p.timestamp,
                    p.prediction_state,
                    p.confidence,
                    f.value as price
                FROM model_predictions p
                JOIN features f ON f.timestamp = p.timestamp
                WHERE p.timestamp >= :cutoff_time
                AND f.feature_name = 'price_usd'
                ORDER BY p.timestamp ASC
            """
            
            df = pd.read_sql(query, self.engine, params={'cutoff_time': cutoff_time})
            
            if df.empty or len(df) < 2:
                return {'error': 'Insufficient data for accuracy calculation'}
            
            # Calculate actual price direction (simplified)
            df['actual_direction'] = np.where(df['price'].pct_change() > 0, 1, 0)
            
            # Map predictions to direction (simplified mapping)
            df['predicted_direction'] = np.where(df['prediction_state'] >= 1, 1, 0)
            
            # Calculate accuracy
            correct_predictions = (df['actual_direction'] == df['predicted_direction']).sum()
            total_predictions = len(df) - 1  # Exclude first row (no previous price)
            
            accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0
            
            # Calculate confidence-weighted accuracy
            weights = df['confidence'].iloc[1:]  # Exclude first row
            weighted_accuracy = (
                (df['actual_direction'].iloc[1:] == df['predicted_direction'].iloc[1:]) * weights
            ).sum() / weights.sum() if weights.sum() > 0 else 0
            
            return {
                'accuracy': float(accuracy),
                'weighted_accuracy': float(weighted_accuracy),
                'total_predictions': int(total_predictions),
                'correct_predictions': int(correct_predictions),
                'period_days': days
            }
            
        except Exception as e:
            logger.error(f"Failed to calculate prediction accuracy: {e}")
            return {'error': str(e)}

if __name__ == "__main__":
    predictor = PredictionService()
    success = predictor.run_prediction_cycle()
    if success:
        print("Prediction cycle completed successfully")
    else:
        print("Prediction cycle failed")