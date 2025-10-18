"""
Signal generation service using a rules engine.
Converts model predictions and features into trading signals based on configurable rules.
"""

import configparser
import logging
import json
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any
from pathlib import Path
from sqlalchemy import text

from ..database.schema import get_engine, get_session

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class SignalGenerator:
    """Generates trading signals based on predictions and rules"""
    
    def __init__(self):
        self.config = self._load_config()
        self.engine = get_engine()
        self.session = get_session()
        self.rules = self._load_rules()
        
    def _load_config(self):
        """Load configuration from config.ini"""
        config = configparser.ConfigParser()
        config_path = Path(__file__).parent.parent.parent / 'config' / 'config.ini'
        config.read(config_path)
        return config
    
    def _load_rules(self) -> Dict:
        """Load trading rules from JSON file"""
        try:
            rules_path = Path(__file__).parent.parent.parent / 'config' / 'rules.json'
            with open(rules_path, 'r') as f:
                rules = json.load(f)
                
            logger.info(f"Loaded {len(rules.get('rules', []))} trading rules")
            return rules
            
        except Exception as e:
            logger.error(f"Failed to load rules: {e}")
            return {'rules': []}
    
    def reload_rules(self):
        """Reload rules from file (for dynamic rule updates)"""
        self.rules = self._load_rules()
        logger.info("Rules reloaded")
    
    def get_latest_prediction(self) -> Optional[Dict]:
        """
        Get the most recent prediction from the database
        
        Returns:
            Dictionary with latest prediction data or None
        """
        try:
            query = """
                SELECT timestamp, model_version, prediction_state, 
                       state_probabilities, confidence, features_used
                FROM model_predictions
                ORDER BY timestamp DESC
                LIMIT 1
            """
            
            result = self.engine.execute(text(query))
            row = result.fetchone()
            
            if not row:
                logger.warning("No predictions found in database")
                return None
            
            prediction = {
                'timestamp': row[0],
                'model_version': row[1],
                'state': row[2],
                'state_probabilities': json.loads(row[3]) if row[3] else {},
                'confidence': row[4],
                'features_used': json.loads(row[5]) if row[5] else {}
            }
            
            return prediction
            
        except Exception as e:
            logger.error(f"Failed to get latest prediction: {e}")
            return None
    
    def get_latest_features(self, feature_names: List[str]) -> Optional[Dict]:
        """
        Get the latest feature values for the specified features
        
        Args:
            feature_names: List of feature names to fetch
            
        Returns:
            Dictionary with feature values or None
        """
        try:
            if not feature_names:
                return {}
            
            placeholders = ','.join([f':feature_{i}' for i in range(len(feature_names))])
            
            query = f"""
                SELECT DISTINCT ON (feature_name) 
                    feature_name, value, timestamp
                FROM features
                WHERE feature_name IN ({placeholders})
                ORDER BY feature_name, timestamp DESC
            """
            
            params = {f'feature_{i}': name for i, name in enumerate(feature_names)}
            
            result = self.engine.execute(text(query), params)
            rows = result.fetchall()
            
            features = {row[0]: row[1] for row in rows}
            
            # Check if all requested features were found
            missing_features = set(feature_names) - set(features.keys())
            if missing_features:
                logger.warning(f"Missing features: {missing_features}")
            
            return features
            
        except Exception as e:
            logger.error(f"Failed to get latest features: {e}")
            return None
    
    def evaluate_condition(self, condition: Dict, context: Dict) -> bool:
        """
        Evaluate a single rule condition
        
        Args:
            condition: Condition dictionary from rules
            context: Context data (prediction + features)
            
        Returns:
            True if condition is met, False otherwise
        """
        try:
            path = condition.get('path', '')
            operator = condition.get('operator', 'equal')
            expected_value = condition.get('value')
            
            # Extract value from context using JSONPath-like syntax
            if path.startswith('$.prediction.'):
                key = path.replace('$.prediction.', '')
                actual_value = context.get('prediction', {}).get(key)
            elif path.startswith('$.features.'):
                key = path.replace('$.features.', '')
                actual_value = context.get('features', {}).get(key)
            else:
                logger.warning(f"Unsupported path format: {path}")
                return False
            
            if actual_value is None:
                logger.warning(f"Value not found for path: {path}")
                return False
            
            # Apply operator
            if operator == 'equal':
                return actual_value == expected_value
            elif operator == 'not_equal':
                return actual_value != expected_value
            elif operator == 'greater_than':
                return float(actual_value) > float(expected_value)
            elif operator == 'less_than':
                return float(actual_value) < float(expected_value)
            elif operator == 'greater_equal':
                return float(actual_value) >= float(expected_value)
            elif operator == 'less_equal':
                return float(actual_value) <= float(expected_value)
            elif operator == 'in':
                return actual_value in expected_value
            elif operator == 'not_in':
                return actual_value not in expected_value
            else:
                logger.warning(f"Unknown operator: {operator}")
                return False
                
        except Exception as e:
            logger.error(f"Error evaluating condition: {e}")
            return False
    
    def evaluate_conditions(self, conditions: Dict, context: Dict) -> bool:
        """
        Evaluate a group of conditions (AND/OR logic)
        
        Args:
            conditions: Conditions dictionary from rules
            context: Context data
            
        Returns:
            True if conditions are met, False otherwise
        """
        try:
            if 'all' in conditions:
                # AND logic - all conditions must be true
                return all(
                    self.evaluate_condition(condition, context)
                    for condition in conditions['all']
                )
            elif 'any' in conditions:
                # OR logic - any condition must be true
                return any(
                    self.evaluate_condition(condition, context)
                    for condition in conditions['any']
                )
            elif 'none' in conditions:
                # NONE logic - no conditions should be true
                return not any(
                    self.evaluate_condition(condition, context)
                    for condition in conditions['none']
                )
            else:
                logger.warning("No recognized condition logic found")
                return False
                
        except Exception as e:
            logger.error(f"Error evaluating conditions: {e}")
            return False
    
    def apply_rules(self, context: Dict) -> Optional[Dict]:
        """
        Apply all rules to the current context and generate signal
        
        Args:
            context: Dictionary with prediction and features data
            
        Returns:
            Dictionary with signal information or None
        """
        try:
            for rule in self.rules.get('rules', []):
                rule_id = rule.get('rule_id', 'unknown')
                conditions = rule.get('conditions', {})
                event = rule.get('event', {})
                
                logger.debug(f"Evaluating rule: {rule_id}")
                
                # Evaluate rule conditions
                if self.evaluate_conditions(conditions, context):
                    logger.info(f"Rule {rule_id} triggered")
                    
                    # Extract signal information
                    signal_info = {
                        'rule_id': rule_id,
                        'signal': event.get('params', {}).get('signal', 'HOLD'),
                        'confidence': event.get('params', {}).get('confidence', 0.5),
                        'event_type': event.get('type', 'generate_signal'),
                        'rule_description': rule.get('comment', ''),
                        'triggered_at': datetime.now(),
                        'context': context
                    }
                    
                    return signal_info
            
            # If no rules triggered, return default HOLD signal
            return {
                'rule_id': 'default_hold',
                'signal': 'HOLD',
                'confidence': 0.5,
                'event_type': 'generate_signal',
                'rule_description': 'No specific rules triggered',
                'triggered_at': datetime.now(),
                'context': context
            }
            
        except Exception as e:
            logger.error(f"Error applying rules: {e}")
            return None
    
    def store_signal(self, signal_info: Dict, prediction_id: Optional[int] = None):
        """
        Store generated signal in the database
        
        Args:
            signal_info: Dictionary with signal information
            prediction_id: Optional ID of the source prediction
        """
        try:
            with self.engine.connect() as conn:
                conn.execute(text("""
                    INSERT INTO raw_signals 
                    (timestamp, signal, source_prediction_id, confidence, rule_id, 
                     metadata, status)
                    VALUES (:timestamp, :signal, :source_prediction_id, :confidence, 
                            :rule_id, :metadata, :status)
                """), {
                    'timestamp': signal_info['triggered_at'],
                    'signal': signal_info['signal'],
                    'source_prediction_id': prediction_id,
                    'confidence': signal_info['confidence'],
                    'rule_id': signal_info['rule_id'],
                    'metadata': json.dumps({
                        'event_type': signal_info['event_type'],
                        'rule_description': signal_info['rule_description'],
                        'context_prediction_state': signal_info['context']['prediction']['state'],
                        'context_features_count': len(signal_info['context']['features'])
                    }),
                    'status': 'pending'
                })
                
                conn.commit()
                logger.info(f"Stored {signal_info['signal']} signal from rule {signal_info['rule_id']}")
                
        except Exception as e:
            logger.error(f"Failed to store signal: {e}")
            raise
    
    def get_recent_signals(self, hours: int = 24, limit: int = 100) -> pd.DataFrame:
        """
        Get recent signals from the database
        
        Args:
            hours: Number of hours to look back
            limit: Maximum number of signals to return
            
        Returns:
            DataFrame with recent signals
        """
        try:
            cutoff_time = datetime.now() - timedelta(hours=hours)
            
            query = """
                SELECT id, timestamp, signal, confidence, rule_id, 
                       metadata, status, status_reason, created_at
                FROM raw_signals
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
                df['created_at'] = pd.to_datetime(df['created_at'])
                df.set_index('timestamp', inplace=True)
                
                # Parse metadata JSON
                df['metadata'] = df['metadata'].apply(
                    lambda x: json.loads(x) if x else {}
                )
            
            return df
            
        except Exception as e:
            logger.error(f"Failed to get recent signals: {e}")
            return pd.DataFrame()
    
    def get_signal_statistics(self, days: int = 30) -> Dict:
        """
        Get signal generation statistics
        
        Args:
            days: Number of days to analyze
            
        Returns:
            Dictionary with statistics
        """
        try:
            cutoff_time = datetime.now() - timedelta(days=days)
            
            query = """
                SELECT 
                    signal,
                    status,
                    COUNT(*) as count,
                    AVG(confidence) as avg_confidence,
                    MIN(confidence) as min_confidence,
                    MAX(confidence) as max_confidence
                FROM raw_signals
                WHERE timestamp >= :cutoff_time
                GROUP BY signal, status
                ORDER BY signal, status
            """
            
            result = self.engine.execute(text(query), {'cutoff_time': cutoff_time})
            rows = result.fetchall()
            
            stats = {
                'period_days': days,
                'signal_counts': {},
                'status_counts': {},
                'confidence_stats': {}
            }
            
            for row in rows:
                signal, status, count, avg_conf, min_conf, max_conf = row
                
                # Signal counts
                if signal not in stats['signal_counts']:
                    stats['signal_counts'][signal] = 0
                stats['signal_counts'][signal] += count
                
                # Status counts
                if status not in stats['status_counts']:
                    stats['status_counts'][status] = 0
                stats['status_counts'][status] += count
                
                # Confidence stats
                key = f"{signal}_{status}"
                stats['confidence_stats'][key] = {
                    'count': count,
                    'avg_confidence': float(avg_conf) if avg_conf else 0.0,
                    'min_confidence': float(min_conf) if min_conf else 0.0,
                    'max_confidence': float(max_conf) if max_conf else 0.0
                }
            
            return stats
            
        except Exception as e:
            logger.error(f"Failed to get signal statistics: {e}")
            return {'error': str(e)}
    
    def run_signal_generation(self) -> bool:
        """
        Run a complete signal generation cycle
        
        Returns:
            True if successful, False otherwise
        """
        try:
            # Get latest prediction
            prediction = self.get_latest_prediction()
            if prediction is None:
                logger.warning("No recent prediction available")
                return False
            
            # Get latest features (use features from prediction if available)
            feature_names = list(prediction.get('features_used', {}).keys())
            if not feature_names:
                # Fallback to common features
                feature_names = [
                    'rsi_14', 'rsi_30', 'volatility_7d', 'volatility_30d', 
                    'volatility_ratio', 'volume_ratio', 'price_change_24h'
                ]
            
            features = self.get_latest_features(feature_names)
            if features is None:
                logger.warning("No recent features available")
                return False
            
            # Build context for rule evaluation
            context = {
                'prediction': prediction,
                'features': features,
                'timestamp': prediction['timestamp']
            }
            
            # Apply rules and generate signal
            signal_info = self.apply_rules(context)
            if signal_info is None:
                logger.error("Failed to generate signal")
                return False
            
            # Store signal
            self.store_signal(signal_info)
            
            logger.info(f"Signal generation completed: {signal_info['signal']} from rule {signal_info['rule_id']}")
            return True
            
        except Exception as e:
            logger.error(f"Signal generation failed: {e}")
            return False

if __name__ == "__main__":
    generator = SignalGenerator()
    success = generator.run_signal_generation()
    if success:
        print("Signal generation completed successfully")
    else:
        print("Signal generation failed")