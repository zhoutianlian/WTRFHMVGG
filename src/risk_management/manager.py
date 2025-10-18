"""
Risk and Position Management module for the BTC quantitative trading system.
Implements pre-trade risk controls and capital preservation rules.
"""

import configparser
import logging
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from sqlalchemy import text
from decimal import Decimal

from ..database.schema import get_engine, get_session

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class RiskManager:
    """Manages pre-trade risk controls and position sizing"""
    
    def __init__(self):
        self.config = self._load_config()
        self.engine = get_engine()
        self.session = get_session()
        self.risk_rules = self._initialize_risk_rules()
        
    def _load_config(self):
        """Load configuration from config.ini"""
        config = configparser.ConfigParser()
        config_path = Path(__file__).parent.parent.parent / 'config' / 'config.ini'
        config.read(config_path)
        return config
    
    def _initialize_risk_rules(self):
        """Initialize risk management rules from configuration"""
        trading_config = self.config['trading']
        
        return {
            'max_position_size_percent': float(trading_config.get('MAX_POSITION_SIZE_PERCENT', 10)),
            'max_volatility_percent': float(trading_config.get('MAX_VOLATILITY_PERCENT', 5)),
            'trailing_stop_loss_percent': float(trading_config.get('TRAILING_STOP_LOSS_PERCENT', 2)),
            'initial_capital': float(trading_config.get('INITIAL_CAPITAL', 100000)),
            'max_daily_loss_percent': 5.0,  # Maximum daily loss as % of equity
            'max_open_positions': 3,  # Maximum concurrent positions
            'min_confidence_threshold': 0.6,  # Minimum signal confidence
            'min_time_between_signals': 1,  # Minimum hours between signals
        }
    
    def get_pending_signals(self) -> pd.DataFrame:
        """
        Get all pending signals that need risk assessment
        
        Returns:
            DataFrame with pending signals
        """
        try:
            query = """
                SELECT id, timestamp, signal, confidence, rule_id, 
                       source_prediction_id, metadata, created_at
                FROM raw_signals
                WHERE status = 'pending'
                ORDER BY timestamp ASC
            """
            
            df = pd.read_sql(query, self.engine)
            
            if not df.empty:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
                df['created_at'] = pd.to_datetime(df['created_at'])
                df['metadata'] = df['metadata'].apply(
                    lambda x: json.loads(x) if x else {}
                )
            
            return df
            
        except Exception as e:
            logger.error(f"Failed to get pending signals: {e}")
            return pd.DataFrame()
    
    def get_current_portfolio_state(self) -> Dict:
        """
        Get the current portfolio state
        
        Returns:
            Dictionary with portfolio information
        """
        try:
            # Get latest portfolio state
            query = """
                SELECT total_equity, cash_balance, btc_holdings, btc_value,
                       unrealized_pnl, realized_pnl, positions
                FROM portfolio_state
                ORDER BY timestamp DESC
                LIMIT 1
            """
            
            result = self.engine.execute(text(query))
            row = result.fetchone()
            
            if row:
                return {
                    'total_equity': float(row[0]) if row[0] else self.risk_rules['initial_capital'],
                    'cash_balance': float(row[1]) if row[1] else self.risk_rules['initial_capital'],
                    'btc_holdings': float(row[2]) if row[2] else 0.0,
                    'btc_value': float(row[3]) if row[3] else 0.0,
                    'unrealized_pnl': float(row[4]) if row[4] else 0.0,
                    'realized_pnl': float(row[5]) if row[5] else 0.0,
                    'positions': json.loads(row[6]) if row[6] else []
                }
            else:
                # Initialize default portfolio state
                return {
                    'total_equity': self.risk_rules['initial_capital'],
                    'cash_balance': self.risk_rules['initial_capital'],
                    'btc_holdings': 0.0,
                    'btc_value': 0.0,
                    'unrealized_pnl': 0.0,
                    'realized_pnl': 0.0,
                    'positions': []
                }
                
        except Exception as e:
            logger.error(f"Failed to get portfolio state: {e}")
            return {
                'total_equity': self.risk_rules['initial_capital'],
                'cash_balance': self.risk_rules['initial_capital'],
                'btc_holdings': 0.0,
                'btc_value': 0.0,
                'unrealized_pnl': 0.0,
                'realized_pnl': 0.0,
                'positions': []
            }
    
    def get_market_data(self) -> Dict:
        """
        Get current market data for risk assessment
        
        Returns:
            Dictionary with market information
        """
        try:
            # Get latest price
            price_query = """
                SELECT value, timestamp
                FROM features
                WHERE feature_name = 'price_usd'
                ORDER BY timestamp DESC
                LIMIT 1
            """
            
            # Get latest volatility
            volatility_query = """
                SELECT value, timestamp
                FROM features
                WHERE feature_name = 'volatility_7d'
                ORDER BY timestamp DESC
                LIMIT 1
            """
            
            # Get volume ratio
            volume_query = """
                SELECT value, timestamp
                FROM features
                WHERE feature_name = 'volume_ratio'
                ORDER BY timestamp DESC
                LIMIT 1
            """
            
            price_result = self.engine.execute(text(price_query))
            volatility_result = self.engine.execute(text(volatility_query))
            volume_result = self.engine.execute(text(volume_query))
            
            price_row = price_result.fetchone()
            volatility_row = volatility_result.fetchone()
            volume_row = volume_result.fetchone()
            
            return {
                'current_price': float(price_row[0]) if price_row else 0.0,
                'price_timestamp': price_row[1] if price_row else None,
                'volatility_7d': float(volatility_row[0]) if volatility_row else 0.0,
                'volatility_timestamp': volatility_row[1] if volatility_row else None,
                'volume_ratio': float(volume_row[0]) if volume_row else 1.0,
                'volume_timestamp': volume_row[1] if volume_row else None
            }
            
        except Exception as e:
            logger.error(f"Failed to get market data: {e}")
            return {
                'current_price': 0.0,
                'volatility_7d': 0.0,
                'volume_ratio': 1.0
            }
    
    def check_confidence_threshold(self, signal_data: Dict) -> Tuple[bool, str]:
        """
        Check if signal meets minimum confidence threshold
        
        Args:
            signal_data: Signal information
            
        Returns:
            Tuple of (approved, reason)
        """
        confidence = signal_data.get('confidence', 0.0)
        min_confidence = self.risk_rules['min_confidence_threshold']
        
        if confidence < min_confidence:
            return False, f"Signal confidence {confidence:.3f} below threshold {min_confidence:.3f}"
        
        return True, "Confidence check passed"
    
    def check_signal_frequency(self, signal_data: Dict) -> Tuple[bool, str]:
        """
        Check if enough time has passed since the last signal
        
        Args:
            signal_data: Signal information
            
        Returns:
            Tuple of (approved, reason)
        """
        try:
            min_hours = self.risk_rules['min_time_between_signals']
            cutoff_time = datetime.now() - timedelta(hours=min_hours)
            
            query = """
                SELECT COUNT(*) FROM raw_signals
                WHERE timestamp > :cutoff_time 
                AND status IN ('approved', 'executed')
                AND signal = :signal_type
            """
            
            result = self.engine.execute(text(query), {
                'cutoff_time': cutoff_time,
                'signal_type': signal_data.get('signal', 'UNKNOWN')
            })
            
            count = result.fetchone()[0]
            
            if count > 0:
                return False, f"Similar signal generated within last {min_hours} hour(s)"
            
            return True, "Signal frequency check passed"
            
        except Exception as e:
            logger.error(f"Failed to check signal frequency: {e}")
            return True, "Signal frequency check skipped due to error"
    
    def check_max_position_size(self, signal_data: Dict, portfolio_state: Dict, 
                               market_data: Dict) -> Tuple[bool, str, Optional[Dict]]:
        """
        Check and calculate position size limits
        
        Args:
            signal_data: Signal information
            portfolio_state: Current portfolio state
            market_data: Current market data
            
        Returns:
            Tuple of (approved, reason, position_info)
        """
        try:
            signal_type = signal_data.get('signal', 'HOLD')
            
            if signal_type == 'HOLD':
                return True, "No position size check needed for HOLD signal", None
            
            total_equity = portfolio_state['total_equity']
            current_price = market_data['current_price']
            
            if current_price <= 0:
                return False, "Invalid current price for position sizing", None
            
            # Calculate maximum position size
            max_position_value = total_equity * (self.risk_rules['max_position_size_percent'] / 100)
            max_btc_quantity = max_position_value / current_price
            
            if signal_type == 'BUY':
                # For BUY signals, check if we have enough cash
                cash_balance = portfolio_state['cash_balance']
                
                if max_position_value > cash_balance:
                    max_position_value = cash_balance * 0.95  # Leave some buffer
                    max_btc_quantity = max_position_value / current_price
                
                if max_position_value < current_price:  # Can't buy even 1 unit
                    return False, "Insufficient funds for minimum position size", None
                
                position_info = {
                    'side': 'BUY',
                    'quantity': max_btc_quantity,
                    'value': max_position_value,
                    'price': current_price
                }
                
            elif signal_type == 'SELL':
                # For SELL signals, check current holdings
                current_holdings = portfolio_state['btc_holdings']
                
                if current_holdings <= 0:
                    return False, "No BTC holdings to sell", None
                
                # Sell all holdings (for simplicity)
                position_info = {
                    'side': 'SELL',
                    'quantity': current_holdings,
                    'value': current_holdings * current_price,
                    'price': current_price
                }
            
            else:
                return False, f"Unknown signal type: {signal_type}", None
            
            return True, "Position size check passed", position_info
            
        except Exception as e:
            logger.error(f"Failed to check position size: {e}")
            return False, f"Position size check failed: {str(e)}", None
    
    def check_volatility_filter(self, signal_data: Dict, market_data: Dict) -> Tuple[bool, str]:
        """
        Check if market volatility is within acceptable limits
        
        Args:
            signal_data: Signal information
            market_data: Current market data
            
        Returns:
            Tuple of (approved, reason)
        """
        volatility = market_data.get('volatility_7d', 0.0)
        max_volatility = self.risk_rules['max_volatility_percent'] / 100  # Convert to decimal
        
        if volatility > max_volatility:
            return False, f"Market volatility {volatility:.3f} exceeds limit {max_volatility:.3f}"
        
        return True, "Volatility check passed"
    
    def check_daily_loss_limit(self, portfolio_state: Dict) -> Tuple[bool, str]:
        """
        Check if daily loss limit has been exceeded
        
        Args:
            portfolio_state: Current portfolio state
            
        Returns:
            Tuple of (approved, reason)
        """
        try:
            # Get portfolio value at start of day
            today_start = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
            
            query = """
                SELECT total_equity FROM portfolio_state
                WHERE timestamp >= :today_start
                ORDER BY timestamp ASC
                LIMIT 1
            """
            
            result = self.engine.execute(text(query), {'today_start': today_start})
            row = result.fetchone()
            
            if row:
                start_of_day_equity = float(row[0])
                current_equity = portfolio_state['total_equity']
                daily_loss_percent = (start_of_day_equity - current_equity) / start_of_day_equity * 100
                
                max_daily_loss = self.risk_rules['max_daily_loss_percent']
                
                if daily_loss_percent > max_daily_loss:
                    return False, f"Daily loss {daily_loss_percent:.2f}% exceeds limit {max_daily_loss:.2f}%"
            
            return True, "Daily loss limit check passed"
            
        except Exception as e:
            logger.error(f"Failed to check daily loss limit: {e}")
            return True, "Daily loss limit check skipped due to error"
    
    def check_max_open_positions(self, signal_data: Dict, portfolio_state: Dict) -> Tuple[bool, str]:
        """
        Check if maximum number of open positions would be exceeded
        
        Args:
            signal_data: Signal information
            portfolio_state: Current portfolio state
            
        Returns:
            Tuple of (approved, reason)
        """
        signal_type = signal_data.get('signal', 'HOLD')
        
        if signal_type != 'BUY':
            return True, "Open position check not applicable for non-BUY signals"
        
        current_positions = len(portfolio_state.get('positions', []))
        max_positions = self.risk_rules['max_open_positions']
        
        if current_positions >= max_positions:
            return False, f"Already at maximum positions {current_positions}/{max_positions}"
        
        return True, "Maximum positions check passed"
    
    def calculate_stop_loss_take_profit(self, position_info: Dict, 
                                      signal_data: Dict) -> Dict:
        """
        Calculate stop-loss and take-profit levels
        
        Args:
            position_info: Position information
            signal_data: Signal information
            
        Returns:
            Dictionary with updated position info including SL/TP
        """
        try:
            entry_price = position_info['price']
            side = position_info['side']
            
            # Calculate trailing stop loss
            stop_loss_percent = self.risk_rules['trailing_stop_loss_percent'] / 100
            
            if side == 'BUY':
                # For long positions, stop loss is below entry price
                stop_loss = entry_price * (1 - stop_loss_percent)
                # Take profit at 2x the stop loss distance
                take_profit = entry_price * (1 + stop_loss_percent * 2)
            else:  # SELL
                # For short positions, stop loss is above entry price
                stop_loss = entry_price * (1 + stop_loss_percent)
                # Take profit at 2x the stop loss distance
                take_profit = entry_price * (1 - stop_loss_percent * 2)
            
            position_info.update({
                'stop_loss': stop_loss,
                'take_profit': take_profit,
                'stop_loss_percent': stop_loss_percent * 100
            })
            
            return position_info
            
        except Exception as e:
            logger.error(f"Failed to calculate SL/TP: {e}")
            return position_info
    
    def apply_risk_checks(self, signal_data: Dict) -> Dict:
        """
        Apply all risk checks to a signal
        
        Args:
            signal_data: Signal information dictionary
            
        Returns:
            Dictionary with risk assessment results
        """
        try:
            # Get current market and portfolio data
            portfolio_state = self.get_current_portfolio_state()
            market_data = self.get_market_data()
            
            # Initialize result
            result = {
                'signal_id': signal_data.get('id'),
                'original_signal': signal_data.get('signal'),
                'approved': False,
                'checks': {},
                'position_info': None,
                'final_action': 'REJECT',
                'rejection_reasons': []
            }
            
            # Apply all risk checks
            checks = [
                ('confidence_threshold', self.check_confidence_threshold(signal_data)),
                ('signal_frequency', self.check_signal_frequency(signal_data)),
                ('volatility_filter', self.check_volatility_filter(signal_data, market_data)),
                ('daily_loss_limit', self.check_daily_loss_limit(portfolio_state)),
                ('max_open_positions', self.check_max_open_positions(signal_data, portfolio_state))
            ]
            
            # Position size check (returns position info if approved)
            position_check = self.check_max_position_size(signal_data, portfolio_state, market_data)
            checks.append(('position_size', (position_check[0], position_check[1])))
            
            # Record all check results
            all_passed = True
            for check_name, (passed, reason) in checks:
                result['checks'][check_name] = {
                    'passed': passed,
                    'reason': reason
                }
                
                if not passed:
                    all_passed = False
                    result['rejection_reasons'].append(f"{check_name}: {reason}")
            
            # If all checks passed, approve the signal
            if all_passed:
                result['approved'] = True
                result['final_action'] = 'APPROVE'
                
                # Add position information if available
                if position_check[2] is not None:
                    position_info = self.calculate_stop_loss_take_profit(
                        position_check[2], signal_data
                    )
                    result['position_info'] = position_info
            
            return result
            
        except Exception as e:
            logger.error(f"Failed to apply risk checks: {e}")
            return {
                'signal_id': signal_data.get('id'),
                'approved': False,
                'final_action': 'REJECT',
                'rejection_reasons': [f"Risk check system error: {str(e)}"]
            }
    
    def update_signal_status(self, signal_id: int, status: str, reason: str, 
                           position_info: Optional[Dict] = None):
        """
        Update signal status in database
        
        Args:
            signal_id: Signal ID
            status: New status
            reason: Reason for status change
            position_info: Optional position information
        """
        try:
            with self.engine.connect() as conn:
                conn.execute(text("""
                    UPDATE raw_signals 
                    SET status = :status, 
                        status_reason = :reason,
                        updated_at = NOW()
                    WHERE id = :signal_id
                """), {
                    'signal_id': signal_id,
                    'status': status,
                    'reason': reason
                })
                conn.commit()
                
                logger.info(f"Updated signal {signal_id} status to {status}: {reason}")
                
        except Exception as e:
            logger.error(f"Failed to update signal status: {e}")
    
    def create_execution_order(self, signal_id: int, position_info: Dict):
        """
        Create an execution order from an approved signal
        
        Args:
            signal_id: Original signal ID
            position_info: Position information
        """
        try:
            with self.engine.connect() as conn:
                conn.execute(text("""
                    INSERT INTO execution_orders 
                    (signal_id, timestamp, order_type, side, quantity, price, 
                     stop_loss, take_profit, status, metadata)
                    VALUES (:signal_id, NOW(), :order_type, :side, :quantity, 
                            :price, :stop_loss, :take_profit, :status, :metadata)
                """), {
                    'signal_id': signal_id,
                    'order_type': 'MARKET',
                    'side': position_info['side'],
                    'quantity': position_info['quantity'],
                    'price': position_info['price'],
                    'stop_loss': position_info.get('stop_loss'),
                    'take_profit': position_info.get('take_profit'),
                    'status': 'pending',
                    'metadata': json.dumps(position_info)
                })
                conn.commit()
                
                logger.info(f"Created execution order for signal {signal_id}")
                
        except Exception as e:
            logger.error(f"Failed to create execution order: {e}")
    
    def run_risk_manager(self):
        """Main risk manager loop - process all pending signals"""
        try:
            pending_signals = self.get_pending_signals()
            
            if pending_signals.empty:
                logger.info("No pending signals to process")
                return
            
            logger.info(f"Processing {len(pending_signals)} pending signals")
            
            for _, signal in pending_signals.iterrows():
                logger.info(f"Processing signal {signal['id']}: {signal['signal']}")
                
                # Apply risk checks
                risk_result = self.apply_risk_checks(signal.to_dict())
                
                if risk_result['approved']:
                    # Signal approved - update status and create order if needed
                    self.update_signal_status(
                        signal['id'], 
                        'approved', 
                        'Passed all risk checks'
                    )
                    
                    # Create execution order if position info available
                    if risk_result['position_info']:
                        self.create_execution_order(
                            signal['id'], 
                            risk_result['position_info']
                        )
                    
                    logger.info(f"Signal {signal['id']} approved")
                    
                else:
                    # Signal rejected
                    rejection_reason = '; '.join(risk_result['rejection_reasons'])
                    self.update_signal_status(
                        signal['id'], 
                        'vetoed', 
                        rejection_reason
                    )
                    
                    logger.info(f"Signal {signal['id']} rejected: {rejection_reason}")
            
            logger.info("Risk management cycle completed")
            
        except Exception as e:
            logger.error(f"Risk manager cycle failed: {e}")

if __name__ == "__main__":
    risk_manager = RiskManager()
    risk_manager.run_risk_manager()