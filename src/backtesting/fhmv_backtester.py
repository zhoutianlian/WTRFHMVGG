# FHMV Backtesting Module

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Any, Optional
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FHMVBacktester:
    """
    FHMV Backtesting Module for testing FHMV-based trading strategies.
    
    Provides comprehensive backtesting functionality including:
    - Event-driven simulation
    - Realistic transaction costs
    - Position management
    - Performance metrics
    - Regime-stratified analysis
    """
    
    def __init__(self, config: dict):
        """
        Initialize the FHMV Backtester.
        
        Args:
            config: Configuration dictionary containing backtest parameters
        """
        backtest_config = config.get("backtesting", {})
        
        # Capital and costs
        self.initial_capital = float(backtest_config.get("initial_capital", 100000.0))
        self.commission_rate = float(backtest_config.get("commission_rate", 0.001))
        self.slippage_factor = float(backtest_config.get("slippage_factor", 0.0005))
        
        # Position limits
        self.max_position_size = backtest_config.get("max_position_size", 1.0)  # As fraction of capital
        self.max_leverage = backtest_config.get("max_leverage", 1.0)
        
        # Portfolio state
        self.reset_portfolio()
        
        # Results tracking
        self.equity_curve = []
        self.trade_log = []
        self.regime_performance = {}
        
        logger.info(f"FHMVBacktester initialized with ${self.initial_capital:,.2f} initial capital")
    
    def reset_portfolio(self):
        """Reset portfolio to initial state."""
        self.cash = self.initial_capital
        self.positions = {}  # asset_id -> {'quantity': float, 'avg_price': float}
        self.equity_curve = [{
            'timestamp': None,
            'equity': self.initial_capital,
            'cash': self.cash,
            'positions_value': 0.0
        }]
        self.trade_log = []
        self.regime_performance = {}
    
    def run_backtest(self, 
                    historical_data: pd.DataFrame,
                    features_df: pd.DataFrame,
                    fhmv_engine,
                    signal_generator,
                    start_date: Optional[str] = None,
                    end_date: Optional[str] = None) -> Dict[str, Any]:
        """
        Run comprehensive FHMV backtest.
        
        Args:
            historical_data: DataFrame with OHLCV data
            features_df: DataFrame with engineered features
            fhmv_engine: Trained FHMV core engine
            signal_generator: FHMV signal generator
            start_date: Optional start date for backtest
            end_date: Optional end date for backtest
            
        Returns:
            Dictionary containing backtest results
        """
        logger.info("Starting FHMV backtest...")
        
        # Validate inputs
        if fhmv_engine.stmm_emission_params_ is None:
            raise RuntimeError("FHMV engine must be trained before backtesting")
        
        # Filter data by date range if specified
        if start_date or end_date:
            mask = pd.Series(True, index=historical_data.index)
            if start_date:
                mask &= historical_data.index >= pd.to_datetime(start_date)
            if end_date:
                mask &= historical_data.index <= pd.to_datetime(end_date)
            
            historical_data = historical_data[mask]
            features_df = features_df[mask]
        
        # Align data
        common_index = historical_data.index.intersection(features_df.index)
        if len(common_index) == 0:
            raise ValueError("No common timestamps between historical_data and features_df")
        
        historical_data = historical_data.loc[common_index]
        features_df = features_df.loc[common_index]
        
        logger.info(f"Backtesting on {len(common_index)} time periods from {common_index[0]} to {common_index[-1]}")
        
        # Get FHMV regime sequence for entire period
        logger.info("Calculating FHMV regime sequence...")
        regime_sequence = fhmv_engine.get_most_likely_state_sequence(features_df)
        regime_probabilities = fhmv_engine.get_state_probabilities(features_df, smoothed=True)
        
        # Reset portfolio
        self.reset_portfolio()
        
        # Main backtest loop
        logger.info("Running event-driven simulation...")
        for i, (timestamp, row) in enumerate(historical_data.iterrows()):
            if i % 1000 == 0 and i > 0:
                logger.info(f"Processed {i}/{len(historical_data)} periods...")
            
            # Current market data
            current_price = row['close']
            current_features = features_df.loc[timestamp]
            
            # Historical features for signal generation (last N periods)
            history_window = min(50, i + 1)
            start_idx = max(0, i + 1 - history_window)
            historical_features = features_df.iloc[start_idx:i + 1]
            
            # Current regime
            current_regime = regime_sequence[i]
            current_regime_probs = regime_probabilities[i, :] if len(regime_probabilities) > 0 else None
            
            # Generate signal
            signal = signal_generator.generate_signal(
                fhmv_state_idx=current_regime,
                current_features=current_features,
                historical_features=historical_features,
                fhmv_state_probabilities=current_regime_probs
            )
            
            # Execute signal
            if signal['signal_action'] in ['BUY', 'SELL']:
                self._execute_signal(signal, current_price, timestamp, current_regime)
            
            # Update portfolio value
            self._update_portfolio_value(timestamp, current_price)
        
        # Calculate final performance metrics
        logger.info("Calculating performance metrics...")
        performance_metrics = self._calculate_performance_metrics()
        regime_analysis = self._analyze_regime_performance()
        
        results = {
            'performance_metrics': performance_metrics,
            'regime_analysis': regime_analysis,
            'equity_curve': pd.DataFrame(self.equity_curve),
            'trade_log': pd.DataFrame(self.trade_log),
            'final_equity': self.equity_curve[-1]['equity'],
            'total_return_pct': (self.equity_curve[-1]['equity'] / self.initial_capital - 1) * 100
        }
        
        logger.info(f"Backtest completed. Total return: {results['total_return_pct']:.2f}%")
        return results
    
    def _execute_signal(self, signal: Dict[str, Any], current_price: float, 
                       timestamp: pd.Timestamp, regime: int):
        """
        Execute trading signal with position and risk management.
        """
        action = signal['signal_action']
        confidence = signal['confidence']
        asset_id = 'BTC'  # Default asset
        
        # Calculate position size based on confidence and risk management
        base_position_size = self._calculate_position_size(confidence, current_price)
        
        if action == 'BUY':
            self._execute_buy(asset_id, base_position_size, current_price, timestamp, signal, regime)
        elif action == 'SELL':
            self._execute_sell(asset_id, base_position_size, current_price, timestamp, signal, regime)
    
    def _calculate_position_size(self, confidence: float, current_price: float) -> float:
        """
        Calculate position size based on confidence and available capital.
        """
        # Base size as percentage of current equity
        current_equity = self._get_current_equity(current_price)
        
        # Risk-adjusted position size
        base_size_pct = 0.1  # 10% base allocation
        confidence_multiplier = confidence  # Scale by confidence
        
        position_value = current_equity * base_size_pct * confidence_multiplier
        position_size = position_value / current_price
        
        # Apply maximum position limits
        max_position_value = current_equity * self.max_position_size
        max_position_size = max_position_value / current_price
        
        return min(position_size, max_position_size)
    
    def _execute_buy(self, asset_id: str, quantity: float, price: float, 
                    timestamp: pd.Timestamp, signal: Dict[str, Any], regime: int):
        """
        Execute buy order with transaction costs.
        """
        # Apply slippage
        execution_price = price * (1 + self.slippage_factor)
        
        # Calculate costs
        trade_value = quantity * execution_price
        commission = trade_value * self.commission_rate
        total_cost = trade_value + commission
        
        # Check if we have enough cash
        if total_cost > self.cash:
            # Reduce quantity to fit available cash
            available_for_trade = self.cash * 0.99  # Leave small buffer
            quantity = available_for_trade / (execution_price * (1 + self.commission_rate))
            trade_value = quantity * execution_price
            commission = trade_value * self.commission_rate
            total_cost = trade_value + commission
        
        if quantity > 0 and total_cost <= self.cash:
            # Update cash
            self.cash -= total_cost
            
            # Update position
            if asset_id not in self.positions:
                self.positions[asset_id] = {'quantity': 0, 'avg_price': 0}
            
            old_quantity = self.positions[asset_id]['quantity']
            old_avg_price = self.positions[asset_id]['avg_price']
            
            new_quantity = old_quantity + quantity
            new_avg_price = ((old_quantity * old_avg_price) + (quantity * execution_price)) / new_quantity
            
            self.positions[asset_id]['quantity'] = new_quantity
            self.positions[asset_id]['avg_price'] = new_avg_price
            
            # Log trade
            self.trade_log.append({
                'timestamp': timestamp,
                'asset_id': asset_id,
                'action': 'BUY',
                'quantity': quantity,
                'price': execution_price,
                'commission': commission,
                'regime': regime,
                'signal_confidence': signal['confidence'],
                'strategy': signal['strategy_name'],
                'pnl': 0  # PnL realized on sell
            })
    
    def _execute_sell(self, asset_id: str, quantity: float, price: float,
                     timestamp: pd.Timestamp, signal: Dict[str, Any], regime: int):
        """
        Execute sell order with transaction costs.
        """
        # Check if we have position to sell
        if asset_id not in self.positions or self.positions[asset_id]['quantity'] <= 0:
            return  # No position to sell
        
        # Limit sell quantity to available position
        available_quantity = self.positions[asset_id]['quantity']
        quantity = min(quantity, available_quantity)
        
        if quantity <= 0:
            return
        
        # Apply slippage
        execution_price = price * (1 - self.slippage_factor)
        
        # Calculate proceeds
        trade_value = quantity * execution_price
        commission = trade_value * self.commission_rate
        net_proceeds = trade_value - commission
        
        # Calculate PnL
        avg_cost = self.positions[asset_id]['avg_price']
        pnl = quantity * (execution_price - avg_cost) - commission
        
        # Update cash
        self.cash += net_proceeds
        
        # Update position
        self.positions[asset_id]['quantity'] -= quantity
        
        # Log trade
        self.trade_log.append({
            'timestamp': timestamp,
            'asset_id': asset_id,
            'action': 'SELL',
            'quantity': quantity,
            'price': execution_price,
            'commission': commission,
            'regime': regime,
            'signal_confidence': signal['confidence'],
            'strategy': signal['strategy_name'],
            'pnl': pnl
        })
    
    def _get_current_equity(self, current_price: float) -> float:
        """
        Calculate current total equity.
        """
        positions_value = 0
        for asset_id, position in self.positions.items():
            if asset_id == 'BTC':  # Assuming BTC is our main asset
                positions_value += position['quantity'] * current_price
        
        return self.cash + positions_value
    
    def _update_portfolio_value(self, timestamp: pd.Timestamp, current_price: float):
        """
        Update equity curve with current portfolio value.
        """
        current_equity = self._get_current_equity(current_price)
        positions_value = current_equity - self.cash
        
        self.equity_curve.append({
            'timestamp': timestamp,
            'equity': current_equity,
            'cash': self.cash,
            'positions_value': positions_value
        })
    
    def _calculate_performance_metrics(self) -> Dict[str, float]:
        """
        Calculate comprehensive performance metrics.
        """
        if len(self.equity_curve) < 2:
            return {'error': 'Insufficient data for metrics calculation'}
        
        equity_df = pd.DataFrame(self.equity_curve[1:])  # Skip initial entry
        equity_series = equity_df.set_index('timestamp')['equity']
        
        # Basic metrics
        initial_equity = self.initial_capital
        final_equity = equity_series.iloc[-1]
        total_return = (final_equity / initial_equity - 1) * 100
        
        # Returns series
        returns = equity_series.pct_change().dropna()
        
        # Risk metrics
        volatility = returns.std() * np.sqrt(252 * 24)  # Assuming hourly data, annualized
        sharpe_ratio = (returns.mean() * 252 * 24) / (volatility + 1e-8) if volatility > 0 else 0
        
        # Drawdown
        rolling_max = equity_series.expanding().max()
        drawdown = (equity_series - rolling_max) / rolling_max
        max_drawdown = drawdown.min() * 100
        
        # Trade statistics
        if self.trade_log:
            trades_df = pd.DataFrame(self.trade_log)
            winning_trades = trades_df[trades_df['pnl'] > 0]
            losing_trades = trades_df[trades_df['pnl'] < 0]
            
            total_trades = len(trades_df)
            win_rate = len(winning_trades) / total_trades * 100 if total_trades > 0 else 0
            avg_win = winning_trades['pnl'].mean() if len(winning_trades) > 0 else 0
            avg_loss = losing_trades['pnl'].mean() if len(losing_trades) > 0 else 0
            profit_factor = abs(winning_trades['pnl'].sum() / losing_trades['pnl'].sum()) if len(losing_trades) > 0 and losing_trades['pnl'].sum() != 0 else np.inf
        else:
            total_trades = win_rate = avg_win = avg_loss = profit_factor = 0
        
        return {
            'initial_capital': initial_equity,
            'final_equity': final_equity,
            'total_return_pct': total_return,
            'annualized_return_pct': (final_equity / initial_equity) ** (252 * 24 / len(equity_series)) - 1 if len(equity_series) > 0 else 0,
            'volatility_pct': volatility * 100,
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown_pct': max_drawdown,
            'total_trades': total_trades,
            'win_rate_pct': win_rate,
            'avg_win': avg_win,
            'avg_loss': avg_loss,
            'profit_factor': profit_factor
        }
    
    def _analyze_regime_performance(self) -> Dict[str, Any]:
        """
        Analyze performance by FHMV regime.
        """
        if not self.trade_log:
            return {}
        
        trades_df = pd.DataFrame(self.trade_log)
        regime_names = {
            0: 'ST', 1: 'VT', 2: 'RC', 3: 'RHA', 4: 'HPEM', 5: 'AMB'
        }
        
        regime_analysis = {}
        
        for regime_idx, regime_name in regime_names.items():
            regime_trades = trades_df[trades_df['regime'] == regime_idx]
            
            if len(regime_trades) > 0:
                total_pnl = regime_trades['pnl'].sum()
                avg_pnl = regime_trades['pnl'].mean()
                win_rate = len(regime_trades[regime_trades['pnl'] > 0]) / len(regime_trades) * 100
                
                regime_analysis[regime_name] = {
                    'total_trades': len(regime_trades),
                    'total_pnl': total_pnl,
                    'avg_pnl_per_trade': avg_pnl,
                    'win_rate_pct': win_rate
                }
            else:
                regime_analysis[regime_name] = {
                    'total_trades': 0,
                    'total_pnl': 0,
                    'avg_pnl_per_trade': 0,
                    'win_rate_pct': 0
                }
        
        return regime_analysis
    
    def generate_report(self, results: Dict[str, Any]) -> str:
        """
        Generate comprehensive backtest report.
        """
        report = []
        report.append("" + "=" * 50)
        report.append("FHMV BACKTEST RESULTS")
        report.append("=" * 50)
        
        # Performance metrics
        metrics = results['performance_metrics']
        report.append("\n📈 PERFORMANCE METRICS:")
        report.append(f"Initial Capital: ${metrics['initial_capital']:,.2f}")
        report.append(f"Final Equity: ${metrics['final_equity']:,.2f}")
        report.append(f"Total Return: {metrics['total_return_pct']:.2f}%")
        report.append(f"Annualized Return: {metrics.get('annualized_return_pct', 0)*100:.2f}%")
        report.append(f"Volatility: {metrics.get('volatility_pct', 0):.2f}%")
        report.append(f"Sharpe Ratio: {metrics.get('sharpe_ratio', 0):.2f}")
        report.append(f"Max Drawdown: {metrics.get('max_drawdown_pct', 0):.2f}%")
        
        # Trade statistics
        report.append("\n📊 TRADE STATISTICS:")
        report.append(f"Total Trades: {metrics.get('total_trades', 0)}")
        report.append(f"Win Rate: {metrics.get('win_rate_pct', 0):.2f}%")
        report.append(f"Average Win: ${metrics.get('avg_win', 0):.2f}")
        report.append(f"Average Loss: ${metrics.get('avg_loss', 0):.2f}")
        report.append(f"Profit Factor: {metrics.get('profit_factor', 0):.2f}")
        
        # Regime analysis
        if 'regime_analysis' in results:
            report.append("\n🎯 REGIME PERFORMANCE:")
            for regime, stats in results['regime_analysis'].items():
                report.append(f"{regime}: {stats['total_trades']} trades, "
                            f"${stats['total_pnl']:.2f} PnL, "
                            f"{stats['win_rate_pct']:.1f}% win rate")
        
        return "\n".join(report)
