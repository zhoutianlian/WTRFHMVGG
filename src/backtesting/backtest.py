"""
Backtesting engine for the BTC quantitative trading system.
Uses backtesting.py library for signal-based strategy testing.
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
import warnings
warnings.filterwarnings('ignore')

# Initialize logger first
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    from backtesting import Backtest, Strategy
    from backtesting.lib import SignalStrategy, TrailingStrategy
    import bt
    BACKTESTING_AVAILABLE = True
except ImportError:
    logger.warning("Backtesting library not installed. Install with: pip install backtesting")
    BACKTESTING_AVAILABLE = False
    
    # Create stub classes
    class Strategy:
        def __init__(self):
            pass
        def init(self):
            pass
        def next(self):
            pass
    
    class Backtest:
        def __init__(self, *args, **kwargs):
            pass
        def run(self):
            return {'Return [%]': 0, 'Sharpe Ratio': 0}

from ..database.schema import get_engine, get_session

class BTCSignalStrategy(Strategy):
    """Custom strategy class for signal-based backtesting"""
    
    def init(self):
        """Initialize strategy with signals"""
        # Signals will be set externally
        self.signals = None
        self.position_size = 1.0  # Full position sizing
        self.stop_loss_pct = 0.02  # 2% stop loss
        
    def set_signals(self, signals: pd.Series):
        """Set the trading signals for the strategy"""
        # Align signals with data index
        aligned_signals = signals.reindex(self.data.index, method='ffill').fillna(0)
        self.signals = aligned_signals
    
    def next(self):
        """Execute strategy logic for each data point"""
        if self.signals is None:
            return
            
        current_signal = self.signals.iloc[len(self.data) - 1] if len(self.data) <= len(self.signals) else 0
        
        # Buy signal
        if current_signal == 1 and not self.position:
            self.buy(size=self.position_size, sl=self.data.Close[-1] * (1 - self.stop_loss_pct))
        
        # Sell signal
        elif current_signal == -1 and self.position:
            self.position.close()
        
        # Hold signal (0) - do nothing

class HMMBacktester:
    """Backtesting engine for HMM-based trading signals"""
    
    def __init__(self):
        self.config = self._load_config()
        self.engine = get_engine()
        self.session = get_session()
        
    def _load_config(self):
        """Load configuration from config.ini"""
        config = configparser.ConfigParser()
        config_path = Path(__file__).parent.parent.parent / 'config' / 'config.ini'
        config.read(config_path)
        return config
    
    def load_price_data(self, start_date: datetime, end_date: datetime, 
                       source: str = 'binance') -> pd.DataFrame:
        """
        Load OHLCV price data for backtesting
        
        Args:
            start_date: Start date for data
            end_date: End date for data
            source: Data source ('binance', 'coingecko', etc.)
            
        Returns:
            DataFrame with OHLCV data
        """
        try:
            if source == 'binance':
                # Load OHLCV from Binance data
                ohlc_queries = {
                    'Open': "SELECT timestamp, value FROM raw_data WHERE source = 'binance' AND metric = 'btcusdt_open'",
                    'High': "SELECT timestamp, value FROM raw_data WHERE source = 'binance' AND metric = 'btcusdt_high'", 
                    'Low': "SELECT timestamp, value FROM raw_data WHERE source = 'binance' AND metric = 'btcusdt_low'",
                    'Close': "SELECT timestamp, value FROM raw_data WHERE source = 'binance' AND metric = 'btcusdt_close'",
                    'Volume': "SELECT timestamp, value FROM raw_data WHERE source = 'binance' AND metric = 'btcusdt_volume'"
                }
                
                ohlcv_data = {}
                
                for column, query in ohlc_queries.items():
                    query += " AND timestamp >= :start_date AND timestamp <= :end_date ORDER BY timestamp"
                    
                    df = pd.read_sql(query, self.engine, params={
                        'start_date': start_date,
                        'end_date': end_date
                    })
                    
                    if not df.empty:
                        df['timestamp'] = pd.to_datetime(df['timestamp'])
                        df.set_index('timestamp', inplace=True)
                        ohlcv_data[column] = df['value']
                
                if ohlcv_data:
                    # Combine all OHLCV data
                    price_df = pd.DataFrame(ohlcv_data)
                    price_df = price_df.dropna()
                    
                    if not price_df.empty:
                        logger.info(f"Loaded {len(price_df)} price data points from Binance")
                        return price_df
            
            # Fallback to using close price from features
            query = """
                SELECT timestamp, value as Close
                FROM features
                WHERE feature_name = 'price_usd'
                AND timestamp >= :start_date 
                AND timestamp <= :end_date
                ORDER BY timestamp
            """
            
            df = pd.read_sql(query, self.engine, params={
                'start_date': start_date,
                'end_date': end_date
            })
            
            if df.empty:
                raise ValueError("No price data found for the specified period")
            
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df.set_index('timestamp', inplace=True)
            
            # Create OHLC from close price (simplified)
            df['Open'] = df['Close'].shift(1).fillna(df['Close'])
            df['High'] = df[['Open', 'Close']].max(axis=1) * 1.001  # Add small variance
            df['Low'] = df[['Open', 'Close']].min(axis=1) * 0.999   # Add small variance
            df['Volume'] = 1000000  # Dummy volume
            
            # Reorder columns for backtesting.py
            df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
            
            logger.info(f"Loaded {len(df)} price data points (simplified OHLC)")
            return df
            
        except Exception as e:
            logger.error(f"Failed to load price data: {e}")
            raise
    
    def load_historical_signals(self, start_date: datetime, 
                              end_date: datetime) -> pd.Series:
        """
        Load historical signals from database
        
        Args:
            start_date: Start date for signals
            end_date: End date for signals
            
        Returns:
            Series with trading signals (1=BUY, -1=SELL, 0=HOLD)
        """
        try:
            query = """
                SELECT timestamp, signal, confidence
                FROM raw_signals
                WHERE timestamp >= :start_date 
                AND timestamp <= :end_date
                AND status IN ('approved', 'executed')
                ORDER BY timestamp
            """
            
            df = pd.read_sql(query, self.engine, params={
                'start_date': start_date,
                'end_date': end_date
            })
            
            if df.empty:
                logger.warning("No historical signals found for the specified period")
                return pd.Series(dtype=float)
            
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df.set_index('timestamp', inplace=True)
            
            # Convert signals to numeric
            signal_map = {'BUY': 1, 'SELL': -1, 'HOLD': 0}
            df['signal_numeric'] = df['signal'].map(signal_map).fillna(0)
            
            logger.info(f"Loaded {len(df)} historical signals")
            return df['signal_numeric']
            
        except Exception as e:
            logger.error(f"Failed to load historical signals: {e}")
            return pd.Series(dtype=float)
    
    def generate_synthetic_signals(self, price_data: pd.DataFrame, 
                                 strategy_type: str = 'hmm_simple') -> pd.Series:
        """
        Generate synthetic signals for backtesting when no historical signals exist
        
        Args:
            price_data: Price data DataFrame
            strategy_type: Type of synthetic strategy
            
        Returns:
            Series with synthetic signals
        """
        try:
            if strategy_type == 'hmm_simple':
                # Simple momentum-based signals as HMM proxy
                returns = price_data['Close'].pct_change()
                volatility = returns.rolling(24).std()  # 24-hour volatility
                
                # Generate signals based on momentum and volatility
                signals = pd.Series(0, index=price_data.index)
                
                # Buy when positive momentum and low volatility
                buy_condition = (returns > 0.01) & (volatility < volatility.quantile(0.7))
                signals[buy_condition] = 1
                
                # Sell when negative momentum or high volatility
                sell_condition = (returns < -0.01) | (volatility > volatility.quantile(0.9))
                signals[sell_condition] = -1
                
                logger.info(f"Generated {(signals != 0).sum()} synthetic signals")
                return signals
                
            elif strategy_type == 'moving_average':
                # Simple moving average crossover
                short_ma = price_data['Close'].rolling(12).mean()
                long_ma = price_data['Close'].rolling(24).mean()
                
                signals = pd.Series(0, index=price_data.index)
                signals[short_ma > long_ma] = 1
                signals[short_ma < long_ma] = -1
                
                logger.info(f"Generated MA crossover signals")
                return signals
            
            else:
                raise ValueError(f"Unknown strategy type: {strategy_type}")
                
        except Exception as e:
            logger.error(f"Failed to generate synthetic signals: {e}")
            return pd.Series(0, index=price_data.index)
    
    def run_backtest(self, start_date: datetime, end_date: datetime,
                    initial_capital: float = 100000,
                    commission: float = 0.001,
                    use_historical_signals: bool = True,
                    synthetic_strategy: str = 'hmm_simple') -> Dict:
        """
        Run backtest for the specified period
        
        Args:
            start_date: Backtest start date
            end_date: Backtest end date
            initial_capital: Initial capital amount
            commission: Commission rate (as decimal)
            use_historical_signals: Whether to use historical signals from DB
            synthetic_strategy: Strategy for synthetic signals if no historical data
            
        Returns:
            Dictionary with backtest results
        """
        try:
            logger.info(f"Running backtest from {start_date} to {end_date}")
            
            # Load price data
            price_data = self.load_price_data(start_date, end_date)
            
            if price_data.empty:
                raise ValueError("No price data available for backtesting")
            
            # Load or generate signals
            if use_historical_signals:
                signals = self.load_historical_signals(start_date, end_date)
                if signals.empty:
                    logger.warning("No historical signals found, using synthetic signals")
                    signals = self.generate_synthetic_signals(price_data, synthetic_strategy)
            else:
                signals = self.generate_synthetic_signals(price_data, synthetic_strategy)
            
            if signals.empty:
                raise ValueError("No signals available for backtesting")
            
            # Align signals with price data
            aligned_signals = signals.reindex(price_data.index, method='ffill').fillna(0)
            
            # Create strategy
            class HMMBacktestStrategy(BTCSignalStrategy):
                def init(self):
                    super().init()
                    self.set_signals(aligned_signals)
                    self.stop_loss_pct = 0.02  # 2% stop loss
            
            # Run backtest
            bt = Backtest(
                price_data, 
                HMMBacktestStrategy,
                cash=initial_capital,
                commission=commission,
                exclusive_orders=True
            )
            
            # Execute backtest
            results = bt.run()
            
            # Calculate additional metrics
            returns = price_data['Close'].pct_change().dropna()
            benchmark_return = (price_data['Close'].iloc[-1] / price_data['Close'].iloc[0] - 1) * 100
            
            # Extract key metrics
            backtest_results = {
                'start_date': start_date.isoformat(),
                'end_date': end_date.isoformat(),
                'initial_capital': initial_capital,
                'final_capital': float(results['Equity Final [$]']),
                'total_return': float(results['Return [%]']),
                'benchmark_return': float(benchmark_return),
                'excess_return': float(results['Return [%]']) - benchmark_return,
                'sharpe_ratio': float(results.get('Sharpe Ratio', 0)),
                'sortino_ratio': float(results.get('Sortino Ratio', 0)),
                'max_drawdown': float(results['Max. Drawdown [%]']),
                'volatility': float(results.get('Volatility [%]', 0)),
                'win_rate': float(results.get('Win Rate [%]', 0)),
                'profit_factor': float(results.get('Profit Factor', 0)),
                'total_trades': int(results['# Trades']),
                'avg_trade_duration': str(results.get('Avg. Trade Duration', '')),
                'commission_rate': commission,
                'use_historical_signals': use_historical_signals,
                'synthetic_strategy': synthetic_strategy if not use_historical_signals else None,
                'created_at': datetime.now().isoformat()
            }
            
            # Get trade details
            trades = bt._results._trades
            if trades is not None and not trades.empty:
                trade_details = []
                for _, trade in trades.iterrows():
                    trade_details.append({
                        'entry_time': trade['EntryTime'].isoformat() if pd.notna(trade['EntryTime']) else None,
                        'exit_time': trade['ExitTime'].isoformat() if pd.notna(trade['ExitTime']) else None,
                        'entry_price': float(trade['EntryPrice']) if pd.notna(trade['EntryPrice']) else None,
                        'exit_price': float(trade['ExitPrice']) if pd.notna(trade['ExitPrice']) else None,
                        'size': float(trade['Size']) if pd.notna(trade['Size']) else None,
                        'pnl': float(trade['PnL']) if pd.notna(trade['PnL']) else None,
                        'return_pct': float(trade['ReturnPct']) if pd.notna(trade['ReturnPct']) else None,
                        'duration': str(trade['Duration']) if pd.notna(trade['Duration']) else None
                    })
                backtest_results['trades'] = trade_details
            else:
                backtest_results['trades'] = []
            
            # Get equity curve
            equity_curve = []
            for timestamp, equity in results._equity_curve.items():
                equity_curve.append({
                    'timestamp': timestamp.isoformat(),
                    'equity': float(equity)
                })
            backtest_results['equity_curve'] = equity_curve
            
            logger.info(f"Backtest completed: Return={results['Return [%]']:.2f}%, "
                       f"Sharpe={results.get('Sharpe Ratio', 0):.2f}, "
                       f"MaxDD={results['Max. Drawdown [%]']:.2f}%")
            
            return backtest_results
            
        except Exception as e:
            logger.error(f"Backtest failed: {e}")
            raise
    
    def save_backtest_results(self, results: Dict, backtest_id: Optional[str] = None) -> str:
        """
        Save backtest results to database
        
        Args:
            results: Backtest results dictionary
            backtest_id: Optional custom backtest ID
            
        Returns:
            Backtest ID
        """
        try:
            if backtest_id is None:
                backtest_id = f"backtest_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            with self.engine.connect() as conn:
                conn.execute(text("""
                    INSERT INTO backtest_results 
                    (backtest_id, start_date, end_date, initial_capital, final_capital,
                     total_return, sharpe_ratio, sortino_ratio, max_drawdown, win_rate,
                     profit_factor, total_trades, strategy_params, detailed_metrics,
                     equity_curve, trades)
                    VALUES (:backtest_id, :start_date, :end_date, :initial_capital, 
                            :final_capital, :total_return, :sharpe_ratio, :sortino_ratio,
                            :max_drawdown, :win_rate, :profit_factor, :total_trades,
                            :strategy_params, :detailed_metrics, :equity_curve, :trades)
                    ON CONFLICT (backtest_id) DO UPDATE SET
                        final_capital = EXCLUDED.final_capital,
                        total_return = EXCLUDED.total_return,
                        sharpe_ratio = EXCLUDED.sharpe_ratio,
                        sortino_ratio = EXCLUDED.sortino_ratio,
                        max_drawdown = EXCLUDED.max_drawdown,
                        win_rate = EXCLUDED.win_rate,
                        profit_factor = EXCLUDED.profit_factor,
                        total_trades = EXCLUDED.total_trades,
                        detailed_metrics = EXCLUDED.detailed_metrics,
                        equity_curve = EXCLUDED.equity_curve,
                        trades = EXCLUDED.trades,
                        created_at = NOW()
                """), {
                    'backtest_id': backtest_id,
                    'start_date': results['start_date'],
                    'end_date': results['end_date'],
                    'initial_capital': results['initial_capital'],
                    'final_capital': results['final_capital'],
                    'total_return': results['total_return'],
                    'sharpe_ratio': results['sharpe_ratio'],
                    'sortino_ratio': results['sortino_ratio'],
                    'max_drawdown': results['max_drawdown'],
                    'win_rate': results['win_rate'],
                    'profit_factor': results['profit_factor'],
                    'total_trades': results['total_trades'],
                    'strategy_params': json.dumps({
                        'use_historical_signals': results['use_historical_signals'],
                        'synthetic_strategy': results.get('synthetic_strategy'),
                        'commission_rate': results['commission_rate']
                    }),
                    'detailed_metrics': json.dumps(results),
                    'equity_curve': json.dumps(results['equity_curve']),
                    'trades': json.dumps(results['trades'])
                })
                conn.commit()
                
            logger.info(f"Saved backtest results with ID: {backtest_id}")
            return backtest_id
            
        except Exception as e:
            logger.error(f"Failed to save backtest results: {e}")
            raise
    
    def load_backtest_results(self, backtest_id: str) -> Optional[Dict]:
        """
        Load backtest results from database
        
        Args:
            backtest_id: Backtest ID to load
            
        Returns:
            Dictionary with backtest results or None
        """
        try:
            query = """
                SELECT detailed_metrics FROM backtest_results
                WHERE backtest_id = :backtest_id
            """
            
            result = self.engine.execute(text(query), {'backtest_id': backtest_id})
            row = result.fetchone()
            
            if row:
                return json.loads(row[0])
            else:
                logger.warning(f"Backtest {backtest_id} not found")
                return None
                
        except Exception as e:
            logger.error(f"Failed to load backtest results: {e}")
            return None
    
    def compare_strategies(self, start_date: datetime, end_date: datetime,
                          strategies: List[str] = None) -> pd.DataFrame:
        """
        Compare different strategies over the same period
        
        Args:
            start_date: Start date for comparison
            end_date: End date for comparison
            strategies: List of strategy types to compare
            
        Returns:
            DataFrame with comparison results
        """
        if strategies is None:
            strategies = ['hmm_simple', 'moving_average']
        
        comparison_results = []
        
        for strategy in strategies:
            try:
                logger.info(f"Running backtest for strategy: {strategy}")
                
                results = self.run_backtest(
                    start_date=start_date,
                    end_date=end_date,
                    use_historical_signals=False,
                    synthetic_strategy=strategy
                )
                
                comparison_results.append({
                    'strategy': strategy,
                    'total_return': results['total_return'],
                    'sharpe_ratio': results['sharpe_ratio'],
                    'max_drawdown': results['max_drawdown'],
                    'win_rate': results['win_rate'],
                    'total_trades': results['total_trades'],
                    'profit_factor': results['profit_factor']
                })
                
            except Exception as e:
                logger.error(f"Failed to run backtest for strategy {strategy}: {e}")
                continue
        
        if comparison_results:
            comparison_df = pd.DataFrame(comparison_results)
            comparison_df.set_index('strategy', inplace=True)
            return comparison_df
        else:
            return pd.DataFrame()

if __name__ == "__main__":
    backtester = HMMBacktester()
    
    # Run a sample backtest
    end_date = datetime.now()
    start_date = end_date - timedelta(days=30)  # Last 30 days
    
    try:
        results = backtester.run_backtest(
            start_date=start_date,
            end_date=end_date,
            use_historical_signals=True
        )
        
        backtest_id = backtester.save_backtest_results(results)
        print(f"Backtest completed and saved with ID: {backtest_id}")
        print(f"Total Return: {results['total_return']:.2f}%")
        print(f"Sharpe Ratio: {results['sharpe_ratio']:.2f}")
        print(f"Max Drawdown: {results['max_drawdown']:.2f}%")
        
    except Exception as e:
        print(f"Backtest failed: {e}")