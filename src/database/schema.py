"""
Database schema and setup for the BTC quantitative trading system.
Uses TimescaleDB for efficient time-series data handling.
"""

import configparser
import logging
from pathlib import Path
from sqlalchemy import create_engine, text, Column, String, Float, DateTime, Integer, ForeignKey, Index, JSON
from sqlalchemy.orm import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
from datetime import datetime

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

Base = declarative_base()

# SQLAlchemy Model Classes for ORM usage
class RawData(Base):
    __tablename__ = 'raw_data'
    
    timestamp = Column(DateTime, primary_key=True)
    source = Column(String, primary_key=True)
    metric = Column(String, primary_key=True)
    value = Column(Float, nullable=False)
    meta_data = Column('metadata', JSON)
    created_at = Column(DateTime, default=datetime.utcnow)

class Features(Base):
    __tablename__ = 'features'
    
    timestamp = Column(DateTime, primary_key=True)
    feature_name = Column(String, primary_key=True)
    value = Column(Float, nullable=False)
    meta_data = Column('metadata', JSON)
    created_at = Column(DateTime, default=datetime.utcnow)

class FeatureMetadata(Base):
    __tablename__ = 'feature_metadata'
    
    feature_name = Column(String, primary_key=True)
    description = Column(String)
    data_type = Column(String)
    dependencies = Column(JSON)
    calculation_method = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow)

class ModelPredictions(Base):
    __tablename__ = 'model_predictions'
    
    timestamp = Column(DateTime, primary_key=True)
    model_version = Column(String, primary_key=True)
    prediction_type = Column(String, nullable=False)
    predicted_value = Column(Float)
    confidence_score = Column(Float)
    model_meta_data = Column('model_metadata', JSON)
    created_at = Column(DateTime, default=datetime.utcnow)

class RawSignals(Base):
    __tablename__ = 'raw_signals'
    
    id = Column(Integer, primary_key=True)
    timestamp = Column(DateTime, nullable=False)
    signal_type = Column(String, nullable=False)
    action = Column(String, nullable=False)
    strength = Column(Float)
    price_target = Column(Float)
    stop_loss = Column(Float)
    meta_data = Column('metadata', JSON)
    created_at = Column(DateTime, default=datetime.utcnow)

class ExecutionOrders(Base):
    __tablename__ = 'execution_orders'
    
    id = Column(Integer, primary_key=True)
    signal_id = Column(Integer, ForeignKey('raw_signals.id'))
    order_type = Column(String, nullable=False)
    quantity = Column(Float, nullable=False)
    price = Column(Float)
    status = Column(String, nullable=False)
    exchange_order_id = Column(String)
    executed_at = Column(DateTime)
    meta_data = Column('metadata', JSON)
    created_at = Column(DateTime, default=datetime.utcnow)

class ExperimentLogs(Base):
    __tablename__ = 'experiment_logs'
    
    id = Column(Integer, primary_key=True)
    experiment_name = Column(String, nullable=False)
    model_version = Column(String, nullable=False)
    hyperparameters = Column(JSON)
    metrics = Column(JSON)
    status = Column(String, nullable=False)
    start_time = Column(DateTime, nullable=False)
    end_time = Column(DateTime)
    notes = Column(String)

class BacktestResults(Base):
    __tablename__ = 'backtest_results'
    
    id = Column(Integer, primary_key=True)
    experiment_id = Column(Integer, ForeignKey('experiment_logs.id'))
    start_date = Column(DateTime, nullable=False)
    end_date = Column(DateTime, nullable=False)
    initial_capital = Column(Float, nullable=False)
    final_capital = Column(Float, nullable=False)
    total_return = Column(Float)
    sharpe_ratio = Column(Float)
    max_drawdown = Column(Float)
    win_rate = Column(Float)
    total_trades = Column(Integer)
    meta_data = Column('metadata', JSON)
    created_at = Column(DateTime, default=datetime.utcnow)

class PortfolioState(Base):
    __tablename__ = 'portfolio_state'
    
    timestamp = Column(DateTime, primary_key=True)
    cash_balance = Column(Float, nullable=False)
    btc_balance = Column(Float, nullable=False)
    total_value_usd = Column(Float, nullable=False)
    unrealized_pnl = Column(Float)
    realized_pnl = Column(Float)
    active_orders = Column(JSON)
    meta_data = Column('metadata', JSON)

class SystemHealth(Base):
    __tablename__ = 'system_health'
    
    timestamp = Column(DateTime, primary_key=True)
    component = Column(String, primary_key=True)
    status = Column(String, nullable=False)
    last_update = Column(DateTime, nullable=False)
    error_count = Column(Integer, default=0)
    performance_metrics = Column(JSON)
    notes = Column(String)

class PipelineStatus(Base):
    """Track pipeline runs and their status"""
    __tablename__ = 'pipeline_status'
    
    run_id = Column(Integer, primary_key=True, autoincrement=True)
    run_type = Column(String, nullable=False)  # 'full' or 'incremental'
    status = Column(String, nullable=False)    # 'running', 'completed', 'failed'
    start_time = Column(DateTime, nullable=False, default=datetime.utcnow)
    end_time = Column(DateTime)
    duration_seconds = Column(Float)
    records_processed = Column(Integer, default=0)
    features_updated = Column(JSON)  # List of feature names updated
    steps_completed = Column(JSON)   # Details of each step
    error_log = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)

class DataVersion(Base):
    """Track data versions for incremental updates"""
    __tablename__ = 'data_versions'
    
    data_type = Column(String, primary_key=True)  # 'glassnode', 'features', 'signals'
    last_timestamp = Column(DateTime, nullable=False)  # Latest data timestamp
    last_update = Column(DateTime, nullable=False, default=datetime.utcnow)  # When updated
    record_count = Column(Integer, default=0)
    source_info = Column(JSON)  # Additional source information
    checksum = Column(String)   # Data integrity check

def load_config():
    """Load database configuration from config.ini"""
    config = configparser.ConfigParser()
    config_path = Path(__file__).parent.parent.parent / 'config' / 'config.ini'
    config.read(config_path)
    
    db_config = config['database']
    return f"postgresql+psycopg2://{db_config['DB_USER']}:{db_config['DB_PASSWORD']}@{db_config['DB_HOST']}:{db_config['DB_PORT']}/{db_config['DB_NAME']}"

def get_engine():
    """Create and return SQLAlchemy engine"""
    db_url = load_config()
    return create_engine(db_url, pool_pre_ping=True, pool_size=10, max_overflow=20)

def get_session():
    """Create and return SQLAlchemy session"""
    engine = get_engine()
    Session = sessionmaker(bind=engine)
    return Session()

def setup_database():
    """
    Connects to the database and sets up the TimescaleDB extension and tables.
    """
    engine = get_engine()
    
    with engine.connect() as conn:
        try:
            # Skip TimescaleDB extension for now - will work with regular PostgreSQL
            logger.info("Setting up database without TimescaleDB extension...")
            # conn.execute(text("CREATE EXTENSION IF NOT EXISTS timescaledb CASCADE;"))
            # conn.commit()
            
            # Create raw_data table (hypertable)
            logger.info("Creating raw_data table...")
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS raw_data (
                    timestamp TIMESTAMPTZ NOT NULL,
                    source TEXT NOT NULL,
                    metric TEXT NOT NULL,
                    value DOUBLE PRECISION NOT NULL,
                    metadata JSONB,
                    created_at TIMESTAMPTZ DEFAULT NOW(),
                    PRIMARY KEY (timestamp, source, metric)
                );
            """))
            # Skip hypertable creation for now - regular table will work
            # conn.execute(text("""
            #     SELECT create_hypertable('raw_data', 'timestamp', 
            #         if_not_exists => TRUE,
            #         chunk_time_interval => INTERVAL '7 days'
            #     );
            # """))
            conn.commit()
            
            # Create features table (hypertable)
            logger.info("Creating features table...")
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS features (
                    timestamp TIMESTAMPTZ NOT NULL,
                    feature_name TEXT NOT NULL,
                    value DOUBLE PRECISION NOT NULL,
                    metadata JSONB,
                    created_at TIMESTAMPTZ DEFAULT NOW(),
                    PRIMARY KEY (timestamp, feature_name)
                );
            """))
            # Skip hypertable creation for features table
            # conn.execute(text("""
            #     SELECT create_hypertable('features', 'timestamp', 
            #         if_not_exists => TRUE,
            #         chunk_time_interval => INTERVAL '7 days'
            #     );
            # """))
            conn.commit()
            
            # Create feature_metadata table
            logger.info("Creating feature_metadata table...")
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS feature_metadata (
                    feature_name TEXT PRIMARY KEY,
                    dependencies TEXT[],
                    calculation_script TEXT,
                    description TEXT,
                    last_updated TIMESTAMPTZ,
                    version INTEGER DEFAULT 1,
                    active BOOLEAN DEFAULT TRUE
                );
            """))
            conn.commit()
            
            # Create model_predictions table (hypertable)
            logger.info("Creating model_predictions table...")
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS model_predictions (
                    id SERIAL,
                    timestamp TIMESTAMPTZ NOT NULL,
                    model_version TEXT NOT NULL,
                    prediction_state INTEGER NOT NULL,
                    state_probabilities JSONB,
                    confidence FLOAT,
                    features_used JSONB,
                    created_at TIMESTAMPTZ DEFAULT NOW(),
                    PRIMARY KEY (timestamp, model_version)
                );
            """))
            # Skip hypertable creation for model_predictions table
            # conn.execute(text("""
            #     SELECT create_hypertable('model_predictions', 'timestamp', 
            #         if_not_exists => TRUE,
            #         chunk_time_interval => INTERVAL '7 days'
            #     );
            # """))
            conn.commit()
            
            # Create raw_signals table
            logger.info("Creating raw_signals table...")
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS raw_signals (
                    id SERIAL PRIMARY KEY,
                    timestamp TIMESTAMPTZ NOT NULL,
                    signal TEXT NOT NULL,
                    source_prediction_id INTEGER,
                    confidence FLOAT,
                    rule_id TEXT,
                    metadata JSONB,
                    status TEXT DEFAULT 'pending',
                    status_reason TEXT,
                    created_at TIMESTAMPTZ DEFAULT NOW(),
                    updated_at TIMESTAMPTZ DEFAULT NOW()
                );
            """))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_raw_signals_timestamp ON raw_signals(timestamp DESC);"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_raw_signals_status ON raw_signals(status);"))
            conn.commit()
            
            # Create execution_orders table
            logger.info("Creating execution_orders table...")
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS execution_orders (
                    id SERIAL PRIMARY KEY,
                    signal_id INTEGER REFERENCES raw_signals(id),
                    timestamp TIMESTAMPTZ NOT NULL,
                    order_type TEXT NOT NULL,
                    side TEXT NOT NULL,
                    quantity DECIMAL(20, 8),
                    price DECIMAL(20, 8),
                    stop_loss DECIMAL(20, 8),
                    take_profit DECIMAL(20, 8),
                    status TEXT DEFAULT 'pending',
                    exchange_order_id TEXT,
                    filled_quantity DECIMAL(20, 8),
                    average_fill_price DECIMAL(20, 8),
                    commission DECIMAL(20, 8),
                    metadata JSONB,
                    created_at TIMESTAMPTZ DEFAULT NOW(),
                    executed_at TIMESTAMPTZ,
                    updated_at TIMESTAMPTZ DEFAULT NOW()
                );
            """))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_execution_orders_timestamp ON execution_orders(timestamp DESC);"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_execution_orders_status ON execution_orders(status);"))
            conn.commit()
            
            # Create experiment_logs table
            logger.info("Creating experiment_logs table...")
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS experiment_logs (
                    id SERIAL PRIMARY KEY,
                    trial_id TEXT UNIQUE NOT NULL,
                    start_time TIMESTAMPTZ NOT NULL,
                    end_time TIMESTAMPTZ,
                    hyperparameters JSONB NOT NULL,
                    evaluation_score FLOAT,
                    metrics JSONB,
                    git_commit TEXT,
                    model_path TEXT,
                    status TEXT DEFAULT 'running',
                    error_message TEXT,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
            """))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_experiment_logs_trial_id ON experiment_logs(trial_id);"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_experiment_logs_start_time ON experiment_logs(start_time DESC);"))
            conn.commit()
            
            # Create backtest_results table
            logger.info("Creating backtest_results table...")
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS backtest_results (
                    id SERIAL PRIMARY KEY,
                    backtest_id TEXT UNIQUE NOT NULL,
                    start_date DATE NOT NULL,
                    end_date DATE NOT NULL,
                    initial_capital DECIMAL(20, 8),
                    final_capital DECIMAL(20, 8),
                    total_return FLOAT,
                    sharpe_ratio FLOAT,
                    sortino_ratio FLOAT,
                    max_drawdown FLOAT,
                    win_rate FLOAT,
                    profit_factor FLOAT,
                    total_trades INTEGER,
                    strategy_params JSONB,
                    detailed_metrics JSONB,
                    equity_curve JSONB,
                    trades JSONB,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
            """))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_backtest_results_backtest_id ON backtest_results(backtest_id);"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_backtest_results_created_at ON backtest_results(created_at DESC);"))
            conn.commit()
            
            # Create portfolio_state table
            logger.info("Creating portfolio_state table...")
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS portfolio_state (
                    id SERIAL PRIMARY KEY,
                    timestamp TIMESTAMPTZ NOT NULL UNIQUE,
                    total_equity DECIMAL(20, 8),
                    cash_balance DECIMAL(20, 8),
                    btc_holdings DECIMAL(20, 8),
                    btc_value DECIMAL(20, 8),
                    unrealized_pnl DECIMAL(20, 8),
                    realized_pnl DECIMAL(20, 8),
                    positions JSONB,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
            """))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_portfolio_state_timestamp ON portfolio_state(timestamp DESC);"))
            conn.commit()
            
            # Create system_health table
            logger.info("Creating system_health table...")
            conn.execute(text("""
                CREATE TABLE IF NOT EXISTS system_health (
                    id SERIAL PRIMARY KEY,
                    timestamp TIMESTAMPTZ NOT NULL,
                    component TEXT NOT NULL,
                    status TEXT NOT NULL,
                    message TEXT,
                    metrics JSONB,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
            """))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_system_health_timestamp ON system_health(timestamp DESC);"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS idx_system_health_component ON system_health(component);"))
            conn.commit()
            
            logger.info("Database setup complete.")
            
        except Exception as e:
            logger.error(f"Error setting up database: {e}")
            raise

def create_indexes():
    """Create additional indexes for query optimization"""
    engine = get_engine()
    
    with engine.connect() as conn:
        try:
            # Composite indexes for common queries
            logger.info("Creating additional indexes...")
            
            # Index for querying latest features
            conn.execute(text("""
                CREATE INDEX IF NOT EXISTS idx_features_latest 
                ON features(feature_name, timestamp DESC);
            """))
            
            # Index for querying raw data by source and metric
            conn.execute(text("""
                CREATE INDEX IF NOT EXISTS idx_raw_data_source_metric 
                ON raw_data(source, metric, timestamp DESC);
            """))
            
            conn.commit()
            logger.info("Additional indexes created.")
            
        except Exception as e:
            logger.error(f"Error creating indexes: {e}")
            raise

if __name__ == "__main__":
    setup_database()
    create_indexes()