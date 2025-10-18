"""
FHMV router for the API.
Provides endpoints for FHMV model interactions, training, and regime analysis.
"""

from datetime import datetime, timedelta
from typing import List, Optional, Dict, Any
from fastapi import APIRouter, HTTPException, Depends, Query, BackgroundTasks
from pydantic import BaseModel
import json
import logging
from sqlalchemy import text

from ...database.schema import get_engine
from ...modeling.fhmv_trainer import FHMVTrainer
from ...modeling.fhmv_core_engine import FHMVCoreEngine
from ...signals.fhmv_signal_generator import FHMVSignalGenerator
from ...backtesting.fhmv_backtester import FHMVBacktester

router = APIRouter()
logger = logging.getLogger(__name__)

# Global trainer instance
fhmv_trainer = None

class FHMVSignalResponse(BaseModel):
    timestamp: datetime
    fhmv_regime: str
    regime_idx: int
    signal_action: str
    signal_type: str
    confidence: float
    strategy_name: str
    price_target: Optional[float] = None
    stop_loss: Optional[float] = None
    details: Dict[str, Any]

class FHMVRegimeData(BaseModel):
    timestamp: datetime
    regime_idx: int
    regime_name: str
    probability: float
    state_probabilities: List[float]

class TrainingRequest(BaseModel):
    feature_names: Optional[List[str]] = None
    limit: Optional[int] = None
    auto_deploy: bool = False

class BacktestRequest(BaseModel):
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    initial_capital: float = 100000.0
    feature_names: Optional[List[str]] = None

def get_db_engine():
    return get_engine()

def get_fhmv_trainer():
    global fhmv_trainer
    if fhmv_trainer is None:
        fhmv_trainer = FHMVTrainer()
    return fhmv_trainer

@router.get("/status")
async def get_fhmv_status():
    """Get FHMV system status"""
    try:
        trainer = get_fhmv_trainer()
        
        # Check if models are available
        model_status = "not_trained"
        latest_version = None
        
        try:
            fhmv_engine, signal_generator, metadata = trainer.load_model('latest')
            model_status = "ready"
            latest_version = metadata.get('version', 'unknown')
        except Exception:
            model_status = "not_available"
        
        return {
            "status": "operational",
            "model_status": model_status,
            "latest_version": latest_version,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error getting FHMV status: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get FHMV status: {str(e)}")

@router.post("/train")
async def train_fhmv_model(
    background_tasks: BackgroundTasks,
    request: TrainingRequest = TrainingRequest()
):
    """Start FHMV model training"""
    try:
        trainer = get_fhmv_trainer()
        
        # Start training in background
        background_tasks.add_task(
            _train_model_background, 
            trainer, 
            request.feature_names, 
            request.limit, 
            request.auto_deploy
        )
        
        return {
            "message": "FHMV training started",
            "status": "training_initiated",
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error starting FHMV training: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to start training: {str(e)}")

async def _train_model_background(trainer: FHMVTrainer, feature_names: Optional[List[str]], 
                                limit: Optional[int], auto_deploy: bool):
    """Background task for model training"""
    try:
        logger.info("Starting FHMV training in background")
        results = trainer.run_training(
            feature_names=feature_names,
            limit=limit,
            auto_deploy=auto_deploy
        )
        logger.info(f"FHMV training completed: {results}")
        
    except Exception as e:
        logger.error(f"Background training failed: {e}")

@router.get("/regime/current")
async def get_current_regime(engine=Depends(get_db_engine)):
    """Get current FHMV regime"""
    try:
        trainer = get_fhmv_trainer()
        
        # Load trained model
        try:
            fhmv_engine, signal_generator, metadata = trainer.load_model('latest')
        except Exception:
            raise HTTPException(status_code=404, detail="No trained FHMV model available")
        
        # Get latest features from database
        with engine.connect() as conn:
            result = conn.execute(text("""
                SELECT timestamp, feature_name, value
                FROM features
                WHERE timestamp >= NOW() - INTERVAL '1 hour'
                ORDER BY timestamp DESC
                LIMIT 1000
            """))
            
            if not result.rowcount:
                raise HTTPException(status_code=404, detail="No recent feature data available")
            
            # Convert to DataFrame format
            rows = result.fetchall()
            feature_data = {}
            latest_timestamp = None
            
            for row in rows:
                timestamp, feature_name, value = row
                if latest_timestamp is None:
                    latest_timestamp = timestamp
                
                if timestamp == latest_timestamp:
                    feature_data[feature_name] = float(value)
            
            if not feature_data:
                raise HTTPException(status_code=404, detail="No current feature data")
        
        # Create minimal DataFrame for inference (single row)
        import pandas as pd
        features_df = pd.DataFrame([feature_data], index=[latest_timestamp])
        
        # Prepare features for FHMV
        fhmv_features = trainer.prepare_fhmv_features(features_df)
        
        # Get regime prediction
        regime_sequence = fhmv_engine.get_most_likely_state_sequence(fhmv_features)
        regime_probs = fhmv_engine.get_state_probabilities(fhmv_features, smoothed=True)
        
        current_regime = int(regime_sequence[-1])
        current_probs = regime_probs[-1, :].tolist() if len(regime_probs) > 0 else []
        
        regime_names = {
            0: 'ST', 1: 'VT', 2: 'RC', 3: 'RHA', 4: 'HPEM', 5: 'AMB'
        }
        
        return FHMVRegimeData(
            timestamp=latest_timestamp,
            regime_idx=current_regime,
            regime_name=regime_names.get(current_regime, f'Unknown_{current_regime}'),
            probability=current_probs[current_regime] if current_regime < len(current_probs) else 0.0,
            state_probabilities=current_probs
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting current regime: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get current regime: {str(e)}")

@router.get("/regime/history")
async def get_regime_history(
    hours: int = Query(default=24, ge=1, le=168),
    limit: int = Query(default=100, ge=1, le=1000),
    engine=Depends(get_db_engine)
):
    """Get FHMV regime history"""
    try:
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        with engine.connect() as conn:
            result = conn.execute(text("""
                SELECT timestamp, prediction_state, state_probabilities, confidence
                FROM model_predictions
                WHERE timestamp >= :cutoff_time 
                  AND model_version LIKE '%fhmv%'
                ORDER BY timestamp DESC
                LIMIT :limit
            """), {'cutoff_time': cutoff_time, 'limit': limit})
            
            regime_history = []
            regime_names = {
                0: 'ST', 1: 'VT', 2: 'RC', 3: 'RHA', 4: 'HPEM', 5: 'AMB'
            }
            
            for row in result:
                timestamp, regime_idx, state_probs_json, confidence = row
                state_probs = json.loads(state_probs_json) if state_probs_json else []
                
                regime_history.append(FHMVRegimeData(
                    timestamp=timestamp,
                    regime_idx=regime_idx,
                    regime_name=regime_names.get(regime_idx, f'Unknown_{regime_idx}'),
                    probability=confidence or 0.0,
                    state_probabilities=state_probs
                ))
            
            return {
                "regime_history": regime_history,
                "count": len(regime_history),
                "period_hours": hours
            }
            
    except Exception as e:
        logger.error(f"Error getting regime history: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get regime history: {str(e)}")

@router.get("/signal/generate")
async def generate_fhmv_signal(engine=Depends(get_db_engine)):
    """Generate current FHMV trading signal"""
    try:
        trainer = get_fhmv_trainer()
        
        # Load trained model
        try:
            fhmv_engine, signal_generator, metadata = trainer.load_model('latest')
        except Exception:
            raise HTTPException(status_code=404, detail="No trained FHMV model available")
        
        # Get latest features (same logic as current regime)
        with engine.connect() as conn:
            result = conn.execute(text("""
                SELECT timestamp, feature_name, value
                FROM features
                WHERE timestamp >= NOW() - INTERVAL '2 hours'
                ORDER BY timestamp DESC
                LIMIT 2000
            """))
            
            if not result.rowcount:
                raise HTTPException(status_code=404, detail="No recent feature data available")
            
            # Convert to DataFrame format
            import pandas as pd
            rows = result.fetchall()
            feature_dict = {}
            
            for row in rows:
                timestamp, feature_name, value = row
                if timestamp not in feature_dict:
                    feature_dict[timestamp] = {}
                feature_dict[timestamp][feature_name] = float(value)
            
            # Create DataFrame
            features_df = pd.DataFrame.from_dict(feature_dict, orient='index')
            features_df.index = pd.to_datetime(features_df.index)
            features_df = features_df.sort_index()
            
            if features_df.empty:
                raise HTTPException(status_code=404, detail="No feature data available")
        
        # Prepare features for FHMV
        fhmv_features = trainer.prepare_fhmv_features(features_df)
        
        # Get regime prediction
        regime_sequence = fhmv_engine.get_most_likely_state_sequence(fhmv_features)
        regime_probs = fhmv_engine.get_state_probabilities(fhmv_features, smoothed=True)
        
        current_regime = int(regime_sequence[-1])
        current_probs = regime_probs[-1, :] if len(regime_probs) > 0 else None
        
        # Generate signal
        signal = signal_generator.generate_signal(
            fhmv_state_idx=current_regime,
            current_features=fhmv_features.iloc[-1],
            historical_features=fhmv_features,
            fhmv_state_probabilities=current_probs
        )
        
        return FHMVSignalResponse(**signal)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error generating FHMV signal: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to generate signal: {str(e)}")

@router.post("/backtest")
async def run_fhmv_backtest(
    background_tasks: BackgroundTasks,
    request: BacktestRequest = BacktestRequest()
):
    """Run FHMV backtesting"""
    try:
        trainer = get_fhmv_trainer()
        
        # Load trained model
        try:
            fhmv_engine, signal_generator, metadata = trainer.load_model('latest')
        except Exception:
            raise HTTPException(status_code=404, detail="No trained FHMV model available")
        
        # Start backtest in background
        background_tasks.add_task(
            _run_backtest_background,
            trainer,
            fhmv_engine,
            signal_generator,
            request
        )
        
        return {
            "message": "FHMV backtesting started",
            "status": "backtest_initiated",
            "timestamp": datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error starting FHMV backtest: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to start backtest: {str(e)}")

async def _run_backtest_background(trainer: FHMVTrainer, fhmv_engine: FHMVCoreEngine,
                                 signal_generator: FHMVSignalGenerator, request: BacktestRequest):
    """Background task for backtesting"""
    try:
        logger.info("Starting FHMV backtest in background")
        
        # Create backtester with custom config if provided
        config = trainer.config.copy()
        if request.initial_capital:
            config['backtesting']['initial_capital'] = request.initial_capital
        
        backtester = FHMVBacktester(config)
        
        # Load data for backtesting (simplified - in practice would load from DB)
        # For now, return placeholder
        logger.info("FHMV backtest completed")
        
    except Exception as e:
        logger.error(f"Background backtesting failed: {e}")

@router.get("/models/list")
async def list_fhmv_models():
    """List available FHMV model versions"""
    try:
        trainer = get_fhmv_trainer()
        
        model_base_dir = trainer.model_dir / 'fhmv_model'
        
        if not model_base_dir.exists():
            return {"models": [], "count": 0}
        
        models = []
        for version_dir in model_base_dir.iterdir():
            if version_dir.is_dir() and version_dir.name != 'latest':
                try:
                    metadata_path = version_dir / 'metadata.json'
                    if metadata_path.exists():
                        with open(metadata_path, 'r') as f:
                            metadata = json.load(f)
                        
                        models.append({
                            "version": version_dir.name,
                            "created_at": metadata.get('created_at'),
                            "metrics": metadata.get('evaluation_metrics', {}),
                            "path": str(version_dir)
                        })
                except Exception as e:
                    logger.warning(f"Error reading metadata for {version_dir}: {e}")
                    continue
        
        # Sort by creation time (most recent first)
        models.sort(key=lambda x: x.get('created_at', ''), reverse=True)
        
        return {
            "models": models,
            "count": len(models)
        }
        
    except Exception as e:
        logger.error(f"Error listing FHMV models: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list models: {str(e)}")

@router.get("/regime/statistics")
async def get_regime_statistics(
    days: int = Query(default=30, ge=1, le=365),
    engine=Depends(get_db_engine)
):
    """Get FHMV regime statistics"""
    try:
        cutoff_time = datetime.now() - timedelta(days=days)
        
        with engine.connect() as conn:
            # Regime distribution
            regime_counts_result = conn.execute(text("""
                SELECT prediction_state, COUNT(*) as count
                FROM model_predictions
                WHERE timestamp >= :cutoff_time
                  AND model_version LIKE '%fhmv%'
                GROUP BY prediction_state
                ORDER BY count DESC
            """), {'cutoff_time': cutoff_time})
            
            regime_names = {
                0: 'ST', 1: 'VT', 2: 'RC', 3: 'RHA', 4: 'HPEM', 5: 'AMB'
            }
            
            regime_counts = {}
            for row in regime_counts_result:
                regime_idx = row[0]
                count = int(row[1])
                regime_name = regime_names.get(regime_idx, f'Unknown_{regime_idx}')
                regime_counts[regime_name] = count
            
            # Average confidence by regime
            confidence_result = conn.execute(text("""
                SELECT prediction_state, AVG(confidence) as avg_confidence
                FROM model_predictions
                WHERE timestamp >= :cutoff_time
                  AND model_version LIKE '%fhmv%'
                  AND confidence IS NOT NULL
                GROUP BY prediction_state
            """), {'cutoff_time': cutoff_time})
            
            confidence_stats = {}
            for row in confidence_result:
                regime_idx = row[0]
                avg_conf = float(row[1])
                regime_name = regime_names.get(regime_idx, f'Unknown_{regime_idx}')
                confidence_stats[regime_name] = avg_conf
            
            return {
                "period_days": days,
                "regime_distribution": regime_counts,
                "confidence_by_regime": confidence_stats,
                "total_predictions": sum(regime_counts.values())
            }
            
    except Exception as e:
        logger.error(f"Error getting regime statistics: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get regime statistics: {str(e)}")
