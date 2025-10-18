"""
Signals router for the API.
Provides endpoints for accessing trading signals and predictions.
"""

from datetime import datetime, timedelta
from typing import List, Optional
from fastapi import APIRouter, HTTPException, Depends, Query
from pydantic import BaseModel
import json
from sqlalchemy import text

from ...database.schema import get_engine

router = APIRouter()

class SignalData(BaseModel):
    id: int
    timestamp: datetime
    signal: str
    confidence: float
    rule_id: Optional[str] = None
    status: str
    status_reason: Optional[str] = None

class PredictionData(BaseModel):
    timestamp: datetime
    model_version: str
    prediction_state: int
    state_name: str
    confidence: float
    state_probabilities: dict

def get_db_engine():
    return get_engine()

@router.get("/recent")
async def get_recent_signals(
    hours: int = Query(default=24, ge=1, le=168),
    limit: int = Query(default=100, ge=1, le=1000),
    status: Optional[str] = Query(default=None),
    engine=Depends(get_db_engine)
):
    """Get recent trading signals"""
    try:
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        query = """
            SELECT id, timestamp, signal, confidence, rule_id, status, status_reason
            FROM raw_signals
            WHERE timestamp >= :cutoff_time
        """
        params = {'cutoff_time': cutoff_time, 'limit': limit}
        
        if status:
            query += " AND status = :status"
            params['status'] = status
        
        query += " ORDER BY timestamp DESC LIMIT :limit"
        
        with engine.connect() as conn:
            result = conn.execute(text(query), params)
            
            signals = []
            for row in result:
                signals.append(SignalData(
                    id=row[0],
                    timestamp=row[1],
                    signal=row[2],
                    confidence=float(row[3]) if row[3] else 0.0,
                    rule_id=row[4],
                    status=row[5],
                    status_reason=row[6]
                ))
            
            return {"signals": signals, "count": len(signals)}
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get recent signals: {str(e)}")

@router.get("/latest")
async def get_latest_signal(engine=Depends(get_db_engine)):
    """Get the most recent trading signal"""
    try:
        with engine.connect() as conn:
            result = conn.execute(text("""
                SELECT id, timestamp, signal, confidence, rule_id, status, status_reason, metadata
                FROM raw_signals
                ORDER BY timestamp DESC
                LIMIT 1
            """))
            
            row = result.fetchone()
            if not row:
                return {"signal": None, "message": "No signals found"}
            
            metadata = json.loads(row[7]) if row[7] else {}
            
            return {
                "signal": {
                    "id": row[0],
                    "timestamp": row[1].isoformat(),
                    "signal": row[2],
                    "confidence": float(row[3]) if row[3] else 0.0,
                    "rule_id": row[4],
                    "status": row[5],
                    "status_reason": row[6],
                    "metadata": metadata
                }
            }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get latest signal: {str(e)}")

@router.get("/statistics")
async def get_signal_statistics(
    days: int = Query(default=30, ge=1, le=365),
    engine=Depends(get_db_engine)
):
    """Get signal generation statistics"""
    try:
        cutoff_time = datetime.now() - timedelta(days=days)
        
        with engine.connect() as conn:
            # Signal counts by type
            signal_counts_result = conn.execute(text("""
                SELECT signal, COUNT(*) as count
                FROM raw_signals
                WHERE timestamp >= :cutoff_time
                GROUP BY signal
                ORDER BY count DESC
            """), {'cutoff_time': cutoff_time})
            
            signal_counts = {row[0]: int(row[1]) for row in signal_counts_result}
            
            # Status counts
            status_counts_result = conn.execute(text("""
                SELECT status, COUNT(*) as count
                FROM raw_signals
                WHERE timestamp >= :cutoff_time
                GROUP BY status
                ORDER BY count DESC
            """), {'cutoff_time': cutoff_time})
            
            status_counts = {row[0]: int(row[1]) for row in status_counts_result}
            
            # Average confidence by signal type
            confidence_result = conn.execute(text("""
                SELECT signal, AVG(confidence) as avg_confidence, COUNT(*) as count
                FROM raw_signals
                WHERE timestamp >= :cutoff_time AND confidence IS NOT NULL
                GROUP BY signal
            """), {'cutoff_time': cutoff_time})
            
            confidence_stats = {}
            for row in confidence_result:
                confidence_stats[row[0]] = {
                    "avg_confidence": float(row[1]),
                    "count": int(row[2])
                }
            
            return {
                "period_days": days,
                "signal_counts": signal_counts,
                "status_counts": status_counts,
                "confidence_stats": confidence_stats,
                "total_signals": sum(signal_counts.values())
            }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get signal statistics: {str(e)}")

@router.get("/predictions/recent")
async def get_recent_predictions(
    hours: int = Query(default=24, ge=1, le=168),
    limit: int = Query(default=100, ge=1, le=1000),
    engine=Depends(get_db_engine)
):
    """Get recent model predictions"""
    try:
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        with engine.connect() as conn:
            result = conn.execute(text("""
                SELECT timestamp, model_version, prediction_state, 
                       state_probabilities, confidence
                FROM model_predictions
                WHERE timestamp >= :cutoff_time
                ORDER BY timestamp DESC
                LIMIT :limit
            """), {'cutoff_time': cutoff_time, 'limit': limit})
            
            predictions = []
            state_names = {0: 'bearish', 1: 'consolidation', 2: 'bullish'}
            
            for row in result:
                state_probs = json.loads(row[3]) if row[3] else {}
                
                predictions.append(PredictionData(
                    timestamp=row[0],
                    model_version=row[1],
                    prediction_state=row[2],
                    state_name=state_names.get(row[2], f'state_{row[2]}'),
                    confidence=float(row[4]) if row[4] else 0.0,
                    state_probabilities=state_probs
                ))
            
            return {"predictions": predictions, "count": len(predictions)}
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get recent predictions: {str(e)}")

@router.get("/predictions/latest")
async def get_latest_prediction(engine=Depends(get_db_engine)):
    """Get the most recent model prediction"""
    try:
        with engine.connect() as conn:
            result = conn.execute(text("""
                SELECT timestamp, model_version, prediction_state, 
                       state_probabilities, confidence, features_used
                FROM model_predictions
                ORDER BY timestamp DESC
                LIMIT 1
            """))
            
            row = result.fetchone()
            if not row:
                return {"prediction": None, "message": "No predictions found"}
            
            state_names = {0: 'bearish', 1: 'consolidation', 2: 'bullish'}
            state_probs = json.loads(row[3]) if row[3] else {}
            features_used = json.loads(row[5]) if row[5] else {}
            
            return {
                "prediction": {
                    "timestamp": row[0].isoformat(),
                    "model_version": row[1],
                    "prediction_state": row[2],
                    "state_name": state_names.get(row[2], f'state_{row[2]}'),
                    "confidence": float(row[4]) if row[4] else 0.0,
                    "state_probabilities": state_probs,
                    "features_used": features_used
                }
            }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get latest prediction: {str(e)}")