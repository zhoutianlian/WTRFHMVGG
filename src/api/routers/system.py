"""
System router for the API.
Provides endpoints for system health and monitoring.
"""

from datetime import datetime, timedelta
from typing import List, Optional
from fastapi import APIRouter, HTTPException, Depends, Query
from pydantic import BaseModel
import json
from sqlalchemy import text

from ...database.schema import get_engine

router = APIRouter()

class SystemHealth(BaseModel):
    component: str
    status: str
    message: Optional[str] = None
    timestamp: datetime

def get_db_engine():
    return get_engine()

@router.get("/health")
async def get_system_health(
    hours: int = Query(default=1, ge=1, le=24),
    engine=Depends(get_db_engine)
):
    """Get system health status"""
    try:
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        with engine.connect() as conn:
            result = conn.execute(text("""
                SELECT component, status, message, timestamp
                FROM system_health
                WHERE timestamp >= :cutoff_time
                ORDER BY timestamp DESC
            """), {'cutoff_time': cutoff_time})
            
            health_data = []
            for row in result:
                health_data.append(SystemHealth(
                    component=row[0],
                    status=row[1],
                    message=row[2],
                    timestamp=row[3]
                ))
            
            # Determine overall system status
            if not health_data:
                overall_status = "unknown"
            else:
                # Get latest status for each component
                latest_by_component = {}
                for health in health_data:
                    if health.component not in latest_by_component:
                        latest_by_component[health.component] = health.status
                
                if all(status == "healthy" for status in latest_by_component.values()):
                    overall_status = "healthy"
                elif any(status == "critical" for status in latest_by_component.values()):
                    overall_status = "critical"
                else:
                    overall_status = "warning"
            
            return {
                "overall_status": overall_status,
                "components": health_data,
                "last_updated": datetime.now().isoformat()
            }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get system health: {str(e)}")

@router.get("/metrics")
async def get_system_metrics(engine=Depends(get_db_engine)):
    """Get system-wide metrics and statistics"""
    try:
        with engine.connect() as conn:
            # Data freshness metrics
            data_freshness_result = conn.execute(text("""
                SELECT 
                    'raw_data' as table_name,
                    MAX(timestamp) as latest_timestamp,
                    COUNT(*) as total_records
                FROM raw_data
                UNION ALL
                SELECT 
                    'features' as table_name,
                    MAX(timestamp) as latest_timestamp,
                    COUNT(*) as total_records
                FROM features
                UNION ALL
                SELECT 
                    'model_predictions' as table_name,
                    MAX(timestamp) as latest_timestamp,
                    COUNT(*) as total_records
                FROM model_predictions
                UNION ALL
                SELECT 
                    'raw_signals' as table_name,
                    MAX(created_at) as latest_timestamp,
                    COUNT(*) as total_records
                FROM raw_signals
            """))
            
            data_metrics = []
            for row in data_freshness_result:
                data_metrics.append({
                    "table": row[0],
                    "latest_timestamp": row[1].isoformat() if row[1] else None,
                    "total_records": int(row[2])
                })
            
            # Signal processing metrics
            signal_metrics_result = conn.execute(text("""
                SELECT 
                    status,
                    COUNT(*) as count
                FROM raw_signals
                WHERE created_at >= NOW() - INTERVAL '24 hours'
                GROUP BY status
            """))
            
            signal_metrics = {}
            for row in signal_metrics_result:
                signal_metrics[row[0]] = int(row[1])
            
            # Model performance metrics
            model_metrics_result = conn.execute(text("""
                SELECT 
                    model_version,
                    COUNT(*) as prediction_count,
                    AVG(confidence) as avg_confidence
                FROM model_predictions
                WHERE timestamp >= NOW() - INTERVAL '24 hours'
                GROUP BY model_version
                ORDER BY prediction_count DESC
                LIMIT 5
            """))
            
            model_metrics = []
            for row in model_metrics_result:
                model_metrics.append({
                    "model_version": row[0],
                    "prediction_count": int(row[1]),
                    "avg_confidence": float(row[2]) if row[2] else 0.0
                })
            
            return {
                "data_metrics": data_metrics,
                "signal_processing": {
                    "last_24h": signal_metrics
                },
                "model_metrics": model_metrics,
                "collected_at": datetime.now().isoformat()
            }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get system metrics: {str(e)}")

@router.get("/experiments/recent")
async def get_recent_experiments(
    limit: int = Query(default=20, ge=1, le=100),
    engine=Depends(get_db_engine)
):
    """Get recent training experiments"""
    try:
        with engine.connect() as conn:
            result = conn.execute(text("""
                SELECT trial_id, start_time, end_time, evaluation_score, 
                       status, hyperparameters, metrics
                FROM experiment_logs
                ORDER BY start_time DESC
                LIMIT :limit
            """), {'limit': limit})
            
            experiments = []
            for row in result:
                hyperparams = json.loads(row[5]) if row[5] else {}
                metrics = json.loads(row[6]) if row[6] else {}
                
                experiments.append({
                    "trial_id": row[0],
                    "start_time": row[1].isoformat(),
                    "end_time": row[2].isoformat() if row[2] else None,
                    "evaluation_score": float(row[3]) if row[3] else None,
                    "status": row[4],
                    "hyperparameters": hyperparams,
                    "metrics": metrics
                })
            
            return {"experiments": experiments, "count": len(experiments)}
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get recent experiments: {str(e)}")

@router.post("/health/report")
async def report_health_status(
    component: str,
    status: str,
    message: Optional[str] = None,
    engine=Depends(get_db_engine)
):
    """Report health status for a system component"""
    try:
        if status not in ["healthy", "warning", "critical"]:
            raise HTTPException(status_code=400, detail="Status must be one of: healthy, warning, critical")
        
        with engine.connect() as conn:
            conn.execute(text("""
                INSERT INTO system_health (timestamp, component, status, message)
                VALUES (NOW(), :component, :status, :message)
            """), {
                'component': component,
                'status': status,
                'message': message
            })
            conn.commit()
            
        return {
            "message": f"Health status reported for {component}",
            "component": component,
            "status": status,
            "timestamp": datetime.now().isoformat()
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to report health status: {str(e)}")