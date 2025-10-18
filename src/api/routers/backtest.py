"""
Backtest router for the API.
Provides endpoints for backtesting results and analysis.
"""

from datetime import datetime, timedelta
from typing import List, Optional
from fastapi import APIRouter, HTTPException, Depends, Query
from pydantic import BaseModel
import json
from sqlalchemy import text

from ...database.schema import get_engine

router = APIRouter()

class BacktestSummary(BaseModel):
    backtest_id: str
    start_date: str
    end_date: str
    total_return: float
    sharpe_ratio: float
    max_drawdown: float
    total_trades: int
    created_at: datetime

def get_db_engine():
    return get_engine()

@router.get("/list")
async def list_backtests(
    limit: int = Query(default=50, ge=1, le=100),
    engine=Depends(get_db_engine)
):
    """Get list of available backtest results"""
    try:
        with engine.connect() as conn:
            result = conn.execute(text("""
                SELECT backtest_id, start_date, end_date, total_return, 
                       sharpe_ratio, max_drawdown, total_trades, created_at
                FROM backtest_results
                ORDER BY created_at DESC
                LIMIT :limit
            """), {'limit': limit})
            
            backtests = []
            for row in result:
                backtests.append(BacktestSummary(
                    backtest_id=row[0],
                    start_date=row[1],
                    end_date=row[2],
                    total_return=float(row[3]),
                    sharpe_ratio=float(row[4]) if row[4] else 0.0,
                    max_drawdown=float(row[5]),
                    total_trades=int(row[6]),
                    created_at=row[7]
                ))
            
            return {"backtests": backtests, "count": len(backtests)}
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list backtests: {str(e)}")

@router.get("/{backtest_id}")
async def get_backtest_details(
    backtest_id: str,
    engine=Depends(get_db_engine)
):
    """Get detailed backtest results"""
    try:
        with engine.connect() as conn:
            result = conn.execute(text("""
                SELECT detailed_metrics, equity_curve, trades, strategy_params
                FROM backtest_results
                WHERE backtest_id = :backtest_id
            """), {'backtest_id': backtest_id})
            
            row = result.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail=f"Backtest not found: {backtest_id}")
            
            detailed_metrics = json.loads(row[0]) if row[0] else {}
            equity_curve = json.loads(row[1]) if row[1] else []
            trades = json.loads(row[2]) if row[2] else []
            strategy_params = json.loads(row[3]) if row[3] else {}
            
            return {
                "backtest_id": backtest_id,
                "detailed_metrics": detailed_metrics,
                "equity_curve": equity_curve,
                "trades": trades,
                "strategy_params": strategy_params
            }
            
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get backtest details: {str(e)}")

@router.get("/{backtest_id}/equity_curve")
async def get_equity_curve(
    backtest_id: str,
    engine=Depends(get_db_engine)
):
    """Get equity curve data for charting"""
    try:
        with engine.connect() as conn:
            result = conn.execute(text("""
                SELECT equity_curve
                FROM backtest_results
                WHERE backtest_id = :backtest_id
            """), {'backtest_id': backtest_id})
            
            row = result.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail=f"Backtest not found: {backtest_id}")
            
            equity_curve = json.loads(row[0]) if row[0] else []
            
            return {
                "backtest_id": backtest_id,
                "equity_curve": equity_curve,
                "data_points": len(equity_curve)
            }
            
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get equity curve: {str(e)}")

@router.get("/{backtest_id}/trades")
async def get_backtest_trades(
    backtest_id: str,
    engine=Depends(get_db_engine)
):
    """Get trade details from backtest"""
    try:
        with engine.connect() as conn:
            result = conn.execute(text("""
                SELECT trades
                FROM backtest_results
                WHERE backtest_id = :backtest_id
            """), {'backtest_id': backtest_id})
            
            row = result.fetchone()
            if not row:
                raise HTTPException(status_code=404, detail=f"Backtest not found: {backtest_id}")
            
            trades = json.loads(row[0]) if row[0] else []
            
            return {
                "backtest_id": backtest_id,
                "trades": trades,
                "trade_count": len(trades)
            }
            
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get backtest trades: {str(e)}")

@router.get("/latest/performance")
async def get_latest_performance(engine=Depends(get_db_engine)):
    """Get performance metrics from the most recent backtest"""
    try:
        with engine.connect() as conn:
            result = conn.execute(text("""
                SELECT total_return, sharpe_ratio, sortino_ratio, max_drawdown,
                       win_rate, profit_factor, total_trades, created_at
                FROM backtest_results
                ORDER BY created_at DESC
                LIMIT 1
            """))
            
            row = result.fetchone()
            if not row:
                return {"performance": None, "message": "No backtest results found"}
            
            return {
                "performance": {
                    "total_return": float(row[0]),
                    "sharpe_ratio": float(row[1]) if row[1] else 0.0,
                    "sortino_ratio": float(row[2]) if row[2] else 0.0,
                    "max_drawdown": float(row[3]),
                    "win_rate": float(row[4]) if row[4] else 0.0,
                    "profit_factor": float(row[5]) if row[5] else 0.0,
                    "total_trades": int(row[6]),
                    "as_of": row[7].isoformat()
                }
            }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get latest performance: {str(e)}")