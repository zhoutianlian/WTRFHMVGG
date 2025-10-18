"""
Portfolio router for the API.
Provides endpoints for portfolio state and execution orders.
"""

from datetime import datetime, timedelta
from typing import List, Optional
from fastapi import APIRouter, HTTPException, Depends, Query
from pydantic import BaseModel
import json
from sqlalchemy import text

from ...database.schema import get_engine

router = APIRouter()

class PortfolioState(BaseModel):
    timestamp: datetime
    total_equity: float
    cash_balance: float
    btc_holdings: float
    btc_value: float
    unrealized_pnl: float
    realized_pnl: float

class ExecutionOrder(BaseModel):
    id: int
    timestamp: datetime
    order_type: str
    side: str
    quantity: Optional[float]
    price: Optional[float]
    status: str
    executed_at: Optional[datetime]

def get_db_engine():
    return get_engine()

@router.get("/state/current")
async def get_current_portfolio_state(engine=Depends(get_db_engine)):
    """Get current portfolio state"""
    try:
        with engine.connect() as conn:
            result = conn.execute(text("""
                SELECT timestamp, total_equity, cash_balance, btc_holdings, 
                       btc_value, unrealized_pnl, realized_pnl, positions
                FROM portfolio_state
                ORDER BY timestamp DESC
                LIMIT 1
            """))
            
            row = result.fetchone()
            if not row:
                # Return default state if no data
                return {
                    "portfolio_state": {
                        "timestamp": datetime.now().isoformat(),
                        "total_equity": 100000.0,
                        "cash_balance": 100000.0,
                        "btc_holdings": 0.0,
                        "btc_value": 0.0,
                        "unrealized_pnl": 0.0,
                        "realized_pnl": 0.0,
                        "positions": []
                    }
                }
            
            positions = json.loads(row[7]) if row[7] else []
            
            return {
                "portfolio_state": {
                    "timestamp": row[0].isoformat(),
                    "total_equity": float(row[1]),
                    "cash_balance": float(row[2]),
                    "btc_holdings": float(row[3]),
                    "btc_value": float(row[4]),
                    "unrealized_pnl": float(row[5]),
                    "realized_pnl": float(row[6]),
                    "positions": positions
                }
            }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get portfolio state: {str(e)}")

@router.get("/state/history")
async def get_portfolio_history(
    days: int = Query(default=7, ge=1, le=90),
    limit: int = Query(default=100, ge=1, le=1000),
    engine=Depends(get_db_engine)
):
    """Get portfolio state history"""
    try:
        cutoff_time = datetime.now() - timedelta(days=days)
        
        with engine.connect() as conn:
            result = conn.execute(text("""
                SELECT timestamp, total_equity, cash_balance, btc_holdings, 
                       btc_value, unrealized_pnl, realized_pnl
                FROM portfolio_state
                WHERE timestamp >= :cutoff_time
                ORDER BY timestamp DESC
                LIMIT :limit
            """), {'cutoff_time': cutoff_time, 'limit': limit})
            
            history = []
            for row in result:
                history.append(PortfolioState(
                    timestamp=row[0],
                    total_equity=float(row[1]),
                    cash_balance=float(row[2]),
                    btc_holdings=float(row[3]),
                    btc_value=float(row[4]),
                    unrealized_pnl=float(row[5]),
                    realized_pnl=float(row[6])
                ))
            
            return {"history": history, "count": len(history)}
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get portfolio history: {str(e)}")

@router.get("/orders/recent")
async def get_recent_orders(
    hours: int = Query(default=24, ge=1, le=168),
    limit: int = Query(default=50, ge=1, le=200),
    status: Optional[str] = Query(default=None),
    engine=Depends(get_db_engine)
):
    """Get recent execution orders"""
    try:
        cutoff_time = datetime.now() - timedelta(hours=hours)
        
        query = """
            SELECT id, timestamp, order_type, side, quantity, price, 
                   status, executed_at, filled_quantity, average_fill_price
            FROM execution_orders
            WHERE timestamp >= :cutoff_time
        """
        params = {'cutoff_time': cutoff_time, 'limit': limit}
        
        if status:
            query += " AND status = :status"
            params['status'] = status
        
        query += " ORDER BY timestamp DESC LIMIT :limit"
        
        with engine.connect() as conn:
            result = conn.execute(text(query), params)
            
            orders = []
            for row in result:
                orders.append({
                    "id": row[0],
                    "timestamp": row[1].isoformat(),
                    "order_type": row[2],
                    "side": row[3],
                    "quantity": float(row[4]) if row[4] else None,
                    "price": float(row[5]) if row[5] else None,
                    "status": row[6],
                    "executed_at": row[7].isoformat() if row[7] else None,
                    "filled_quantity": float(row[8]) if row[8] else None,
                    "average_fill_price": float(row[9]) if row[9] else None
                })
            
            return {"orders": orders, "count": len(orders)}
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get recent orders: {str(e)}")

@router.get("/performance/metrics")
async def get_performance_metrics(
    days: int = Query(default=30, ge=1, le=365),
    engine=Depends(get_db_engine)
):
    """Get portfolio performance metrics"""
    try:
        cutoff_time = datetime.now() - timedelta(days=days)
        
        with engine.connect() as conn:
            # Get portfolio values over time
            result = conn.execute(text("""
                SELECT timestamp, total_equity, realized_pnl
                FROM portfolio_state
                WHERE timestamp >= :cutoff_time
                ORDER BY timestamp ASC
            """), {'cutoff_time': cutoff_time})
            
            equity_data = []
            realized_pnl_data = []
            
            for row in result:
                equity_data.append({
                    'timestamp': row[0].isoformat(),
                    'value': float(row[1])
                })
                realized_pnl_data.append({
                    'timestamp': row[0].isoformat(), 
                    'value': float(row[2])
                })
            
            if not equity_data:
                return {
                    "performance": {
                        "total_return": 0.0,
                        "max_drawdown": 0.0,
                        "volatility": 0.0,
                        "data_points": 0
                    }
                }
            
            # Calculate basic performance metrics
            initial_equity = equity_data[0]['value']
            final_equity = equity_data[-1]['value']
            total_return = (final_equity / initial_equity - 1) * 100
            
            # Calculate max drawdown
            peak = initial_equity
            max_drawdown = 0.0
            
            for point in equity_data:
                if point['value'] > peak:
                    peak = point['value']
                drawdown = (peak - point['value']) / peak * 100
                if drawdown > max_drawdown:
                    max_drawdown = drawdown
            
            # Calculate volatility (simplified)
            if len(equity_data) > 1:
                returns = []
                for i in range(1, len(equity_data)):
                    ret = (equity_data[i]['value'] / equity_data[i-1]['value'] - 1)
                    returns.append(ret)
                
                import statistics
                volatility = statistics.stdev(returns) * (365**0.5) * 100 if len(returns) > 1 else 0.0
            else:
                volatility = 0.0
            
            return {
                "performance": {
                    "period_days": days,
                    "initial_equity": initial_equity,
                    "final_equity": final_equity,
                    "total_return": total_return,
                    "max_drawdown": max_drawdown,
                    "volatility": volatility,
                    "data_points": len(equity_data)
                },
                "equity_curve": equity_data,
                "realized_pnl_curve": realized_pnl_data
            }
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get performance metrics: {str(e)}")