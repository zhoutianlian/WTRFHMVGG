"""
FastAPI main application for the BTC quantitative trading system dashboard.
Provides REST API endpoints for data access and dashboard functionality.
"""

import configparser
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any

from fastapi import FastAPI, HTTPException, Depends, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
from pydantic import BaseModel

from .routers import features, signals, backtest, portfolio, system, visualizations, fhmv, models
from ..database.schema import get_engine
from ..dashboard.websocket_manager import WebSocketManager
from ..dashboard.visualization_service import VisualizationService
from ..data_management import DatabaseManager, ConfigManager, BTCDataReader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Pydantic models for API responses
class StatusResponse(BaseModel):
    status: str
    timestamp: datetime
    version: str = "1.0.0"

class HealthCheckResponse(BaseModel):
    status: str
    database: str
    timestamp: datetime
    uptime: str

# Create FastAPI application
app = FastAPI(
    title="BTC Quantitative Trading Dashboard API",
    description="REST API for the BTC quantitative trading system dashboard",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:8080", "*"],  # Add your frontend URLs
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables for application state
app_start_time = datetime.now()

# WebSocket manager
websocket_manager = None

def load_config():
    """Load configuration from config.ini"""
    config = configparser.ConfigParser()
    config_path = Path(__file__).parent.parent.parent / 'config' / 'config.ini'
    config.read(config_path)
    return config

# Dependency to get database engine
def get_db_engine():
    """Dependency to get database engine"""
    return get_engine()

# Root endpoint
@app.get("/", response_model=StatusResponse)
async def read_root():
    """Root endpoint with API status"""
    return StatusResponse(
        status="operational",
        timestamp=datetime.now(),
        version="1.0.0"
    )

# Health check endpoint
@app.get("/health", response_model=HealthCheckResponse)
async def health_check(engine=Depends(get_db_engine)):
    """Health check endpoint"""
    try:
        # Test database connection
        with engine.connect() as conn:
            conn.execute("SELECT 1")
        
        db_status = "healthy"
    except Exception as e:
        logger.error(f"Database health check failed: {e}")
        db_status = "unhealthy"
    
    uptime = datetime.now() - app_start_time
    
    return HealthCheckResponse(
        status="healthy" if db_status == "healthy" else "degraded",
        database=db_status,
        timestamp=datetime.now(),
        uptime=str(uptime)
    )

# Include routers
app.include_router(features.router, prefix="/api/v1/features", tags=["features"])
app.include_router(signals.router, prefix="/api/v1/signals", tags=["signals"])
app.include_router(backtest.router, prefix="/api/v1/backtest", tags=["backtest"])
app.include_router(portfolio.router, prefix="/api/v1/portfolio", tags=["portfolio"])
app.include_router(system.router, prefix="/api/v1/system", tags=["system"])
app.include_router(visualizations.router, prefix="/api/v1/visualizations", tags=["visualizations"])
app.include_router(fhmv.router, prefix="/api/v1/fhmv", tags=["fhmv"])
app.include_router(models.router, prefix="/api/v1/models", tags=["models"])

# Include enhanced RPN demo router
try:
    from .routers.enhanced_rpn_demo import router as enhanced_rpn_router
    app.include_router(enhanced_rpn_router, prefix="/demo", tags=["demo"])
    logger.info("Enhanced RPN demo router loaded successfully")
except ImportError as e:
    logger.warning(f"Could not load enhanced RPN demo router: {e}")

# Mount static files for frontend assets
frontend_static_dir = Path(__file__).parent.parent.parent / "frontend" / "static"
if frontend_static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(frontend_static_dir)), name="static")
    logger.info(f"Static files mounted from: {frontend_static_dir}")
else:
    logger.warning(f"Static files directory not found: {frontend_static_dir}")

# Dashboard summary endpoint
@app.get("/api/v1/dashboard/summary")
async def get_dashboard_summary(engine=Depends(get_db_engine)):
    """Get summary data for the main dashboard"""
    try:
        from sqlalchemy import text
        
        with engine.connect() as conn:
            # Get latest price
            price_result = conn.execute(text("""
                SELECT value, timestamp FROM features
                WHERE feature_name = 'price_usd'
                ORDER BY timestamp DESC LIMIT 1
            """))
            price_row = price_result.fetchone()
            
            # Get latest prediction
            prediction_result = conn.execute(text("""
                SELECT prediction_state, confidence, timestamp FROM model_predictions
                ORDER BY timestamp DESC LIMIT 1
            """))
            prediction_row = prediction_result.fetchone()
            
            # Get latest signal
            signal_result = conn.execute(text("""
                SELECT signal, confidence, status, timestamp FROM raw_signals
                ORDER BY timestamp DESC LIMIT 1
            """))
            signal_row = signal_result.fetchone()
            
            # Get portfolio value
            portfolio_result = conn.execute(text("""
                SELECT total_equity, unrealized_pnl, realized_pnl FROM portfolio_state
                ORDER BY timestamp DESC LIMIT 1
            """))
            portfolio_row = portfolio_result.fetchone()
            
            # Get recent backtest performance
            backtest_result = conn.execute(text("""
                SELECT total_return, sharpe_ratio, max_drawdown FROM backtest_results
                ORDER BY created_at DESC LIMIT 1
            """))
            backtest_row = backtest_result.fetchone()
            
            # Get system health
            health_result = conn.execute(text("""
                SELECT component, status, message FROM system_health
                WHERE timestamp > NOW() - INTERVAL '1 hour'
                ORDER BY timestamp DESC
            """))
            health_rows = health_result.fetchall()
            
        # Build summary response
        summary = {
            "current_price": {
                "value": float(price_row[0]) if price_row else 0.0,
                "timestamp": price_row[1].isoformat() if price_row else None
            },
            "latest_prediction": {
                "state": int(prediction_row[0]) if prediction_row else None,
                "state_name": ["bearish", "consolidation", "bullish"][prediction_row[0]] if prediction_row and prediction_row[0] < 3 else "unknown",
                "confidence": float(prediction_row[1]) if prediction_row else 0.0,
                "timestamp": prediction_row[2].isoformat() if prediction_row else None
            },
            "active_signal": {
                "signal": signal_row[0] if signal_row else "NONE",
                "confidence": float(signal_row[1]) if signal_row else 0.0,
                "status": signal_row[2] if signal_row else "none",
                "timestamp": signal_row[3].isoformat() if signal_row else None
            },
            "portfolio": {
                "total_equity": float(portfolio_row[0]) if portfolio_row else 100000.0,
                "unrealized_pnl": float(portfolio_row[1]) if portfolio_row else 0.0,
                "realized_pnl": float(portfolio_row[2]) if portfolio_row else 0.0
            },
            "performance": {
                "total_return": float(backtest_row[0]) if backtest_row else 0.0,
                "sharpe_ratio": float(backtest_row[1]) if backtest_row else 0.0,
                "max_drawdown": float(backtest_row[2]) if backtest_row else 0.0
            },
            "system_status": {
                "overall": "healthy" if all(row[1] == 'healthy' for row in health_rows) else "warning",
                "components": [
                    {"name": row[0], "status": row[1], "message": row[2]}
                    for row in health_rows
                ] if health_rows else []
            },
            "last_updated": datetime.now().isoformat()
        }
        
        return summary
        
    except Exception as e:
        logger.error(f"Failed to get dashboard summary: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve dashboard data")

# WebSocket endpoints
@app.websocket("/ws/{channel}")
async def websocket_endpoint(websocket: WebSocket, channel: str):
    """WebSocket endpoint for real-time updates"""
    global websocket_manager
    
    if websocket_manager is None:
        await websocket.close(code=1000, reason="WebSocket service not initialized")
        return
    
    await websocket_manager.connect_client(websocket, channel)
    try:
        while True:
            # Keep connection alive and handle incoming messages
            data = await websocket.receive_text()
            
            # Handle client messages (ping, subscription changes, etc.)
            try:
                import json
                message = json.loads(data)
                
                if message.get("type") == "ping":
                    await websocket.send_text(json.dumps({
                        "type": "pong",
                        "timestamp": datetime.now().isoformat()
                    }))
                elif message.get("type") == "subscribe":
                    # Handle subscription changes if needed
                    pass
                    
            except json.JSONDecodeError:
                # Invalid JSON, ignore
                pass
                
    except WebSocketDisconnect:
        await websocket_manager.disconnect_client(websocket)
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        await websocket_manager.disconnect_client(websocket)

@app.get("/api/v1/websocket/status")
async def get_websocket_status():
    """Get WebSocket service status"""
    global websocket_manager
    
    if websocket_manager is None:
        return {
            "status": "not_initialized",
            "manager": None,
            "timestamp": datetime.now().isoformat()
        }
    
    return {
        "status": "operational",
        "manager": websocket_manager.get_status(),
        "timestamp": datetime.now().isoformat()
    }

# Error handlers
@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={
            "error": "Not Found",
            "message": "The requested resource was not found",
            "timestamp": datetime.now().isoformat()
        }
    )

@app.exception_handler(500)
async def internal_error_handler(request, exc):
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal Server Error",
            "message": "An internal server error occurred",
            "timestamp": datetime.now().isoformat()
        }
    )

# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize application on startup"""
    global websocket_manager
    
    logger.info("Starting BTC Quantitative Trading Dashboard API")
    logger.info(f"API documentation available at: http://localhost:8000/docs")
    
    # Initialize WebSocket manager
    try:
        # Initialize database components for WebSocket manager
        config_manager = ConfigManager('src/data_management/default_config.yaml')
        db_manager = DatabaseManager(config_manager.get_database_config())
        data_reader = BTCDataReader(db_manager, config_manager, logger)
        
        # Create visualization service for WebSocket manager
        viz_service = VisualizationService(
            db_manager=db_manager,
            data_reader=data_reader,
            cache_ttl=300
        )
        
        # Initialize WebSocket manager
        websocket_manager = WebSocketManager(viz_service)
        await websocket_manager.start()
        
        logger.info("WebSocket manager initialized successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize WebSocket manager: {e}")
        websocket_manager = None

# Shutdown event
@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on application shutdown"""
    global websocket_manager
    
    logger.info("Shutting down BTC Quantitative Trading Dashboard API")
    
    # Shutdown WebSocket manager
    if websocket_manager:
        try:
            await websocket_manager.stop()
            logger.info("WebSocket manager shutdown completed")
        except Exception as e:
            logger.error(f"Error shutting down WebSocket manager: {e}")

if __name__ == "__main__":
    # Load configuration
    config = load_config()
    
    # Run the API server
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # Enable auto-reload during development
        log_level="info"
    )