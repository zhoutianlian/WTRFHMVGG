"""
BTC Dashboard API Application
============================

FastAPI application for the BTC quantitative trading dashboard.
Provides REST endpoints and WebSocket connections for real-time dashboard functionality.
"""

import asyncio
import json
from datetime import datetime
from contextlib import asynccontextmanager
from typing import Dict, Any

from fastapi import FastAPI, HTTPException, Depends, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse, HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.exception_handlers import (
    request_validation_exception_handler,
    http_exception_handler
)
from fastapi.exceptions import RequestValidationError
import uvicorn
from pathlib import Path

# Custom JSON encoder for datetime objects
class CustomJSONEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, datetime):
            return obj.isoformat()
        return super().default(obj)

# Custom JSONResponse that handles datetime serialization
class CustomJSONResponse(JSONResponse):
    def render(self, content: Any) -> bytes:
        return json.dumps(
            content, 
            cls=CustomJSONEncoder,
            ensure_ascii=False, 
            allow_nan=False, 
            indent=None, 
            separators=(",", ":")
        ).encode("utf-8")

# Import dependencies and models
from .dependencies.database import get_database_manager
from .dependencies.logging import log_request, get_request_logger
from .dependencies.auth import get_current_user
from .models.responses import ErrorResponse, APIInfoResponse, BaseResponse, ResponseStatus

# Import routers
from .routes.dashboard import router as dashboard_router
from .routes.features import router as features_router
# Temporarily disable problematic routers until imports are fixed  
# from .routes.charts import router as charts_router
# from .routes.websocket import router as websocket_router

# Import core services
from ..dashboard.core.manager import DashboardManager
from ..utils.logging import get_logger

# Global variables
dashboard_manager: DashboardManager = None
logger = get_logger('api')

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management"""
    # Startup
    global dashboard_manager
    
    logger.info("🚀 Starting BTC Dashboard API")
    
    try:
        # Initialize dashboard manager
        dashboard_manager = DashboardManager()
        init_result = await dashboard_manager.initialize()
        
        if not init_result['success']:
            logger.error(f"❌ Dashboard manager initialization failed: {init_result.get('error')}")
            raise Exception("Dashboard initialization failed")
        
        logger.info(f"✅ Dashboard manager initialized in {init_result['duration_ms']:.2f}ms")
        
        # Store in app state for access in routes
        app.state.dashboard_manager = dashboard_manager
        
        logger.info("🌐 API server ready for connections")
        
    except Exception as e:
        logger.error(f"❌ Startup failed: {str(e)}")
        raise
    
    yield
    
    # Shutdown
    logger.info("🛑 Shutting down BTC Dashboard API")
    
    if dashboard_manager:
        try:
            await dashboard_manager.shutdown()
            logger.info("✅ Dashboard manager shutdown completed")
        except Exception as e:
            logger.error(f"❌ Error during shutdown: {str(e)}")
    
    logger.info("👋 API server shutdown completed")

# Create FastAPI application
app = FastAPI(
    title="BTC Dashboard API",
    description="REST API for the BTC quantitative trading dashboard system",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan,
    # Custom OpenAPI schema
    openapi_tags=[
        {
            "name": "dashboard",
            "description": "Main dashboard operations and data aggregation"
        },
        {
            "name": "features", 
            "description": "Feature data access and management"
        },
        {
            "name": "charts",
            "description": "Chart generation and visualization data"
        },
        {
            "name": "websocket",
            "description": "Real-time WebSocket connections and subscriptions"
        },
        {
            "name": "system",
            "description": "System health, metrics, and administrative operations"
        }
    ]
)

# Configure templates and static files
BASE_DIR = Path(__file__).parent.parent
TEMPLATES_DIR = BASE_DIR / "dashboard" / "frontend" / "templates"
STATIC_DIR = BASE_DIR / "dashboard" / "frontend" / "static"

# Also check for frontend directory at project root
FRONTEND_DIR = BASE_DIR.parent / "frontend"
if FRONTEND_DIR.exists():
    FRONTEND_TEMPLATES_DIR = FRONTEND_DIR / "templates"
    FRONTEND_STATIC_DIR = FRONTEND_DIR / "static"
    
    # Mount frontend static files
    if FRONTEND_STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(FRONTEND_STATIC_DIR)), name="static")
        logger.info(f"✅ Mounted frontend static files from {FRONTEND_STATIC_DIR}")
    
    # Use frontend templates directory
    if FRONTEND_TEMPLATES_DIR.exists():
        templates = Jinja2Templates(directory=str(FRONTEND_TEMPLATES_DIR))
        logger.info(f"✅ Using frontend templates from {FRONTEND_TEMPLATES_DIR}")
    else:
        templates = Jinja2Templates(directory=str(TEMPLATES_DIR)) if TEMPLATES_DIR.exists() else None
else:
    # Mount static files if directory exists (fallback)
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    # Configure Jinja2 templates (fallback)
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR)) if TEMPLATES_DIR.exists() else None

# Mount visualizations directory as static files
VISUALIZATIONS_DIR = BASE_DIR.parent / "visualizations"
if VISUALIZATIONS_DIR.exists():
    app.mount("/visualizations", StaticFiles(directory=str(VISUALIZATIONS_DIR)), name="visualizations")

# Middleware configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",  # React dev server
        "http://localhost:8080",  # Alternative dev port
        "http://localhost:5000",  # Flask dev server
        "http://127.0.0.1:3000",
        "http://127.0.0.1:8080",
        "http://127.0.0.1:5000",
        # Add production domains here
        # "https://yourdomain.com"
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID", "X-Processing-Time"]
)

app.add_middleware(
    TrustedHostMiddleware,
    allowed_hosts=["localhost", "127.0.0.1", "*.localhost"]
)

# Custom middleware for request logging and timing
@app.middleware("http")
async def request_timing_middleware(request: Request, call_next):
    """Add request timing and logging"""
    start_time = datetime.now()
    
    # Generate request ID
    request_id = f"req_{int(start_time.timestamp() * 1000)}"
    request.state.request_id = request_id
    
    # Log incoming request
    logger.info(
        f"📥 {request.method} {request.url.path}",
        extra={
            'category': 'api',
            'component': 'middleware',
            'method': request.method,
            'path': request.url.path,
            'request_id': request_id,
            'client_ip': request.client.host if request.client else 'unknown'
        }
    )
    
    try:
        # Process request
        response = await call_next(request)
        
        # Calculate processing time
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        # Add custom headers
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Processing-Time"] = f"{processing_time:.2f}ms"
        
        # Log response
        logger.info(
            f"📤 {request.method} {request.url.path} - {response.status_code}",
            extra={
                'category': 'api',
                'component': 'middleware',
                'method': request.method,
                'path': request.url.path,
                'status_code': response.status_code,
                'processing_time_ms': processing_time,
                'request_id': request_id
            }
        )
        
        return response
        
    except Exception as e:
        processing_time = (datetime.now() - start_time).total_seconds() * 1000
        
        logger.error(
            f"❌ {request.method} {request.url.path} - Error: {str(e)}",
            extra={
                'category': 'api',
                'component': 'middleware',
                'method': request.method,
                'path': request.url.path,
                'processing_time_ms': processing_time,
                'request_id': request_id,
                'error': str(e)
            }
        )
        
        # Re-raise the exception
        raise

# Exception handlers
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle request validation errors"""
    request_id = getattr(request.state, 'request_id', 'unknown')
    
    logger.warning(
        f"📋 Validation error for {request.method} {request.url.path}",
        extra={
            'category': 'api',
            'component': 'validation',
            'request_id': request_id,
            'errors': exc.errors()
        }
    )
    
    return CustomJSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=ErrorResponse(
            status=ResponseStatus.ERROR,
            message="Request validation failed",
            error_code="VALIDATION_ERROR",
            error_details={
                "errors": exc.errors(),
                "body": exc.body
            },
            request_id=request_id,
            suggestions=[
                "Check the request body format",
                "Ensure all required fields are provided",
                "Verify field types and constraints"
            ]
        ).dict()
    )

@app.exception_handler(HTTPException)
async def http_exception_handler_custom(request: Request, exc: HTTPException):
    """Handle HTTP exceptions"""
    request_id = getattr(request.state, 'request_id', 'unknown')
    
    logger.error(
        f"🚨 HTTP error {exc.status_code} for {request.method} {request.url.path}: {exc.detail}",
        extra={
            'category': 'api',
            'component': 'http_handler',
            'request_id': request_id,
            'status_code': exc.status_code,
            'detail': exc.detail
        }
    )
    
    return CustomJSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            status=ResponseStatus.ERROR,
            message=str(exc.detail),
            error_code=f"HTTP_{exc.status_code}",
            request_id=request_id
        ).dict()
    )

@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle unexpected exceptions"""
    request_id = getattr(request.state, 'request_id', 'unknown')
    
    logger.error(
        f"💥 Unexpected error for {request.method} {request.url.path}: {str(exc)}",
        extra={
            'category': 'api',
            'component': 'error_handler',
            'request_id': request_id,
            'error': str(exc),
            'error_type': type(exc).__name__
        }
    )
    
    return CustomJSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            status=ResponseStatus.ERROR,
            message="An internal server error occurred",
            error_code="INTERNAL_ERROR",
            request_id=request_id,
            suggestions=[
                "Try again in a few moments",
                "Check if all required services are running",
                "Contact support if the problem persists"
            ]
        ).dict()
    )

# Root endpoints
@app.get("/", tags=["system"])
async def get_dashboard_or_api_info(request: Request):
    """Serve dashboard HTML or API info based on request"""
    # Check if request is from browser (HTML request)
    accept_header = request.headers.get("accept", "")
    
    # If browser request and templates available, serve dashboard
    if "text/html" in accept_header and templates and (TEMPLATES_DIR / "dashboard.html").exists():
        try:
            return templates.TemplateResponse(
                "dashboard.html", 
                {"request": request}
            )
        except Exception as e:
            logger.error(f"Failed to render dashboard template: {e}")
            # Fall back to API info if template fails
    
    # Otherwise return API info as JSON
    return APIInfoResponse(
        status=ResponseStatus.SUCCESS,
        name="BTC Dashboard API",
        version="2.0.0",
        description="REST API for BTC quantitative trading dashboard with real-time updates",
        endpoints={
            "dashboard": ["/api/v1/dashboard", "/api/v1/dashboard/summary"],
            "features": ["/api/v1/features", "/api/v1/features/data", "/api/v1/features/list"],
            "charts": ["/api/v1/charts/category/{category}", "/api/v1/charts/batch"],
            "websocket": ["/ws/{channel}", "/api/v1/websocket/status"],
            "system": ["/health", "/metrics", "/api/v1/system/status"]
        },
        websocket_channels=["dashboard", "features", "charts", "system"],
        rate_limits={
            "per_minute": 1000,
            "per_hour": 10000,
            "websocket_connections": 100
        },
        documentation_url="/docs"
    )

# Visualization routes
@app.get("/features/rpn", response_class=HTMLResponse, tags=["dashboard"])
async def get_rpn_features(request: Request):
    """Serve dynamic RPN features page with database integration"""
    try:
        # Create dynamic RPN page with database connectivity
        rpn_page_html = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>🎯 RPN Analysis - Live Data</title>
            <link rel="preconnect" href="https://fonts.googleapis.com">
            <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
            <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
            <script src="https://cdn.jsdelivr.net/npm/plotly.js@2.26.0/dist/plotly.min.js"></script>
            <script src="https://cdn.jsdelivr.net/npm/axios@1.4.0/dist/axios.min.js"></script>
            <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/flatpickr/dist/flatpickr.min.css">
            <script src="https://cdn.jsdelivr.net/npm/flatpickr"></script>
            <style>
                * {{
                    box-sizing: border-box;
                }}
                
                body {{
                    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Roboto', 'SF Pro Display', sans-serif;
                    background: linear-gradient(135deg, #0A0E27 0%, #141B35 100%);
                    color: #E4E7EB;
                    margin: 0;
                    padding: 20px;
                    min-height: 100vh;
                    font-weight: 400;
                    line-height: 1.5;
                    overflow-x: hidden;
                }}
                .container {{
                    max-width: 1400px;
                    margin: 0 auto;
                    position: relative;
                }}
                h1 {{
                    text-align: center;
                    color: #00D4FF;
                    margin-bottom: 40px;
                    font-size: 2.5rem;
                    font-weight: 700;
                    background: linear-gradient(135deg, #00D4FF 0%, #7B61FF 100%);
                    -webkit-background-clip: text;
                    -webkit-text-fill-color: transparent;
                    background-clip: text;
                    text-shadow: 0 0 30px rgba(0, 212, 255, 0.3);
                    position: relative;
                }}
                .controls {{
                    display: flex;
                    gap: 20px;
                    padding: 20px;
                    background: rgba(20, 27, 53, 0.8);
                    border: 1px solid rgba(0, 212, 255, 0.2);
                    border-radius: 12px;
                    margin-bottom: 30px;
                    backdrop-filter: blur(10px);
                    box-shadow: 0 8px 32px rgba(0, 212, 255, 0.1);
                    transition: all 0.3s ease;
                }}
                
                .controls:hover {{
                    border-color: rgba(0, 212, 255, 0.4);
                    box-shadow: 0 8px 32px rgba(0, 212, 255, 0.2);
                }}
                .control-group {{
                    display: flex;
                    align-items: center;
                    gap: 10px;
                }}
                select, button {{
                    background: rgba(26, 31, 58, 0.8);
                    border: 1px solid rgba(75, 85, 99, 0.3);
                    color: #E4E7EB;
                    padding: 12px 16px;
                    border-radius: 8px;
                    cursor: pointer;
                    font-family: 'Inter', sans-serif;
                    font-weight: 500;
                    font-size: 14px;
                    transition: all 0.2s ease;
                    backdrop-filter: blur(10px);
                }}
                
                select:hover, button:hover {{
                    background: rgba(0, 212, 255, 0.1);
                    border-color: rgba(0, 212, 255, 0.4);
                    transform: translateY(-1px);
                    box-shadow: 0 4px 12px rgba(0, 212, 255, 0.2);
                }}
                
                button:active {{
                    transform: translateY(0);
                }}
                #customDateRange {{
                    background: #21262d;
                    border: 1px solid #30363d;
                    color: #f0f6fc;
                    padding: 8px 12px;
                    border-radius: 6px;
                    min-width: 200px;
                    cursor: pointer;
                }}
                #customDateRange:hover {{
                    border-color: #58a6ff;
                }}
                .flatpickr-calendar {{
                    background: #161b22 !important;
                    border: 1px solid #30363d !important;
                }}
                .flatpickr-day {{
                    color: #f0f6fc !important;
                }}
                .flatpickr-day.selected {{
                    background: #58a6ff !important;
                }}
                #rpnChart {{
                    min-height: 900px;
                    width: 100%;
                    background: rgba(20, 27, 53, 0.6);
                    border: 1px solid rgba(0, 212, 255, 0.1);
                    border-radius: 16px;
                    padding: 20px;
                    backdrop-filter: blur(20px);
                    box-shadow: 0 20px 40px rgba(0, 0, 0, 0.3), inset 0 1px 0 rgba(255, 255, 255, 0.1);
                    position: relative;
                    overflow: hidden;
                }}
                
                #rpnChart::before {{
                    content: '';
                    position: absolute;
                    top: 0;
                    left: 0;
                    right: 0;
                    height: 1px;
                    background: linear-gradient(90deg, transparent 0%, #00D4FF 50%, transparent 100%);
                    opacity: 0.6;
                }}
                .loading {{
                    text-align: center;
                    padding: 50px;
                    color: #58a6ff;
                }}
                .error {{
                    text-align: center;
                    padding: 50px;
                    color: #f85149;
                    background: #161b22;
                    border-radius: 8px;
                    margin: 20px 0;
                }}
                .info-panel {{
                    background: #161b22;
                    border: 1px solid #21262d;
                    border-radius: 8px;
                    padding: 20px;
                    margin-top: 20px;
                }}
                .info-grid {{
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                    gap: 15px;
                    margin-top: 15px;
                }}
                .info-item {{
                    display: flex;
                    justify-content: space-between;
                }}
                .info-label {{
                    color: #8b949e;
                }}
                .breadcrumb {{
                    margin-bottom: 20px;
                }}
                .breadcrumb a {{
                    color: #58a6ff;
                    text-decoration: none;
                }}
                .breadcrumb a:hover {{
                    text-decoration: underline;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="breadcrumb">
                    <a href="/">Dashboard</a> › <a href="/features">Features</a> › RPN Analysis
                </div>
                
                <h1>🎯 RPN Analysis - Live Database Data</h1>
                
                <!-- Visual indicator for live data -->
                <div style="text-align: center; margin-bottom: 20px; padding: 10px; background: rgba(0, 212, 255, 0.1); border: 1px solid rgba(0, 212, 255, 0.3); border-radius: 8px;">
                    <span style="color: #00D4FF; font-weight: 600;">📊 LIVE DATA</span> | 
                    <span style="color: #00F5A0;">✅ Interactive Charts</span> | 
                    <span style="color: #E4E7EB;">🔄 Real-time Database Connection</span> |
                    <span style="color: #FFB800;" id="dataStatus">Loading...</span>
                </div>
                
                <div class="controls">
                    <div class="control-group">
                        <label for="timeRange">Quick Select:</label>
                        <select id="timeRange">
                            <option value="24h">24 Hours</option>
                            <option value="7d">7 Days</option>
                            <option value="30d">30 Days</option>
                            <option value="90d">90 Days</option>
                            <option value="1y">1 Year</option>
                            <option value="all" selected>All Data</option>
                        </select>
                    </div>
                    
                    <div class="control-group">
                        <label for="customDateRange">Custom Range:</label>
                        <input type="text" id="customDateRange" placeholder="Select custom date range..." readonly>
                    </div>
                    
                    <div class="control-group">
                        <button id="refreshBtn">🔄 Refresh</button>
                    </div>
                </div>

                <div id="loadingDiv" class="loading">
                    Loading RPN data from database...
                </div>

                <div id="errorDiv" class="error" style="display: none;">
                    <h3>Error Loading Data</h3>
                    <p id="errorMessage"></p>
                    <button onclick="loadRPNData()">Retry</button>
                </div>

                <div id="rpnChart"></div>

                <div class="info-panel">
                    <h3>Database Information</h3>
                    <div class="info-grid">
                        <div class="info-item">
                            <span class="info-label">Source:</span>
                            <span id="dataSource">btc_features_rpn table</span>
                        </div>
                        <div class="info-item">
                            <span class="info-label">Records:</span>
                            <span id="recordCount">--</span>
                        </div>
                        <div class="info-item">
                            <span class="info-label">Time Range:</span>
                            <span id="timeRangeInfo">--</span>
                        </div>
                        <div class="info-item">
                            <span class="info-label">Last Updated:</span>
                            <span id="lastUpdated">--</span>
                        </div>
                    </div>
                </div>
            </div>

            <script>
                let currentTimeRange = 'all';
                let customDatePicker = null;
                let isCustomRange = false;

                async function loadRPNData(force = false) {{
                    showLoading();
                    hideError();

                    try {{
                        let response;
                        
                        // Validate current time range
                        if (!currentTimeRange || currentTimeRange.trim() === '') {{
                            throw new Error('Invalid time range selection');
                        }}
                        
                        if (isCustomRange && currentTimeRange.startsWith('custom:')) {{
                            // Handle custom date range
                            const dates = currentTimeRange.split(':');
                            if (dates.length !== 3 || !dates[1] || !dates[2]) {{
                                throw new Error('Invalid custom date range format');
                            }}
                            
                            const startDate = dates[1];
                            const endDate = dates[2];
                            
                            // Validate date format
                            if (!isValidDateString(startDate) || !isValidDateString(endDate)) {{
                                throw new Error('Invalid date format in custom range');
                            }}
                            
                            response = await axios.post('/api/v1/visualizations/rpn/custom-range', {{
                                start_date: startDate,
                                end_date: endDate,
                                use_cache: !force
                            }}, {{
                                timeout: 30000,  // 30 second timeout
                                headers: {{
                                    'Content-Type': 'application/json'
                                }}
                            }});
                        }} else {{
                            // Handle preset time ranges
                            const validRanges = ['24h', '7d', '30d', '90d', '1y', 'all'];
                            if (!validRanges.includes(currentTimeRange)) {{
                                throw new Error(`Invalid time range: ${{currentTimeRange}}`);
                            }}
                            
                            const url = `/api/v1/visualizations/rpn/live?time_window=${{currentTimeRange}}&use_cache=${{!force}}`;
                            response = await axios.get(url, {{
                                timeout: 30000,  // 30 second timeout
                                headers: {{
                                    'Accept': 'application/json'
                                }}
                            }});
                        }}
                        
                        // Validate HTTP response
                        if (!response || response.status !== 200) {{
                            throw new Error(`HTTP error: ${{response?.status || 'Unknown'}} - ${{response?.statusText || 'Request failed'}}`);
                        }}
                        
                        // Validate response has data
                        if (!response.data) {{
                            throw new Error('Empty response received from server');
                        }}
                        
                        if (response.data.status === 'error') {{
                            throw new Error(response.data.message);
                        }}

                        // Validate response data structure
                        if (!response.data || !response.data.data || !response.data.layout) {{
                            throw new Error('Invalid chart data structure received from API');
                        }}

                        // Validate that we have data to display
                        if (!Array.isArray(response.data.data) || response.data.data.length === 0) {{
                            throw new Error('No chart data received from API');
                        }}

                        // Validate Plotly.js library is available
                        if (typeof Plotly === 'undefined') {{
                            throw new Error('Plotly.js library not loaded. Please refresh the page and try again.');
                        }}
                        
                        // Ensure DOM is ready and chart container exists
                        const chartContainer = document.getElementById('rpnChart');
                        if (!chartContainer) {{
                            throw new Error('Chart container element not found. DOM may not be ready.');
                        }}
                        
                        // Validate container is visible and has dimensions
                        if (chartContainer.offsetWidth === 0 || chartContainer.offsetHeight === 0) {{
                            console.warn('Chart container has zero dimensions, setting minimum size');
                            chartContainer.style.minHeight = '600px';
                            chartContainer.style.minWidth = '100%';
                        }}

                        try {{
                            // Clear any existing chart first
                            Plotly.purge('rpnChart');
                            
                            // Create simplified, reliable Plotly configuration
                            const plotConfig = {{
                                displayModeBar: true,
                                displaylogo: false,
                                responsive: true,
                                modeBarButtonsToRemove: ['pan2d', 'lasso2d', 'select2d'],
                                doubleClick: 'reset',
                                scrollZoom: true
                            }};
                            
                            // Use Promise-based approach instead of await
                            Plotly.newPlot('rpnChart', response.data.data, response.data.layout, plotConfig)
                                .then(function() {{
                                    console.log('✅ Chart created successfully');
                                    
                                    // Add event listeners after successful creation
                                    const rpnChartElement = document.getElementById('rpnChart');
                                    if (rpnChartElement && rpnChartElement.on) {{
                                        rpnChartElement.on('plotly_hover', function(eventData) {{
                                            console.log('Chart hover event:', eventData);
                                        }});
                                        
                                        rpnChartElement.on('plotly_unhover', function(eventData) {{
                                            // Clear any hover effects
                                        }});
                                    }}
                                    
                                    // Update success status
                                    document.getElementById('dataStatus').textContent = 'Chart loaded successfully';
                                    document.getElementById('dataStatus').style.color = '#00F5A0';
                                }})
                                .catch(function(plotError) {{
                                    console.error('❌ Plotly chart creation failed:', plotError);
                                    throw new Error(`Failed to create chart: ${{plotError.message || plotError}}`);
                                }});
                                
                        }} catch (plotError) {{
                            console.error('❌ Chart creation error:', plotError);
                            throw new Error(`Chart creation failed: ${{plotError.message || plotError}}`);
                        }}
                        
                        // Event listeners are now handled within the Promise.then callback above

                        // Update info panel
                        if (response.data.metadata) {{
                            document.getElementById('recordCount').textContent = 
                                response.data.metadata.data_points?.toLocaleString() || '--';
                            
                            // Display time range info
                            let timeRangeDisplay = currentTimeRange;
                            if (isCustomRange && currentTimeRange.startsWith('custom:')) {{
                                const dates = currentTimeRange.split(':');
                                timeRangeDisplay = `${{dates[1]}} to ${{dates[2]}}`;
                            }}
                            document.getElementById('timeRangeInfo').textContent = timeRangeDisplay;
                            document.getElementById('lastUpdated').textContent = 
                                new Date(response.data.metadata.generated_at).toLocaleString();
                            
                            // Update data status indicator
                            document.getElementById('dataStatus').textContent = 
                                `${{response.data.metadata.data_points?.toLocaleString()}} records loaded`;
                            document.getElementById('dataStatus').style.color = '#00F5A0';
                        }}

                        hideLoading();

                    }} catch (error) {{
                        console.error('Error loading RPN data:', error);
                        
                        // Provide user-friendly error messages
                        let errorMessage = 'Failed to load RPN data from database';
                        
                        if (error.code === 'ENOTFOUND' || error.code === 'ENETUNREACH') {{
                            errorMessage = 'Network connection error. Please check your internet connection.';
                        }} else if (error.code === 'TIMEOUT' || error.message.includes('timeout')) {{
                            errorMessage = 'Request timed out. The server may be busy. Please try again.';
                        }} else if (error.response && error.response.status === 404) {{
                            errorMessage = 'RPN data endpoint not found. Please contact support.';
                        }} else if (error.response && error.response.status === 500) {{
                            errorMessage = 'Server error while processing RPN data. Please try again later.';
                        }} else if (error.message && error.message.includes('Invalid')) {{
                            errorMessage = error.message;
                        }} else if (error.message && error.message.includes('chart')) {{
                            errorMessage = `Chart rendering error: ${{error.message}}`;
                        }} else {{
                            errorMessage = error.message || errorMessage;
                        }}
                        
                        showError(errorMessage);
                    }}
                }}
                
                // Helper function to validate date strings
                function isValidDateString(dateStr) {{
                    if (!dateStr || typeof dateStr !== 'string') {{
                        return false;
                    }}
                    
                    // Check YYYY-MM-DD format
                    const dateRegex = /^\\d{{4}}-\\d{{2}}-\\d{{2}}$/;
                    if (!dateRegex.test(dateStr)) {{
                        return false;
                    }}
                    
                    // Check if it's a valid date
                    const date = new Date(dateStr + 'T00:00:00.000Z');
                    return date instanceof Date && !isNaN(date.getTime()) && 
                           date.toISOString().startsWith(dateStr);
                }}

                function showLoading() {{
                    document.getElementById('loadingDiv').style.display = 'block';
                    document.getElementById('rpnChart').style.display = 'none';
                }}

                function hideLoading() {{
                    document.getElementById('loadingDiv').style.display = 'none';
                    document.getElementById('rpnChart').style.display = 'block';
                }}

                function showError(message) {{
                    document.getElementById('errorMessage').textContent = message;
                    document.getElementById('errorDiv').style.display = 'block';
                    document.getElementById('loadingDiv').style.display = 'none';
                    document.getElementById('rpnChart').style.display = 'none';
                }}

                function hideError() {{
                    document.getElementById('errorDiv').style.display = 'none';
                }}

                // Event listeners
                document.getElementById('timeRange').addEventListener('change', function(e) {{
                    isCustomRange = false;
                    currentTimeRange = e.target.value;
                    // Clear custom date picker when preset is selected
                    if (customDatePicker) {{
                        customDatePicker.clear();
                    }}
                    loadRPNData();
                }});

                document.getElementById('refreshBtn').addEventListener('click', function() {{
                    loadRPNData(true);  // Force refresh
                }});

                // Make chart responsive
                window.addEventListener('resize', function() {{
                    Plotly.Resize(document.getElementById('rpnChart'));
                }});

                // Enhanced DOM readiness check and initialization
                function initializePage() {{
                    // Double-check that all required elements exist
                    const requiredElements = ['rpnChart', 'timeRange', 'customDateRange', 'loadingDiv', 'errorDiv'];
                    for (const elementId of requiredElements) {{
                        if (!document.getElementById(elementId)) {{
                            console.error(`Required element missing: ${{elementId}}`);
                            setTimeout(initializePage, 100); // Retry after 100ms
                            return;
                        }}
                    }}
                    
                    // Check if Plotly is loaded
                    if (typeof Plotly === 'undefined') {{
                        console.error('Plotly.js not loaded, retrying...');
                        setTimeout(initializePage, 100);
                        return;
                    }}
                    
                    console.log('✅ All required elements and libraries ready');
                    
                    try {{
                        // Initialize Flatpickr for custom date range
                        customDatePicker = flatpickr("#customDateRange", {{
                            mode: "range",
                            dateFormat: "Y-m-d",
                            theme: "dark",
                            placeholder: "Select custom date range...",
                            onChange: function(selectedDates, dateStr) {{
                                if (selectedDates.length === 2) {{
                                    isCustomRange = true;
                                    currentTimeRange = `custom:${{selectedDates[0].toISOString().split('T')[0]}}:${{selectedDates[1].toISOString().split('T')[0]}}`;
                                    // Reset dropdown to show custom selection
                                    document.getElementById('timeRange').value = 'all';
                                    loadRPNData();
                                }}
                            }},
                            onClear: function() {{
                                isCustomRange = false;
                                currentTimeRange = 'all';
                                document.getElementById('timeRange').value = 'all';
                                loadRPNData();
                            }}
                        }});
                        
                        console.log('✅ Flatpickr initialized successfully');
                        
                        // Load initial data
                        loadRPNData();
                        
                    }} catch (initError) {{
                        console.error('❌ Initialization error:', initError);
                        showError(`Initialization failed: ${{initError.message}}`);
                    }}
                }}
                
                // Use multiple DOM readiness checks for better reliability
                if (document.readyState === 'loading') {{
                    document.addEventListener('DOMContentLoaded', initializePage);
                }} else {{
                    // DOM already loaded
                    setTimeout(initializePage, 50); // Small delay to ensure everything is ready
                }}
            </script>
        </body>
        </html>
        """
        
        # Add cache-control headers to prevent browser caching of old content
        response = HTMLResponse(content=rpn_page_html)
        response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate"
        response.headers["Pragma"] = "no-cache" 
        response.headers["Expires"] = "0"
        response.headers["X-Content-Type-Options"] = "nosniff"
        
        return response
        
    except Exception as e:
        logger.error(f"Failed to serve dynamic RPN page: {e}")
        raise HTTPException(status_code=500, detail="Failed to load RPN features page")

@app.get("/features/dominance", response_class=HTMLResponse, tags=["dashboard"])
async def get_dominance_features():
    """Serve Dominance features visualization"""
    try:
        dominance_file = VISUALIZATIONS_DIR / "dominance_features.html"
        if dominance_file.exists():
            return FileResponse(dominance_file, media_type="text/html")
        else:
            raise HTTPException(status_code=404, detail="Dominance features visualization not found")
    except Exception as e:
        logger.error(f"Failed to serve Dominance visualization: {e}")
        raise HTTPException(status_code=500, detail="Failed to load Dominance visualization")

@app.get("/statistics", response_class=HTMLResponse, tags=["dashboard"])
async def get_statistics_dashboard(request: Request):
    """Serve comprehensive statistics dashboard"""
    # Check if statistical analysis results exist
    statistics_dir = VISUALIZATIONS_DIR.parent / "statistical_analysis"
    
    # Get available analysis files
    available_analyses = []
    analysis_summary = None
    
    if statistics_dir.exists():
        # Look for executive dashboard
        dashboard_files = list(statistics_dir.glob("feature_comparison_dashboard_*.html"))
        if dashboard_files:
            # Get the most recent dashboard
            latest_dashboard = max(dashboard_files, key=lambda f: f.stat().st_mtime)
            available_analyses.append({
                'name': 'Executive Dashboard',
                'url': f'/statistics/dashboard/{latest_dashboard.name}',
                'description': 'Comprehensive overview of all statistical analyses',
                'type': 'dashboard'
            })
        
        # Look for category-specific analyses
        for category_dir in statistics_dir.iterdir():
            if category_dir.is_dir():
                viz_files = list(category_dir.glob("*.html"))
                if viz_files:
                    available_analyses.append({
                        'name': f'{category_dir.name.title()} Analysis',
                        'url': f'/statistics/category/{category_dir.name}',
                        'description': f'Detailed statistical analysis for {category_dir.name} features',
                        'type': 'category'
                    })
        
        # Look for analysis summary
        summary_file = statistics_dir / "comprehensive_analysis_report.md"
        if summary_file.exists():
            try:
                with open(summary_file, 'r') as f:
                    content = f.read()
                    # Extract key metrics from the report
                    analysis_summary = {
                        'generated': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                        'has_data': True
                    }
            except:
                pass
    
    # Create statistics dashboard HTML
    stats_html = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>BTC Statistical Analysis Dashboard</title>
        <style>
            body {{
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Roboto', sans-serif;
                background: #0d1117;
                color: #f0f6fc;
                margin: 0;
                padding: 20px;
            }}
            .container {{
                max-width: 1400px;
                margin: 0 auto;
            }}
            h1 {{
                text-align: center;
                color: #58a6ff;
                margin-bottom: 2rem;
                font-size: 2.5rem;
            }}
            .back-link {{
                display: inline-block;
                margin-bottom: 2rem;
                color: #58a6ff;
                text-decoration: none;
                font-weight: 500;
            }}
            .back-link:hover {{
                text-decoration: underline;
            }}
            .analysis-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(400px, 1fr));
                gap: 1.5rem;
                margin: 2rem 0;
            }}
            .analysis-card {{
                background: #161b22;
                border: 1px solid #21262d;
                border-radius: 8px;
                padding: 1.5rem;
                text-decoration: none;
                color: inherit;
                transition: all 0.3s ease;
                display: block;
            }}
            .analysis-card:hover {{
                border-color: #58a6ff;
                transform: translateY(-2px);
                box-shadow: 0 4px 12px rgba(88, 166, 255, 0.1);
            }}
            .analysis-title {{
                font-size: 1.25rem;
                font-weight: 600;
                margin-bottom: 0.5rem;
                color: #f0f6fc;
                display: flex;
                align-items: center;
                gap: 0.5rem;
            }}
            .analysis-description {{
                color: #8b949e;
                font-size: 0.9rem;
                margin-bottom: 1rem;
            }}
            .analysis-type {{
                display: inline-block;
                padding: 4px 8px;
                border-radius: 4px;
                font-size: 0.8rem;
                font-weight: 500;
            }}
            .type-dashboard {{
                background: #238636;
                color: #fff;
            }}
            .type-category {{
                background: #1f6feb;
                color: #fff;
            }}
            .no-data {{
                text-align: center;
                padding: 3rem;
                background: #161b22;
                border-radius: 8px;
                border: 1px solid #21262d;
            }}
            .run-analysis-btn {{
                display: inline-block;
                padding: 12px 24px;
                background: #238636;
                color: white;
                text-decoration: none;
                border-radius: 6px;
                font-weight: 500;
                margin-top: 1rem;
                transition: background-color 0.3s;
            }}
            .run-analysis-btn:hover {{
                background: #2ea043;
            }}
            .stats-overview {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
                gap: 1rem;
                margin-bottom: 2rem;
            }}
            .stat-card {{
                background: #161b22;
                border: 1px solid #21262d;
                border-radius: 8px;
                padding: 1rem;
                text-align: center;
            }}
            .stat-value {{
                font-size: 2rem;
                font-weight: bold;
                color: #58a6ff;
            }}
            .stat-label {{
                color: #8b949e;
                font-size: 0.9rem;
                margin-top: 0.5rem;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <a href="/" class="back-link">← Back to Dashboard</a>
            
            <h1>📊 Statistical Analysis Dashboard</h1>
    """
    
    if available_analyses:
        stats_html += f"""
            <div class="stats-overview">
                <div class="stat-card">
                    <div class="stat-value">{len([a for a in available_analyses if a['type'] == 'dashboard'])}</div>
                    <div class="stat-label">Executive Dashboards</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">{len([a for a in available_analyses if a['type'] == 'category'])}</div>
                    <div class="stat-label">Category Analyses</div>
                </div>
                <div class="stat-card">
                    <div class="stat-value">{analysis_summary.get('generated', 'N/A') if analysis_summary else 'N/A'}</div>
                    <div class="stat-label">Last Updated</div>
                </div>
            </div>
            
            <div class="analysis-grid">
        """
        
        for analysis in available_analyses:
            icon = "📊" if analysis['type'] == 'dashboard' else "🎯"
            stats_html += f"""
                <a href="{analysis['url']}" class="analysis-card">
                    <div class="analysis-title">
                        <span>{icon}</span>
                        {analysis['name']}
                    </div>
                    <div class="analysis-description">{analysis['description']}</div>
                    <span class="analysis-type type-{analysis['type']}">{analysis['type'].title()}</span>
                </a>
            """
        
        stats_html += "</div>"
    else:
        stats_html += f"""
            <div class="no-data">
                <h2>🔍 No Statistical Analysis Available</h2>
                <p>Statistical analysis has not been generated yet. Click the button below to run comprehensive analysis on all features.</p>
                <a href="/statistics/generate" class="run-analysis-btn">🚀 Generate Statistical Analysis</a>
            </div>
        """
    
    stats_html += f"""
            <div style="text-align: center; margin-top: 3rem; color: #8b949e;">
                <p>Comprehensive statistical analysis including distribution fitting, normality tests, risk metrics, and correlation analysis.</p>
            </div>
        </div>
    </body>
    </html>
    """
    
    return HTMLResponse(content=stats_html)

@app.get("/statistics/generate", response_class=HTMLResponse, tags=["dashboard"])
async def generate_statistics():
    """Generate statistical analysis"""
    try:
        # Import and run the statistics processor
        import subprocess
        import sys
        
        # Run the comprehensive statistics processor
        result = subprocess.run([
            sys.executable, 'comprehensive_statistics_processor.py'
        ], capture_output=True, text=True, cwd='.')
        
        if result.returncode == 0:
            return HTMLResponse(content=f"""
            <!DOCTYPE html>
            <html>
            <head>
                <title>Statistical Analysis Generated</title>
                <meta charset="UTF-8">
                <style>
                    body {{ font-family: Arial, sans-serif; background: #0d1117; color: #f0f6fc; padding: 20px; }}
                    .container {{ max-width: 800px; margin: 0 auto; text-align: center; }}
                    .success {{ color: #3fb950; font-size: 1.2em; }}
                    .output {{ background: #161b22; padding: 15px; border-radius: 6px; margin: 20px 0; text-align: left; }}
                    pre {{ white-space: pre-wrap; }}
                </style>
            </head>
            <body>
                <div class="container">
                    <h1 class="success">✅ Statistical Analysis Generated Successfully!</h1>
                    <p>The comprehensive statistical analysis has been completed.</p>
                    
                    <div class="output">
                        <h3>Output:</h3>
                        <pre>{result.stdout}</pre>
                    </div>
                    
                    <p><a href="/statistics" style="color: #58a6ff;">← Back to Statistics Dashboard</a></p>
                </div>
            </body>
            </html>
            """)
        else:
            return HTMLResponse(content=f"""
            <!DOCTYPE html>
            <html>
            <head>
                <title>Statistical Analysis Error</title>
                <style>
                    body {{ font-family: Arial, sans-serif; background: #0d1117; color: #f0f6fc; padding: 20px; }}
                    .error {{ color: #f85149; }}
                </style>
            </head>
            <body>
                <div style="max-width: 800px; margin: 0 auto; text-align: center;">
                    <h1 class="error">❌ Statistical Analysis Failed</h1>
                    <pre>{result.stderr or result.stdout}</pre>
                    <p><a href="/statistics" style="color: #58a6ff;">← Back to Statistics Dashboard</a></p>
                </div>
            </body>
            </html>
            """)
            
    except Exception as e:
        return HTMLResponse(content=f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Error</title>
            <style>
                body {{ font-family: Arial, sans-serif; background: #0d1117; color: #f0f6fc; padding: 20px; }}
                .error {{ color: #f85149; }}
            </style>
        </head>
        <body>
            <div style="text-align: center;">
                <h1 class="error">❌ Error: {str(e)}</h1>
                <p><a href="/statistics" style="color: #58a6ff;">← Back to Statistics Dashboard</a></p>
            </div>
        </body>
        </html>
        """)

@app.get("/statistics/dashboard/{filename}", response_class=HTMLResponse, tags=["dashboard"])
async def serve_statistics_dashboard_file(filename: str):
    """Serve statistical analysis dashboard files"""
    try:
        statistics_dir = VISUALIZATIONS_DIR.parent / "statistical_analysis"
        file_path = statistics_dir / filename
        
        if file_path.exists() and filename.endswith('.html'):
            return FileResponse(file_path, media_type="text/html")
        else:
            raise HTTPException(status_code=404, detail="Statistics dashboard file not found")
    except Exception as e:
        logger.error(f"Failed to serve statistics dashboard file: {e}")
        raise HTTPException(status_code=500, detail="Failed to load statistics dashboard")

@app.get("/statistics/category/{category}", response_class=HTMLResponse, tags=["dashboard"])
async def get_category_statistics(category: str):
    """Serve category-specific statistical analysis"""
    try:
        statistics_dir = VISUALIZATIONS_DIR.parent / "statistical_analysis" / category
        
        if not statistics_dir.exists():
            raise HTTPException(status_code=404, detail="Category statistics not found")
        
        # Get all visualization files for this category
        viz_files = list(statistics_dir.glob("*.html"))
        
        if not viz_files:
            raise HTTPException(status_code=404, detail="No visualizations found for category")
        
        # Create category overview page
        category_html = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>{category.title()} Statistical Analysis</title>
            <style>
                body {{
                    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Roboto', sans-serif;
                    background: #0d1117;
                    color: #f0f6fc;
                    margin: 0;
                    padding: 20px;
                }}
                .container {{ max-width: 1200px; margin: 0 auto; }}
                h1 {{ text-align: center; color: #58a6ff; }}
                .viz-grid {{
                    display: grid;
                    grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
                    gap: 1.5rem;
                    margin: 2rem 0;
                }}
                .viz-card {{
                    background: #161b22;
                    border: 1px solid #21262d;
                    border-radius: 8px;
                    padding: 1.5rem;
                    text-align: center;
                }}
                .viz-card a {{
                    color: #58a6ff;
                    text-decoration: none;
                    font-weight: 500;
                }}
                .viz-card a:hover {{ text-decoration: underline; }}
                .back-link {{
                    display: inline-block;
                    margin-bottom: 2rem;
                    color: #58a6ff;
                    text-decoration: none;
                }}
            </style>
        </head>
        <body>
            <div class="container">
                <a href="/statistics" class="back-link">← Back to Statistics Dashboard</a>
                
                <h1>📊 {category.title()} Statistical Analysis</h1>
                
                <div class="viz-grid">
        """
        
        for viz_file in sorted(viz_files):
            feature_name = viz_file.stem.replace('_', ' ').title()
            viz_type = "Distribution" if "distribution" in viz_file.name else "Time Series" if "timeseries" in viz_file.name else "Summary" if "summary" in viz_file.name else "Analysis"
            
            category_html += f"""
                <div class="viz-card">
                    <h3>{feature_name}</h3>
                    <p>{viz_type} Analysis</p>
                    <a href="/statistics/viz/{category}/{viz_file.name}" target="_blank">View Analysis</a>
                </div>
            """
        
        category_html += f"""
                </div>
            </div>
        </body>
        </html>
        """
        
        return HTMLResponse(content=category_html)
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to serve category statistics: {e}")
        raise HTTPException(status_code=500, detail="Failed to load category statistics")

@app.get("/statistics/viz/{category}/{filename}", response_class=HTMLResponse, tags=["dashboard"])
async def serve_statistics_visualization(category: str, filename: str):
    """Serve individual statistical visualization files"""
    try:
        statistics_dir = VISUALIZATIONS_DIR.parent / "statistical_analysis" / category
        file_path = statistics_dir / filename
        
        if file_path.exists() and filename.endswith('.html'):
            return FileResponse(file_path, media_type="text/html")
        else:
            raise HTTPException(status_code=404, detail="Statistics visualization not found")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to serve statistics visualization: {e}")
        raise HTTPException(status_code=500, detail="Failed to load statistics visualization")

@app.get("/features", response_class=HTMLResponse, tags=["dashboard"])
async def get_features_overview(request: Request):
    """Serve features overview with navigation to all visualizations"""
    # Simple HTML page with navigation to all available visualizations
    available_features = []
    
    # Check for available visualization files
    if VISUALIZATIONS_DIR.exists():
        for viz_file in VISUALIZATIONS_DIR.glob("*.html"):
            feature_name = viz_file.stem.replace('_features', '').replace('_', ' ').title()
            available_features.append({
                'name': feature_name,
                'url': f"/features/{viz_file.stem.replace('_features', '')}",
                'file': viz_file.name
            })
    
    features_html = f"""
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>BTC Features Analysis</title>
        <style>
            body {{
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Roboto', sans-serif;
                background: #0d1117;
                color: #f0f6fc;
                margin: 0;
                padding: 20px;
            }}
            .container {{
                max-width: 1200px;
                margin: 0 auto;
            }}
            h1 {{
                text-align: center;
                color: #58a6ff;
                margin-bottom: 2rem;
            }}
            .features-grid {{
                display: grid;
                grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
                gap: 1.5rem;
                margin: 2rem 0;
            }}
            .feature-card {{
                background: #161b22;
                border: 1px solid #21262d;
                border-radius: 8px;
                padding: 1.5rem;
                text-decoration: none;
                color: inherit;
                transition: all 0.3s ease;
            }}
            .feature-card:hover {{
                border-color: #58a6ff;
                transform: translateY(-2px);
                box-shadow: 0 4px 12px rgba(88, 166, 255, 0.1);
            }}
            .feature-title {{
                font-size: 1.25rem;
                font-weight: 600;
                margin-bottom: 0.5rem;
                color: #f0f6fc;
            }}
            .feature-description {{
                color: #8b949e;
                font-size: 0.9rem;
                margin-bottom: 1rem;
            }}
            .feature-status {{
                display: inline-block;
                padding: 4px 8px;
                border-radius: 4px;
                font-size: 0.8rem;
                font-weight: 500;
            }}
            .status-available {{
                background: #238636;
                color: #fff;
            }}
            .status-unavailable {{
                background: #da3633;
                color: #fff;
            }}
            .back-link {{
                display: inline-block;
                margin-bottom: 2rem;
                color: #58a6ff;
                text-decoration: none;
                font-weight: 500;
            }}
            .back-link:hover {{
                text-decoration: underline;
            }}
        </style>
    </head>
    <body>
        <div class="container">
            <a href="/" class="back-link">← Back to Dashboard</a>
            
            <h1>🎯 BTC Features Analysis</h1>
            
            <div class="features-grid">
    """
    
    # Add cards for available features
    for feature in available_features:
        features_html += f"""
                <a href="{feature['url']}" class="feature-card">
                    <div class="feature-title">{feature['name']}</div>
                    <div class="feature-description">Interactive analysis and visualization for {feature['name']} features</div>
                    <span class="feature-status status-available">Available</span>
                </a>
        """
    
    # Add placeholder cards for missing features if needed
    expected_features = [
        ('Transfer Volume', '/features/transfer_volume', 'Transfer volume and exchange flow analysis'),
        ('Signal Features', '/features/signals', 'Trading signals and technical indicators'),
        ('Advanced Features', '/features/advanced', 'Advanced statistical and momentum features'),
        ('Binning Features', '/features/binning', 'K-means clustering and momentum analysis')
    ]
    
    existing_names = [f['name'].lower() for f in available_features]
    for name, url, desc in expected_features:
        if name.lower() not in existing_names:
            features_html += f"""
                <div class="feature-card" style="opacity: 0.6; cursor: not-allowed;">
                    <div class="feature-title">{name}</div>
                    <div class="feature-description">{desc}</div>
                    <span class="feature-status status-unavailable">Processing...</span>
                </div>
            """
    
    features_html += f"""
            </div>
            
            <div style="text-align: center; margin-top: 3rem; color: #8b949e;">
                <p>Total Available Features: {len(available_features)}</p>
                <p>Last Updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            </div>
        </div>
    </body>
    </html>
    """
    
    return HTMLResponse(content=features_html)

@app.get("/features/rpn", response_class=HTMLResponse, tags=["features"])
async def get_rpn_features_page(request: Request):
    """Serve enhanced RPN analysis page with comprehensive visualizations and interactive controls"""
    
    rpn_html = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RPN Analysis - BTC Features Dashboard</title>
    
    <!-- External Dependencies -->
    <script src="https://cdn.plot.ly/plotly-2.26.0.min.js"></script>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/date-fns/2.29.3/index.min.js"></script>
    
    <style>
        /* Professional Finance/Tech Theme */
        :root {
            --bg-primary: #0d1117;
            --bg-secondary: #161b22;
            --bg-tertiary: #21262d;
            --text-primary: #f0f6fc;
            --text-secondary: #8b949e;
            --text-muted: #6e7681;
            --accent-blue: #58a6ff;
            --accent-red: #f85149;
            --accent-cyan: #a5f3fc;
            --accent-yellow: #fbbf24;
            --accent-green: #34d399;
            --accent-purple: #c084fc;
            --border-color: #30363d;
            --success: #238636;
            --warning: #bf8700;
            --danger: #da3633;
        }

        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Roboto", "SF Pro Display", sans-serif;
            background: var(--bg-primary);
            color: var(--text-primary);
            line-height: 1.6;
            overflow-x: hidden;
        }

        .container {
            max-width: calc(100vw - 2rem);
            margin: 0 auto;
            padding: 1rem;
        }

        /* Header Section */
        .header {
            background: linear-gradient(135deg, var(--bg-secondary) 0%, var(--bg-tertiary) 100%);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 2rem;
            margin-bottom: 2rem;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3);
        }

        .header h1 {
            font-size: 2.5rem;
            font-weight: 700;
            color: var(--accent-blue);
            margin-bottom: 0.5rem;
            text-shadow: 0 2px 4px rgba(88, 166, 255, 0.3);
        }

        .header .subtitle {
            font-size: 1.1rem;
            color: var(--text-secondary);
            margin-bottom: 1.5rem;
        }

        /* Navigation */
        .nav-links {
            margin-bottom: 1.5rem;
        }

        .nav-links a {
            color: var(--accent-blue);
            text-decoration: none;
            font-weight: 500;
            margin-right: 1rem;
            padding: 0.5rem 1rem;
            border-radius: 6px;
            transition: all 0.3s ease;
        }

        .nav-links a:hover {
            background: var(--bg-tertiary);
            text-decoration: underline;
        }

        /* Data Status Indicator */
        .data-status {
            display: flex;
            align-items: center;
            gap: 1rem;
            margin-bottom: 1rem;
        }

        .status-badge {
            padding: 0.5rem 1rem;
            border-radius: 20px;
            font-size: 0.85rem;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 0.5rem;
        }

        .status-live {
            background: var(--success);
            color: white;
        }

        .status-loading {
            background: var(--warning);
            color: white;
        }

        .status-error {
            background: var(--danger);
            color: white;
        }

        /* Time Range Controls */
        .time-controls {
            background: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 1.5rem;
            margin-bottom: 2rem;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
        }

        .time-controls h3 {
            color: var(--accent-cyan);
            margin-bottom: 1rem;
            font-size: 1.2rem;
        }

        .time-presets {
            display: flex;
            gap: 0.5rem;
            margin-bottom: 1rem;
            flex-wrap: wrap;
        }

        .time-preset-btn {
            background: var(--bg-tertiary);
            border: 1px solid var(--border-color);
            color: var(--text-primary);
            padding: 0.5rem 1rem;
            border-radius: 6px;
            cursor: pointer;
            transition: all 0.3s ease;
            font-size: 0.9rem;
            font-weight: 500;
        }

        .time-preset-btn:hover {
            background: var(--accent-blue);
            border-color: var(--accent-blue);
            color: white;
        }

        .time-preset-btn.active {
            background: var(--accent-blue);
            border-color: var(--accent-blue);
            color: white;
            box-shadow: 0 2px 8px rgba(88, 166, 255, 0.3);
        }

        .custom-range {
            display: flex;
            gap: 1rem;
            align-items: center;
            margin-top: 1rem;
            flex-wrap: wrap;
        }

        .date-input {
            background: var(--bg-tertiary);
            border: 1px solid var(--border-color);
            color: var(--text-primary);
            padding: 0.5rem;
            border-radius: 6px;
            font-size: 0.9rem;
        }

        .apply-btn {
            background: var(--accent-green);
            color: white;
            border: none;
            padding: 0.5rem 1rem;
            border-radius: 6px;
            cursor: pointer;
            font-weight: 600;
            transition: all 0.3s ease;
        }

        .apply-btn:hover {
            background: #10b981;
            box-shadow: 0 2px 8px rgba(52, 211, 153, 0.3);
        }

        /* Chart View Tabs */
        .chart-tabs {
            background: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: 10px;
            padding: 1rem;
            margin-bottom: 2rem;
        }

        .tab-buttons {
            display: flex;
            gap: 0.5rem;
            margin-bottom: 1rem;
            flex-wrap: wrap;
        }

        .tab-btn {
            background: var(--bg-tertiary);
            border: 1px solid var(--border-color);
            color: var(--text-secondary);
            padding: 0.75rem 1.5rem;
            border-radius: 8px;
            cursor: pointer;
            transition: all 0.3s ease;
            font-weight: 500;
            font-size: 0.9rem;
        }

        .tab-btn:hover {
            color: var(--text-primary);
            border-color: var(--accent-blue);
        }

        .tab-btn.active {
            background: var(--accent-blue);
            border-color: var(--accent-blue);
            color: white;
            box-shadow: 0 2px 8px rgba(88, 166, 255, 0.3);
        }

        /* Chart Containers */
        .chart-container {
            background: var(--bg-secondary);
            border: 1px solid var(--border-color);
            border-radius: 12px;
            padding: 1.5rem;
            margin-bottom: 2rem;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
        }

        .chart-title {
            font-size: 1.4rem;
            font-weight: 600;
            color: var(--accent-blue);
            margin-bottom: 1rem;
            text-align: center;
        }

        .chart-wrapper {
            width: 100%;
            height: auto;
            border-radius: 8px;
            overflow: hidden;
        }

        /* Loading and Error States */
        .loading-state {
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            padding: 4rem 2rem;
            color: var(--text-secondary);
        }

        .loading-spinner {
            width: 40px;
            height: 40px;
            border: 3px solid var(--bg-tertiary);
            border-top: 3px solid var(--accent-blue);
            border-radius: 50%;
            animation: spin 1s linear infinite;
            margin-bottom: 1rem;
        }

        @keyframes spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        .error-state {
            padding: 2rem;
            text-align: center;
            color: var(--danger);
            background: rgba(218, 54, 51, 0.1);
            border: 1px solid rgba(218, 54, 51, 0.3);
            border-radius: 8px;
        }

        /* Chart Metadata */
        .chart-metadata {
            background: var(--bg-tertiary);
            border: 1px solid var(--border-color);
            border-radius: 8px;
            padding: 1rem;
            margin-top: 1rem;
            font-size: 0.85rem;
            color: var(--text-secondary);
        }

        .metadata-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 1rem;
        }

        .metadata-item {
            display: flex;
            justify-content: space-between;
            padding: 0.25rem 0;
        }

        .metadata-label {
            font-weight: 500;
        }

        .metadata-value {
            color: var(--text-primary);
            font-weight: 600;
        }

        /* Responsive Design */
        @media (max-width: 768px) {
            .container {
                max-width: calc(100vw - 1rem);
                padding: 0.5rem;
            }

            .header h1 {
                font-size: 2rem;
            }

            .time-presets {
                justify-content: center;
            }

            .custom-range {
                flex-direction: column;
                align-items: stretch;
            }

            .tab-buttons {
                justify-content: center;
            }
        }

        /* Tab Content */
        .tab-content {
            display: none;
        }

        .tab-content.active {
            display: block;
        }
    </style>
</head>
<body>
    <div class="container">
        <!-- Header Section -->
        <header class="header">
            <div class="nav-links">
                <a href="/">← Dashboard</a>
                <a href="/features">← Features</a>
                <a href="/statistics">Statistics</a>
            </div>
            
            <h1>🎯 Risk Priority Number Analysis</h1>
            <p class="subtitle">
                Comprehensive RPN analysis with market dominance, binning features, and statistical insights
            </p>
            
            <div class="data-status">
                <div class="status-badge status-loading" id="dataStatus">
                    <span>●</span> Loading...
                </div>
                <span id="dataInfo" class="text-muted"></span>
            </div>
        </header>

        <!-- Time Range Controls -->
        <section class="time-controls">
            <h3>📅 Time Range Selection</h3>
            
            <div class="time-presets">
                <button class="time-preset-btn" data-range="24h">24 Hours</button>
                <button class="time-preset-btn active" data-range="7d">7 Days</button>
                <button class="time-preset-btn" data-range="30d">30 Days</button>
                <button class="time-preset-btn" data-range="90d">90 Days</button>
                <button class="time-preset-btn" data-range="1y">1 Year</button>
                <button class="time-preset-btn" data-range="all">All Time</button>
            </div>
            
            <div class="custom-range">
                <label>Custom Range:</label>
                <input type="date" id="startDate" class="date-input">
                <span>to</span>
                <input type="date" id="endDate" class="date-input">
                <button class="apply-btn" onclick="applyCustomRange()">Apply</button>
            </div>
        </section>

        <!-- Chart View Tabs -->
        <section class="chart-tabs">
            <div class="tab-buttons">
                <button class="tab-btn active" data-tab="main">🎯 RPN Analysis</button>
                <button class="tab-btn" data-tab="dominance">📊 Dominance Analysis</button>
                <button class="tab-btn" data-tab="binning">🔥 Binning Analysis</button>
                <button class="tab-btn" data-tab="statistical">📈 Statistical Analysis</button>
            </div>
        </section>

        <!-- Main Analysis Tab -->
        <div id="main-tab" class="tab-content active">
            <div class="chart-container">
                <h3 class="chart-title">🔥 RPN Main Dashboard</h3>
                <div class="chart-wrapper">
                    <div id="mainChart" class="loading-state">
                        <div class="loading-spinner"></div>
                        <p>Loading RPN analysis charts...</p>
                    </div>
                </div>
                <div id="mainMetadata" class="chart-metadata" style="display: none;"></div>
            </div>
        </div>

        <!-- Dominance View Tab -->
        <div id="dominance-tab" class="tab-content">
            <div class="chart-container">
                <h3 class="chart-title">📊 Market Dominance & RPN Correlation</h3>
                <div class="chart-wrapper">
                    <div id="dominanceChart" class="loading-state">
                        <div class="loading-spinner"></div>
                        <p>Loading dominance analysis...</p>
                    </div>
                </div>
                <div id="dominanceMetadata" class="chart-metadata" style="display: none;"></div>
            </div>
        </div>

        <!-- Binning Analysis Tab -->
        <div id="binning-tab" class="tab-content">
            <div class="chart-container">
                <h3 class="chart-title">🔥 Market State Binning Analysis</h3>
                <div class="chart-wrapper">
                    <div id="binningChart" class="loading-state">
                        <div class="loading-spinner"></div>
                        <p>Loading binning analysis...</p>
                    </div>
                </div>
                <div id="binningMetadata" class="chart-metadata" style="display: none;"></div>
            </div>
        </div>

        <!-- Statistical Analysis Tab -->
        <div id="statistical-tab" class="tab-content">
            <div class="chart-container">
                <h3 class="chart-title">📈 Statistical Analysis & Distributions</h3>
                <div class="chart-wrapper">
                    <div id="statisticalChart" class="loading-state">
                        <div class="loading-spinner"></div>
                        <p>Loading statistical analysis...</p>
                    </div>
                </div>
                <div id="statisticalMetadata" class="chart-metadata" style="display: none;"></div>
            </div>
        </div>

        <!-- Heatmap Tab -->
        <div id="heatmap-tab" class="tab-content">
            <div class="chart-container">
                <h3 class="chart-title">🔥 Feature Correlation Matrix</h3>
                <div class="chart-wrapper">
                    <div id="heatmapChart" class="loading-state">
                        <div class="loading-spinner"></div>
                        <p>Loading correlation heatmap...</p>
                    </div>
                </div>
                <div id="heatmapMetadata" class="chart-metadata" style="display: none;"></div>
            </div>
        </div>
    </div>

    <script>
        // Global Configuration
        const CONFIG = {
            currentTimeRange: '7d',
            currentTab: 'main',
            apiBaseUrl: '/api/v1/visualizations/rpn',
            updateInterval: 30000, // 30 seconds
            autoRefresh: false
        };

        // Chart instances storage
        const chartInstances = {};

        // Professional Plotly configuration
        const getPlotlyConfig = () => ({
            displayModeBar: true,
            displaylogo: false,
            modeBarButtonsToRemove: ['pan2d', 'lasso2d', 'select2d'],
            modeBarButtonsToAdd: [
                {
                    name: 'Download as PNG',
                    icon: Plotly.Icons.camera,
                    click: function(gd) {
                        Plotly.downloadImage(gd, {
                            format: 'png',
                            width: 1920,
                            height: 1080,
                            filename: `rpn-analysis-${new Date().toISOString().split('T')[0]}`
                        });
                    }
                }
            ],
            responsive: true,
            toImageButtonOptions: {
                format: 'png',
                filename: 'rpn-analysis',
                height: 1080,
                width: 1920,
                scale: 2
            }
        });

        // Professional styling for all charts
        const getBaseLayout = (title) => ({
            title: {
                text: title,
                font: {
                    size: 20,
                    color: '#58a6ff',
                    family: '-apple-system, BlinkMacSystemFont, "Segoe UI", "Roboto", sans-serif'
                },
                x: 0.5,
                xanchor: 'center'
            },
            paper_bgcolor: '#161b22',
            plot_bgcolor: '#0d1117',
            font: {
                color: '#f0f6fc',
                family: '-apple-system, BlinkMacSystemFont, "Segoe UI", "Roboto", sans-serif',
                size: 12
            },
            colorway: ['#58a6ff', '#f85149', '#a5f3fc', '#fbbf24', '#34d399', '#f472b6', '#c084fc', '#fb7185'],
            margin: { l: 60, r: 60, t: 80, b: 60 },
            showlegend: true,
            legend: {
                orientation: 'v',
                yanchor: 'top',
                y: 0.98,
                xanchor: 'left',
                x: 1.02,
                bgcolor: 'rgba(22, 27, 34, 0.8)',
                bordercolor: '#30363d',
                borderwidth: 1
            },
            hovermode: 'x unified',
            dragmode: 'zoom'
        });

        // Initialize page
        document.addEventListener('DOMContentLoaded', function() {
            initializePage();
        });

        async function initializePage() {
            console.log('🚀 Initializing Enhanced RPN Analysis Page');
            
            try {
                // Validate DOM readiness
                if (!validateDOMReadiness()) {
                    throw new Error('DOM not ready for initialization');
                }

                // Setup event listeners
                setupEventListeners();
                
                // Set default date range for custom picker
                setupDatePickers();
                
                // Load initial data
                await loadCurrentChart();
                
                console.log('✅ Page initialization completed successfully');
                
            } catch (error) {
                console.error('❌ Page initialization failed:', error);
                showErrorState('main', `Initialization failed: ${error.message}`);
            }
        }

        function validateDOMReadiness() {
            const requiredElements = [
                'mainChart', 'dominanceChart', 'binningChart', 'statisticalChart', 'heatmapChart',
                'dataStatus', 'dataInfo'
            ];
            
            for (const elementId of requiredElements) {
                const element = document.getElementById(elementId);
                if (!element) {
                    console.error(`❌ Required element not found: ${elementId}`);
                    return false;
                }
            }
            
            // Verify Plotly is loaded
            if (typeof Plotly === 'undefined') {
                console.error('❌ Plotly.js library not loaded');
                return false;
            }
            
            return true;
        }

        function setupEventListeners() {
            // Time preset buttons
            document.querySelectorAll('.time-preset-btn').forEach(btn => {
                btn.addEventListener('click', function() {
                    selectTimeRange(this.dataset.range);
                });
            });

            // Tab buttons
            document.querySelectorAll('.tab-btn').forEach(btn => {
                btn.addEventListener('click', function() {
                    switchTab(this.dataset.tab);
                });
            });

            // Window resize handler for chart responsiveness
            let resizeTimeout;
            window.addEventListener('resize', function() {
                clearTimeout(resizeTimeout);
                resizeTimeout = setTimeout(() => {
                    resizeCharts();
                }, 250);
            });
        }

        function setupDatePickers() {
            const endDate = new Date();
            const startDate = new Date();
            startDate.setDate(startDate.getDate() - 7);

            document.getElementById('startDate').value = startDate.toISOString().split('T')[0];
            document.getElementById('endDate').value = endDate.toISOString().split('T')[0];
        }

        async function selectTimeRange(range) {
            if (CONFIG.currentTimeRange === range) return;
            
            console.log(`📅 Switching to time range: ${range}`);
            CONFIG.currentTimeRange = range;
            
            // Update UI
            document.querySelectorAll('.time-preset-btn').forEach(btn => {
                btn.classList.toggle('active', btn.dataset.range === range);
            });
            
            // Reload current chart
            await loadCurrentChart();
        }

        async function switchTab(tabName) {
            if (CONFIG.currentTab === tabName) return;
            
            console.log(`🔄 Switching to tab: ${tabName}`);
            CONFIG.currentTab = tabName;
            
            // Update UI
            document.querySelectorAll('.tab-btn').forEach(btn => {
                btn.classList.toggle('active', btn.dataset.tab === tabName);
            });
            
            document.querySelectorAll('.tab-content').forEach(content => {
                content.classList.toggle('active', content.id === `${tabName}-tab`);
            });
            
            // Load chart for new tab if not already loaded
            await loadCurrentChart();
        }

        async function loadCurrentChart() {
            const chartType = CONFIG.currentTab;
            const timeRange = CONFIG.currentTimeRange;
            
            console.log(`📊 Loading chart: ${chartType} for range: ${timeRange}`);
            
            try {
                updateDataStatus('loading', `Loading ${chartType} data...`);
                
                // Get chart container
                const chartContainer = getChartContainer(chartType);
                if (!chartContainer) {
                    throw new Error(`Chart container not found for: ${chartType}`);
                }
                
                // Show loading state
                showLoadingState(chartType);
                
                // Fetch data from API based on chart type
                let apiUrl;
                switch (chartType) {
                    case 'dominance':
                        apiUrl = `${CONFIG.apiBaseUrl}/dominance?time_window=${timeRange}&use_cache=true`;
                        break;
                    case 'binning':
                        apiUrl = `${CONFIG.apiBaseUrl}/binning?time_window=${timeRange}&use_cache=true`;
                        break;
                    case 'statistical':
                        apiUrl = `${CONFIG.apiBaseUrl}/statistical?time_window=${timeRange}&use_cache=true`;
                        break;
                    case 'heatmap':
                        apiUrl = `${CONFIG.apiBaseUrl}/heatmap?time_window=${timeRange}&use_cache=true`;
                        break;
                    default:
                        apiUrl = `${CONFIG.apiBaseUrl}/live?time_window=${timeRange}&use_cache=true`;
                }
                
                const response = await fetch(apiUrl);
                
                if (!response.ok) {
                    throw new Error(`API request failed: ${response.status} ${response.statusText}`);
                }
                
                const data = await response.json();
                
                if (data.status !== 'success') {
                    throw new Error(data.message || 'API returned error status');
                }
                
                // Create chart based on type
                await createChart(chartType, data);
                
                // Update metadata
                updateMetadata(chartType, data.metadata);
                
                // Update data status
                const dataPoints = data.metadata?.data_points || 0;
                const dateRange = data.metadata?.date_range;
                const statusText = `${dataPoints.toLocaleString()} data points`;
                const rangeText = dateRange ? `(${dateRange.start.split('T')[0]} to ${dateRange.end.split('T')[0]})` : '';
                
                updateDataStatus('live', `${statusText} ${rangeText}`);
                
                console.log(`✅ Chart loaded successfully: ${chartType}`);
                
            } catch (error) {
                console.error(`❌ Failed to load chart ${chartType}:`, error);
                showErrorState(chartType, error.message);
                updateDataStatus('error', `Failed to load data: ${error.message}`);
            }
        }

        function getChartContainer(chartType) {
            const containerIds = {
                'main': 'mainChart',
                'dominance': 'dominanceChart',
                'binning': 'binningChart',
                'statistical': 'statisticalChart',
                'heatmap': 'heatmapChart'
            };
            
            const containerId = containerIds[chartType];
            return containerId ? document.getElementById(containerId) : null;
        }

        function showLoadingState(chartType) {
            const container = getChartContainer(chartType);
            if (container) {
                container.innerHTML = `
                    <div class="loading-state">
                        <div class="loading-spinner"></div>
                        <p>Loading ${chartType} analysis...</p>
                    </div>
                `;
            }
        }

        function showErrorState(chartType, errorMessage) {
            const container = getChartContainer(chartType);
            if (container) {
                container.innerHTML = `
                    <div class="error-state">
                        <h4>⚠️ Error Loading Chart</h4>
                        <p>${errorMessage}</p>
                        <button class="apply-btn" style="margin-top: 1rem;" onclick="loadCurrentChart()">
                            Retry
                        </button>
                    </div>
                `;
            }
        }

        async function createChart(chartType, data) {
            const container = getChartContainer(chartType);
            if (!container) return;
            
            // Clear container
            container.innerHTML = '';
            
            try {
                // Prepare chart data and layout
                const chartData = data.data || [];
                let layout = { ...data.layout, ...getBaseLayout(`${chartType.toUpperCase()} Analysis`) };
                
                // Customize layout based on chart type
                layout = customizeLayoutForType(chartType, layout);
                
                // Create Plotly chart
                const config = getPlotlyConfig();
                
                await Plotly.newPlot(container, chartData, layout, config);
                
                // Store chart instance
                chartInstances[chartType] = container;
                
                // Add enhanced interactivity
                addChartInteractivity(container, chartType);
                
                console.log(`✅ Chart created successfully: ${chartType}`);
                
            } catch (plotError) {
                console.error(`❌ Plotly chart creation failed for ${chartType}:`, plotError);
                throw new Error(`Failed to create chart: ${plotError.message || plotError}`);
            }
        }

        function customizeLayoutForType(chartType, baseLayout) {
            const layout = { ...baseLayout };
            
            switch (chartType) {
                case 'main':
                    layout.height = 1000;
                    layout.title.text = '🎯 RPN Comprehensive Analysis';
                    break;
                    
                case 'dominance':
                    layout.height = 900;
                    layout.title.text = '📊 Market Dominance & RPN Correlation';
                    break;
                    
                case 'binning':
                    layout.height = 1100;
                    layout.title.text = '🔥 Market State Binning Analysis';
                    break;
                    
                case 'statistical':
                    layout.height = 800;
                    layout.title.text = '📈 Statistical Analysis & Distributions';
                    break;
                    
                case 'heatmap':
                    layout.height = 600;
                    layout.title.text = '🔥 Feature Correlation Matrix';
                    break;
            }
            
            return layout;
        }

        function addChartInteractivity(container, chartType) {
            // Add hover events for enhanced tooltips
            container.on('plotly_hover', function(data) {
                if (data.points && data.points.length > 0) {
                    const point = data.points[0];
                    console.log(`📍 Hover on ${chartType}:`, point);
                }
            });
            
            // Add click events for drill-down functionality
            container.on('plotly_click', function(data) {
                if (data.points && data.points.length > 0) {
                    const point = data.points[0];
                    console.log(`🖱️ Click on ${chartType}:`, point);
                }
            });
            
            // Add selection events
            container.on('plotly_selected', function(data) {
                if (data && data.points) {
                    console.log(`🔍 Selection on ${chartType}:`, data.points.length, 'points');
                }
            });
        }

        function updateMetadata(chartType, metadata) {
            const metadataContainer = document.getElementById(`${chartType}Metadata`);
            if (!metadataContainer || !metadata) return;
            
            const metadataHTML = `
                <div class="metadata-grid">
                    <div class="metadata-item">
                        <span class="metadata-label">Data Points:</span>
                        <span class="metadata-value">${metadata.data_points?.toLocaleString() || 'N/A'}</span>
                    </div>
                    <div class="metadata-item">
                        <span class="metadata-label">Time Range:</span>
                        <span class="metadata-value">${metadata.time_range || 'N/A'}</span>
                    </div>
                    <div class="metadata-item">
                        <span class="metadata-label">Processing Time:</span>
                        <span class="metadata-value">${metadata.processing_time_ms ? Math.round(metadata.processing_time_ms) + 'ms' : 'N/A'}</span>
                    </div>
                    <div class="metadata-item">
                        <span class="metadata-label">Last Updated:</span>
                        <span class="metadata-value">${metadata.generated_at ? new Date(metadata.generated_at).toLocaleString() : 'N/A'}</span>
                    </div>
                    <div class="metadata-item">
                        <span class="metadata-label">Data Source:</span>
                        <span class="metadata-value">${metadata.table_source || 'btc_features_rpn'}</span>
                    </div>
                    <div class="metadata-item">
                        <span class="metadata-label">Features Available:</span>
                        <span class="metadata-value">${metadata.features_available?.length || 'N/A'}</span>
                    </div>
                </div>
            `;
            
            metadataContainer.innerHTML = metadataHTML;
            metadataContainer.style.display = 'block';
        }

        function updateDataStatus(status, message) {
            const statusElement = document.getElementById('dataStatus');
            const infoElement = document.getElementById('dataInfo');
            
            if (statusElement) {
                statusElement.className = `status-badge status-${status}`;
                statusElement.innerHTML = `<span>●</span> ${getStatusText(status)}`;
            }
            
            if (infoElement) {
                infoElement.textContent = message || '';
            }
        }

        function getStatusText(status) {
            const statusTexts = {
                'live': 'Live Data',
                'loading': 'Loading...',
                'error': 'Error',
                'cached': 'Cached Data'
            };
            return statusTexts[status] || status;
        }

        async function applyCustomRange() {
            const startDate = document.getElementById('startDate').value;
            const endDate = document.getElementById('endDate').value;
            
            if (!startDate || !endDate) {
                alert('Please select both start and end dates');
                return;
            }
            
            if (new Date(startDate) > new Date(endDate)) {
                alert('Start date must be before end date');
                return;
            }
            
            try {
                console.log(`📅 Applying custom range: ${startDate} to ${endDate}`);
                
                updateDataStatus('loading', 'Loading custom date range...');
                
                // Clear active time preset
                document.querySelectorAll('.time-preset-btn').forEach(btn => {
                    btn.classList.remove('active');
                });
                
                // Call custom range API based on current chart type
                let apiUrl;
                switch (CONFIG.currentTab) {
                    case 'dominance':
                        // For now, dominance and statistical use the live endpoint with custom date filtering
                        // You can implement dedicated custom-range endpoints for these later if needed
                        apiUrl = `${CONFIG.apiBaseUrl}/dominance?time_window=custom&use_cache=true`;
                        break;
                    case 'binning':
                        apiUrl = `${CONFIG.apiBaseUrl}/binning?time_window=custom&use_cache=true`;
                        break;
                    case 'statistical':
                        apiUrl = `${CONFIG.apiBaseUrl}/statistical?time_window=custom&use_cache=true`;
                        break;
                    case 'heatmap':
                        apiUrl = `${CONFIG.apiBaseUrl}/heatmap?time_window=custom&use_cache=true`;
                        break;
                    default:
                        apiUrl = `${CONFIG.apiBaseUrl}/custom-range`;
                }
                
                // For chart types other than main, we'll use a simpler approach for now
                let response;
                if (CONFIG.currentTab === 'main') {
                    response = await fetch(apiUrl, {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify({
                            start_date: startDate,
                            end_date: endDate,
                            use_cache: true
                        })
                    });
                } else {
                    // For other chart types, use GET with time_window parameter for now
                    // A full implementation would need POST endpoints for all chart types
                    response = await fetch(`${apiUrl}&start_date=${startDate}&end_date=${endDate}`);
                }
                
                if (!response.ok) {
                    throw new Error(`Custom range request failed: ${response.status}`);
                }
                
                const data = await response.json();
                
                if (data.status !== 'success') {
                    throw new Error(data.message || 'Custom range API returned error');
                }
                
                // Create chart with custom data
                await createChart(CONFIG.currentTab, data);
                updateMetadata(CONFIG.currentTab, data.metadata);
                
                const dataPoints = data.metadata?.data_points || 0;
                updateDataStatus('live', `${dataPoints.toLocaleString()} data points (custom range)`);
                
                CONFIG.currentTimeRange = 'custom';
                
                console.log('✅ Custom range applied successfully');
                
            } catch (error) {
                console.error('❌ Failed to apply custom range:', error);
                showErrorState(CONFIG.currentTab, error.message);
                updateDataStatus('error', `Custom range failed: ${error.message}`);
            }
        }

        function resizeCharts() {
            // Resize all active chart instances
            Object.values(chartInstances).forEach(container => {
                if (container && container.data) {
                    Plotly.Plots.resize(container);
                }
            });
        }

        // Auto-refresh functionality (optional)
        function startAutoRefresh() {
            if (CONFIG.autoRefresh) return;
            
            CONFIG.autoRefresh = setInterval(async () => {
                if (CONFIG.currentTimeRange !== 'custom') {
                    console.log('🔄 Auto-refreshing chart data...');
                    await loadCurrentChart();
                }
            }, CONFIG.updateInterval);
            
            console.log(`🔄 Auto-refresh started (${CONFIG.updateInterval / 1000}s interval)`);
        }

        function stopAutoRefresh() {
            if (CONFIG.autoRefresh) {
                clearInterval(CONFIG.autoRefresh);
                CONFIG.autoRefresh = false;
                console.log('⏹️ Auto-refresh stopped');
            }
        }

        // Utility functions for debugging
        window.rpnDebug = {
            config: CONFIG,
            charts: chartInstances,
            reload: loadCurrentChart,
            switchTab: switchTab,
            selectTimeRange: selectTimeRange
        };

        console.log('🎯 Enhanced RPN Analysis Page - Ready for interaction');
    </script>
</body>
</html>
    """
    
    return HTMLResponse(content=rpn_html)

@app.get("/health", response_model=BaseResponse, tags=["system"])
async def health_check() -> BaseResponse:
    """Health check endpoint"""
    try:
        if dashboard_manager:
            health_status = await dashboard_manager.get_system_status()
            
            if health_status['overall'] == 'healthy':
                return BaseResponse(
                    status=ResponseStatus.SUCCESS,
                    message="System is healthy and operational"
                )
            else:
                return BaseResponse(
                    status=ResponseStatus.WARNING,
                    message=f"System status: {health_status['overall']}"
                )
        else:
            return BaseResponse(
                status=ResponseStatus.ERROR,
                message="Dashboard manager not initialized"
            )
            
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return BaseResponse(
            status=ResponseStatus.ERROR,
            message=f"Health check failed: {str(e)}"
        )

@app.get("/metrics", tags=["system"])
async def get_system_metrics():
    """Get system performance metrics"""
    try:
        if not dashboard_manager:
            raise HTTPException(status_code=503, detail="Dashboard manager not available")
        
        metrics = await dashboard_manager.get_system_metrics()
        return {
            "status": "success",
            "metrics": metrics,
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Metrics collection failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Metrics collection failed: {str(e)}")

# Include routers with version prefix
app.include_router(dashboard_router, prefix="/api/v1/dashboard", tags=["dashboard"])

# Include visualizations router
try:
    from .routers.visualizations import router as visualizations_router
    app.include_router(visualizations_router, prefix="/api/v1/visualizations", tags=["visualizations"])
except ImportError as e:
    logger.warning(f"Could not load visualizations router: {e}")

# Include enhanced RPN demo router
try:
    from .routers.enhanced_rpn_demo import router as enhanced_rpn_router
    app.include_router(enhanced_rpn_router, prefix="/demo", tags=["demo"])
except ImportError as e:
    logger.warning(f"Could not load enhanced RPN demo router: {e}")

# Include features router 
app.include_router(features_router, prefix="", tags=["features"])
# Temporarily disable problematic routers until imports are fixed
# app.include_router(charts_router, prefix="/api/v1/charts", tags=["charts"])
# app.include_router(websocket_router, prefix="/api/v1/websocket", tags=["websocket"])

# Direct WebSocket endpoint (without /api/v1 prefix for simplicity)
# app.include_router(websocket_router, prefix="", tags=["websocket"])

# Development server configuration
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="BTC Dashboard API Server")
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to")
    parser.add_argument("--reload", action="store_true", help="Enable auto-reload")
    parser.add_argument("--log-level", default="info", help="Log level")
    
    args = parser.parse_args()
    
    uvicorn.run(
        "main_new:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level,
        access_log=True,
        server_header=False,
        date_header=False
    )