"""
Enhanced RPN Demo Router
========================

Simple Flask route to serve the enhanced RPN visualization page for demonstration.
"""

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import logging

router = APIRouter()
logger = logging.getLogger(__name__)

# Set up templates
templates = Jinja2Templates(directory="frontend/templates")

@router.get("/rpn-enhanced", response_class=HTMLResponse)
async def enhanced_rpn_demo(request: Request):
    """
    Serve the enhanced RPN analysis page
    
    Returns:
        HTML page with enhanced RPN visualization
    """
    try:
        return templates.TemplateResponse("rpn_enhanced.html", {
            "request": request,
            "title": "Enhanced RPN Analysis",
            "description": "Comprehensive RPN visualization with custom date ranges and advanced analytics"
        })
        
    except Exception as e:
        logger.error(f"Error serving enhanced RPN page: {e}")
        return HTMLResponse(
            content=f"<h1>Error</h1><p>Failed to load enhanced RPN page: {str(e)}</p>",
            status_code=500
        )