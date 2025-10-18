"""
Logging Dependencies
===================

FastAPI dependencies for request logging and tracking.
"""

from typing import Optional
from datetime import datetime
from fastapi import Request, Depends

from ...utils.logging import get_logger

def get_request_logger(category: str = "api"):
    """Get request-specific logger"""
    return get_logger(category)

def log_request(request: Request, logger = Depends(get_request_logger)):
    """
    Dependency to log incoming requests
    
    Args:
        request: FastAPI request object
        logger: Logger instance
    """
    request_id = getattr(request.state, 'request_id', 'unknown')
    
    logger.info(
        f"Request received: {request.method} {request.url.path}",
        extra={
            'category': 'api',
            'component': 'request_logging',
            'method': request.method,
            'path': request.url.path,
            'query_params': dict(request.query_params),
            'client_ip': request.client.host if request.client else 'unknown',
            'user_agent': request.headers.get('user-agent', 'unknown'),
            'request_id': request_id
        }
    )
    
    return logger