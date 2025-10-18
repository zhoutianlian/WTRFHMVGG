"""
WebSocket API Routes
===================

FastAPI routes for WebSocket connections and real-time communication.
"""

import uuid
from datetime import datetime
from typing import Dict, Any, List, Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Depends, HTTPException, status
from fastapi.responses import JSONResponse

from ..dependencies.database import get_dashboard_manager
from ..dependencies.logging import get_request_logger
from ..models.responses import BaseResponse, ResponseStatus
from ...dashboard.core.manager import DashboardManager
from ...dashboard.services.realtime_service import RealtimeService

router = APIRouter()
logger = get_request_logger('websocket')

# Global realtime service instance (will be initialized by lifespan)
_realtime_service: Optional[RealtimeService] = None

def get_realtime_service(dashboard_manager: DashboardManager = Depends(get_dashboard_manager)) -> RealtimeService:
    """
    Dependency to get realtime service instance
    
    Returns:
        RealtimeService instance
    """
    global _realtime_service
    
    if _realtime_service is None:
        _realtime_service = RealtimeService(
            dashboard_manager.data_service,
            dashboard_manager.chart_service
        )
    
    return _realtime_service

@router.websocket("/ws/{channel}")
async def websocket_endpoint(
    websocket: WebSocket, 
    channel: str,
    realtime_service: RealtimeService = Depends(get_realtime_service)
):
    """
    WebSocket endpoint for real-time dashboard updates
    
    Args:
        websocket: WebSocket connection
        channel: Connection channel (dashboard, features, charts, system)
    """
    # Generate unique client ID
    client_id = f"{channel}_{uuid.uuid4().hex[:8]}"
    
    # Validate channel
    valid_channels = ['dashboard', 'features', 'charts', 'system', 'all']
    if channel not in valid_channels:
        await websocket.close(code=4000, reason=f"Invalid channel: {channel}")
        return
    
    logger.info(
        f"WebSocket connection attempt: channel={channel}, client_id={client_id}",
        extra={
            'category': 'websocket',
            'component': 'connection',
            'channel': channel,
            'client_id': client_id
        }
    )
    
    try:
        # Handle WebSocket lifecycle through realtime service
        await realtime_service.handle_websocket(websocket, client_id)
        
    except WebSocketDisconnect:
        logger.info(
            f"WebSocket client disconnected: {client_id}",
            extra={
                'category': 'websocket',
                'component': 'disconnect',
                'client_id': client_id,
                'channel': channel
            }
        )
    except Exception as e:
        logger.error(
            f"WebSocket error for client {client_id}: {str(e)}",
            extra={
                'category': 'websocket',
                'component': 'error',
                'client_id': client_id,
                'channel': channel,
                'error': str(e)
            }
        )

@router.get("/status")
async def get_websocket_status(
    realtime_service: RealtimeService = Depends(get_realtime_service)
) -> Dict[str, Any]:
    """
    Get WebSocket service status and statistics
    
    Returns:
        WebSocket service status information
    """
    try:
        status_info = {
            'service_status': 'active',
            'connected_clients': len(realtime_service.websocket_manager.clients),
            'active_channels': list(set(
                client_info.subscriptions
                for client_info in realtime_service.websocket_manager.clients.values()
                for subscription in client_info.subscriptions
            )),
            'uptime_seconds': (datetime.now() - 
                             next(iter(realtime_service.websocket_manager.clients.values())).connected_at
                             if realtime_service.websocket_manager.clients else datetime.now()).total_seconds(),
            'background_tasks_running': (
                realtime_service.websocket_manager._update_task is not None and
                not realtime_service.websocket_manager._update_task.done()
            )
        }
        
        return {
            'status': 'success',
            'data': status_info,
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error getting WebSocket status: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Status check failed: {str(e)}")

@router.get("/clients")
async def get_connected_clients(
    realtime_service: RealtimeService = Depends(get_realtime_service)
) -> Dict[str, Any]:
    """
    Get information about connected WebSocket clients
    
    Returns:
        Connected clients information
    """
    try:
        clients_info = []
        
        for client_id, client_info in realtime_service.websocket_manager.clients.items():
            clients_info.append({
                'client_id': client_id,
                'connected_at': client_info.connected_at.isoformat(),
                'last_ping': client_info.last_ping.isoformat(),
                'subscriptions': list(client_info.subscriptions),
                'active_time_range': client_info.active_time_range,
                'connection_duration_seconds': (datetime.now() - client_info.connected_at).total_seconds()
            })
        
        return {
            'status': 'success',
            'data': {
                'total_clients': len(clients_info),
                'clients': clients_info
            },
            'timestamp': datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error getting client information: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Client info retrieval failed: {str(e)}")

@router.post("/broadcast")
async def broadcast_message(
    message_type: str,
    message_data: Dict[str, Any],
    channels: Optional[List[str]] = None,
    realtime_service: RealtimeService = Depends(get_realtime_service)
) -> BaseResponse:
    """
    Manually broadcast a message to WebSocket clients
    
    Args:
        message_type: Type of message to broadcast
        message_data: Message data to send
        channels: Specific channels to broadcast to (optional)
        
    Returns:
        Broadcast result
    """
    try:
        from ...dashboard.services.realtime_service import MessageType
        
        # Validate message type
        valid_types = [msg_type.value for msg_type in MessageType]
        if message_type not in valid_types:
            raise HTTPException(
                status_code=400, 
                detail=f"Invalid message type. Valid types: {valid_types}"
            )
        
        # Convert string to MessageType enum
        msg_type = MessageType(message_type)
        
        # Broadcast message
        await realtime_service.websocket_manager.broadcast_update(
            msg_type,
            message_data,
            channels
        )
        
        return BaseResponse(
            status=ResponseStatus.SUCCESS,
            message=f"Message broadcast successfully to {len(realtime_service.websocket_manager.clients)} clients"
        )
        
    except Exception as e:
        logger.error(f"Error broadcasting message: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Broadcast failed: {str(e)}")

@router.post("/trigger-chart-update")
async def trigger_chart_update(
    categories: List[str],
    time_range: str = "all",
    realtime_service: RealtimeService = Depends(get_realtime_service)
) -> BaseResponse:
    """
    Manually trigger a chart update for specific categories
    
    Args:
        categories: Categories to update
        time_range: Time range for the update
        
    Returns:
        Update trigger result
    """
    try:
        await realtime_service.trigger_chart_update(categories, time_range)
        
        return BaseResponse(
            status=ResponseStatus.SUCCESS,
            message=f"Chart update triggered for categories: {', '.join(categories)}"
        )
        
    except Exception as e:
        logger.error(f"Error triggering chart update: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Chart update trigger failed: {str(e)}")

@router.get("/channels")
async def get_available_channels() -> Dict[str, Any]:
    """
    Get list of available WebSocket channels
    
    Returns:
        Available channels information
    """
    channels_info = {
        'dashboard': {
            'description': 'Main dashboard data and system status updates',
            'message_types': ['dashboard_data', 'system_status']
        },
        'features': {
            'description': 'Feature data and calculation updates',
            'message_types': ['feature_update']
        },
        'charts': {
            'description': 'Chart generation and visualization updates',
            'message_types': ['chart_update']
        },
        'system': {
            'description': 'System health, metrics, and administrative updates',
            'message_types': ['system_status']
        },
        'all': {
            'description': 'Subscribe to all available update types',
            'message_types': ['dashboard_data', 'feature_update', 'chart_update', 'system_status']
        }
    }
    
    return {
        'status': 'success',
        'data': {
            'channels': channels_info,
            'websocket_url_pattern': '/ws/{channel}',
            'example_urls': [
                '/ws/dashboard',
                '/ws/features', 
                '/ws/charts',
                '/ws/system',
                '/ws/all'
            ]
        },
        'timestamp': datetime.now().isoformat()
    }