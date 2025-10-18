"""
Real-time WebSocket Service
===========================

Handles WebSocket connections for real-time dashboard updates.
Provides data streaming and client management.
"""

import asyncio
import json
import weakref
from datetime import datetime, timezone
from typing import Dict, List, Set, Any, Optional, Callable
from dataclasses import dataclass
from enum import Enum

from fastapi import WebSocket, WebSocketDisconnect
import pandas as pd

from ...utils.logging import get_logger
from ...utils.helpers import TimeRangeCalculator
from .data_service import DataService
from .chart_service import ChartService

logger = get_logger('websocket')

class MessageType(Enum):
    """WebSocket message types"""
    SYSTEM_STATUS = "system_status"
    DASHBOARD_DATA = "dashboard_data"
    CHART_UPDATE = "chart_update"
    FEATURE_UPDATE = "feature_update"
    ERROR = "error"
    PING = "ping"
    PONG = "pong"

@dataclass
class ClientInfo:
    """Information about connected WebSocket client"""
    websocket: WebSocket
    client_id: str
    connected_at: datetime
    last_ping: datetime
    subscriptions: Set[str]  # Categories client is subscribed to
    active_time_range: str = "all"

class WebSocketManager:
    """Manages WebSocket connections and message distribution"""
    
    def __init__(self, data_service: DataService, chart_service: ChartService):
        self.data_service = data_service
        self.chart_service = chart_service
        self.clients: Dict[str, ClientInfo] = {}
        self._update_task: Optional[asyncio.Task] = None
        self._ping_task: Optional[asyncio.Task] = None
        
        # Use WeakSet to avoid memory leaks
        self._change_listeners: weakref.WeakSet = weakref.WeakSet()
        
    async def connect(self, websocket: WebSocket, client_id: str) -> bool:
        """
        Accept new WebSocket connection
        
        Args:
            websocket: WebSocket instance
            client_id: Unique client identifier
            
        Returns:
            bool: True if connection successful
        """
        try:
            await websocket.accept()
            
            client_info = ClientInfo(
                websocket=websocket,
                client_id=client_id,
                connected_at=datetime.now(timezone.utc),
                last_ping=datetime.now(timezone.utc),
                subscriptions={"all"}  # Default subscribe to all updates
            )
            
            self.clients[client_id] = client_info
            
            # Start background tasks if first client
            if len(self.clients) == 1:
                await self._start_background_tasks()
            
            logger.info(
                f"WebSocket client connected: {client_id}",
                extra={
                    'category': 'websocket',
                    'component': 'connection',
                    'client_id': client_id,
                    'total_clients': len(self.clients)
                }
            )
            
            # Send initial system status
            await self._send_system_status(client_id)
            
            return True
            
        except Exception as e:
            logger.error(
                f"Error connecting WebSocket client {client_id}: {e}",
                extra={
                    'category': 'websocket',
                    'component': 'connection',
                    'client_id': client_id,
                    'error': str(e)
                }
            )
            return False
    
    async def disconnect(self, client_id: str):
        """
        Disconnect WebSocket client
        
        Args:
            client_id: Client identifier
        """
        if client_id in self.clients:
            del self.clients[client_id]
            
            # Stop background tasks if no clients
            if len(self.clients) == 0:
                await self._stop_background_tasks()
            
            logger.info(
                f"WebSocket client disconnected: {client_id}",
                extra={
                    'category': 'websocket',
                    'component': 'connection',
                    'client_id': client_id,
                    'total_clients': len(self.clients)
                }
            )
    
    async def handle_message(self, client_id: str, message: dict):
        """
        Handle incoming WebSocket message
        
        Args:
            client_id: Client identifier
            message: Parsed JSON message
        """
        try:
            msg_type = message.get('type')
            data = message.get('data', {})
            
            if msg_type == MessageType.PING.value:
                await self._handle_ping(client_id)
                
            elif msg_type == "subscribe":
                await self._handle_subscription(client_id, data.get('categories', []))
                
            elif msg_type == "time_range_change":
                await self._handle_time_range_change(client_id, data.get('time_range', 'all'))
                
            elif msg_type == "request_dashboard_data":
                await self._handle_dashboard_data_request(client_id, data.get('time_range', 'all'))
                
            else:
                logger.warning(
                    f"Unknown message type from client {client_id}: {msg_type}",
                    extra={
                        'category': 'websocket',
                        'component': 'message_handling',
                        'client_id': client_id,
                        'message_type': msg_type
                    }
                )
                
        except Exception as e:
            logger.error(
                f"Error handling message from client {client_id}: {e}",
                extra={
                    'category': 'websocket',
                    'component': 'message_handling',
                    'client_id': client_id,
                    'error': str(e)
                }
            )
            
            await self._send_error(client_id, f"Error processing message: {str(e)}")
    
    async def broadcast_update(self, update_type: MessageType, data: dict, categories: Optional[List[str]] = None):
        """
        Broadcast update to relevant clients
        
        Args:
            update_type: Type of update
            data: Update data
            categories: Categories to update (None for all)
        """
        if not self.clients:
            return
            
        message = {
            'type': update_type.value,
            'data': data,
            'timestamp': datetime.now(timezone.utc).isoformat()
        }
        
        # Determine which clients to notify
        target_clients = []
        for client_id, client_info in self.clients.items():
            # Check if client is subscribed to any of the categories
            if categories is None or "all" in client_info.subscriptions:
                target_clients.append(client_id)
            elif any(cat in client_info.subscriptions for cat in categories):
                target_clients.append(client_id)
        
        # Send to target clients
        tasks = []
        for client_id in target_clients:
            tasks.append(self._send_to_client(client_id, message))
        
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
            
            logger.info(
                f"Broadcast {update_type.value} to {len(target_clients)} clients",
                extra={
                    'category': 'websocket',
                    'component': 'broadcast',
                    'update_type': update_type.value,
                    'target_clients': len(target_clients),
                    'categories': categories
                }
            )
    
    async def _send_to_client(self, client_id: str, message: dict):
        """Send message to specific client"""
        if client_id not in self.clients:
            return
            
        try:
            await self.clients[client_id].websocket.send_text(json.dumps(message))
        except Exception as e:
            logger.error(
                f"Error sending message to client {client_id}: {e}",
                extra={
                    'category': 'websocket',
                    'component': 'send',
                    'client_id': client_id,
                    'error': str(e)
                }
            )
            # Remove disconnected client
            await self.disconnect(client_id)
    
    async def _handle_ping(self, client_id: str):
        """Handle ping message"""
        if client_id in self.clients:
            self.clients[client_id].last_ping = datetime.now(timezone.utc)
            
        await self._send_to_client(client_id, {
            'type': MessageType.PONG.value,
            'timestamp': datetime.now(timezone.utc).isoformat()
        })
    
    async def _handle_subscription(self, client_id: str, categories: List[str]):
        """Handle subscription update"""
        if client_id in self.clients:
            self.clients[client_id].subscriptions = set(categories) if categories else {"all"}
            
            logger.info(
                f"Client {client_id} subscription updated",
                extra={
                    'category': 'websocket',
                    'component': 'subscription',
                    'client_id': client_id,
                    'subscriptions': list(self.clients[client_id].subscriptions)
                }
            )
    
    async def _handle_time_range_change(self, client_id: str, time_range: str):
        """Handle time range change"""
        if client_id in self.clients:
            self.clients[client_id].active_time_range = time_range
            
            # Send updated dashboard data for new time range
            await self._handle_dashboard_data_request(client_id, time_range)
    
    async def _handle_dashboard_data_request(self, client_id: str, time_range: str = "all"):
        """Handle dashboard data request"""
        try:
            # Get dashboard data for specified time range
            dashboard_data = await self.data_service.get_dashboard_overview(time_range)
            
            await self._send_to_client(client_id, {
                'type': MessageType.DASHBOARD_DATA.value,
                'data': dashboard_data,
                'time_range': time_range,
                'timestamp': datetime.now(timezone.utc).isoformat()
            })
            
        except Exception as e:
            await self._send_error(client_id, f"Error fetching dashboard data: {str(e)}")
    
    async def _send_system_status(self, client_id: str):
        """Send system status to client"""
        try:
            status_data = {
                'server_time': datetime.now(timezone.utc).isoformat(),
                'connected_clients': len(self.clients),
                'data_service_status': 'active',
                'chart_service_status': 'active'
            }
            
            await self._send_to_client(client_id, {
                'type': MessageType.SYSTEM_STATUS.value,
                'data': status_data
            })
            
        except Exception as e:
            logger.error(f"Error sending system status: {e}")
    
    async def _send_error(self, client_id: str, error_message: str):
        """Send error message to client"""
        await self._send_to_client(client_id, {
            'type': MessageType.ERROR.value,
            'data': {'error': error_message},
            'timestamp': datetime.now(timezone.utc).isoformat()
        })
    
    async def _start_background_tasks(self):
        """Start background tasks for updates and health checks"""
        if self._update_task is None or self._update_task.done():
            self._update_task = asyncio.create_task(self._periodic_updates())
            
        if self._ping_task is None or self._ping_task.done():
            self._ping_task = asyncio.create_task(self._health_check())
            
        logger.info("WebSocket background tasks started")
    
    async def _stop_background_tasks(self):
        """Stop background tasks"""
        if self._update_task and not self._update_task.done():
            self._update_task.cancel()
            try:
                await self._update_task
            except asyncio.CancelledError:
                pass
                
        if self._ping_task and not self._ping_task.done():
            self._ping_task.cancel()
            try:
                await self._ping_task
            except asyncio.CancelledError:
                pass
                
        logger.info("WebSocket background tasks stopped")
    
    async def _periodic_updates(self):
        """Periodic system updates"""
        while True:
            try:
                await asyncio.sleep(30)  # Update every 30 seconds
                
                if self.clients:
                    # Send system status update
                    status_data = {
                        'server_time': datetime.now(timezone.utc).isoformat(),
                        'connected_clients': len(self.clients),
                        'data_service_status': 'active',
                        'chart_service_status': 'active'
                    }
                    
                    await self.broadcast_update(MessageType.SYSTEM_STATUS, status_data)
                    
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in periodic updates: {e}")
    
    async def _health_check(self):
        """Health check and cleanup disconnected clients"""
        while True:
            try:
                await asyncio.sleep(60)  # Check every minute
                
                current_time = datetime.now(timezone.utc)
                disconnected_clients = []
                
                for client_id, client_info in self.clients.items():
                    # Check if client hasn't pinged in 5 minutes
                    if (current_time - client_info.last_ping).total_seconds() > 300:
                        disconnected_clients.append(client_id)
                
                # Remove disconnected clients
                for client_id in disconnected_clients:
                    await self.disconnect(client_id)
                    
                if disconnected_clients:
                    logger.info(f"Cleaned up {len(disconnected_clients)} inactive clients")
                    
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Error in health check: {e}")

class RealtimeService:
    """
    Real-time service for dashboard updates
    Integrates with data changes and WebSocket manager
    """
    
    def __init__(self, data_service: DataService, chart_service: ChartService):
        self.data_service = data_service
        self.chart_service = chart_service
        self.websocket_manager = WebSocketManager(data_service, chart_service)
        
        # Set up data change callbacks
        self.data_service.add_change_listener(self._on_data_change)
    
    async def handle_websocket(self, websocket: WebSocket, client_id: str):
        """Handle WebSocket connection lifecycle"""
        connected = await self.websocket_manager.connect(websocket, client_id)
        
        if not connected:
            return
            
        try:
            while True:
                # Receive message from client
                data = await websocket.receive_text()
                message = json.loads(data)
                
                # Handle message
                await self.websocket_manager.handle_message(client_id, message)
                
        except WebSocketDisconnect:
            await self.websocket_manager.disconnect(client_id)
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON from client {client_id}: {e}")
            await self.websocket_manager._send_error(client_id, "Invalid JSON message")
        except Exception as e:
            logger.error(f"WebSocket error for client {client_id}: {e}")
            await self.websocket_manager.disconnect(client_id)
    
    async def _on_data_change(self, change_info: Dict[str, Any]):
        """
        Handle data change notifications
        
        Args:
            change_info: Information about the data change
        """
        try:
            change_type = change_info.get('type', 'unknown')
            affected_categories = change_info.get('categories', ['all'])
            
            if change_type == 'features_updated':
                # Broadcast feature update
                await self.websocket_manager.broadcast_update(
                    MessageType.FEATURE_UPDATE,
                    {
                        'categories': affected_categories,
                        'last_updated': change_info.get('timestamp', datetime.now(timezone.utc).isoformat())
                    },
                    affected_categories
                )
                
            elif change_type == 'dashboard_data_updated':
                # Broadcast dashboard data update
                dashboard_data = await self.data_service.get_dashboard_overview()
                await self.websocket_manager.broadcast_update(
                    MessageType.DASHBOARD_DATA,
                    dashboard_data
                )
                
        except Exception as e:
            logger.error(f"Error handling data change: {e}")
    
    async def trigger_chart_update(self, categories: List[str], time_range: str = "all"):
        """
        Manually trigger chart update for specific categories
        
        Args:
            categories: Categories to update
            time_range: Time range for charts
        """
        try:
            update_data = {
                'categories': categories,
                'time_range': time_range,
                'timestamp': datetime.now(timezone.utc).isoformat()
            }
            
            await self.websocket_manager.broadcast_update(
                MessageType.CHART_UPDATE,
                update_data,
                categories
            )
            
            logger.info(f"Triggered chart update for categories: {categories}")
            
        except Exception as e:
            logger.error(f"Error triggering chart update: {e}")