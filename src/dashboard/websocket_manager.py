"""
WebSocket Manager for Real-time Dashboard Updates
=================================================

Handles WebSocket connections for streaming data updates to dashboard clients.
Supports multiple channels for different types of real-time data.
"""

import asyncio
import json
import logging
from typing import Dict, List, Set, Any, Optional, Callable
from datetime import datetime, timedelta
from fastapi import WebSocket, WebSocketDisconnect
import pandas as pd
from asyncio import Lock

from .visualization_service import VisualizationService

logger = logging.getLogger(__name__)

class ConnectionManager:
    """
    Manages WebSocket connections and handles message broadcasting
    """
    
    def __init__(self):
        # Active connections grouped by subscription type
        self.active_connections: Dict[str, Set[WebSocket]] = {}
        self.connection_metadata: Dict[WebSocket, Dict[str, Any]] = {}
        self.lock = Lock()
        
    async def connect(self, websocket: WebSocket, channel: str = "default"):
        """
        Accept new WebSocket connection and add to channel
        
        Args:
            websocket: WebSocket connection
            channel: Channel to subscribe to
        """
        await websocket.accept()
        
        async with self.lock:
            if channel not in self.active_connections:
                self.active_connections[channel] = set()
            
            self.active_connections[channel].add(websocket)
            self.connection_metadata[websocket] = {
                "channel": channel,
                "connected_at": datetime.now(),
                "last_ping": datetime.now()
            }
        
        logger.info(f"WebSocket connected to channel '{channel}'. Total connections: {self.get_connection_count()}")
    
    async def disconnect(self, websocket: WebSocket):
        """
        Remove WebSocket connection from all channels
        
        Args:
            websocket: WebSocket connection to remove
        """
        async with self.lock:
            # Find and remove from all channels
            for channel_connections in self.active_connections.values():
                channel_connections.discard(websocket)
            
            # Remove metadata
            if websocket in self.connection_metadata:
                del self.connection_metadata[websocket]
        
        logger.info(f"WebSocket disconnected. Total connections: {self.get_connection_count()}")
    
    async def send_personal_message(self, message: dict, websocket: WebSocket):
        """
        Send message to specific WebSocket connection
        
        Args:
            message: Message to send
            websocket: Target WebSocket connection
        """
        try:
            await websocket.send_text(json.dumps(message))
        except Exception as e:
            logger.error(f"Error sending personal message: {e}")
            await self.disconnect(websocket)
    
    async def broadcast_to_channel(self, message: dict, channel: str):
        """
        Broadcast message to all connections in a channel
        
        Args:
            message: Message to broadcast
            channel: Target channel
        """
        if channel not in self.active_connections:
            return
        
        disconnected_connections = set()
        
        for connection in self.active_connections[channel].copy():
            try:
                await connection.send_text(json.dumps(message))
            except WebSocketDisconnect:
                disconnected_connections.add(connection)
            except Exception as e:
                logger.error(f"Error broadcasting to connection: {e}")
                disconnected_connections.add(connection)
        
        # Clean up disconnected connections
        for connection in disconnected_connections:
            await self.disconnect(connection)
    
    async def broadcast_to_all(self, message: dict):
        """
        Broadcast message to all active connections
        
        Args:
            message: Message to broadcast
        """
        for channel in self.active_connections.keys():
            await self.broadcast_to_channel(message, channel)
    
    def get_connection_count(self) -> int:
        """Get total number of active connections"""
        return sum(len(connections) for connections in self.active_connections.values())
    
    def get_channel_info(self) -> Dict[str, int]:
        """Get connection count per channel"""
        return {channel: len(connections) for channel, connections in self.active_connections.items()}
    
    async def ping_all_connections(self):
        """Send ping to all connections to keep them alive"""
        ping_message = {
            "type": "ping",
            "timestamp": datetime.now().isoformat()
        }
        await self.broadcast_to_all(ping_message)

class WebSocketManager:
    """
    Main WebSocket manager for dashboard real-time updates
    """
    
    def __init__(self, visualization_service: VisualizationService):
        self.viz_service = visualization_service
        self.connection_manager = ConnectionManager()
        self.update_tasks: Dict[str, asyncio.Task] = {}
        self.running = False
        
        # Channel configurations
        self.channel_configs = {
            "price_updates": {
                "update_interval": 10,  # seconds
                "data_source": "price_data"
            },
            "feature_updates": {
                "update_interval": 30,  # seconds
                "data_source": "feature_data"
            },
            "signal_updates": {
                "update_interval": 60,  # seconds
                "data_source": "signal_data"
            },
            "model_training": {
                "update_interval": 5,  # seconds
                "data_source": "training_status"
            },
            "portfolio_updates": {
                "update_interval": 30,  # seconds
                "data_source": "portfolio_data"
            }
        }
    
    async def connect_client(self, websocket: WebSocket, channel: str = "default"):
        """
        Connect new client to specified channel
        
        Args:
            websocket: WebSocket connection
            channel: Channel to subscribe to
        """
        await self.connection_manager.connect(websocket, channel)
        
        # Send initial data to new client
        await self.send_initial_data(websocket, channel)
        
        # Start update task for this channel if not running
        if channel not in self.update_tasks and channel in self.channel_configs:
            self.update_tasks[channel] = asyncio.create_task(
                self.update_loop(channel)
            )
    
    async def disconnect_client(self, websocket: WebSocket):
        """
        Disconnect client and clean up
        
        Args:
            websocket: WebSocket connection
        """
        await self.connection_manager.disconnect(websocket)
    
    async def send_initial_data(self, websocket: WebSocket, channel: str):
        """
        Send initial data to newly connected client
        
        Args:
            websocket: WebSocket connection
            channel: Channel the client subscribed to
        """
        try:
            initial_data = await self.get_initial_channel_data(channel)
            if initial_data:
                await self.connection_manager.send_personal_message(initial_data, websocket)
        except Exception as e:
            logger.error(f"Error sending initial data for channel {channel}: {e}")
    
    async def get_initial_channel_data(self, channel: str) -> Optional[Dict[str, Any]]:
        """
        Get initial data for a specific channel
        
        Args:
            channel: Channel name
            
        Returns:
            Initial data for the channel
        """
        try:
            if channel == "price_updates":
                return {
                    "type": "initial_data",
                    "channel": channel,
                    "data": await self.get_current_price_data(),
                    "timestamp": datetime.now().isoformat()
                }
            
            elif channel == "feature_updates":
                return {
                    "type": "initial_data",
                    "channel": channel,
                    "data": await self.get_latest_features(),
                    "timestamp": datetime.now().isoformat()
                }
            
            elif channel == "signal_updates":
                return {
                    "type": "initial_data",
                    "channel": channel,
                    "data": await self.get_latest_signals(),
                    "timestamp": datetime.now().isoformat()
                }
            
            elif channel == "model_training":
                return {
                    "type": "initial_data",
                    "channel": channel,
                    "data": await self.get_training_status(),
                    "timestamp": datetime.now().isoformat()
                }
            
            elif channel == "portfolio_updates":
                return {
                    "type": "initial_data",
                    "channel": channel,
                    "data": await self.get_portfolio_status(),
                    "timestamp": datetime.now().isoformat()
                }
            
        except Exception as e:
            logger.error(f"Error getting initial data for {channel}: {e}")
        
        return None
    
    async def update_loop(self, channel: str):
        """
        Main update loop for a specific channel
        
        Args:
            channel: Channel to send updates for
        """
        if channel not in self.channel_configs:
            logger.error(f"No configuration found for channel: {channel}")
            return
        
        config = self.channel_configs[channel]
        update_interval = config["update_interval"]
        
        logger.info(f"Starting update loop for channel '{channel}' with {update_interval}s interval")
        
        while self.running:
            try:
                # Get updated data for channel
                update_data = await self.get_channel_update(channel)
                
                if update_data:
                    # Broadcast to all clients in channel
                    await self.connection_manager.broadcast_to_channel(update_data, channel)
                
                # Wait for next update
                await asyncio.sleep(update_interval)
                
            except Exception as e:
                logger.error(f"Error in update loop for channel {channel}: {e}")
                await asyncio.sleep(update_interval)  # Continue after error
    
    async def get_channel_update(self, channel: str) -> Optional[Dict[str, Any]]:
        """
        Get update data for specific channel
        
        Args:
            channel: Channel name
            
        Returns:
            Update data for the channel
        """
        try:
            if channel == "price_updates":
                data = await self.get_current_price_data()
                if data:
                    return {
                        "type": "update",
                        "channel": channel,
                        "data": data,
                        "timestamp": datetime.now().isoformat()
                    }
            
            elif channel == "feature_updates":
                data = await self.get_latest_features()
                if data:
                    return {
                        "type": "update",
                        "channel": channel,
                        "data": data,
                        "timestamp": datetime.now().isoformat()
                    }
            
            elif channel == "signal_updates":
                data = await self.get_latest_signals()
                if data:
                    return {
                        "type": "update",
                        "channel": channel,
                        "data": data,
                        "timestamp": datetime.now().isoformat()
                    }
            
        except Exception as e:
            logger.error(f"Error getting update for channel {channel}: {e}")
        
        return None
    
    async def start(self):
        """Start the WebSocket manager"""
        self.running = True
        logger.info("WebSocket manager started")
    
    async def stop(self):
        """Stop the WebSocket manager and cancel all tasks"""
        self.running = False
        
        # Cancel all update tasks
        for task in self.update_tasks.values():
            task.cancel()
        
        # Wait for tasks to complete
        if self.update_tasks:
            await asyncio.gather(*self.update_tasks.values(), return_exceptions=True)
        
        self.update_tasks.clear()
        logger.info("WebSocket manager stopped")
    
    # Data retrieval methods (to be implemented based on your data sources)
    
    async def get_current_price_data(self) -> Optional[Dict[str, Any]]:
        """Get current BTC price data"""
        try:
            if self.viz_service.data_reader:
                # Get latest price from database
                data = self.viz_service.viz_agent.get_data_from_database(time_window="5m")
                if not data.empty and 'price_usd' in data.columns:
                    latest_price = data.iloc[-1]
                    return {
                        "price": float(latest_price['price_usd']),
                        "timestamp": latest_price['time'].isoformat() if 'time' in data.columns else datetime.now().isoformat(),
                        "change_24h": self.calculate_24h_change(data) if len(data) > 1 else 0.0
                    }
        except Exception as e:
            logger.error(f"Error getting current price data: {e}")
        return None
    
    async def get_latest_features(self) -> Optional[Dict[str, Any]]:
        """Get latest feature values"""
        try:
            if self.viz_service.data_reader:
                data = self.viz_service.viz_agent.get_data_from_database(time_window="5m")
                if not data.empty:
                    latest = data.iloc[-1]
                    
                    # Get key features
                    features = {}
                    for col in data.columns:
                        if col != 'time' and pd.api.types.is_numeric_dtype(data[col]):
                            features[col] = float(latest[col])
                    
                    return {
                        "features": features,
                        "timestamp": latest['time'].isoformat() if 'time' in data.columns else datetime.now().isoformat()
                    }
        except Exception as e:
            logger.error(f"Error getting latest features: {e}")
        return None
    
    async def get_latest_signals(self) -> Optional[Dict[str, Any]]:
        """Get latest trading signals"""
        try:
            # This would integrate with your signal generation system
            return {
                "active_signal": "HOLD",
                "confidence": 0.75,
                "signal_type": "trend_following",
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            logger.error(f"Error getting latest signals: {e}")
        return None
    
    async def get_training_status(self) -> Optional[Dict[str, Any]]:
        """Get model training status"""
        try:
            # This would integrate with your model training system
            return {
                "status": "idle",
                "progress": 0,
                "current_epoch": 0,
                "total_epochs": 0,
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            logger.error(f"Error getting training status: {e}")
        return None
    
    async def get_portfolio_status(self) -> Optional[Dict[str, Any]]:
        """Get portfolio status"""
        try:
            # This would integrate with your portfolio tracking system
            return {
                "total_equity": 100000.0,
                "unrealized_pnl": 0.0,
                "realized_pnl": 0.0,
                "timestamp": datetime.now().isoformat()
            }
        except Exception as e:
            logger.error(f"Error getting portfolio status: {e}")
        return None
    
    def calculate_24h_change(self, data: pd.DataFrame) -> float:
        """Calculate 24h price change percentage"""
        try:
            if 'price_usd' in data.columns and len(data) >= 2:
                current_price = data.iloc[-1]['price_usd']
                # Find price from 24h ago (approximate)
                time_24h_ago = data.iloc[-1]['time'] - timedelta(hours=24)
                closest_idx = (data['time'] - time_24h_ago).abs().idxmin()
                old_price = data.loc[closest_idx, 'price_usd']
                
                if old_price > 0:
                    return ((current_price - old_price) / old_price) * 100
        except Exception as e:
            logger.error(f"Error calculating 24h change: {e}")
        return 0.0
    
    def get_status(self) -> Dict[str, Any]:
        """Get WebSocket manager status"""
        return {
            "running": self.running,
            "total_connections": self.connection_manager.get_connection_count(),
            "channels": self.connection_manager.get_channel_info(),
            "active_tasks": list(self.update_tasks.keys()),
            "supported_channels": list(self.channel_configs.keys())
        }