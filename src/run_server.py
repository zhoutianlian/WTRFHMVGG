#!/usr/bin/env python3
"""
BTC Dashboard Server Startup
============================

Startup script for the BTC quantitative trading dashboard API server.
"""

import sys
import os
import asyncio
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

def main():
    """Start the dashboard server"""
    print("🚀 Starting BTC Dashboard API Server...")
    print("=" * 50)
    
    try:
        import uvicorn
        
        # Configuration
        config = {
            'app': 'src.api.main_new:app',
            'host': '0.0.0.0',
            'port': 8000,
            'reload': False,  # Set to True for development
            'log_level': 'info',
            'access_log': True,
            'server_header': False,
            'date_header': False
        }
        
        print(f"🌐 Server will be available at:")
        print(f"   • API: http://localhost:8000/")
        print(f"   • Docs: http://localhost:8000/docs")
        print(f"   • ReDoc: http://localhost:8000/redoc")
        print(f"   • WebSocket: ws://localhost:8000/ws/dashboard")
        print()
        print("📊 Available API endpoints:")
        print(f"   • Dashboard: http://localhost:8000/api/v1/dashboard")
        print(f"   • Features: http://localhost:8000/api/v1/features")
        print(f"   • Charts: http://localhost:8000/api/v1/charts")
        print(f"   • Health: http://localhost:8000/health")
        print()
        print("🔧 Press Ctrl+C to stop the server")
        print("=" * 50)
        
        # Start server
        uvicorn.run(**config)
        
    except ImportError:
        print("❌ uvicorn not found. Please install it:")
        print("   pip install uvicorn")
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n👋 Server stopped by user")
        sys.exit(0)
    except Exception as e:
        print(f"❌ Server startup failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()