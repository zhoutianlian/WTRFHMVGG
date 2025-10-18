#!/usr/bin/env python3
"""
BTC Dashboard Setup Script
==========================

Quick setup script for the BTC quantitative trading dashboard.
"""

import subprocess
import sys
import os
from pathlib import Path

def install_requirements():
    """Install required packages"""
    print("📦 Installing required packages...")
    
    try:
        # Install requirements
        subprocess.check_call([
            sys.executable, '-m', 'pip', 'install', 
            '-r', 'requirements.txt'
        ])
        print("✅ Requirements installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install requirements: {e}")
        return False

def run_tests():
    """Run basic tests"""
    print("\n🧪 Running basic functionality tests...")
    
    try:
        result = subprocess.run([sys.executable, 'simple_test.py'], 
                              capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ Basic tests passed")
            return True
        else:
            print("❌ Basic tests failed:")
            print(result.stdout)
            print(result.stderr)
            return False
    except Exception as e:
        print(f"❌ Test execution failed: {e}")
        return False

def main():
    """Run setup process"""
    print("🚀 Setting up BTC Dashboard")
    print("=" * 40)
    
    # Check Python version
    if sys.version_info < (3, 8):
        print("❌ Python 3.8+ is required")
        sys.exit(1)
    
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")
    
    # Install requirements
    if not install_requirements():
        print("❌ Setup failed: Could not install requirements")
        sys.exit(1)
    
    # Run tests
    if not run_tests():
        print("⚠️  Setup completed but tests failed")
        print("You can still try starting the server with: python start_server.py")
        sys.exit(1)
    
    # Success
    print("\n🎉 Setup completed successfully!")
    print("\n💡 Next steps:")
    print("  1. Start the server: python start_server.py")
    print("  2. Open your browser: http://localhost:8000/docs")
    print("  3. Test the API endpoints")
    
if __name__ == "__main__":
    main()