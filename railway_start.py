#!/usr/bin/env python3
"""
Railway startup script - starts immediately, installs ML deps in background
"""

import os
import subprocess
import sys
import threading
import time
import uvicorn

def install_ml_dependencies_background():
    """Install ML dependencies in background thread."""
    def install():
        try:
            # Check if ML dependencies are already available
            import sentence_transformers
            import huggingface_hub
            print("✅ ML dependencies already installed")
            return
        except ImportError:
            print("🔧 Installing ML dependencies in background...")
            
            ml_packages = [
                "sentence-transformers==2.5.1",
                "huggingface_hub==0.21.4",
                "marshmallow==3.20.1",
                "beautifulsoup4==4.12.3"
            ]
            
            for package in ml_packages:
                print(f"📦 Installing {package}...")
                try:
                    subprocess.check_call([
                        sys.executable, "-m", "pip", "install", package
                    ])
                    print(f"✅ Successfully installed {package}")
                except subprocess.CalledProcessError as e:
                    print(f"❌ Failed to install {package}: {e}")
                    return
            
            print("✅ All ML dependencies installed successfully!")
    
    # Start installation in background thread
    thread = threading.Thread(target=install, daemon=True)
    thread.start()

def main():
    """Start the application immediately."""
    print("🚀 Starting Graph RAG API...")
    
    # Start ML dependency installation in background (non-blocking)
    install_ml_dependencies_background()
    
    # Detect Railway environment
    is_railway = (
        os.getenv("RAILWAY_ENVIRONMENT") == "production" or
        os.getenv("RAILWAY_PROJECT_ID") or
        os.getenv("RAILWAY_SERVICE_ID") or
        "railway" in os.getenv("HOSTNAME", "").lower()
    )
    
    if is_railway:
        print("🚂 Railway environment detected!")
        # In Railway, force ML imports to be available immediately
        os.environ["DEFER_ML_IMPORTS"] = "0"
        os.environ["FORCE_RAILWAY_INIT"] = "1"
        print("🔧 Forcing ML imports in Railway - vector database will initialize immediately")
        print("🔧 Setting FORCE_RAILWAY_INIT=1 for aggressive initialization")
    else:
        # Set environment variable to defer heavy imports for local development
        os.environ["DEFER_ML_IMPORTS"] = "1"
        print("🔧 ML imports deferred for local development")
    
    # Start the server immediately
    port = int(os.getenv("PORT", "8003"))
    print(f"🌐 Starting server on port {port}")
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=port,
        log_level="info"
    )

if __name__ == "__main__":
    main()
