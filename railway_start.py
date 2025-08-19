#!/usr/bin/env python3
"""
Railway startup script with auto ML dependency installation
"""

import os
import subprocess
import sys
import uvicorn

def install_ml_dependencies():
    """Install ML dependencies if they're missing."""
    try:
        import sentence_transformers
        import huggingface_hub
        print("✅ ML dependencies already installed")
        return True
    except ImportError:
        print("🔧 Installing ML dependencies on-demand...")
        
        ml_packages = [
            "sentence-transformers==2.5.1",
            "huggingface_hub==0.21.4"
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
                return False
        
        print("✅ All ML dependencies installed successfully!")
        return True

def main():
    """Start the application with ML dependency check."""
    print("🚀 Starting Graph RAG API...")
    
    # Try to install ML dependencies if needed
    install_ml_dependencies()
    
    # Start the server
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
