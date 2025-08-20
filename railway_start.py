#!/usr/bin/env python3
"""
Simple Railway startup script - just starts the app normally
"""

import os
import uvicorn

def main():
    """Start the application normally."""
    print("🚀 Starting Graph RAG API...")
    
    # Detect Railway environment
    is_railway = (
        os.getenv("RAILWAY_ENVIRONMENT") == "production" or
        os.getenv("RAILWAY_PROJECT_ID") or
        os.getenv("RAILWAY_SERVICE_ID") or
        "railway" in os.getenv("HOSTNAME", "").lower()
    )
    
    if is_railway:
        print("🚂 Railway environment detected!")
        # In Railway, set environment variables for immediate ML imports
        os.environ["DEFER_ML_IMPORTS"] = "0"
        print("🔧 ML imports will be available immediately in Railway")
    else:
        # Set environment variable to defer heavy imports for local development
        os.environ["DEFER_ML_IMPORTS"] = "1"
        print("🔧 ML imports deferred for local development")
    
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
