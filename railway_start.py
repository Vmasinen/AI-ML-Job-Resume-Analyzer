#!/usr/bin/env python3
"""
Ultra-minimal Railway startup script - starts immediately
"""

import os
import uvicorn

def main():
    """Start the application immediately."""
    print("🚀 Starting Graph RAG API (ultra-minimal mode)...")
    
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
