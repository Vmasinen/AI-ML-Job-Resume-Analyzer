#!/usr/bin/env python3
"""
Minimal Railway startup script - starts immediately without checks
"""

import os
import sys

def main():
    """Start the application immediately."""
    print("🚀 Starting Graph RAG API (minimal mode)...")
    
    try:
        from main import app
        import uvicorn
        
        print("✅ Application imported successfully")
        print(f"🌐 Starting server on port {os.getenv('PORT', '8003')}")
        
        # Start the server
        uvicorn.run(
            app,
            host="0.0.0.0",
            port=int(os.getenv("PORT", "8003")),
            log_level="info"
        )
    except Exception as e:
        print(f"❌ Failed to start application: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
