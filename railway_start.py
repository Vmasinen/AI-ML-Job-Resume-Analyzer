#!/usr/bin/env python3
"""
Railway-specific startup script for Graph RAG API
This script handles missing dependencies gracefully and provides better deployment feedback.
"""

import os
import sys
import time

def check_dependencies():
    """Check which dependencies are available and report status."""
    print("🔍 Checking dependencies...")
    
    dependencies = {
        "fastapi": "Web framework",
        "uvicorn": "ASGI server", 
        "neo4j": "Graph database",
        "pymilvus": "Vector database",
        "sentence_transformers": "ML embeddings",
        "huggingface_hub": "Model hub",
        "grpcio": "gRPC for Milvus",
        "jinja2": "Template engine",
        "requests": "HTTP client",
        "python-dotenv": "Environment variables"
    }
    
    optional_deps = {
        "openai": "OpenAI API integration",
        "beautifulsoup4": "Web scraping",
        "python-docx": "Word document processing", 
        "pypdf": "PDF processing",
        "pdfminer.six": "PDF text extraction",
        "mammoth": "Word document processing (alternative)"
    }
    
    available = []
    missing = []
    optional_missing = []
    
    for dep, description in dependencies.items():
        try:
            __import__(dep.replace("-", "_"))
            available.append(f"✅ {dep}: {description}")
        except ImportError:
            missing.append(f"❌ {dep}: {description}")
    
    for dep, description in optional_deps.items():
        try:
            __import__(dep.replace("-", "_"))
            available.append(f"✅ {dep}: {description} (optional)")
        except ImportError:
            optional_missing.append(f"⚠️  {dep}: {description} (optional)")
    
    print("\n".join(available))
    if missing:
        print("\n❌ Missing required dependencies:")
        print("\n".join(missing))
        return False
    if optional_missing:
        print("\n⚠️  Missing optional dependencies:")
        print("\n".join(optional_missing))
        print("   These features will be disabled but the app will still work.")
    
    return True

def check_environment():
    """Check environment variables and provide guidance."""
    print("\n🔧 Checking environment variables...")
    
    required_vars = {
        "MILVUS_URI": "Milvus Cloud URI",
        "MILVUS_API_KEY": "Milvus Cloud API key"
    }
    
    optional_vars = {
        "NEO4J_URI": "Neo4j database URI",
        "NEO4J_USER": "Neo4j username", 
        "NEO4J_PASSWORD": "Neo4j password",
        "OPENAI_API_KEY": "OpenAI API key",
        "SMTP_SERVER": "SMTP server for emails",
        "SMTP_USERNAME": "SMTP username",
        "SMTP_PASSWORD": "SMTP password"
    }
    
    missing_required = []
    missing_optional = []
    
    for var, description in required_vars.items():
        if os.getenv(var):
            print(f"✅ {var}: {description}")
        else:
            missing_required.append(f"❌ {var}: {description}")
    
    for var, description in optional_vars.items():
        if os.getenv(var):
            print(f"✅ {var}: {description}")
        else:
            missing_optional.append(f"⚠️  {var}: {description} (optional)")
    
    if missing_required:
        print("\n❌ Missing required environment variables:")
        print("\n".join(missing_required))
        print("\n💡 Set these in Railway dashboard → Variables tab")
        return False
    
    if missing_optional:
        print("\n⚠️  Missing optional environment variables:")
        print("\n".join(missing_optional))
        print("   These features will be disabled but the app will still work.")
    
    return True

def main():
    """Main startup function."""
    print("🚀 Railway Graph RAG API Startup")
    print("=" * 50)
    
    # Check dependencies
    if not check_dependencies():
        print("\n❌ Startup failed: Missing required dependencies")
        sys.exit(1)
    
    # Check environment
    if not check_environment():
        print("\n❌ Startup failed: Missing required environment variables")
        sys.exit(1)
    
    print("\n✅ All checks passed! Starting application...")
    print("⏳ This may take a moment for lazy initialization...")
    
    # Import and run the main application
    try:
        from main import app
        import uvicorn
        
        # Start the server
        uvicorn.run(
            app,
            host="0.0.0.0",
            port=int(os.getenv("PORT", "8003")),
            log_level="info"
        )
    except Exception as e:
        print(f"\n❌ Failed to start application: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
