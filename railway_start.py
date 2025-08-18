#!/usr/bin/env python3
"""
Railway-specific startup script for Graph RAG API
Ultra-aggressive optimization to prevent Railway build timeouts.
"""

import os
import sys
import time

def check_minimal_dependencies():
    """Check only the absolutely essential dependencies."""
    print("🔍 Checking minimal dependencies for Railway...")
    
    # Only check absolutely essential dependencies
    essential_deps = {
        "fastapi": "Web framework",
        "uvicorn": "ASGI server", 
        "neo4j": "Graph database",
        "pymilvus": "Vector database",
        "grpc": "gRPC for Milvus"
    }
    
    available = []
    missing = []
    
    for dep, description in essential_deps.items():
        try:
            __import__(dep.replace("-", "_"))
            available.append(f"✅ {dep}: {description}")
        except ImportError:
            missing.append(f"❌ {dep}: {description}")
    
    print("\n".join(available))
    
    if missing:
        print("\n❌ Missing essential dependencies:")
        print("\n".join(missing))
        print("\n💡 This should not happen with the minimal requirements.txt")
        return False
    
    print("\n✅ All essential dependencies available!")
    return True

def check_ml_dependencies():
    """Check ML dependencies separately (optional)."""
    print("\n🔍 Checking ML dependencies (optional)...")
    
    ml_deps = {
        "sentence_transformers": "ML embeddings",
        "huggingface_hub": "Model hub"
    }
    
    available = []
    missing = []
    
    for dep, description in ml_deps.items():
        try:
            __import__(dep.replace("-", "_"))
            available.append(f"✅ {dep}: {description}")
        except ImportError:
            missing.append(f"⚠️  {dep}: {description} (will be installed on-demand)")
    
    if available:
        print("\n".join(available))
    if missing:
        print("\n".join(missing))
        print("   These will be installed automatically when needed.")

def check_environment():
    """Check environment variables and provide Railway guidance."""
    print("\n🔧 Checking Railway environment variables...")
    
    required_vars = {
        "MILVUS_URI": "Milvus Cloud URI",
        "MILVUS_API_KEY": "Milvus Cloud API key"
    }
    
    optional_vars = {
        "NEO4J_URI": "Neo4j database URI",
        "NEO4J_USER": "Neo4j username", 
        "NEO4J_PASSWORD": "Neo4j password",
        "OPENAI_API_KEY": "OpenAI API key"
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
        print("   Example:")
        print("   MILVUS_URI=https://your-cluster.milvus.io")
        print("   MILVUS_API_KEY=your-milvus-api-key")
        return False
    
    if missing_optional:
        print("\n⚠️  Missing optional environment variables:")
        print("\n".join(missing_optional))
        print("   These features will be disabled but the app will still work.")
    
    return True

def main():
    """Main startup function with aggressive timeout prevention."""
    print("🚀 Railway Graph RAG API - Ultra-Fast Startup")
    print("=" * 60)
    
    # Quick dependency check
    if not check_minimal_dependencies():
        print("\n❌ Startup failed: Missing essential dependencies")
        print("💡 Check your requirements.txt file")
        sys.exit(1)
    
    # Check ML dependencies (optional)
    check_ml_dependencies()
    
    # Check environment
    if not check_environment():
        print("\n❌ Startup failed: Missing required environment variables")
        sys.exit(1)
    
    print("\n✅ All checks passed! Starting application...")
    print("⏳ Application will start with lazy initialization...")
    print("💡 ML features will be loaded on first use to prevent timeouts")
    
    # Import and run the main application
    try:
        from main import app
        import uvicorn
        
        print("\n🚀 Launching FastAPI application...")
        
        # Start the server
        uvicorn.run(
            app,
            host="0.0.0.0",
            port=int(os.getenv("PORT", "8003")),
            log_level="info"
        )
    except Exception as e:
        print(f"\n❌ Failed to start application: {e}")
        print("💡 Check the error above and ensure all dependencies are correct")
        sys.exit(1)

if __name__ == "__main__":
    main()
