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

def install_ml_dependencies_and_init_vector_db():
    """Install ML dependencies and initialize vector database in background thread."""
    def install_and_init():
        try:
            # Check if ML dependencies are already available
            try:
                import sentence_transformers
                import huggingface_hub
                print("✅ ML dependencies already installed")
            except ImportError:
                print("🔧 Installing ML dependencies in background...")
                
                # Install all packages in one command for speed
                ml_packages = [
                    "sentence-transformers==2.5.1",
                    "huggingface_hub==0.21.4", 
                    "marshmallow==3.20.1"
                ]
                
                try:
                    print("📦 Installing ML packages (this may take a few minutes)...")
                    subprocess.check_call([
                        sys.executable, "-m", "pip", "install", "--no-cache-dir", "--prefer-binary"
                    ] + ml_packages)
                    print("✅ All ML dependencies installed successfully!")
                except subprocess.CalledProcessError as e:
                    print(f"❌ Failed to install ML packages: {e}")
                    print("   Will retry individual packages...")
                    
                    # Fallback to individual installation
                    for package in ml_packages:
                        try:
                            print(f"📦 Installing {package}...")
                            subprocess.check_call([
                                sys.executable, "-m", "pip", "install", "--no-cache-dir", package
                            ])
                            print(f"✅ Successfully installed {package}")
                        except Exception as e2:
                            print(f"❌ Failed to install {package}: {e2}")
                            return
            
            # Now initialize vector database immediately after ML dependencies
            print("🔄 Initializing vector database after ML dependencies...")
            try:
                # Import ML dependencies directly here instead of importing main.py
                from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType, utility
                from sentence_transformers import SentenceTransformer
                
                # Get environment variables
                milvus_uri = os.getenv('MILVUS_URI')
                milvus_api_key = os.getenv('MILVUS_API_KEY')
                collection_name = os.getenv('MILVUS_COLLECTION_NAME', 'job_market_embeddings')
                
                if not milvus_uri or not milvus_api_key:
                    print("⚠️ Milvus credentials not configured")
                    return
                
                # Initialize embedding model
                print("🔄 Loading sentence transformer model...")
                embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
                print("✅ Embedding model loaded successfully")
                
                # Connect to Milvus Cloud
                print("🔄 Connecting to Milvus Cloud...")
                connections.connect(
                    alias="default",
                    uri=milvus_uri,
                    token=milvus_api_key
                )
                print("✅ Connected to Milvus Cloud successfully")
                
                # Create or load collection
                if not utility.has_collection(collection_name):
                    print("🔄 Creating Milvus Cloud collection...")
                    fields = [
                        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                        FieldSchema(name="text_id", dtype=DataType.VARCHAR, max_length=200),
                        FieldSchema(name="text_type", dtype=DataType.VARCHAR, max_length=50),
                        FieldSchema(name="text_content", dtype=DataType.VARCHAR, max_length=65535),
                        FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=384),
                        FieldSchema(name="metadata", dtype=DataType.VARCHAR, max_length=1000)
                    ]
                    schema = CollectionSchema(fields=fields, description="Job market embeddings")
                    collection = Collection(name=collection_name, schema=schema)
                    
                    # Create index for vector search
                    index_params = {
                        "metric_type": "COSINE",
                        "index_type": "IVF_FLAT",
                        "params": {"nlist": 128}
                    }
                    collection.create_index(field_name="embedding", index_params=index_params)
                    print("✅ Milvus Cloud collection and index created successfully")
                else:
                    print("🔄 Loading existing Milvus Cloud collection...")
                    collection = Collection(collection_name)
                    collection.load()
                    print("✅ Milvus Cloud collection loaded successfully")
                
                print("✅ Vector database initialized successfully!")
                    
            except Exception as e:
                print(f"❌ Vector database initialization failed: {e}")
                print("   Will be available on first use")
            
        except Exception as e:
            print(f"❌ Background process failed: {e}")
    
    # Start installation and initialization in background thread
    thread = threading.Thread(target=install_and_init, daemon=True)
    thread.start()

def main():
    """Start the application immediately."""
    print("🚀 Starting Graph RAG API...")
    
    # Start ML dependency installation and vector DB initialization in background (non-blocking)
    # Add a small delay to ensure the app starts first
    def delayed_start():
        time.sleep(5)  # Wait 5 seconds for app to start
        install_ml_dependencies_and_init_vector_db()
    
    # Start the delayed background process
    thread = threading.Thread(target=delayed_start, daemon=True)
    thread.start()
    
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
