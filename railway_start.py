#!/usr/bin/env python3
"""
Railway startup script - starts app after ML deps and vector DB are ready
"""

import os
import subprocess
import sys
import threading
import time
import uvicorn

def install_ml_dependencies_and_init_vector_db():
    """Install ML dependencies and initialize vector database (blocking)."""
    try:
        # Check if ML dependencies are already available
        try:
            import sentence_transformers
            import huggingface_hub
            print("✅ ML dependencies already installed")
        except ImportError:
            print("🔧 Installing ML dependencies...")
            
            # Install all packages in one command for speed
            ml_packages = [
                "tokenizers>=0.21,<0.22",
                "huggingface_hub>=0.34.0,<1.0",
                "sentence-transformers==2.5.1",
                "marshmallow==3.20.1"
            ]
            
            # Install packages individually with force reinstall to handle conflicts
            print("📦 Installing ML packages individually (this may take a few minutes)...")
            
            # Install tokenizers first to avoid version conflicts
            tokenizers_package = "tokenizers>=0.21,<0.22"
            try:
                print(f"📦 Installing {tokenizers_package} first...")
                subprocess.check_call([
                    sys.executable, "-m", "pip", "install", "--no-cache-dir", "--force-reinstall", tokenizers_package
                ])
                print(f"✅ Successfully installed {tokenizers_package}")
            except Exception as e:
                print(f"❌ Failed to install {tokenizers_package}: {e}")
                return False
            
            # Install huggingface_hub before sentence-transformers
            huggingface_package = "huggingface_hub>=0.34.0,<1.0"
            try:
                print(f"📦 Installing {huggingface_package}...")
                subprocess.check_call([
                    sys.executable, "-m", "pip", "install", "--no-cache-dir", "--force-reinstall", huggingface_package
                ])
                print(f"✅ Successfully installed {huggingface_package}")
            except Exception as e:
                print(f"❌ Failed to install {huggingface_package}: {e}")
                return False
            
            # Then install remaining packages
            other_packages = [pkg for pkg in ml_packages if not pkg.startswith("tokenizers") and not pkg.startswith("huggingface_hub")]
            for package in other_packages:
                try:
                    print(f"📦 Installing {package}...")
                    subprocess.check_call([
                        sys.executable, "-m", "pip", "install", "--no-cache-dir", "--force-reinstall", package
                    ])
                    print(f"✅ Successfully installed {package}")
                except Exception as e:
                    print(f"❌ Failed to install {package}: {e}")
                    return False
        
        # Now initialize vector database after ML dependencies
        print("🔄 Initializing vector database after ML dependencies...")
        try:
            # Import ML dependencies directly here
            from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType, utility
            from sentence_transformers import SentenceTransformer
            
            # Get environment variables
            milvus_uri = os.getenv('MILVUS_URI')
            milvus_api_key = os.getenv('MILVUS_API_KEY')
            collection_name = os.getenv('MILVUS_COLLECTION_NAME', 'job_market_embeddings')
            
            if not milvus_uri or not milvus_api_key:
                print("⚠️ Milvus credentials not configured")
                return True  # Return True since ML deps are installed
            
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
            return True
                
        except Exception as e:
            print(f"❌ Vector database initialization failed: {e}")
            print("   ML dependencies are ready, but vector DB will initialize on first use")
            return True  # Return True since ML deps are installed
        
    except Exception as e:
        print(f"❌ ML dependencies installation failed: {e}")
        return False

def main():
    """Start the application after ML dependencies and vector DB are ready."""
    print("🚀 Starting Graph RAG API...")
    
    # Detect Railway environment
    is_railway = (
        os.getenv("RAILWAY_ENVIRONMENT") == "production" or
        os.getenv("RAILWAY_PROJECT_ID") or
        os.getenv("RAILWAY_SERVICE_ID") or
        "railway" in os.getenv("HOSTNAME", "").lower() or
        os.getenv("FORCE_RAILWAY_MODE") == "1"  # For testing Railway behavior locally
    )
    
    if is_railway:
        print("🚂 Railway environment detected!")
        print("🔧 Installing ML dependencies and initializing vector database...")
        
        # Install ML dependencies and initialize vector database (blocking)
        success = install_ml_dependencies_and_init_vector_db()
        
        if success:
            print("✅ ML dependencies and vector database ready!")
            # Set environment variable to enable ML imports
            os.environ["DEFER_ML_IMPORTS"] = "0"
            print("🔧 ML imports enabled - everything ready!")
        else:
            print("⚠️ ML dependencies installation failed, but continuing...")
            os.environ["DEFER_ML_IMPORTS"] = "1"
            print("🔧 ML imports deferred - will initialize on first use")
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
