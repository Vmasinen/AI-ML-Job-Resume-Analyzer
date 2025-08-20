import os

print("=== Environment Variables Test ===")
print(f"MILVUS_URI: {os.getenv('MILVUS_URI', 'NOT SET')}")
print(f"MILVUS_API_KEY: {os.getenv('MILVUS_API_KEY', 'NOT SET')[:20]}..." if os.getenv('MILVUS_API_KEY') else "NOT SET")
print(f"NEO4J_URI: {os.getenv('NEO4J_URI', 'NOT SET')}")
print(f"NEO4J_USER: {os.getenv('NEO4J_USER', 'NOT SET')}")
print(f"NEO4J_PASSWORD: {os.getenv('NEO4J_PASSWORD', 'NOT SET')}")

# Test Milvus connection
try:
    from pymilvus import connections
    print("\n=== Testing Milvus Connection ===")
    uri = os.getenv('MILVUS_URI')
    api_key = os.getenv('MILVUS_API_KEY')
    
    if uri and api_key:
        print(f"Attempting to connect to: {uri}")
        connections.connect(
            alias="default",
            uri=uri,
            token=api_key
        )
        print("✅ Milvus connection successful!")
    else:
        print("❌ Missing Milvus credentials")
        
except Exception as e:
    print(f"❌ Milvus connection failed: {e}")
