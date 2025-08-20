import os
from pymilvus import connections, Collection, utility

def query_milvus_latest():
    """Directly query Milvus for the latest entries."""
    
    print("🚀 Direct Milvus Query for Latest Entries")
    print("=" * 50)
    
    # Get environment variables
    milvus_uri = os.getenv('MILVUS_URI')
    milvus_api_key = os.getenv('MILVUS_API_KEY')
    
    if not milvus_uri or not milvus_api_key:
        print("❌ Milvus credentials not found in environment variables")
        print("   Please set MILVUS_URI and MILVUS_API_KEY")
        return
    
    try:
        # Connect to Milvus
        print(f"🔗 Connecting to Milvus: {milvus_uri}")
        connections.connect(
            alias="default",
            uri=milvus_uri,
            token=milvus_api_key
        )
        print("✅ Connected to Milvus successfully")
        
        # Get collection
        collection_name = "job_market_embeddings"
        if not utility.has_collection(collection_name):
            print(f"❌ Collection '{collection_name}' not found")
            return
        
        collection = Collection(collection_name)
        print(f"📚 Collection '{collection_name}' loaded")
        
        # Get collection statistics
        row_count = collection.num_entities
        print(f"📊 Total entities: {row_count}")
        
        # Query the latest entries (last 5 records)
        print(f"\n🔍 Querying latest entries...")
        
        # Method 1: Get all records and show the last few
        try:
            # Query all records (limit to avoid memory issues)
            results = collection.query(
                expr="id >= 0",  # Get all records
                output_fields=["id", "text_id", "text_type", "text_content", "metadata"],
                limit=10  # Limit to last 10 for performance
            )
            
            if results:
                print(f"✅ Found {len(results)} records")
                print(f"\n📋 Latest Records (showing last 5):")
                
                # Show the last 5 records
                for i, record in enumerate(results[-5:], 1):
                    print(f"\n--- Record {i} ---")
                    print(f"ID: {record.get('id', 'N/A')}")
                    print(f"Text ID: {record.get('text_id', 'N/A')}")
                    print(f"Type: {record.get('text_type', 'N/A')}")
                    print(f"Content: {record.get('text_content', 'N/A')[:200]}...")
                    print(f"Metadata: {record.get('metadata', 'N/A')}")
            else:
                print("❌ No records found")
                
        except Exception as e:
            print(f"⚠️  Query failed: {e}")
            print("   Trying alternative approach...")
            
            # Method 2: Try to get collection info
            try:
                # Get collection schema
                schema = collection.schema
                print(f"📋 Collection Schema:")
                for field in schema.fields:
                    print(f"   - {field.name}: {field.dtype}")
                
                # Try to get a few records by ID
                if row_count > 0:
                    print(f"\n🔍 Trying to get records by ID...")
                    # Get the last few IDs
                    last_ids = list(range(max(0, row_count - 5), row_count))
                    
                    for record_id in last_ids:
                        try:
                            result = collection.query(
                                expr=f"id == {record_id}",
                                output_fields=["id", "text_id", "text_type", "text_content", "metadata"],
                                limit=1
                            )
                            if result:
                                record = result[0]
                                print(f"\n--- Record ID {record_id} ---")
                                print(f"Text ID: {record.get('text_id', 'N/A')}")
                                print(f"Type: {record.get('text_type', 'N/A')}")
                                print(f"Content: {record.get('text_content', 'N/A')[:150]}...")
                        except Exception as e2:
                            print(f"   ❌ Failed to get record {record_id}: {e2}")
                            
            except Exception as e2:
                print(f"❌ Alternative approach failed: {e2}")
        
        # Method 3: Vector search for recent content
        print(f"\n🔍 Vector Search for Recent Content...")
        try:
            # Search for recent job postings
            search_params = {
                "metric_type": "COSINE",
                "params": {"n_topk": 5}
            }
            
            # Create a simple search vector (you can modify this)
            import numpy as np
            search_vector = np.random.random(384).tolist()  # 384-dimensional vector
            
            results = collection.search(
                data=[search_vector],
                anns_field="embedding",
                param=search_params,
                output_fields=["id", "text_id", "text_type", "text_content", "metadata"],
                limit=5
            )
            
            if results:
                print(f"✅ Vector search found {len(results[0])} results")
                for i, hit in enumerate(results[0]):
                    print(f"\n--- Vector Result {i+1} ---")
                    print(f"Score: {hit.score:.4f}")
                    print(f"ID: {hit.entity.get('id', 'N/A')}")
                    print(f"Text ID: {hit.entity.get('text_id', 'N/A')}")
                    print(f"Type: {hit.entity.get('text_type', 'N/A')}")
                    print(f"Content: {hit.entity.get('text_content', 'N/A')[:150]}...")
            else:
                print("❌ Vector search returned no results")
                
        except Exception as e:
            print(f"❌ Vector search failed: {e}")
        
    except Exception as e:
        print(f"❌ Failed to connect to Milvus: {e}")
    
    finally:
        # Disconnect
        try:
            connections.disconnect("default")
            print("\n🔌 Disconnected from Milvus")
        except:
            pass

if __name__ == "__main__":
    query_milvus_latest()
