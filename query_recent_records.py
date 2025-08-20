import os
import requests
import json
from datetime import datetime

def query_recent_records():
    """Query the most recent records from the vector database."""
    
    print("=== Querying Recent Records from Vector Database ===\n")
    
    # Method 1: Via API endpoint (if app is running)
    try:
        response = requests.get("http://localhost:8003/api/graph/vector-status")
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Vector Database Status:")
            print(f"   Collection: {data['collection_name']}")
            print(f"   Total Embeddings: {data['total_embeddings']}")
            print(f"   Model: {data['model']}")
            print()
        else:
            print(f"❌ API Error: {response.status_code}")
            return
    except Exception as e:
        print(f"❌ Cannot connect to app: {e}")
        print("   Make sure your app is running on localhost:8003")
        return
    
    # Method 2: Search for recent content via chat API
    print("🔍 Searching for recent content...")
    
    search_queries = [
        "Show me the most recent job postings",
        "What are the latest resumes uploaded?",
        "Recent technical lead data engineer positions",
        "Latest data engineering jobs",
        "First Citizens Bank job postings",
        "Technical Lead Data Engineer positions",
        "Recent data engineering skills",
        "Latest Python and SQL job requirements"
    ]
    
    for query in search_queries:
        try:
            print(f"\n📝 Query: '{query}'")
            response = requests.post(
                "http://localhost:8003/api/graph/chat",
                json={"question": query}
            )
            
            if response.status_code == 200:
                data = response.json()
                response_text = data.get('response', '')
                sources = data.get('sources', [])
                
                print(f"   Response: {response_text[:200]}...")
                print(f"   Sources: {len(sources)} found")
                
                # Show source details
                for i, source in enumerate(sources[:3]):  # Show first 3 sources
                    if isinstance(source, dict):
                        print(f"     Source {i+1}: {source.get('title', 'N/A')} - {source.get('type', 'N/A')}")
                    else:
                        print(f"     Source {i+1}: {str(source)[:100]}...")
                    
            else:
                print(f"   ❌ Error: {response.status_code}")
                
        except Exception as e:
            print(f"   ❌ Query failed: {e}")
    
    # Method 3: Direct vector search for recent content
    print(f"\n🔍 Direct Vector Search for Recent Content...")
    
    try:
        # Search for recent job postings
        recent_jobs_query = "recent job postings technical lead data engineer"
        response = requests.post(
            "http://localhost:8003/api/graph/chat",
            json={"question": recent_jobs_query}
        )
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Recent Jobs Query Results:")
            print(f"   Response: {data.get('response', '')[:300]}...")
            
            # Check if vector search was used
            if "vector" in data.get('response', '').lower():
                print("   🎯 Vector search was used for this query")
            else:
                print("   📊 Graph-only search was used")
        else:
            print(f"❌ Recent jobs query failed: {response.status_code}")
            
    except Exception as e:
        print(f"❌ Direct vector search failed: {e}")

def query_specific_content():
    """Query specific types of content."""
    
    print(f"\n=== Querying Specific Content Types ===\n")
    
    content_types = [
        ("job_posting", "Show me all job postings"),
        ("resume", "Show me all resumes"),
        ("skill", "What skills are available"),
        ("bootcamp", "Show me all bootcamps")
    ]
    
    for content_type, query in content_types:
        try:
            print(f"🔍 Querying {content_type}: '{query}'")
            response = requests.post(
                "http://localhost:8003/api/graph/chat",
                json={"question": query}
            )
            
            if response.status_code == 200:
                data = response.json()
                response_text = data.get('response', '')
                print(f"   Response: {response_text[:200]}...")
                
                # Check response length to see if data was found
                if len(response_text) > 50:
                    print(f"   ✅ {content_type} data found")
                else:
                    print(f"   ⚠️  Limited {content_type} data")
            else:
                print(f"   ❌ Error: {response.status_code}")
                
        except Exception as e:
            print(f"   ❌ Query failed: {e}")

if __name__ == "__main__":
    print("🚀 Milvus Vector Database Query Tool")
    print("=" * 50)
    
    # Query recent records
    query_recent_records()
    
    # Query specific content types
    query_specific_content()
    
    print(f"\n✅ Query Complete!")
    print(f"💡 Tip: Use the chat interface at http://localhost:8003/ui for interactive queries")
