import requests
import json

# Test the vector database status endpoint
print("=== Testing Vector Database Status ===")

try:
    # Test the status endpoint
    response = requests.get("http://localhost:8003/api/graph/vector-status")
    print(f"Status Endpoint Response: {response.status_code}")
    if response.status_code == 200:
        data = response.json()
        print(f"Vector DB Status: {json.dumps(data, indent=2)}")
    else:
        print(f"Error: {response.text}")
        
except Exception as e:
    print(f"Error testing status endpoint: {e}")

print("\n=== Testing Resume Upload to Trigger Milvus ===")

# Test with a simple resume to trigger Milvus initialization
test_resume_data = {
    "resume_text": "Experienced Data Engineer with Python, SQL, and AWS skills. Worked on data pipelines and ETL processes.",
    "email": "test@example.com"
}

try:
    response = requests.post("http://localhost:8003/api/graph/analyze", json=test_resume_data)
    print(f"Resume Analysis Response: {response.status_code}")
    if response.status_code == 200:
        data = response.json()
        print(f"Analysis Result: {json.dumps(data, indent=2)}")
    else:
        print(f"Error: {response.text}")
        
except Exception as e:
    print(f"Error testing resume analysis: {e}")

print("\n=== Testing Vector Status Again ===")

try:
    # Check status again after triggering analysis
    response = requests.get("http://localhost:8003/api/graph/vector-status")
    print(f"Status After Analysis: {response.status_code}")
    if response.status_code == 200:
        data = response.json()
        print(f"Updated Vector DB Status: {json.dumps(data, indent=2)}")
    else:
        print(f"Error: {response.text}")
        
except Exception as e:
    print(f"Error checking status after analysis: {e}")
