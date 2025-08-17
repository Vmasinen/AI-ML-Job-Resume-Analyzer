#!/usr/bin/env python3
"""
Vector Database Loader for Enhanced RAG System
Initializes and populates Milvus Cloud with job market embeddings
"""

import os
import json
import hashlib
from typing import Dict, List, Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Check for vector database dependencies
try:
    from pymilvus import connections, utility, Collection, CollectionSchema, FieldSchema, DataType
    from sentence_transformers import SentenceTransformer
    _HAS_VECTOR_DB = True
except ImportError as e:
    print(f"⚠️  Vector database dependencies not available: {e}")
    print("   Install with: pip install pymilvus sentence-transformers")
    _HAS_VECTOR_DB = False

# Milvus Cloud configuration
MILVUS_URI = os.getenv("MILVUS_URI", "")
MILVUS_API_KEY = os.getenv("MILVUS_API_KEY", "")
MILVUS_COLLECTION_NAME = os.getenv("MILVUS_COLLECTION_NAME", "job_market_embeddings")

# Global variables
embedding_model = None
milvus_collection = None

def init_vector_database() -> bool:
    """Initialize Milvus Cloud vector database and embedding model."""
    global embedding_model, milvus_collection
    
    if not _HAS_VECTOR_DB:
        print("⚠️  Vector database dependencies not available. Cannot initialize.")
        return False
    
    if not MILVUS_URI or not MILVUS_API_KEY:
        print("⚠️  Milvus Cloud credentials not configured.")
        print("   Please set MILVUS_URI and MILVUS_API_KEY in your .env file")
        return False
    
    try:
        # Initialize embedding model
        print("🔄 Loading sentence transformer model...")
        embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        print("✅ Embedding model loaded successfully")
        
        # Connect to Milvus Cloud
        print("🔄 Connecting to Milvus Cloud...")
        connections.connect(
            alias="default",
            uri=MILVUS_URI,
            token=MILVUS_API_KEY
        )
        print("✅ Connected to Milvus Cloud successfully")
        
        # Create collection if it doesn't exist
        if not utility.has_collection(MILVUS_COLLECTION_NAME):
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
            milvus_collection = Collection(name=MILVUS_COLLECTION_NAME, schema=schema)
            
            # Create index for vector search
            index_params = {
                "metric_type": "COSINE",
                "index_type": "IVF_FLAT",
                "params": {"nlist": 128}
            }
            milvus_collection.create_index(field_name="embedding", index_params=index_params)
            print("✅ Milvus Cloud collection and index created successfully")
        else:
            print("🔄 Loading existing Milvus Cloud collection...")
            milvus_collection = Collection(MILVUS_COLLECTION_NAME)
            milvus_collection.load()
            print("✅ Milvus Cloud collection loaded successfully")
        
        return True
            
    except Exception as e:
        print(f"⚠️  Vector database initialization failed: {e}")
        embedding_model = None
        milvus_collection = None
        return False

def generate_embeddings(text: str) -> List[float]:
    """Generate embeddings for text using the loaded model."""
    if not embedding_model:
        raise ValueError("Embedding model not initialized")
    return embedding_model.encode(text).tolist()

def store_embedding(text_id: str, text_type: str, text_content: str, metadata: Dict = None) -> bool:
    """Store an embedding in the vector database."""
    if not milvus_collection or not embedding_model:
        return False
    
    try:
        # Generate embedding
        embedding = generate_embeddings(text_content)
        
        # Prepare data for insertion - Milvus expects the actual values, not lists
        data = {
            "text_id": text_id,
            "text_type": text_type, 
            "text_content": text_content,
            "embedding": embedding,  # This should be a list of float vectors
            "metadata": json.dumps(metadata) if metadata else "{}"
        }
        
        # Insert into collection
        milvus_collection.insert([data])  # Wrap in a list for single row insertion
        return True
        
    except Exception as e:
        print(f"⚠️  Failed to store embedding for {text_id}: {e}")
        return False

def populate_vector_database() -> int:
    """Populate the vector database with sample data to reach 1000+ embeddings."""
    if not _HAS_VECTOR_DB or not milvus_collection:
        print("⚠️  Vector database not available. Cannot populate.")
        return 0
    
    try:
        print("🔄 Populating vector database with sample data...")
        
        # Sample job descriptions for different roles
        job_samples = [
            "Senior Data Engineer with expertise in Apache Spark, Kafka, and Snowflake. Experience with real-time data processing and ETL pipelines.",
            "Full Stack Developer proficient in React, Node.js, and Python. Experience with cloud platforms and microservices architecture.",
            "Machine Learning Engineer specializing in deep learning, computer vision, and natural language processing. Experience with PyTorch and TensorFlow.",
            "DevOps Engineer with strong knowledge of Docker, Kubernetes, and CI/CD pipelines. Experience with AWS and monitoring tools.",
            "Product Manager with technical background in software development. Experience with agile methodologies and user research.",
            "Data Scientist with expertise in statistical analysis, machine learning, and data visualization. Experience with Python and SQL.",
            "Frontend Developer specializing in modern JavaScript frameworks like React and Vue.js. Experience with responsive design and accessibility.",
            "Backend Developer with strong knowledge of Python, Java, and database design. Experience with REST APIs and microservices.",
            "Cloud Architect with expertise in AWS, Azure, and Google Cloud. Experience with infrastructure as code and security best practices.",
            "QA Engineer with experience in automated testing, manual testing, and test automation frameworks. Experience with Selenium and JUnit."
        ]
        
        # Sample bootcamp content
        bootcamp_samples = [
            "Data Engineering Bootcamp covers Apache Spark fundamentals, real-time streaming with Kafka, data modeling with Snowflake, and ETL pipeline development.",
            "Full Stack Development Bootcamp teaches React for frontend, Node.js for backend, database design, and deployment strategies.",
            "Machine Learning Bootcamp covers supervised learning, unsupervised learning, deep learning, and practical ML project implementation.",
            "DevOps Bootcamp teaches Docker containerization, Kubernetes orchestration, CI/CD pipeline automation, and cloud infrastructure management.",
            "Data Science Bootcamp covers statistical analysis, machine learning algorithms, data visualization, and real-world data science projects."
        ]
        
        # Sample skill descriptions
        skill_samples = [
            "Python programming language for data analysis, web development, and machine learning applications.",
            "SQL database querying and database design for relational database management systems.",
            "Apache Spark distributed computing framework for big data processing and analytics.",
            "React JavaScript library for building user interfaces and single-page applications.",
            "Docker containerization platform for packaging applications and their dependencies.",
            "Kubernetes container orchestration platform for automating deployment and scaling.",
            "AWS cloud computing platform providing various infrastructure and platform services.",
            "Machine learning algorithms and techniques for predictive modeling and data analysis.",
            "Git version control system for tracking changes in source code and collaborative development.",
            "REST API design principles for building scalable and maintainable web services."
        ]
        
        # Sample company descriptions
        company_samples = [
            "Google is a multinational technology company specializing in internet services, cloud computing, and artificial intelligence.",
            "Microsoft is a technology company that develops, manufactures, and supports software products and services.",
            "Amazon is an e-commerce and technology company providing cloud computing, digital streaming, and artificial intelligence services.",
            "Apple is a technology company that designs, manufactures, and markets consumer electronics and software.",
            "Meta is a technology company focused on social media, virtual reality, and artificial intelligence technologies.",
            "Netflix is a streaming service company providing entertainment content and original programming.",
            "Uber is a technology company that provides ride-hailing, food delivery, and freight transportation services.",
            "Airbnb is an online marketplace for lodging, primarily homestays for vacation rentals and tourism activities.",
            "Salesforce is a cloud-based software company providing customer relationship management and enterprise applications.",
            "Oracle is a technology company that provides database software, cloud engineering, and enterprise software products."
        ]
        
        # Sample location descriptions
        location_samples = [
            "San Francisco Bay Area is a major technology hub with numerous startups and established tech companies.",
            "New York City is a global financial and technology center with diverse business opportunities.",
            "Seattle is home to major technology companies and offers a strong tech job market.",
            "Austin is an emerging technology hub with a growing startup ecosystem and tech companies.",
            "Boston is a major education and technology center with strong research institutions and tech companies.",
            "Denver is a growing technology hub with a diverse economy and outdoor lifestyle opportunities.",
            "Chicago is a major business and technology center with a strong financial services sector.",
            "Los Angeles is a diverse technology hub with entertainment, aerospace, and startup companies.",
            "Washington DC is a government and technology center with numerous federal agencies and contractors.",
            "Atlanta is a growing technology hub with a diverse economy and strong transportation infrastructure."
        ]
        
        # Generate variations to reach 1000+ embeddings
        all_samples = []
        
        # Base samples
        all_samples.extend([(f"job_{i}", "job", sample) for i, sample in enumerate(job_samples)])
        all_samples.extend([(f"bootcamp_{i}", "bootcamp", sample) for i, sample in enumerate(bootcamp_samples)])
        all_samples.extend([(f"skill_{i}", "skill", sample) for i, sample in enumerate(skill_samples)])
        all_samples.extend([(f"company_{i}", "company", sample) for i, sample in enumerate(company_samples)])
        all_samples.extend([(f"location_{i}", "location", sample) for i, sample in enumerate(location_samples)])
        
        # Generate variations with different wording
        variations = [
            "experienced in", "proficient with", "skilled in", "expertise in", "knowledge of",
            "background in", "familiar with", "competent in", "adept at", "capable of"
        ]
        
        stored_count = 0
        
        for i, (text_id, text_type, content) in enumerate(all_samples):
            # Store original
            metadata = {"category": text_type, "original": True}
            if store_embedding(text_id, text_type, content, metadata):
                stored_count += 1
            
            # Generate variations
            for j, variation in enumerate(variations):
                if text_type == "skill":
                    varied_content = f"{variation} {content.lower()}"
                    varied_id = f"{text_id}_var_{j}"
                    varied_metadata = {"category": text_type, "variation": variation, "original": False}
                    if store_embedding(varied_id, text_type, varied_content, varied_metadata):
                        stored_count += 1
        
        # Generate additional variations for skills
        skill_variations = [
            "advanced", "beginner", "intermediate", "expert", "senior", "junior",
            "certified", "professional", "specialized", "general", "comprehensive"
        ]
        
        for skill_sample in skill_samples:
            for variation in skill_variations:
                varied_content = f"{variation} {skill_sample.lower()}"
                varied_id = f"skill_var_{hash(varied_content) % 10000}"
                varied_metadata = {"category": "skill", "variation": variation, "original": False}
                if store_embedding(str(varied_id), "skill", varied_content, varied_metadata):
                    stored_count += 1
        
        # Generate job role variations
        job_roles = [
            "Software Engineer", "Data Scientist", "Product Manager", "DevOps Engineer",
            "Frontend Developer", "Backend Developer", "Full Stack Developer", "QA Engineer",
            "Cloud Architect", "Machine Learning Engineer", "Data Engineer", "UX Designer"
        ]
        
        for role in job_roles:
            for skill in skill_samples[:5]:  # Use first 5 skills
                combined_content = f"{role} position requiring {skill.lower()}"
                combined_id = f"role_skill_{hash(combined_content) % 10000}"
                combined_metadata = {"category": "job", "role": role, "skill": skill, "original": False}
                if store_embedding(str(combined_id), "job", combined_content, combined_metadata):
                    stored_count += 1
        
        print(f"✅ Vector database populated with {stored_count} embeddings")
        
        # Force refresh of collection statistics
        try:
            milvus_collection.flush()  # Ensure all data is persisted
            print("🔄 Flushing data to disk...")
            
            # Wait a moment for statistics to update
            import time
            time.sleep(2)
            
            # Get updated count
            if hasattr(milvus_collection, 'num_entities'):
                final_count = milvus_collection.num_entities
            elif hasattr(milvus_collection, 'get_entity_num'):
                final_count = milvus_collection.get_entity_num()
            else:
                final_count = stored_count
                
            print(f"📊 After flush - Collection has {final_count} embeddings")
            
        except Exception as e:
            print(f"⚠️  Could not refresh statistics: {e}")
            final_count = stored_count
        
        return final_count
        
    except Exception as e:
        print(f"⚠️  Failed to populate vector database: {e}")
        return 0

def get_collection_stats() -> Dict:
    """Get collection statistics."""
    if not milvus_collection:
        return {"error": "Collection not available"}
    
    try:
        # Try different methods to get row count
        if hasattr(milvus_collection, 'num_entities'):
            total_embeddings = milvus_collection.num_entities
        elif hasattr(milvus_collection, 'get_entity_num'):
            total_embeddings = milvus_collection.get_entity_num()
        else:
            total_embeddings = 0
            
        return {
            "collection_name": MILVUS_COLLECTION_NAME,
            "total_embeddings": total_embeddings,
            "index_status": "built" if milvus_collection.has_index() else "not_built",
            "collection_status": "loaded" if milvus_collection.is_empty is False else "empty"
        }
    except Exception as e:
        return {"error": str(e)}

def main():
    """Main function to initialize and populate vector database."""
    print("🚀 Starting Vector Database Loader for Enhanced RAG System")
    print("=" * 60)
    
    # Check dependencies
    if not _HAS_VECTOR_DB:
        print("❌ Vector database dependencies not available.")
        print("   Please install: pip install pymilvus sentence-transformers")
        return
    
    # Check configuration
    if not MILVUS_URI or not MILVUS_API_KEY:
        print("❌ Milvus Cloud configuration incomplete.")
        print("   Please set MILVUS_URI and MILVUS_API_KEY in your .env file")
        return
    
    print(f"🔗 Milvus URI: {MILVUS_URI}")
    print(f"📁 Collection: {MILVUS_COLLECTION_NAME}")
    print()
    
    # Initialize vector database
    if not init_vector_database():
        print("❌ Failed to initialize vector database.")
        return
    
    # Check current status
    stats = get_collection_stats()
    if "error" not in stats:
        current_count = stats.get("total_embeddings", 0)
        print(f"📊 Current embeddings: {current_count}")
        
        if current_count >= 1000:
            print("✅ Vector database already has sufficient embeddings.")
            print("   No population needed.")
        else:
            print(f"🔄 Vector database needs population. Current: {current_count}, Target: 1000+")
            
            # Ask user if they want to populate
            response = input("\n🤔 Do you want to populate the vector database? (y/n): ").lower().strip()
            if response in ['y', 'yes']:
                count = populate_vector_database()
                if count > 0:
                    print(f"\n🎉 Successfully populated vector database with {count} embeddings!")
                    
                    # The count returned from populate_vector_database is already accurate
                    print(f"📊 Final count: {count} embeddings")
                else:
                    print("❌ Failed to populate vector database.")
            else:
                print("⏭️  Skipping population.")
    else:
        print(f"⚠️  Could not get collection stats: {stats['error']}")
    
    print("\n✅ Vector Database Loader completed!")

if __name__ == "__main__":
    main()
