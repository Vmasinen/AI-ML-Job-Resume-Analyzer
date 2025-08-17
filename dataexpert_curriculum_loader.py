import requests
from bs4 import BeautifulSoup
from neo4j import GraphDatabase
import logging
from typing import List, Dict, Any
import re

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataExpertCurriculumLoader:
    def __init__(self, neo4j_uri: str = None, neo4j_user: str = None, neo4j_password: str = None):
        """
        Initialize the DataExpert curriculum loader with optional Neo4j connection.
        
        Args:
            neo4j_uri: Neo4j database URI (optional)
            neo4j_user: Neo4j username (optional)
            neo4j_password: Neo4j password (optional)
        """
        self.neo4j_enabled = neo4j_uri is not None and neo4j_user is not None and neo4j_password is not None
        
        if self.neo4j_enabled:
            try:
                self.driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
                logger.info("Neo4j connection established")
            except Exception as e:
                logger.warning(f"Could not connect to Neo4j: {e}")
                self.neo4j_enabled = False
        else:
            logger.info("Running in data extraction mode only (no Neo4j)")
        
        # Define the main DataExpert.io URL
        self.main_url = "https://www.dataexpert.io/#featured-programs"
        
        # Define detailed curriculum for each bootcamp (from user's provided data)
        self.curriculum_data = {
            'data_engineering': [
                'Real Time Data (Spark and Kafka Streaming) (2.2 hrs)',
                'Dimensional Data Modeling in Iceberg (4.1 hrs)',
                'Fact Data Modeling with Apache Iceberg (5.2 hrs)',
                'Data Quality Patterns in Apache Airflow (2.6 hrs)',
                'Unit and Integration Testing Spark Pipelines (3.7 hrs)',
                'Streaming Pipelines with Kafka and Spark Streaming (2.4 hrs)',
                'Analytical Patterns & Analysis with Trino (2.6 hrs)',
                'Large Language Models (1.8 hrs)',
                'Data Impact Communication & Visualization (2.4 hrs)',
                'Passing Analytics Engineer Interviews (2.6 hrs)',
                'Change Data Capture (CDC) and Analytical Patterns (5.5 hrs)',
                'Community Engagement (1.8 hrs)',
                'Snowflake Fundamentals',
                'Advanced Snowflake Techniques',
                'Apache Spark Fundamentals',
                'Advanced Apache Spark Techniques',
                'dbt (2.9 hrs)',
                'January 2025 Bootcamp Kickoff',
                'Iceberg + Trino (3.9 hrs)',
                'Q&A with Zach Wilson (2.6 hrs)',
                'Guest Speaker Sessions (6.5 hrs)',
                'Career Development Sessions (4.5 hrs)',
                'TA Office Hours (6.1 hrs)',
                'Airflow + Trino (3.2 hrs)',
                'Snowflake + dbt Basics (3.5 hrs)',
                'Databricks Basics (2.2 hrs)',
                'Advanced Spark on Databricks (3.6 hrs)',
                'Snowflake + Advanced dbt (4.1 hrs)',
                'Analytical Patterns and Advanced SQL (4.1 hrs)',
                'Bonus - LLMs (4.8 hrs)',
                'Capstone Showcase Jan 2025 (2 hrs)',
                'Interview Skills (2.4 hrs)'
            ],
            'analytics_engineering': [
                'Data Modeling on Iceberg (5.6 hrs)',
                'Snowflake + dbt basics (3.8 hrs)',
                'Advanced dbt (3.8 hrs)',
                'End-to-End Project Hacking (4.9 hrs)',
                'Data Modeling on Snowflake (5.2 hrs)',
                'Q&A With Zach Wilson (3.4 hrs)',
                'TA Office Hours (5.7 hrs)',
                'Tech Talks (7.3 hrs)',
                'Career Development'
            ],
            'full_stack_expert': [
                'Advanced Backend Development (4.7 hrs)',
                'Web Dev Fundamentals (5.1 hrs)',
                'Intermediate Frontend Development (3.7 hrs)',
                'Fundamentals of Backend Development (4 hrs)',
                'Intermediate Backend Development (4 hrs)',
                'Advanced Frontend Development (4.8 hrs)',
                'Fullstack Bootcamp Orientation',
                'Office Hours',
                'Q&A with Dan',
                'Boot camp Kickoff',
                'Soft Skills'
            ],
            'community': [
                'Apache Spark Fundamentals (3.6 hrs)',
                'Data Pipeline Maintenance (2.4 hrs)',
                'Data Visualization and Impact (1.8 hrs)',
                'KPIs and Experimentation (2.6 hrs)',
                'Data Quality Patterns (1.8 hrs)',
                'Bootcamp Orientation',
                'Dimensional Data Modeling (4.2 hrs)',
                'Fact Data Modeling (3.9 hrs)',
                'Applying Analytical Patterns (2.8 hrs)',
                'Real-time pipelines with Flink and Kafka (2.8 hrs)'
            ],
            'all_access': [
                'Access to all Data Engineering Bootcamp content',
                'Access to all Analytics Engineering Bootcamp content',
                'Access to all Full Stack Expert Bootcamp content',
                'Access to all Community Bootcamp content',
                'Interview Prep Sessions',
                'LinkedIn Mastery',
                'Exclusive Q&A Sessions',
                'Career Development Resources',
                'Advanced Project Work',
                'Mentorship Opportunities'
            ]
        }
        
    def get_bootcamp_name(self, bootcamp_type: str) -> str:
        """Get the display name for a bootcamp type."""
        names = {
            'all_access': 'DataExpert.io All-Access Subscription',
            'data_engineering': 'DataExpert.io Data Engineering Bootcamp',
            'analytics_engineering': 'DataExpert.io Analytics Engineering Bootcamp',
            'full_stack_expert': 'DataExpert.io Full Stack Expert Bootcamp',
            'community': 'DataExpert.io Community Bootcamp'
        }
        return names.get(bootcamp_type, f'DataExpert.io {bootcamp_type.replace("_", " ").title()}')
    
    def get_technologies(self, bootcamp_type: str) -> List[str]:
        """Get technologies for each bootcamp type."""
        technologies = {
            'all_access': ['AWS', 'Databricks', 'Trino', 'Astronomer', 'Iceberg', 'Snowflake', 'Python', 'SQL', 'Docker', 'Flink', 'Kafka', 'dbt', 'Airflow', 'Spark'],
            'data_engineering': ['Spark', 'Kafka', 'Iceberg', 'Airflow', 'Trino', 'Snowflake', 'dbt', 'Databricks', 'LLMs', 'CDC', 'Flink', 'Data Quality', 'Data Modeling', 'Data Visualization'],
            'analytics_engineering': ['dbt', 'Snowflake', 'Iceberg', 'SQL', 'Data Modeling', 'Airflow'],
            'full_stack_expert': ['React', 'Node.js', 'JavaScript', 'TypeScript', 'HTML', 'CSS', 'Python', 'SQL', 'Git', 'GitHub', 'Docker', 'Backend Development', 'Frontend Development'],
            'community': ['Spark', 'Flink', 'Kafka', 'Data Visualization', 'Data Quality', 'Data Modeling', 'KPIs']
        }
        return technologies.get(bootcamp_type, ['Python', 'SQL'])
    
    def get_features(self, bootcamp_type: str) -> List[str]:
        """Get features for each bootcamp type."""
        features = {
            'all_access': [
                "250+ Hours of Content",
                "Manage tables with Iceberg and Snowflake",
                "Join a community of dedicated learners",
                "Build an awesome portfolio!",
                "Access to AWS, Premium Databricks, Trino, and Astronomer"
            ],
            'data_engineering': [
                "Comprehensive data engineering curriculum",
                "Hands-on projects with real datasets",
                "Industry-standard tools and frameworks",
                "Portfolio development",
                "Community access and networking"
            ],
            'analytics_engineering': [
                "Modern data stack training",
                "dbt and Airflow expertise",
                "Data modeling and transformation",
                "Real-world project experience",
                "Career support and guidance"
            ],
            'full_stack_expert': [
                "Full-stack development skills",
                "Frontend and backend technologies",
                "Database design and management",
                "Deployment and DevOps practices",
                "Project portfolio development"
            ],
            'community': [
                "Free community access",
                "Fundamental data engineering concepts",
                "Hands-on learning experience",
                "Community networking",
                "Basic portfolio development"
            ]
        }
        return features.get(bootcamp_type, ["Comprehensive curriculum", "Hands-on projects", "Community access"])
    
    def get_prerequisites(self, bootcamp_type: str) -> List[str]:
        """Get prerequisites for each bootcamp type."""
        prerequisites = {
            'all_access': [
                "Proficiency in Python and SQL",
                "Basic understanding of Docker, Flink, and Kafka"
            ],
            'data_engineering': [
                "Proficiency in Python and SQL",
                "Basic understanding of data concepts",
                "Familiarity with command line tools"
            ],
            'analytics_engineering': [
                "Proficiency in SQL",
                "Basic understanding of data concepts",
                "Familiarity with Python (helpful but not required)"
            ],
            'full_stack_expert': [
                "Basic programming knowledge",
                "Familiarity with HTML and CSS",
                "Understanding of web development concepts"
            ],
            'community': [
                "Basic programming knowledge",
                "Interest in data engineering",
                "No prior experience required"
            ]
        }
        return prerequisites.get(bootcamp_type, ["Basic programming knowledge"])
    
    def get_pricing(self, bootcamp_type: str) -> Dict[str, str]:
        """Get pricing for each bootcamp type."""
        pricing = {
            'all_access': {
                'monthly': '$125/month',
                'yearly': '$1500/yr'
            },
            'data_engineering': {
                'one_time': '$999',
                'installments': '$299/month for 4 months'
            },
            'analytics_engineering': {
                'one_time': '$799',
                'installments': '$249/month for 4 months'
            },
            'full_stack_expert': {
                'one_time': '$899',
                'installments': '$279/month for 4 months'
            },
            'community': {
                'free': 'Free for everyone'
            }
        }
        return pricing.get(bootcamp_type, {'one_time': '$799'})
    
    def get_content_hours(self, bootcamp_type: str) -> str:
        """Get content hours for each bootcamp type."""
        hours = {
            'all_access': '250+ Hours of Content',
            'data_engineering': '100+ Hours of Content',
            'analytics_engineering': '40+ Hours of Content',
            'full_stack_expert': '30+ Hours of Content',
            'community': '30+ Hours of Content'
        }
        return hours.get(bootcamp_type, '40+ Hours of Content')
    
    def get_curriculum(self, bootcamp_type: str) -> List[str]:
        """Get curriculum for a specific bootcamp type."""
        return self.curriculum_data.get(bootcamp_type, [])
    
    def load_all_bootcamps(self) -> List[Dict[str, Any]]:
        """Load all bootcamp data with curriculum information."""
        all_bootcamps = []
        
        # Create all 5 bootcamps with their curriculum data
        bootcamp_types = ['all_access', 'data_engineering', 'analytics_engineering', 'full_stack_expert', 'community']
        
        for bootcamp_type in bootcamp_types:
            bootcamp_data = {
                'name': self.get_bootcamp_name(bootcamp_type),
                'type': bootcamp_type,
                'url': self.main_url,
                'description': f'DataExpert.io {bootcamp_type.replace("_", " ").title()} program with comprehensive curriculum',
                'technologies': self.get_technologies(bootcamp_type),
                'features': self.get_features(bootcamp_type),
                'prerequisites': self.get_prerequisites(bootcamp_type),
                'pricing': self.get_pricing(bootcamp_type),
                'content_hours': self.get_content_hours(bootcamp_type),
                'curriculum': self.get_curriculum(bootcamp_type)
            }
            all_bootcamps.append(bootcamp_data)
            logger.info(f"Created {bootcamp_type} bootcamp with {len(bootcamp_data['curriculum'])} curriculum items")
        
        return all_bootcamps
    
    def create_bootcamp_node(self, bootcamp_data: Dict[str, Any]):
        """Create a bootcamp node in Neo4j."""
        with self.driver.session() as session:
            session.run("""
                MERGE (b:Bootcamp {name: $name})
                SET b.type = $type,
                    b.url = $url,
                    b.description = $description,
                    b.content_hours = $content_hours
            """, name=bootcamp_data['name'],
                 type=bootcamp_data['type'],
                 url=bootcamp_data['url'],
                 description=bootcamp_data['description'],
                 content_hours=bootcamp_data['content_hours'])
    
    def create_technology_nodes(self, technologies: List[str]):
        """Create technology nodes in Neo4j."""
        with self.driver.session() as session:
            for tech in technologies:
                session.run("""
                    MERGE (t:Technology {name: $name})
                """, name=tech)
    
    def create_feature_nodes(self, features: List[str]):
        """Create feature nodes in Neo4j."""
        with self.driver.session() as session:
            for feature in features:
                session.run("""
                    MERGE (f:Feature {description: $description})
                """, description=feature)
    
    def create_prerequisite_nodes(self, prerequisites: List[str]):
        """Create prerequisite nodes in Neo4j."""
        with self.driver.session() as session:
            for prereq in prerequisites:
                session.run("""
                    MERGE (p:Prerequisite {description: $description})
                """, description=prereq)
    
    def create_curriculum_nodes(self, curriculum: List[str]):
        """Create curriculum nodes in Neo4j."""
        with self.driver.session() as session:
            for course in curriculum:
                session.run("""
                    MERGE (c:Curriculum {title: $title})
                """, title=course)
    
    def create_relationships(self, bootcamp_data: Dict[str, Any]):
        """Create relationships between bootcamp and other nodes."""
        with self.driver.session() as session:
            # Bootcamp -> Technologies
            for tech in bootcamp_data['technologies']:
                session.run("""
                    MATCH (b:Bootcamp {name: $bootcamp_name})
                    MATCH (t:Technology {name: $tech_name})
                    MERGE (b)-[:TEACHES]->(t)
                """, bootcamp_name=bootcamp_data['name'], tech_name=tech)
            
            # Bootcamp -> Features
            for feature in bootcamp_data['features']:
                session.run("""
                    MATCH (b:Bootcamp {name: $bootcamp_name})
                    MATCH (f:Feature {description: $feature_desc})
                    MERGE (b)-[:OFFERS]->(f)
                """, bootcamp_name=bootcamp_data['name'], feature_desc=feature)
            
            # Bootcamp -> Prerequisites
            for prereq in bootcamp_data['prerequisites']:
                session.run("""
                    MATCH (b:Bootcamp {name: $bootcamp_name})
                    MATCH (p:Prerequisite {description: $prereq_desc})
                    MERGE (b)-[:REQUIRES]->(p)
                """, bootcamp_name=bootcamp_data['name'], prereq_desc=prereq)
            
            # Bootcamp -> Curriculum
            for course in bootcamp_data['curriculum']:
                session.run("""
                    MATCH (b:Bootcamp {name: $bootcamp_name})
                    MATCH (c:Curriculum {title: $course_title})
                    MERGE (b)-[:INCLUDES]->(c)
                """, bootcamp_name=bootcamp_data['name'], course_title=course)
    
    def store_in_neo4j(self, bootcamps_data: List[Dict[str, Any]]):
        """Store all bootcamp data in Neo4j."""
        if not self.neo4j_enabled:
            logger.info("Skipping Neo4j storage (not connected)")
            return
            
        try:
            logger.info("Storing data in Neo4j...")
            
            for bootcamp_data in bootcamps_data:
                # Create nodes
                self.create_bootcamp_node(bootcamp_data)
                self.create_technology_nodes(bootcamp_data['technologies'])
                self.create_feature_nodes(bootcamp_data['features'])
                self.create_prerequisite_nodes(bootcamp_data['prerequisites'])
                self.create_curriculum_nodes(bootcamp_data['curriculum'])
                
                # Create relationships
                self.create_relationships(bootcamp_data)
            
            logger.info("Successfully stored all bootcamp data in Neo4j")
            
        except Exception as e:
            logger.error(f"Error storing data in Neo4j: {e}")
            raise
    
    def close(self):
        """Close the Neo4j driver connection."""
        if self.neo4j_enabled and hasattr(self, 'driver'):
            self.driver.close()
    
    def run(self):
        """Main method to load and store data."""
        try:
            # Load all bootcamps
            bootcamps_data = self.load_all_bootcamps()
            
            # Store in Neo4j
            self.store_in_neo4j(bootcamps_data)
            
            logger.info("Data loading and storage completed successfully!")
            return bootcamps_data
            
        except Exception as e:
            logger.error(f"Error in main execution: {e}")
            raise
        finally:
            self.close()


def main():
    """Main function to run the curriculum loader."""
    import argparse
    import os
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='DataExpert.io Curriculum Loader')
    parser.add_argument('--uri', default=None,
                       help='Neo4j URI (optional, e.g., bolt://localhost:7687)')
    parser.add_argument('--user', default=None,
                       help='Neo4j username (optional)')
    parser.add_argument('--password', default=None,
                       help='Neo4j password (optional)')
    parser.add_argument('--extract-only', action='store_true',
                       help='Extract data only, skip Neo4j storage')
    
    args = parser.parse_args()
    
    # If extract-only flag is set, don't use Neo4j
    if args.extract_only:
        args.uri = None
        args.user = None
        args.password = None
    else:
        # Try to get Neo4j credentials from environment variables if not provided as arguments
        if not args.uri:
            args.uri = os.environ.get('NEO4J_URI')
        if not args.user:
            args.user = os.environ.get('NEO4J_USER')
        if not args.password:
            args.password = os.environ.get('NEO4J_PASSWORD')
        
        # Log the connection details (without password)
        if args.uri and args.user:
            logger.info(f"Using Neo4j URI: {args.uri}")
            logger.info(f"Using Neo4j user: {args.user}")
            logger.info("Neo4j password: [HIDDEN]")
        else:
            logger.warning("Neo4j credentials not found in arguments or environment variables")
            logger.warning("Available environment variables: NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD")
    
    # Create and run loader
    loader = DataExpertCurriculumLoader(args.uri, args.user, args.password)
    
    try:
        print("Loading DataExpert.io bootcamp curriculum data...")
        
        bootcamps_data = loader.run()
        print("\n" + "="*80)
        print("LOADED BOOTCAMP DATA")
        print("="*80)
        
        for bootcamp in bootcamps_data:
            print(f"\n🏫 Bootcamp: {bootcamp['name']}")
            print(f"📋 Type: {bootcamp['type']}")
            print(f"🔧 Technologies: {', '.join(bootcamp['technologies'])}")
            print(f"✨ Features: {len(bootcamp['features'])} features")
            print(f"📚 Prerequisites: {len(bootcamp['prerequisites'])} prerequisites")
            print(f"📖 Curriculum: {len(bootcamp['curriculum'])} courses")
            print(f"⏱️  Content Hours: {bootcamp['content_hours']}")
            
            # Show first few curriculum items
            if bootcamp['curriculum']:
                print("📚 Sample Curriculum:")
                for i, course in enumerate(bootcamp['curriculum'][:5]):
                    print(f"   {i+1}. {course}")
                if len(bootcamp['curriculum']) > 5:
                    print(f"   ... and {len(bootcamp['curriculum']) - 5} more courses")
            print("-" * 80)
        
        print(f"\n✅ Successfully loaded {len(bootcamps_data)} bootcamps with curriculum data!")
        
    except Exception as e:
        print(f"❌ Error: {e}")


if __name__ == "__main__":
    main()
