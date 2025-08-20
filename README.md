# AI-Powered Job Analysis & Resume Matching System

A comprehensive AI-driven platform that analyzes job postings against resumes, provides skill matching insights, and offers personalized career recommendations using graph databases and vector search.

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- Neo4j Database (AuraDB or local)
- Milvus Vector Database (optional)
- OpenAI API Key (optional)

### Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd rag-vercel-example
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables**
   ```bash
   cp .env.example .env
   # Edit .env with your configuration
   ```

4. **Run the application**
   ```bash
   python main.py
   ```

5. **Access the application**
   - Web UI: http://localhost:8003
   - API Docs: http://localhost:8003/docs

## 📋 Features

### Core Functionality
- **Job Analysis**: Extract and analyze job postings from URLs
- **Resume Processing**: Parse PDF resumes and extract skills
- **Skill Matching**: AI-powered skill comparison and scoring
- **Graph Insights**: Neo4j-based job market analysis
- **Chat Interface**: Natural language queries about job market
- **Email Reports**: Automated analysis reports

### AI/ML Capabilities
- **Entity Recognition**: Extract job titles, companies, locations
- **Skill Extraction**: NLP-based skill identification
- **Semantic Matching**: Vector similarity for skill comparison
- **LLM Integration**: OpenAI GPT-4o-mini for enhanced analysis
- **Graph Analytics**: Neo4j Cypher queries for insights

### User Experience
- **Responsive UI**: Modern web interface
- **Real-time Analysis**: Fast processing and results
- **Interactive Charts**: Visual data representation
- **Auto-clear Forms**: Improved user experience
- **Email Integration**: Automated report delivery

## 🏗️ System Architecture

### High-Level Overview
```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Web Frontend  │    │  FastAPI Backend│    │   AI/ML Layer   │
│                 │◄──►│                 │◄──►│                 │
│ • Job Analysis  │    │ • REST APIs     │    │ • OpenAI LLM    │
│ • Chat Interface│    │ • Web Scraping  │    │ • Embeddings    │
│ • Graph View    │    │ • Email Service │    │ • NER Engine    │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                │
                                ▼
                       ┌─────────────────┐
                       │   Data Layer    │
                       │                 │
                       │ • Neo4j Graph   │
                       │ • Milvus Vector │
                       │ • File Storage  │
                       └─────────────────┘
```

### Technology Stack
- **Backend**: FastAPI, Python 3.11+
- **Frontend**: HTML/CSS/JavaScript
- **Databases**: Neo4j (Graph), Milvus (Vector)
- **AI/ML**: OpenAI GPT-4o-mini, Sentence Transformers
- **Deployment**: Railway, Vercel
- **Web Scraping**: BeautifulSoup4

## 📊 Business Problem & Solution

### Problem Statement
Organizations and job seekers face significant challenges in recruitment:
- **Job Seekers**: Difficulty understanding skill matches, lack of career guidance
- **Organizations**: High volume of unqualified applications, manual screening
- **Career Development**: No systematic skill tracking or market insights

### Solution Value
- **Automated Skill Matching**: AI-driven resume vs. job analysis
- **Personalized Recommendations**: Tailored bootcamp and learning paths
- **Data-Driven Insights**: Graph-based job market analysis
- **Streamlined Process**: Automated extraction and analysis

## 🔧 API Endpoints

### Core Endpoints
- `POST /api/graph/analyze` - Job vs. Resume analysis
- `POST /api/graph/chat` - Interactive chat queries
- `GET /api/graph/health` - System health check
- `GET /api/graph/companies` - Company insights
- `GET /api/graph/bootcamps` - Bootcamp recommendations

### Example Usage
```bash
# Analyze job posting vs resume
curl -X POST "http://localhost:8003/api/graph/analyze" \
  -F "job_link=https://example.com/job" \
  -F "resume_file=@resume.pdf" \
  -F "email=user@example.com"

# Chat query about job market
curl -X POST "http://localhost:8003/api/graph/chat" \
  -H "Content-Type: application/json" \
  -d '{"question": "What companies are hiring for Data Engineers?"}'
```

## 📈 Example Queries & Use Cases

### Job Seeker Queries
```
"What companies are hiring for Data Engineers?"
"Show me bootcamps for Python development"
"What skills are most in demand for Software Engineers?"
"Which companies offer remote work for Data Scientists?"
```

### Analysis Examples
**Data Engineer Position**
- Job: Senior Data Engineer at TechCorp
- Skills Required: Python, SQL, Apache Spark, AWS
- Resume Skills: Python, SQL, Pandas, Machine Learning
- Match Score: 75%
- Recommendations: Apache Spark bootcamp, AWS certification

## 🚀 Deployment

### Railway Deployment
1. Connect your GitHub repository to Railway
2. Set environment variables in Railway dashboard
3. Deploy automatically on push to main branch

### Environment Variables
```bash
# Required
NEO4J_URI=bolt://your-neo4j-instance:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your-password

# Optional
OPENAI_API_KEY=your-openai-key
MILVUS_URI=your-milvus-uri
MILVUS_API_KEY=your-milvus-key
```

## 📚 Documentation

### Detailed Documentation
- **[Project Specification](PROJECT_SPECIFICATION.md)** - Comprehensive project overview
- **[System Architecture](SYSTEM_ARCHITECTURE.md)** - Technical architecture details
- **[RAG System Guide](README_RAG_System.md)** - RAG implementation guide

### Key Components
- **Job Analysis Engine**: Web scraping, entity extraction, skill matching
- **Graph Database**: Neo4j for storing job market relationships
- **Vector Search**: Milvus for semantic similarity search
- **AI Integration**: OpenAI for enhanced analysis and chat
- **Email System**: Automated report generation and delivery

## 🔍 Monitoring & Debugging

### Health Checks
- System health: `GET /api/graph/health`
- Database connectivity: Neo4j and Milvus status
- AI service availability: OpenAI API status

### Logging
- Application logs with detailed error tracking
- Performance metrics and response times
- User activity and API usage statistics

### Common Issues
- **Neo4j Connection**: Ensure database is running and credentials are correct
- **OpenAI API**: Verify API key and model availability
- **File Upload**: Check file size limits and format support

## 🎯 Performance Metrics

### Success Criteria
- **Accuracy**: 85%+ skill matching accuracy
- **Speed**: <30 seconds analysis time
- **User Satisfaction**: 90%+ positive feedback
- **Adoption**: 1000+ analyses per month

### ROI Projections
- **Time Savings**: 70% reduction in manual screening
- **Quality Improvement**: 40% better candidate matches
- **Cost Reduction**: 50% decrease in hiring costs

## 🔮 Future Enhancements

### Phase 2 Features
- Multi-language support for international markets
- Advanced analytics with salary insights
- Integration APIs for ATS/HRIS systems
- Mobile applications for iOS/Android

### Phase 3 Features
- Predictive analytics for job market forecasting
- Advanced skill gap analysis
- Company culture matching
- AI-powered interview preparation

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🆘 Support

For support and questions:
- Create an issue in the GitHub repository
- Check the documentation files
- Review the API documentation at `/docs`

---

**Built with ❤️ using FastAPI, Neo4j, and OpenAI**
