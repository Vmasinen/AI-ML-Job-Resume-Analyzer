# System Architecture Documentation

## 1. System Overview

The AI-Powered Job Analysis & Resume Matching System is a comprehensive solution that leverages artificial intelligence, graph databases, and vector search to provide intelligent job matching and career guidance.

## 2. Architecture Diagrams

### 2.1 High-Level System Architecture

```mermaid
graph TB
    subgraph "Client Layer"
        Web[Web Browser]
        Mobile[Mobile App - Future]
    end
    
    subgraph "Presentation Layer"
        UI[React/HTML UI]
        Chat[Chat Interface]
        Graph[Graph Visualization]
    end
    
    subgraph "API Gateway"
        FastAPI[FastAPI Backend]
        Auth[Authentication]
        RateLimit[Rate Limiting]
    end
    
    subgraph "AI/ML Services"
        LLM[OpenAI GPT-4o-mini]
        Embeddings[Sentence Transformers]
        NER[Named Entity Recognition]
        Skills[Skill Extraction]
        Matching[Skill Matching Engine]
    end
    
    subgraph "Data Layer"
        Neo4j[(Neo4j Graph DB)]
        Milvus[(Milvus Vector DB)]
        FileStorage[File Storage]
        Cache[Redis Cache]
    end
    
    subgraph "External Services"
        WebScraping[BeautifulSoup4]
        EmailService[SMTP Service]
        Railway[Railway Deployment]
        Vercel[Vercel Frontend]
    end
    
    Web --> UI
    Mobile --> UI
    
    UI --> FastAPI
    Chat --> FastAPI
    Graph --> FastAPI
    
    FastAPI --> Auth
    FastAPI --> RateLimit
    
    FastAPI --> LLM
    FastAPI --> Embeddings
    FastAPI --> NER
    FastAPI --> Skills
    FastAPI --> Matching
    
    FastAPI --> Neo4j
    FastAPI --> Milvus
    FastAPI --> FileStorage
    FastAPI --> Cache
    
    FastAPI --> WebScraping
    FastAPI --> EmailService
    
    Neo4j -.-> Graph
    Milvus -.-> Chat
```

### 2.2 Data Flow Architecture

```mermaid
flowchart TD
    A[Job URL Input] --> B[Web Scraping]
    C[Resume Upload] --> D[PDF Processing]
    
    B --> E[Text Extraction]
    D --> F[Resume Text]
    
    E --> G[Entity Recognition]
    F --> H[Skill Extraction]
    
    G --> I[Job Title, Company, Location]
    H --> J[Resume Skills]
    
    I --> K[Neo4j Graph Storage]
    J --> L[Skill Matching]
    
    K --> M[Graph Relationships]
    L --> N[Match Score Calculation]
    
    M --> O[Market Insights]
    N --> P[Recommendations]
    
    O --> Q[Email Report]
    P --> Q
    
    Q --> R[User Dashboard]
```

### 2.3 AI Agent Workflow

```mermaid
sequenceDiagram
    participant U as User
    participant UI as Web Interface
    participant API as FastAPI Backend
    participant AI as AI Services
    participant DB as Databases
    participant Ext as External Services
    
    U->>UI: Submit Job URL + Resume
    UI->>API: POST /api/graph/analyze
    
    API->>Ext: Web Scrape Job Posting
    Ext-->>API: Job Text Content
    
    API->>AI: Extract Job Entities
    AI-->>API: Title, Company, Location, Skills
    
    API->>AI: Extract Resume Skills
    AI-->>API: Resume Skills List
    
    API->>AI: Calculate Skill Match
    AI-->>API: Match Score & Analysis
    
    API->>DB: Store in Neo4j Graph
    API->>DB: Store in Milvus Vectors
    
    API->>AI: Generate Recommendations
    AI-->>API: Bootcamp Suggestions
    
    API->>Ext: Send Email Report
    API-->>UI: Analysis Results
    
    UI-->>U: Display Results & Insights
```

## High-Level Chat Interface Flow

```mermaid
graph TB
    A[User Types Question] --> B[Frontend Form Submit]
    B --> C[UI Updates: Disable Button, Show Thinking]
    C --> D[POST /api/graph/chat]
    
    D --> E[Backend: Create Neo4j Driver]
    E --> F[Graph Search: Query Classification]
    F --> G[Neo4j Cypher Queries]
    
    D --> H[Vector Search: Milvus]
    H --> I[Generate Embeddings]
    I --> J[Semantic Search]
    
    G --> K[Result Combination]
    J --> K
    K --> L[Re-ranking Algorithm]
    
    L --> M{OpenAI Available?}
    M -->|Yes| N[LLM Enhancement]
    M -->|No| O[Formatted Response]
    N --> P[Enhanced Response]
    O --> P
    
    P --> Q[API Response]
    Q --> R[Frontend: Remove Thinking]
    R --> S[Display AI Response]
    S --> T[Clear Input, Scroll]
    
    style A fill:#e1f5fe
    style T fill:#e8f5e8
    style P fill:#fff3e0
    style K fill:#f3e5f5
```

## Chat Interface Steps

### 1. **User Input Phase**
- User types question in chat interface
- Frontend validates input (non-empty)
- Form submission triggers JavaScript handler

### 2. **UI Feedback Phase**
- Disable submit button, show "⏳ Thinking..."
- Add user message to chat display
- Show AI thinking indicator with progress steps:
  - 📊 Graph: Querying Neo4j knowledge base
  - 🔍 Vector: Searching semantic similarities  
  - 🔄 Combining and re-ranking results

### 3. **Backend Processing Phase**
- **Graph Search**: Pattern matching → Query classification → Neo4j Cypher queries
- **Vector Search**: Question embedding → Milvus semantic search
- **Result Combination**: Merge graph + vector results with re-ranking
- **Response Enhancement**: Optional OpenAI LLM enhancement

### 4. **Response Generation Phase**
- **Resume Redirect**: Guide to resume analyzer
- **Company Queries**: Enhanced with OpenAI context
- **Bootcamp Queries**: Direct formatting
- **General Queries**: OpenAI enhancement if available

### 5. **Frontend Display Phase**
- Remove thinking indicator
- Add AI response to chat
- Special formatting for resume redirects
- Clear input field, scroll to bottom

### 6. **Error Handling**
- Network errors → User-friendly messages
- API errors → Graceful fallbacks
- Database errors → Service unavailable messages

## Key Characteristics

- **Hybrid Search**: Structured (Graph) + Semantic (Vector)
- **Real-time**: No caching, fresh results each query
- **Progressive Enhancement**: Works without OpenAI, enhanced with it
- **User Experience**: Visual feedback throughout process
- **Error Resilience**: Multiple fallback mechanisms

## 3. Component Details

### 3.1 Frontend Components

```mermaid
graph LR
    subgraph "Frontend Architecture"
        Pages[Page Components]
        Forms[Form Components]
        Charts[Chart Components]
        Utils[Utility Functions]
    end
    
    subgraph "Pages"
        Home[Home Page]
        Analysis[Analysis Page]
        Chat[Chat Interface]
        Graph[Graph View]
        Results[Results Page]
    end
    
    subgraph "Forms"
        JobForm[Job Analysis Form]
        ChatForm[Chat Input]
        UploadForm[File Upload]
    end
    
    subgraph "Charts"
        MatchChart[Match Score Chart]
        SkillChart[Skill Comparison]
        TrendChart[Market Trends]
    end
    
    Pages --> Forms
    Pages --> Charts
    Forms --> Utils
    Charts --> Utils
```

### 3.2 Backend Services

```mermaid
graph TB
    subgraph "API Endpoints"
        Analyze[/api/graph/analyze]
        Chat[/api/graph/chat]
        Health[/api/graph/health]
        Companies[/api/graph/companies]
        Bootcamps[/api/graph/bootcamps]
    end
    
    subgraph "Core Services"
        JobService[Job Analysis Service]
        ResumeService[Resume Processing Service]
        MatchingService[Skill Matching Service]
        GraphService[Graph Query Service]
        EmailService[Email Service]
    end
    
    subgraph "AI Services"
        LLMService[LLM Integration]
        EmbeddingService[Embedding Service]
        NERService[Entity Recognition]
        SkillService[Skill Extraction]
    end
    
    Analyze --> JobService
    Chat --> GraphService
    Companies --> GraphService
    Bootcamps --> GraphService
    
    JobService --> LLMService
    JobService --> NERService
    JobService --> SkillService
    
    ResumeService --> SkillService
    MatchingService --> EmbeddingService
    
    JobService --> EmailService
    ResumeService --> EmailService
```

### 3.3 Database Schema

```mermaid
erDiagram
    Job {
        string id PK
        string title
        string company
        string location
        string url
        string description
        timestamp createdAt
        timestamp updatedAt
    }
    
    Resume {
        string id PK
        string filename
        string content
        timestamp uploadedAt
    }
    
    Company {
        string name PK
        int jobCount
        string[] locations
        string[] skills
    }
    
    Skill {
        string name PK
        int frequency
        string category
    }
    
    Bootcamp {
        string id PK
        string name
        string description
        string[] skills
        string url
        float rating
    }
    
    Job ||--o{ Skill : requires
    Resume ||--o{ Skill : has
    Company ||--o{ Job : posts
    Skill ||--o{ Bootcamp : teaches
```

## 4. Technology Stack

### 4.1 Backend Technologies
- **Framework**: FastAPI (Python 3.11+)
- **Database**: Neo4j (Graph), Milvus (Vector)
- **AI/ML**: OpenAI GPT-4o-mini, Sentence Transformers
- **Web Scraping**: BeautifulSoup4, Requests
- **Email**: SMTP with HTML templates
- **Deployment**: Railway, Docker

### 4.2 Frontend Technologies
- **Framework**: Vanilla HTML/CSS/JavaScript
- **Charts**: Chart.js (future enhancement)
- **UI Components**: Custom components
- **Deployment**: Vercel

### 4.3 Infrastructure
- **Hosting**: Railway (Backend), Vercel (Frontend)
- **Database**: Neo4j AuraDB, Milvus Cloud
- **Monitoring**: Railway logs, custom logging
- **Security**: Environment variables, input validation

## 5. Security Architecture

```mermaid
graph TB
    subgraph "Security Layers"
        Input[Input Validation]
        Auth[Authentication]
        RateLimit[Rate Limiting]
        Data[Data Encryption]
        Audit[Audit Logging]
    end
    
    subgraph "Threat Protection"
        XSS[XSS Prevention]
        CSRF[CSRF Protection]
        SQLInjection[SQL Injection Prevention]
        FileUpload[File Upload Security]
    end
    
    Input --> Auth
    Auth --> RateLimit
    RateLimit --> Data
    Data --> Audit
    
    XSS --> Input
    CSRF --> Auth
    SQLInjection --> Data
    FileUpload --> Input
```

## 6. Performance Optimization

### 6.1 Caching Strategy
- **Redis Cache**: Session data, query results
- **Browser Cache**: Static assets, API responses
- **CDN**: Global content delivery

### 6.2 Database Optimization
- **Neo4j Indexing**: Company names, skill names
- **Milvus Indexing**: Vector similarity search
- **Query Optimization**: Efficient Cypher queries

### 6.3 API Optimization
- **Async Processing**: Non-blocking operations
- **Connection Pooling**: Database connections
- **Response Compression**: Gzip compression

## 7. Scalability Considerations

### 7.1 Horizontal Scaling
- **Load Balancing**: Multiple API instances
- **Database Sharding**: Partition by company/region
- **Microservices**: Separate concerns

### 7.2 Vertical Scaling
- **Resource Allocation**: CPU/Memory optimization
- **Database Tuning**: Query performance
- **Caching Layers**: Multi-level caching

## 8. Monitoring & Observability

### 8.1 Metrics
- **Performance**: Response time, throughput
- **Business**: Analysis count, match accuracy
- **Infrastructure**: CPU, memory, disk usage

### 8.2 Logging
- **Application Logs**: Error tracking, debugging
- **Access Logs**: User activity, API usage
- **Audit Logs**: Data changes, security events

### 8.3 Alerting
- **Error Alerts**: Failed requests, exceptions
- **Performance Alerts**: Slow responses, high latency
- **Business Alerts**: Low match accuracy, system downtime

---

*This architecture documentation provides a comprehensive technical overview of the system design, implementation details, and operational considerations.*
