# RAG System Guide (Graph + Vector)

Hybrid RAG system combining:
- Neo4j (graph insights)
- Milvus (semantic vector search, 384-dim embeddings)
- Optional OpenAI enhancement

## Capabilities
- Job vs resume analysis with match score and skill breakdown
- Personalized bootcamp recommendations based on missing skills (email only; no full bootcamp list)
- Hybrid Graph + Vector chat for job market Q&A
- Milvus blocking init on Railway (ready before serving)
- Health checks for deployment and diagnostics
- Email report with action plan and learning priorities

## Architecture
User → FastAPI → Graph (Neo4j) + Vector (Milvus) → Re-rank → Optional LLM → Response/UI/Email

Key components:
- FastAPI app in `main.py`
- Startup orchestrator `railway_start.py` (blocks on ML + Milvus in Railway)
- Web UI at `/ui` (static HTML/CSS/JS)

## Quick Start (Local)
1) Install deps
```bash
pip install -r requirements.txt
```
2) Environment
```env
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password
OPENAI_API_KEY=optional
SMTP_SERVER=smtp.gmail.com
SMTP_PORT=587
SMTP_USERNAME=your_email
SMTP_PASSWORD=your_app_password
SENDER_EMAIL=your_email
MILVUS_URI=your_milvus_uri
MILVUS_API_KEY=your_milvus_key
MILVUS_COLLECTION_NAME=job_market_embeddings
```
3) Run
```bash
python railway_start.py
```
Open: http://localhost:8003/ui

Tip: To simulate Railway blocking init locally:
```powershell
$env:FORCE_RAILWAY_MODE="1"; python railway_start.py
```

## Deployment (Railway)
- Build: Nixpacks; installs `requirements-build.txt` only (fast)
- Start: `python railway_start.py`
- Healthcheck: `/railway-health`, timeout 600s
- On first boot, dependencies and Milvus init may take minutes; timeout covers cold start

## Usage
### UI
- Analyze Job vs Resume: provide job URL, upload resume, enter email; detailed email includes personalized bootcamps only.
- Chat: ask job-market questions; to target job postings in vector search, phrase queries with role + skills + location (e.g., “data engineer jobs with Python and Spark in Seattle”).

### API Endpoints
- `GET /ui` UI
- `GET /` basic status
- `GET /healthz`, `GET /health` health checks
- `GET /railway-health` Railway health
- `GET /api/graph/graph` (not used) — prefer endpoints below
- `GET /api/graph/vector-status` Milvus stats
- `POST /api/graph/chat` Hybrid Graph+Vector chat
- `POST /api/graph/analyze` Form upload: `job_link`, `resume_file`, `email`
- `POST /force-vector-init` Force vector init (debug)

Request examples:
```bash
curl -X POST http://localhost:8003/api/graph/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "Find senior data engineer job postings requiring Python and Spark"}'

curl -X POST http://localhost:8003/api/graph/analyze \
  -F "job_link=https://example.com/job" \
  -F "resume_file=@resume.pdf" \
  -F "email=user@example.com"
```

## Vector Database
- Collection: `job_market_embeddings`
- Embedding model: `all-MiniLM-L6-v2` (384-dim)
- Index: IVF_FLAT, metric: COSINE
- Stored records use `text_type`:
  - `job_posting` for job embeddings
  - `resume` for resumes

To list distinct `text_type` values (ad hoc):
```python
from pymilvus import Collection; import os
c = Collection(os.getenv("MILVUS_COLLECTION_NAME", "job_market_embeddings"))
rows = c.query(expr="", output_fields=["text_type"], limit=10000)
print(sorted({r["text_type"] for r in rows}))
```

## Email Policy
- Email includes: job/resume summary, match score, missing/matched skills, action plan, and personalized bootcamps based on missing skills.
- Email does not include a full “All Bootcamps” list.

## Troubleshooting
- Milvus init errors: verify `MILVUS_URI`, `MILVUS_API_KEY`; check `/api/graph/vector-status`.
- Neo4j errors: verify URI/credentials, run a test `RETURN 1`.
- Healthcheck timeouts on Railway: confirm `healthcheckTimeout` is 600 and first-boot logs show model and Milvus init completing.

## Notes
- Local dev defaults to deferred ML imports for faster startup; Railway blocks until ready.
- You can toggle local Railway behavior with `FORCE_RAILWAY_MODE=1`.
