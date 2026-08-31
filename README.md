# MedOrchestrate

Clinician-facing, multimodal (text + medical report + MRI image) clinical
decision-support prototype. Not a real medical device — a research
prototype.

- Backend: Python 3.11 + FastAPI
- Agent orchestration: CrewAI (Google Gemini for all agent reasoning)
- RAG: BioBERT sentence embeddings + Qdrant
- Frontend: React + Tailwind
- DB: SQLite (dev)
- Deployment: Docker Compose

## Backend setup

```bash
python -m venv venv
venv\Scripts\activate   # Windows
source venv/bin/activate  # macOS/Linux

pip install -r requirements.txt

cp .env.example .env
# fill in GEMINI_API_KEY, QDRANT_URL, etc. in .env

uvicorn backend.main:app --reload
```

Check the health endpoint:

```bash
curl http://127.0.0.1:8000/health
```

## Frontend setup

```bash
cd frontend
npm install
npm run dev
```

## Project structure

```
backend/
  main.py              FastAPI app entrypoint
  api/                 HTTP routes and request/response schemas
  agents/              CrewAI agents (clinical, imaging, RAG, evidence, fusion, optimizer)
  rag/                 Embeddings, ingestion, retrieval, reranking
  services/            Confidence scoring, orchestration, storage, logging
  models/schemas.py    Shared Pydantic contracts used across the whole backend
  tests/               Backend test suite
frontend/
  src/                 React app (components, pages, services)
data/
  knowledge_base/      Source documents for RAG ingestion (PubMed, guidelines, symptom-disease)
  images/              MRI/imaging inputs
  test_cases/          Synthetic shared test cases
```

## Status

This is the structural scaffold only: shared schemas, the `/health`
endpoint, and one synthetic test case. No agent logic is implemented yet.
