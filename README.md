# MedOrchestrate

Clinician-facing, multimodal (text + medical report + MRI image) clinical
decision-support prototype. Not a real medical device — a research
prototype.

- Backend: Python 3.12 + FastAPI
- Agent orchestration: CrewAI (Google Gemini for all agent reasoning)
- Imaging: BiomedCLIP zero-shot classification (neuro + chest/pulmonary label sets)
- RAG: BioBERT sentence embeddings + Qdrant (local embedded store, no server needed)
- Live evidence: PubMed + MedlinePlus (keyless public APIs)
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
# fill in GEMINI_API_KEY at minimum; QDRANT_URL/PUBMED_API_KEY are optional
# (Qdrant runs embedded locally and PubMed/MedlinePlus need no key)
```

**Build the offline knowledge base** (required once before RAG retrieval will
return anything — the local Qdrant index isn't checked into the repo):

```bash
python -m backend.rag.ingest
```

**Run the server:**

```bash
python -m uvicorn backend.main:app --reload
```

> Use `python -m uvicorn`, not bare `uvicorn` — if you have more than one
> Python environment on your PATH, the bare command can resolve to the
> wrong one's `uvicorn.exe` and fail with confusing `ModuleNotFoundError`s
> for packages that are actually installed in *this* venv. Same applies to
> `pytest` below.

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

Opens at `http://localhost:5173`.

## Running tests

```bash
python -m pytest backend/tests/
```

## Evaluation harness

Runs every synthetic case in `data/test_cases/` through the real pipeline
and reports summary metrics (confidence, HITL rate, optimizer activation,
latency, etc.):

```bash
python -m backend.tests.run_evaluation --output evaluation_report.csv
```

Add `--ablation` for the optional LLM-only vs RAG vs RAG+live vs full-system
comparison (slower — re-runs several stages per case).

## Project structure

```
backend/
  main.py              FastAPI app entrypoint
  api/                 HTTP routes and request/response schemas
  agents/               clinical, imaging, rag, evidence, fusion, optimizer agents
  rag/                  Embeddings, ingestion, retrieval, reranking
  services/              confidence scoring, CrewAI orchestration, SQLite storage, logging
  models/schemas.py     Shared Pydantic contracts used across the whole backend
  tests/                 Backend test suite + evaluation harness
frontend/
  src/
    pages/               CaseSubmission, Processing, Report, Review
    components/          ConfidenceBar, ReportSummary, StageChecklist
    services/api.js       fetch wrapper for the backend
data/
  knowledge_base/        (unused placeholder — corpus currently lives inline in rag/ingest.py)
  images/                Synthetic demo images (placeholders, not real scans)
  test_cases/             18 synthetic CaseInput fixtures covering the case-shape/failure matrix
```

## Known limitations

- Imaging classification only covers neuro (brain) and chest/pulmonary
  findings — anything else (abdomen, MSK, etc.) is explicitly reported as
  `"unsupported/unrecognized modality"` rather than guessed.
- `POST /diagnose` is synchronous — the client waits for the full pipeline
  in one request. Async polling is a planned fast-follow, not yet built.
- Docker Compose exists but hasn't been run/tested with Docker.
- Gemini's free-tier quota (5 requests/min, 20/day at time of writing) is
  small enough that heavy real usage will hit it — the pipeline degrades
  gracefully when that happens (proven under real repeated failures) rather
  than crashing, but you won't get real diagnoses until either the quota
  resets or billing is enabled on the API key's project.

## Status

Full pipeline implemented and tested: clinical extraction, imaging
classification, offline RAG, live evidence, fusion, confidence scoring, an
iterative optimizer, CrewAI orchestration, the FastAPI backend, the React
frontend (submission → processing → report → HITL review), SQLite
persistence, structured/redacted logging (with optional Langfuse), a
full-matrix integration test suite, and an evaluation harness.
