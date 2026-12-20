# AutoClaim AI – Automated motor claim processing

AutoClaim AI is an AI-assisted motor claim processing system built with a **Streamlit** frontend, a **FastAPI** backend, **LangGraph** multi-agent orchestration, **ChromaDB** RAG retrieval, and **SQLite** persistence.

## Architecture

```text
Streamlit UI (port 8501)
   │  HTTP + Bearer Token (KNOWLEDGEHUB_API_URL)
   ▼
FastAPI Backend (port 8000)
   ├── /api/auth/*        ──► SQLite users + HMAC-SHA256 tokens
   ├── /api/claims/*      ──► Structured claims dataset + role scoping
   ├── /api/chat/*        ──► LangGraph helpdesk_graph + SQLite checkpoints + InMemoryStore
   └── /api/reports/*     ──► Claim Specialist + RAG + Coordinator + SQLite report_store
```

### Key Components

1. **Streamlit Frontend (`src/frontend/app.py`)**
   - Handles UI rendering, user input, HTTP calls via `api_request()`, and session-level `auth_token` / `auth_user`.
   - Does not import or invoke LangGraph, ChromaDB, or SQLite directly.
   - Opens directly on **Customer Dashboard** (login-free general policy Q&A via `/api/chat/public`), with **Claim Officer Login** and **Reviewer Login** in the top navigation.

2. **FastAPI Backend (`src/backend/`)**
   - `app.py`: Initializes SQLite checkpointing, `InMemoryStore`, `build_graph()`, default staff accounts, and `AUTH_SECRET_KEY` validation on startup.
   - `deps.py`: Signs and verifies HMAC-SHA256 Bearer tokens (`AUTH_SECRET_KEY` required) and enforces role-based access (`require_roles`).
   - `routers/auth.py`: Customer registration, login, and `/api/auth/me`.
   - `routers/chat.py`: Runs `helpdesk_graph` turns, exposes checkpointed thread history, enforces customer thread ownership (`chat_threads` + checkpoint `customer_id`), supports HITL `Command(resume=...)` for officers/reviewers, and manages customer preferences.
   - `routers/claims.py`: Lists and retrieves claims with customer-scoped filtering.
   - `routers/reports.py`: Orchestrates `build_report_workflow()` (`report_graph.py`) with `Command(resume=...)` across `officer_review` and `reviewer_review` interrupts, persists `report_id ↔ thread_id` mappings in `report_workflows`, enforces `MAX_REVIEW_CYCLES = 3`, blocks duplicate decisions, and serves the audit trail.

3. **Four-Agent LangGraph Orchestration (`src/workflows/helpdesk_graph.py`)**
   - **Supervisor** (`src/agents/supervisor.py`): Routes between specialists, human review, and coordinator using `HelpdeskState`.
   - **Claim Specialist** (`src/agents/claim_specialist.py`): Evaluates claim records, coverage rules, and repair estimates.
   - **Policy Specialist** (`src/agents/policy_specialist.py`): Performs ChromaDB RAG retrieval (`src/retrieval/`) with role-based access filtering (`shared` vs `claims_reviewer`).
   - **Coordinator** (`src/agents/coordinator.py`): Synthesizes `FinalResponse` with citations or builds draft `ClaimReport` objects.

4. **Persistence (`storage/`)**
   - `storage/checkpoints.db`: LangGraph SQLite checkpointer for both customer conversation threads (`helpdesk_graph`) and report review workflows (`report_graph`).
   - `storage/claims.db`: SQLite tables for `users`, `chat_threads`, `report_workflows`, `claim_reports`, `reviewer_decisions`, and `report_audit`.
   - `storage/chroma_db/`: Vector store for policy and SOP documents.

## Setup & Startup (Windows PowerShell)

1. Configure `KnowledgeHub/.env` (see `.env.example`):
   - `GOOGLE_API_KEY`
   - `AUTH_SECRET_KEY` (required by FastAPI on startup)
   - `KNOWLEDGEHUB_API_URL=http://127.0.0.1:8000`

2. Start the **FastAPI backend** (from `KnowledgeHub/`):
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn src.backend.app:app --reload --port 8000
   ```
   - Health check: `http://127.0.0.1:8000/health`
   - Swagger docs: `http://127.0.0.1:8000/docs`

3. Start the **Streamlit frontend** (in a second terminal from `KnowledgeHub/`):
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run src/frontend/app.py --server.port 8501
   ```

## Known Limitations

- **Legacy Reports Without Checkpoints**: Previously created reports in `claims.db` that predate `report_workflows` have no LangGraph checkpoint; they remain readable in the Reviewer queue (`has_checkpoint: false`) and cannot be resumed via `report_graph`.
- **Long-Term Preferences**: `InMemoryStore` persists customer preferences for the lifetime of the FastAPI process; restarting the backend clears in-memory preferences.
- **Production Hardening**: The current setup uses SQLite and custom HMAC tokens for local/demo deployment and is not hardened for multi-instance production scaling.
