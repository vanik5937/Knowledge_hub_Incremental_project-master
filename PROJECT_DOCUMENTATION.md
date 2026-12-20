# AutoClaim AI – Automated motor claim processing

**Developer and operator guide · 18 December 2026**

AutoClaim AI is a local demonstration of automated motor insurance claim processing for the fictional insurer Northstar Assurance. Customers can ask about policy wording and sample claims. Claim officers prepare reports, and reviewers approve, reject, or request changes. The application records decisions; it does not issue payments.

**Use synthetic data only.** The local interface intentionally opens all three dashboards without a login. The dashboard selector is not an identity check. Keep both servers bound to the loopback address.

[Setup](#1-local-setup) · [Walkthrough](#2-dashboard-walkthrough) · [Architecture](#3-architecture) · [Reports](#4-report-lifecycle) · [API](#5-api-reference) · [Access](#6-access-and-data-boundaries) · [Storage](#7-storage-and-recovery) · [Verification](#8-verification-and-troubleshooting)

## 1. Local setup

Use Windows PowerShell from the project root. Python 3.12 is the reference environment. Internet access and a Google API key are needed for live Gemini calls and PDF embeddings. The [dependencies](requirements.txt) specify minimum versions, not a locked environment.

### Install dependencies

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
~~~

For a fresh installation only, copy [.env.example](.env.example) to `.env` if it does not already exist. Never overwrite working credentials or commit secrets.

| Setting | Purpose |
|---|---|
| GOOGLE_API_KEY | Enables live chat, Gemini generation and embeddings. |
| AUTH_SECRET_KEY | Private signing secret for bearer tokens. Required for token operations, not local demo startup. |
| KNOWLEDGEHUB_API_URL | Streamlit's backend URL. Defaults to http://127.0.0.1:8000. |
| GEMINI_MODEL | Optional generation model override. See [settings](src/config/settings.py). |
| GEMINI_EMBEDDING_MODEL | Optional embedding model override. Use the same model for indexing and search. |

The backend loads the root environment file. Streamlit reads its API URL from the process environment. If changing ports, set `$env:KNOWLEDGEHUB_API_URL` in the frontend terminal before starting it.

### Index the policy library

Run once on a new installation, before launching the servers:

~~~powershell
.\.venv\Scripts\python.exe -c "from src.ingestion.indexer import ingest_documents; print(ingest_documents())"
~~~

Expect an `ok` result with a positive chunk count, or `skipped` for a populated collection. The supplied corpus produced 29 chunks from 19 PDF pages in the validated installation. Counts can change with documents or chunking settings. An existing collection is not automatically refreshed when PDFs change.

The [dataset guide](data/README.md) describes six policy PDFs, five standard operating procedures (SOPs) and eight historical cases. Index PDFs only. The text mirrors are for debugging, and the JSON records serve structured lookups.

### Start the services

In terminal 1:

~~~powershell
.\.venv\Scripts\python.exe -m uvicorn src.backend.app:app --host 127.0.0.1 --port 8000
~~~

In terminal 2, from the same root:

~~~powershell
.\.venv\Scripts\python.exe -m streamlit run src/frontend/app.py --server.address 127.0.0.1 --server.port 8501
~~~

Check [API health](http://127.0.0.1:8000/health), then open the [dashboard](http://127.0.0.1:8501). A healthy response confirms the server is up. The key-configured flag checks presence, not validity, quota or index readiness. Stop each service with Ctrl+C.

## 2. Dashboard walkthrough

### Customer Dashboard

1. Keep the default conversation ID `public-001`, or choose a unique ID such as `demo-claims-01` to start separately.
2. Ask **What does comprehensive motor insurance cover?** Check the cited policy sources.
3. Enter **motor insurance clm-1008** or **clm-1008**. The sample record describes a registered theft claim linked to POLICY-5008. The missing evidence includes a police report and key information.
4. Ask **POLICY-5008** to check the policy account. Compare the result with the [policy records](data/structured_data/policies.json).
5. Change the conversation ID, then return to the original ID. The earlier messages should reappear. A thread ID is a conversation selector, not a password.

The registered claim status, coverage assessment and review decision answer different questions. A repair estimate is not the reported damage amount, insured value or settlement amount.

### Claim Officer Dashboard

Inspect the registered claims, select a claim ID and choose **Generate AI draft**. Review the incident summary, estimate, evidence and citations. Edit the assessment, recommendation and notes as needed, then choose **Submit report for review**. Selecting a claim with an existing workflow can reopen its saved report rather than create another one.

### Reviewer Dashboard

Open the reports queue, select a report, inspect the officer's findings and enter mandatory comments. Approve, reject or request changes. Inspect the decision history and audit trail afterward. Use a disposable demo record for practice: final decisions cannot be repeated through the normal workflow.

## 3. Architecture

~~~text
Browser
  └─ Streamlit :8501 ── HTTP / JSON ── FastAPI :8000
                                         ├─ Claims API ── JSON records
                                         ├─ Chat graph ── Supervisor → specialists → Coordinator
                                         └─ Report graph ── Draft → officer → reviewer
                                              Shared services:
                                              Gemini, Chroma, SQLite, memory store
~~~

| Responsibility | Implementation |
|---|---|
| Dashboard rendering, HTTP requests and session state | [Streamlit client](src/frontend/app.py), [styles](src/frontend/dashboard.css), [theme](.streamlit/config.toml) |
| Startup, graph construction and dependency injection | [FastAPI app](src/backend/app.py), [dependencies](src/backend/deps.py) |
| API validation and agent outputs | [Request models](src/backend/schemas.py), [agent models](src/agents/schemas.py) |
| Orchestration, interrupts and shared state | [Helpdesk graph](src/workflows/helpdesk_graph.py), [report graph](src/workflows/report_graph.py), [state](src/workflows/state.py) |
| Data ingestion and search | [Indexer](src/ingestion/indexer.py), [retriever](src/retrieval/retriever.py) |
| Persistence and audit | [Database](src/database/database.py), [report store](src/memory/report_store.py) |

### How a chat answer is produced

1. The [chat router](src/backend/routers/chat.py) resolves the caller and thread, checks ownership, loads preferences and appends the user's message. It clears earlier turn-specific results while retaining conversation history.
2. The [supervisor](src/agents/supervisor.py) classifies intent and extracts identifiers. Explicit CLM-#### and POLICY-#### identifiers take precedence over guesses from history. Routing limits repeated specialist calls and caps supervisor steps at five.
3. The [claim specialist](src/agents/claim_specialist.py) checks access and uses [structured tools](src/tools/data_tools.py) to read claims and policies, apply coverage rules and calculate indicative repair costs from the rate card.
4. The [policy specialist](src/agents/policy_specialist.py) requests up to four matching chunks from Chroma with role-based metadata filters. The [answer generator](src/rag/answer_generator.py) uses retrieved evidence and document IDs. Historical cases are examples, not policy rules.
5. The [coordinator](src/agents/coordinator.py) combines findings, citations and recorded decisions into a response. The graph appends the assistant message to history. If generation fails, the coordinator can summarize available findings and report errors.
6. An officer review interrupt pauses execution. An authorized resume request continues the same thread. This is distinct from the report approval workflow below.

## 4. Report lifecycle

| Event | Report status | Next action |
|---|---|---|
| Draft generated | draft | Officer checks and edits version 1. |
| Officer submits | submitted_for_review | Reviewer evaluates the submitted version. |
| Reviewer requests changes | changes_requested | Officer revises and resubmits as the next version. |
| Reviewer approves | approved | Workflow ends; report coverage displays covered. |
| Reviewer rejects | rejected | Workflow ends; report coverage displays not_covered. |

The limit is **three report versions**. At version 3 the reviewer must approve or reject. A missing checkpoint, stale stage or duplicate final decision prevents normal resumption.

The [report API](src/backend/routers/reports.py) links report IDs to graph checkpoints. Final coverage is normalized for older saved reports as well as new decisions. This does not rewrite the original JSON claim, historical narrative or initial tool assessment. A fresh chat lookup can therefore describe the initial assessment rather than the final report. Check the report and audit trail for the recorded decision.

## 5. API reference

Base URL: http://127.0.0.1:8000. See [interactive OpenAPI documentation](http://127.0.0.1:8000/docs) for request bodies, validation and response models. Authenticated clients send `Authorization: Bearer <token>`.

| Method | Path | Purpose |
|---|---|---|
| GET | /health | Service and API-key configuration status |
| POST | /api/auth/register, /api/auth/login | Register a customer or obtain a token |
| GET | /api/auth/me | Inspect the authenticated identity |
| GET | /api/claims, /api/claims/{claim_id} | List or inspect permitted claims |
| POST | /api/chat | Full customer or staff conversation |
| GET | /api/chat/{thread_id}/history | Read conversation messages |
| POST | /api/chat/{thread_id}/resume | Resume an interrupted review as authorized staff |
| POST | /api/chat/public | General policy questions only |
| GET | /api/chat/public/{thread_id}/history | Read anonymous policy history |
| GET, PUT | /api/customers/{customer_id}/preferences | Read or update preferences |
| POST | /api/reports/draft, /api/reports/submit | Generate or submit a report |
| GET | /api/reports, /api/reports/{report_id} | List reports by optional status or fetch a version |
| GET | /api/reports/by-claim/{claim_id} | Resolve the report for a claim |
| POST | /api/reports/{report_id}/decision | Record reviewer decision and comments |
| GET | /api/audit | List audit entries, optionally filtered by report_id |

### Local chat example

This sends a live request and stores a conversation turn. It does not approve or modify a report.

~~~powershell
$apiBase = "http://127.0.0.1:8000"
$chatBody = @{ message = "clm-1008"; thread_id = "demo-claims-01" } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "$apiBase/api/chat" -ContentType "application/json" -Body $chatBody
Invoke-RestMethod -Uri "$apiBase/api/chat/demo-claims-01/history"
~~~

Inspect `message`, `citations`, `errors`, `interrupted` and `requires_human_review`. HTTP 200 alone does not prove that a record was retrieved.

## 6. Access and data boundaries

- **Public chat** deliberately refuses personal claim and policy requests. It uses an anonymous thread namespace. It is not the endpoint for the Customer Dashboard.
- **Local customer demo** uses the full chat route as a customer, not a reviewer. It can query unowned fictional records. The internal thread uses a demo prefix and can inherit previous public messages once. New replies stay in the demo thread.
- **Local staff demo** assigns roles by endpoint for loopback requests without an authorization header. Claims and report operations use the officer role; decisions and audit use the reviewer role. This enables a single-machine walkthrough, not separation of duties.
- **Signed requests** use token identity and route-specific role checks. Customer chat checks owner-tagged records. The claims listing API filters customer requests by explicit customer ID, so unowned samples can behave differently from demo chat.
- **Document access** defaults to shared material. The claim officer role additionally retrieves restricted historical material. See the [access-level map](src/config/settings.py).

**Deployment warning:** Streamlit calls FastAPI from the server, not directly from the browser. A remotely exposed Streamlit instance could therefore relay requests that appear local. Do not expose this demo to untrusted users. Before using real records, require authenticated staff identities, verify customer ownership at enrollment, enforce owner mappings for all records, and review external model data handling and retention.

## 7. Storage and recovery

| Location | Contents and lifetime |
|---|---|
| [Structured data](data/structured_data/) | Fictional claims, policies, coverage rules and repair rate card |
| [Document corpus](data/rag_documents/) and [metadata](data/metadata/) | Source PDFs, text mirrors and access labels |
| storage/chroma_db | Persistent similarity index, rebuildable from the source corpus |
| storage/claims.db | Users, thread ownership, report versions, workflow mappings, decisions and audit events |
| storage/checkpoints.db | Graph state, chat messages and paused workflows |
| Process memory | Customer preferences reset on backend restart; Streamlit session state is browser-session specific |

For a consistent backup, stop both services and preserve the storage directory as a unit, including any SQLite sidecar files. Restore the report database and checkpoints together. A report row alone cannot resume a paused graph. Do not delete a checkpoint database to clear a single conversation; use a different thread ID.

## 8. Verification and troubleshooting

Run from the project root with the virtual environment installed:

~~~powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pytest tests/test_backend_api.py tests/test_report_workflow.py -q
~~~

[API and UI tests](tests/test_backend_api.py) cover routing, permissions, history and dashboard interactions. [Workflow tests](tests/test_report_workflow.py) cover report persistence and decisions. [Agent tests](tests/test_agents.py) exercise tool behavior and retrieval filtering. Tests use isolated fixtures and offline substitutes for external services; repeat the dashboard walkthrough to verify live credentials and index readiness.

| Symptom | Check first |
|---|---|
| Cannot reach KnowledgeHub API | Open /health and verify the frontend terminal's API URL and port. |
| Repeated personal-details restriction | Verify both message and history calls use /api/chat, not /api/chat/public. Do not remove the public guard. |
| No matching policy documents | Check ingestion results, embedding credentials, collection contents and role filters. |
| Chat returns 503 | Check GOOGLE_API_KEY in the backend environment and restart the backend. |
| 401 or 403 | Check token validity, route, role, record ownership and thread namespace. |
| 404 or 422 | Check the requested resource, ID format and request schema in /docs. |
| 409 during review | Reload the current report and check its stage, final status and checkpoint before retrying. |
| Chat times out | Check backend logs and provider latency. Reload history before resending to avoid duplicate turns. |
| Saved report cannot be edited | Check whether it is finalized, awaiting review or lacks a resumable checkpoint. |
