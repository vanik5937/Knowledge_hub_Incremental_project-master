"""Integration tests for the KnowledgeHub FastAPI backend and Streamlit frontend."""

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest

from main import get_sqlite_checkpointer
from src.agents.schemas import ClaimReport, FinalResponse
from src.backend.app import create_app
from src.config import settings
from src.memory import create_memory_store, save_report
from src.workflows.report_graph import build_report_workflow
from src.workflows.helpdesk_graph import build_graph
from tests.conftest import MockGeminiLLM, default_mock_handler


class _FakeGraph:
    """Minimal in-memory graph stub for testing FastAPI chat & HITL endpoints."""

    def __init__(self):
        self._threads = {}

    def stream(self, payload, config=None, stream_mode="updates"):
        thread_id = config["configurable"]["thread_id"]
        if isinstance(payload, dict):
            msg = payload["user_message"]
            cid = payload.get("customer_id")
            if "review" in msg.lower():
                self._threads[thread_id] = {
                    "customer_id": cid,
                    "messages": [payload["messages"][0]],
                    "final_answer": None,
                    "errors": [],
                }
                yield {"__interrupt__": [SimpleNamespace(value={"claim_id": "CLM-1004", "summary": "Needs officer review"})]}
                return

            final = FinalResponse(
                subject="Claim Status",
                message=f"Processed: {msg}",
                citations=["POLICY-2025"],
                requires_human_review=False,
            )
            self._threads[thread_id] = {
                "customer_id": cid,
                "messages": [payload["messages"][0], AIMessage(content=final.message)],
                "final_answer": final,
                "errors": [],
            }
            yield {"coordinator": {"final_answer": final}}
        else:
            resume = payload.resume
            final = FinalResponse(
                subject="Review Complete",
                message=f"Officer decision: {resume['decision']} ({resume['reviewer_notes']})",
                citations=[],
                requires_human_review=False,
            )
            prev = self._threads.get(thread_id, {"messages": [], "customer_id": None})
            self._threads[thread_id] = {
                "customer_id": prev.get("customer_id"),
                "messages": list(prev["messages"]) + [AIMessage(content=final.message)],
                "final_answer": final,
                "errors": [],
            }
            yield {"human_review": resume}

    def get_state(self, config):
        thread_id = config["configurable"]["thread_id"]
        return SimpleNamespace(values=self._threads.get(thread_id, {}))


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTH_SECRET_KEY", "pytest-secret-key-for-hmac-signing-123456")
    cp_db = tmp_path / "checkpoints.db"
    cl_db = tmp_path / "claims.db"
    store = create_memory_store()
    mock_llm = MockGeminiLLM(default_mock_handler)
    with get_sqlite_checkpointer(db_path=cp_db) as checkpointer:
        rpt_graph = build_report_workflow(
            checkpointer=checkpointer,
            store=store,
            llm=mock_llm,
            db_path=cl_db,
        )
        app = create_app(
            checkpoints_db_path=cp_db,
            claims_db_path=cl_db,
            graph=_FakeGraph(),
            report_graph=rpt_graph,
            store=store,
        )
        with TestClient(app, client=("127.0.0.1", 50000)) as test_client:
            yield test_client


def _auth_header(client: TestClient, username: str, password: str) -> dict[str, str]:
    resp = client.post("/api/auth/login", json={"username": username, "password": password})
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


def test_demo_mode_starts_without_auth_secret(tmp_path, monkeypatch):
    monkeypatch.delenv("AUTH_SECRET_KEY", raising=False)
    app = create_app(
        checkpoints_db_path=tmp_path / "checkpoints.db",
        claims_db_path=tmp_path / "claims.db",
        graph=_FakeGraph(),
    )
    with TestClient(app, client=("127.0.0.1", 50000)) as test_client:
        assert test_client.get("/health").status_code == 200
        assert test_client.get("/api/claims").status_code == 200
        assert test_client.get("/api/auth/me").status_code == 401
        assert test_client.get("/api/claims", headers={"Authorization": "Basic invalid"}).status_code == 401
    with TestClient(app, client=("192.0.2.1", 50000)) as remote:
        for path in ("/api/claims", "/api/reports", "/api/chat/public-001/history"):
            assert remote.get(path).status_code == 401


def test_health_endpoint(client: TestClient):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_auth_register_login_and_me(client: TestClient):
    reg = client.post(
        "/api/auth/register",
        json={"username": "alice_c", "password": "Password123", "customer_id": "CUST-001"},
    )
    assert reg.status_code == 201
    assert reg.json()["role"] == "customer"

    dup = client.post(
        "/api/auth/register",
        json={"username": "alice_c", "password": "Password123", "customer_id": "CUST-001"},
    )
    assert dup.status_code == 409

    bad = client.post("/api/auth/login", json={"username": "alice_c", "password": "wrong"})
    assert bad.status_code == 401

    headers = _auth_header(client, "alice_c", "Password123")
    me = client.get("/api/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["username"] == "alice_c"
    assert me.json()["customer_id"] == "CUST-001"


def test_claims_endpoints_and_customer_isolation(client: TestClient):
    officer_headers = _auth_header(client, "officer1", "Officer@123")
    all_claims = client.get("/api/claims", headers=officer_headers)
    assert all_claims.status_code == 200
    data = all_claims.json()
    assert data["count"] > 0

    first_id = data["claims"][0]["claim_id"]
    single = client.get(f"/api/claims/{first_id}", headers=officer_headers)
    assert single.status_code == 200
    assert single.json()["claim_id"] == first_id

    missing = client.get("/api/claims/CLM-9999", headers=officer_headers)
    assert missing.status_code == 404

    invalid = client.get("/api/claims/BAD-ID", headers=officer_headers)
    assert invalid.status_code == 400

    # Customer scoped to CUST-999 cannot view CUST-001's claim
    client.post(
        "/api/auth/register",
        json={"username": "other_cust", "password": "Password123", "customer_id": "CUST-999"},
    )
    other_headers = _auth_header(client, "other_cust", "Password123")
    cust_list = client.get("/api/claims", headers=other_headers)
    assert cust_list.status_code == 200
    assert cust_list.json()["count"] == 0
    assert client.get(f"/api/claims/{first_id}", headers=other_headers).status_code == 403


def test_customer_preferences_and_isolation(client: TestClient):
    client.post(
        "/api/auth/register",
        json={"username": "cust_pref", "password": "Password123", "customer_id": "CUST-001"},
    )
    headers = _auth_header(client, "cust_pref", "Password123")

    put_ok = client.put(
        "/api/customers/CUST-001/preferences",
        json={"key": "preferred_contact", "value": "email"},
        headers=headers,
    )
    assert put_ok.status_code == 200

    get_ok = client.get("/api/customers/CUST-001/preferences", headers=headers)
    assert get_ok.status_code == 200
    assert get_ok.json()["preferences"]["preferred_contact"] == "email"

    # Cannot access another customer's preferences
    assert client.get("/api/customers/CUST-002/preferences", headers=headers).status_code == 403
    assert (
        client.put(
            "/api/customers/CUST-002/preferences",
            json={"key": "preferred_contact", "value": "sms"},
            headers=headers,
        ).status_code
        == 403
    )

    put_bad = client.put(
        "/api/customers/CUST-001/preferences",
        json={"key": "secret_key", "value": "bad"},
        headers=headers,
    )
    assert put_bad.status_code == 400


def test_chat_hitl_and_thread_isolation(client: TestClient, monkeypatch):
    monkeypatch.setattr("src.backend.routers.chat.settings.GOOGLE_API_KEY", "test-key")
    client.post(
        "/api/auth/register",
        json={"username": "cust_a", "password": "Password123", "customer_id": "CUST-001"},
    )
    client.post(
        "/api/auth/register",
        json={"username": "cust_b", "password": "Password123", "customer_id": "CUST-002"},
    )
    cust_a_headers = _auth_header(client, "cust_a", "Password123")
    cust_b_headers = _auth_header(client, "cust_b", "Password123")
    officer_headers = _auth_header(client, "officer1", "Officer@123")

    # Customer A cannot spoof customer_id
    spoof = client.post(
        "/api/chat",
        json={"message": "Hello", "thread_id": "t-spoof", "customer_id": "CUST-002"},
        headers=cust_a_headers,
    )
    assert spoof.status_code == 403

    chat = client.post(
        "/api/chat",
        json={"message": "What is my claim status?", "thread_id": "t-1"},
        headers=cust_a_headers,
    )
    assert chat.status_code == 200
    assert chat.json()["interrupted"] is False
    assert "Processed:" in chat.json()["message"]

    history = client.get("/api/chat/t-1/history", headers=cust_a_headers)
    assert history.status_code == 200
    assert len(history.json()["messages"]) == 2

    # Customer B cannot read or post to Customer A's thread
    assert client.get("/api/chat/t-1/history", headers=cust_b_headers).status_code == 403
    assert (
        client.post(
            "/api/chat",
            json={"message": "Hijack thread", "thread_id": "t-1"},
            headers=cust_b_headers,
        ).status_code
        == 403
    )

    # Trigger HITL interrupt
    hitl = client.post(
        "/api/chat",
        json={"message": "Please review CLM-1004", "thread_id": "t-2"},
        headers=cust_a_headers,
    )
    assert hitl.status_code == 200
    assert hitl.json()["interrupted"] is True

    # Customer cannot resume HITL review
    forbidden = client.post(
        "/api/chat/t-2/resume",
        json={"decision": "approved", "reviewer_notes": "Trying to self-approve"},
        headers=cust_a_headers,
    )
    assert forbidden.status_code == 403

    # Officer can resume HITL review
    resumed = client.post(
        "/api/chat/t-2/resume",
        json={"decision": "approved", "reviewer_notes": "Verified repair estimate"},
        headers=officer_headers,
    )
    assert resumed.status_code == 200
    assert "Officer decision: approved" in resumed.json()["message"]


def test_reports_workflow_request_changes_and_max_cycles(client: TestClient):
    client.post(
        "/api/auth/register",
        json={"username": "cust_rpt", "password": "Password123", "customer_id": "CUST-001"},
    )
    cust_headers = _auth_header(client, "cust_rpt", "Password123")
    officer_headers = _auth_header(client, "officer1", "Officer@123")
    reviewer_headers = _auth_header(client, "reviewer1", "Reviewer@123")

    # Customer blocked from generating drafts
    assert (
        client.post("/api/reports/draft", json={"claim_id": "CLM-1001", "use_rag": False}, headers=cust_headers).status_code
        == 403
    )

    # Officer generates draft (pauses at LangGraph officer_review interrupt)
    draft_resp = client.post("/api/reports/draft", json={"claim_id": "CLM-1001", "use_rag": False}, headers=officer_headers)
    assert draft_resp.status_code == 200
    draft = draft_resp.json()
    assert draft["claim_id"] == "CLM-1001"
    assert draft["workflow_status"] == "officer_review"
    thread_id = draft["thread_id"]

    # Calling draft again reuses the same LangGraph thread_id
    draft_again = client.post("/api/reports/draft", json={"claim_id": "CLM-1001", "use_rag": False}, headers=officer_headers)
    assert draft_again.status_code == 200
    assert draft_again.json()["thread_id"] == thread_id

    # Invalid report ID returns 404
    assert client.get("/api/reports/RPT-NONEXISTENT", headers=officer_headers).status_code == 404

    # Officer submits v1
    submit_v1 = client.post(
        "/api/reports/submit",
        json={**draft, "report_version": 1, "officer_recommendation": "Approve repair", "officer_notes": "v1 notes"},
        headers=officer_headers,
    )
    assert submit_v1.status_code == 200
    assert submit_v1.json()["report_status"] == "submitted_for_review"

    # Officer cannot record reviewer decision
    officer_decide = client.post(
        f"/api/reports/{draft['report_id']}/decision",
        json={"report_version": 1, "claim_id": "CLM-1001", "decision": "approved", "comments": "Self approve"},
        headers=officer_headers,
    )
    assert officer_decide.status_code == 403

    # Reviewer requests changes on v1
    req_v1 = client.post(
        f"/api/reports/{draft['report_id']}/decision",
        json={"report_version": 1, "claim_id": "CLM-1001", "decision": "request_changes", "comments": "Need garage invoice"},
        headers=reviewer_headers,
    )
    assert req_v1.status_code == 200
    assert req_v1.json()["report"]["report_status"] == "changes_requested"

    # Resubmitting with wrong version (1 instead of 2) is rejected
    bad_ver = client.post(
        "/api/reports/submit",
        json={**draft, "report_version": 1, "officer_notes": "wrong version"},
        headers=officer_headers,
    )
    assert bad_ver.status_code == 400

    # Officer submits v2 -> Reviewer requests changes -> Officer submits v3
    assert (
        client.post(
            "/api/reports/submit",
            json={**draft, "report_version": 2, "officer_notes": "v2 notes"},
            headers=officer_headers,
        ).status_code
        == 200
    )
    assert (
        client.post(
            f"/api/reports/{draft['report_id']}/decision",
            json={"report_version": 2, "claim_id": "CLM-1001", "decision": "request_changes", "comments": "Add photos"},
            headers=reviewer_headers,
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/reports/submit",
            json={**draft, "report_version": 3, "officer_notes": "v3 notes"},
            headers=officer_headers,
        ).status_code
        == 200
    )

    # At MAX_REVIEW_CYCLES (3), request_changes is blocked
    max_cycle = client.post(
        f"/api/reports/{draft['report_id']}/decision",
        json={"report_version": 3, "claim_id": "CLM-1001", "decision": "request_changes", "comments": "One more"},
        headers=reviewer_headers,
    )
    assert max_cycle.status_code == 400

    # Reviewer approves v3
    rev_approve = client.post(
        f"/api/reports/{draft['report_id']}/decision",
        json={"report_version": 3, "claim_id": "CLM-1001", "decision": "approved", "comments": "All verified"},
        headers=reviewer_headers,
    )
    assert rev_approve.status_code == 200
    assert rev_approve.json()["report"]["report_status"] == "approved"

    # Duplicate decision blocked with 409
    dup_decide = client.post(
        f"/api/reports/{draft['report_id']}/decision",
        json={"report_version": 3, "claim_id": "CLM-1001", "decision": "rejected", "comments": "Changed mind"},
        headers=reviewer_headers,
    )
    assert dup_decide.status_code == 409

    # Audit trail recorded
    audit = client.get(f"/api/audit?report_id={draft['report_id']}", headers=reviewer_headers)
    assert audit.status_code == 200
    assert audit.json()["count"] >= 5


def test_report_workflow_rejection_and_legacy_missing_checkpoint(client: TestClient, tmp_path):
    officer_headers = _auth_header(client, "officer1", "Officer@123")
    reviewer_headers = _auth_header(client, "reviewer1", "Reviewer@123")

    # Rejection flow reaches END
    draft = client.post("/api/reports/draft", json={"claim_id": "CLM-1005", "use_rag": False}, headers=officer_headers).json()
    sub = client.post(
        "/api/reports/submit",
        json={**draft, "report_version": 1, "officer_notes": "Checking expired policy"},
        headers=officer_headers,
    )
    assert sub.status_code == 200
    assert sub.json()["workflow_status"] == "reviewer_review"

    rej = client.post(
        f"/api/reports/{draft['report_id']}/decision",
        json={"report_version": 1, "claim_id": "CLM-1005", "decision": "rejected", "comments": "Policy expired."},
        headers=reviewer_headers,
    )
    assert rej.status_code == 200
    assert rej.json()["report"]["report_status"] == "rejected"
    assert rej.json()["workflow_status"] == "rejected"

    # Legacy report without LangGraph checkpoint is preserved in list, but cannot be resumed
    cl_db = tmp_path / "claims.db"
    save_report(
        ClaimReport(
            report_id="RPT-CLM-1009",
            report_version=1,
            claim_id="CLM-1009",
            incident_summary="Legacy report",
            coverage_status="needs_review",
            report_status="submitted_for_review",
        ),
        actor="legacy_officer",
        db_path=cl_db,
    )
    listed = client.get("/api/reports", headers=reviewer_headers).json()["reports"]
    legacy = next(r for r in listed if r["report_id"] == "RPT-CLM-1009")
    assert legacy["has_checkpoint"] is False

    res = client.post(
        "/api/reports/RPT-CLM-1009/decision",
        json={"report_version": 1, "claim_id": "CLM-1009", "decision": "approved", "comments": "Try legacy"},
        headers=reviewer_headers,
    )
    assert res.status_code == 409


def test_report_workflow_survives_backend_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTH_SECRET_KEY", "pytest-restart-secret-123456")
    cp_db = tmp_path / "checkpoints.db"
    cl_db = tmp_path / "claims.db"
    mock_llm = MockGeminiLLM(default_mock_handler)

    # Boot 1: Officer generates draft & submits
    store1 = create_memory_store()
    with get_sqlite_checkpointer(db_path=cp_db) as cp1:
        g1 = build_report_workflow(checkpointer=cp1, store=store1, llm=mock_llm, db_path=cl_db)
        app1 = create_app(checkpoints_db_path=cp_db, claims_db_path=cl_db, graph=_FakeGraph(), report_graph=g1, store=store1)
        with TestClient(app1) as c1:
            off_h = _auth_header(c1, "officer1", "Officer@123")
            draft = c1.post("/api/reports/draft", json={"claim_id": "CLM-1004", "use_rag": False}, headers=off_h).json()
            sub = c1.post("/api/reports/submit", json={**draft, "report_version": 1, "officer_notes": "Before restart"}, headers=off_h)
            assert sub.status_code == 200

    # Boot 2 (simulated FastAPI restart): Reviewer loads report & approves
    store2 = create_memory_store()
    with get_sqlite_checkpointer(db_path=cp_db) as cp2:
        g2 = build_report_workflow(checkpointer=cp2, store=store2, llm=mock_llm, db_path=cl_db)
        app2 = create_app(checkpoints_db_path=cp_db, claims_db_path=cl_db, graph=_FakeGraph(), report_graph=g2, store=store2)
        with TestClient(app2) as c2:
            rev_h = _auth_header(c2, "reviewer1", "Reviewer@123")
            listed = c2.get("/api/reports", headers=rev_h).json()["reports"]
            rpt = next(r for r in listed if r["report_id"] == "RPT-CLM-1004")
            assert rpt["has_checkpoint"] is True
            assert rpt["workflow_status"] == "reviewer_review"

            dec = c2.post(
                "/api/reports/RPT-CLM-1004/decision",
                json={"report_version": 1, "claim_id": "CLM-1004", "decision": "approved", "comments": "Approved after restart"},
                headers=rev_h,
            )
            assert dec.status_code == 200
            assert dec.json()["report"]["report_status"] == "approved"


def test_frontend_has_no_direct_backend_imports():
    """Verify src/frontend/app.py does not import LangGraph, SQLite, or backend business modules."""
    app_path = Path(__file__).resolve().parents[1] / "src" / "frontend" / "app.py"
    tree = ast.parse(app_path.read_text(encoding="utf-8"))
    forbidden_prefixes = ("main", "src.agents", "src.database", "src.memory", "src.retrieval", "src.workflows", "langchain", "langgraph", "sqlite3")
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.append(node.module)
    for mod in imported:
        assert not mod.startswith(forbidden_prefixes), f"Forbidden direct backend import in frontend: {mod}"


FRONTEND_APP = str(Path(__file__).resolve().parents[1] / "src" / "frontend" / "app.py")


def test_streamlit_apptest_backend_unavailable(monkeypatch):
    def _raise_conn(*args, **kwargs):
        raise requests.exceptions.ConnectionError("Connection refused")

    monkeypatch.setattr(requests, "request", _raise_conn)
    at = AppTest.from_file(FRONTEND_APP).run()
    assert any("Cannot reach KnowledgeHub API" in err.value for err in at.error)


def test_streamlit_apptest_end_to_end(client: TestClient, monkeypatch):
    """End-to-end Streamlit AppTest -> FastAPI TestClient across Customer, Officer, and Reviewer."""
    monkeypatch.setattr("src.backend.routers.chat.settings.GOOGLE_API_KEY", "test-key")

    def _bridge_request(method, url, json=None, params=None, headers=None, timeout=None):
        path = "/" + url.split("://", 1)[1].split("/", 1)[1] if "://" in url else url
        return client.request(method=method, url=path, json=json, params=params, headers=headers)

    monkeypatch.setattr(requests, "request", _bridge_request)

    # 1. Customer Dashboard opens directly without login for general policy questions
    at = AppTest.from_file(FRONTEND_APP).run()
    assert at.chat_input[0] is not None
    at.chat_input[0].set_value("What does comprehensive cover?").run()
    assert any("Processed: What does comprehensive cover?" in m.markdown[0].value for m in at.chat_message if m.markdown)

    # Customer dashboard uses the full chat route with the same thread.
    for query in ("motor insurance clm-1008", "clm-1008"):
        at.chat_input[0].set_value(query).run()
        assert any(f"Processed: {query}" in m.markdown[0].value for m in at.chat_message if m.markdown)
        assert at.text_input[0].value == "public-001"

    # 2. Claim Officer Dashboard opens directly -> draft generation & report submission
    at_off = AppTest.from_file(FRONTEND_APP).run()
    at_off.radio[0].set_value("Claim Officer Dashboard").run()

    gen_btn = next(b for b in at_off.button if b.label == "Generate AI draft")
    gen_btn.click().run()
    sub_btn = next(b for b in at_off.button if b.label == "Submit report for review")
    sub_btn.click().run()
    assert any("Submitted" in s.value for s in at_off.success)

    # 3. Reviewer Dashboard opens directly -> approval
    at_rev = AppTest.from_file(FRONTEND_APP).run()
    at_rev.radio[0].set_value("Reviewer Dashboard").run()

    rev_comment = next(t for t in at_rev.text_area if t.label == "Mandatory reviewer comments")
    rev_comment.set_value("Approved via AppTest")
    approve_btn = next(b for b in at_rev.button if b.label == "Approve")
    approve_btn.click().run()
    assert any("Recorded 'approved'" in s.value for s in at_rev.success)


def test_customer_dashboard_graph_and_permissions(client, monkeypatch, mock_llm, tmp_path):
    monkeypatch.setattr(settings, "GOOGLE_API_KEY", "test-key")
    app = client.app
    graph = build_graph(checkpointer=app.state.checkpointer, store=app.state.store, llm=mock_llm)
    app.state.graph = graph
    thread = "demo-test"
    config = {"configurable": {"thread_id": "demo-chat-" + thread}}
    graph.update_state({"configurable": {"thread_id": "anon-" + thread}},
                       {"messages": [AIMessage(content="Previous conversation")]})
    history = f"/api/chat/{thread}/history"
    assert client.get(history).json()["messages"][0]["content"] == "Previous conversation"
    for query in ("motor insurance clm-1008", "clm-1008", "policy-5001"):
        response = client.post("/api/chat", json={"thread_id": thread, "message": query})
        assert response.status_code == 200
        assert response.json()["thread_id"] == thread
        state = graph.get_state(config).values
        assert state["user_role"] == "customer"
        if "clm" in query:
            assert state["claim_record"]["claim_id"] == "CLM-1008"
            assert state["account_summary"].policy_number == "POLICY-5008"
        else:
            assert not state["claim_record"]
            assert state["account_summary"].policy_number == "POLICY-5001"
    assert len(client.get(history).json()["messages"]) == 7
    assert len(client.get(f"/api/chat/public/{thread}/history").json()["messages"]) == 1
    assert client.get("/api/chat/other/history").json()["messages"] == []
    assert client.post("/api/chat", json={"message": "hello", "customer_id": "CUST-002"}).status_code == 403

    claims = json.loads(settings.CLAIMS_PATH.read_text(encoding="utf-8"))
    for claim in claims:
        claim["customer_id"] = "CUST-002"
    path = tmp_path / "owned.json"
    path.write_text(json.dumps(claims), encoding="utf-8")
    monkeypatch.setattr(settings, "CLAIMS_PATH", path)
    query = {"thread_id": "private", "message": "clm-1008"}
    assert client.post("/api/chat", json=query).status_code == 403
    client.post("/api/auth/register", json={"username": "owner", "password": "Password123", "customer_id": "CUST-002"})
    headers = _auth_header(client, "owner", "Password123")
    assert client.post("/api/chat", json=query, headers=headers).status_code == 200
    assert client.get("/api/reports", headers=headers).status_code == 403
    assert len(client.get("/api/chat/private/history", headers=headers).json()["messages"]) == 2
    assert not any(m["role"] == "assistant" for m in client.get("/api/chat/private/history").json()["messages"])
    client.post("/api/auth/register", json={"username": "other", "password": "Password123", "customer_id": "CUST-003"})
    other = _auth_header(client, "other", "Password123")
    assert client.post("/api/chat", json={**query, "thread_id": "different"}, headers=other).status_code == 403


def test_public_policy_chat_no_login_and_claim_guard(client: TestClient, monkeypatch):
    monkeypatch.setattr("src.backend.routers.chat.settings.GOOGLE_API_KEY", "test-key")

    ok = client.post(
        "/api/chat/public",
        json={"message": "What does comprehensive motor insurance cover?", "thread_id": "pub-1"},
    )
    assert ok.status_code == 200
    assert "Processed:" in ok.json()["message"]

    hist = client.get("/api/chat/public/pub-1/history")
    assert hist.status_code == 200
    assert len(hist.json()["messages"]) == 2

    blocked_id = client.post(
        "/api/chat/public",
        json={"message": "Check claim CLM-1004", "thread_id": "pub-1"},
    )
    assert blocked_id.status_code == 200
    assert "Personal Claim Details Unavailable" in blocked_id.json()["subject"]

    blocked_phrase = client.post(
        "/api/chat/public",
        json={"message": "What is my claim status?", "thread_id": "pub-1"},
    )
    assert blocked_phrase.status_code == 200
    assert "Personal Claim Details Unavailable" in blocked_phrase.json()["subject"]
