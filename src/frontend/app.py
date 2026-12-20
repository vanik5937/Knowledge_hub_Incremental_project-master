"""AutoClaim AI — Streamlit UI (FastAPI client)."""

import os
from base64 import b64encode
from pathlib import Path
from urllib.parse import quote

import requests
import streamlit as st
import pandas as pd

API_BASE_URL = os.getenv("KNOWLEDGEHUB_API_URL", "http://127.0.0.1:8000").rstrip("/")
REQUEST_TIMEOUT = (5, 60)

STATUS_COLORS = {
    "draft": "gray",
    "submitted_for_review": "blue",
    "under_review": "orange",
    "changes_requested": "orange",
    "approved": "green",
    "rejected": "red",
}


def api_request(method, path, *, json_body=None, params=None, token=None):
    """Send an HTTP request to the FastAPI backend and return a normalized result dict."""
    url = f"{API_BASE_URL}{path}"
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        resp = requests.request(
            method=method.upper(),
            url=url,
            json=json_body,
            params=params,
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
    except requests.exceptions.ConnectionError:
        return {
            "ok": False,
            "status_code": None,
            "error": f"Cannot reach KnowledgeHub API at {API_BASE_URL}. Make sure the FastAPI server is running.",
        }
    except requests.exceptions.Timeout:
        return {
            "ok": False,
            "status_code": None,
            "error": "The backend request timed out. Please try again.",
        }
    except requests.exceptions.RequestException:
        return {
            "ok": False,
            "status_code": None,
            "error": "Network error while contacting the KnowledgeHub backend.",
        }

    data = None
    try:
        data = resp.json()
    except ValueError:
        data = None

    if 200 <= resp.status_code < 300:
        return {"ok": True, "status_code": resp.status_code, "data": data}

    detail = None
    if isinstance(data, dict):
        detail = data.get("detail") or data.get("message")
    if isinstance(detail, list):
        detail = "; ".join(str(item.get("msg", item)) if isinstance(item, dict) else str(item) for item in detail)
    error_msg = str(detail or f"Request failed with status {resp.status_code}.")

    if resp.status_code == 401 and token:
        st.session_state.pop("auth_token", None)
        st.session_state.pop("auth_user", None)

    return {"ok": False, "status_code": resp.status_code, "error": error_msg}


def show_status(status):
    st.badge(status.replace("_", " ").title(), color=STATUS_COLORS.get(status, "gray"))


REPORT_STATUS_CELL_STYLES = {
    "approved": {
        "color": "#86efac",
        "background-color": "rgba(34, 197, 94, 0.16)",
        "border": "1px solid rgba(74, 222, 128, 0.32)",
    },
    "rejected": {
        "color": "#fca5a5",
        "background-color": "rgba(239, 68, 68, 0.16)",
        "border": "1px solid rgba(248, 113, 113, 0.32)",
    },
    "under_review": {
        "color": "#93c5fd",
        "background-color": "rgba(59, 130, 246, 0.16)",
        "border": "1px solid rgba(96, 165, 250, 0.32)",
    },
    "submitted_for_review": {
        "color": "#93c5fd",
        "background-color": "rgba(59, 130, 246, 0.16)",
        "border": "1px solid rgba(96, 165, 250, 0.32)",
    },
    "changes_requested": {
        "color": "#fcd34d",
        "background-color": "rgba(245, 158, 11, 0.16)",
        "border": "1px solid rgba(251, 191, 36, 0.32)",
    },
    "registered": {
        "color": "#cbd5e1",
        "background-color": "rgba(148, 163, 184, 0.16)",
        "border": "1px solid rgba(148, 163, 184, 0.3)",
    },
}


def style_report_status_cell(status):
    """Return compact pill styling for a report status table cell."""
    style = REPORT_STATUS_CELL_STYLES.get(str(status), REPORT_STATUS_CELL_STYLES["registered"])
    style = {
        **style,
        "border-radius": "999px",
        "font-size": "0.78rem",
        "font-weight": "600",
        "padding": "0.22rem 0.62rem",
        "text-align": "center",
        "white-space": "nowrap",
    }
    return "; ".join(f"{property_name}: {value}" for property_name, value in style.items())


def check_backend_health():
    res = api_request("GET", "/health")
    if not res["ok"]:
        st.error(res["error"], icon=":material/cloud_off:")
        return None
    return res["data"] or {}


def render_customer_tab():
    with st.container(border=True, key="kh-assistant"):
        st.markdown("##### General Policy & Insurance Assistant")
        st.caption("Ask general motor insurance, coverage, deductible, or SOP questions directly.")
        thread_id = (
            st.text_input("Conversation thread ID", value="public-001", key="public_thread_id").strip() or "public-001"
        )

    with st.container(border=True, key="kh-conversation"):
        st.markdown("##### Claims & policy conversation")
        token = st.session_state.get("auth_token")
        hist_res = api_request("GET", f"/api/chat/{quote(thread_id, safe='')}/history", token=token)

        if not hist_res["ok"]:
            st.error(hist_res["error"])
            messages = []
        else:
            messages = (hist_res["data"] or {}).get("messages", [])

        if not messages:
            st.caption("Ask a general policy question (for example, `What documents are required to file a motor insurance claim?`).")
        for msg in messages:
            role = "user" if msg.get("role") == "user" else "assistant"
            with st.chat_message(role):
                st.write(msg.get("content", ""))

        meta = st.session_state.get("last_turn_meta")
        if meta and meta.get("thread_id") == thread_id:
            if meta.get("interrupted"):
                st.warning("Your claim has been routed for Claim Officer & Reviewer assessment.", icon=":material/gavel:")
            if meta.get("citations"):
                st.caption(f"Policy & SOP citations: {', '.join(meta['citations'])}")
            if meta.get("errors"):
                st.warning(f"Notices: {'; '.join(meta['errors'])}")

    prompt = st.chat_input("Ask a general motor insurance or policy question...")
    if prompt:
        with st.chat_message("user"):
            st.write(prompt)
        with st.spinner("Checking policy wording and records..."):
            chat_res = api_request(
                "POST",
                "/api/chat",
                json_body={"message": prompt, "thread_id": thread_id},
                token=token,
            )
        if not chat_res["ok"]:
            st.error(chat_res["error"])
            return
        payload = chat_res["data"] or {}
        st.session_state["last_turn_meta"] = {
            "thread_id": thread_id,
            "interrupted": payload.get("interrupted", False),
            "citations": payload.get("citations", []),
            "errors": payload.get("errors", []),
        }
        st.rerun()


def render_officer_tab(token=None):
    claims_res = api_request("GET", "/api/claims", token=token)
    if not claims_res["ok"]:
        st.error(claims_res["error"])
        return

    claims = (claims_res["data"] or {}).get("claims", [])
    if not claims:
        st.warning("No claim records found.")
        return

    with st.expander("Registered claims dataset", expanded=True):
        st.dataframe(claims, hide_index=True, width="stretch")

    with st.container(border=True):
        st.markdown("##### Claim investigation & draft report")
        claim_ids = [c["claim_id"] for c in claims if "claim_id" in c]
        col1, col2 = st.columns([3, 1], vertical_alignment="bottom")
        selected_id = col1.selectbox("Select claim ID", claim_ids)
        if col2.button("Generate AI draft", key="gen_draft_btn", type="primary", width="stretch") and selected_id:
            with st.spinner("Running LangGraph report workflow..."):
                draft_res = api_request(
                    "POST",
                    "/api/reports/draft",
                    json_body={"claim_id": selected_id, "use_rag": True},
                    token=token,
                )
            if draft_res["ok"]:
                st.session_state["draft_report"] = draft_res["data"]
            else:
                st.error(draft_res["error"])

        draft = st.session_state.get("draft_report")
        if not draft or draft.get("claim_id") != selected_id:
            existing_res = api_request("GET", f"/api/reports/by-claim/{selected_id}", token=token)
            if existing_res["ok"] and existing_res["data"]:
                draft = existing_res["data"]
                st.session_state["draft_report"] = draft
        else:
            persisted_res = api_request("GET", f"/api/reports/by-claim/{selected_id}", token=token)
            if persisted_res["ok"] and persisted_res["data"]:
                draft = persisted_res["data"]
                st.session_state["draft_report"] = draft

        if draft and draft.get("claim_id") == selected_id:
            st.divider()
            status = draft.get("report_status", "draft")
            status_col, stage_col = st.columns([1, 4], vertical_alignment="center")
            with status_col:
                st.badge(status.replace("_", " ").title(), color=STATUS_COLORS.get(status, "gray"))
            if draft.get("workflow_status"):
                stage_col.caption(f"Workflow stage: `{draft['workflow_status']}`")
            m1, m2, m3, m4 = st.columns(4)
            detail_fields = (
                (m1, "Version", f"v{draft.get('report_version', 1)}"),
                (m2, "Coverage", draft.get("coverage_status", "unknown")),
                (m3, "Estimate (INR)", f"{draft.get('estimated_repair_inr', 0):,.2f}"),
                (m4, "Policy", draft.get("policy_number") or "N/A"),
            )
            for column, label, value in detail_fields:
                with column:
                    st.html(
                        f'<div class="claim-detail-label">{label}</div>'
                        f'<div class="claim-detail-value">{value}</div>'
                    )

            with st.expander("Supporting evidence & policy citations"):
                st.write("**Evidence present:**", ", ".join(draft.get("evidence_present") or []) or "None")
                st.write("**Evidence missing:**", ", ".join(draft.get("evidence_missing") or []) or "None")
                st.write("**Policy citations:**", ", ".join(draft.get("policy_citations") or []) or "None")

            summary = st.text_area("Incident & assessment summary", value=draft.get("incident_summary", ""), height=100)
            rec = st.text_input("Officer recommendation", value=draft.get("officer_recommendation", ""))
            notes = st.text_area("Claim Officer notes", value=draft.get("officer_notes", ""), height=80)

            finalized = draft.get("report_status") in {"approved", "rejected"}
            can_submit = draft.get("workflow_status") == "officer_review" and not finalized
            if finalized:
                st.caption("This report is finalized and cannot be resubmitted.")
            elif draft.get("workflow_status") == "reviewer_review":
                st.caption("Submitted and currently awaiting Reviewer decision.")

            if st.button("Submit report for review", disabled=not can_submit, type="primary", width="stretch"):
                ver = (
                    draft.get("report_version", 1) + 1
                    if draft.get("report_status") == "changes_requested"
                    else draft.get("report_version", 1)
                )
                submit_payload = {
                    **draft,
                    "report_version": ver,
                    "incident_summary": summary,
                    "officer_recommendation": rec,
                    "officer_notes": notes,
                    "report_status": "submitted_for_review",
                    "is_demo": False,
                }
                sub_res = api_request("POST", "/api/reports/submit", json_body=submit_payload, token=token)
                if sub_res["ok"]:
                    submitted = (sub_res["data"] or {}).get("report", submit_payload)
                    submitted["workflow_status"] = (sub_res["data"] or {}).get("workflow_status", "reviewer_review")
                    submitted["thread_id"] = (sub_res["data"] or {}).get("thread_id", draft.get("thread_id"))
                    st.session_state["draft_report"] = submitted
                    st.success(f"Submitted {submitted['report_id']} v{submitted['report_version']} to Reviewer queue.")
                else:
                    st.error(sub_res["error"])


def render_reviewer_tab(token=None):
    reports_res = api_request("GET", "/api/reports", token=token)
    if not reports_res["ok"]:
        st.error(reports_res["error"])
        return

    reports = (reports_res["data"] or {}).get("reports", [])
    notice = st.session_state.pop("reviewer_notice", None)
    if notice:
        st.success(notice)
    with st.container(border=True):
        st.markdown("##### Submitted reports queue")
        if not reports:
            st.info("No reports have been submitted for review yet.", icon=":material/inbox:")
        else:
            report_rows = [
                {
                    "Report ID": r["report_id"],
                    "Version": f"v{r.get('report_version', 1)}",
                    "Claim ID": r["claim_id"],
                    "Coverage": r["coverage_status"],
                    "Estimate (INR)": r["estimated_repair_inr"],
                    "Status": r.get("report_status", "unknown"),
                }
                for r in reports
            ]
            report_table = pd.DataFrame(report_rows)
            styled_report_table = report_table.style.map(style_report_status_cell, subset=["Status"])
            st.dataframe(styled_report_table, hide_index=True, width="stretch")
            selected_id = st.selectbox("Select report to review", [r["report_id"] for r in reports])
            rpt = next((r for r in reports if r["report_id"] == selected_id), None)
            if rpt:
                st.divider()
                c1, c2 = st.columns([3, 1])
                c1.markdown(
                    f"**{rpt['report_id']}** (v{rpt.get('report_version', 1)}) — Claim `{rpt['claim_id']}` | Policy `{rpt.get('policy_number')}`"
                )
                with c2:
                    show_status(rpt.get("report_status", "draft"))
                st.write(f"**Incident summary:** {rpt.get('incident_summary')}")
                st.write(f"**Officer recommendation:** {rpt.get('officer_recommendation') or 'None'}")
                st.write(f"**Officer notes:** {rpt.get('officer_notes') or 'None'}")

                with st.expander("Evidence & policy citations", expanded=True):
                    st.write("**Evidence present:**", ", ".join(rpt.get("evidence_present") or []) or "None")
                    st.write("**Evidence missing:**", ", ".join(rpt.get("evidence_missing") or []) or "None")
                    st.write("**Policy citations:**", ", ".join(rpt.get("policy_citations") or []) or "None")

                comments = st.text_area("Mandatory reviewer comments", key="rev_comments")
                finalized = rpt.get("report_status") in {"approved", "rejected"}
                awaiting = rpt.get("report_status") == "submitted_for_review"
                has_cp = rpt.get("has_checkpoint", True)
                disabled = finalized or not awaiting or not has_cp
                if finalized:
                    st.caption("This report version is finalized; duplicate decisions are blocked.")
                elif not has_cp:
                    st.caption("Legacy report without an active LangGraph checkpoint; read-only history.")
                elif not awaiting:
                    st.caption("Awaiting Claim Officer resubmission before another decision can be recorded.")

                cols = st.columns(3)
                for col, (label, val, btype) in zip(
                    cols,
                    [
                        ("Approve", "approved", "primary"),
                        ("Reject", "rejected", "secondary"),
                        ("Request changes", "request_changes", "secondary"),
                    ],
                ):
                    if col.button(label, disabled=disabled, type=btype, width="stretch", key=f"rev_{val}"):
                        if not comments.strip():
                            st.error("Reviewer comments are mandatory.")
                        else:
                            dec_res = api_request(
                                "POST",
                                f"/api/reports/{rpt['report_id']}/decision",
                                json_body={
                                    "report_version": rpt.get("report_version", 1),
                                    "claim_id": rpt["claim_id"],
                                    "decision": val,
                                    "comments": comments.strip(),
                                    "is_demo": False,
                                },
                                token=token,
                            )
                            if dec_res["ok"]:
                                st.session_state["reviewer_notice"] = (
                                    f"Recorded '{val}' on {rpt['report_id']} v{rpt.get('report_version', 1)}."
                                )
                                st.rerun()
                            else:
                                st.error(dec_res["error"])

    with st.expander("Decision history & audit trail"):
        audit_res = api_request("GET", "/api/audit", token=token)
        if not audit_res["ok"]:
            st.error(audit_res["error"])
        else:
            audit = (audit_res["data"] or {}).get("audit", [])
            if audit:
                audit_display = [
                    {column: value for column, value in entry.items() if column != "is_demo"}
                    for entry in audit
                ]
                st.dataframe(audit_display, hide_index=True, width="stretch")
            else:
                st.caption("No audit trail entries recorded yet.")


def main():
    st.set_page_config(
        page_title="AutoClaim AI – Automated motor claim processing",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    font_path = Path(__file__).parent / "fonts/inter/files/inter-latin-wght-normal.woff2"
    st.html(
        """
        <style>
            .stApp {
                background-color: #0B1120;
                color: #E5E7EB;
            }
            [data-testid="stCaptionContainer"],
            [data-testid="stCaptionContainer"] p {
                color: #AAB4C3;
                opacity: 1;
            }
            [data-testid="stWidgetLabel"] p,
            [data-testid="stMarkdownContainer"] p,
            [data-testid="stMarkdownContainer"] li {
                color: inherit;
            }
            @font-face {
                font-family: "KnowledgeHub Inter";
                src: url("data:font/woff2;base64,__INTER__") format("woff2");
                font-weight: 100 900;
                font-display: swap;
            }
            .kh-header {
                font-family: "KnowledgeHub Inter", "Segoe UI", sans-serif;
                margin-bottom: 1rem;
                padding: 1.15rem clamp(1rem, 2vw, 1.75rem);
                background: rgba(28, 45, 72, 0.35);
                backdrop-filter: blur(14px);
                border: 1px solid rgba(148, 182, 229, 0.14);
                border-radius: 14px;
                box-shadow: inset 0 1px 0 rgba(96, 165, 250, 0.32);
            }
            .kh-header h1 {
                margin: 0;
                padding: 0;
                width: fit-content;
                font-family: inherit;
                font-size: clamp(1.65rem, 1.25rem + 1.3vw, 2.4rem);
                font-weight: 760;
                line-height: 1.2;
                letter-spacing: -0.04em;
                color: #93c5fd;
            }
            @supports (background-clip: text) {
                .kh-header h1 {
                    background: linear-gradient(105deg, #80adff, #75e2f3);
                    background-clip: text;
                    color: transparent;
                }
            }
            .kh-header p {
                margin: 0.35rem 0 0;
                font-family: inherit;
                font-size: 0.875rem;
                font-weight: 400;
                line-height: 1.5;
                letter-spacing: 0.01em;
                text-wrap: balance;
                color: #a9b9cf;
            }
            .claim-detail-label {
                color: #aab4c3;
                font-size: 0.78rem;
                font-weight: 500;
                letter-spacing: 0.01em;
                line-height: 1.35;
                margin-bottom: 0.28rem;
            }
            .claim-detail-value {
                color: #e5e7eb;
                font-size: clamp(1rem, 0.9rem + 0.35vw, 1.28rem);
                font-weight: 600;
                line-height: 1.25;
                overflow-wrap: anywhere;
            }
        </style>
        <div class="kh-header"><h1>AutoClaim AI</h1><p>Automated motor claim processing</p></div>
        """.replace("__INTER__", b64encode(font_path.read_bytes()).decode("ascii"))
    )

    st.html(Path(__file__).with_name("dashboard.css"))
    health = check_backend_health()
    if health is not None and not health.get("google_api_key_configured", True):
        st.warning("GOOGLE_API_KEY is not set in `.env`. Live assistant queries are disabled.")

    nav_options = ["Customer Dashboard", "Claim Officer Dashboard", "Reviewer Dashboard"]

    selected = st.radio(
        "Navigation",
        nav_options,
        index=0,
        horizontal=True,
        label_visibility="collapsed",
        key="nav_section",
    )

    if selected == "Customer Dashboard":
        render_customer_tab()
    elif selected == "Claim Officer Dashboard":
        render_officer_tab()
    elif selected == "Reviewer Dashboard":
        render_reviewer_tab()


if __name__ == "__main__":
    main()
