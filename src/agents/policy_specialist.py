"""Policy Specialist: role-filtered retrieval and grounded policy analysis."""

from src.rag.answer_generator import generate_policy_answer
from src.retrieval import retrieve_documents


def run_policy_specialist(state, llm=None):
    """Retrieve policy/SOP documents via ChromaDB and synthesize grounded analysis."""
    completed = list(state.get("completed_agents", []))
    findings = dict(state.get("findings", {}))
    errors = list(state.get("errors", []))

    query = state.get("user_message", "")
    rag_resp = retrieve_documents(query=query, k=4, user_role=state.get("user_role", "customer"))
    if rag_resp.get("status") != "ok":
        errors.append(rag_resp.get("message", "RAG retrieval failed."))

    hits = rag_resp.get("results", [])
    citations = rag_resp.get("citations", [])
    analysis, err = generate_policy_answer(query, hits, citations, policy_number=state.get("policy_number"), llm=llm)
    if err:
        errors.append(err)

    findings["policy"] = analysis.model_dump()
    if "policy" not in completed:
        completed.append("policy")
    return {"retrieved_documents": hits, "policy_analysis": analysis, "findings": findings, "completed_agents": completed, "errors": errors}
