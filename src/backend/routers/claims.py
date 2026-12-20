"""Claims dataset endpoints."""

import json

from fastapi import APIRouter, Depends, HTTPException, status

from src.backend.deps import get_backend_state, get_current_user
from src.backend.schemas import UserInfo
from src.config import settings
from src.memory.report_store import list_reports
from src.tools.guardrails import validate_claim_id

router = APIRouter(prefix="/api/claims", tags=["claims"])


def _load_claims() -> list[dict]:
    if not settings.CLAIMS_PATH.exists():
        return []
    try:
        return json.loads(settings.CLAIMS_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


def _apply_latest_report_statuses(claims: list[dict], db_path=None) -> list[dict]:
    """Reflect the latest persisted report decision in the claims view.

    The registered claims JSON is the source dataset and is intentionally not
    mutated by the review workflow.  Reviewer decisions are stored in
    ``claim_reports`` instead, so merge their latest status here for dashboard
    consumers.  Claims without a report retain their dataset status.
    """
    latest_by_claim = {}
    for report in list_reports(db_path=db_path):
        claim_id = report.get("claim_id")
        if claim_id:
            latest_by_claim[claim_id] = report.get("report_status")

    if not latest_by_claim:
        return claims

    return [
        {**claim, "claim_status": latest_by_claim.get(claim.get("claim_id"), claim.get("claim_status"))}
        for claim in claims
    ]


@router.get("")
def list_claims(
    current_user: UserInfo = Depends(get_current_user),
    backend: dict = Depends(get_backend_state),
):
    claims = _apply_latest_report_statuses(_load_claims(), db_path=backend["db_path"])
    if current_user.role == "customer" and current_user.customer_id:
        claims = [c for c in claims if c.get("customer_id") == current_user.customer_id]
    return {"claims": claims, "count": len(claims)}


@router.get("/{claim_id}")
def get_claim(
    claim_id: str,
    current_user: UserInfo = Depends(get_current_user),
    backend: dict = Depends(get_backend_state),
):
    check = validate_claim_id(claim_id)
    if not check["valid"]:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=check["message"])

    normalized = check["claim_id"]
    claims = _apply_latest_report_statuses(_load_claims(), db_path=backend["db_path"])
    claim = next((c for c in claims if c.get("claim_id") == normalized), None)
    if not claim:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Claim '{normalized}' not found.")

    if current_user.role == "customer" and current_user.customer_id and claim.get("customer_id") != current_user.customer_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="You can only view your own claims.")
    return claim
