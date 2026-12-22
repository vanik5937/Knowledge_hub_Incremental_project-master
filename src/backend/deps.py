"""Authentication, authorization, and application state dependencies."""

import base64
import hashlib
import hmac
import json
import os
import time

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from src.backend.schemas import UserInfo

_TOKEN_TTL_SECONDS = 60 * 60 * 12  # 12 hours
_bearer_scheme = HTTPBearer(auto_error=False)


def validate_auth_secret() -> bytes:
    """Require a configured AUTH_SECRET_KEY before signing or verifying tokens."""
    secret = os.getenv("AUTH_SECRET_KEY", "").strip()
    if not secret:
        raise RuntimeError("AUTH_SECRET_KEY must be configured in .env or environment before starting the backend.")
    return secret.encode("utf-8")


def _get_secret() -> bytes:
    return validate_auth_secret()


def _b64_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def create_access_token(user: dict, ttl_seconds: int = _TOKEN_TTL_SECONDS) -> str:
    """Create an HMAC-SHA256 signed bearer token containing user identity and role."""
    payload = {
        "username": user["username"],
        "role": user["role"],
        "customer_id": user.get("customer_id"),
        "exp": int(time.time()) + ttl_seconds,
    }
    payload_b64 = _b64_encode(json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8"))
    sig = hmac.new(_get_secret(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64_encode(sig)}"


def verify_access_token(token: str) -> UserInfo:
    """Validate token signature and expiration, returning UserInfo."""
    if "." not in token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token format.")
    payload_b64, sig_b64 = token.split(".", 1)
    expected_sig = _b64_encode(hmac.new(_get_secret(), payload_b64.encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(sig_b64, expected_sig):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid token signature.")

    try:
        payload = json.loads(_b64_decode(payload_b64).decode("utf-8"))
    except Exception as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Malformed token payload.") from exc

    if int(payload.get("exp", 0)) < int(time.time()):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Token has expired.")

    return UserInfo(
        username=payload["username"],
        role=payload["role"],
        customer_id=payload.get("customer_id"),
    )


def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> UserInfo:
    if credentials:
        user = verify_access_token(credentials.credentials)
        if user.role != "customer":
            raise HTTPException(status_code=401, detail="Staff login is no longer supported.")
        if user.customer_id in {"DEMO", "ANON"}:
            raise HTTPException(status_code=403, detail="Reserved customer identity.")
        return user
    # Only the local, no-login dashboards use demo identities. Never downgrade
    # malformed authorization headers to a demo session.
    if request.client and request.client.host in {"127.0.0.1", "::1"} and "authorization" not in request.headers:
        route = request.scope["route"].path
        if route in {"/api/chat", "/api/chat/{thread_id}/history"}:
            return UserInfo(username="demo_customer", role="customer", customer_id="DEMO")
    raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Authentication required.")


def get_staff_context(request: Request) -> UserInfo:
    """Supply the existing dashboard actor without login or token validation."""
    route = request.scope["route"].path
    role = "reviewer" if route.endswith("/decision") or route == "/api/audit" else "claim_officer"
    return UserInfo(username=f"demo_{role}", role=role)


def get_claims_user(request: Request) -> UserInfo:
    """Keep authenticated customer filtering on the shared claims endpoints."""
    if "authorization" in request.headers:
        scheme, _, token = request.headers["authorization"].partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise HTTPException(status_code=401, detail="Authentication required.")
        return get_current_user(request, HTTPAuthorizationCredentials(scheme=scheme, credentials=token))
    return get_staff_context(request)


def get_backend_state(request: Request) -> dict:
    """Return initialized graphs, store, and db_path from FastAPI app.state."""
    return {
        "graph": request.app.state.graph,
        "report_graph": request.app.state.report_graph,
        "store": request.app.state.store,
        "checkpointer": request.app.state.checkpointer,
        "db_path": getattr(request.app.state, "db_path", None),
    }
