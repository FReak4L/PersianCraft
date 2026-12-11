"""Session login/logout/session-recovery routes (Argon2id + HttpOnly SameSite=Strict + CSRF)."""

from __future__ import annotations

import hmac
import threading

from fastapi import APIRouter, HTTPException, Request, Response, status
from pydantic import BaseModel

from persiancraft.api.deps import SESSION_COOKIE_NAME, ContainerDep, OperatorDep
from persiancraft.core.security import (
    generate_csrf_token,
    revoke_session_token,
    sign_session_token,
    verify_password,
)

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])

# Cap concurrent Argon2id verifications to prevent RAM-exhaustion DoS on 4-6 GiB VPS hosts.
_ARGON2_SEMAPHORE = threading.BoundedSemaphore(3)


class LoginRequest(BaseModel):
    username: str
    password: str


@router.get("/session")
def get_session(
    request: Request,
    container: ContainerDep,
    operator: OperatorDep,
) -> dict:
    """Restore CSRF token on page reload using the HttpOnly session cookie (GET: no CSRF needed)."""
    token = request.cookies.get(SESSION_COOKIE_NAME)
    secret = container.settings.get_session_secret()
    csrf_token = generate_csrf_token(token, secret) if token else ""
    return {"authenticated": True, "username": operator, "csrf_token": csrf_token}


@router.post("/login")
def login(
    body: LoginRequest,
    response: Response,
    container: ContainerDep,
) -> dict:
    expected_user = container.settings.admin_username
    expected_hash = container.settings.get_admin_password_hash()
    if not expected_hash:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Admin password hash is not configured",
        )
    if not _ARGON2_SEMAPHORE.acquire(blocking=False):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many concurrent login attempts; retry shortly",
        )
    try:
        user_ok = hmac.compare_digest(body.username, expected_user)
        pass_ok = verify_password(expected_hash, body.password)
    finally:
        _ARGON2_SEMAPHORE.release()

    if not (user_ok and pass_ok):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
        )
    secret = container.settings.get_session_secret()
    session_token = sign_session_token(body.username, secret)
    csrf_token = generate_csrf_token(session_token, secret)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=session_token,
        httponly=True,
        samesite="strict",
        secure=container.settings.env == "production",
        max_age=86400,
    )
    container.db.append_audit_log(body.username, "login")
    return {"authenticated": True, "username": body.username, "csrf_token": csrf_token}


@router.post("/logout")
def logout(
    request: Request,
    response: Response,
    container: ContainerDep,
    operator: OperatorDep,
) -> dict:
    cookie_token = request.cookies.get(SESSION_COOKIE_NAME)
    if cookie_token:
        revoke_session_token(cookie_token)
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        httponly=True,
        samesite="strict",
        secure=container.settings.env == "production",
    )
    container.db.append_audit_log(operator, "logout")
    return {"authenticated": False}
