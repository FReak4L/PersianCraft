"""Session login/logout/session-recovery routes (Argon2id + HttpOnly SameSite=Strict + CSRF)."""

from __future__ import annotations

import asyncio
import hmac
import math
import threading
import time
from collections import deque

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

# Per-IP sliding-window failed-login rate limiter (10 fails / 300s -> 429 + Retry-After).
_LOGIN_FAIL_LIMIT = 10
_LOGIN_FAIL_WINDOW_SECONDS = 300.0
_LOGIN_FAIL_MAX_BUCKETS = 4096
_LOGIN_FAIL_LOCK = threading.Lock()
_LOGIN_FAILURES: dict[tuple[int, str], deque[float]] = {}


def _login_rate_key(container: ContainerDep, request: Request) -> tuple[int, str]:
    client_ip = request.client.host if request.client and request.client.host else "unknown"
    return (id(container.db), client_ip)


def _check_login_rate_limit(key: tuple[int, str]) -> int | None:
    now = time.monotonic()
    cutoff = now - _LOGIN_FAIL_WINDOW_SECONDS
    with _LOGIN_FAIL_LOCK:
        bucket = _LOGIN_FAILURES.get(key)
        if not bucket:
            return None
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if not bucket:
            del _LOGIN_FAILURES[key]
            return None
        if len(bucket) >= _LOGIN_FAIL_LIMIT:
            return max(1, math.ceil(bucket[0] + _LOGIN_FAIL_WINDOW_SECONDS - now))
        return None


def _record_login_failure(key: tuple[int, str]) -> None:
    now = time.monotonic()
    cutoff = now - _LOGIN_FAIL_WINDOW_SECONDS
    with _LOGIN_FAIL_LOCK:
        bucket = _LOGIN_FAILURES.get(key)
        if bucket is None:
            if len(_LOGIN_FAILURES) >= _LOGIN_FAIL_MAX_BUCKETS:
                oldest_key = next(iter(_LOGIN_FAILURES))
                del _LOGIN_FAILURES[oldest_key]
            bucket = deque()
            _LOGIN_FAILURES[key] = bucket
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        bucket.append(now)


def _clear_login_failures(key: tuple[int, str]) -> None:
    with _LOGIN_FAIL_LOCK:
        _LOGIN_FAILURES.pop(key, None)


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
async def login(
    request: Request,
    body: LoginRequest,
    response: Response,
    container: ContainerDep,
) -> dict:
    sec_fetch_site = (request.headers.get("sec-fetch-site") or "").strip().lower()
    if sec_fetch_site == "cross-site":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Cross-site login requests are forbidden",
        )

    rate_key = _login_rate_key(container, request)
    retry_after = _check_login_rate_limit(rate_key)
    if retry_after is not None:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Too many failed login attempts; retry later",
            headers={"Retry-After": str(retry_after)},
        )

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
    state_lock = threading.Lock()
    state = {"started": False, "aborted": False}

    def _verify_credentials() -> tuple[bool, bool]:
        with state_lock:
            if state["aborted"]:
                return (False, False)
            state["started"] = True
        try:
            return (
                hmac.compare_digest(body.username, expected_user),
                verify_password(expected_hash, body.password),
            )
        finally:
            _ARGON2_SEMAPHORE.release()

    try:
        user_ok, pass_ok = await asyncio.to_thread(_verify_credentials)
    except BaseException:
        should_release = False
        with state_lock:
            if not state["started"]:
                state["aborted"] = True
                should_release = True
        if should_release:
            _ARGON2_SEMAPHORE.release()
        raise

    if not (user_ok and pass_ok):
        _record_login_failure(rate_key)
        await asyncio.to_thread(
            container.db.append_audit_log,
            body.username,
            "login_failed",
            target=rate_key[1],
        )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
        )
    _clear_login_failures(rate_key)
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
    await asyncio.to_thread(container.db.append_audit_log, body.username, "login")
    return {"authenticated": True, "username": body.username, "csrf_token": csrf_token}


@router.post("/logout")
async def logout(
    request: Request,
    response: Response,
    container: ContainerDep,
    operator: OperatorDep,
) -> dict:
    cookie_token = request.cookies.get(SESSION_COOKIE_NAME)
    if cookie_token:
        await asyncio.to_thread(
            revoke_session_token,
            cookie_token,
            secret=container.settings.get_session_secret(),
        )
    response.delete_cookie(
        key=SESSION_COOKIE_NAME,
        httponly=True,
        samesite="strict",
        secure=container.settings.env == "production",
    )
    await asyncio.to_thread(container.db.append_audit_log, operator, "logout")
    return {"authenticated": False}
