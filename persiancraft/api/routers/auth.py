"""Session login/logout routes (Argon2id + HttpOnly SameSite=Strict cookie + CSRF)."""

from __future__ import annotations

import hmac

from fastapi import APIRouter, Depends, HTTPException, Response, status
from pydantic import BaseModel

from persiancraft.api.deps import SESSION_COOKIE_NAME, get_container
from persiancraft.core.container import StudioContainer
from persiancraft.core.security import generate_csrf_token, sign_session_token, verify_password

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


class LoginRequest(BaseModel):
    username: str
    password: str


@router.post("/login")
def login(
    body: LoginRequest,
    response: Response,
    container: StudioContainer = Depends(get_container),
) -> dict:
    expected_user = container.settings.admin_username
    expected_hash = container.settings.admin_password_hash
    if not expected_hash:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Admin password hash is not configured",
        )
    user_ok = hmac.compare_digest(body.username, expected_user)
    pass_ok = verify_password(expected_hash, body.password)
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
def logout(response: Response) -> dict:
    response.delete_cookie(key=SESSION_COOKIE_NAME)
    return {"authenticated": False}
