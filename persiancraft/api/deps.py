"""FastAPI dependency helpers for container access and session/CSRF auth."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Header, HTTPException, Request, status

from persiancraft.core.container import StudioContainer
from persiancraft.core.security import (
    is_token_revoked,
    verify_csrf_token,
    verify_session_token,
)

SESSION_COOKIE_NAME = "persiancraft_session"


def get_container(request: Request) -> StudioContainer:
    container: StudioContainer | None = getattr(request.app.state, "container", None)
    if container is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Studio container not initialized",
        )
    return container


ContainerDep = Annotated[StudioContainer, Depends(get_container)]
CsrfHeader = Annotated[str | None, Header(alias="X-CSRF-Token")]


def require_operator(
    request: Request,
    container: ContainerDep,
    x_csrf_token: CsrfHeader = None,
) -> str:
    """Enforce session cookie + CSRF token on mutating routes unless auth is disabled in tests."""
    if container.settings.auth_disabled_in_tests and container.settings.env == "test":
        return "test_operator"

    token = request.cookies.get(SESSION_COOKIE_NAME)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )
    if is_token_revoked(token):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Session has been revoked",
        )
    secret = container.settings.get_session_secret()
    username = verify_session_token(token, secret)
    if not username:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired session",
        )
    if request.method in {"POST", "PUT", "PATCH", "DELETE"} and (
        not x_csrf_token or not verify_csrf_token(x_csrf_token, token, secret)
    ):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or missing CSRF token",
        )
    return username


OperatorDep = Annotated[str, Depends(require_operator)]
