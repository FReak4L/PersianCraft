"""Coded HTTP errors: keep the legacy string `detail` and add a machine-readable `error` object."""

from __future__ import annotations

from typing import Any

from fastapi import HTTPException, Request
from fastapi.responses import JSONResponse

from persiancraft.core.agent_hints import hint_for
from persiancraft.core.security import redact_secrets, redact_value


class CodedHTTPException(HTTPException):
    """HTTPException carrying {code, message, details{hint}} for API-driving agents."""

    def __init__(
        self,
        status_code: int,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        safe_message = redact_secrets(message)
        super().__init__(status_code=status_code, detail=safe_message, headers=headers)
        merged = dict(details or {})
        hint = hint_for(code, merged)
        if hint is not None and "hint" not in merged:
            merged["hint"] = hint
        self.error: dict[str, Any] = redact_value(
            {"code": code, "message": safe_message, "details": merged}
        )


async def coded_http_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, CodedHTTPException)
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail, "error": exc.error},
        headers=exc.headers,
    )
