"""Security primitives: secret redaction, Argon2id auth, HMAC sessions/CSRF, SSRF, and uploads."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import functools
import hashlib
import hmac
import html
import ipaddress
import json
import logging
import math
import re
import secrets
import socket
import threading
import time
import traceback
import unicodedata
import uuid
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote, quote_plus, urlparse, urlunparse

import httpx
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from defusedxml import DefusedXmlException
from defusedxml import ElementTree as DefusedET
from pydantic import SecretStr


class SecurityViolationError(Exception):
    """Raised when an input, URL, or uploaded payload violates security invariants."""


_PASSWORD_HASHER = PasswordHasher()

_RUNTIME_SECRETS_LOCK = threading.Lock()
_RUNTIME_SECRETS: set[str] = set()
_RUNTIME_SECRETS_SORTED: tuple[str, ...] = ()
_RUNTIME_SECRET_VARIANTS: set[str] = set()
_RUNTIME_SECRET_VARIANTS_SORTED: tuple[str, ...] = ()

_DNS_EXECUTOR_LOCK = threading.Lock()
_DNS_EXECUTOR: ThreadPoolExecutor | None = None
_DNS_EXECUTOR_MAX_WORKERS = 8

@dataclass
class _InflightDnsEntry:
    future: Future[tuple[str, ...]]
    exec_future: Future[Any] | None = None
    sync_waiters: int = 0
    async_waiters: set[tuple[asyncio.AbstractEventLoop, asyncio.Future[tuple[str, ...]]]] = field(
        default_factory=set
    )


_DNS_CACHE_TTL_SECONDS = 30.0
_DNS_CACHE_MAX_ENTRIES = 512
_DNS_CACHE_LOCK = threading.RLock()
_DNS_CACHE: dict[tuple[str, int], tuple[float, tuple[str, ...]]] = {}
_DNS_INFLIGHT: dict[tuple[str, int], _InflightDnsEntry] = {}

_REVOKED_TOKENS_LOCK = threading.Lock()
_REVOKED_TOKENS: dict[str, float] = {}
_MAX_REVOKED_TOKENS = 10_000
_MAX_REVOCATION_TTL_SECONDS = 86_400.0
_REVOCATION_STORE: Any = None

_REDACTED = "[REDACTED]"

# Patterns for credentials and auth headers
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # xi-api-key header/kv/json forms
    (
        re.compile(
            r"""(?i)(["']?xi-api-key["']?\s*[:=]\s*["']?)([^\s"',;}\]]+)""",
        ),
        rf"\1{_REDACTED}",
    ),
    # x-goog-api-key and x-api-key header/kv/json forms
    (
        re.compile(
            r"""(?i)(["']?x-(?:goog-)?api-key["']?\s*[:=]\s*["']?)([^\s"',;}\]]+)""",
        ),
        rf"\1{_REDACTED}",
    ),
    # Video-gen (jenca, fal, wavespeed, higgsfield, runpod/runpod_comfy) & generic API key forms
    (
        re.compile(
            r"""(?i)(["']?(?:x-(?:jenca|fal|wavespeed|higgsfield|runpod(?:[_-]comfy)?)[_-](?:api[_-])?key|(?:jenca|fal|wavespeed|higgsfield|runpod(?:[_-]comfy)?)[_-](?:api[_-])?key|api[_-]key)["']?\s*[:=]\s*["']?)([^\s"',;}\]]+)""",
        ),
        rf"\1{_REDACTED}",
    ),
    # Authorization header/kv/json forms (including Bearer/Basic/Token/Key/ApiKey/Digest schemes)
    (
        re.compile(
            r"""(?i)(["']?authorization["']?\s*[:=]\s*["']?(?:bearer|basic|token|key|apikey|digest)\s+)([^\s"',;}\]]+)""",
        ),
        rf"\1{_REDACTED}",
    ),
    (
        re.compile(
            r"""(?i)(["']?authorization["']?\s*[:=]\s*["']?)([^\s"',;}\]]+)""",
        ),
        rf"\1{_REDACTED}",
    ),
    # Standalone Bearer tokens
    (
        re.compile(r"(?i)\b(bearer\s+)([A-Za-z0-9._~+/=-]+)"),
        rf"\1{_REDACTED}",
    ),
    # Standalone Key / ApiKey tokens (e.g. Fal.ai "Key id:secret")
    (
        re.compile(r"(?i)(?<![A-Za-z0-9_])((?:key|apikey)\s+)([A-Za-z0-9_\-:.+/=]{8,})"),
        rf"\1{_REDACTED}",
    ),
    # URL embedded userinfo credentials (scheme://user[:pass]@host)
    (
        re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s:@]+(?::[^/\s@]*)?)@"),
        rf"\1{_REDACTED}@",
    ),
    # Session cookie value
    (
        re.compile(r"""(?i)(persiancraft_session=)([^;\s"']+)"""),
        rf"\1{_REDACTED}",
    ),
    # Sensitive URL query parameters (API keys, presigned signatures, tokens)
    (
        re.compile(
            r"""(?i)([?&](?:key|api_key|apikey|token|access_token|sig|signature|x-amz-signature|x-amz-credential|x-amz-security-token|x-goog-signature|x-goog-credential|x-goog-security-token|auth|secret|jenca_api_key|jenca_key|fal_key|fal_api_key|wavespeed_api_key|wavespeed_key|higgsfield_api_key|higgsfield_key|runpod_api_key|runpod_comfy_api_key|runpod_key|jwt|sas)=)([^&\s"']+)""",
        ),
        rf"\1{_REDACTED}",
    ),
    # Google / Gemini API keys
    (
        re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
        _REDACTED,
    ),
    # ElevenLabs / OpenAI-style key prefixes
    (
        re.compile(r"\bsk_[A-Za-z0-9_-]+"),
        _REDACTED,
    ),
    (
        re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
        _REDACTED,
    ),
    (
        re.compile(r"\bel_[A-Za-z0-9_-]+"),
        _REDACTED,
    ),
)

# HTML script/style closing tags & bounded fixed-point stripping cap
_SCRIPT_CLOSE_RE = re.compile(r"(?i)</script\s*>")
_STYLE_CLOSE_RE = re.compile(r"(?i)</style\s*>")
_MAX_HTML_STRIP_PASSES = 10

# BiDi override / isolate spoofing characters (explicitly NOT including Persian ZWNJ U+200C)
_BIDI_OVERRIDE_CODEPOINTS: frozenset[int] = frozenset(
    list(range(0x202A, 0x202F)) + list(range(0x2066, 0x206A))
)

# Unicode UTS #55 line-break spoofing characters (NEL, Line Separator, Paragraph Separator)
LINE_BREAK_SPOOF_CODEPOINTS: frozenset[int] = frozenset({0x0085, 0x2028, 0x2029})

# Dangerous SVG constructs (XXE/DTD/XSS/SMIL/SSRF)
_SVG_DTD_ENTITY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("XML DOCTYPE declaration", re.compile(r"(?i)<!\s*doctype\b")),
    ("XML entity declaration", re.compile(r"(?i)<!\s*entity\b")),
    ("XML stylesheet processing instruction", re.compile(r"(?i)<\?\s*xml-stylesheet\b")),
)

_SVG_FORBIDDEN_TAGS: frozenset[str] = frozenset(
    {
        "script",
        "foreignobject",
        "iframe",
        "object",
        "embed",
        "style",
        "animate",
        "animatetransform",
        "animatemotion",
        "animatecolor",
        "set",
        "use",
    }
)

_SVG_FORBIDDEN_SCHEMES: tuple[str, ...] = (
    "javascript:",
    "vbscript:",
    "data:",
    "http:",
    "https:",
    "//",
    "file:",
)

_SVG_FORBIDDEN_STYLE_RE = re.compile(
    r"url\s*\(|expression\s*\(|@import|javascript\s*:|\\|/\*",
    re.IGNORECASE,
)


_PCT_HEX_RE = re.compile(r"%[0-9A-F]{2}")


def _expand_runtime_secret_variants(cleaned: str) -> set[str]:
    """Generate raw, percent-encoded, Base64, and colon-split variants of a secret."""
    variants: set[str] = set()

    def _add_token_forms(tok: str) -> None:
        if len(tok) < 4:
            return
        variants.add(tok)
        quoted = quote(tok, safe="")
        quoted_plus = quote_plus(tok)
        for enc in (quoted, quoted_plus):
            if len(enc) >= 4:
                variants.add(enc)
                pct_lower = _PCT_HEX_RE.sub(lambda m: m.group(0).lower(), enc)
                variants.add(pct_lower)
                if len(enc) >= 8:
                    variants.add(enc.lower())
        b64 = base64.b64encode(tok.encode("utf-8")).decode("ascii")
        b64_unpadded = b64.rstrip("=")
        if len(b64) >= 4:
            variants.add(b64)
        if len(b64_unpadded) >= 4:
            variants.add(b64_unpadded)

    _add_token_forms(cleaned)
    if ":" in cleaned:
        for part in cleaned.split(":"):
            stripped_part = part.strip()
            if len(stripped_part) >= 8:
                _add_token_forms(stripped_part)
    return variants


def register_runtime_secret(secret_value: str) -> None:
    """Register a runtime secret value (and encoded variants) so `redact_secrets` strips it."""
    global _RUNTIME_SECRETS_SORTED, _RUNTIME_SECRET_VARIANTS_SORTED
    cleaned = secret_value.strip()
    if len(cleaned) >= 4:
        variants = _expand_runtime_secret_variants(cleaned)
        with _RUNTIME_SECRETS_LOCK:
            if cleaned not in _RUNTIME_SECRETS:
                _RUNTIME_SECRETS.add(cleaned)
                _RUNTIME_SECRETS_SORTED = tuple(
                    sorted(_RUNTIME_SECRETS, key=len, reverse=True)
                )
            before_var = len(_RUNTIME_SECRET_VARIANTS)
            _RUNTIME_SECRET_VARIANTS.update(variants)
            if len(_RUNTIME_SECRET_VARIANTS) != before_var:
                _RUNTIME_SECRET_VARIANTS_SORTED = tuple(
                    sorted(_RUNTIME_SECRET_VARIANTS, key=len, reverse=True)
                )


def clear_runtime_secrets() -> None:
    """Clear registered runtime secrets (primarily for test isolation)."""
    global _RUNTIME_SECRETS_SORTED, _RUNTIME_SECRET_VARIANTS_SORTED
    with _RUNTIME_SECRETS_LOCK:
        _RUNTIME_SECRETS.clear()
        _RUNTIME_SECRETS_SORTED = ()
        _RUNTIME_SECRET_VARIANTS.clear()
        _RUNTIME_SECRET_VARIANTS_SORTED = ()


def redact_secrets(text: str) -> str:
    """Strip API keys, auth headers, bearer tokens, and registered runtime secrets."""
    if not text:
        return text

    result = text
    runtime_values = _RUNTIME_SECRET_VARIANTS_SORTED or _RUNTIME_SECRETS_SORTED

    for secret_val in runtime_values:
        if secret_val in result:
            result = result.replace(secret_val, _REDACTED)

    for pattern, replacement in _SECRET_PATTERNS:
        result = pattern.sub(replacement, result)

    return result


_SENSITIVE_DICT_KEY_RE = re.compile(
    r"(?i)^(?:xi-api-key|x-(?:goog-)?api-key|"
    r"(?:(?:persiancraft|x)[_-])?(?:jenca|fal|wavespeed|higgsfield|runpod(?:[_-]comfy)?)[_-](?:api[_-])?key|"
    r"authorization|api[_-]?key|.*secret.*|.*password.*|.*passwd.*|"
    r"(?:access|refresh|session|auth|bearer|csrf)[_-]?token|token|cookie|set-cookie)$"
)

_STANDARD_LOG_RECORD_ATTRS: frozenset[str] = frozenset(
    logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()
) | {"message", "asctime"}


def sanitize_exception_message(exc: BaseException) -> str:
    """Walk exception chain (__cause__/__context__/ExceptionGroup) with cycle guard & redact."""
    seen: set[int] = set()
    parts: list[str] = []
    queue: list[BaseException] = [exc]
    while queue:
        cur = queue.pop(0)
        obj_id = id(cur)
        if obj_id in seen:
            continue
        seen.add(obj_id)
        msg = redact_secrets(str(cur))
        parts.append(f"{type(cur).__name__}: {msg}" if msg else type(cur).__name__)
        if isinstance(cur, BaseExceptionGroup):
            for sub_exc in cur.exceptions:
                if isinstance(sub_exc, BaseException) and id(sub_exc) not in seen:
                    queue.append(sub_exc)
        cause = getattr(cur, "__cause__", None)
        context = getattr(cur, "__context__", None)
        if isinstance(cause, BaseException) and id(cause) not in seen:
            queue.append(cause)
        if isinstance(context, BaseException) and id(context) not in seen:
            queue.append(context)
    return redact_secrets(" | ".join(parts))


def _is_non_empty_sensitive_value(val: Any) -> bool:
    if isinstance(val, SecretStr):
        return bool(val.get_secret_value())
    if val is None or isinstance(val, bool):
        return False
    if isinstance(val, (str, bytes, bytearray, list, tuple, dict, set, frozenset)):
        return len(val) > 0
    return True


def _redact_kv(key: Any, val: Any) -> Any:
    """Redact a key/value pair, masking any non-empty value under sensitive keys."""
    if isinstance(key, str) and _SENSITIVE_DICT_KEY_RE.match(key.strip()):
        if isinstance(val, SecretStr):
            return _REDACTED
        if _is_non_empty_sensitive_value(val):
            return _REDACTED
    return redact_value(val)


def redact_value(value: Any) -> Any:
    """Recursively redact secrets while preserving primitive scalars and scrubbing rich objects."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, SecretStr):
        return _REDACTED
    if isinstance(value, (bytes, bytearray)):
        return redact_secrets(bytes(value).decode("utf-8", errors="replace"))
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, BaseException):
        return sanitize_exception_message(value)
    if isinstance(value, httpx.Headers):
        sanitized_pairs = [
            (
                redact_secrets(k),
                _REDACTED
                if (_SENSITIVE_DICT_KEY_RE.match(k.strip()) and bool(v))
                else redact_secrets(v),
            )
            for k, v in value.multi_items()
        ]
        formatted_pairs = ", ".join(f"({k!r}, {v!r})" for k, v in sanitized_pairs)
        return redact_secrets(f"Headers([{formatted_pairs}])")
    if isinstance(value, httpx.Request):
        redacted_url = redact_secrets(str(value.url))
        redacted_headers = redact_value(value.headers)
        return redact_secrets(
            f"Request({value.method!r}, {redacted_url!r}, headers={redacted_headers})"
        )
    if isinstance(value, (httpx.URL, Path)):
        return redact_secrets(str(value))
    if isinstance(value, dict):
        return {
            (redact_secrets(k) if isinstance(k, str) else k): _redact_kv(k, v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_value(item) for item in value)
    if isinstance(value, set):
        return {redact_value(item) for item in value}
    if isinstance(value, frozenset):
        return frozenset(redact_value(item) for item in value)
    return value


class SecretRedactingFilter(logging.Filter):
    """Logging filter that scrubs secrets from log messages, args, and exception tracebacks."""

    def filter(self, record: logging.LogRecord) -> bool:
        if (
            record.name == "uvicorn.access"
            and isinstance(record.args, tuple)
            and len(record.args) == 5
        ):
            record.msg = redact_secrets(str(record.msg))
            record.args = redact_value(record.args)
        else:
            try:
                rendered = record.getMessage()
            except Exception:
                rendered = str(record.msg)
            record.msg = redact_secrets(rendered)
            record.args = None
        if record.exc_info:
            if (
                isinstance(record.exc_info, tuple)
                and len(record.exc_info) == 3
                and record.exc_info[0] is not None
            ):
                record.exc_text = "".join(traceback.format_exception(*record.exc_info))
            record.exc_info = None
        if record.exc_text:
            record.exc_text = redact_secrets(record.exc_text)
        if record.stack_info:
            record.stack_info = redact_secrets(record.stack_info)
        for key in tuple(record.__dict__):
            if key not in _STANDARD_LOG_RECORD_ATTRS:
                record.__dict__[key] = _redact_kv(key, record.__dict__[key])
        return True


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    if not isinstance(password, str) or not password:
        raise ValueError("Password must be a non-empty string")
    return _PASSWORD_HASHER.hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    """Verify a plaintext password against an Argon2id hash."""
    if not password_hash or not password:
        return False
    try:
        return bool(_PASSWORD_HASHER.verify(password_hash, password))
    except (VerifyMismatchError, InvalidHashError, VerificationError):
        return False


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def sign_session_token(username: str, secret: str, ttl_seconds: int = 86400) -> str:
    """Create an HMAC-SHA256 signed session token with expiration timestamp."""
    if not username:
        raise ValueError("username must be non-empty")
    if not secret:
        raise ValueError("secret must be non-empty")
    payload = {
        "u": username,
        "exp": time.time() + ttl_seconds,
        "n": secrets.token_hex(8),
    }
    payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_b64 = _b64url_encode(payload_bytes)
    sig = hmac.new(
        secret.encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).digest()
    sig_b64 = _b64url_encode(sig)
    return f"{payload_b64}.{sig_b64}"


def _extract_token_nonce_and_exp(token: str) -> tuple[str, float] | None:
    if not token or "." not in token:
        return None
    parts = token.split(".")
    if len(parts) != 2:
        return None
    try:
        payload = json.loads(_b64url_decode(parts[0]).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    nonce = payload.get("n")
    exp = payload.get("exp")
    if (
        not isinstance(nonce, str)
        or not nonce
        or isinstance(exp, bool)
        or not isinstance(exp, (int, float))
        or not math.isfinite(float(exp))
    ):
        return None
    return nonce, float(exp)


def _prune_revoked_tokens_locked(now: float) -> None:
    expired = [nonce for nonce, exp in _REVOKED_TOKENS.items() if exp <= now]
    for nonce in expired:
        del _REVOKED_TOKENS[nonce]


def set_revocation_store(store: Any | None) -> None:
    """Register (or clear) a persistent revocation store (e.g. SQLite Database)."""
    global _REVOCATION_STORE
    with _REVOKED_TOKENS_LOCK:
        _REVOCATION_STORE = store


def clear_revocation_store_if_matches(store: Any) -> None:
    """Clear the persistent revocation store iff it currently references `store`."""
    global _REVOCATION_STORE
    with _REVOKED_TOKENS_LOCK:
        if _REVOCATION_STORE is store:
            _REVOCATION_STORE = None


def _verify_token_hmac(token: str, secret: str) -> bool:
    if not token or not secret or "." not in token:
        return False
    parts = token.split(".")
    if len(parts) != 2:
        return False
    payload_b64, sig_b64 = parts
    expected_sig = _b64url_encode(
        hmac.new(
            secret.encode("utf-8"),
            payload_b64.encode("ascii"),
            hashlib.sha256,
        ).digest()
    )
    return hmac.compare_digest(expected_sig, sig_b64)


def revoke_session_token(token: str, *, secret: str | None = None) -> None:
    """Revoke a session token server-side by storing its nonce and expiry until expiration.

    When `secret` is provided and HMAC verification succeeds, retains the full token `exp`.
    When `secret is None`, caps TTL at `_MAX_REVOCATION_TTL_SECONDS` to prevent unverified
    permanent-pin memory/DB DoS.
    """
    if secret is not None and not _verify_token_hmac(token, secret):
        return
    extracted = _extract_token_nonce_and_exp(token)
    if extracted is None:
        return
    nonce, exp = extracted
    now = time.time()
    effective_exp = exp if secret is not None else min(exp, now + _MAX_REVOCATION_TTL_SECONDS)
    if effective_exp <= now:
        return
    with _REVOKED_TOKENS_LOCK:
        store = _REVOCATION_STORE
    if store is not None and callable(getattr(store, "revoke_token", None)):
        store.revoke_token(nonce, effective_exp)
    with _REVOKED_TOKENS_LOCK:
        _prune_revoked_tokens_locked(now)
        if len(_REVOKED_TOKENS) >= _MAX_REVOKED_TOKENS and nonce not in _REVOKED_TOKENS:
            oldest_nonce = min(_REVOKED_TOKENS.items(), key=lambda item: item[1])[0]
            del _REVOKED_TOKENS[oldest_nonce]
        _REVOKED_TOKENS[nonce] = effective_exp


def is_token_revoked(token: str) -> bool:
    """Return True if the session token has been revoked and has not yet expired."""
    extracted = _extract_token_nonce_and_exp(token)
    if extracted is None:
        return False
    nonce, exp = extracted
    now = time.time()
    store: Any = None
    with _REVOKED_TOKENS_LOCK:
        _prune_revoked_tokens_locked(now)
        if nonce in _REVOKED_TOKENS:
            return True
        store = _REVOCATION_STORE
    if store is None:
        return False
    get_expiry = getattr(store, "get_revoked_token_expiry", None)
    if callable(get_expiry):
        persisted_exp = get_expiry(nonce, now)
        if persisted_exp is None:
            return False
        cache_exp = float(persisted_exp)
        if cache_exp > now:
            with _REVOKED_TOKENS_LOCK:
                if len(_REVOKED_TOKENS) < _MAX_REVOKED_TOKENS:
                    _REVOKED_TOKENS[nonce] = cache_exp
        return True
    if callable(getattr(store, "is_token_revoked", None)) and bool(
        store.is_token_revoked(nonce, now)
    ):
        capped_exp = min(exp, now + _MAX_REVOCATION_TTL_SECONDS)
        if capped_exp > now:
            with _REVOKED_TOKENS_LOCK:
                if len(_REVOKED_TOKENS) < _MAX_REVOKED_TOKENS:
                    _REVOKED_TOKENS[nonce] = capped_exp
        return True
    return False


def clear_revoked_tokens() -> None:
    """Clear all in-memory server-side revoked session tokens (primarily for test isolation)."""
    with _REVOKED_TOKENS_LOCK:
        _REVOKED_TOKENS.clear()


def verify_session_token(token: str, secret: str) -> str | None:
    """Verify HMAC-SHA256 signature, expiry, and revocation status; return username or None."""
    if not _verify_token_hmac(token, secret):
        return None
    payload_b64 = token.split(".", 1)[0]
    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    username = payload.get("u")
    exp = payload.get("exp")
    if not isinstance(username, str) or not username or not isinstance(exp, (int, float)):
        return None
    if time.time() >= float(exp):
        return None
    if is_token_revoked(token):
        return None
    return username


def generate_csrf_token(session_token: str, secret: str) -> str:
    """Generate an HMAC-SHA256 CSRF token bound to a specific session token."""
    if not session_token or not secret:
        raise ValueError("session_token and secret must be non-empty")
    nonce = secrets.token_urlsafe(16)
    mac = hmac.new(
        secret.encode("utf-8"),
        f"csrf:{nonce}:{session_token}".encode(),
        hashlib.sha256,
    ).hexdigest()
    return f"{nonce}.{mac}"


def verify_csrf_token(csrf_token: str, session_token: str, secret: str) -> bool:
    """Constant-time verification of a CSRF token bound to a session token."""
    if not csrf_token or not session_token or not secret or "." not in csrf_token:
        return False
    parts = csrf_token.split(".")
    if len(parts) != 2:
        return False
    nonce, provided_mac = parts
    if not nonce or not provided_mac:
        return False
    expected_mac = hmac.new(
        secret.encode("utf-8"),
        f"csrf:{nonce}:{session_token}".encode(),
        hashlib.sha256,
    ).hexdigest()
    return hmac.compare_digest(expected_mac, provided_mac)


_BLOCKED_IPV4_NETWORKS: tuple[ipaddress.IPv4Network, ...] = (
    ipaddress.IPv4Network("100.64.0.0/10"),  # CGNAT (RFC 6598)
)

_BLOCKED_IPV6_NETWORKS: tuple[ipaddress.IPv6Network, ...] = (
    ipaddress.IPv6Network("64:ff9b::/96"),  # NAT64 well-known prefix (RFC 6052)
    ipaddress.IPv6Network("64:ff9b:1::/48"),  # NAT64 local-use prefix (RFC 8215)
    ipaddress.IPv6Network("2002::/16"),  # 6to4 (RFC 3056)
    ipaddress.IPv6Network("2001::/32"),  # Teredo (RFC 4380)
)

_BLOCKED_HOSTNAMES: frozenset[str] = frozenset(
    {
        "localhost",
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
        "instance-data",
    }
)

_BLOCKED_HOST_SUFFIXES: tuple[str, ...] = (".localhost", ".local", ".internal")


def _is_blocked_ip(ip_str: str) -> bool:
    if "%" in ip_str:
        return True
    ip_obj = ipaddress.ip_address(ip_str)
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped

    if isinstance(ip_obj, ipaddress.IPv4Address) and any(
        ip_obj in net for net in _BLOCKED_IPV4_NETWORKS
    ):
        return True
    if isinstance(ip_obj, ipaddress.IPv6Address) and any(
        ip_obj in net for net in _BLOCKED_IPV6_NETWORKS
    ):
        return True

    return (
        not ip_obj.is_global
        or ip_obj.is_loopback
        or ip_obj.is_private
        or ip_obj.is_link_local
        or ip_obj.is_unspecified
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or (isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.is_site_local)
    )


def _prune_dns_cache_locked(now: float) -> None:
    expired = [k for k, (exp, _ips) in _DNS_CACHE.items() if exp <= now]
    for k in expired:
        del _DNS_CACHE[k]
    while len(_DNS_CACHE) >= _DNS_CACHE_MAX_ENTRIES:
        oldest_key = min(_DNS_CACHE.items(), key=lambda item: item[1][0])[0]
        del _DNS_CACHE[oldest_key]


def clear_dns_cache() -> None:
    """Clear the short-TTL default-resolver DNS cache (primarily for test isolation)."""
    with _DNS_CACHE_LOCK:
        _DNS_CACHE.clear()


def _complete_inflight_dns_entry(
    cache_key: tuple[str, int],
    entry: _InflightDnsEntry,
    *,
    ips: tuple[str, ...] | None = None,
    exc: BaseException | None = None,
    cache_result: bool = False,
) -> None:
    now = time.monotonic()
    with _DNS_CACHE_LOCK:
        is_current = _DNS_INFLIGHT.get(cache_key) is entry
        if is_current:
            if cache_result and ips:
                _prune_dns_cache_locked(now)
                _DNS_CACHE[cache_key] = (now + _DNS_CACHE_TTL_SECONDS, ips)
            del _DNS_INFLIGHT[cache_key]
        waiters = list(entry.async_waiters)
        entry.async_waiters.clear()

    if not entry.future.done():
        with contextlib.suppress(Exception):
            if exc is not None:
                entry.future.set_exception(exc)
            elif ips is not None:
                entry.future.set_result(ips)

    for w_loop, w_fut in waiters:
        def _deliver(
            _fut: asyncio.Future[tuple[str, ...]] = w_fut,
            _ips: tuple[str, ...] | None = ips,
            _exc: BaseException | None = exc,
        ) -> None:
            if _fut.done():
                return
            if _exc is not None:
                _fut.set_exception(_exc)
            elif _ips is not None:
                _fut.set_result(_ips)

        with contextlib.suppress(RuntimeError):
            w_loop.call_soon_threadsafe(_deliver)


def _do_default_dns_lookup(
    hostname: str,
    port: int,
    cache_key: tuple[str, int],
    entry: _InflightDnsEntry,
) -> None:
    try:
        infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
        ips = tuple(str(info[4][0]) for info in infos)
    except Exception as exc:
        _complete_inflight_dns_entry(cache_key, entry, exc=exc)
        return
    _complete_inflight_dns_entry(cache_key, entry, ips=ips, cache_result=True)


def _resolve_default_dns_sync(hostname: str, port: int) -> list[str]:
    """Coalesce synchronous default-resolver DNS lookups via single-flight + short-TTL cache."""
    cache_key = (hostname.lower(), port)
    now = time.monotonic()
    is_leader = False
    with _DNS_CACHE_LOCK:
        cached = _DNS_CACHE.get(cache_key)
        if cached is not None and now < cached[0]:
            return list(cached[1])
        existing = _DNS_INFLIGHT.get(cache_key)
        if existing is None:
            entry = _InflightDnsEntry(future=Future())
            _DNS_INFLIGHT[cache_key] = entry
            is_leader = True
        else:
            entry = existing
        entry.sync_waiters += 1
    try:
        if is_leader:
            _do_default_dns_lookup(hostname, port, cache_key, entry)
        return list(entry.future.result())
    finally:
        with _DNS_CACHE_LOCK:
            entry.sync_waiters = max(0, entry.sync_waiters - 1)


async def _resolve_default_dns_async(hostname: str, port: int) -> list[str]:
    """Coalesce async default-resolver DNS lookups and cancel unstarted work if all waiters go."""
    cache_key = (hostname.lower(), port)
    now = time.monotonic()
    loop = asyncio.get_running_loop()
    waiter: asyncio.Future[tuple[str, ...]] = loop.create_future()
    is_leader = False
    with _DNS_CACHE_LOCK:
        cached = _DNS_CACHE.get(cache_key)
        if cached is not None and now < cached[0]:
            return list(cached[1])
        existing = _DNS_INFLIGHT.get(cache_key)
        if existing is None:
            entry = _InflightDnsEntry(future=Future())
            _DNS_INFLIGHT[cache_key] = entry
            is_leader = True
        else:
            entry = existing
        entry.async_waiters.add((loop, waiter))

    if is_leader:
        executor = _get_dns_executor()
        try:
            with _DNS_CACHE_LOCK:
                exec_fut = executor.submit(
                    _do_default_dns_lookup, hostname, port, cache_key, entry
                )
                entry.exec_future = exec_fut
        except Exception as exc:
            _complete_inflight_dns_entry(cache_key, entry, exc=exc)
            raise

        def _on_exec_done(submitted_fut: Future[Any]) -> None:
            if submitted_fut.cancelled():
                _complete_inflight_dns_entry(
                    cache_key,
                    entry,
                    exc=RuntimeError("DNS lookup cancelled"),
                )

        exec_fut.add_done_callback(_on_exec_done)

    try:
        return list(await waiter)
    finally:
        with _DNS_CACHE_LOCK:
            entry.async_waiters.discard((loop, waiter))
            if (
                waiter.cancelled()
                and not entry.async_waiters
                and entry.sync_waiters == 0
                and not entry.future.done()
                and entry.exec_future is not None
                and entry.exec_future.cancel()
            ):
                _complete_inflight_dns_entry(
                    cache_key,
                    entry,
                    exc=RuntimeError("DNS lookup cancelled: no active waiters"),
                )


def _resolve_host_ips(
    hostname: str,
    port: int,
    resolver: Callable[[str], Any] | None,
) -> list[str]:
    # Check if hostname is already an IP literal
    try:
        ipaddress.ip_address(hostname)
        return [hostname]
    except ValueError:
        pass

    try:
        if resolver is None:
            ips = _resolve_default_dns_sync(hostname, port)
        else:
            resolved = resolver(hostname)
            if isinstance(resolved, str):
                ips = [resolved]
            elif isinstance(resolved, Iterable):
                ips = []
                for item in resolved:
                    if isinstance(item, str):
                        ips.append(item)
                    elif (
                        isinstance(item, (tuple, list))
                        and len(item) >= 5
                        and isinstance(item[4], (tuple, list))
                        and item[4]
                    ):
                        ips.append(str(item[4][0]))
                    else:
                        raise SecurityViolationError(f"Unsupported resolver output: {item!r}")
            else:
                raise SecurityViolationError("Resolver returned non-iterable result")
    except SecurityViolationError:
        raise
    except Exception as exc:
        raise SecurityViolationError(f"Failed to resolve host '{hostname}': {exc}") from exc

    if not ips:
        raise SecurityViolationError(f"Host '{hostname}' did not resolve to any IP address")
    return ips


def _parse_and_validate_url_syntax(
    url: str,
    *,
    allowed_ports: frozenset[int] | None = None,
) -> tuple[str, Any, str, int]:
    """Validate URL syntax, HTTPS scheme, host allowlist, and port without touching DNS."""
    if not isinstance(url, str) or not url.strip():
        raise SecurityViolationError("URL must be a non-empty string")

    cleaned = url.strip()
    parsed = urlparse(cleaned)

    if parsed.scheme.lower() != "https":
        raise SecurityViolationError(f"Only https:// URLs are allowed (got '{parsed.scheme}')")

    if parsed.username is not None or parsed.password is not None:
        raise SecurityViolationError("Embedded credentials in URLs are forbidden")

    if "%" in (parsed.netloc or ""):
        raise SecurityViolationError(
            "IPv6 zone identifiers and percent-encoded hosts are forbidden"
        )

    hostname = parsed.hostname
    if not hostname:
        raise SecurityViolationError("URL must contain a valid hostname")

    if "%" in hostname:
        raise SecurityViolationError("IPv6 zone identifiers in hostname are forbidden")

    host_lower = hostname.lower().rstrip(".")
    if host_lower in _BLOCKED_HOSTNAMES or host_lower.endswith(_BLOCKED_HOST_SUFFIXES):
        raise SecurityViolationError(f"Restricted hostname '{hostname}' is forbidden")

    try:
        explicit_port = parsed.port
    except ValueError as exc:
        raise SecurityViolationError(f"Invalid URL port: {exc}") from exc
    port = 443 if explicit_port is None else explicit_port

    if allowed_ports is not None and port not in allowed_ports:
        raise SecurityViolationError(
            f"Port {port} is not allowed (permitted: {sorted(allowed_ports)})"
        )

    return cleaned, parsed, hostname, port


def validate_external_url(
    url: str,
    *,
    resolver: Callable[[str], Any] | None = None,
    allowed_ports: frozenset[int] | None = None,
) -> str:
    """Validate that a URL is HTTPS and resolves strictly to public, non-internal IPs."""
    cleaned, _parsed, hostname, port = _parse_and_validate_url_syntax(
        url,
        allowed_ports=allowed_ports,
    )

    ips = _resolve_host_ips(hostname, port, resolver)

    for ip_str in ips:
        try:
            blocked = _is_blocked_ip(ip_str)
        except ValueError as exc:
            raise SecurityViolationError(f"Invalid resolved IP '{ip_str}'") from exc
        if blocked:
            raise SecurityViolationError(
                f"SSRF blocked: host '{hostname}' resolved to restricted IP '{ip_str}'"
            )

    return cleaned


def resolve_and_pin_external_url(
    url: str,
    *,
    resolver: Callable[[str], Iterable[str]] | None = None,
    allowed_ports: frozenset[int] | None = None,
) -> dict[str, Any]:
    """Validate URL via SSRF guard once and pin verified public IPs (IPv4 first, then IPv6)."""
    if not isinstance(url, str) or not url.strip():
        raise SecurityViolationError("URL must be a non-empty string")

    cleaned_pre = url.strip()
    parsed_pre = urlparse(cleaned_pre)
    try:
        pre_explicit_port = parsed_pre.port
    except ValueError as exc:
        raise SecurityViolationError(f"Invalid URL port: {exc}") from exc
    pre_port = 443 if pre_explicit_port is None else pre_explicit_port

    captured_ips: list[str] = []

    def _capturing_resolver(host: str) -> list[str]:
        resolved_ips = _resolve_host_ips(host, pre_port, resolver)
        captured_ips.extend(resolved_ips)
        return resolved_ips

    cleaned = validate_external_url(
        url,
        resolver=_capturing_resolver,
        allowed_ports=allowed_ports,
    )
    parsed = urlparse(cleaned)
    hostname = parsed.hostname
    if not hostname:
        raise SecurityViolationError("URL must contain a valid hostname")

    if not captured_ips:
        # Hostname was an IP literal already verified by validate_external_url.
        captured_ips.append(hostname)

    ipv4_objs: list[ipaddress.IPv4Address] = []
    ipv6_objs: list[ipaddress.IPv6Address] = []
    seen_ips: set[str] = set()
    for raw_ip in captured_ips:
        try:
            ip_obj = ipaddress.ip_address(raw_ip)
        except ValueError as exc:
            raise SecurityViolationError(f"Invalid pinned IP '{raw_ip}'") from exc
        if _is_blocked_ip(str(ip_obj)):
            raise SecurityViolationError(
                f"SSRF blocked: host '{hostname}' resolved to restricted IP '{raw_ip}'"
            )
        canon = str(ip_obj)
        if canon in seen_ips:
            continue
        seen_ips.add(canon)
        if isinstance(ip_obj, ipaddress.IPv4Address):
            ipv4_objs.append(ip_obj)
        else:
            ipv6_objs.append(ip_obj)

    ordered_ips: list[ipaddress.IPv4Address | ipaddress.IPv6Address] = [*ipv4_objs, *ipv6_objs]
    explicit_port = parsed.port
    port = 443 if explicit_port is None else explicit_port

    pinned_candidates: list[dict[str, str]] = []
    for ip_obj in ordered_ips:
        cand_ip = f"[{ip_obj}]" if isinstance(ip_obj, ipaddress.IPv6Address) else str(ip_obj)
        cand_netloc = f"{cand_ip}:{explicit_port}" if explicit_port is not None else cand_ip
        cand_url = urlunparse(
            (
                parsed.scheme.lower(),
                cand_netloc,
                parsed.path,
                parsed.params,
                parsed.query,
                "",
            )
        )
        pinned_candidates.append({"pinned_ip": cand_ip, "pinned_url": cand_url})

    try:
        orig_ip = ipaddress.ip_address(hostname)
        formatted_host = (
            f"[{orig_ip}]" if isinstance(orig_ip, ipaddress.IPv6Address) else str(orig_ip)
        )
        ascii_sni = str(orig_ip)
    except ValueError:
        try:
            ascii_sni = hostname.encode("idna").decode("ascii")
        except UnicodeError as exc:
            raise SecurityViolationError(f"Invalid IDNA hostname '{hostname}': {exc}") from exc
        formatted_host = ascii_sni

    host_header = (
        f"{formatted_host}:{explicit_port}"
        if explicit_port is not None and explicit_port != 443
        else formatted_host
    )

    return {
        "original_url": cleaned,
        "pinned_url": pinned_candidates[0]["pinned_url"],
        "pinned_ip": pinned_candidates[0]["pinned_ip"],
        "pinned_candidates": pinned_candidates,
        "hostname": hostname,
        "port": port,
        "host_header": host_header,
        "sni_hostname": ascii_sni,
    }


def _get_dns_executor() -> ThreadPoolExecutor:
    """Lazily initialize the dedicated bounded 8-thread DNS resolution pool."""
    global _DNS_EXECUTOR
    executor = _DNS_EXECUTOR
    if executor is not None:
        return executor
    with _DNS_EXECUTOR_LOCK:
        if _DNS_EXECUTOR is None:
            _DNS_EXECUTOR = ThreadPoolExecutor(
                max_workers=_DNS_EXECUTOR_MAX_WORKERS,
                thread_name_prefix="pc-dns",
            )
        return _DNS_EXECUTOR


def shutdown_dns_executor(*, wait: bool = False) -> None:
    """Shut down the dedicated DNS executor, clear cache, and fail pending in-flight waiters."""
    global _DNS_EXECUTOR
    with _DNS_EXECUTOR_LOCK:
        executor = _DNS_EXECUTOR
        _DNS_EXECUTOR = None
    with _DNS_CACHE_LOCK:
        _DNS_CACHE.clear()
        orphaned = list(_DNS_INFLIGHT.items())
        _DNS_INFLIGHT.clear()
    for cache_key, entry in orphaned:
        if entry.exec_future is not None:
            with contextlib.suppress(Exception):
                entry.exec_future.cancel()
        _complete_inflight_dns_entry(
            cache_key,
            entry,
            exc=RuntimeError("DNS executor shut down"),
        )
    if executor is not None:
        executor.shutdown(wait=wait, cancel_futures=True)


async def _resolve_and_pin_external_url_async(
    url: str,
    *,
    resolver: Callable[[str], Iterable[str]] | None = None,
    allowed_ports: frozenset[int] | None = None,
) -> dict[str, Any]:
    """Resolve and pin URL off-loop, coalescing default-resolver lookups without pool starvation."""
    if resolver is not None:
        loop = asyncio.get_running_loop()
        dns_call = functools.partial(
            resolve_and_pin_external_url,
            url,
            resolver=resolver,
            allowed_ports=allowed_ports,
        )
        return await loop.run_in_executor(_get_dns_executor(), dns_call)

    _cleaned, _parsed, hostname, port = _parse_and_validate_url_syntax(
        url,
        allowed_ports=allowed_ports,
    )
    try:
        ipaddress.ip_address(hostname)
        return resolve_and_pin_external_url(url, resolver=None, allowed_ports=allowed_ports)
    except ValueError:
        pass

    try:
        resolved_ips = await _resolve_default_dns_async(hostname, port)
    except SecurityViolationError:
        raise
    except Exception as exc:
        raise SecurityViolationError(f"Failed to resolve host '{hostname}': {exc}") from exc
    if not resolved_ips:
        raise SecurityViolationError(f"Host '{hostname}' did not resolve to any IP address")
    return resolve_and_pin_external_url(
        url,
        resolver=lambda _host: resolved_ips,
        allowed_ports=allowed_ports,
    )


async def ssrf_safe_fetch(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
    max_bytes: int = 10 * 1024 * 1024,
    resolver: Callable[[str], Iterable[str]] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    allowed_ports: frozenset[int] = frozenset({443}),
) -> dict[str, Any]:
    """Fetch an external HTTPS URL with off-loop DNS pinning, IPv4-first fallback, and size cap."""
    if max_bytes < 1:
        raise ValueError("max_bytes must be >= 1")
    if timeout <= 0:
        raise ValueError("timeout must be > 0")
    cleaned_method = method.strip().upper()
    if not cleaned_method:
        raise ValueError("HTTP method must be non-empty")

    phase = "dns"
    try:
        async with asyncio.timeout(timeout):
            pinned = await _resolve_and_pin_external_url_async(
                url,
                resolver=resolver,
                allowed_ports=allowed_ports,
            )
            phase = "http"

            req_headers: dict[str, str] = {}
            if headers:
                for key, value in headers.items():
                    lower_k = key.lower()
                    if lower_k in {"host", "accept-encoding"}:
                        continue
                    req_headers[key] = value
            req_headers["Host"] = pinned["host_header"]
            # Disable automatic compression so decompression bombs cannot exceed max_bytes.
            req_headers["Accept-Encoding"] = "identity"

            sni_value = str(pinned["sni_hostname"])
            candidates: list[dict[str, str]] = list(pinned["pinned_candidates"])
            client_timeout = (
                httpx.Timeout(timeout, connect=min(timeout / len(candidates), 5.0))
                if len(candidates) > 1
                else timeout
            )

            async with httpx.AsyncClient(
                follow_redirects=False,
                timeout=client_timeout,
                transport=transport,
                trust_env=False,
            ) as client:
                for idx, candidate in enumerate(candidates):
                    cand_url = str(candidate["pinned_url"])
                    cand_ip = str(candidate["pinned_ip"])
                    has_next = idx + 1 < len(candidates)
                    headers_received = False
                    try:
                        async with client.stream(
                            method=cleaned_method,
                            url=cand_url,
                            headers=req_headers,
                            extensions={"sni_hostname": sni_value},
                        ) as resp:
                            headers_received = True
                            if 300 <= resp.status_code < 400:
                                raise SecurityViolationError(
                                    f"SSRF blocked: redirect status {resp.status_code} is forbidden"
                                )

                            raw_encoding = (
                                (resp.headers.get("content-encoding") or "").strip().lower()
                            )
                            if raw_encoding and raw_encoding != "identity":
                                raise SecurityViolationError(
                                    f"Compressed Content-Encoding '{raw_encoding}' rejected to "
                                    "prevent unbounded decompression beyond max_bytes"
                                )

                            content_length_raw = resp.headers.get("content-length")
                            if content_length_raw is not None:
                                try:
                                    declared_len = int(content_length_raw.strip())
                                except ValueError:
                                    declared_len = -1
                                if declared_len > max_bytes:
                                    raise SecurityViolationError(
                                        f"Response Content-Length ({declared_len} bytes) exceeds "
                                        f"max_bytes ({max_bytes})"
                                    )

                            # Stream raw wire bytes so httpx never inflates compressed streams.
                            buf = bytearray()
                            if resp.is_stream_consumed:
                                raw_bytes = resp.content
                                if len(raw_bytes) > max_bytes:
                                    raise SecurityViolationError(
                                        "Response body exceeded max_bytes limit "
                                        f"({max_bytes} bytes)"
                                    )
                                buf.extend(raw_bytes)
                            else:
                                async for chunk in resp.aiter_raw():
                                    if len(buf) + len(chunk) > max_bytes:
                                        raise SecurityViolationError(
                                            f"Response body exceeded max_bytes limit "
                                            f"({max_bytes} bytes)"
                                        )
                                    buf.extend(chunk)

                            return {
                                "status_code": resp.status_code,
                                "headers": dict(resp.headers),
                                "content": bytes(buf),
                                "pinned_ip": cand_ip,
                                "original_host": pinned["hostname"],
                                "url": pinned["original_url"],
                            }
                    except (httpx.ConnectError, httpx.ConnectTimeout, OSError):
                        if not headers_received and has_next:
                            continue
                        raise

                raise SecurityViolationError(
                    f"No reachable pinned IP candidates for '{redact_secrets(url)}'"
                )
    except TimeoutError as exc:
        if phase == "dns":
            raise SecurityViolationError(
                f"DNS resolution timed out after {timeout}s for '{redact_secrets(url)}'"
            ) from exc
        raise


def reject_line_break_spoofing(
    text: str,
    *,
    block_bidi_overrides: bool = True,
) -> str:
    """Reject UTS #55 line-break and optional BiDi spoofing while preserving Persian ZWNJ."""
    if not isinstance(text, str):
        raise SecurityViolationError("Text must be a string")

    for ch in text:
        cp = ord(ch)
        if cp in LINE_BREAK_SPOOF_CODEPOINTS:
            raise SecurityViolationError(
                f"UTS #55 violation: spoofed line-break codepoint U+{cp:04X} rejected"
            )
        if block_bidi_overrides and cp in _BIDI_OVERRIDE_CODEPOINTS:
            raise SecurityViolationError(
                f"UTS #55 violation: BiDi override/isolate codepoint U+{cp:04X} rejected"
            )

    return text


def _find_html_tag_end(
    text: str,
    start: int,
    last_gt: int,
    failed_unquoted: set[int],
) -> int:
    """Return index of closing '>' for an HTML tag at `start`, or -1 if unclosed.

    Skips single- and double-quoted attribute values (so `<` or `>` inside quotes remain
    part of the tag) while maintaining strict O(N) total work across a full pass.
    """
    n = len(text)
    j = start + 1
    visited: list[int] = []
    while j <= last_gt and j < n:
        if j in failed_unquoted:
            failed_unquoted.update(visited)
            return -1
        visited.append(j)
        ch = text[j]
        if ch == ">":
            return j
        if ch == "<":
            failed_unquoted.update(visited)
            return -1
        if ch in ('"', "'"):
            q_end = text.find(ch, j + 1)
            if q_end != -1:
                j = q_end + 1
                continue
        j += 1
    failed_unquoted.update(visited)
    return -1


def _strip_html_once(text: str) -> str:
    """Single linear pass removing <script>/<style> blocks and HTML tags (quote-aware)."""
    last_gt = text.rfind(">")
    if last_gt == -1 or "<" not in text:
        return text

    out: list[str] = []
    failed_unquoted: set[int] = set()
    n = len(text)
    i = 0
    while i < n:
        pos = text.find("<", i)
        if pos == -1 or pos >= last_gt:
            out.append(text[i:])
            break
        if pos > i:
            out.append(text[i:pos])

        tag_end = _find_html_tag_end(text, pos, last_gt, failed_unquoted)
        if tag_end <= pos + 1:
            out.append("<")
            i = pos + 1
            continue

        head = text[pos + 1 : min(pos + 8, tag_end)].lower()
        close_re: re.Pattern[str] | None = None
        if head.startswith("script") and (
            pos + 7 == tag_end or text[pos + 7] in (" ", "\t", "\n", "\r", "\f", "/", ">")
        ):
            close_re = _SCRIPT_CLOSE_RE
        elif head.startswith("style") and (
            pos + 6 == tag_end or text[pos + 6] in (" ", "\t", "\n", "\r", "\f", "/", ">")
        ):
            close_re = _STYLE_CLOSE_RE

        if close_re is not None:
            close_m = close_re.search(text, tag_end + 1)
            if close_m is not None:
                i = close_m.end()
                continue

        i = tag_end + 1

    return "".join(out)


def _strip_html_and_scripts(text: str) -> str:
    """Iteratively strip <script>/<style> blocks and HTML tags until fixed point."""
    cleaned = text
    for _ in range(_MAX_HTML_STRIP_PASSES):
        next_cleaned = _strip_html_once(cleaned)
        if next_cleaned == cleaned:
            return cleaned
        cleaned = next_cleaned
    if _strip_html_once(cleaned) == cleaned:
        return cleaned
    return cleaned.replace("<", "").replace(">", "")


def sanitize_script_text(text: str, max_chars: int = 2500) -> str:
    """Strip HTML, control chars, and BiDi overrides while keeping Persian ZWNJ and newlines."""
    if not isinstance(text, str):
        raise SecurityViolationError("Script text must be a string")
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")

    max_raw_chars = max(max_chars * 4, 16_384)
    if len(text) > max_raw_chars:
        raise SecurityViolationError(
            f"Raw script text length ({len(text)}) exceeds pre-sanitization cap ({max_raw_chars})"
        )

    # Normalize CRLF/CR to LF
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")

    # Iteratively strip script/style blocks (quote-aware) and HTML tags until fixed point
    cleaned = _strip_html_and_scripts(cleaned)

    # Filter out control characters (except \n) and BiDi override chars, preserving ZWNJ (U+200C)
    out_chars: list[str] = []
    for ch in cleaned:
        cp = ord(ch)
        if cp == 0x200C:
            out_chars.append(ch)
            continue
        if cp in _BIDI_OVERRIDE_CODEPOINTS or cp in LINE_BREAK_SPOOF_CODEPOINTS:
            continue
        if ch == "\n":
            out_chars.append(ch)
            continue
        if unicodedata.category(ch) == "Cc":
            continue
        out_chars.append(ch)

    result = "".join(out_chars)
    if len(result) > max_chars:
        raise SecurityViolationError(
            f"Script text length ({len(result)}) exceeds max_chars ({max_chars})"
        )
    return result


_SVG_XML_DECL_RE = re.compile(rb"^<\?xml[\t\r\n ]", re.IGNORECASE)
_SVG_ROOT_TAG_RE = re.compile(
    rb"^<(?:[A-Za-z_][A-Za-z0-9._-]*:)?svg(?=[\s/>])",
    re.IGNORECASE,
)
_SVG_ROOT_TAG_SEARCH_RE = re.compile(
    rb"<(?:[A-Za-z_][A-Za-z0-9._-]*:)?svg(?=[\s/>])",
    re.IGNORECASE,
)


def _looks_like_svg_xml(data: bytes) -> bool:
    """Return True if leading bytes contain an optional XML prolog followed by an <svg> root."""
    sample = data[:65536]
    if sample.startswith(b"\xef\xbb\xbf"):
        sample = sample[3:]
    pos = 0
    n = len(sample)
    while pos < n and sample[pos] in b" \t\r\n":
        pos += 1
    if pos < n and _SVG_XML_DECL_RE.match(sample, pos):
        end = sample.find(b"?>", pos + 5)
        if end == -1:
            return False
        pos = end + 2
    for _ in range(64):
        while pos < n and sample[pos] in b" \t\r\n":
            pos += 1
        if pos >= n:
            return False
        if sample.startswith(b"<!--", pos):
            end = sample.find(b"-->", pos + 4)
            if end == -1:
                return False
            pos = end + 3
            continue
        break
    while pos < n and sample[pos] in b" \t\r\n":
        pos += 1
    if pos >= n:
        return False
    tail = sample[pos:]
    if _SVG_ROOT_TAG_RE.match(tail):
        return True
    return tail.lower().startswith(b"<!doctype svg") and (
        _SVG_ROOT_TAG_SEARCH_RE.search(tail) is not None
    )


def _detect_magic_format(data: bytes) -> tuple[str, str] | None:
    """Inspect leading bytes to identify allowed image/audio/video/SVG formats."""
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return ("png", "image/png")
    if data.startswith(b"\xff\xd8\xff"):
        return ("jpg", "image/jpeg")
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ("webp", "image/webp")
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return ("wav", "audio/wav")
    if data.startswith(b"fLaC"):
        return ("flac", "audio/flac")
    if data.startswith(b"ID3") or (
        len(data) >= 3
        and data[0] == 0xFF
        and (data[1] & 0xE0) == 0xE0
        and (data[1] & 0x18) != 0x08
        and (data[1] & 0x06) == 0x02
        and (data[2] & 0xF0) != 0xF0
        and (data[2] & 0x0C) != 0x0C
    ):
        return ("mp3", "audio/mpeg")
    if len(data) >= 12 and data[4:8] == b"ftyp" and data[8:12] in _ISOBMFF_ALLOWED_BRANDS:
        return ("mp4", "video/mp4")

    # SVG detection: UTF-8 XML with optional XML declaration/comments and <svg> (or <ns:svg>) root
    if _looks_like_svg_xml(data):
        return ("svg", "image/svg+xml")

    return None


def validate_svg_payload(data: bytes) -> None:
    """Public SVG sanitizer rejecting DTD/entities, active tags, handlers, and unsafe URIs."""
    _validate_svg_payload(data)


def _validate_svg_payload(data: bytes) -> None:
    """Strictly parse and reject SVGs containing DTD/entities, active tags, handlers, or URIs."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SecurityViolationError("SVG upload must be valid UTF-8") from exc

    for label, pattern in _SVG_DTD_ENTITY_PATTERNS:
        if pattern.search(text):
            raise SecurityViolationError(f"Unsafe SVG rejected: contains forbidden {label}")

    try:
        root = DefusedET.fromstring(text)
    except (DefusedET.ParseError, DefusedXmlException, ValueError) as exc:
        raise SecurityViolationError(f"Malformed SVG XML rejected: {exc}") from exc

    root_local = root.tag.rsplit("}", 1)[-1].lower() if isinstance(root.tag, str) else ""
    if root_local != "svg":
        raise SecurityViolationError(
            f"Unsafe SVG rejected: root element must be <svg>, got <{root_local}>"
        )

    for elem in root.iter():
        tag_local = elem.tag.rsplit("}", 1)[-1].lower() if isinstance(elem.tag, str) else ""
        if tag_local in _SVG_FORBIDDEN_TAGS:
            raise SecurityViolationError(
                f"Unsafe SVG rejected: contains forbidden <{tag_local}> tag"
            )

        for attr_name, attr_val in elem.attrib.items():
            attr_local = attr_name.rsplit("}", 1)[-1].rsplit(":", 1)[-1].lower()
            if attr_local.startswith("on"):
                raise SecurityViolationError(
                    f"Unsafe SVG rejected: contains forbidden inline event handler '{attr_local}'"
                )
            unescaped = str(attr_val)
            for _ in range(3):
                next_val = html.unescape(unescaped)
                if next_val == unescaped:
                    break
                unescaped = next_val
            normalized = re.sub(r"[\x00-\x20]+", "", unescaped).lower()
            for scheme in _SVG_FORBIDDEN_SCHEMES:
                if scheme in normalized:
                    raise SecurityViolationError(
                        f"Unsafe SVG rejected: attribute '{attr_local}' contains "
                        f"forbidden URI scheme '{scheme}'"
                    )
            if attr_local == "style" and _SVG_FORBIDDEN_STYLE_RE.search(unescaped):
                raise SecurityViolationError(
                    "Unsafe SVG rejected: inline style contains forbidden CSS construct"
                )


def validate_upload_bytes(
    filename: str,
    data: bytes,
    *,
    max_bytes: int = 10_000_000,
) -> tuple[str, str]:
    """Validate uploaded filename, size, magic bytes, and SVG safety; return (uuid_name, mime)."""
    if not isinstance(filename, str) or not filename.strip():
        raise SecurityViolationError("Filename must be non-empty")

    if (
        ".." in filename
        or "/" in filename
        or "\\" in filename
        or "\x00" in filename
        or filename.strip().startswith(".")
    ):
        raise SecurityViolationError(f"Unsafe filename rejected: '{filename}'")

    if not isinstance(data, (bytes, bytearray)) or len(data) == 0:
        raise SecurityViolationError("Uploaded file is empty")

    raw = bytes(data)
    if len(raw) > max_bytes:
        raise SecurityViolationError(
            f"Upload size ({len(raw)} bytes) exceeds max_bytes ({max_bytes})"
        )

    detected = _detect_magic_format(raw)
    if detected is None:
        raise SecurityViolationError("Unsupported or unrecognized file magic bytes")

    ext, mime = detected
    if ext == "svg":
        _validate_svg_payload(raw)

    uuid_filename = f"{uuid.uuid4().hex}.{ext}"
    return uuid_filename, mime


_ISOBMFF_ALLOWED_BRANDS: frozenset[bytes] = frozenset(
    {
        b"isom",
        b"iso2",
        b"iso5",
        b"iso6",
        b"mp41",
        b"mp42",
        b"avc1",
        b"M4V ",
        b"qt  ",
    }
)
_EBML_MAGIC = b"\x1a\x45\xdf\xa3"
_MAX_CONTAINER_HEADER_BYTES = 4096


def _read_ebml_vint(data: bytes, pos: int, *, keep_marker: bool) -> tuple[int, int]:
    """Decode an EBML VINT starting at `pos`; return `(value, next_pos)` or raise."""
    if pos >= len(data):
        raise SecurityViolationError("Truncated EBML VINT header")
    first = data[pos]
    if first == 0:
        raise SecurityViolationError("Invalid EBML VINT leading zero byte")
    width = 1
    mask = 0x80
    while width <= 8 and (first & mask) == 0:
        width += 1
        mask >>= 1
    max_width = 4 if keep_marker else 8
    if width > max_width or pos + width > len(data):
        raise SecurityViolationError("Malformed or truncated EBML VINT")
    raw_val = int.from_bytes(data[pos : pos + width], "big")
    if keep_marker:
        return raw_val, pos + width
    marker_mask = 1 << (7 * width)
    val = raw_val & (marker_mask - 1)
    # All-ones data bits mean unknown/indefinite size in EBML (forbidden in header sniff)
    if val == (marker_mask - 1):
        raise SecurityViolationError("Indefinite EBML VINT size is not allowed")
    return val, pos + width


def detect_media_container(
    path_or_head: Path | str | bytes | bytearray,
) -> Literal["mp4", "webm", "matroska"]:
    """Strictly sniff downloaded video container headers (ISOBMFF MP4 or EBML WebM/Matroska)."""
    if isinstance(path_or_head, (Path, str)):
        target = Path(path_or_head)
        try:
            with target.open("rb") as fh:
                head = fh.read(_MAX_CONTAINER_HEADER_BYTES + 16)
        except OSError as exc:
            raise SecurityViolationError(f"Unable to read media container header: {exc}") from exc
    elif isinstance(path_or_head, (bytes, bytearray)):
        head = bytes(path_or_head[: _MAX_CONTAINER_HEADER_BYTES + 16])
    else:
        raise SecurityViolationError("path_or_head must be a Path, str, or bytes")

    if len(head) < 12:
        raise SecurityViolationError("Media header too short to identify container")

    # 1. ISOBMFF (MP4 / QuickTime)
    if len(head) >= 16 and head[4:8] == b"ftyp":
        box_size = int.from_bytes(head[0:4], "big")
        if not (16 <= box_size <= _MAX_CONTAINER_HEADER_BYTES):
            raise SecurityViolationError(
                f"Invalid ISOBMFF ftyp box size ({box_size}); expected 16..4096"
            )
        if len(head) < box_size:
            raise SecurityViolationError("Truncated ISOBMFF ftyp box")
        major_brand = head[8:12]
        if major_brand in _ISOBMFF_ALLOWED_BRANDS:
            return "mp4"
        for off in range(16, box_size - 3, 4):
            if head[off : off + 4] in _ISOBMFF_ALLOWED_BRANDS:
                return "mp4"
        raise SecurityViolationError(
            f"Unsupported ISOBMFF ftyp major/compatible brands ({major_brand!r})"
        )

    # 2. EBML (WebM / Matroska)
    if head.startswith(_EBML_MAGIC):
        header_size, pos = _read_ebml_vint(head, 4, keep_marker=False)
        if not (1 <= header_size <= _MAX_CONTAINER_HEADER_BYTES):
            raise SecurityViolationError(
                f"Invalid EBML header size ({header_size}); expected 1..4096"
            )
        end = pos + header_size
        if end > len(head):
            raise SecurityViolationError("Truncated EBML header payload")
        while pos < end:
            elem_id, pos = _read_ebml_vint(head, pos, keep_marker=True)
            data_size, pos = _read_ebml_vint(head, pos, keep_marker=False)
            if pos + data_size > end:
                raise SecurityViolationError("EBML child element overflows header boundary")
            if elem_id == 0x4282:  # DocType
                doc_type = head[pos : pos + data_size].rstrip(b"\x00")
                if doc_type == b"webm":
                    return "webm"
                if doc_type == b"matroska":
                    return "matroska"
                raise SecurityViolationError(f"Unsupported EBML DocType ({doc_type!r})")
            pos += data_size
        raise SecurityViolationError("EBML header missing required DocType (0x4282) element")

    raise SecurityViolationError("Unsupported or unrecognized video media container")
