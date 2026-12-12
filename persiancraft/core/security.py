"""Security primitives: secret redaction, Argon2id auth, HMAC sessions/CSRF, SSRF, and uploads."""

from __future__ import annotations

import asyncio
import base64
import functools
import hashlib
import hmac
import html
import ipaddress
import json
import logging
import re
import secrets
import socket
import threading
import time
import traceback
import unicodedata
import uuid
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import urlparse, urlunparse

import httpx
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError
from defusedxml import DefusedXmlException
from defusedxml import ElementTree as DefusedET


class SecurityViolationError(Exception):
    """Raised when an input, URL, or uploaded payload violates security invariants."""


_PASSWORD_HASHER = PasswordHasher()

_RUNTIME_SECRETS_LOCK = threading.Lock()
_RUNTIME_SECRETS: set[str] = set()
_RUNTIME_SECRETS_SORTED: tuple[str, ...] = ()

_DNS_EXECUTOR_LOCK = threading.Lock()
_DNS_EXECUTOR: ThreadPoolExecutor | None = None
_DNS_EXECUTOR_MAX_WORKERS = 4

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
    # Authorization header/kv/json forms (including Bearer/Basic/Token schemes)
    (
        re.compile(
            r"""(?i)(["']?authorization["']?\s*[:=]\s*["']?(?:bearer|basic|token)\s+)([^\s"',;}\]]+)""",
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
    # Session cookie value
    (
        re.compile(r"""(?i)(persiancraft_session=)([^;\s"']+)"""),
        rf"\1{_REDACTED}",
    ),
    # Sensitive URL query parameters (API keys, signatures, tokens)
    (
        re.compile(
            r"""(?i)([?&](?:key|api_key|token|sig|signature|x-amz-signature|x-amz-credential)=)([^&\s"']+)""",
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

# Explicitly blocked IP networks (in addition to ipaddress properties)
_BLOCKED_IPV4_NETS = (
    ipaddress.ip_network("0.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("224.0.0.0/4"),
    ipaddress.ip_network("240.0.0.0/4"),
)

_BLOCKED_IPV6_NETS = (
    ipaddress.ip_network("::/128"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
    ipaddress.ip_network("fec0::/10"),
    ipaddress.ip_network("ff00::/8"),
)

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


def register_runtime_secret(secret_value: str) -> None:
    """Register a runtime secret value so `redact_secrets` strips it everywhere."""
    global _RUNTIME_SECRETS_SORTED
    cleaned = secret_value.strip()
    if len(cleaned) >= 4:
        with _RUNTIME_SECRETS_LOCK:
            if cleaned not in _RUNTIME_SECRETS:
                _RUNTIME_SECRETS.add(cleaned)
                _RUNTIME_SECRETS_SORTED = tuple(
                    sorted(_RUNTIME_SECRETS, key=len, reverse=True)
                )


def clear_runtime_secrets() -> None:
    """Clear registered runtime secrets (primarily for test isolation)."""
    global _RUNTIME_SECRETS_SORTED
    with _RUNTIME_SECRETS_LOCK:
        _RUNTIME_SECRETS.clear()
        _RUNTIME_SECRETS_SORTED = ()


def redact_secrets(text: str) -> str:
    """Strip API keys, auth headers, bearer tokens, and registered runtime secrets."""
    if not text:
        return text

    result = text
    runtime_values = _RUNTIME_SECRETS_SORTED

    for secret_val in runtime_values:
        if secret_val in result:
            result = result.replace(secret_val, _REDACTED)

    for pattern, replacement in _SECRET_PATTERNS:
        result = pattern.sub(replacement, result)

    return result


_SENSITIVE_DICT_KEY_RE = re.compile(
    r"(?i)^(?:xi-api-key|x-(?:goog-)?api-key|authorization|api[_-]?key|.*secret.*|"
    r".*password.*|.*passwd.*|(?:access|refresh|session|auth|bearer|csrf)[_-]?token|"
    r"token|cookie|set-cookie)$"
)

_STANDARD_LOG_RECORD_ATTRS: frozenset[str] = frozenset(
    logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()
) | {"message", "asctime"}


def redact_value(value: Any) -> Any:
    """Recursively redact secrets from strings inside dicts, lists, and tuples."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        redacted: dict[Any, Any] = {}
        for k, v in value.items():
            clean_key = redact_secrets(k) if isinstance(k, str) else k
            if (
                isinstance(k, str)
                and _SENSITIVE_DICT_KEY_RE.match(k.strip())
                and isinstance(v, str)
                and v
            ):
                redacted[clean_key] = _REDACTED
            else:
                redacted[clean_key] = redact_value(v)
        return redacted
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_value(item) for item in value)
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
            record.args = tuple(redact_value(arg) for arg in record.args)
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
                formatted_exc = "".join(traceback.format_exception(*record.exc_info))
                record.exc_text = redact_secrets(formatted_exc)
            record.exc_info = None
        if record.exc_text:
            record.exc_text = redact_secrets(record.exc_text)
        if record.stack_info:
            record.stack_info = redact_secrets(record.stack_info)
        for key in list(record.__dict__.keys()):
            if key in _STANDARD_LOG_RECORD_ATTRS:
                continue
            val = record.__dict__[key]
            if _SENSITIVE_DICT_KEY_RE.match(key.strip()) and isinstance(val, str) and val:
                record.__dict__[key] = _REDACTED
            else:
                record.__dict__[key] = redact_value(val)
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
    if not isinstance(nonce, str) or not nonce or not isinstance(exp, (int, float)):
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

    When `secret` is provided, verifies the token HMAC first so unauthenticated callers
    cannot flood the revocation table with forged tokens.
    """
    if secret is not None and not _verify_token_hmac(token, secret):
        return
    extracted = _extract_token_nonce_and_exp(token)
    if extracted is None:
        return
    nonce, exp = extracted
    now = time.time()
    capped_exp = min(exp, now + _MAX_REVOCATION_TTL_SECONDS)
    if capped_exp <= now:
        return
    with _REVOKED_TOKENS_LOCK:
        store = _REVOCATION_STORE
    if store is not None and callable(getattr(store, "revoke_token", None)):
        store.revoke_token(nonce, capped_exp)
    with _REVOKED_TOKENS_LOCK:
        _prune_revoked_tokens_locked(now)
        if len(_REVOKED_TOKENS) >= _MAX_REVOKED_TOKENS and nonce not in _REVOKED_TOKENS:
            oldest_nonce = min(_REVOKED_TOKENS.items(), key=lambda item: item[1])[0]
            del _REVOKED_TOKENS[oldest_nonce]
        _REVOKED_TOKENS[nonce] = capped_exp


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
    if (
        store is not None
        and callable(getattr(store, "is_token_revoked", None))
        and bool(store.is_token_revoked(nonce, now))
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
    if not token or not secret or "." not in token:
        return None
    parts = token.split(".")
    if len(parts) != 2:
        return None
    payload_b64, sig_b64 = parts
    expected_sig = _b64url_encode(
        hmac.new(
            secret.encode("utf-8"),
            payload_b64.encode("ascii"),
            hashlib.sha256,
        ).digest()
    )
    if not hmac.compare_digest(expected_sig, sig_b64):
        return None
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


def _is_blocked_ip(ip_str: str) -> bool:
    ip_obj = ipaddress.ip_address(ip_str)
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped

    if (
        not ip_obj.is_global
        or ip_obj.is_loopback
        or ip_obj.is_private
        or ip_obj.is_link_local
        or ip_obj.is_unspecified
        or ip_obj.is_multicast
        or ip_obj.is_reserved
    ):
        return True

    if isinstance(ip_obj, ipaddress.IPv4Address):
        return any(ip_obj in net for net in _BLOCKED_IPV4_NETS)
    if ip_obj in ipaddress.ip_network("fec0::/10"):
        return True
    return any(ip_obj in net for net in _BLOCKED_IPV6_NETS)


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
            infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
            ips = [str(info[4][0]) for info in infos]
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


def validate_external_url(
    url: str,
    *,
    resolver: Callable[[str], Any] | None = None,
) -> str:
    """Validate that a URL is HTTPS and resolves strictly to public, non-internal IPs."""
    if not isinstance(url, str) or not url.strip():
        raise SecurityViolationError("URL must be a non-empty string")

    cleaned = url.strip()
    parsed = urlparse(cleaned)

    if parsed.scheme.lower() != "https":
        raise SecurityViolationError(f"Only https:// URLs are allowed (got '{parsed.scheme}')")

    if parsed.username is not None or parsed.password is not None:
        raise SecurityViolationError("Embedded credentials in URLs are forbidden")

    hostname = parsed.hostname
    if not hostname:
        raise SecurityViolationError("URL must contain a valid hostname")

    host_lower = hostname.lower().rstrip(".")
    if host_lower == "localhost" or host_lower.endswith(".localhost"):
        raise SecurityViolationError(f"Loopback hostname '{hostname}' is forbidden")

    try:
        port = parsed.port or 443
    except ValueError as exc:
        raise SecurityViolationError(f"Invalid URL port: {exc}") from exc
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
) -> dict[str, Any]:
    """Validate URL via SSRF guard once and pin the first verified public IP."""
    if not isinstance(url, str) or not url.strip():
        raise SecurityViolationError("URL must be a non-empty string")

    cleaned_pre = url.strip()
    parsed_pre = urlparse(cleaned_pre)
    try:
        pre_port = parsed_pre.port or 443
    except ValueError as exc:
        raise SecurityViolationError(f"Invalid URL port: {exc}") from exc

    captured_ips: list[str] = []

    def _capturing_resolver(host: str) -> list[str]:
        resolved_ips = _resolve_host_ips(host, pre_port, resolver)
        captured_ips.extend(resolved_ips)
        return resolved_ips

    cleaned = validate_external_url(url, resolver=_capturing_resolver)
    parsed = urlparse(cleaned)
    hostname = parsed.hostname
    if not hostname:
        raise SecurityViolationError("URL must contain a valid hostname")

    if not captured_ips:
        # Hostname was an IP literal already verified by validate_external_url.
        captured_ips.append(hostname)

    first_ip = captured_ips[0]
    try:
        ip_obj = ipaddress.ip_address(first_ip)
    except ValueError as exc:
        raise SecurityViolationError(f"Invalid pinned IP '{first_ip}'") from exc

    if _is_blocked_ip(str(ip_obj)):
        raise SecurityViolationError(
            f"SSRF blocked: host '{hostname}' resolved to restricted IP '{first_ip}'"
        )

    pinned_ip = f"[{ip_obj}]" if isinstance(ip_obj, ipaddress.IPv6Address) else str(ip_obj)
    explicit_port = parsed.port
    port = explicit_port or 443
    pinned_netloc = f"{pinned_ip}:{explicit_port}" if explicit_port is not None else pinned_ip
    pinned_url = urlunparse(
        (
            parsed.scheme.lower(),
            pinned_netloc,
            parsed.path,
            parsed.params,
            parsed.query,
            "",
        )
    )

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
        "pinned_url": pinned_url,
        "pinned_ip": pinned_ip,
        "hostname": hostname,
        "port": port,
        "host_header": host_header,
        "sni_hostname": ascii_sni,
    }


def _get_dns_executor() -> ThreadPoolExecutor:
    """Lazily initialize the dedicated bounded 4-thread DNS resolution pool."""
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
    """Shut down the dedicated DNS executor cleanly (idempotent)."""
    global _DNS_EXECUTOR
    with _DNS_EXECUTOR_LOCK:
        executor = _DNS_EXECUTOR
        _DNS_EXECUTOR = None
    if executor is not None:
        executor.shutdown(wait=wait, cancel_futures=True)


async def ssrf_safe_fetch(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    timeout: float = 15.0,
    max_bytes: int = 10 * 1024 * 1024,
    resolver: Callable[[str], Iterable[str]] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Fetch an external HTTPS URL with off-loop DNS pinning, SNI, no redirects, and size cap."""
    if max_bytes < 1:
        raise ValueError("max_bytes must be >= 1")
    if timeout <= 0:
        raise ValueError("timeout must be > 0")
    cleaned_method = method.strip().upper()
    if not cleaned_method:
        raise ValueError("HTTP method must be non-empty")

    # Offload potentially blocking DNS resolution onto a dedicated 4-thread executor.
    try:
        loop = asyncio.get_running_loop()
        dns_call = functools.partial(resolve_and_pin_external_url, url, resolver=resolver)
        pinned = await asyncio.wait_for(
            loop.run_in_executor(_get_dns_executor(), dns_call),
            timeout=timeout,
        )
    except TimeoutError as exc:
        raise SecurityViolationError(
            f"DNS resolution timed out after {timeout}s for '{redact_secrets(url)}'"
        ) from exc

    req_headers: dict[str, str] = {}
    if headers:
        for key, value in headers.items():
            lower_k = key.lower()
            if lower_k in {"host", "accept-encoding"}:
                continue
            req_headers[key] = value
    req_headers["Host"] = pinned["host_header"]
    # Disable automatic compression so decompression bombs cannot exceed max_bytes in memory.
    req_headers["Accept-Encoding"] = "identity"

    sni_value = str(pinned["sni_hostname"])

    async with (
        httpx.AsyncClient(
            follow_redirects=False,
            timeout=timeout,
            transport=transport,
            trust_env=False,
        ) as client,
        client.stream(
            method=cleaned_method,
            url=pinned["pinned_url"],
            headers=req_headers,
            extensions={"sni_hostname": sni_value},
        ) as resp,
    ):
        if 300 <= resp.status_code < 400:
            raise SecurityViolationError(
                f"SSRF blocked: redirect status {resp.status_code} is forbidden"
            )

        raw_encoding = (resp.headers.get("content-encoding") or "").strip().lower()
        if raw_encoding and raw_encoding != "identity":
            raise SecurityViolationError(
                f"Compressed Content-Encoding '{raw_encoding}' rejected to prevent "
                "unbounded decompression beyond max_bytes"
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

        # Stream raw wire bytes so httpx never inflates compressed streams before cap checks.
        buf = bytearray()
        if resp.is_stream_consumed:
            raw_bytes = resp.content
            if len(raw_bytes) > max_bytes:
                raise SecurityViolationError(
                    f"Response body exceeded max_bytes limit ({max_bytes} bytes)"
                )
            buf.extend(raw_bytes)
        else:
            async for chunk in resp.aiter_raw():
                if len(buf) + len(chunk) > max_bytes:
                    raise SecurityViolationError(
                        f"Response body exceeded max_bytes limit ({max_bytes} bytes)"
                    )
                buf.extend(chunk)

        return {
            "status_code": resp.status_code,
            "headers": dict(resp.headers),
            "content": bytes(buf),
            "pinned_ip": pinned["pinned_ip"],
            "original_host": pinned["hostname"],
            "url": pinned["original_url"],
        }


def has_spoofed_line_breaks(text: str) -> bool:
    """Return True if text contains Unicode UTS #55 line-break spoofing characters."""
    if not isinstance(text, str):
        raise SecurityViolationError("Text must be a string")
    return any(ord(ch) in LINE_BREAK_SPOOF_CODEPOINTS for ch in text)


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
    if data.startswith(b"ID3") or (len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return ("mp3", "audio/mpeg")
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return ("mp4", "video/mp4")

    # SVG detection: UTF-8 text containing an <svg root element
    sample = data[:4096].lstrip(b"\xef\xbb\xbf \t\r\n")
    lower_sample = sample.lower()
    if lower_sample.startswith(b"<svg") or (
        (lower_sample.startswith(b"<?xml") or lower_sample.startswith(b"<!doctype svg"))
        and b"<svg" in lower_sample
    ):
        return ("svg", "image/svg+xml")

    return None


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
        or filename.startswith(".")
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
