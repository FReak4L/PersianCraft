"""Security primitives: secret redaction, Argon2id auth, HMAC sessions/CSRF, SSRF, and uploads."""

from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import logging
import re
import secrets
import socket
import threading
import time
import unicodedata
import uuid
from collections.abc import Callable, Iterable
from typing import Any
from urllib.parse import urlparse

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError


class SecurityViolationError(Exception):
    """Raised when an input, URL, or uploaded payload violates security invariants."""


_PASSWORD_HASHER = PasswordHasher()

_RUNTIME_SECRETS_LOCK = threading.Lock()
_RUNTIME_SECRETS: set[str] = set()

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
    # ElevenLabs / OpenAI-style key prefixes
    (
        re.compile(r"\bsk_[A-Za-z0-9_-]+"),
        _REDACTED,
    ),
    (
        re.compile(r"\bel_[A-Za-z0-9_-]+"),
        _REDACTED,
    ),
)

# HTML script/style blocks and tags
_SCRIPT_STYLE_BLOCK_RE = re.compile(
    r"(?is)<(script|style)\b[^>]*>.*?</\1\s*>",
)
_HTML_TAG_RE = re.compile(r"<[^>]+>")

# BiDi override / isolate spoofing characters (explicitly NOT including Persian ZWNJ U+200C)
_BIDI_OVERRIDE_CODEPOINTS: frozenset[int] = frozenset(
    list(range(0x202A, 0x202F)) + list(range(0x2066, 0x206A))
)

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
    ipaddress.ip_network("ff00::/8"),
)

# Dangerous SVG constructs (XSS / SSRF / XXE)
_SVG_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("script tag", re.compile(r"(?i)<\s*script\b")),
    ("javascript URI", re.compile(r"(?i)javascript\s*:")),
    ("inline event handler", re.compile(r"(?i)\bon[a-z]+\s*=")),
    ("foreignObject tag", re.compile(r"(?i)<\s*foreignobject\b")),
    ("external xlink:href", re.compile(r"""(?i)xlink:href\s*=\s*["']?\s*(?:https?:|//)""")),
    ("external href", re.compile(r"""(?i)\bhref\s*=\s*["']?\s*(?:https?:|//)""")),
    ("iframe tag", re.compile(r"(?i)<\s*iframe\b")),
    ("XML entity declaration", re.compile(r"(?i)<!\s*entity\b")),
)


def register_runtime_secret(secret_value: str) -> None:
    """Register a runtime secret value so `redact_secrets` strips it everywhere."""
    cleaned = secret_value.strip()
    if len(cleaned) >= 4:
        with _RUNTIME_SECRETS_LOCK:
            _RUNTIME_SECRETS.add(cleaned)


def clear_runtime_secrets() -> None:
    """Clear registered runtime secrets (primarily for test isolation)."""
    with _RUNTIME_SECRETS_LOCK:
        _RUNTIME_SECRETS.clear()


def redact_secrets(text: str) -> str:
    """Strip API keys, auth headers, bearer tokens, and registered runtime secrets."""
    if not text:
        return text

    result = text
    with _RUNTIME_SECRETS_LOCK:
        runtime_values = sorted(_RUNTIME_SECRETS, key=len, reverse=True)

    for secret_val in runtime_values:
        if secret_val in result:
            result = result.replace(secret_val, _REDACTED)

    for pattern, replacement in _SECRET_PATTERNS:
        result = pattern.sub(replacement, result)

    return result


class SecretRedactingFilter(logging.Filter):
    """Logging filter that scrubs secrets from log messages, args, and exception text."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        record.msg = redact_secrets(rendered)
        record.args = None
        if record.exc_text:
            record.exc_text = redact_secrets(record.exc_text)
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


def verify_session_token(token: str, secret: str) -> str | None:
    """Verify HMAC-SHA256 signature and expiry; return username or None."""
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
        ip_obj.is_loopback
        or ip_obj.is_private
        or ip_obj.is_link_local
        or ip_obj.is_unspecified
        or ip_obj.is_multicast
        or ip_obj.is_reserved
    ):
        return True

    if isinstance(ip_obj, ipaddress.IPv4Address):
        return any(ip_obj in net for net in _BLOCKED_IPV4_NETS)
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

    port = parsed.port or 443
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


def sanitize_script_text(text: str, max_chars: int = 2500) -> str:
    """Strip HTML, control chars, and BiDi overrides while keeping Persian ZWNJ and newlines."""
    if not isinstance(text, str):
        raise SecurityViolationError("Script text must be a string")
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")

    # Normalize CRLF/CR to LF
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")

    # Remove script/style blocks first, then any remaining HTML tags
    cleaned = _SCRIPT_STYLE_BLOCK_RE.sub("", cleaned)
    cleaned = _HTML_TAG_RE.sub("", cleaned)

    # Filter out control characters (except \n) and BiDi override chars, preserving ZWNJ (U+200C)
    out_chars: list[str] = []
    for ch in cleaned:
        cp = ord(ch)
        if cp == 0x200C:
            out_chars.append(ch)
            continue
        if cp in _BIDI_OVERRIDE_CODEPOINTS:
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
    """Reject SVG files containing active scripting, event handlers, or external embeds."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SecurityViolationError("SVG upload must be valid UTF-8") from exc

    for label, pattern in _SVG_FORBIDDEN_PATTERNS:
        if pattern.search(text):
            raise SecurityViolationError(f"Unsafe SVG rejected: contains forbidden {label}")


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
