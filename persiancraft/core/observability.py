"""Low-RAM (<30 MiB) structured JSON logging, contextvars, and Prometheus 0.0.4 metrics."""

from __future__ import annotations

import ipaddress
import json
import logging
import math
import re
import sys
import threading
import uuid
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any, TextIO

from persiancraft.core.security import SecretRedactingFilter, redact_secrets, redact_value

_LOG_CONTEXT: ContextVar[dict[str, Any] | None] = ContextVar(
    "persiancraft_log_context",
    default=None,
)

_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_EXTRA_SENSITIVE_KEY_RE = re.compile(
    r"(?i)(?:^|[_-])(?:xi[_-]?api[_-]?key|x[_-]?api[_-]?key|api[_-]?key|"
    r"authorization|secret|password|passwd|token|cookie)(?:$|[_-])"
)
_REDACTED = "[REDACTED]"
_RESERVED_CORE_KEYS: frozenset[str] = frozenset({"ts", "level", "logger", "event"})
_STANDARD_LOG_RECORD_ATTRS: frozenset[str] = frozenset(
    logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()
) | {"message", "asctime", "_persiancraft_fields"}

_ALLOWED_HTTP_METHODS: frozenset[str] = frozenset(
    {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}
)
HTTP_DURATION_BUCKETS: tuple[float, ...] = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
)
_MAX_PATH_TEMPLATES = 128
_MAX_LABEL_KEYS = 64


def _utc_iso_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _redact_structured_value(value: Any) -> Any:
    """Recursively redact secrets and sensitive key names from structured log payloads."""
    scrubbed = redact_value(value)
    if isinstance(scrubbed, dict):
        cleaned: dict[str, Any] = {}
        for raw_k, raw_v in scrubbed.items():
            key_str = redact_secrets(str(raw_k))
            if _EXTRA_SENSITIVE_KEY_RE.search(key_str) and raw_v not in (None, ""):
                cleaned[key_str] = _REDACTED
            else:
                cleaned[key_str] = _redact_structured_value(raw_v)
        return cleaned
    if isinstance(scrubbed, list):
        return [_redact_structured_value(item) for item in scrubbed]
    if isinstance(scrubbed, tuple):
        return tuple(_redact_structured_value(item) for item in scrubbed)
    return scrubbed


def bind_log_context(**kwargs: Any) -> dict[str, Any]:
    """Bind redacted key-value fields into the current async/thread log context."""
    current = dict(_LOG_CONTEXT.get() or {})
    if kwargs:
        scrubbed = _redact_structured_value(kwargs)
        if isinstance(scrubbed, dict):
            current.update(scrubbed)
    _LOG_CONTEXT.set(current)
    return dict(current)


def clear_log_context() -> None:
    """Clear all contextvars log bindings for the current execution context."""
    _LOG_CONTEXT.set(None)


def get_log_context() -> dict[str, Any]:
    """Return a shallow copy of the current contextvars log bindings."""
    return dict(_LOG_CONTEXT.get() or {})


def validate_or_generate_request_id(header_value: str | None) -> str:
    """Accept a safe, log-safe X-Request-Id matching ^[A-Za-z0-9._-]{1,64}$ or generate a hex ID.

    Caller-supplied values that match a secret-redaction pattern are replaced with a
    fresh server-generated hex ID so the echoed ``X-Request-Id`` header and bound log
    ``request_id`` always agree without weakening secret redaction.
    """
    if isinstance(header_value, str):
        candidate = header_value.strip()
        if _REQUEST_ID_RE.fullmatch(candidate) and redact_secrets(candidate) == candidate:
            return candidate
    return uuid.uuid4().hex[:16]


class JsonLogFormatter(logging.Formatter):
    """Formats every LogRecord as a single compact UTF-8 JSON line with secret redaction."""

    def format(self, record: logging.LogRecord) -> str:
        try:
            raw_event = record.getMessage()
        except Exception:
            raw_event = str(record.msg)

        ts = datetime.fromtimestamp(record.created, tz=UTC).isoformat().replace("+00:00", "Z")
        payload: dict[str, Any] = {
            "ts": ts,
            "level": record.levelname,
            "logger": record.name,
            "event": redact_secrets(raw_event),
        }

        merged_fields: dict[str, Any] = get_log_context()

        explicit_fields = getattr(record, "_persiancraft_fields", None)
        if isinstance(explicit_fields, dict):
            merged_fields.update(explicit_fields)

        for key, val in record.__dict__.items():
            if key in _STANDARD_LOG_RECORD_ATTRS or key.startswith("_"):
                continue
            merged_fields[key] = val

        redacted_fields = _redact_structured_value(merged_fields)
        if isinstance(redacted_fields, dict):
            for key, val in redacted_fields.items():
                if key not in _RESERVED_CORE_KEYS:
                    payload[key] = val

        if record.exc_info:
            payload["exception"] = redact_secrets(self.formatException(record.exc_info))
        elif record.exc_text:
            payload["exception"] = redact_secrets(record.exc_text)

        if record.stack_info:
            payload["stack"] = redact_secrets(self.formatStack(record.stack_info))

        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str)


class _StructuredJsonHandler(logging.StreamHandler[TextIO]):
    """Marker StreamHandler subclass for deduplicating PersianCraft JSON handlers."""

    _persiancraft_structured: bool = True


def configure_structured_logging(
    level: int = logging.INFO,
    stream: TextIO | None = None,
    *,
    propagate: bool | None = None,
) -> logging.Logger:
    """Configure the `persiancraft` logger with JSON formatting and SecretRedactingFilter.

    Disables root propagation when a dedicated `stream` or explicit `propagate=False` is given,
    preventing duplicate emission while preserving root-handler compatibility for default callers.
    """
    logger = logging.getLogger("persiancraft")
    logger.setLevel(level)
    if propagate is not None:
        logger.propagate = propagate
    elif stream is not None:
        logger.propagate = False

    for existing in list(logger.handlers):
        if isinstance(existing, _StructuredJsonHandler) or getattr(
            existing, "_persiancraft_structured", False
        ):
            logger.removeHandler(existing)

    handler = _StructuredJsonHandler(stream if stream is not None else sys.stderr)
    handler.setLevel(level)
    handler.setFormatter(JsonLogFormatter())
    handler.addFilter(SecretRedactingFilter())
    logger.addHandler(handler)

    if not any(isinstance(flt, SecretRedactingFilter) for flt in logger.filters):
        logger.addFilter(SecretRedactingFilter())

    return logger


def ensure_structured_logging(
    level: int = logging.INFO,
    stream: TextIO | None = None,
    *,
    propagate: bool | None = None,
) -> logging.Logger:
    """Install structured JSON logging once without replacing an active handler."""
    logger = logging.getLogger("persiancraft")
    has_structured = any(
        isinstance(h, _StructuredJsonHandler) or getattr(h, "_persiancraft_structured", False)
        for h in logger.handlers
    )
    if has_structured:
        if propagate is not None:
            logger.propagate = propagate
        return logger
    return configure_structured_logging(level=level, stream=stream, propagate=propagate)


def log_structured_event(
    logger: logging.Logger,
    level: int,
    event: str,
    **fields: Any,
) -> dict[str, Any]:
    """Emit a redacted structured JSON log event merging current contextvars and return it."""
    redacted_event = redact_secrets(event)
    merged: dict[str, Any] = get_log_context()
    merged.update(fields)
    redacted_fields = _redact_structured_value(merged)
    safe_fields: dict[str, Any] = (
        {k: v for k, v in redacted_fields.items() if k not in _RESERVED_CORE_KEYS}
        if isinstance(redacted_fields, dict)
        else {}
    )

    record_payload: dict[str, Any] = {
        "ts": _utc_iso_now(),
        "level": logging.getLevelName(level),
        "logger": logger.name,
        "event": redacted_event,
        **safe_fields,
    }
    logger.log(level, redacted_event, extra={"_persiancraft_fields": safe_fields})
    return record_payload


def _escape_prom_label(value: str) -> str:
    return (
        value.replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace("\r", "")
        .replace('"', '\\"')
    )


def _status_class(status_code: int) -> str:
    if 100 <= status_code <= 599:
        return f"{status_code // 100}xx"
    return "other"


def _normalize_method(method: str) -> str:
    upper = method.strip().upper()
    return upper if upper in _ALLOWED_HTTP_METHODS else "OTHER"


def _normalize_path_template(path_template: str) -> str:
    cleaned = path_template.strip().split("?", 1)[0]
    if not cleaned:
        return "unmatched"
    return cleaned[:128]


def _normalize_label_token(value: str, fallback: str = "unknown") -> str:
    cleaned = value.strip().lower()[:64]
    return cleaned if cleaned else fallback


class MetricsRegistry:
    """Thread-safe lightweight Prometheus 0.0.4 metrics registry (<30 MiB footprint)."""

    def __init__(self, buckets: tuple[float, ...] = HTTP_DURATION_BUCKETS) -> None:
        self._lock = threading.Lock()
        self._buckets: tuple[float, ...] = tuple(sorted(buckets))
        self._http_requests: dict[tuple[str, str, str], int] = {}
        self._known_paths: set[str] = set()
        self._duration_bucket_counts: list[int] = [0] * (len(self._buckets) + 1)
        self._duration_sum: float = 0.0
        self._duration_count: int = 0
        self._active_requests: int = 0
        self._credits_reserved: dict[str, int] = {}
        self._jobs: dict[str, int] = {}

    @property
    def active_requests(self) -> int:
        with self._lock:
            return self._active_requests

    def inc_active_requests(self) -> int:
        with self._lock:
            self._active_requests += 1
            return self._active_requests

    def dec_active_requests(self) -> int:
        with self._lock:
            self._active_requests = max(0, self._active_requests - 1)
            return self._active_requests

    def record_http_request(
        self,
        *,
        method: str,
        path_template: str,
        status_code: int,
        duration_seconds: float,
    ) -> None:
        norm_method = _normalize_method(method)
        norm_path = _normalize_path_template(path_template)
        norm_status = _status_class(status_code)
        dur = duration_seconds if math.isfinite(duration_seconds) and duration_seconds >= 0 else 0.0

        with self._lock:
            if norm_path not in self._known_paths:
                if len(self._known_paths) < _MAX_PATH_TEMPLATES:
                    self._known_paths.add(norm_path)
                else:
                    norm_path = "overflow"

            key = (norm_method, norm_path, norm_status)
            self._http_requests[key] = self._http_requests.get(key, 0) + 1

            for idx, upper_bound in enumerate(self._buckets):
                if dur <= upper_bound:
                    self._duration_bucket_counts[idx] += 1
            self._duration_bucket_counts[-1] += 1
            self._duration_sum += dur
            self._duration_count += 1

    def record_credits_reserved(self, provider: str, amount: int = 1) -> None:
        if amount < 0:
            raise ValueError("amount must be >= 0")
        norm_provider = _normalize_label_token(provider, fallback="unknown")
        with self._lock:
            if norm_provider not in self._credits_reserved and (
                len(self._credits_reserved) >= _MAX_LABEL_KEYS
            ):
                norm_provider = "other"
            self._credits_reserved[norm_provider] = (
                self._credits_reserved.get(norm_provider, 0) + amount
            )

    def record_job(self, status: str, count: int = 1) -> None:
        if count < 0:
            raise ValueError("count must be >= 0")
        norm_status = _normalize_label_token(status, fallback="unknown")
        with self._lock:
            if norm_status not in self._jobs and len(self._jobs) >= _MAX_LABEL_KEYS:
                norm_status = "other"
            self._jobs[norm_status] = self._jobs.get(norm_status, 0) + count

    def render_prometheus(self) -> str:
        """Render all metrics in strict Prometheus text exposition format 0.0.4."""
        with self._lock:
            http_items = sorted(self._http_requests.items())
            bucket_counts = list(self._duration_bucket_counts)
            duration_sum = self._duration_sum
            duration_count = self._duration_count
            active_requests = self._active_requests
            credit_items = sorted(self._credits_reserved.items())
            job_items = sorted(self._jobs.items())

        lines: list[str] = [
            "# HELP persiancraft_http_requests_total Total HTTP requests handled.",
            "# TYPE persiancraft_http_requests_total counter",
        ]
        for (method, path_tpl, status_cls), count in http_items:
            m_esc = _escape_prom_label(method)
            p_esc = _escape_prom_label(path_tpl)
            s_esc = _escape_prom_label(status_cls)
            lines.append(
                f'persiancraft_http_requests_total{{method="{m_esc}",'
                f'path_template="{p_esc}",status_class="{s_esc}"}} {count}'
            )

        lines.extend(
            [
                "# HELP persiancraft_http_request_duration_seconds "
                "HTTP request duration in seconds.",
                "# TYPE persiancraft_http_request_duration_seconds histogram",
            ]
        )
        for idx, upper_bound in enumerate(self._buckets):
            lines.append(
                f'persiancraft_http_request_duration_seconds_bucket{{le="{upper_bound}"}} '
                f"{bucket_counts[idx]}"
            )
        lines.append(
            f'persiancraft_http_request_duration_seconds_bucket{{le="+Inf"}} {bucket_counts[-1]}'
        )
        lines.append(f"persiancraft_http_request_duration_seconds_sum {duration_sum:.6f}")
        lines.append(f"persiancraft_http_request_duration_seconds_count {duration_count}")

        lines.extend(
            [
                "# HELP persiancraft_active_requests Currently in-flight HTTP requests.",
                "# TYPE persiancraft_active_requests gauge",
                f"persiancraft_active_requests {active_requests}",
                "# HELP persiancraft_credits_reserved_total Total credits reserved by provider.",
                "# TYPE persiancraft_credits_reserved_total counter",
            ]
        )
        for provider, total in credit_items:
            lines.append(
                f'persiancraft_credits_reserved_total{{provider="{_escape_prom_label(provider)}"}} '
                f"{total}"
            )

        lines.extend(
            [
                "# HELP persiancraft_jobs_total Total pipeline jobs by status.",
                "# TYPE persiancraft_jobs_total counter",
            ]
        )
        for status, total in job_items:
            lines.append(
                f'persiancraft_jobs_total{{status="{_escape_prom_label(status)}"}} {total}'
            )

        return "\n".join(lines) + "\n"


def _is_strict_loopback_host(host: str | None, *, allow_testclient: bool) -> bool:
    if not isinstance(host, str):
        return False
    cleaned = host.strip()
    if not cleaned or any(ch.isspace() or ch == "," for ch in cleaned):
        return False

    lower = cleaned.lower()
    if lower == "localhost":
        return True
    if allow_testclient and lower == "testclient":
        return True

    candidate = cleaned[1:-1] if cleaned.startswith("[") and cleaned.endswith("]") else cleaned
    try:
        ip_obj = ipaddress.ip_address(candidate)
    except ValueError:
        return False

    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return ip_obj.ipv4_mapped.is_loopback
    return ip_obj.is_loopback


def is_loopback_host(host: str | None) -> bool:
    """Return True ONLY for strict loopback hosts (127.0.0.0/8, ::1, localhost)."""
    return _is_strict_loopback_host(host, allow_testclient=False)


def is_loopback_client(host: str | None) -> bool:
    """Return True ONLY for 127.0.0.1/loopback IPs, ::1, localhost, or FastAPI testclient."""
    return _is_strict_loopback_host(host, allow_testclient=True)


def is_loopback_request_allowed(
    client_host: str | None,
    *,
    x_forwarded_for: str | None = None,
    x_real_ip: str | None = None,
) -> bool:
    """Enforce loopback client access and reject non-loopback or spoofed forwarding headers."""
    if not is_loopback_client(client_host):
        return False

    if x_forwarded_for is not None and x_forwarded_for.strip():
        hops = [part.strip() for part in x_forwarded_for.split(",")]
        if not hops or any(
            not _is_strict_loopback_host(hop, allow_testclient=False) for hop in hops
        ):
            return False

    return not (
        x_real_ip is not None
        and x_real_ip.strip()
        and not _is_strict_loopback_host(x_real_ip, allow_testclient=False)
    )
