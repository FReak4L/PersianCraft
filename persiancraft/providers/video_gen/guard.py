"""Isolated SSRF-pinned streaming CDN downloader (zero httpcore, zero container pool reuse)."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import hashlib
import os
import uuid
from collections.abc import Awaitable, Callable, Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx

from persiancraft.core import security as security_mod
from persiancraft.core.security import (
    SecurityViolationError,
    detect_media_container,
    redact_secrets,
    resolve_and_pin_external_url,
    sanitize_exception_message,
)
from persiancraft.providers.video_gen.resilience import interruptible_sleep

_HTTPS_ONLY_PORTS: frozenset[int] = frozenset({443})
DEFAULT_MAX_DOWNLOAD_BYTES: int = 50 * 1024 * 1024  # 50 MiB
DEFAULT_MAX_REDIRECTS: int = 3
DEFAULT_DOWNLOAD_TOTAL_TIMEOUT_S: float = 180.0
DEFAULT_DOWNLOAD_READ_TIMEOUT_S: float = 30.0
DEFAULT_DOWNLOAD_CONNECT_TIMEOUT_S: float = 5.0
_CDN_RETRY_BACKOFFS_S: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)
_TRANSIENT_CDN_STATUS_CODES: frozenset[int] = frozenset({408, 429, 500, 502, 503, 504})
_CONTAINER_SNIFF_HEAD_BYTES: int = 4112  # _MAX_CONTAINER_HEADER_BYTES (4096) + 16


class VideoDownloadError(RuntimeError):
    """Raised when an external video CDN download fails after validation."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _build_isolated_cdn_client(
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    connect_timeout_s: float = DEFAULT_DOWNLOAD_CONNECT_TIMEOUT_S,
    read_timeout_s: float = DEFAULT_DOWNLOAD_READ_TIMEOUT_S,
) -> httpx.AsyncClient:
    """Create a dedicated, trust_env=False, zero-keepalive httpx.AsyncClient for CDN fetches.

    NEVER reuses StudioContainer.http_client (which enables trust_env & keepalive pools).
    """
    return httpx.AsyncClient(
        trust_env=False,
        follow_redirects=False,
        limits=httpx.Limits(max_keepalive_connections=0, max_connections=2),
        timeout=httpx.Timeout(
            connect=connect_timeout_s,
            read=read_timeout_s,
            write=15.0,
            pool=connect_timeout_s,
        ),
        transport=transport,
    )


async def download_video_ssrf_safe(
    url: str,
    target_path: Path,
    *,
    max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
    max_redirects: int = DEFAULT_MAX_REDIRECTS,
    total_timeout_s: float = DEFAULT_DOWNLOAD_TOTAL_TIMEOUT_S,
    read_timeout_s: float = DEFAULT_DOWNLOAD_READ_TIMEOUT_S,
    resolver: Callable[[str], Iterable[str]] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    shutdown_event: asyncio.Event | None = None,
    _client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Stream-download an external video with DNS pinning, redirect re-pinning, and container sniff.

    - Strictly enforces HTTPS port 443, <= 3 redirects resolved against original URLs,
      no auth/cookie headers, non-compressed identity transfer, <= 50 MiB cap, 180s deadline.
    - Computes streaming SHA-256 and sniffs container from in-memory header bytes in one pass
      (zero disk re-read / re-hash, NEVER spawns ffprobe/ffmpeg).
    """
    if max_bytes < 1:
        raise ValueError("max_bytes must be >= 1")
    if max_redirects < 0:
        raise ValueError("max_redirects must be >= 0")
    if total_timeout_s <= 0:
        raise ValueError("total_timeout_s must be > 0")

    dest = Path(target_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.parent / f".{dest.name}.{uuid.uuid4().hex}.part"

    current_original_url = url.strip()
    if not current_original_url:
        raise SecurityViolationError("Download URL must be non-empty")

    client_cm = (
        contextlib.nullcontext(_client)
        if _client is not None
        else _build_isolated_cdn_client(
            transport=transport,
            read_timeout_s=read_timeout_s,
        )
    )

    try:
        async with asyncio.timeout(total_timeout_s), client_cm as client:
            loop = asyncio.get_running_loop()
            for hop in range(max_redirects + 1):
                if shutdown_event is not None and shutdown_event.is_set():
                    raise VideoDownloadError("Download aborted due to server shutdown")

                if (
                    resolver is None
                    and resolve_and_pin_external_url is security_mod.resolve_and_pin_external_url
                ):
                    pinned = await security_mod._resolve_and_pin_external_url_async(
                        current_original_url,
                        resolver=None,
                        allowed_ports=_HTTPS_ONLY_PORTS,
                    )
                else:
                    pin_fn = functools.partial(
                        resolve_and_pin_external_url,
                        current_original_url,
                        resolver=resolver,
                        allowed_ports=_HTTPS_ONLY_PORTS,
                    )
                    pinned = await loop.run_in_executor(
                        security_mod._get_dns_executor(),
                        pin_fn,
                    )

                # Strip ALL auth/cookie/provider headers; send only pinned Host & identity encoding
                req_headers = {
                    "Host": str(pinned["host_header"]),
                    "Accept-Encoding": "identity",
                }
                sni_hostname = str(pinned["sni_hostname"])
                raw_candidates = pinned.get("pinned_candidates")
                candidates: list[dict[str, str]] = (
                    list(raw_candidates)
                    if isinstance(raw_candidates, list) and raw_candidates
                    else [{"pinned_url": str(pinned["pinned_url"])}]
                )

                redirected = False
                for cand_idx, candidate in enumerate(candidates):
                    cand_url = str(candidate["pinned_url"])
                    has_next_cand = cand_idx + 1 < len(candidates)
                    headers_received = False
                    # Never carry CDN cookies across redirect hops or candidate retries (CWE-201).
                    client.cookies.clear()
                    try:
                        async with client.stream(
                            method="GET",
                            url=cand_url,
                            headers=req_headers,
                            extensions={"sni_hostname": sni_hostname},
                        ) as resp:
                            headers_received = True
                            if 300 <= resp.status_code < 400:
                                if hop >= max_redirects:
                                    raise SecurityViolationError(
                                        "SSRF blocked: exceeded max redirect hops "
                                        f"({max_redirects})"
                                    )
                                location = (resp.headers.get("location") or "").strip()
                                if not location:
                                    raise SecurityViolationError(
                                        "SSRF blocked: redirect response missing Location header"
                                    )
                                # Always resolve against original URL (NEVER against pinned IP URL)
                                next_url = urljoin(current_original_url, location)
                                if urlparse(next_url).scheme.lower() != "https":
                                    raise SecurityViolationError(
                                        "SSRF blocked: redirect downgraded scheme for "
                                        f"'{redact_secrets(next_url)}'"
                                    )
                                current_original_url = next_url
                                redirected = True
                                break

                            if resp.status_code != 200:
                                raise VideoDownloadError(
                                    f"CDN download failed with HTTP {resp.status_code} for "
                                    f"'{redact_secrets(current_original_url)}'",
                                    status_code=resp.status_code,
                                )

                            raw_encoding = (
                                (resp.headers.get("content-encoding") or "").strip().lower()
                            )
                            if raw_encoding and raw_encoding != "identity":
                                raise SecurityViolationError(
                                    f"Compressed Content-Encoding '{raw_encoding}' rejected on "
                                    "CDN download"
                                )

                            cl_raw = resp.headers.get("content-length")
                            if cl_raw is not None:
                                try:
                                    declared = int(cl_raw.strip())
                                except ValueError:
                                    declared = -1
                                if declared > max_bytes:
                                    raise SecurityViolationError(
                                        f"CDN Content-Length ({declared}) exceeds "
                                        f"max_bytes ({max_bytes})"
                                    )

                            hasher = hashlib.sha256()
                            head_buf = bytearray()
                            written = 0
                            with part_path.open("wb") as fh:
                                if resp.is_stream_consumed:
                                    raw_bytes = resp.content
                                    if len(raw_bytes) > max_bytes:
                                        raise SecurityViolationError(
                                            f"CDN response exceeded max_bytes ({max_bytes})"
                                        )
                                    fh.write(raw_bytes)
                                    hasher.update(raw_bytes)
                                    head_buf.extend(raw_bytes[:_CONTAINER_SNIFF_HEAD_BYTES])
                                    written = len(raw_bytes)
                                else:
                                    async for chunk in resp.aiter_raw(65536):
                                        if shutdown_event is not None and shutdown_event.is_set():
                                            raise VideoDownloadError(
                                                "Download aborted during shutdown"
                                            )
                                        written += len(chunk)
                                        if written > max_bytes:
                                            raise SecurityViolationError(
                                                f"CDN stream exceeded max_bytes ({max_bytes})"
                                            )
                                        fh.write(chunk)
                                        hasher.update(chunk)
                                        if len(head_buf) < _CONTAINER_SNIFF_HEAD_BYTES:
                                            remaining_head = _CONTAINER_SNIFF_HEAD_BYTES - len(
                                                head_buf
                                            )
                                            head_buf.extend(chunk[:remaining_head])

                            if written == 0:
                                raise SecurityViolationError("CDN response body was empty")

                            container_fmt = detect_media_container(bytes(head_buf))
                            os.replace(part_path, dest)
                            return {
                                "path": dest,
                                "bytes": written,
                                "sha256": hasher.hexdigest(),
                                "container": container_fmt,
                                "final_url": redact_secrets(current_original_url),
                                "redirects": hop,
                            }
                    except (httpx.ConnectError, httpx.ConnectTimeout, OSError):
                        if not headers_received and has_next_cand:
                            continue
                        raise

                if redirected:
                    continue
                raise SecurityViolationError(
                    "No reachable pinned IP candidates for "
                    f"'{redact_secrets(current_original_url)}'"
                )

            raise SecurityViolationError("Redirect loop exhausted without 200 response")
    except BaseException:
        part_path.unlink(missing_ok=True)
        raise


async def download_video_with_expiry_retry(
    url: str,
    target_path: Path,
    *,
    download_url_expires_at: str | None = None,
    max_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
    total_timeout_s: float = DEFAULT_DOWNLOAD_TOTAL_TIMEOUT_S,
    resolver: Callable[[str], Iterable[str]] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    shutdown_event: asyncio.Event | None = None,
    backoffs_s: tuple[float, ...] = _CDN_RETRY_BACKOFFS_S,
    heartbeat_lease: Callable[[], Awaitable[bool]] | None = None,
    heartbeat_interval_s: float = 30.0,
) -> dict[str, Any]:
    """Retry transient CDN GET failures under ONE outer deadline & ONE isolated AsyncClient."""
    if total_timeout_s <= 0:
        raise ValueError("total_timeout_s must be > 0")
    if heartbeat_interval_s <= 0:
        raise ValueError("heartbeat_interval_s must be > 0")

    expires_dt: datetime | None = None
    if download_url_expires_at:
        try:
            expires_dt = datetime.fromisoformat(download_url_expires_at)
            if expires_dt.tzinfo is None:
                expires_dt = expires_dt.replace(tzinfo=UTC)
        except ValueError:
            expires_dt = None

    loop = asyncio.get_running_loop()
    deadline = loop.time() + total_timeout_s

    async def _download_loop(dest_path: Path) -> dict[str, Any]:
        last_exc: Exception | None = None
        async with _build_isolated_cdn_client(transport=transport) as shared_cdn_client:
            for attempt in range(len(backoffs_s) + 1):
                remaining = deadline - loop.time()
                if remaining <= 0:
                    raise TimeoutError(
                        f"CDN download exceeded total_timeout_s ({total_timeout_s}s)"
                    )
                if attempt > 0 and expires_dt is not None:
                    safe_deadline = expires_dt - timedelta(seconds=30)
                    if datetime.now(UTC) >= safe_deadline:
                        break
                try:
                    return await download_video_ssrf_safe(
                        url,
                        dest_path,
                        max_bytes=max_bytes,
                        total_timeout_s=remaining,
                        resolver=resolver,
                        transport=transport,
                        shutdown_event=shutdown_event,
                        _client=shared_cdn_client,
                    )
                except SecurityViolationError:
                    raise
                except VideoDownloadError as exc:
                    last_exc = exc
                    if (
                        exc.status_code is not None
                        and exc.status_code not in _TRANSIENT_CDN_STATUS_CODES
                    ):
                        raise
                    if attempt >= len(backoffs_s):
                        break
                    remaining_after = deadline - loop.time()
                    if remaining_after <= 0:
                        raise TimeoutError(
                            f"CDN download exceeded total_timeout_s ({total_timeout_s}s)"
                        ) from exc
                    sleep_s = backoffs_s[attempt]
                    if expires_dt is not None:
                        safe_deadline = expires_dt - timedelta(seconds=30)
                        if datetime.now(UTC) + timedelta(seconds=sleep_s) >= safe_deadline:
                            break
                    interrupted = await interruptible_sleep(
                        min(sleep_s, remaining_after),
                        shutdown_event=shutdown_event,
                    )
                    if interrupted:
                        break
                except (httpx.HTTPError, TimeoutError, OSError) as exc:
                    last_exc = exc
                    remaining_after = deadline - loop.time()
                    if remaining_after <= 0:
                        raise TimeoutError(
                            f"CDN download exceeded total_timeout_s ({total_timeout_s}s)"
                        ) from exc
                    if attempt >= len(backoffs_s):
                        break
                    sleep_s = backoffs_s[attempt]
                    if expires_dt is not None:
                        safe_deadline = expires_dt - timedelta(seconds=30)
                        if datetime.now(UTC) + timedelta(seconds=sleep_s) >= safe_deadline:
                            break
                    interrupted = await interruptible_sleep(
                        min(sleep_s, remaining_after),
                        shutdown_event=shutdown_event,
                    )
                    if interrupted:
                        break

        assert last_exc is not None
        raise last_exc

    final_target = Path(target_path)
    async with asyncio.timeout(total_timeout_s):
        if heartbeat_lease is None:
            return await _download_loop(final_target)

        final_target.parent.mkdir(parents=True, exist_ok=True)
        staged_dest = final_target.parent / f".{final_target.name}.{uuid.uuid4().hex}.dl_staged"

        async def _heartbeat_loop() -> None:
            while True:
                await asyncio.sleep(heartbeat_interval_s)
                alive = await heartbeat_lease()
                if not alive:
                    raise VideoDownloadError(
                        "Download aborted: reservation heartbeat lease lost"
                    )

        dl_task: asyncio.Task[dict[str, Any]] = asyncio.create_task(_download_loop(staged_dest))
        hb_task: asyncio.Task[None] = asyncio.create_task(_heartbeat_loop())
        try:
            done, _pending = await asyncio.wait(
                {dl_task, hb_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if hb_task in done and not hb_task.cancelled():
                hb_exc = hb_task.exception()
                if not dl_task.done():
                    dl_task.cancel()
                with contextlib.suppress(BaseException):
                    await dl_task
                staged_dest.unlink(missing_ok=True)
                if hb_exc is not None:
                    if isinstance(hb_exc, VideoDownloadError):
                        raise hb_exc
                    raise VideoDownloadError(
                        "Download aborted: heartbeat lease error "
                        f"({sanitize_exception_message(hb_exc)})"
                    ) from hb_exc
            if not hb_task.done():
                hb_task.cancel()
            try:
                await hb_task
            except asyncio.CancelledError:
                cur_task = asyncio.current_task()
                if (not hb_task.cancelled()) or (
                    cur_task is not None and cur_task.cancelling() > 0
                ):
                    raise
            except VideoDownloadError:
                raise
            except Exception as hb_exc:
                raise VideoDownloadError(
                    "Download aborted: heartbeat lease error "
                    f"({sanitize_exception_message(hb_exc)})"
                ) from hb_exc
            dl_result = await dl_task
            os.replace(staged_dest, final_target)
            return {**dl_result, "path": final_target}
        finally:
            for task in (hb_task, dl_task):
                if not task.done():
                    task.cancel()
            for task in (hb_task, dl_task):
                with contextlib.suppress(BaseException):
                    await task
            staged_dest.unlink(missing_ok=True)
