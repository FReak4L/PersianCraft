"""Optional 10-tool PersianCraft Studio MCP server wrapping StudioContainer & PipelineRunner."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hmac
import importlib
import importlib.util
import inspect
import ipaddress
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import ValidationError

from persiancraft.compositor.graph import resolve_effective_spec
from persiancraft.core.capsules import REGISTERED_SCENE_TYPES, list_genre_capsules
from persiancraft.core.container import (
    MissingProjectReferenceError,
    ProjectNotFoundError,
    StudioContainer,
    build_container,
    normalize_project_references,
)
from persiancraft.core.domain import (
    ASPECT_RATIO_DIMENSIONS,
    AspectRatio,
    PluginKind,
    ProjectMeta,
    ProjectSpecV1,
)
from persiancraft.core.governor import probe_resources
from persiancraft.core.ledger import (
    CreditGovernorError,
    KillSwitchActiveError,
    QuotaCapExceededError,
)
from persiancraft.core.persian_tones import list_tone_presets
from persiancraft.core.plugins import PluginNotFoundError
from persiancraft.core.security import (
    redact_secrets,
    redact_value,
    register_runtime_secret,
)
from persiancraft.core.themes import list_theme_packs
from persiancraft.pipeline.preview_queue import FileQueuePreviewDispatcher
from persiancraft.pipeline.runner import (
    ModularPipelineRunner,
    PipelineExecutionError,
    PipelineRunOptions,
    _apply_aspect_ratio_override,
)
from persiancraft.providers.director.adapters import MarkdownVideoDirector
from persiancraft.providers.export.adapters import resolve_publish_sheet_exporter
from persiancraft.providers.render.cdp_ffmpeg import _validate_preview_timestamps

TOOL_NAMES: tuple[str, ...] = (
    "project_create_or_update",
    "project_lint",
    "estimate_credits",
    "preview_frame",
    "preview_contact_sheet",
    "approve_and_render",
    "render_multi_aspect",
    "export_nle_and_platforms",
    "catalog_list",
    "studio_health",
)

MCP_TOKEN_ENV_VAR = "PERSIANCRAFT_MCP_TOKEN"  # noqa: S105
MIN_MCP_TOKEN_LENGTH = 16
DEFAULT_MULTI_ASPECT_RATIOS: tuple[AspectRatio, ...] = ("9:16", "16:9", "1:1", "4:5")
VALID_CATALOG_KINDS: frozenset[str] = frozenset(
    {"all", "themes", "capsules", "plugins", "tones", "scenes"}
)


# ---------------------------------------------------------------------------
# Zero-Trust Loopback, Bearer Token, Host (DNS-Rebinding) & Origin (CSRF) Guards
# ---------------------------------------------------------------------------


def is_loopback_host(host: str) -> bool:
    """Return True strictly for loopback hosts ('localhost', 127.0.0.0/8, ::1)."""
    if not isinstance(host, str):
        return False
    cleaned = host.strip()
    if not cleaned:
        return False
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1].strip()
        if not cleaned:
            return False
    if cleaned.lower() == "localhost":
        return True
    try:
        ip_obj = ipaddress.ip_address(cleaned)
    except ValueError:
        return False
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    if ip_obj.is_unspecified:
        return False
    return bool(ip_obj.is_loopback)


def _parse_host_header(host_header: str | None) -> str | None:
    """Extract and validate hostname from an HTTP Host header (IPv4, IPv6, or hostname)."""
    if not isinstance(host_header, str):
        return None
    cleaned = host_header.strip()
    if not cleaned or any(
        ch in cleaned for ch in ("/", "\\", "@", " ", "\t", "\r", "\n", "?", "#")
    ):
        return None
    if cleaned.startswith("["):
        end_bracket = cleaned.find("]")
        if end_bracket <= 1:
            return None
        host_part = cleaned[1:end_bracket]
        rest = cleaned[end_bracket + 1 :]
        if rest:
            if not rest.startswith(":") or not rest[1:].isdigit():
                return None
            port = int(rest[1:])
            if not (1 <= port <= 65535):
                return None
        return host_part
    if cleaned.count(":") > 1:
        try:
            ipaddress.ip_address(cleaned)
            return cleaned
        except ValueError:
            return None
    if ":" in cleaned:
        host_part, port_str = cleaned.rsplit(":", 1)
        if not host_part or not port_str.isdigit():
            return None
        port = int(port_str)
        if not (1 <= port <= 65535):
            return None
        return host_part
    return cleaned


def verify_mcp_http_request(
    *,
    authorization_header: str | None,
    origin_header: str | None,
    host_header: str | None,
    expected_token: str | None,
) -> tuple[bool, str]:
    """Enforce Bearer token, loopback Host (DNS-rebinding), and loopback Origin (CSRF)."""
    if not isinstance(expected_token, str) or len(expected_token.strip()) < MIN_MCP_TOKEN_LENGTH:
        return False, "mcp_auth_token_unconfigured"

    token_expected = expected_token.strip()
    if not isinstance(authorization_header, str) or not authorization_header.startswith("Bearer "):
        return False, "unauthorized"
    provided_token = authorization_header[len("Bearer ") :].strip()
    if not provided_token or not hmac.compare_digest(provided_token, token_expected):
        return False, "unauthorized"

    parsed_host = _parse_host_header(host_header)
    if not parsed_host or not is_loopback_host(parsed_host):
        return False, "forbidden_host"

    if origin_header is not None and origin_header.strip():
        parsed_origin = urlparse(origin_header.strip())
        if (
            parsed_origin.scheme.lower() not in {"http", "https"}
            or parsed_origin.username is not None
            or parsed_origin.password is not None
            or not parsed_origin.hostname
            or not is_loopback_host(parsed_origin.hostname)
        ):
            return False, "forbidden_origin"

    return True, "ok"


class LoopbackAuthOriginASGIMiddleware:
    """Minimal ASGI middleware enforcing Bearer auth, loopback Host, and loopback Origin."""

    def __init__(self, app: Any, *, expected_token: str) -> None:
        self.app = app
        self._expected_token = expected_token
        if isinstance(expected_token, str) and len(expected_token.strip()) >= MIN_MCP_TOKEN_LENGTH:
            register_runtime_secret(expected_token.strip())

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[..., Any],
        send: Callable[..., Any],
    ) -> None:
        scope_type = scope.get("type")
        if scope_type not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return

        header_values: dict[str, list[str]] = {}
        for raw_name, raw_val in scope.get("headers") or ():
            name = raw_name.decode("latin-1").lower()
            if name in {"authorization", "origin", "host"}:
                header_values.setdefault(name, []).append(raw_val.decode("latin-1"))

        duplicate_header = any(len(vals) > 1 for vals in header_values.values())
        if duplicate_header:
            ok, reason = False, "forbidden_host"
            if len(header_values.get("authorization", ())) > 1:
                reason = "unauthorized"
            elif len(header_values.get("origin", ())) > 1:
                reason = "forbidden_origin"
        else:
            auth_h = header_values["authorization"][0] if "authorization" in header_values else None
            origin_h = header_values["origin"][0] if "origin" in header_values else None
            host_h = header_values["host"][0] if "host" in header_values else None
            ok, reason = verify_mcp_http_request(
                authorization_header=auth_h,
                origin_header=origin_h,
                host_header=host_h,
                expected_token=self._expected_token,
            )

        if ok:
            await self.app(scope, receive, send)
            return

        if scope_type == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return

        status_code = 401 if reason in {"unauthorized", "mcp_auth_token_unconfigured"} else 403
        body = json.dumps({"error": reason}).encode("utf-8")
        resp_headers: list[tuple[bytes, bytes]] = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
            (b"cache-control", b"no-store"),
        ]
        if status_code == 401:
            resp_headers.append((b"www-authenticate", b"Bearer"))
        await send(
            {
                "type": "http.response.start",
                "status": status_code,
                "headers": resp_headers,
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": body,
                "more_body": False,
            }
        )


# ---------------------------------------------------------------------------
# 10-Tool PersianCraft MCP Toolset (Thin Wrapper over StudioContainer + Runner)
# ---------------------------------------------------------------------------


def _coerce_aspect_ratio(value: str) -> AspectRatio:
    if value == "9:16":
        return "9:16"
    if value == "16:9":
        return "16:9"
    if value == "1:1":
        return "1:1"
    if value == "4:5":
        return "4:5"
    valid = ", ".join(ASPECT_RATIO_DIMENSIONS)
    raise ValueError(f"Unsupported aspect_ratio {value!r}; expected one of: {valid}")


def _validate_optional_aspect_ratio(
    aspect_ratio: str | None,
) -> AspectRatio | None:
    if aspect_ratio is None:
        return None
    return _coerce_aspect_ratio(aspect_ratio)


class PersianCraftMcpToolset:
    """Thin 10-tool MCP wrapper delegating 100% of domain logic to StudioContainer & Runner."""

    def __init__(
        self,
        container: StudioContainer,
        *,
        runner: ModularPipelineRunner | None = None,
        synthesizer: Callable[..., Any] | None = None,
        preview_dispatcher: Callable[..., Any] | None = None,
        enable_file_queue: bool = False,
        preview_queue_dir: Path | None = None,
    ) -> None:
        self.container = container
        resolved_dispatcher = preview_dispatcher
        if (
            resolved_dispatcher is None
            and container.settings.split_render_worker
            and (enable_file_queue or preview_queue_dir is not None)
        ):
            resolved_dispatcher = FileQueuePreviewDispatcher(
                preview_queue_dir or (container.settings.resolved_data_dir() / "preview_queue")
            )
        self.runner = runner or ModularPipelineRunner(
            container, preview_dispatcher=resolved_dispatcher
        )
        self._synthesizer = synthesizer

    def _error_response(
        self,
        code: str,
        message: str,
        *,
        status_code: int = 400,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return redact_value(
            {
                "ok": False,
                "error": {
                    "code": code,
                    "status_code": status_code,
                    "message": redact_secrets(message),
                    "details": details or {},
                },
            }
        )

    def _exception_to_error(
        self,
        exc: Exception,
        *,
        extra_details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        extra = dict(extra_details or {})
        if isinstance(exc, PipelineExecutionError):
            merged = {**extra, **exc.details}
            return self._error_response(
                exc.code,
                str(exc),
                status_code=exc.status_code,
                details=merged,
            )
        if isinstance(exc, ProjectNotFoundError):
            return self._error_response(
                "project_not_found", str(exc), status_code=404, details=extra
            )
        if isinstance(exc, MissingProjectReferenceError):
            return self._error_response(
                "missing_project_reference",
                str(exc),
                status_code=404,
                details={**extra, "ref_kind": exc.ref_kind, "ref_id": exc.ref_id},
            )
        if isinstance(exc, KillSwitchActiveError):
            return self._error_response(
                "kill_switch_active",
                str(exc),
                status_code=409,
                details={"credits_spent": 0, **extra},
            )
        if isinstance(exc, QuotaCapExceededError):
            return self._error_response(
                "quota_cap_exceeded",
                str(exc),
                status_code=409,
                details={"credits_spent": 0, **extra},
            )
        if isinstance(exc, CreditGovernorError):
            return self._error_response(
                "credit_governor_error",
                str(exc),
                status_code=400,
                details={"credits_spent": 0, **extra},
            )
        if isinstance(exc, PluginNotFoundError):
            return self._error_response(
                "plugin_not_found", str(exc), status_code=404, details=extra
            )
        if isinstance(exc, ValidationError):
            return self._error_response(
                "validation_error", str(exc), status_code=422, details=extra
            )
        if isinstance(exc, (ValueError, FileNotFoundError)):
            return self._error_response("invalid_input", str(exc), status_code=400, details=extra)
        return self._error_response(
            "internal_error",
            f"{type(exc).__name__}: {exc}",
            status_code=500,
            details=extra,
        )

    def _get_markdown_director(self) -> MarkdownVideoDirector:
        try:
            plugin = self.container.registry.resolve(
                PluginKind.DIRECTOR,
                preferred_id="markdown_video_director",
                strict=False,
            )
            if isinstance(plugin, MarkdownVideoDirector):
                return plugin
        except PluginNotFoundError:
            pass
        return MarkdownVideoDirector()

    def _build_ledger_summary(self) -> dict[str, Any]:
        daily_used = self.container.ledger.daily_spent_or_reserved()
        daily_cap = self.container.settings.daily_credit_cap
        return {
            "kill_switch_active": self.container.ledger.is_kill_switch_active(),
            "daily_used_credits": daily_used,
            "daily_credit_cap": daily_cap,
            "daily_remaining_credits": max(0, daily_cap - daily_used),
            "max_credits_per_job": self.container.settings.max_credits_per_job,
            "max_chars_per_request": self.container.settings.max_chars_per_request,
        }

    def _upsert_project_spec(self, spec: ProjectSpecV1) -> dict[str, Any]:
        payload = spec.model_dump(mode="json")
        if (
            "voice_provenance" not in spec.disclosure.model_fields_set
            and isinstance(payload.get("disclosure"), dict)
        ):
            payload["disclosure"].pop("voice_provenance", None)
        spec_json = json.dumps(payload, ensure_ascii=False)
        return self.container.db.upsert_project(
            project_id=spec.project_meta.id,
            title=spec.project_meta.title,
            status=spec.project_meta.status.value,
            spec_json=spec_json,
            brand_kit_id=spec.project_meta.brand_kit_id,
            ad_campaign_id=spec.project_meta.ad_campaign_id,
        )

    async def project_create_or_update(
        self,
        *,
        spec_json: dict[str, Any] | str | None = None,
        video_md: str | None = None,
        project_id: str | None = None,
        capsule_id: str | None = None,
    ) -> dict[str, Any]:
        """Create or update a persisted ProjectSpecV1 from VIDEO.md or canonical JSON."""
        has_video_md = video_md is not None
        has_spec_json = spec_json is not None
        if has_video_md == has_spec_json:
            return self._error_response(
                "invalid_input",
                "Provide exactly one of 'video_md' or 'spec_json'.",
                status_code=400,
            )

        director = self._get_markdown_director()
        try:
            if video_md is not None:
                spec = await asyncio.to_thread(
                    director.parse_video_md,
                    video_md,
                    project_id=project_id,
                    capsule_id=capsule_id,
                    config_dir=self.container.settings.resolved_config_dir(),
                )
            elif isinstance(spec_json, str):
                spec = ProjectSpecV1.model_validate_json(spec_json)
            elif isinstance(spec_json, dict):
                spec = ProjectSpecV1.model_validate(spec_json)
            else:
                return self._error_response(
                    "invalid_input",
                    "spec_json must be a JSON string or object dict.",
                    status_code=400,
                )

            if spec_json is not None and project_id is not None and project_id.strip():
                updated_meta = ProjectMeta.model_validate(
                    {**spec.project_meta.model_dump(), "id": project_id.strip()}
                )
                spec = spec.model_copy(update={"project_meta": updated_meta})

            spec = normalize_project_references(spec)
            dumped_md = await asyncio.to_thread(director.dump_video_md, spec)
            await asyncio.to_thread(self._upsert_project_spec, spec)
        except Exception as exc:
            return self._exception_to_error(exc)

        return redact_value(
            {
                "ok": True,
                "project_id": spec.project_meta.id,
                "title": spec.project_meta.title,
                "aspect_ratio": spec.project_meta.aspect_ratio,
                "style_pack_id": spec.project_meta.style_pack_id,
                "beat_count": len(spec.beats),
                "genre_capsule_id": spec.extensions.get("genre_capsule_id"),
                "require_hero_approval": bool(spec.extensions.get("require_hero_approval")),
                "hero_approved": bool(spec.extensions.get("hero_approved")),
                "video_md": dumped_md,
            }
        )

    async def project_lint(
        self,
        project_id: str,
        *,
        aspect_ratio: AspectRatio | None = None,
    ) -> dict[str, Any]:
        """Run the 18-rule deterministic ProjectLinter against a persisted project."""
        try:
            validated_aspect = _validate_optional_aspect_ratio(aspect_ratio)
            spec, brand_kit, ad_campaign = await asyncio.to_thread(
                self.container.load_project_context,
                project_id,
                require_references=True,
            )
            effective_spec = resolve_effective_spec(spec, brand_kit)
            effective_spec = _apply_aspect_ratio_override(effective_spec, validated_aspect)
            report = await asyncio.to_thread(
                self.container.linter.lint,
                effective_spec,
                brand_kit=brand_kit,
                ad_campaign=ad_campaign,
                safe_zones_path=self.container.safe_zones_path(),
            )
        except Exception as exc:
            return self._exception_to_error(exc)

        return redact_value(
            {
                "ok": True,
                "project_id": project_id,
                "aspect_ratio": effective_spec.project_meta.aspect_ratio,
                "passed": report.passed,
                "qa_report": report.model_dump(mode="json"),
            }
        )

    async def estimate_credits(
        self,
        project_id: str,
        *,
        promo_mult: float = 1.0,
        aspect_ratio: AspectRatio | None = None,
    ) -> dict[str, Any]:
        """Estimate uncached TTS credits via zero-spend dry-run plus live ledger summary."""
        try:
            validated_aspect = _validate_optional_aspect_ratio(aspect_ratio)
            res = await self.runner.run(
                project_id,
                PipelineRunOptions(
                    dry_run=True,
                    promo_mult=promo_mult,
                    aspect_ratio=validated_aspect,
                ),
            )
            kill_switch_active = await asyncio.to_thread(
                self.container.ledger.is_kill_switch_active
            )
            ledger_summary = await asyncio.to_thread(self._build_ledger_summary)
        except Exception as exc:
            return self._exception_to_error(exc)

        return redact_value(
            {
                "ok": True,
                "project_id": project_id,
                "dry_run": True,
                "blocks_total": res.blocks_total,
                "blocks_cached": res.blocks_cached,
                "credits_estimated": res.credits_estimated,
                "credits_spent": 0,
                "qa_passed": res.qa_passed,
                "kill_switch_active": kill_switch_active,
                "ledger_summary": ledger_summary,
            }
        )

    async def preview_frame(
        self,
        project_id: str,
        *,
        timestamps_ms: list[int] | str = "0",
        aspect_ratio: AspectRatio | None = None,
        frame_format: str = "jpeg",
        jpeg_quality: int = 85,
    ) -> dict[str, Any]:
        """Render or queue zero-credit still preview frames at requested millisecond offsets."""
        try:
            validated_aspect = _validate_optional_aspect_ratio(aspect_ratio)
            parsed_ts = _validate_preview_timestamps(timestamps_ms)
            if not parsed_ts:
                return self._error_response(
                    "invalid_preview_options",
                    "timestamps_ms must contain at least one non-negative integer millisecond",
                    status_code=400,
                )
            result = await self.runner.generate_preview_frames(
                project_id,
                preview_frames=parsed_ts,
                aspect_ratio=validated_aspect,
                frame_format=frame_format,
                jpeg_quality=jpeg_quality,
            )
        except Exception as exc:
            return self._exception_to_error(exc)

        return redact_value(result)

    async def preview_contact_sheet(
        self,
        project_id: str,
        *,
        cols: int = 3,
        rows: int = 2,
        aspect_ratio: AspectRatio | None = None,
        frame_format: str = "jpeg",
        jpeg_quality: int = 85,
    ) -> dict[str, Any]:
        """Render or queue a zero-credit cols x rows hero contact sheet for visual approval."""
        try:
            validated_aspect = _validate_optional_aspect_ratio(aspect_ratio)
            if (
                isinstance(cols, bool)
                or isinstance(rows, bool)
                or not isinstance(cols, int)
                or not isinstance(rows, int)
                or cols < 1
                or rows < 1
            ):
                return self._error_response(
                    "invalid_preview_options",
                    "cols and rows must be positive integers.",
                    status_code=400,
                )
            result = await self.runner.generate_hero_contact_sheet(
                project_id,
                cols=cols,
                rows=rows,
                aspect_ratio=validated_aspect,
                frame_format=frame_format,
                jpeg_quality=jpeg_quality,
            )
        except Exception as exc:
            return self._exception_to_error(exc)

        return redact_value(result)

    async def approve_and_render(
        self,
        project_id: str,
        *,
        approve_hero: bool = True,
        contact_sheet_path: str | None = None,
        note: str | None = None,
        dry_run: bool = False,
        execute_render: bool = False,
        aspect_ratio: AspectRatio | None = None,
        expected_max_credits: int = 0,
        promo_mult: float = 1.0,
        include_clean_plate: bool = False,
        include_hook_ab: bool = False,
    ) -> dict[str, Any]:
        """Optionally persist hero approval and run the full modular pipeline."""
        try:
            validated_aspect = _validate_optional_aspect_ratio(aspect_ratio)
            if approve_hero:
                await asyncio.to_thread(
                    self.runner.approve_hero,
                    project_id,
                    contact_sheet_path=contact_sheet_path,
                    note=note,
                )
            res = await self.runner.run(
                project_id,
                PipelineRunOptions(
                    dry_run=dry_run,
                    execute_render=execute_render,
                    aspect_ratio=validated_aspect,
                    expected_max_credits=expected_max_credits,
                    promo_mult=promo_mult,
                    include_clean_plate=include_clean_plate,
                    include_hook_ab=include_hook_ab,
                    hero_approved=False,
                ),
                synthesizer=self._synthesizer,
            )
        except Exception as exc:
            return self._exception_to_error(exc)

        render_manifest = dict(res.render_bundle.get("render_manifest") or {})
        output_paths = dict(res.render_bundle.get("output_paths") or {})
        rendered_mp4_path = render_manifest.get("output_mp4")
        render_bundle_path: str | None = None
        raw_video_path = output_paths.get("video_mp4")
        if isinstance(raw_video_path, str) and raw_video_path:
            candidate_bundle = Path(raw_video_path).parent / "render_bundle.json"
            if candidate_bundle.is_file():
                render_bundle_path = str(candidate_bundle)

        return redact_value(
            {
                "ok": True,
                "job_id": res.job_id,
                "project_id": res.project_id,
                "final_stage": res.final_stage.value,
                "dry_run": res.dry_run,
                "qa_passed": res.qa_passed,
                "blocks_total": res.blocks_total,
                "blocks_cached": res.blocks_cached,
                "blocks_synthesized": res.blocks_synthesized,
                "credits_estimated": res.credits_estimated,
                "credits_spent": res.credits_spent,
                "aspect_ratio": res.composition_graph.aspect_ratio,
                "width": res.composition_graph.width,
                "height": res.composition_graph.height,
                "render_bundle_path": render_bundle_path,
                "rendered_mp4_path": rendered_mp4_path,
                "render_output": render_manifest,
            }
        )

    async def render_multi_aspect(
        self,
        project_id: str,
        *,
        aspect_ratios: list[AspectRatio] | None = None,
        dry_run: bool = False,
        execute_render: bool = False,
        hero_approved: bool = False,
        expected_max_credits: int = 0,
        promo_mult: float = 1.0,
    ) -> dict[str, Any]:
        """Run pipeline sequentially across multiple aspect ratios reusing Audio CAS at 0 cr."""
        raw_ratios: Sequence[str] = (
            DEFAULT_MULTI_ASPECT_RATIOS if aspect_ratios is None else aspect_ratios
        )
        if not isinstance(raw_ratios, (list, tuple)) or len(raw_ratios) == 0:
            return self._error_response(
                "invalid_aspect_ratios",
                "aspect_ratios must be a non-empty list of supported aspect ratios.",
                status_code=400,
                details={"valid_aspect_ratios": list(ASPECT_RATIO_DIMENSIONS)},
            )

        deduped: list[AspectRatio] = []
        seen: set[str] = set()
        for item in raw_ratios:
            if not isinstance(item, str):
                return self._error_response(
                    "invalid_aspect_ratio",
                    f"Unsupported aspect ratio {item!r}.",
                    status_code=400,
                    details={"valid_aspect_ratios": list(ASPECT_RATIO_DIMENSIONS)},
                )
            try:
                coerced = _coerce_aspect_ratio(item)
            except ValueError:
                return self._error_response(
                    "invalid_aspect_ratio",
                    f"Unsupported aspect ratio {item!r}.",
                    status_code=400,
                    details={"valid_aspect_ratios": list(ASPECT_RATIO_DIMENSIONS)},
                )
            if coerced not in seen:
                seen.add(coerced)
                deduped.append(coerced)

        runs: list[dict[str, Any]] = []
        total_credits_spent = 0
        total_blocks_cached = 0
        total_blocks_synthesized = 0

        for ratio in deduped:
            try:
                res = await self.runner.run(
                    project_id,
                    PipelineRunOptions(
                        dry_run=dry_run,
                        execute_render=execute_render,
                        aspect_ratio=ratio,
                        expected_max_credits=expected_max_credits,
                        promo_mult=promo_mult,
                        hero_approved=hero_approved,
                    ),
                    synthesizer=self._synthesizer,
                )
            except Exception as exc:
                return self._exception_to_error(
                    exc,
                    extra_details={
                        "failed_aspect_ratio": ratio,
                        "completed_aspect_ratios": [r["aspect_ratio"] for r in runs],
                        "credits_spent": total_credits_spent,
                    },
                )

            total_credits_spent += res.credits_spent
            total_blocks_cached += res.blocks_cached
            total_blocks_synthesized += res.blocks_synthesized
            render_manifest = dict(res.render_bundle.get("render_manifest") or {})
            runs.append(
                {
                    "aspect_ratio": ratio,
                    "width": res.composition_graph.width,
                    "height": res.composition_graph.height,
                    "job_id": res.job_id,
                    "final_stage": res.final_stage.value,
                    "qa_passed": res.qa_passed,
                    "blocks_total": res.blocks_total,
                    "blocks_cached": res.blocks_cached,
                    "blocks_synthesized": res.blocks_synthesized,
                    "credits_estimated": res.credits_estimated,
                    "credits_spent": res.credits_spent,
                    "rendered_mp4_path": render_manifest.get("output_mp4"),
                }
            )

        return redact_value(
            {
                "ok": True,
                "project_id": project_id,
                "dry_run": dry_run,
                "aspect_ratios": deduped,
                "total_credits_spent": total_credits_spent,
                "total_blocks_cached": total_blocks_cached,
                "total_blocks_synthesized": total_blocks_synthesized,
                "runs": runs,
            }
        )

    async def export_nle_and_platforms(
        self,
        project_id: str,
        *,
        aspect_ratio: AspectRatio | None = None,
    ) -> dict[str, Any]:
        """Compile CompositionGraphV1 and return multi-platform publish & NLE timeline summary."""
        try:
            validated_aspect = _validate_optional_aspect_ratio(aspect_ratio)
            spec, brand_kit, ad_campaign = await asyncio.to_thread(
                self.container.load_project_context,
                project_id,
                require_references=True,
            )
            effective_spec = resolve_effective_spec(spec, brand_kit)
            effective_spec = _apply_aspect_ratio_override(effective_spec, validated_aspect)
            graph = await asyncio.to_thread(
                self.container.compositor.compile,
                effective_spec,
                brand_kit=brand_kit,
                ad_campaign=ad_campaign,
                safe_zones_path=self.container.safe_zones_path(),
            )
            export_plugin = resolve_publish_sheet_exporter(self.container.registry)
            if export_plugin is None:
                return self._error_response(
                    "export_provider_unavailable",
                    "No publish-sheet export provider is enabled",
                    status_code=400,
                )
            manifest = await asyncio.to_thread(
                export_plugin.build_export_manifest,
                effective_spec,
                graph,
            )
        except Exception as exc:
            return self._exception_to_error(exc)

        return redact_value(
            {
                "ok": True,
                "project_id": project_id,
                "aspect_ratio": effective_spec.project_meta.aspect_ratio,
                "export_provider": export_plugin.manifest.id,
                "total_duration_ms": graph.total_duration_ms,
                "platform_manifest": manifest,
                "nle_timeline_summary": {
                    "fps": effective_spec.project_meta.fps,
                    "width": effective_spec.project_meta.width,
                    "height": effective_spec.project_meta.height,
                    "beat_count": len(effective_spec.beats),
                    "layer_count": len(graph.layers),
                },
            }
        )

    async def catalog_list(
        self,
        *,
        kind: Literal["all", "themes", "capsules", "plugins", "tones", "scenes"] = "all",
    ) -> dict[str, Any]:
        """List validated themes, genre capsules, registered plugins, Persian tones, and scenes."""
        if kind not in VALID_CATALOG_KINDS:
            return self._error_response(
                "invalid_catalog_kind",
                f"Unsupported catalog kind {kind!r}; expected one of: "
                f"{', '.join(sorted(VALID_CATALOG_KINDS))}",
                status_code=400,
            )

        config_dir = self.container.settings.resolved_config_dir()
        payload: dict[str, Any] = {"ok": True, "kind": kind}
        try:
            if kind in {"all", "themes"}:
                payload["themes"] = await asyncio.to_thread(list_theme_packs, config_dir)
            if kind in {"all", "capsules"}:
                payload["capsules"] = await asyncio.to_thread(list_genre_capsules, config_dir)
            if kind in {"all", "plugins"}:
                manifests = self.container.registry.list_manifests(enabled_only=False)
                payload["plugins"] = [m.model_dump(mode="json") for m in manifests]
            if kind in {"all", "tones"}:
                payload["tones"] = [p.model_dump(mode="json") for p in list_tone_presets()]
            if kind in {"all", "scenes"}:
                payload["scenes"] = sorted(REGISTERED_SCENE_TYPES)
        except Exception as exc:
            return self._exception_to_error(exc)

        return redact_value(payload)

    async def studio_health(self) -> dict[str, Any]:
        """Return live plugin health, credit ledger summary, resources, and runtime profile."""
        try:
            plugins_health = await asyncio.to_thread(self.container.registry.healthcheck_all)
            ledger_summary = await asyncio.to_thread(self._build_ledger_summary)
            resources = await asyncio.to_thread(
                lambda: probe_resources(self.container.settings.resolved_data_dir()).to_dict()
            )
            fastmcp_installed = importlib.util.find_spec("fastmcp") is not None
        except Exception as exc:
            return self._exception_to_error(exc)

        return redact_value(
            {
                "ok": True,
                "runtime_profile": self.container.settings.runtime_profile,
                "split_render_worker": self.container.settings.split_render_worker,
                "fastmcp_installed": fastmcp_installed,
                "kill_switch_active": bool(ledger_summary["kill_switch_active"]),
                "ledger_summary": ledger_summary,
                "resources": resources,
                "plugins_health": plugins_health,
            }
        )


# ---------------------------------------------------------------------------
# Lazy FastMCP Wiring, Guarded Streamable HTTP App & CLI Entrypoint
# ---------------------------------------------------------------------------


def create_fastmcp_server(
    toolset: PersianCraftMcpToolset,
    *,
    name: str = "persiancraft-studio",
    fastmcp_cls: type[Any] | None = None,
) -> Any:
    """Lazily instantiate FastMCP (optional extra) and register all 10 Studio tools."""
    resolved_cls = fastmcp_cls
    if resolved_cls is None:
        try:
            fastmcp_mod = importlib.import_module("fastmcp")
            resolved_cls = getattr(fastmcp_mod, "FastMCP", None)
        except ImportError as exc:
            raise RuntimeError(
                "Optional dependency 'fastmcp' is not installed. "
                "Install with: pip install 'persiancraft-studio[mcp]'"
            ) from exc
        if resolved_cls is None:
            raise RuntimeError(
                "Installed 'fastmcp' package does not expose FastMCP. "
                "Install with: pip install 'persiancraft-studio[mcp]'"
            )

    mcp = resolved_cls(name)
    for tool_name in TOOL_NAMES:
        method = getattr(toolset, tool_name)
        mcp.tool(name=tool_name)(method)
    return mcp


def _resolve_mcp_token(expected_token: str | None = None) -> str:
    raw = expected_token if expected_token is not None else os.environ.get(MCP_TOKEN_ENV_VAR, "")
    cleaned = raw.strip()
    if len(cleaned) < MIN_MCP_TOKEN_LENGTH:
        raise ValueError(
            f"{MCP_TOKEN_ENV_VAR} must be configured with at least "
            f"{MIN_MCP_TOKEN_LENGTH} characters before starting streamable-http MCP transport."
        )
    register_runtime_secret(cleaned)
    return cleaned


def build_guarded_http_app(
    mcp_server: Any,
    *,
    expected_token: str | None = None,
) -> LoopbackAuthOriginASGIMiddleware:
    """Wrap a FastMCP Streamable HTTP ASGI app with zero-trust loopback, Bearer & Origin guards."""
    token = _resolve_mcp_token(expected_token)

    http_app_fn = getattr(mcp_server, "http_app", None)
    if callable(http_app_fn):
        sig = inspect.signature(http_app_fn)
        if "path" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        ):
            asgi_app = http_app_fn(path="/mcp")
        else:
            asgi_app = http_app_fn()
    else:
        streamable_fn = getattr(mcp_server, "streamable_http_app", None)
        if callable(streamable_fn):
            asgi_app = streamable_fn()
        else:
            raise RuntimeError(
                "MCP server instance does not expose an ASGI http_app() or streamable_http_app()"
            )

    return LoopbackAuthOriginASGIMiddleware(asgi_app, expected_token=token)


def _close_container_sync(container: StudioContainer) -> None:
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        with contextlib.suppress(Exception):
            asyncio.run(container.aclose())
        return
    close_all = getattr(container.db, "close_all", None)
    if callable(close_all):
        with contextlib.suppress(Exception):
            close_all()


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="persiancraft-mcp",
        description="PersianCraft Studio optional 10-tool MCP server (stdio or loopback HTTP)",
    )
    parser.add_argument(
        "--transport",
        choices=("stdio", "streamable-http"),
        default="stdio",
        help="MCP transport mode (default: stdio)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Loopback bind host for streamable-http transport (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="TCP port for streamable-http transport (default: 8765)",
    )
    parser.add_argument(
        "--preview-queue-dir",
        default=None,
        help=(
            "Optional preview queue directory when split_render_worker=True "
            "(default: <data_dir>/preview_queue)"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for `persiancraft-mcp`."""
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    token: str | None = None
    if args.transport == "streamable-http":
        if not is_loopback_host(args.host):
            print(
                f"ERROR: Refusing non-loopback --host {args.host!r} for streamable-http MCP; "
                "bind strictly to 127.0.0.1, ::1, or localhost.",
                file=sys.stderr,
            )
            return 2
        if not (1 <= args.port <= 65535):
            print(f"ERROR: Invalid --port {args.port}; expected 1..65535.", file=sys.stderr)
            return 2
        try:
            token = _resolve_mcp_token()
        except ValueError as exc:
            print(f"ERROR: {redact_secrets(str(exc))}", file=sys.stderr)
            return 2

    container = build_container()
    try:
        queue_dir_arg = Path(args.preview_queue_dir) if args.preview_queue_dir else None
        toolset = PersianCraftMcpToolset(
            container,
            enable_file_queue=container.settings.split_render_worker,
            preview_queue_dir=queue_dir_arg,
        )
        try:
            mcp_server = create_fastmcp_server(toolset)
        except RuntimeError as exc:
            print(f"ERROR: {redact_secrets(str(exc))}", file=sys.stderr)
            return 2

        if args.transport == "streamable-http":
            guarded_app = build_guarded_http_app(mcp_server, expected_token=token)
            import uvicorn

            uvicorn.run(guarded_app, host=args.host, port=args.port)
        else:
            mcp_server.run(transport="stdio")
        return 0
    finally:
        _close_container_sync(container)


if __name__ == "__main__":
    raise SystemExit(main())
