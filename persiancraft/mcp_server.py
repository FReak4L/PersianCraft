"""Optional 10-tool PersianCraft Studio MCP server wrapping StudioContainer & PipelineRunner."""

from __future__ import annotations

import argparse
import asyncio
import hmac
import importlib
import importlib.util
import inspect
import ipaddress
import json
import os
import stat as stat_mod
import sys
from collections.abc import Callable, Sequence
from fnmatch import fnmatch
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlparse

from pydantic import Field, ValidationError

from persiancraft.compositor.graph import resolve_effective_spec
from persiancraft.compositor.scene_content import SCENE_CONTENT_HINTS
from persiancraft.core.agent_hints import hint_for
from persiancraft.core.capsules import REGISTERED_SCENE_TYPES, list_genre_capsules
from persiancraft.core.cas import build_semantic_audio_blocks
from persiancraft.core.container import (
    MissingProjectReferenceError,
    ProjectNotFoundError,
    StudioContainer,
    build_container,
    normalize_project_references,
)
from persiancraft.core.db import ProjectRevisionConflictError, serialize_project_spec_json
from persiancraft.core.domain import (
    ASPECT_RATIO_DIMENSIONS,
    AspectRatio,
    BeatSpec,
    PluginKind,
    ProjectMeta,
    ProjectSpecV1,
    TransitionInKind,
    validate_stored_project_dict,
)
from persiancraft.core.governor import probe_resources
from persiancraft.core.ledger import (
    CreditGovernorError,
    KillSwitchActiveError,
    QuotaCapExceededError,
)
from persiancraft.core.observability import is_loopback_host
from persiancraft.core.persian_tones import list_tone_presets
from persiancraft.core.plugins import PluginNotFoundError
from persiancraft.core.security import (
    redact_secrets,
    redact_value,
    register_runtime_secret,
)
from persiancraft.core.strict_input import prepare_project_input
from persiancraft.core.themes import list_theme_packs
from persiancraft.pipeline.media_qa import verify_receipt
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

_DEFAULT_VERIFY_RECEIPT = verify_receipt
_CONTACT_SHEET_IMAGE_SUFFIXES: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".webp"})

TOOL_NAMES: tuple[str, ...] = (
    "project_create_or_update",
    "rework_beat",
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
    {"all", "themes", "capsules", "plugins", "tones", "scenes", "schema"}
)

FrameFormat = Literal["jpeg", "png"]
JpegQuality = Annotated[int, Field(ge=1, le=100, description="JPEG quality 1-100.")]
GridSize = Annotated[int, Field(ge=1, le=6, description="Grid cells per side, 1-6.")]
PromoMult = Annotated[
    float, Field(gt=0.0, le=2.0, description="Credit promo multiplier, >0 and <=2.")
]
CreditBudget = Annotated[
    int, Field(ge=0, description="Max uncached TTS credits this call may spend (0 = no spend).")
]

AGENT_WORKFLOW_INSTRUCTIONS = """\
PersianCraft Studio turns a Persian script into a finished short video.
Golden workflow (follow in order; every step is one tool call):
1. catalog_list(kind="capsules") -> choose a genre capsule; it fixes style, scenes, timing and tone.
2. project_create_or_update(video_md=..., capsule_id=...) -> write only the content.
   VIDEO.md grammar + one example per capsule: resource persiancraft://docs/video-md.
3. project_lint(project_id) -> fix every ERROR issue and repeat until passed is true.
4. preview_contact_sheet(project_id) -> open contact_sheet_path and check the frames.
5. estimate_credits(project_id) -> read credits_estimated (0 spend).
6. approve_and_render(project_id, approve_hero=true, contact_sheet_path=<step 4 path>,
   expected_max_credits=<credits_estimated>, execute_render=true) -> done only when
   video_ready is true.
Rules: never say a video is finished unless video_ready is true; quote tool output fields,
never invent numbers; on any error read error.details.hint and follow it; never raise
expected_max_credits above what the user approved.
"""



# ---------------------------------------------------------------------------
# Zero-Trust Loopback, Bearer Token, Host (DNS-Rebinding) & Origin (CSRF) Guards
# ---------------------------------------------------------------------------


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


class _ContactSheetRequiredError(ValueError):
    """Hero approval was requested without a real, studio-produced contact sheet."""


class _BeatNotFoundError(LookupError):
    """Requested beat_id does not exist in the target project."""


def _video_ready(render_manifest: dict[str, Any], qa_passed: bool) -> bool:
    """True only when QA passed, the MP4 exists, and post-render media QA returned PASS."""
    rendered_mp4_path = render_manifest.get("output_mp4")
    if not qa_passed or not isinstance(rendered_mp4_path, str) or not rendered_mp4_path:
        return False
    if render_manifest.get("media_qa_verdict") != "PASS":
        return False
    candidate = Path(rendered_mp4_path)
    return candidate.is_file() and candidate.stat().st_size > 0


def _render_next_action(*, dry_run: bool, execute_render: bool, video_ready: bool) -> str:
    if video_ready:
        return "done: video_ready is true; report rendered_mp4_path to the user."
    if dry_run:
        return "dry run only: nothing was spent or rendered; re-run with dry_run=false."
    if not execute_render:
        return (
            "render bundle exported but no MP4 was produced: re-run with execute_render=true. "
            "If execute_render is blocked (split_render_worker_required), this node cannot "
            "render; tell the user. Do not report the video as finished."
        )
    return (
        "no verified MP4: check media_qa_verdict and render_output (UNVERIFIED means ffprobe "
        "was unavailable); do not report success."
    )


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
            max_q_depth = int(
                container.governor.profile_limits.get("max_preview_queue_depth", 12)
            )
            resolved_dispatcher = FileQueuePreviewDispatcher(
                preview_queue_dir or (container.settings.resolved_data_dir() / "preview_queue"),
                max_queue_depth=max_q_depth,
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
        merged_details = dict(details or {})
        if "hint" not in merged_details:
            hint = hint_for(code, merged_details)
            if hint is not None:
                merged_details["hint"] = hint
        return redact_value(
            {
                "ok": False,
                "error": {
                    "code": code,
                    "status_code": status_code,
                    "message": redact_secrets(message),
                    "details": merged_details,
                },
            }
        )

    def _allowed_studio_roots(self) -> tuple[Path, ...]:
        """Return deduplicated canonical roots for studio data and symlinked renders/."""
        data_dir = self.container.settings.resolved_data_dir()
        data_root = data_dir.resolve()
        roots: list[Path] = [data_root]
        renders_dir = data_dir / "renders"
        try:
            if renders_dir.is_symlink():
                renders_root = renders_dir.resolve(strict=True)
                if not renders_root.is_dir():
                    return tuple(roots)
            else:
                renders_root = renders_dir.resolve()
        except (OSError, RuntimeError):
            return tuple(roots)
        if renders_root not in roots:
            roots.append(renders_root)
        return tuple(roots)

    def _resolve_contact_sheet_path(self, contact_sheet_path: str | None) -> str:
        """Require an existing contact-sheet file inside the studio data or renders roots."""
        if not isinstance(contact_sheet_path, str) or not contact_sheet_path.strip():
            raise _ContactSheetRequiredError("approve_hero=true requires contact_sheet_path.")
        try:
            allowed_roots = self._allowed_studio_roots()
            data_root = allowed_roots[0]
            raw = Path(contact_sheet_path.strip()).expanduser()
            candidate = (raw if raw.is_absolute() else (data_root / raw)).resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise _ContactSheetRequiredError(
                "contact_sheet_path must be an existing contact sheet produced by "
                "preview_contact_sheet."
            ) from exc
        try:
            st = candidate.stat()
        except OSError as exc:
            raise _ContactSheetRequiredError(
                "contact_sheet_path must be an existing contact sheet produced by "
                "preview_contact_sheet."
            ) from exc
        if (
            not any(candidate.is_relative_to(root) for root in allowed_roots)
            or not stat_mod.S_ISREG(st.st_mode)
            or st.st_size <= 0
            or candidate.suffix.lower() not in _CONTACT_SHEET_IMAGE_SUFFIXES
        ):
            raise _ContactSheetRequiredError(
                "contact_sheet_path must be an existing contact sheet produced by "
                "preview_contact_sheet."
            )
        return str(candidate)

    def _exception_to_error(
        self,
        exc: Exception,
        *,
        extra_details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        extra = dict(extra_details or {})
        if isinstance(exc, _ContactSheetRequiredError):
            return self._error_response(
                "contact_sheet_required",
                str(exc),
                status_code=412,
                details={"credits_spent": 0, **extra},
            )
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
        if isinstance(exc, _BeatNotFoundError):
            return self._error_response(
                "beat_not_found", str(exc), status_code=404, details=extra
            )
        if isinstance(exc, ProjectRevisionConflictError):
            return self._error_response(
                "project_revision_conflict", str(exc), status_code=409, details=extra
            )
        if isinstance(exc, MissingProjectReferenceError):
            return self._error_response(
                "missing_project_reference",
                str(exc),
                status_code=404,
                details={**extra, "ref_kind": exc.ref_kind, "ref_id": exc.ref_id},
            )
        if isinstance(exc, KillSwitchActiveError):
            raw_spent = getattr(exc, "run_credits_spent", 0)
            spent = (
                int(raw_spent)
                if isinstance(raw_spent, int) and not isinstance(raw_spent, bool) and raw_spent > 0
                else 0
            )
            return self._error_response(
                "kill_switch_active",
                str(exc),
                status_code=409,
                details={"credits_spent": spent, **extra},
            )
        if isinstance(exc, QuotaCapExceededError):
            raw_spent = getattr(exc, "run_credits_spent", 0)
            spent = (
                int(raw_spent)
                if isinstance(raw_spent, int) and not isinstance(raw_spent, bool) and raw_spent > 0
                else 0
            )
            return self._error_response(
                "quota_cap_exceeded",
                str(exc),
                status_code=409,
                details={"credits_spent": spent, **extra},
            )
        if isinstance(exc, CreditGovernorError):
            raw_spent = getattr(exc, "run_credits_spent", 0)
            spent = (
                int(raw_spent)
                if isinstance(raw_spent, int) and not isinstance(raw_spent, bool) and raw_spent > 0
                else 0
            )
            return self._error_response(
                "credit_governor_error",
                str(exc),
                status_code=400,
                details={"credits_spent": spent, **extra},
            )
        if isinstance(exc, PluginNotFoundError):
            return self._error_response(
                "plugin_not_found", str(exc), status_code=404, details=extra
            )
        if isinstance(exc, ValidationError):
            validation_errors = [
                {
                    "field": ".".join(str(part) for part in err.get("loc", ())),
                    "message": str(err.get("msg", "")),
                    "type": str(err.get("type", "")),
                }
                for err in exc.errors()
            ]
            return self._error_response(
                "validation_error",
                str(exc),
                status_code=422,
                details={**extra, "validation_errors": validation_errors},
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
        spec_json = serialize_project_spec_json(spec)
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
        """Create or update a project from VIDEO.md (preferred) or canonical JSON.

        Args:
            video_md: VIDEO.md text (frontmatter + "## Beat" sections). Preferred input;
                grammar and examples: resource persiancraft://docs/video-md.
            spec_json: Full ProjectSpecV1 JSON (object or string). Advanced; use only when
                you already have a valid spec. Provide exactly one of video_md / spec_json.
            project_id: Optional safe id ([A-Za-z0-9_-], <=64). Overrides any id in the
                input. If both are missing the id is derived from the title (Persian-only
                titles share one fallback id, so always give one).
            capsule_id: Genre capsule id from catalog_list(kind="capsules"), for example
                "persian_explainer". It sets style, scene type, timing and tone.

        Returns:
            {ok, project_id, beat_count, genre_capsule_id, require_hero_approval,
            hero_approved, video_md (normalized)}. Next step: project_lint(project_id).

        Example:
            project_create_or_update(video_md="---\\ntitle: ...\\n---\\n## Beat b1 [hook]\\n...",
            capsule_id="persian_explainer")
        """
        has_video_md = video_md is not None
        has_spec_json = spec_json is not None
        if has_video_md == has_spec_json:
            return self._error_response(
                "invalid_input",
                "Provide exactly one of 'video_md' or 'spec_json'.",
                status_code=400,
            )

        director = self._get_markdown_director()
        input_repairs: list[str] = []
        try:
            if video_md is not None:
                spec, input_repairs = await asyncio.to_thread(
                    director.parse_video_md_with_report,
                    video_md,
                    project_id=project_id,
                    capsule_id=capsule_id,
                    config_dir=self.container.settings.resolved_config_dir(),
                )
            elif isinstance(spec_json, (str, dict)):
                raw_spec = json.loads(spec_json) if isinstance(spec_json, str) else spec_json
                if not isinstance(raw_spec, dict):
                    raise ValueError("spec_json must decode to a JSON object.")
                prepared, input_repairs = prepare_project_input(raw_spec)
                spec = ProjectSpecV1.model_validate(prepared)
            else:
                return self._error_response(
                    "invalid_input",
                    "spec_json must be a JSON string or object dict.",
                    status_code=400,
                )

            # An explicit project_id argument always wins (VIDEO.md frontmatter id or JSON id).
            if project_id is not None and project_id.strip():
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
                "input_repairs": input_repairs,
                "video_md": dumped_md,
            }
        )

    async def rework_beat(
        self,
        project_id: str,
        beat_id: str,
        *,
        display_text: str | None = None,
        tts_text: str | None = None,
        target_duration_ms: int | None = None,
        scene_type: str | None = None,
        scene_props: dict[str, Any] | None = None,
        visual_mode: Literal[
            "hero_art", "real_photo", "vector_motion", "user_upload", "video_plate"
        ]
        | None = None,
        transition_in: TransitionInKind | None = None,
        stitch_prosody: bool = False,
        expected_updated_at: str | None = None,
    ) -> dict[str, Any]:
        """Surgically patch a single beat while preserving untouched audio block CAS keys.

        Args:
            project_id: Saved project identifier.
            beat_id: Target beat ID inside the project to modify.
            display_text: Optional replacement on-screen Persian caption text.
            tts_text: Optional replacement spoken TTS script (dual-track preserved).
            target_duration_ms: Optional replacement duration in milliseconds (400..30000).
            scene_type: Optional replacement scene template id.
            scene_props: Optional partial dict merged into the target beat's scene_props.
            visual_mode: Optional replacement visual mode.
            transition_in: Optional replacement incoming transition kind.
            stitch_prosody: Compute Audio CAS impact for stitched body prosody mode.
            expected_updated_at: Optional optimistic-concurrency timestamp guard.

        Returns:
            {ok, project_id, beat_id, updated_fields, updated_beat, hero_approved,
            lint_passed, lint_issues, affected_block_indices, preserved_block_cache_keys,
            invalidated_block_cache_keys, updated_at}.
        """
        patch_fields: dict[str, Any] = {}
        if display_text is not None:
            patch_fields["display_text"] = display_text
        if tts_text is not None:
            patch_fields["tts_text"] = tts_text
        if target_duration_ms is not None:
            patch_fields["target_duration_ms"] = target_duration_ms
        if scene_type is not None:
            patch_fields["scene_type"] = scene_type
        if scene_props is not None:
            if not isinstance(scene_props, dict):
                return self._error_response(
                    "invalid_input",
                    "scene_props must be a JSON object.",
                    status_code=400,
                )
            patch_fields["scene_props"] = scene_props
        if visual_mode is not None:
            patch_fields["visual_mode"] = visual_mode
        if transition_in is not None:
            patch_fields["transition_in"] = transition_in

        if not patch_fields:
            return self._error_response(
                "invalid_input",
                "Provide at least one beat field to rework.",
                status_code=400,
            )

        clean_beat_id = str(beat_id or "").strip()
        if not clean_beat_id:
            return self._error_response(
                "invalid_input",
                "beat_id must be a non-empty string.",
                status_code=400,
            )

        captured: dict[str, Any] = {}

        def _apply_rework() -> tuple[dict[str, Any], ProjectSpecV1, ProjectSpecV1, BeatSpec]:
            def _updater(
                live_row: dict[str, Any], _now_iso: str
            ) -> tuple[str, str, str, str | None, str | None]:
                raw_spec = json.loads(str(live_row["spec_json"]))
                if not isinstance(raw_spec, dict):
                    raise ValueError("Stored project spec_json must be a JSON object.")
                before_spec = validate_stored_project_dict(raw_spec)
                raw_beats = raw_spec.get("beats")
                if not isinstance(raw_beats, list):
                    raise ValueError("Stored project beats must be a list.")
                target_idx: int | None = None
                for idx, beat in enumerate(before_spec.beats):
                    if beat.id == clean_beat_id:
                        target_idx = idx
                        break
                if target_idx is None or target_idx >= len(raw_beats):
                    raise _BeatNotFoundError(
                        f"Beat '{clean_beat_id}' not found in project '{project_id}'"
                    )

                old_beat = before_spec.beats[target_idx]
                old_raw_beat = raw_beats[target_idx]
                updated_beat_data = (
                    dict(old_raw_beat)
                    if isinstance(old_raw_beat, dict)
                    else old_beat.model_dump(exclude_unset=True)
                )
                for field_name, field_val in patch_fields.items():
                    if field_name == "scene_props":
                        merged_props = dict(old_beat.scene_props)
                        merged_props.update(field_val)
                        updated_beat_data["scene_props"] = merged_props
                    else:
                        updated_beat_data[field_name] = field_val
                new_beat = BeatSpec.model_validate(
                    updated_beat_data,
                    context={"allow_legacy_beat_ids": True},
                )
                new_raw_beats = list(raw_beats)
                new_raw_beats[target_idx] = updated_beat_data

                raw_ext = raw_spec.get("extensions")
                new_ext = dict(raw_ext) if isinstance(raw_ext, dict) else {}
                new_ext["hero_approved"] = False
                new_ext.pop("hero_approved_at", None)
                new_ext.pop("hero_approved_contact_sheet_path", None)

                after_raw_spec = dict(raw_spec)
                after_raw_spec["beats"] = new_raw_beats
                after_raw_spec["extensions"] = new_ext
                after_spec = validate_stored_project_dict(after_raw_spec)
                after_spec = normalize_project_references(after_spec)
                captured["before_spec"] = before_spec
                captured["after_spec"] = after_spec
                captured["updated_beat"] = new_beat
                return (
                    after_spec.project_meta.title,
                    after_spec.project_meta.status.value,
                    serialize_project_spec_json(after_spec),
                    after_spec.project_meta.brand_kit_id,
                    after_spec.project_meta.ad_campaign_id,
                )

            updated_row = self.container.db.update_project_spec_atomic(
                project_id,
                _updater,
                expected_updated_at=expected_updated_at,
            )
            if updated_row is None:
                raise ProjectNotFoundError(f"Project '{project_id}' not found")
            return (
                updated_row,
                captured["before_spec"],
                captured["after_spec"],
                captured["updated_beat"],
            )

        try:
            updated_row, before_spec, after_spec, updated_beat = await asyncio.to_thread(
                _apply_rework
            )
            _loaded_spec, brand_kit, ad_campaign = await asyncio.to_thread(
                self.container.load_project_context,
                project_id,
                require_references=False,
            )
            before_eff = resolve_effective_spec(before_spec, brand_kit)
            after_eff = resolve_effective_spec(after_spec, brand_kit)
            use_stitch = bool(
                stitch_prosody and after_eff.audio_config.voice_provider == "elevenlabs_rest"
            )
            before_blocks = build_semantic_audio_blocks(
                before_eff, stitch_body_context=use_stitch
            )
            after_blocks = build_semantic_audio_blocks(
                after_eff, stitch_body_context=use_stitch
            )
            before_by_idx = {blk.block_index: blk.cache_key for blk in before_blocks}

            preserved_keys: list[str] = []
            invalidated_keys: list[str] = []
            affected_indices: list[int] = []
            for blk in after_blocks:
                prev_key = before_by_idx.get(blk.block_index)
                if prev_key == blk.cache_key:
                    preserved_keys.append(blk.cache_key)
                else:
                    invalidated_keys.append(blk.cache_key)
                    affected_indices.append(blk.block_index)

            lint_report = await asyncio.to_thread(
                self.container.linter.lint,
                after_eff,
                brand_kit=brand_kit,
                ad_campaign=ad_campaign,
                safe_zones_path=self.container.safe_zones_path(),
                live_run=True,
            )
        except Exception as exc:
            return self._exception_to_error(exc)

        return redact_value(
            {
                "ok": True,
                "project_id": project_id,
                "beat_id": clean_beat_id,
                "updated_fields": sorted(patch_fields.keys()),
                "updated_beat": updated_beat.model_dump(mode="json"),
                "hero_approved": bool(after_spec.extensions.get("hero_approved")),
                "lint_passed": lint_report.passed,
                "lint_issues": [
                    issue.model_dump(mode="json") for issue in lint_report.issues
                ],
                "affected_block_indices": affected_indices,
                "preserved_block_cache_keys": preserved_keys,
                "invalidated_block_cache_keys": invalidated_keys,
                "updated_at": updated_row.get("updated_at"),
            }
        )

    async def project_lint(
        self,
        project_id: str,
        *,
        aspect_ratio: AspectRatio | None = None,
        live_run: bool = True,
    ) -> dict[str, Any]:
        """Check a saved project with the deterministic linter, as a live run would (no spend).

        Args:
            project_id: Id returned by project_create_or_update.
            aspect_ratio: Optional override: "9:16", "16:9", "1:1" or "4:5".
            live_run: When True (default), treat live blockers (R11/R23) as ERROR; set False
                for draft-only WARN mode.

        Returns:
            {ok, passed, qa_report{issues[{rule_id, severity, beat_id, message}]}}.
            Fix every ERROR issue and lint again until passed is true. WARN issues are
            advisory.
        """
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
                live_run=live_run,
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
        stitch_prosody: bool = False,
    ) -> dict[str, Any]:
        """Estimate the TTS credits a live run would spend (dry run, spends nothing).

        Args:
            project_id: Id of a saved project.
            promo_mult: Credit multiplier, >0 and <=2 (1.0 = list price).
            aspect_ratio: Optional override: "9:16", "16:9", "1:1" or "4:5".
            stitch_prosody: Opt in to sequential ElevenLabs prosody stitching across
                body blocks (default false). Pass the same value to estimate_credits and
                approve_and_render so cached stitched blocks are quoted accurately.

        Returns:
            {ok, credits_estimated, blocks_total, blocks_cached, credits_spent: 0,
            qa_passed, ledger_summary}. Pass credits_estimated as expected_max_credits to
            approve_and_render (using the same stitch_prosody value) once the user accepts
            the cost.
        """
        try:
            validated_aspect = _validate_optional_aspect_ratio(aspect_ratio)
            res = await self.runner.run(
                project_id,
                PipelineRunOptions(
                    dry_run=True,
                    promo_mult=promo_mult,
                    aspect_ratio=validated_aspect,
                    stitch_prosody=stitch_prosody,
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
        frame_format: FrameFormat = "jpeg",
        jpeg_quality: JpegQuality = 85,
    ) -> dict[str, Any]:
        """Render still preview frames at given times (no credit spend).

        Args:
            project_id: Id of a saved project.
            timestamps_ms: Millisecond offsets as a list or comma string, e.g. "0,1500".
            aspect_ratio: Optional override: "9:16", "16:9", "1:1" or "4:5".
            frame_format: "jpeg" or "png".
            jpeg_quality: 1-100.

        Returns:
            {ok, mode ("rendered" or "queued"), images[paths], credits_spent: 0}.
        """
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
        cols: GridSize = 3,
        rows: GridSize = 2,
        aspect_ratio: AspectRatio | None = None,
        frame_format: FrameFormat = "jpeg",
        jpeg_quality: JpegQuality = 85,
    ) -> dict[str, Any]:
        """Render the hero contact sheet used for visual approval (no credit spend).

        Args:
            project_id: Id of a saved project.
            cols: Columns 1-6. rows: Rows 1-6 (max 24 cells).
            aspect_ratio: Optional override: "9:16", "16:9", "1:1" or "4:5".
            frame_format: "jpeg" or "png". jpeg_quality: 1-100.

        Returns:
            {ok, mode, contact_sheet_path, credits_spent: 0}. Look at the image, then pass
            contact_sheet_path to approve_and_render(approve_hero=true, ...).
        """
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
        approve_hero: bool = False,
        contact_sheet_path: str | None = None,
        note: str | None = None,
        dry_run: bool = False,
        execute_render: bool = False,
        aspect_ratio: AspectRatio | None = None,
        expected_max_credits: CreditBudget = 0,
        promo_mult: PromoMult = 1.0,
        include_clean_plate: bool = False,
        include_hook_ab: bool = False,
        stitch_prosody: bool = False,
        render_tier: Literal["draft_360p12", "preview_540p24", "studio_1080p30"] | None = None,
    ) -> dict[str, Any]:
        """Approve the hero contact sheet (optional) and run the full pipeline.

        Preconditions: project_lint passed; for capsules that need approval you looked at
        preview_contact_sheet output; the user accepted the estimate_credits cost.

        Args:
            project_id: Id of a saved project.
            approve_hero: Record approval of the hero contact sheet. Requires
                contact_sheet_path from preview_contact_sheet. Default false.
            contact_sheet_path: Path returned by preview_contact_sheet.
            note: Optional approval note.
            dry_run: true = plan only, no spend, no render.
            execute_render: true = render the MP4 in this process. Leave false on split
                deployments where a separate render worker produces the MP4.
            aspect_ratio: Optional override: "9:16", "16:9", "1:1" or "4:5".
            expected_max_credits: Max uncached credits this call may spend (0 = none).
            promo_mult: Credit multiplier, >0 and <=2.
            include_clean_plate / include_hook_ab: Extra deliverables.
            stitch_prosody: Opt in to sequential ElevenLabs prosody stitching across
                body blocks (default false).
            render_tier: Optional 3-tier progressive render quality
                ("draft_360p12", "preview_540p24", or "studio_1080p30").

        Returns:
            {ok, final_stage, qa_passed, credits_spent, rendered_mp4_path, video_ready,
            next_action, ...}. The video is finished only when video_ready is true.

        Example:
            approve_and_render("my_project", approve_hero=true,
            contact_sheet_path="<path>", expected_max_credits=420, execute_render=true)
        """
        try:
            validated_aspect = _validate_optional_aspect_ratio(aspect_ratio)
            if approve_hero:
                resolved_sheet = await asyncio.to_thread(
                    self._resolve_contact_sheet_path, contact_sheet_path
                )
                await asyncio.to_thread(
                    self.runner.approve_hero,
                    project_id,
                    contact_sheet_path=resolved_sheet,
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
                    stitch_prosody=stitch_prosody,
                    hero_approved=False,
                    render_tier=render_tier,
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
            if await asyncio.to_thread(candidate_bundle.is_file):
                render_bundle_path = str(candidate_bundle)

        video_ready = await asyncio.to_thread(_video_ready, render_manifest, res.qa_passed)
        return redact_value(
            {
                "ok": True,
                "video_ready": video_ready,
                "next_action": _render_next_action(
                    dry_run=res.dry_run, execute_render=execute_render, video_ready=video_ready
                ),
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
                "qa_receipt_path": render_manifest.get("qa_receipt_path"),
                "media_qa_verdict": render_manifest.get("media_qa_verdict"),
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
        expected_max_credits: CreditBudget = 0,
        promo_mult: PromoMult = 1.0,
        stitch_prosody: bool = False,
        render_tier: Literal["draft_360p12", "preview_540p24", "studio_1080p30"] | None = None,
    ) -> dict[str, Any]:
        """Render one project in several aspect ratios, reusing cached audio (0 extra credits).

        Run approve_and_render first; later ratios reuse its audio cache.

        Args:
            project_id: Id of a saved project.
            aspect_ratios: Subset of ["9:16", "16:9", "1:1", "4:5"] (default: all four).
            dry_run: true = plan only. execute_render: true = render MP4s in this process.
            hero_approved: Retained for signature compatibility only; callers cannot bypass
                persisted hero approval. Passing true without persisted approval fails closed
                with HTTP 412 (`contact_sheet_required`). Approve via
                `approve_and_render(approve_hero=true, contact_sheet_path=...)` first.
            expected_max_credits: Max uncached credits per run (0 = none).
            promo_mult: Credit multiplier, >0 and <=2.
            stitch_prosody: Opt in to sequential ElevenLabs prosody stitching across
                body blocks (default false). Pass the same stitch_prosody value used
                with estimate_credits and approve_and_render so cached audio is reused
                at 0 credits.
            render_tier: Optional 3-tier progressive render quality
                ("draft_360p12", "preview_540p24", or "studio_1080p30").

        Returns:
            {ok, runs[{aspect_ratio, final_stage, qa_passed, rendered_mp4_path,
            video_ready, qa_receipt_path, media_qa_verdict}], all_videos_ready,
            next_action, total_credits_spent}.
        """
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

        if hero_approved:
            try:
                persisted_ok = await asyncio.to_thread(
                    self.runner.has_persisted_hero_approval, project_id
                )
            except Exception as exc:
                return self._exception_to_error(exc)
            if not persisted_ok:
                return self._error_response(
                    "contact_sheet_required",
                    (
                        "hero_approved=True cannot bypass persisted hero approval. "
                        "Inspect the contact sheet and call "
                        "approve_and_render(approve_hero=true, contact_sheet_path=...) first."
                    ),
                    status_code=412,
                    details={"project_id": project_id, "credits_spent": 0},
                )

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
                        stitch_prosody=stitch_prosody,
                        hero_approved=False,
                        render_tier=render_tier,
                    ),
                    synthesizer=self._synthesizer,
                )
            except Exception as exc:
                if isinstance(exc, PipelineExecutionError):
                    run_spent = int(exc.details.get("run_credits_spent") or 0)
                else:
                    raw_run_spent = getattr(exc, "run_credits_spent", 0)
                    run_spent = (
                        int(raw_run_spent)
                        if (
                            isinstance(raw_run_spent, int)
                            and not isinstance(raw_run_spent, bool)
                            and raw_run_spent > 0
                        )
                        else 0
                    )
                err_payload = self._exception_to_error(
                    exc,
                    extra_details={
                        "failed_aspect_ratio": ratio,
                        "completed_aspect_ratios": [r["aspect_ratio"] for r in runs],
                    },
                )
                err_payload["error"]["details"]["credits_spent"] = total_credits_spent + run_spent
                return err_payload

            total_credits_spent += res.credits_spent
            total_blocks_cached += res.blocks_cached
            total_blocks_synthesized += res.blocks_synthesized
            render_manifest = dict(res.render_bundle.get("render_manifest") or {})
            run_video_ready = await asyncio.to_thread(_video_ready, render_manifest, res.qa_passed)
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
                    "video_ready": run_video_ready,
                    "qa_receipt_path": render_manifest.get("qa_receipt_path"),
                    "media_qa_verdict": render_manifest.get("media_qa_verdict"),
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
                "all_videos_ready": bool(runs) and all(r["video_ready"] for r in runs),
                "next_action": _render_next_action(
                    dry_run=dry_run,
                    execute_render=execute_render,
                    video_ready=bool(runs) and all(r["video_ready"] for r in runs),
                ),
                "runs": runs,
            }
        )

    async def export_nle_and_platforms(
        self,
        project_id: str,
        *,
        aspect_ratio: AspectRatio | None = None,
    ) -> dict[str, Any]:
        """Build multi-platform publish sheets (YouTube, Aparat, Telegram, disclosure checklists)
        and a structured timeline summary.

        Args:
            project_id: Id of a saved project.
            aspect_ratio: Optional override: "9:16", "16:9", "1:1" or "4:5".

        Returns:
            {ok, platform_manifest, nle_timeline_summary{fps, width, height, beat_count}}.
        """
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
        kind: Literal["all", "themes", "capsules", "plugins", "tones", "scenes", "schema"] = "all",
    ) -> dict[str, Any]:
        """List the valid ids you may use: capsules, themes, tones, scenes, plugins (or schema).

        Args:
            kind: "all", "capsules", "themes", "tones", "scenes", "plugins", or opt-in "schema"
                (excluded from "all" to keep responses compact).

        Returns:
            {ok, capsules[...], themes[...], tones[...], scenes[...], plugins[...]} (or for
            kind="schema": {ok, kind, project_spec_schema, scene_props_contracts}).
            Call this before writing VIDEO.md; never invent ids.
        """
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
            if kind == "schema":
                payload["project_spec_schema"] = ProjectSpecV1.model_json_schema()
                payload["scene_props_contracts"] = dict(SCENE_CONTENT_HINTS)
        except Exception as exc:
            return self._exception_to_error(exc)

        return redact_value(payload)

    async def studio_health(self, receipt_path: str | None = None) -> dict[str, Any]:
        """Report studio health: plugins, credit ledger, kill switch, RAM/disk, runtime profile.

        Args:
            receipt_path: Optional path to a `qa_receipt.json` inside the studio data dir
                to verify against its SHA-256 and rendered artifact.

        Returns:
            {ok, kill_switch_active, ledger_summary, resources, plugins_health,
            split_render_worker, receipt_verification?}. If kill_switch_active is true,
            do not attempt live runs.
        """
        receipt_verification: dict[str, Any] | None = None
        candidate_receipt: Path | None = None
        allowed_roots: tuple[Path, ...] = ()
        if receipt_path is not None:
            if not isinstance(receipt_path, str) or not receipt_path.strip():
                return self._error_response(
                    "invalid_argument",
                    "receipt_path must be a non-empty path.",
                    status_code=400,
                )
            def _resolve_receipt_target(raw_receipt: str) -> tuple[tuple[Path, ...], Path]:
                roots = self._allowed_studio_roots()
                data_root = roots[0]
                raw = Path(raw_receipt.strip()).expanduser()
                resolved = (raw if raw.is_absolute() else (data_root / raw)).resolve()
                return roots, resolved

            try:
                allowed_roots, candidate = await asyncio.to_thread(
                    _resolve_receipt_target, receipt_path
                )
            except (OSError, RuntimeError, ValueError) as exc:
                return self._error_response(
                    "invalid_argument",
                    f"invalid receipt_path: {exc}",
                    status_code=400,
                )
            if not any(candidate.is_relative_to(root) for root in allowed_roots):
                return self._error_response(
                    "invalid_argument",
                    "receipt_path must reside inside the studio data directory.",
                    status_code=400,
                )
            if not (
                fnmatch(candidate.name, "qa_receipt*.json")
                or fnmatch(candidate.name, "*.qa.json")
            ):
                return self._error_response(
                    "invalid_argument",
                    "receipt_path filename must match qa_receipt*.json or *.qa.json.",
                    status_code=400,
                )
            candidate_receipt = candidate

        try:
            if candidate_receipt is not None:
                if verify_receipt is _DEFAULT_VERIFY_RECEIPT:
                    ok, problems = await asyncio.to_thread(
                        verify_receipt,
                        candidate_receipt,
                        allowed_artifact_roots=allowed_roots,
                    )
                else:
                    ok, problems = await asyncio.to_thread(verify_receipt, candidate_receipt)
                receipt_verification = {
                    "ok": ok,
                    "problems": problems,
                    "receipt_path": str(candidate_receipt),
                }
            plugins_health = await asyncio.to_thread(self.container.registry.healthcheck_all)
            ledger_summary = await asyncio.to_thread(self._build_ledger_summary)
            resources = await asyncio.to_thread(
                lambda: probe_resources(self.container.settings.resolved_data_dir()).to_dict()
            )
            fastmcp_spec = await asyncio.to_thread(importlib.util.find_spec, "fastmcp")
            fastmcp_installed = fastmcp_spec is not None
        except Exception as exc:
            return self._exception_to_error(exc)

        payload: dict[str, Any] = {
            "ok": True,
            "runtime_profile": self.container.settings.runtime_profile,
            "split_render_worker": self.container.settings.split_render_worker,
            "fastmcp_installed": fastmcp_installed,
            "kill_switch_active": bool(ledger_summary["kill_switch_active"]),
            "ledger_summary": ledger_summary,
            "resources": resources,
            "plugins_health": plugins_health,
        }
        if receipt_verification is not None:
            payload["receipt_verification"] = receipt_verification
        return redact_value(payload)


# ---------------------------------------------------------------------------
# Lazy FastMCP Wiring, Guarded Streamable HTTP App & CLI Entrypoint
# ---------------------------------------------------------------------------


def _redact_mcp_error(exc: Exception) -> Exception:
    """Scrub secrets from an exception or FastMCP McpError before wire emission."""
    err_data = getattr(exc, "error", None)
    if err_data is not None and isinstance(getattr(err_data, "message", None), str):
        redacted_msg = redact_secrets(err_data.message)
        has_data = hasattr(err_data, "data") and getattr(err_data, "data", None) is not None
        redacted_data = redact_value(err_data.data) if has_data else None
        try:
            err_data.message = redacted_msg
            if has_data:
                err_data.data = redacted_data
        except (AttributeError, TypeError, ValueError):
            model_copy = getattr(err_data, "model_copy", None)
            if callable(model_copy):
                update: dict[str, Any] = {"message": redacted_msg}
                if has_data:
                    update["data"] = redacted_data
                new_err_data = model_copy(update=update)
                try:
                    return type(exc)(new_err_data)
                except Exception:
                    return RuntimeError(redacted_msg)
            return RuntimeError(redacted_msg)
        if exc.args:
            exc.args = tuple(
                redact_secrets(arg) if isinstance(arg, str) else arg for arg in exc.args
            )
        return exc

    if exc.args:
        redacted_args = tuple(
            redact_secrets(arg)
            if isinstance(arg, str)
            else redact_value(arg)
            if isinstance(arg, (bytes, bytearray, dict, list))
            else arg
            for arg in exc.args
        )
        try:
            exc.args = redacted_args
        except (AttributeError, TypeError):
            return RuntimeError(redact_secrets(str(exc)))
    raw_str = str(exc)
    redacted_str = redact_secrets(raw_str)
    if redacted_str != raw_str:
        return RuntimeError(redacted_str)
    return exc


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

    mcp = resolved_cls(
        name, **_supported_kwargs(resolved_cls, instructions=AGENT_WORKFLOW_INSTRUCTIONS)
    )
    add_middleware = getattr(mcp, "add_middleware", None)
    if callable(add_middleware):
        try:
            eh_mod = importlib.import_module("fastmcp.server.middleware.error_handling")
            eh_cls = getattr(eh_mod, "ErrorHandlingMiddleware", None)
            if isinstance(eh_cls, type):

                class _RedactingErrorHandlingMiddleware(eh_cls):
                    def _transform_error(
                        self, error: Exception, *args: Any, **kwargs: Any
                    ) -> Exception:
                        parent_transform = getattr(super(), "_transform_error", None)
                        transformed = (
                            _invoke_parent_transform_error(
                                parent_transform, error, *args, **kwargs
                            )
                            if callable(parent_transform)
                            else error
                        )
                        return _redact_mcp_error(transformed)

                    async def on_message(self, context: Any, call_next: Any) -> Any:
                        parent_on_message = getattr(super(), "on_message", None)
                        if not callable(parent_on_message):
                            try:
                                return await call_next(context)
                            except Exception as exc:
                                raise _redact_mcp_error(exc) from None
                        try:
                            return await parent_on_message(context, call_next)
                        except Exception as exc:
                            raise _redact_mcp_error(exc) from None

                add_middleware(
                    _RedactingErrorHandlingMiddleware(
                        **_supported_kwargs(
                            eh_cls,
                            include_traceback=False,
                            transform_errors=True,
                        )
                    )
                )
        except ImportError:
            pass
    for tool_name in TOOL_NAMES:
        method = getattr(toolset, tool_name)
        mcp.tool(name=tool_name)(method)
    register_resource = getattr(mcp, "resource", None)
    if callable(register_resource):
        for uri, doc_name in AGENT_DOC_RESOURCES.items():
            register_resource(uri)(_make_doc_reader(doc_name))
    return mcp


AGENT_DOC_RESOURCES: dict[str, str] = {
    "persiancraft://docs/agent-workflow": "agent_workflow.md",
    "persiancraft://docs/video-md": "video_md.md",
    "persiancraft://docs/tiers": "tiers.md",
}


def _invoke_parent_transform_error(
    parent_transform: Any,
    error: Exception,
    *args: Any,
    **kwargs: Any,
) -> Exception:
    """Forward `(error, *args, **kwargs)` to fastmcp 4.2.9+ parents, or 1-arg doubles."""
    try:
        sig = inspect.signature(parent_transform)
    except (TypeError, ValueError):
        return parent_transform(error, *args, **kwargs)
    try:
        sig.bind(error, *args, **kwargs)
    except TypeError:
        if args or kwargs:
            try:
                sig.bind(error)
            except TypeError:
                pass
            else:
                return parent_transform(error)
        return parent_transform(error, *args, **kwargs)
    return parent_transform(error, *args, **kwargs)


def _supported_kwargs(target: Any, **candidates: Any) -> dict[str, Any]:
    """Keep only keyword arguments the target callable accepts (optional-extra tolerant)."""
    try:
        params = inspect.signature(target).parameters
    except (TypeError, ValueError):
        return {}
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(candidates)
    return {k: v for k, v in candidates.items() if k in params}


def load_agent_doc(doc_name: str) -> str:
    """Return a packaged agent guide (persiancraft/agent_docs/<doc_name>)."""
    allowed = set(AGENT_DOC_RESOURCES.values())
    if doc_name not in allowed:
        raise ValueError(f"Unknown agent doc {doc_name!r}; expected one of: {sorted(allowed)}")
    return (Path(__file__).resolve().parent / "agent_docs" / doc_name).read_text(encoding="utf-8")


def _make_doc_reader(doc_name: str) -> Callable[[], str]:
    def _read_doc() -> str:
        return load_agent_doc(doc_name)

    _read_doc.__name__ = f"read_{doc_name.replace('.', '_')}"
    _read_doc.__doc__ = f"PersianCraft agent guide: {doc_name}"
    return _read_doc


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
        container.close_sync()


if __name__ == "__main__":
    raise SystemExit(main())
