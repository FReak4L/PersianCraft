"""Modular 9-contract pipeline orchestrator with 2-phase credit safety, CAS resume, and SSE."""

from __future__ import annotations

import asyncio
import binascii
import contextlib
import errno
import functools
import hashlib
import inspect
import io
import json
import logging
import math
import os
import re
import shutil
import stat
import struct
import subprocess
import tempfile
import threading
import uuid
import wave
from collections import OrderedDict, deque
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from persiancraft import __version__
from persiancraft.compositor.graph import resolve_effective_spec, resolve_safe_area_rect
from persiancraft.compositor.scene_content import fill_scene_text_defaults
from persiancraft.core.capsules import resolve_project_render_profile
from persiancraft.core.cas import (
    _is_valid_mpeg_frame_sync,
    build_semantic_audio_blocks,
    build_whole_project_local_audio_block,
    compute_legacy_dry_mono_cache_keys,
    is_compatible_legacy_cas_entry,
    prepare_billable_audio_blocks,
    resolve_billable_tts_text,
)
from persiancraft.core.container import (
    MissingProjectReferenceError,
    ProjectNotFoundError,
    StudioContainer,
    normalize_project_references,
)
from persiancraft.core.db import (
    ProjectRevisionConflictError,
    serialize_project_spec_json,
    utc_now_iso,
)
from persiancraft.core.domain import (
    AdCampaignSpec,
    AnchorPosition,
    AudioBlockSpec,
    BeatSpec,
    BrandKitSpec,
    CompositionGraphV1,
    JobStage,
    OverlayLayerSpec,
    PluginKind,
    ProjectSpecV1,
    QAReportV1,
    ResolvedOverlayLayer,
    SafeZoneProfileName,
    TimeWindowMs,
    WordTimelineV1,
    WordTiming,
    validate_stored_project_dict,
    validate_stored_project_json,
)
from persiancraft.core.governor import InsufficientResourcesError, ResourceGovernorError
from persiancraft.core.hooks import HookEvent
from persiancraft.core.ledger import (
    CreditGovernorError,
    KillSwitchActiveError,
    estimate_tts_credits,
    usd_to_canonical_credits,
)
from persiancraft.core.persian import normalize_persian, strip_audio_tags
from persiancraft.core.plugins import PluginNotFoundError
from persiancraft.core.security import SecurityViolationError, redact_secrets, redact_value
from persiancraft.core.themes import (
    DEFAULT_STYLE_PACK_ID,
    RenderProfileSpec,
    resolve_theme_tokens,
)
from persiancraft.pipeline.media_qa import (
    MediaExpectations,
    run_media_qa,
    verify_receipt,
    write_receipt,
)
from persiancraft.providers.audio.master import (
    compute_voice_spectral_carve_bands,
    merge_narration_duck_windows,
    parse_loudnorm_pass1_json,
    resolve_effective_post_atempo,
    resolve_mastering_profile,
)
from persiancraft.providers.audio.sfx_bus import mix_sfx_bus
from persiancraft.providers.audio.sfx_vault import SfxVault
from persiancraft.providers.export.adapters import resolve_publish_sheet_exporter
from persiancraft.providers.render.ffmpeg_spec import (
    ALLOWED_XFADE_TRANSITIONS,
    build_chrome_sandbox_flags,
    build_hybrid_concat_copy_cmd,
    build_hybrid_xfade_cmd,
    format_concat_manifest,
)
from persiancraft.providers.voice.elevenlabs_rest import (
    HistoryLookupIncompleteError,
    hold_product_semaphore,
    supports_request_stitching,
)

_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_ASCII_WS_RE = re.compile(r"[ \t\r\n]+")
_NBSP_SPACE_RE = re.compile(r"[\u00a0\u202f\u2007]")
logger = logging.getLogger(__name__)

_RTL_LANG_PREFIXES: frozenset[str] = frozenset({"fa", "ar", "he", "ur", "ps", "ku"})
_BEAT_TRANSITION_TO_XFADE: dict[str, str] = {
    "cut": "none",
    "none": "none",
    "crossfade": "fade",
    "slide_rtl": "slideleft",
    "zoom_through": "zoomin",
    "wipe": "wipeleft",
    "camera_flow": "none",
    "whip_pan_rtl": "slideleft",
    "whip_pan_ltr": "slideright",
    "whip_pan_up": "slideup",
    "whip_pan_down": "slidedown",
    "match_morph": "fade",
    "ink_wipe": "wipeleft",
    "iris_reveal": "circleopen",
    "blueprint_wipe": "wipeleft",
    "paper_snap": "slideup",
    "warm_dissolve": "fade",
    "smash_cut": "none",
    "freeze_scratch": "fade",
    "gutter_zoom": "zoomin",
    "occluder_wipe": "wipeleft",
    "light_leak_flash": "fadewhite",
    "paper_rip_wipe": "wipeleft",
    "venetian_wipe": "horzopen",
    "zoom_punch_beat": "zoomin",
}
_WAV_HEADER_MAX_CHUNKS = 128
_WAV_SUBFORMAT_PCM_GUID = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
_WAV_SUBFORMAT_IEEE_FLOAT_GUID = (
    b"\x03\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
)
_WAV_MAX_RIFF_DATA_BYTES = 0xFFFFFFFF - 36
_PCM_STREAM_CHUNK_BYTES = 65_536

_ASPECT_DIMENSIONS: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
}

_SAFE_ZONES_BY_ASPECT: dict[str, frozenset[str]] = {
    "9:16": frozenset(
        {"youtube_shorts", "instagram_reels", "tiktok", "universal", "triple_safe"}
    ),
    "16:9": frozenset({"youtube_16x9", "aparat_16x9"}),
    "1:1": frozenset({"square_1x1"}),
    "4:5": frozenset({"instagram_feed_4x5"}),
}

_DEFAULT_SAFE_ZONE_BY_ASPECT: dict[str, SafeZoneProfileName] = {
    "9:16": "universal",
    "16:9": "youtube_16x9",
    "1:1": "square_1x1",
    "4:5": "instagram_feed_4x5",
}

_REAL_AUDIO_EXTS: frozenset[str] = frozenset(
    {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus", ".pcm"}
)
_PCM_SAMPLE_RATE_RE = re.compile(r"^pcm_(\d{4,6})$", re.IGNORECASE)
_G711_OUTPUT_FORMAT_RE = re.compile(r"^(u|mu|a)law(?:_(\d{4,6}))?$", re.IGNORECASE)


def _build_g711_tables() -> tuple[tuple[int, ...], tuple[int, ...]]:
    ulaw: list[int] = []
    alaw: list[int] = []
    for byte_val in range(256):
        u = (~byte_val) & 0xFF
        u_sign = u & 0x80
        u_exp = (u >> 4) & 0x07
        u_mant = u & 0x0F
        u_sample = (((u_mant << 3) + 0x84) << u_exp) - 0x84
        ulaw.append(-u_sample if u_sign else u_sample)

        a = byte_val ^ 0x55
        a_sign = a & 0x80
        a_exp = (a >> 4) & 0x07
        a_mant = a & 0x0F
        a_sample = ((a_mant << 4) + 8) if a_exp == 0 else (((a_mant << 4) + 0x108) << (a_exp - 1))
        alaw.append(a_sample if a_sign else -a_sample)
    return tuple(ulaw), tuple(alaw)


_ULAW_DECODE_TABLE, _ALAW_DECODE_TABLE = _build_g711_tables()


def _is_g711_output_format(raw_fmt: str | None) -> bool:
    return bool(isinstance(raw_fmt, str) and _G711_OUTPUT_FORMAT_RE.match(raw_fmt.strip()))


def _decode_g711_to_wav_bytes(raw_bytes: bytes, output_format: str) -> tuple[bytes, int]:
    """Decode headerless ITU-T G.711 u-law/A-law bytes into a mono 16-bit PCM RIFF/WAVE blob."""
    match = _G711_OUTPUT_FORMAT_RE.match(output_format.strip())
    if match is None:
        raise PipelineExecutionError(
            f"Unsupported G.711 output format '{output_format}'",
            status_code=422,
            code="unsupported_output_format",
            details={"output_format": output_format},
        )
    codec = match.group(1).lower()
    raw_rate = match.group(2)
    sample_rate = int(raw_rate) if raw_rate else 8000
    if not (4000 <= sample_rate <= 96000):
        raise PipelineExecutionError(
            f"Unsupported G.711 sample rate in '{output_format}'",
            status_code=422,
            code="unsupported_output_format",
            details={"output_format": output_format},
        )
    table = _ALAW_DECODE_TABLE if codec == "a" else _ULAW_DECODE_TABLE
    pcm_samples = [table[b] for b in raw_bytes]
    pcm_bytes = struct.pack(f"<{len(pcm_samples)}h", *pcm_samples) if pcm_samples else b""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue(), sample_rate
_SCENE_MEDIA_PROP_KEYS: tuple[str, ...] = (
    "image_url",
    "media_ref",
    "asset_ref",
    "video_plate_url",
    "hud_png_ref",
    "cutout_png_ref",
    "cutout_url",
    "subject_url",
    "background_url",
    "bg_url",
    "product_url",
)
_ENV_PLATE_PROP_KEYS: tuple[str, ...] = ("bg_plate", "mid_plate", "fg_plate")
_ENV_CONTAINER_KEYS: tuple[str, ...] = ("environment_props", "env_props")
_PHOTO_MEDIA_PROP_KEYS: tuple[str, ...] = ("image_url", "url", "plate")
_MAX_PHOTO_MEDIA_ITEMS = 12
_HUD_ANCHOR_PROP_KEY = "hud_anchors_json"
_REAL_PHOTO_FALLBACK_EXTS: frozenset[str] = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".avif"}
)
_AUDIO_RECOVERY_JOB_ID = "audio_recovery"


def _resolve_synthesizer_text_policy(
    voice_provider_id: str,
    synthesizer: Callable[..., Any] | None,
) -> tuple[Callable[[str, str], str] | None, bool]:
    """Return (text_normalizer, sanitize_for_rest) matching the selected synthesizer."""
    if synthesizer is not None:
        norm_fn = getattr(synthesizer, "normalize_text", None) or getattr(
            synthesizer, "prepare_tts_text", None
        )
        if callable(norm_fn):
            return norm_fn, False
        if bool(getattr(synthesizer, "uses_rest_text_sanitization", False)):
            return None, True
        return None, False
    return None, (voice_provider_id or "").strip().lower() == "elevenlabs_rest"


def _validate_real_photo_technical_fallback(
    asset_ref: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Validate real_photo technical path safety and extensions when real_photo_tasl is disabled."""
    errors: list[str] = []
    if not isinstance(asset_ref, str) or not _is_safe_asset_ref(asset_ref):
        errors.append("unsafe_or_empty_asset_ref")
    ext = (
        Path(asset_ref).suffix.lower()
        if isinstance(asset_ref, str) and "\x00" not in asset_ref
        else ""
    )
    if ext not in _REAL_PHOTO_FALLBACK_EXTS:
        errors.append(f"unsupported_extension:{ext}")
    return {
        "valid": len(errors) == 0,
        "provider_id": "real_photo_technical_fallback",
        "asset_ref": asset_ref,
        "errors": errors,
        "metadata": metadata,
    }


def _apply_aspect_ratio_override(
    spec: ProjectSpecV1,
    aspect_ratio: Literal["9:16", "16:9", "1:1", "4:5"] | None,
) -> ProjectSpecV1:
    """Apply an explicit aspect-ratio override to ProjectMeta before linting and composition."""
    if not aspect_ratio or aspect_ratio not in _ASPECT_DIMENSIONS:
        return spec
    width, height = _ASPECT_DIMENSIONS[aspect_ratio]
    current_profile = spec.project_meta.safe_zone_profile
    allowed_profiles = _SAFE_ZONES_BY_ASPECT[aspect_ratio]
    effective_profile: SafeZoneProfileName = (
        current_profile
        if current_profile in allowed_profiles
        else _DEFAULT_SAFE_ZONE_BY_ASPECT[aspect_ratio]
    )
    return spec.model_copy(
        update={
            "project_meta": spec.project_meta.model_copy(
                update={
                    "aspect_ratio": aspect_ratio,
                    "width": width,
                    "height": height,
                    "safe_zone_profile": effective_profile,
                }
            )
        }
    )


def _normalize_scene_asset_key(raw_ref: Any) -> str | None:
    """Normalize a scene_props media reference to a safe relative asset key or None."""
    if not isinstance(raw_ref, str):
        return None
    cleaned = raw_ref.strip()
    if not cleaned:
        return None
    if cleaned.startswith("/assets/"):
        cleaned = cleaned[len("/assets/") :]
    if not _is_safe_asset_ref(cleaned):
        return None
    return cleaned.lstrip("/")


_FORBIDDEN_PROP_KEYS: frozenset[str] = frozenset({"__proto__", "constructor", "prototype"})


def _strip_forbidden_prop_keys(value: Any, *, max_depth: int = 16) -> Any:
    """Recursively strip JS prototype-pollution keys from declarative beat props."""
    if max_depth <= 0:
        return [] if isinstance(value, list) else ({} if isinstance(value, dict) else value)
    if isinstance(value, dict):
        return {
            str(k): _strip_forbidden_prop_keys(v, max_depth=max_depth - 1)
            for k, v in value.items()
            if str(k) not in _FORBIDDEN_PROP_KEYS
        }
    if isinstance(value, list):
        return [_strip_forbidden_prop_keys(item, max_depth=max_depth - 1) for item in value]
    return value


def _iter_nested_scene_media_refs(scene_props: dict[str, Any]) -> list[tuple[str, Any]]:
    """Yield `(prop_key, raw_value)` for nested environment plates and comic panel images."""
    refs: list[tuple[str, Any]] = []
    for plate_key in _ENV_PLATE_PROP_KEYS:
        if plate_key in scene_props:
            refs.append((plate_key, scene_props.get(plate_key)))
    for container_key in _ENV_CONTAINER_KEYS:
        env_obj = scene_props.get(container_key)
        if isinstance(env_obj, dict):
            for plate_key in _ENV_PLATE_PROP_KEYS:
                if plate_key in env_obj:
                    refs.append((f"{container_key}.{plate_key}", env_obj.get(plate_key)))
    raw_panels = scene_props.get("panels")
    if isinstance(raw_panels, list):
        for idx, panel in enumerate(raw_panels[:12]):
            if isinstance(panel, dict) and "image_url" in panel:
                refs.append((f"panels[{idx}].image_url", panel.get("image_url")))
    raw_photo_media = scene_props.get("photo_media")
    if isinstance(raw_photo_media, list):
        for idx, item in enumerate(raw_photo_media[:_MAX_PHOTO_MEDIA_ITEMS]):
            if isinstance(item, dict):
                for media_key in _PHOTO_MEDIA_PROP_KEYS:
                    if media_key in item:
                        refs.append((f"photo_media[{idx}].{media_key}", item.get(media_key)))
    elif isinstance(raw_photo_media, dict):
        for media_key in _PHOTO_MEDIA_PROP_KEYS:
            if media_key in raw_photo_media:
                refs.append((f"photo_media.{media_key}", raw_photo_media.get(media_key)))
    return refs


def _sanitize_beat_scene_props(
    scene_props: dict[str, Any],
    assets_map: dict[str, str] | None,
) -> dict[str, Any]:
    """Map declared scene_props image/media refs to `/assets/<key>` and omit undeclared paths."""
    if not scene_props:
        return {}
    allowed_lookup: dict[str, str] = {}
    if isinstance(assets_map, dict):
        for key, value in assets_map.items():
            if not isinstance(key, str):
                continue
            norm_key = key.strip().lstrip("/")
            if not norm_key or not _is_safe_asset_ref(norm_key):
                continue
            allowed_lookup[norm_key] = norm_key
            if isinstance(value, str):
                norm_val = value.strip().lstrip("/")
                if norm_val and _is_safe_asset_ref(norm_val):
                    allowed_lookup.setdefault(norm_val, norm_key)

    cleaned: dict[str, Any] = _strip_forbidden_prop_keys(dict(scene_props))
    for prop_key in (*_SCENE_MEDIA_PROP_KEYS, *_ENV_PLATE_PROP_KEYS):
        if prop_key not in cleaned:
            continue
        norm_ref = _normalize_scene_asset_key(cleaned.get(prop_key))
        if norm_ref is not None and norm_ref in allowed_lookup:
            cleaned[prop_key] = f"/assets/{allowed_lookup[norm_ref]}"
        else:
            cleaned.pop(prop_key, None)
    for container_key in _ENV_CONTAINER_KEYS:
        raw_env = cleaned.get(container_key)
        if not isinstance(raw_env, dict):
            continue
        sanitized_env = dict(raw_env)
        for plate_key in _ENV_PLATE_PROP_KEYS:
            if plate_key not in sanitized_env:
                continue
            norm_ref = _normalize_scene_asset_key(sanitized_env.get(plate_key))
            if norm_ref is not None and norm_ref in allowed_lookup:
                sanitized_env[plate_key] = f"/assets/{allowed_lookup[norm_ref]}"
            else:
                sanitized_env.pop(plate_key, None)
        cleaned[container_key] = sanitized_env
    if isinstance(cleaned.get("panels"), list):
        sanitized_panels: list[Any] = []
        for panel in cleaned["panels"]:
            if isinstance(panel, dict) and "image_url" in panel:
                p_copy = dict(panel)
                norm_ref = _normalize_scene_asset_key(p_copy.get("image_url"))
                if norm_ref is not None and norm_ref in allowed_lookup:
                    p_copy["image_url"] = f"/assets/{allowed_lookup[norm_ref]}"
                else:
                    p_copy.pop("image_url", None)
                sanitized_panels.append(p_copy)
            else:
                sanitized_panels.append(panel)
        cleaned["panels"] = sanitized_panels
    raw_photo_media = cleaned.get("photo_media")
    if isinstance(raw_photo_media, list):
        sanitized_photo_media: list[Any] = []
        for item in raw_photo_media[:_MAX_PHOTO_MEDIA_ITEMS]:
            if isinstance(item, dict):
                pm_copy = dict(item)
                for media_key in _PHOTO_MEDIA_PROP_KEYS:
                    if media_key not in pm_copy:
                        continue
                    norm_ref = _normalize_scene_asset_key(pm_copy.get(media_key))
                    if norm_ref is not None and norm_ref in allowed_lookup:
                        pm_copy[media_key] = f"/assets/{allowed_lookup[norm_ref]}"
                    else:
                        pm_copy.pop(media_key, None)
                sanitized_photo_media.append(pm_copy)
            else:
                sanitized_photo_media.append(item)
        cleaned["photo_media"] = sanitized_photo_media
    elif isinstance(raw_photo_media, dict):
        pm_copy = dict(raw_photo_media)
        for media_key in _PHOTO_MEDIA_PROP_KEYS:
            if media_key not in pm_copy:
                continue
            norm_ref = _normalize_scene_asset_key(pm_copy.get(media_key))
            if norm_ref is not None and norm_ref in allowed_lookup:
                pm_copy[media_key] = f"/assets/{allowed_lookup[norm_ref]}"
            else:
                pm_copy.pop(media_key, None)
        cleaned["photo_media"] = pm_copy
    if _HUD_ANCHOR_PROP_KEY in cleaned:
        raw_anchor = cleaned[_HUD_ANCHOR_PROP_KEY]
        norm_anchor = (
            _normalize_scene_asset_key(raw_anchor) if isinstance(raw_anchor, str) else None
        )
        if (
            norm_anchor is not None
            and Path(norm_anchor).suffix.lower() == ".json"
            and norm_anchor in allowed_lookup
        ):
            cleaned[_HUD_ANCHOR_PROP_KEY] = f"/assets/{allowed_lookup[norm_anchor]}"
        else:
            cleaned.pop(_HUD_ANCHOR_PROP_KEY, None)
    return cleaned


def _build_timed_render_beats(
    effective_spec: ProjectSpecV1,
    word_timeline: WordTimelineV1,
    total_duration_ms: int,
    *,
    assets_map: dict[str, str] | None = None,
    render_profile: RenderProfileSpec | None = None,
) -> list[dict[str, Any]]:
    """Build enriched per-beat timeline descriptors with exact start/end ms and scene metadata."""
    beats = effective_spec.beats
    if not beats:
        return []

    word_spans: dict[str, tuple[int, int]] = {}
    for word in word_timeline.words:
        if not word.beat_id:
            continue
        cur = word_spans.get(word.beat_id)
        if cur is None:
            word_spans[word.beat_id] = (word.start_ms, word.end_ms)
        else:
            word_spans[word.beat_id] = (min(cur[0], word.start_ms), max(cur[1], word.end_ms))

    effective_total = max(1, int(total_duration_ms), int(word_timeline.total_duration_ms))
    if word_spans:
        effective_total = max(
            effective_total,
            max(span_end for _, span_end in word_spans.values()),
        )

    n_beats = len(beats)
    timed_ranges: list[tuple[int, int] | None] = [None] * n_beats

    # First pass: anchor beats that have explicit word timings from alignment.
    for idx, beat in enumerate(beats):
        span = word_spans.get(beat.id)
        if span is not None:
            s_ms, e_ms = span
            timed_ranges[idx] = (max(0, int(s_ms)), max(int(s_ms) + 1, int(e_ms)))

    # Second pass: fill any untimed beat runs proportionally by target_duration_ms.
    idx = 0
    while idx < n_beats:
        if timed_ranges[idx] is not None:
            idx += 1
            continue
        run_start = idx
        while idx < n_beats and timed_ranges[idx] is None:
            idx += 1
        run_end = idx  # exclusive

        prev_anchor = timed_ranges[run_start - 1] if run_start > 0 else None
        next_anchor = timed_ranges[run_end] if run_end < n_beats else None
        span_start = prev_anchor[1] if prev_anchor is not None else 0
        span_end = next_anchor[0] if next_anchor is not None else effective_total
        if span_end <= span_start:
            span_end = span_start + sum(
                max(1, beats[j].target_duration_ms) for j in range(run_start, run_end)
            )

        run_span = span_end - span_start
        sum_target = sum(max(1, beats[j].target_duration_ms) for j in range(run_start, run_end))
        cum_target = 0
        cursor = span_start
        for j in range(run_start, run_end):
            cum_target += max(1, beats[j].target_duration_ms)
            if j == run_end - 1:
                b_end = max(cursor + 1, span_end)
            else:
                b_end = max(
                    cursor + 1,
                    span_start + int(round((cum_target / sum_target) * run_span)),
                )
            timed_ranges[j] = (cursor, b_end)
            cursor = b_end

    # Third pass: normalize into strictly contiguous, monotonic [0 .. final_end] intervals.
    enriched: list[dict[str, Any]] = []
    cursor = 0
    prev_world_id: str | None = None
    for idx, beat in enumerate(beats):
        raw_range = timed_ranges[idx] or (cursor, cursor + max(1, beat.target_duration_ms))
        start_ms = 0 if idx == 0 else cursor
        if idx == n_beats - 1:
            end_ms = max(start_ms + 1, raw_range[1], effective_total)
        else:
            end_ms = max(start_ms + 1, raw_range[1])
        cursor = end_ms

        beat_dict = beat.model_dump()
        if hasattr(beat, "model_fields_set"):
            if "scene_type" in beat.model_fields_set:
                raw_scene_type: Any = beat_dict.get("scene_type") or getattr(
                    beat, "scene_type", None
                )
            else:
                raw_scene_type = (
                    beat.puppet_state.get("scene_type")
                    if isinstance(beat.puppet_state, dict)
                    else None
                )
        else:
            raw_scene_type = (
                beat_dict.get("scene_type")
                or getattr(beat, "scene_type", None)
                or (
                    beat.puppet_state.get("scene_type")
                    if isinstance(beat.puppet_state, dict)
                    else None
                )
            )
        raw_scene_props = beat_dict.get("scene_props")
        scene_props = _sanitize_beat_scene_props(
            dict(raw_scene_props) if isinstance(raw_scene_props, dict) else {},
            assets_map,
        )
        eff_profile = render_profile or RenderProfileSpec()
        scene_type = (
            str(raw_scene_type).strip()
            if isinstance(raw_scene_type, str) and raw_scene_type.strip()
            else eff_profile.resolve_scene_for_props(scene_props)
        )
        # Never let a scene fall back to its built-in sample title in a real video.
        scene_props = fill_scene_text_defaults(scene_type, scene_props, beat.display_text)

        raw_world = getattr(beat, "world_id", None) or beat_dict.get("world_id")
        world_id = (
            str(raw_world).strip()[:64]
            if isinstance(raw_world, str) and raw_world.strip()
            else None
        )

        raw_transition_in = beat_dict.get("transition_in")
        has_explicit_transition = (not hasattr(beat, "model_fields_set")) or (
            "transition_in" in beat.model_fields_set
        )
        if (
            has_explicit_transition
            and isinstance(raw_transition_in, str)
            and raw_transition_in.strip()
        ):
            transition_in = raw_transition_in.strip()
        elif idx == 0:
            transition_in = "none"
        elif world_id is not None and world_id == prev_world_id:
            transition_in = "camera_flow"
        else:
            transition_in = "cut"
        prev_world_id = world_id

        raw_transition_ms = beat_dict.get("transition_ms")
        if (
            isinstance(raw_transition_ms, int)
            and not isinstance(raw_transition_ms, bool)
            and raw_transition_ms >= 0
        ):
            transition_ms = raw_transition_ms
        else:
            transition_ms = 0 if transition_in in ("none", "cut", "camera_flow") else 300

        raw_cam = getattr(beat, "camera_preset", None) or beat_dict.get("camera_preset")
        camera_preset = (
            str(raw_cam).strip()
            if isinstance(raw_cam, str) and raw_cam.strip()
            else "static"
        )
        raw_voff = getattr(beat, "visual_offset_ms", 0)
        visual_offset_ms = (
            max(-600, min(600, int(raw_voff)))
            if isinstance(raw_voff, int) and not isinstance(raw_voff, bool)
            else 0
        )

        beat_dict.update(
            {
                "id": beat.id,
                "index": beat.index,
                "is_hook": beat.is_hook,
                "display_text": beat.display_text,
                "scene_type": scene_type,
                "scene_props": scene_props,
                "puppet_state": (
                    _strip_forbidden_prop_keys(dict(beat.puppet_state))
                    if isinstance(beat.puppet_state, dict)
                    else {}
                ),
                "camera_preset": camera_preset,
                "visual_offset_ms": visual_offset_ms,
                "world_id": world_id,
                "transition_in": transition_in,
                "transition_ms": transition_ms,
                "start_ms": start_ms,
                "end_ms": end_ms,
            }
        )
        enriched.append(beat_dict)

    return enriched


def _infer_pcm_sample_rate(artifact: dict[str, Any], spec: ProjectSpecV1) -> int:
    raw_sr = artifact.get("sample_rate_hz")
    if (
        isinstance(raw_sr, (int, float))
        and not isinstance(raw_sr, bool)
        and math.isfinite(raw_sr)
        and int(raw_sr) > 0
    ):
        sr = int(raw_sr)
        if 8000 <= sr <= 96000:
            return sr
    for raw_fmt in (
        artifact.get("output_format"),
        spec.extensions.get("output_format"),
    ):
        if isinstance(raw_fmt, str):
            match = _PCM_SAMPLE_RATE_RE.match(raw_fmt.strip())
            if match:
                rate = int(match.group(1))
                if 8000 <= rate <= 96000:
                    return rate
    return 24000


def _infer_pcm_channels(artifact: dict[str, Any]) -> int:
    raw_ch = artifact.get("channels")
    if (
        isinstance(raw_ch, (int, float))
        and not isinstance(raw_ch, bool)
        and math.isfinite(raw_ch)
        and int(raw_ch) > 0
    ):
        ch = int(raw_ch)
        if ch in (1, 2):
            return ch
    return 1


def _any_decodable_audio(audio_files: Sequence[Path], ffmpeg_bin: str) -> bool:
    """Return True if at least one file contains decodable audio samples (vs mock test bytes)."""
    for path in audio_files:
        if path.suffix.lower() == ".wav":
            try:
                with wave.open(str(path), "rb") as wf:
                    if wf.getnframes() > 0 and wf.getnchannels() > 0:
                        return True
            except (wave.Error, EOFError, OSError):
                continue
        try:
            probe = subprocess.run(  # noqa: S603
                [
                    ffmpeg_bin,
                    "-v",
                    "error",
                    "-i",
                    str(path),
                    "-t",
                    "0.05",
                    "-f",
                    "s16le",
                    "pipe:1",
                ],
                capture_output=True,
                check=False,
                timeout=15,
            )
            if probe.returncode == 0 and len(probe.stdout) > 0:
                return True
        except (subprocess.TimeoutExpired, OSError):
            return True
    return False


def _wrap_raw_pcm_to_wav(
    pcm_path: Path,
    dest_wav: Path,
    *,
    sample_rate: int = 24000,
    channels: int = 1,
    sample_width: int = 2,
) -> Path | None:
    """Wrap raw signed 16-bit LE PCM into a standard WAV via bounded chunk streaming."""
    if (
        isinstance(sample_rate, bool)
        or sample_rate <= 0
        or isinstance(channels, bool)
        or channels <= 0
        or isinstance(sample_width, bool)
        or sample_width <= 0
    ):
        return None
    frame_size = channels * sample_width
    try:
        file_size = pcm_path.stat().st_size
    except OSError:
        return None
    usable_len = file_size - (file_size % frame_size)
    if usable_len <= 0 or usable_len > _WAV_MAX_RIFF_DATA_BYTES:
        return None
    dest_wav.parent.mkdir(parents=True, exist_ok=True)
    read_chunk = max(frame_size, (_PCM_STREAM_CHUNK_BYTES // frame_size) * frame_size)
    remaining = usable_len
    fd, staged_str = tempfile.mkstemp(
        prefix=f".{dest_wav.stem}.",
        suffix=".tmp.wav",
        dir=str(dest_wav.parent),
    )
    os.close(fd)
    staged_path = Path(staged_str)
    try:
        with pcm_path.open("rb") as src, wave.open(str(staged_path), "wb") as wf:
            wf.setnchannels(channels)
            wf.setsampwidth(sample_width)
            wf.setframerate(sample_rate)
            while remaining > 0:
                chunk = src.read(min(read_chunk, remaining))
                if not chunk:
                    break
                usable_chunk = len(chunk) - (len(chunk) % frame_size)
                if usable_chunk > 0:
                    wf.writeframes(chunk[:usable_chunk])
                    remaining -= usable_chunk
                else:
                    break
        os.replace(staged_path, dest_wav)
    except BaseException:
        with contextlib.suppress(OSError):
            staged_path.unlink(missing_ok=True)
        raise
    return dest_wav


def _read_wav_duration_s(audio_path: Path) -> float | None:
    """Read RIFF/WAVE header chunks via bounded seek/read without loading audio payload."""
    try:
        with audio_path.open("rb") as fh:
            file_size = os.fstat(fh.fileno()).st_size
            riff_hdr = fh.read(12)
            if len(riff_hdr) < 12 or riff_hdr[:4] != b"RIFF" or riff_hdr[8:12] != b"WAVE":
                return None
            fmt_tag: int | None = None
            sample_rate = 0
            block_align = 0
            data_size: int | None = None
            for _ in range(_WAV_HEADER_MAX_CHUNKS):
                chunk_hdr = fh.read(8)
                if len(chunk_hdr) < 8:
                    break
                chunk_id, chunk_size = struct.unpack("<4sI", chunk_hdr)
                chunk_start = fh.tell()
                if chunk_start + chunk_size > file_size:
                    return None
                padded_size = chunk_size + (chunk_size & 1)
                if chunk_id == b"fmt " and chunk_size >= 16:
                    read_len = min(chunk_size, 40)
                    fmt_body = fh.read(read_len)
                    if len(fmt_body) < 16:
                        return None
                    raw_tag, _channels, sample_rate, _byte_rate, block_align, _bits = (
                        struct.unpack("<HHIIHH", fmt_body[:16])
                    )
                    if raw_tag == 0xFFFE:
                        if chunk_size < 40 or len(fmt_body) < 40:
                            return None
                        subformat_guid = fmt_body[24:40]
                        if subformat_guid == _WAV_SUBFORMAT_PCM_GUID:
                            fmt_tag = 1
                        elif subformat_guid == _WAV_SUBFORMAT_IEEE_FLOAT_GUID:
                            fmt_tag = 3
                        else:
                            return None
                    else:
                        fmt_tag = raw_tag
                    skip = padded_size - len(fmt_body)
                    if skip > 0:
                        if fh.tell() + skip > file_size:
                            if chunk_start + chunk_size == file_size:
                                break
                            return None
                        fh.seek(skip, os.SEEK_CUR)
                elif chunk_id == b"data":
                    if chunk_size == 0xFFFFFFFF:
                        return None
                    data_size = chunk_size
                    if fmt_tag is not None:
                        break
                    if chunk_start + padded_size > file_size:
                        if chunk_start + chunk_size == file_size:
                            break
                        return None
                    fh.seek(padded_size, os.SEEK_CUR)
                else:
                    if chunk_start + padded_size > file_size:
                        if chunk_start + chunk_size == file_size:
                            break
                        return None
                    fh.seek(padded_size, os.SEEK_CUR)
            if (
                fmt_tag in (1, 3)
                and sample_rate > 0
                and block_align > 0
                and data_size is not None
                and data_size > 0
            ):
                dur = (data_size // block_align) / float(sample_rate)
                if math.isfinite(dur) and dur > 0.0:
                    return dur
    except OSError:
        return None
    return None


def _probe_audio_duration_s(audio_path: Path, ffprobe_bin: str | None) -> float | None:
    """Return finite positive audio duration in seconds (bounded WAV header read, then ffprobe)."""
    if audio_path.suffix.lower() == ".wav":
        wav_dur = _read_wav_duration_s(audio_path)
        if wav_dur is not None:
            return wav_dur
    if not ffprobe_bin:
        return None
    try:
        probe_res = subprocess.run(  # noqa: S603
            [
                ffprobe_bin,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        probed_dur = float((probe_res.stdout or "").strip())
    except (subprocess.TimeoutExpired, OSError, ValueError):
        return None
    if probe_res.returncode != 0 or not math.isfinite(probed_dur) or probed_dur <= 0:
        return None
    return probed_dur


def _extract_word_timeline_items(
    word_timeline: Mapping[str, Any] | Any | None,
) -> list[Any]:
    """Return raw word entries from a WordTimelineV1 model or serialized dict."""
    if word_timeline is None:
        return []
    raw_words = (
        word_timeline.get("words")
        if isinstance(word_timeline, Mapping)
        else getattr(word_timeline, "words", None)
    )
    if isinstance(raw_words, Sequence) and not isinstance(raw_words, (str, bytes, bytearray)):
        return list(raw_words)
    return []


def _extract_word_start_end_ms(word: Any) -> tuple[int | None, int | None]:
    """Safely extract (start_ms, end_ms) from a WordTiming object or dict, rejecting bools."""
    raw_start = (
        word.get("start_ms") if isinstance(word, Mapping) else getattr(word, "start_ms", None)
    )
    raw_end = word.get("end_ms") if isinstance(word, Mapping) else getattr(word, "end_ms", None)

    start_ms: int | None = None
    if raw_start is not None and not isinstance(raw_start, bool):
        with contextlib.suppress(TypeError, ValueError, OverflowError):
            f_start = float(raw_start)
            if math.isfinite(f_start):
                start_ms = int(round(f_start))

    end_ms: int | None = None
    if raw_end is not None and not isinstance(raw_end, bool):
        with contextlib.suppress(TypeError, ValueError, OverflowError):
            f_end = float(raw_end)
            if math.isfinite(f_end):
                end_ms = int(round(f_end))

    return start_ms, end_ms


def _master_live_audio_for_render(
    spec: ProjectSpecV1,
    block_artifacts: list[dict[str, Any]],
    audio_master_plugin: Any,
    ad_duck_windows: list[dict[str, Any]],
    render_dir: Path,
    master_audio_path: Path,
    *,
    min_duration_s: float | None = None,
    assets_root: Path | None = None,
    timed_beats: Sequence[dict[str, Any]] | None = None,
    word_timeline: Mapping[str, Any] | Any | None = None,
    master_meta: dict[str, Any] | None = None,
    governor: Any | None = None,
) -> tuple[Path | None, bool]:
    """Master existing on-disk audio blocks for live rendering, or return (None, False) cleanly."""
    raw_audio_entries: list[tuple[Path, dict[str, Any]]] = []
    for artifact in block_artifacts:
        raw_path = artifact.get("audio_path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            continue
        candidate = Path(raw_path)
        if (
            candidate.is_file()
            and candidate.stat().st_size > 0
            and candidate.suffix.lower() in _REAL_AUDIO_EXTS
        ):
            raw_audio_entries.append((candidate, artifact))

    if not raw_audio_entries:
        return None, False

    audio_files: list[Path] = []
    for idx, (candidate, artifact) in enumerate(raw_audio_entries):
        if candidate.suffix.lower() == ".pcm":
            wrapped = _wrap_raw_pcm_to_wav(
                candidate,
                render_dir / f"voice_block_{idx}_pcm.wav",
                sample_rate=_infer_pcm_sample_rate(artifact, spec),
                channels=_infer_pcm_channels(artifact),
            )
            if wrapped is not None:
                audio_files.append(wrapped)
        else:
            audio_files.append(candidate)

    if not audio_files:
        return None, False

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        if len(audio_files) == 1 and audio_files[0].suffix.lower() in {".wav", ".mp3", ".m4a"}:
            return audio_files[0], False
        return None, False

    render_dir.mkdir(parents=True, exist_ok=True)
    voice_input = audio_files[0]
    if len(audio_files) > 1:
        concat_list = render_dir / "voice_blocks.concat.txt"
        lines = [
            "file '" + str(p.resolve()).replace("'", "'\\''") + "'"
            for p in audio_files
        ]
        concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
        concat_wav = render_dir / "voice_concat.wav"
        concat_cmd = [
            ffmpeg_bin,
            "-y",
            "-protocol_whitelist",
            "file,pipe",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c:a",
            "pcm_s16le",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(concat_wav),
        ]
        concat_res = subprocess.run(  # noqa: S603
            concat_cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if concat_res.returncode != 0 or not concat_wav.is_file() or concat_wav.stat().st_size <= 0:
            if not _any_decodable_audio(audio_files, ffmpeg_bin):
                return None, False
            err_tail = redact_secrets((concat_res.stderr or "").strip()[-300:])
            raise RuntimeError(
                f"FFmpeg voice concatenation failed (rc={concat_res.returncode}): {err_tail}"
            )
        voice_input = concat_wav

    from persiancraft.providers.audio.foley_synth import (
        get_sfx_manifest_entry,
        synthesize_foley_wav,
    )
    from persiancraft.providers.audio.sfx_bus import (
        _read_wav_mono_pcm16,
        align_sfx_cues,
    )
    from persiancraft.providers.audio.sfx_vault import validate_audio_asset_id

    bgm_path: Path | None = None
    sfx_path: Path | None = None
    sfx_entries: list[dict[str, Any]] = []
    bus_atempo = 1.0
    sfx_bus_total_frames = 0
    sfx_bus_atempo = 1.0
    vault = SfxVault(Path(assets_root) / "audio") if assets_root is not None else None
    if vault is not None:
        raw_bgm_id = getattr(spec.audio_config, "bgm_id", None)
        if (
            isinstance(raw_bgm_id, str)
            and raw_bgm_id.strip()
            and raw_bgm_id.strip().lower() != "none"
        ):
            try:
                bgm_path = vault.resolve(raw_bgm_id.strip(), kind="bgm")
            except ValueError as exc:
                raise PipelineExecutionError(
                    str(exc),
                    status_code=422,
                    code="invalid_audio_asset_id",
                ) from exc

    timeline_words = _extract_word_timeline_items(word_timeline)
    voice_transients_ms: list[int] = []
    raw_narration_windows: list[tuple[int, int]] = []
    if word_timeline is not None:
        for word in timeline_words:
            w_start, w_end = _extract_word_start_end_ms(word)
            if w_start is not None:
                voice_transients_ms.append(w_start)
                if w_end is not None and w_end > w_start:
                    raw_narration_windows.append((max(0, w_start), w_end))

    has_declared_sfx = any(getattr(beat, "sfx_cues", None) for beat in spec.beats)
    if vault is not None or has_declared_sfx:
        timed_by_id: dict[str, tuple[int, int]] = {}
        timed_max_end_ms = 0
        if timed_beats is not None:
            for tb in timed_beats:
                if not isinstance(tb, dict):
                    continue
                tb_id = str(tb.get("id") or "")
                t_start = int(tb.get("start_ms", 0) or 0)
                t_end = int(tb.get("end_ms", t_start) or t_start)
                if tb_id:
                    timed_by_id[tb_id] = (t_start, t_end)
                timed_max_end_ms = max(timed_max_end_ms, t_end)
                if word_timeline is None:
                    raw_words = tb.get("words")
                    if isinstance(raw_words, list):
                        for word in raw_words:
                            w_start, _w_end = _extract_word_start_end_ms(word)
                            if w_start is not None:
                                voice_transients_ms.append(w_start)

        cursor_ms = 0
        raw_seed = getattr(spec.audio_config, "seed", 42)
        if raw_seed is None or isinstance(raw_seed, bool):
            foley_seed = 42
        else:
            try:
                foley_seed = int(raw_seed)
            except (TypeError, ValueError):
                foley_seed = 42
        for beat in spec.beats:
            beat_dur_ms = int(beat.target_duration_ms or 0)
            beat_start_ms = (
                timed_by_id[beat.id][0] if beat.id in timed_by_id else cursor_ms
            )
            for cue in getattr(beat, "sfx_cues", None) or []:
                raw_sfx_id = getattr(cue, "sfx_id", None)
                if not isinstance(raw_sfx_id, str) or not raw_sfx_id.strip():
                    raise PipelineExecutionError(
                        f"Declared SFX cue on beat '{beat.id}' has a blank or invalid sfx_id",
                        status_code=422,
                        code="invalid_audio_asset_id",
                        details={
                            "kind": "sfx",
                            "asset_id": str(raw_sfx_id or ""),
                            "beat_id": beat.id,
                        },
                    )
                clean_sfx_id = raw_sfx_id.strip()
                try:
                    if vault is not None:
                        resolved_cue = vault.resolve(clean_sfx_id, kind="sfx")
                    else:
                        validate_audio_asset_id(clean_sfx_id)
                        resolved_cue = None
                except ValueError as exc:
                    raise PipelineExecutionError(
                        str(exc),
                        status_code=422,
                        code="invalid_audio_asset_id",
                    ) from exc

                transient_peak_offset_ms = 0
                if resolved_cue is None:
                    manifest_entry = get_sfx_manifest_entry(clean_sfx_id)
                    if manifest_entry is not None:
                        foley_wav = render_dir / "foley_cache" / f"{clean_sfx_id}_s{foley_seed}.wav"
                        if not (foley_wav.is_file() and foley_wav.stat().st_size > 44):
                            synthesize_foley_wav(clean_sfx_id, foley_wav, seed=foley_seed)
                        resolved_cue = foley_wav
                        transient_peak_offset_ms = int(
                            manifest_entry.get("transient_peak_offset_ms", 0) or 0
                        )

                if resolved_cue is not None:
                    sfx_entries.append(
                        {
                            "path": resolved_cue,
                            "beat_start_ms": beat_start_ms,
                            "offset_ms": int(getattr(cue, "offset_ms", 0) or 0),
                            "gain_db": float(getattr(cue, "gain_db", 0.0) or 0.0),
                            "pan": float(getattr(cue, "pan", 0.0) or 0.0),
                            "transient_peak_offset_ms": transient_peak_offset_ms,
                        }
                    )
            cursor_ms += max(0, beat_dur_ms)

        if sfx_entries:
            if timed_beats is not None:
                # timed_beats are already post-alignment/post-atempo on final render timeline
                bus_atempo = 1.0
                total_ms = max(
                    timed_max_end_ms,
                    int(round(float(min_duration_s or 0.0) * 1000.0)),
                    1,
                )
            else:
                bus_atempo = (
                    resolve_effective_post_atempo(getattr(spec.audio_config, "post_atempo", 1.0))
                    or 1.0
                )
                min_pre_atempo_ms = int(round(float(min_duration_s or 0.0) * 1000.0 * bus_atempo))
                total_ms = max(cursor_ms, min_pre_atempo_ms, 1)
            try:
                if bgm_path is not None or voice_transients_ms:
                    try:
                        sfx_entries = align_sfx_cues(
                            sfx_entries,
                            total_duration_ms=total_ms,
                            bgm_wav_path=bgm_path,
                            voice_transients_ms=voice_transients_ms,
                            post_atempo=bus_atempo,
                        )
                    except Exception as align_exc:
                        logger.warning(
                            "SFX pocket-lock alignment failed; falling back to unaligned cues: %s",
                            redact_secrets(str(align_exc)),
                        )
                sfx_path = mix_sfx_bus(
                    sfx_entries,
                    total_duration_ms=total_ms,
                    output_wav=render_dir / "sfx_bus.wav",
                    post_atempo=bus_atempo,
                    governor=governor,
                )
                sfx_bus_atempo = max(0.25, float(bus_atempo))
                sfx_effective_total_ms = max(1.0, float(total_ms) / sfx_bus_atempo)
                sfx_bus_total_frames = max(
                    1, int(round((sfx_effective_total_ms / 1000.0) * 48000))
                )
            except (ValueError, RuntimeError, OSError) as exc:
                raise PipelineExecutionError(
                    f"SFX bus mastering failed: {exc}",
                    status_code=422,
                    code="audio_master_failed",
                ) from exc

    extra_master_kwargs: dict[str, Any] = {}
    if bgm_path is not None and resolve_mastering_profile(spec) is not None:
        if not raw_narration_windows and timed_beats is not None:
            for tb in timed_beats:
                if not isinstance(tb, dict):
                    continue
                tb_words = tb.get("words")
                if isinstance(tb_words, list) and tb_words:
                    for word in tb_words:
                        w_start, w_end = _extract_word_start_end_ms(word)
                        if w_start is not None and w_end is not None and w_end > w_start:
                            raw_narration_windows.append((max(0, w_start), w_end))
                else:
                    t_start = int(tb.get("start_ms", 0) or 0)
                    t_end = int(tb.get("end_ms", t_start) or t_start)
                    if t_end > t_start:
                        raw_narration_windows.append((max(0, t_start), t_end))

        if raw_narration_windows:
            merged_narration = merge_narration_duck_windows(raw_narration_windows)
            if merged_narration:
                extra_master_kwargs["narration_windows_ms"] = merged_narration

        if voice_input.suffix.lower() == ".wav":
            try:
                decoded_voice = _read_wav_mono_pcm16(voice_input, max_seconds=12.0)
                if decoded_voice is not None:
                    voice_pcm16, voice_sr = decoded_voice
                    carve_bands = compute_voice_spectral_carve_bands(
                        voice_pcm16,
                        sample_rate=voice_sr,
                    )
                    if carve_bands:
                        extra_master_kwargs["voice_spectral_carve_bands"] = carve_bands
            except Exception as carve_exc:
                logger.warning(
                    "Voice spectral carve analysis skipped: %s",
                    redact_secrets(str(carve_exc)),
                )

    build_pass1 = getattr(audio_master_plugin, "build_pass1_analysis_args", None)
    build_master = getattr(audio_master_plugin, "build_master_ffmpeg_args", None)
    if callable(build_master):
        measured: dict[str, float] | None = None
        if callable(build_pass1):
            pass1_args: list[str] = list(
                _call_with_supported_kwargs(
                    build_pass1,
                    voice_input,
                    spec,
                    bgm_path=bgm_path,
                    sfx_path=sfx_path,
                    ad_duck_windows=ad_duck_windows,
                    min_duration_s=min_duration_s,
                    **extra_master_kwargs,
                )
            )
            if pass1_args and pass1_args[0] == "ffmpeg":
                pass1_args = [ffmpeg_bin, *pass1_args[1:]]
            pass1_res = subprocess.run(  # noqa: S603
                pass1_args,
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            if pass1_res.returncode == 0:
                with contextlib.suppress(ValueError):
                    parsed_loudnorm = parse_loudnorm_pass1_json(pass1_res.stderr or "")
                    measured = {
                        k: float(v)
                        for k, v in parsed_loudnorm.items()
                        if k != "normalization_type"
                    }

        master_args: list[str] = list(
            _call_with_supported_kwargs(
                build_master,
                voice_input,
                master_audio_path,
                spec,
                bgm_path=bgm_path,
                sfx_path=sfx_path,
                measured_loudnorm=measured,
                ad_duck_windows=ad_duck_windows,
                min_duration_s=min_duration_s,
                **extra_master_kwargs,
            )
        )
        if master_args and master_args[0] == "ffmpeg":
            master_args = [ffmpeg_bin, *master_args[1:]]
        master_res = subprocess.run(  # noqa: S603
            master_args,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if (
            master_res.returncode == 0
            and master_audio_path.is_file()
            and master_audio_path.stat().st_size > 0
        ):
            if (
                master_meta is not None
                and bgm_path is None
                and min_duration_s is not None
                and float(min_duration_s) > 0.0
            ):
                ffprobe_bin = shutil.which("ffprobe")
                voice_dur_s = _probe_audio_duration_s(voice_input, ffprobe_bin)
                if voice_dur_s is not None:
                    voice_atempo = (
                        resolve_effective_post_atempo(
                            getattr(spec.audio_config, "post_atempo", 1.0)
                        )
                        or 1.0
                    )
                    active_end_s = voice_dur_s / voice_atempo
                    if sfx_path is not None and sfx_entries and sfx_bus_total_frames > 0:
                        sfx_sr = 48000
                        sfx_dur_cache: dict[Path, float | None] = {}
                        render_limit_s = float(min_duration_s)
                        for cue_entry in sfx_entries:
                            raw_tpo = float(cue_entry.get("transient_peak_offset_ms", 0.0) or 0.0)
                            effective_start_ms = (
                                float(cue_entry["beat_start_ms"]) + float(cue_entry["offset_ms"])
                            ) / sfx_bus_atempo
                            if raw_tpo > 0.0:
                                effective_start_ms = max(0.0, effective_start_ms - raw_tpo)
                            start_idx = int(round((effective_start_ms / 1000.0) * sfx_sr))
                            # Exclude cues skipped by mix_sfx_bus or scheduled past render duration.
                            if (
                                start_idx >= sfx_bus_total_frames
                                or (effective_start_ms / 1000.0) >= render_limit_s
                            ):
                                continue
                            cue_file = Path(cue_entry["path"])
                            if cue_file not in sfx_dur_cache:
                                sfx_dur_cache[cue_file] = _probe_audio_duration_s(
                                    cue_file, ffprobe_bin
                                )
                            cue_dur = sfx_dur_cache[cue_file] or 0.0
                            n_cue = int(round(cue_dur * sfx_sr))
                            if n_cue <= 0 or start_idx + n_cue <= 0:
                                continue
                            lo = max(0, -start_idx)
                            play_end = min(n_cue, sfx_bus_total_frames - start_idx)
                            if play_end <= lo:
                                continue
                            cue_end_s = min(render_limit_s, (start_idx + play_end) / float(sfx_sr))
                            active_end_s = max(active_end_s, cue_end_s)
                    if 0.0 < active_end_s < float(min_duration_s) - 0.05:
                        master_meta["allowed_tail_silence_from_s"] = round(active_end_s, 3)
            if min_duration_s is None or min_duration_s <= 0:
                return master_audio_path, True
            master_sig = inspect.signature(build_master)
            master_supports_pad = "min_duration_s" in master_sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD
                for p in master_sig.parameters.values()
            )
            if master_supports_pad:
                return master_audio_path, True
            ffprobe_bin = shutil.which("ffprobe")
            probed_dur = _probe_audio_duration_s(master_audio_path, ffprobe_bin)
            if probed_dur is not None and probed_dur >= min_duration_s - 0.05:
                return master_audio_path, True
            return master_audio_path, False
        if (
            bgm_path is None
            and sfx_path is None
            and not _any_decodable_audio(audio_files, ffmpeg_bin)
        ):
            return None, False
        err_tail = redact_secrets((master_res.stderr or "").strip()[-300:])
        raise RuntimeError(
            f"FFmpeg audio mastering failed (rc={master_res.returncode}): {err_tail}"
        )

    return None, False


def _rescale_word_timeline_for_atempo(
    timeline: WordTimelineV1,
    post_atempo: float,
) -> WordTimelineV1:
    """Rescale word timings by 1/effective_post_atempo so captions stay synced to mastered audio."""
    effective_atempo = resolve_effective_post_atempo(post_atempo)
    if effective_atempo is None:
        return timeline

    rescaled_words: list[WordTiming] = []
    prev_end = 0
    for word in timeline.words:
        start_ms = max(prev_end, max(0, int(round(word.start_ms / effective_atempo))))
        end_ms = max(start_ms, int(round(word.end_ms / effective_atempo)))
        prev_end = end_ms
        rescaled_words.append(
            word.model_copy(update={"start_ms": start_ms, "end_ms": end_ms})
        )

    scaled_total = max(0, int(round(timeline.total_duration_ms / effective_atempo)))
    if rescaled_words and scaled_total < rescaled_words[-1].end_ms:
        scaled_total = rescaled_words[-1].end_ms

    return timeline.model_copy(
        update={
            "total_duration_ms": scaled_total,
            "words": rescaled_words,
        }
    )


def _sync_composition_graph_duration(
    composition_graph: CompositionGraphV1,
    effective_spec: ProjectSpecV1,
    timed_beats: list[dict[str, Any]],
    stretched_total_ms: int,
) -> CompositionGraphV1:
    """Stretch composition_graph total_duration_ms, layer windows, and duck windows consistently."""
    if stretched_total_ms <= composition_graph.total_duration_ms:
        return composition_graph

    old_total = max(1, composition_graph.total_duration_ms)
    scale = stretched_total_ms / float(old_total)

    orig_beat_windows: dict[str, tuple[int, int]] = {}
    orig_cursor = 0
    for beat in effective_spec.beats:
        b_end = orig_cursor + max(1, beat.target_duration_ms)
        orig_beat_windows[beat.id] = (orig_cursor, b_end)
        orig_cursor = b_end

    timed_beat_windows: dict[str, tuple[int, int]] = {}
    for tb in timed_beats:
        tb_id = tb.get("id")
        if isinstance(tb_id, str):
            timed_beat_windows[tb_id] = (int(tb["start_ms"]), int(tb["end_ms"]))

    updated_layers: list[ResolvedOverlayLayer] = []
    updated_duck_windows: list[dict[str, Any]] = []
    for layer in composition_graph.layers:
        tw = layer.time_window
        beat_id = layer.props.get("beat_id") if isinstance(layer.props, dict) else None
        if (
            layer.source == "beat"
            and isinstance(beat_id, str)
            and beat_id in timed_beat_windows
            and beat_id in orig_beat_windows
        ):
            orig_s, orig_e = orig_beat_windows[beat_id]
            new_b_s, new_b_e = timed_beat_windows[beat_id]
            orig_span = max(1, orig_e - orig_s)
            new_span = max(1, new_b_e - new_b_s)
            rel_start = max(0.0, min(1.0, (tw.start_ms - orig_s) / float(orig_span)))
            new_start = new_b_s + int(round(rel_start * new_span))
            if tw.end_ms is None or tw.end_ms >= orig_e:
                new_end = new_b_e
            else:
                rel_end = max(rel_start, min(1.0, (tw.end_ms - orig_s) / float(orig_span)))
                new_end = max(new_start + 1, min(new_b_e, new_b_s + int(round(rel_end * new_span))))
            new_start = min(new_start, new_end - 1)
            new_tw = TimeWindowMs(start_ms=new_start, end_ms=new_end)
        elif tw.start_ms == 0 and tw.end_ms == old_total:
            new_tw = TimeWindowMs(start_ms=0, end_ms=stretched_total_ms)
        elif tw.end_ms is not None:
            new_start = max(0, min(stretched_total_ms - 1, int(round(tw.start_ms * scale))))
            if tw.end_ms >= old_total:
                new_end = stretched_total_ms
            else:
                new_end = max(
                    new_start + 1,
                    min(stretched_total_ms, int(round(tw.end_ms * scale))),
                )
            new_tw = TimeWindowMs(start_ms=new_start, end_ms=new_end)
        else:
            new_start = max(0, int(round(tw.start_ms * scale))) if tw.start_ms > 0 else 0
            new_tw = TimeWindowMs(start_ms=new_start, end_ms=None)

        updated_layer = layer.model_copy(update={"time_window": new_tw})
        updated_layers.append(updated_layer)

        if updated_layer.audio_duck_db is not None and updated_layer.audio_duck_db < 0.0:
            win_end = (
                updated_layer.time_window.end_ms
                if updated_layer.time_window.end_ms is not None
                else stretched_total_ms
            )
            updated_duck_windows.append(
                {
                    "source_id": updated_layer.id,
                    "source": updated_layer.source,
                    "start_ms": updated_layer.time_window.start_ms,
                    "end_ms": win_end,
                    "duck_db": updated_layer.audio_duck_db,
                }
            )

    updated_duck_windows.sort(
        key=lambda w: (int(w["start_ms"]), int(w["end_ms"]), str(w["source_id"]))
    )
    return composition_graph.model_copy(
        update={
            "total_duration_ms": stretched_total_ms,
            "layers": updated_layers,
            "audio_duck_windows": updated_duck_windows,
        }
    )


class PipelineExecutionError(RuntimeError):
    """Raised when a pipeline stage fails validation, budget guards, or synthesis."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 422,
        code: str = "pipeline_execution_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        safe_message = redact_secrets(message)
        super().__init__(safe_message)
        self.status_code = status_code
        self.code = code
        self.details = redact_value(details) if details is not None else {}


class PolicyViolationError(PipelineExecutionError):
    """Raised when a required compliance/policy plugin is disabled or violated (fail-closed)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 403,
        code: str = "policy_violation",
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message, status_code=status_code, code=code, details=details)


class _PreDispatchCancelError(asyncio.CancelledError):
    """Internal cancellation raised when a queued block aborts before provider dispatch."""


_AMBIGUOUS_TTS_ERROR_CLASSES: frozenset[str] = frozenset(
    {
        "TimeoutException",
        "ReadTimeout",
        "WriteTimeout",
        "ConnectTimeout",
        "PoolTimeout",
        "RemoteProtocolError",
        "ReadError",
        "WriteError",
        "NetworkError",
        "TransportError",
        "StreamError",
        "DecodingError",
        "ElevenLabsPostResponseError",
    }
)


def _is_ambiguous_tts_failure(exc: BaseException) -> bool:
    """Return True when cloud TTS billing outcome is ambiguous (5xx/408/transport/parse)."""
    if isinstance(exc, (TimeoutError, ConnectionError, json.JSONDecodeError, binascii.Error)):
        return True
    response = getattr(exc, "response", None)
    status_code = getattr(response, "status_code", None)
    if isinstance(status_code, int) and not isinstance(status_code, bool):
        return status_code >= 500 or status_code == 408
    return any(cls.__name__ in _AMBIGUOUS_TTS_ERROR_CLASSES for cls in type(exc).__mro__)


class PipelineRunOptions(BaseModel):
    """Operator-supplied execution controls for a modular pipeline run."""

    dry_run: bool = True
    execute_render: bool = False
    aspect_ratio: Literal["9:16", "16:9", "1:1", "4:5"] | None = None
    expected_max_credits: int = Field(default=0, ge=0)
    promo_mult: float = Field(default=1.0, gt=0.0, le=2.0)
    job_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    include_clean_plate: bool = False
    include_hook_ab: bool = False
    stitch_prosody: bool = False
    hybrid_hook_body: bool = True
    require_hero_approval: bool = False
    hero_approved: bool = False
    render_tier: Literal["draft_360p12", "preview_540p24", "studio_1080p30"] | None = None


class PipelineRunResult(BaseModel):
    """Structured output returned upon completion of a modular pipeline run."""

    job_id: str
    project_id: str
    final_stage: JobStage
    dry_run: bool
    qa_passed: bool
    blocks_total: int
    blocks_cached: int
    blocks_synthesized: int
    credits_estimated: int
    credits_spent: int
    composition_graph: CompositionGraphV1
    render_bundle: dict[str, Any]
    export_manifest: dict[str, Any]
    hook_errors: list[dict[str, Any]]
    events: list[dict[str, Any]]


def _sanitize_cas_ext(raw_ext: str) -> str:
    cleaned = str(raw_ext or "flac").strip().lstrip(".").lower()
    if _G711_OUTPUT_FORMAT_RE.match(cleaned):
        raise PipelineExecutionError(
            f"Headerless G.711 output_format '{raw_ext}' cannot be stored under a FLAC container",
            status_code=422,
            code="unsupported_output_format",
            details={"output_format": str(raw_ext)},
        )
    if cleaned in {"flac", "wav", "mp3", "opus", "pcm"}:
        return cleaned
    for prefix in ("pcm", "opus", "mp3", "wav"):
        if cleaned.startswith(prefix):
            return prefix
    return "flac"


def _sniff_recovered_audio_format(
    rec_bytes: bytes,
    content_type: str,
    recoverable: dict[str, Any],
    default_ext: str,
) -> tuple[str, str]:
    """Derive (ext, output_format) for history-recovered audio via magic sniffing first."""
    sniffed: str | None = None
    if rec_bytes.startswith(b"fLaC"):
        sniffed = "flac"
    elif len(rec_bytes) >= 12 and rec_bytes[:4] == b"RIFF" and rec_bytes[8:12] == b"WAVE":
        sniffed = "wav"
    elif rec_bytes.startswith(b"OggS"):
        sniffed = "opus"
    elif rec_bytes.startswith(b"ID3") or _is_valid_mpeg_frame_sync(rec_bytes):
        sniffed = "mp3"

    if sniffed is not None:
        return sniffed, sniffed

    ct = str(content_type or "").split(";", 1)[0].strip().lower()
    if ct and ct not in {"application/octet-stream", "binary/octet-stream"}:
        if "wav" in ct:
            return "wav", "wav"
        if "mpeg" in ct or "mp3" in ct:
            return "mp3", "mp3"
        if "opus" in ct or "ogg" in ct:
            return "opus", "opus"
        if "flac" in ct:
            return "flac", "flac"

    rec_ext = _sanitize_cas_ext(
        recoverable.get("ext") or recoverable.get("output_format") or default_ext
    )
    rec_out_fmt = str(recoverable.get("output_format") or "").strip() or rec_ext
    return rec_ext, rec_out_fmt


async def _await_uninterruptibly[T](task: asyncio.Future[T]) -> T:
    """Await a Future/Task to completion even if repeated CancelledError arrives."""
    while True:
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.done():
                return task.result()


_HERO_APPROVAL_EXTENSION_KEYS: frozenset[str] = frozenset(
    {
        "hero_approved",
        "hero_approved_at",
        "hero_approved_digest",
        "hero_contact_sheet_path",
        "hero_approval_note",
    }
)


_ORDER_SENSITIVE_DIGEST_KEYS: frozenset[str] = frozenset({"prop_scene_routes"})


def _normalize_order_sensitive_for_digest(value: Any) -> Any:
    """Encode order-sensitive mappings (like ``prop_scene_routes``) as ordered pairs for hashing."""
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if key_str in _ORDER_SENSITIVE_DIGEST_KEYS and isinstance(v, Mapping):
                out[key_str] = [
                    [str(rk), _normalize_order_sensitive_for_digest(rv)]
                    for rk, rv in v.items()
                ]
            else:
                out[key_str] = _normalize_order_sensitive_for_digest(v)
        return out
    if isinstance(value, (list, tuple)):
        return [_normalize_order_sensitive_for_digest(item) for item in value]
    return value


def _compute_hero_approval_digest(
    spec: ProjectSpecV1,
    *,
    brand_kit: BrandKitSpec | None = None,
    ad_campaign: AdCampaignSpec | None = None,
    ad_campaign_active: bool | None = None,
    safe_area: Any = None,
    now: datetime | None = None,
) -> str:
    """Compute a deterministic SHA-256 digest of effective approval-bound project inputs."""
    normalized = normalize_project_references(spec)
    payload = normalized.model_dump(mode="json")
    extensions = payload.get("extensions")
    if isinstance(extensions, dict):
        payload["extensions"] = {
            k: v for k, v in extensions.items() if k not in _HERO_APPROVAL_EXTENSION_KEYS
        }

    disclosure = getattr(normalized, "disclosure", None)
    if (
        disclosure is not None
        and hasattr(disclosure, "model_fields_set")
        and "voice_provenance" not in disclosure.model_fields_set
        and isinstance(payload.get("disclosure"), dict)
    ):
        payload["disclosure"].pop("voice_provenance", None)

    payload_beats = payload.get("beats")
    if isinstance(payload_beats, list):
        for beat, beat_payload in zip(normalized.beats, payload_beats, strict=False):
            if isinstance(beat_payload, dict):
                scene_type_explicit = "scene_type" in getattr(beat, "model_fields_set", ())
                beat_payload["scene_type_explicit"] = scene_type_explicit
                if not scene_type_explicit:
                    beat_payload.pop("scene_type", None)

    payload_variants = payload.get("hook_variants")
    if isinstance(payload_variants, list):
        for variant_beats, variant_payload in zip(
            normalized.hook_variants, payload_variants, strict=False
        ):
            if not (isinstance(variant_beats, list) and isinstance(variant_payload, list)):
                continue
            for beat, beat_payload in zip(variant_beats, variant_payload, strict=False):
                if isinstance(beat_payload, dict):
                    scene_type_explicit = "scene_type" in getattr(beat, "model_fields_set", ())
                    beat_payload["scene_type_explicit"] = scene_type_explicit
                    if not scene_type_explicit:
                        beat_payload.pop("scene_type", None)

    eff_campaign_active = (
        bool(ad_campaign_active)
        if ad_campaign_active is not None
        else (ad_campaign is not None and ad_campaign.is_active_at(now))
    )
    digest_payload: dict[str, Any] = {
        "spec": payload,
        "brand_kit": brand_kit.model_dump(mode="json") if brand_kit is not None else None,
        "ad_campaign": ad_campaign.model_dump(mode="json") if ad_campaign is not None else None,
        "ad_campaign_active": eff_campaign_active,
    }
    if safe_area is not None:
        digest_payload["safe_area"] = (
            safe_area.model_dump(mode="json")
            if hasattr(safe_area, "model_dump")
            else dict(safe_area)
        )
    canonical_payload = _normalize_order_sensitive_for_digest(digest_payload)
    canonical = json.dumps(
        canonical_payload, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


async def _run_in_thread_uninterruptibly[T](
    func: Callable[..., T],
    /,
    *args: Any,
    **kwargs: Any,
) -> T:
    """Run a blocking callable in a worker thread and settle it even under cancellation."""
    task: asyncio.Task[T] = asyncio.create_task(asyncio.to_thread(func, *args, **kwargs))
    return await _await_uninterruptibly(task)


async def _run_in_thread_held_until_settled[T](
    func: Callable[..., T],
    /,
    *args: Any,
    **kwargs: Any,
) -> T:
    """Run a blocking callable in a thread; on cancellation, wait for it to settle then re-raise."""
    task: asyncio.Task[T] = asyncio.create_task(asyncio.to_thread(func, *args, **kwargs))
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        with contextlib.suppress(BaseException):
            await _await_uninterruptibly(task)
        raise


def _normalize_synthesis_output(
    raw: Any,
    *,
    default_credits: int,
    default_ext: str,
) -> tuple[bytes, dict[str, Any], int, str, dict[str, Any]]:
    """Normalize flexible synthesizer return types into (bytes, alignment, credits, ext, meta)."""
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw), {}, default_credits, default_ext, {}

    if isinstance(raw, tuple) and len(raw) >= 2:
        align = dict(raw[1]) if isinstance(raw[1], dict) else {}
        credits_val = int(raw[2]) if len(raw) >= 3 else default_credits
        return bytes(raw[0]), align, credits_val, default_ext, {}

    if isinstance(raw, dict):
        audio_b = raw.get("audio_bytes")
        if not isinstance(audio_b, (bytes, bytearray)) or not audio_b:
            raise PipelineExecutionError(
                "Synthesizer dict output missing non-empty 'audio_bytes'",
                status_code=400,
                code="invalid_synthesizer_output",
            )
        alignment = raw.get("alignment")
        alignment_dict = dict(alignment) if isinstance(alignment, dict) else {}
        raw_credits = raw.get("actual_credits")
        if raw_credits is None:
            raw_credits = raw.get("credits_spent")
        credits_val = default_credits if raw_credits is None else raw_credits
        raw_ext = raw.get("ext")
        raw_out_fmt_str = str(raw.get("output_format") or "").strip()
        if not raw_ext:
            raw_ext = raw_out_fmt_str or default_ext
        meta_val = raw.get("meta")
        meta_dict = dict(meta_val) if isinstance(meta_val, dict) else {}
        audio_bytes = bytes(audio_b)
        g711_fmt = (
            raw_out_fmt_str
            if _is_g711_output_format(raw_out_fmt_str)
            else (str(raw_ext).strip() if _is_g711_output_format(str(raw_ext)) else "")
        )
        if g711_fmt:
            already_container = (
                audio_bytes.startswith(b"fLaC")
                or (
                    len(audio_bytes) >= 12
                    and audio_bytes[:4] == b"RIFF"
                    and audio_bytes[8:12] == b"WAVE"
                )
                or audio_bytes.startswith(b"OggS")
                or audio_bytes.startswith(b"ID3")
                or _is_valid_mpeg_frame_sync(audio_bytes)
            )
            if not already_container:
                audio_bytes, g711_sr = _decode_g711_to_wav_bytes(audio_bytes, g711_fmt)
                ext_val = "wav"
                meta_dict["output_format"] = "wav"
                meta_dict["decoded_from_output_format"] = g711_fmt
                meta_dict["sample_rate_hz"] = g711_sr
                meta_dict["channels"] = 1
            else:
                ext_val = "wav" if audio_bytes[:4] == b"RIFF" else _sanitize_cas_ext(default_ext)
        else:
            ext_val = _sanitize_cas_ext(str(raw_ext))
        raw_req_id = raw.get("request_id")
        if isinstance(raw_req_id, str) and raw_req_id.strip():
            meta_dict.setdefault("request_id", raw_req_id.strip())
        raw_hist_id = raw.get("history_item_id")
        if isinstance(raw_hist_id, str) and raw_hist_id.strip():
            meta_dict.setdefault("history_item_id", raw_hist_id.strip())
        for passthrough_key in ("sample_rate_hz", "channels", "phoneme_timings"):
            if passthrough_key in raw and raw[passthrough_key] is not None:
                meta_dict.setdefault(passthrough_key, raw[passthrough_key])
        return audio_bytes, alignment_dict, int(credits_val), ext_val, meta_dict

    raise PipelineExecutionError(
        f"Unsupported synthesizer return type: {type(raw).__name__}",
        status_code=400,
        code="invalid_synthesizer_output",
    )


def _call_with_supported_kwargs(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke plugin helper passing only keyword arguments accepted by its signature."""
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(*args, **kwargs)
    return fn(*args, **{k: v for k, v in kwargs.items() if k in sig.parameters})


def _callable_accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    """Return True iff `fn` accepts keyword argument `name` directly or via `**kwargs`."""
    sig = inspect.signature(fn)
    return name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


def _reconcile_unrestricted_qa_critic_report(report: QAReportV1) -> QAReportV1:
    """Match preflight unrestricted-license policy for default_qa_critic R09 TASL issues."""
    updated_issues = [
        issue.model_copy(update={"severity": "INFO"})
        if issue.rule_id == "R09_TASL_LICENSE_GUARD" and issue.severity == "ERROR"
        else issue
        for issue in report.issues
    ]
    error_count = sum(1 for item in updated_issues if item.severity == "ERROR")
    warn_count = sum(1 for item in updated_issues if item.severity == "WARN")
    info_count = sum(1 for item in updated_issues if item.severity == "INFO")
    metrics = dict(report.metrics)
    metrics["info_count"] = info_count
    return QAReportV1(
        project_id=report.project_id,
        passed=error_count == 0,
        error_count=error_count,
        warn_count=warn_count,
        issues=updated_issues,
        metrics=metrics,
    )


async def _call_async_or_thread(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke an async or blocking callable with supported kwargs without stalling the loop."""
    if inspect.iscoroutinefunction(fn):
        return await _call_with_supported_kwargs(fn, *args, **kwargs)
    res = await asyncio.to_thread(_call_with_supported_kwargs, fn, *args, **kwargs)
    return await res if inspect.isawaitable(res) else res


def _is_safe_asset_ref(raw_ref: str) -> bool:
    if not raw_ref or not raw_ref.strip():
        return False
    lower = raw_ref.lower()
    if "\x00" in raw_ref or "\\" in raw_ref or "file://" in lower or lower.startswith("file:"):
        return False
    if raw_ref.startswith("/"):
        return False
    return ".." not in raw_ref.split("/")


def _write_json_atomic(target_path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON payload to disk via temp file + fsync + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        raise


_CONTACT_SHEET_META_MAX_BYTES = 2 * 1024 * 1024


def _contact_sheet_meta_path(sheet_path: Path) -> Path:
    return sheet_path.with_name(f"{sheet_path.name}.meta.json")


def _write_contact_sheet_digest_meta(
    sheet_path: Path,
    *,
    project_id: str,
    aspect_ratio: str | None,
    project_spec_digest: str,
    effective_composition_digest: str,
    generated_at_utc: str,
    overwrite: bool = True,
) -> None:
    """Atomically write the contact sheet's composition-digest sidecar next to ``sheet_path``."""
    if sheet_path.is_symlink() or not sheet_path.is_file():
        return
    meta_path = _contact_sheet_meta_path(sheet_path)
    if meta_path.is_symlink():
        raise PipelineExecutionError(
            f"Refusing symlink contact-sheet metadata target: {meta_path.name}",
            status_code=400,
            code="hero_contact_sheet_invalid",
        )
    if not overwrite and meta_path.is_file():
        return
    _write_json_atomic(
        meta_path,
        {
            "schema_version": 1,
            "project_id": project_id,
            "aspect_ratio": aspect_ratio,
            "project_spec_digest": project_spec_digest,
            "effective_composition_digest": effective_composition_digest,
            "generated_at_utc": generated_at_utc,
        },
    )


def _read_json_file_nofollow_bounded(path: Path, *, max_bytes: int) -> dict[str, Any]:
    """Read a regular JSON object file with O_NOFOLLOW and a strict byte limit."""
    if path.is_symlink():
        raise OSError(errno.ELOOP, "Refusing symlink JSON metadata file", str(path))
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("Metadata target is not a regular file")
        if st.st_size > max_bytes:
            raise ValueError("Metadata file exceeds size limit")
        with os.fdopen(fd, "r", encoding="utf-8") as handle:
            fd = -1
            parsed = json.load(handle)
    finally:
        if fd >= 0:
            os.close(fd)
    if not isinstance(parsed, dict):
        raise ValueError("Metadata file is not a JSON object")
    return parsed


def _read_contact_sheet_digest_meta(sheet_path: Path) -> dict[str, Any] | None:
    """Load recorded composition-digest metadata from a sheet's sidecar or sibling bundle.

    Returns ``None`` only when no sidecar or sibling ``preview_bundle.json`` exists (preserving
    backward compatibility for standalone mock sheet paths in tests). Fails closed with
    ``hero_contact_sheet_stale`` if a sidecar exists as a symlink or is corrupted.
    """
    meta_path = _contact_sheet_meta_path(sheet_path)
    if meta_path.is_symlink():
        raise PipelineExecutionError(
            "Contact sheet metadata sidecar is a symlink; generate a fresh hero contact sheet.",
            status_code=409,
            code="hero_contact_sheet_stale",
        )
    if meta_path.exists():
        try:
            return _read_json_file_nofollow_bounded(
                meta_path, max_bytes=_CONTACT_SHEET_META_MAX_BYTES
            )
        except (OSError, ValueError) as exc:
            raise PipelineExecutionError(
                f"Contact sheet metadata sidecar is unreadable ({exc}); "
                "generate a fresh hero contact sheet before approval.",
                status_code=409,
                code="hero_contact_sheet_stale",
            ) from exc

    bundle_candidates: list[Path] = [sheet_path.parent / "preview_bundle.json"]
    if sheet_path.parent.name.startswith("attempt_"):
        bundle_candidates.append(sheet_path.parent.parent / "preview_bundle.json")
    for bundle_candidate in bundle_candidates:
        if bundle_candidate.is_symlink() or not bundle_candidate.is_file():
            continue
        try:
            bundle_data = _read_json_file_nofollow_bounded(
                bundle_candidate, max_bytes=_CONTACT_SHEET_META_MAX_BYTES
            )
        except (OSError, ValueError):
            continue
        raw_comp = bundle_data.get("effective_composition_digest") or bundle_data.get(
            "composition_digest"
        )
        if isinstance(raw_comp, str) and raw_comp.strip():
            return bundle_data
    return None


def _partition_hybrid_beat_runs(
    timed_beats: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Group contiguous beats into homogeneous `video_plate` vs `cdp` segment runs."""
    runs: list[dict[str, Any]] = []
    for raw_beat in timed_beats:
        beat = dict(raw_beat)
        visual_mode = str(beat.get("visual_mode") or "").strip()
        kind = "video_plate" if visual_mode == "video_plate" else "cdp"
        start_ms = max(0, int(beat.get("start_ms", 0) or 0))
        end_ms = max(start_ms + 1, int(beat.get("end_ms", start_ms + 1) or (start_ms + 1)))
        if runs and runs[-1]["kind"] == kind:
            runs[-1]["beats"].append(beat)
            runs[-1]["end_ms"] = max(runs[-1]["end_ms"], end_ms)
            runs[-1]["duration_ms"] = max(1, runs[-1]["end_ms"] - runs[-1]["start_ms"])
        else:
            raw_tr = str(beat.get("transition_in") or "cut").strip().lower()
            raw_tr_ms = int(beat.get("transition_ms", 0) or 0)
            runs.append(
                {
                    "index": len(runs),
                    "kind": kind,
                    "beats": [beat],
                    "start_ms": start_ms,
                    "end_ms": end_ms,
                    "duration_ms": max(1, end_ms - start_ms),
                    "transition_in": raw_tr,
                    "transition_ms": max(0, raw_tr_ms),
                }
            )
    return runs


def _map_beat_transition_to_xfade(raw_transition: str) -> str:
    """Map BeatSpec transition_in values to FFmpeg xfade transition names."""
    cleaned = str(raw_transition or "cut").strip().lower()
    if cleaned in _BEAT_TRANSITION_TO_XFADE:
        return _BEAT_TRANSITION_TO_XFADE[cleaned]
    if cleaned in ALLOWED_XFADE_TRANSITIONS:
        return cleaned
    return "fade"


def _select_hybrid_assembly_pattern(
    runs: Sequence[Mapping[str, Any]],
    *,
    render_profile: RenderProfileSpec | None = None,
    render_bundle: Mapping[str, Any] | None = None,
) -> Literal["concat_copy", "xfade"]:
    """Select Pattern A (`concat_copy`, fastest) vs Pattern B (`xfade` / global ASS)."""
    for run in runs[1:]:
        tr_in = str(run.get("transition_in") or "cut").strip().lower()
        tr_ms = int(run.get("transition_ms", 0) or 0)
        if _map_beat_transition_to_xfade(tr_in) != "none" and tr_ms > 0:
            return "xfade"
    for run in runs:
        if str(run.get("kind") or "") != "video_plate":
            continue
        for beat in (run.get("beats") or ())[1:]:
            if not isinstance(beat, Mapping):
                continue
            b_tr_in = str(beat.get("transition_in") or "cut").strip().lower()
            b_tr_ms = int(beat.get("transition_ms", 0) or 0)
            if _map_beat_transition_to_xfade(b_tr_in) != "none" and b_tr_ms > 0:
                return "xfade"
    if render_profile is not None and render_profile.caption_mode == "ass_rtl":
        kinds = {str(r.get("kind") or "") for r in runs}
        if len(kinds) > 1:
            return "xfade"
    if isinstance(render_bundle, Mapping):
        raw_rp = render_bundle.get("render_profile")
        if isinstance(raw_rp, Mapping) and raw_rp.get("caption_mode") == "ass_rtl":
            kinds = {str(r.get("kind") or "") for r in runs}
            if len(kinds) > 1:
                return "xfade"
    return "concat_copy"


def _exact_ms_for_frame_count(target_frames: int, fps: int) -> int:
    """Return integer ms yielding exactly ``target_frames`` under both ceil() and round()."""
    f = max(1, int(target_frames))
    rate = max(1, int(fps))
    dur_ms = (f * 1000) // rate
    if math.ceil((dur_ms / 1000.0) * rate) > f and dur_ms > 1:
        dur_ms -= 1
    return max(1, dur_ms)


def _allocate_hybrid_run_frames(
    runs: Sequence[Mapping[str, Any]],
    *,
    fps: int,
    total_frames: int | None = None,
) -> list[int]:
    """Allocate exact integer frames per run on a single cumulative project frame clock."""
    if not runs:
        return []
    rate = max(1, int(fps))
    last_end_ms = max(1, int(runs[-1]["end_ms"]))
    project_total = (
        max(len(runs), int(total_frames))
        if isinstance(total_frames, int) and not isinstance(total_frames, bool) and total_frames > 0
        else max(len(runs), math.ceil((last_end_ms / 1000.0) * rate))
    )
    allocated: list[int] = []
    emitted = 0
    count = len(runs)
    for idx, run in enumerate(runs):
        remaining_runs = count - idx - 1
        if idx == count - 1:
            frames = max(1, project_total - emitted)
        else:
            raw_end_frame = round((int(run["end_ms"]) * rate) / 1000.0)
            max_end = max(emitted + 1, project_total - remaining_runs)
            end_frame = min(max_end, max(emitted + 1, raw_end_frame))
            frames = max(1, end_frame - emitted)
        allocated.append(frames)
        emitted += frames
    return allocated


def _layer_overlaps_window(
    layer: Mapping[str, Any],
    start_ms: int,
    end_ms: int,
    total_dur_ms: int,
) -> bool:
    """Return True iff ``layer``'s time_window intersects ``[start_ms, end_ms)``."""
    tw = layer.get("time_window")
    raw_start = tw.get("start_ms") if isinstance(tw, Mapping) else None
    l_start = (
        max(0, int(raw_start))
        if isinstance(raw_start, (int, float))
        and not isinstance(raw_start, bool)
        and math.isfinite(float(raw_start))
        else 0
    )
    raw_end = tw.get("end_ms") if isinstance(tw, Mapping) else None
    l_end = (
        int(raw_end)
        if isinstance(raw_end, (int, float))
        and not isinstance(raw_end, bool)
        and math.isfinite(float(raw_end))
        else max(1, int(total_dur_ms))
    )
    return l_end > start_ms and l_start < end_ms


def _build_hybrid_segment_sub_bundle(
    render_bundle: Mapping[str, Any],
    run: Mapping[str, Any],
    *,
    suppress_captions: bool = False,
    overlap_tail_ms: int = 0,
    suppress_layer_ids: frozenset[str] | None = None,
    target_frames: int | None = None,
    clear_timeline_words: bool = False,
    effective_fps: int | None = None,
) -> dict[str, Any]:
    """Slice and time-shift a render_bundle into a self-contained silent segment sub-bundle."""
    run_start = int(run["start_ms"])
    run_end = int(run["end_ms"])
    run_dur = max(1, int(run["duration_ms"]))
    extra_tail_ms = max(0, int(overlap_tail_ms))
    src_graph = render_bundle.get("composition_graph") or {}
    src_canvas = dict(render_bundle.get("canvas") or {})
    src_fps = int(src_canvas.get("fps") or src_graph.get("fps") or 30)
    fps = (
        max(1, int(effective_fps))
        if isinstance(effective_fps, int)
        and not isinstance(effective_fps, bool)
        and effective_fps > 0
        else src_fps
    )

    has_fixed_frames = (
        isinstance(target_frames, int)
        and not isinstance(target_frames, bool)
        and target_frames > 0
        and extra_tail_ms == 0
    )
    effective_run_dur = (
        _exact_ms_for_frame_count(int(target_frames), fps)
        if has_fixed_frames
        else (run_dur + extra_tail_ms)
    )

    shifted_beats: list[dict[str, Any]] = []
    for idx, beat in enumerate(run["beats"]):
        b_copy = dict(beat)
        b_start = max(0, int(b_copy.get("start_ms", run_start)) - run_start)
        b_end = max(b_start + 1, int(b_copy.get("end_ms", run_end)) - run_start)
        clamped_end = min(run_dur, b_end) if b_end > b_start else b_start + 1
        b_copy["index"] = idx
        b_copy["start_ms"] = b_start
        b_copy["end_ms"] = clamped_end
        b_copy["duration_ms"] = max(1, clamped_end - b_start)
        if idx == 0:
            b_copy["transition_in"] = "cut"
            b_copy["transition_ms"] = 0
        shifted_beats.append(b_copy)

    if has_fixed_frames and shifted_beats:
        fixed_total_frames = int(target_frames)
        b_count = len(shifted_beats)
        b_emitted = 0
        b_ms_cursor = 0
        for b_idx, b_copy in enumerate(shifted_beats):
            rem_beats = b_count - b_idx - 1
            if b_idx == b_count - 1:
                b_frames = max(1, fixed_total_frames - b_emitted)
                b_end_ms = max(b_ms_cursor + 1, effective_run_dur)
            else:
                raw_end_f = round((int(b_copy["end_ms"]) * fps) / 1000.0)
                max_end_f = max(b_emitted + 1, fixed_total_frames - rem_beats)
                end_f = min(max_end_f, max(b_emitted + 1, raw_end_f))
                b_frames = max(1, end_f - b_emitted)
                b_end_ms = min(
                    max(b_ms_cursor + 1, effective_run_dur - rem_beats),
                    max(b_ms_cursor + 1, int(round(((b_emitted + b_frames) / float(fps)) * 1000))),
                )
            b_copy["start_ms"] = b_ms_cursor
            b_copy["end_ms"] = b_end_ms
            b_copy["duration_ms"] = max(1, b_end_ms - b_ms_cursor)
            b_copy["target_frames"] = b_frames
            b_emitted += b_frames
            b_ms_cursor = b_end_ms
    elif extra_tail_ms > 0 and shifted_beats:
        final_beat = shifted_beats[-1]
        final_beat["end_ms"] = int(final_beat["end_ms"]) + extra_tail_ms
        final_beat["duration_ms"] = max(
            1, int(final_beat["end_ms"]) - int(final_beat["start_ms"])
        )

    suppressed_ids = suppress_layer_ids or frozenset()
    shifted_layers: list[dict[str, Any]] = []
    for raw_layer in src_graph.get("layers") or []:
        if not isinstance(raw_layer, Mapping):
            continue
        layer_id = str(raw_layer.get("id") or "")
        layer_type = str(raw_layer.get("layer_type") or raw_layer.get("type") or "")
        if suppress_captions and (
            layer_id == "system_rtl_captions" or layer_type == "rtl_captions"
        ):
            continue
        if layer_id and layer_id in suppressed_ids:
            continue
        tw = raw_layer.get("time_window")
        l_start = int(tw.get("start_ms", 0) or 0) if isinstance(tw, Mapping) else 0
        raw_end = tw.get("end_ms") if isinstance(tw, Mapping) else None
        l_end = int(raw_end) if raw_end is not None else run_end
        if l_end <= run_start or l_start >= run_end:
            continue
        clipped_start = max(0, l_start - run_start)
        clipped_end = (
            effective_run_dur
            if (extra_tail_ms > 0 or has_fixed_frames) and l_end >= run_end
            else min(effective_run_dur, l_end - run_start)
        )
        if clipped_end <= clipped_start:
            continue
        layer_copy = dict(raw_layer)
        layer_copy["time_window"] = {"start_ms": clipped_start, "end_ms": clipped_end}
        shifted_layers.append(layer_copy)

    sub_graph = dict(src_graph)
    sub_graph["total_duration_ms"] = effective_run_dur
    sub_graph["layers"] = shifted_layers

    src_timeline = render_bundle.get("word_timeline") or render_bundle.get("timeline")
    sub_timeline: dict[str, Any] | None = None
    if isinstance(src_timeline, Mapping):
        if clear_timeline_words:
            shifted_words: list[dict[str, Any]] = []
        else:
            shifted_words = []
            for raw_w in src_timeline.get("words") or []:
                if not isinstance(raw_w, Mapping):
                    continue
                w_start = int(raw_w.get("start_ms", 0) or 0)
                w_end = int(raw_w.get("end_ms", w_start) or w_start)
                if w_end <= run_start or w_start >= run_end:
                    continue
                w_copy = dict(raw_w)
                w_copy["start_ms"] = max(0, w_start - run_start)
                w_copy["end_ms"] = min(
                    effective_run_dur, max(w_copy["start_ms"] + 1, w_end - run_start)
                )
                shifted_words.append(w_copy)
        sub_timeline = {
            **dict(src_timeline),
            "total_duration_ms": effective_run_dur,
            "words": shifted_words,
        }

    src_canvas["total_duration_ms"] = effective_run_dur
    src_canvas["total_frames"] = (
        int(target_frames)
        if has_fixed_frames
        else max(1, math.ceil((effective_run_dur / 1000.0) * fps))
    )

    from persiancraft.providers.audio.viseme_lipsync import slice_viseme_bundle_payload

    sliced_visemes = slice_viseme_bundle_payload(
        render_bundle,
        run_start_ms=run_start,
        run_end_ms=run_end,
        effective_run_dur_ms=effective_run_dur,
    )

    return {
        **dict(render_bundle),
        **sliced_visemes,
        "render_backend": "video_plate" if run["kind"] == "video_plate" else "cdp_pipe",
        "audio_path": None,
        "no_audio": True,
        "composition_graph": sub_graph,
        "canvas": src_canvas,
        "beats": shifted_beats,
        "timeline": sub_timeline,
        "word_timeline": sub_timeline,
    }


def _normalize_hybrid_comp_layers(
    raw_layers: Any,
    *,
    total_dur_ms: int,
) -> list[dict[str, Any]]:
    """Normalize composition layers for video_plate validation & global ASS/HUD compilation."""
    if not isinstance(raw_layers, Sequence) or isinstance(raw_layers, (str, bytes)):
        return []
    safe_total = max(1, int(total_dur_ms))
    normalized: list[dict[str, Any]] = []
    for raw_layer in raw_layers:
        if not isinstance(raw_layer, Mapping):
            continue
        layer_copy = dict(raw_layer)
        tw = layer_copy.get("time_window")
        if isinstance(tw, Mapping):
            l_start = max(0, int(tw.get("start_ms", 0) or 0))
            raw_end = tw.get("end_ms")
            l_end = (
                max(l_start + 1, int(raw_end))
                if isinstance(raw_end, (int, float)) and not isinstance(raw_end, bool)
                else max(safe_total, l_start + 1)
            )
            layer_copy["time_window"] = {"start_ms": l_start, "end_ms": l_end}
        else:
            layer_copy["time_window"] = {"start_ms": 0, "end_ms": safe_total}
        has_explicit_img = any(
            isinstance(layer_copy.get(k), str) and str(layer_copy.get(k)).strip()
            for k in ("image_path", "asset_path", "png_path", "src")
        )
        if not has_explicit_img:
            raw_ref = layer_copy.get("asset_ref")
            if isinstance(raw_ref, str) and raw_ref.strip():
                cleaned_ref = raw_ref.strip()
                if Path(cleaned_ref).suffix.lower() in {".png", ".webp"}:
                    layer_copy["asset_path"] = cleaned_ref
        normalized.append(layer_copy)
    return normalized


def _compute_hybrid_xfade_overlaps(
    planned_segments: Sequence[Mapping[str, Any]],
    *,
    fps: int,
) -> tuple[list[int], list[tuple[str, int]]]:
    """Compute clamped, frame-snapped xfade overlaps T_i (ms) to eliminate cumulative drift."""
    count = len(planned_segments)
    overlap_tails_ms = [0] * count
    eff_transitions: list[tuple[str, int]] = [("none", 0)]
    for idx in range(1, count):
        trans_name = _map_beat_transition_to_xfade(
            str(planned_segments[idx].get("transition_in") or "cut")
        )
        req_trans_s = max(0.0, float(planned_segments[idx].get("transition_ms", 0) or 0) / 1000.0)
        if trans_name == "none" or req_trans_s <= 0.0:
            eff_transitions.append(("none", 0))
            continue
        prev_dur_s = max(1, int(planned_segments[idx - 1]["base_duration_ms"])) / 1000.0
        curr_dur_s = max(1, int(planned_segments[idx]["base_duration_ms"])) / 1000.0
        clamped_s = min(req_trans_s, 0.45 * min(prev_dur_s, curr_dur_s))
        overlap_frames = int(math.floor(clamped_s * fps))
        if overlap_frames <= 0:
            eff_transitions.append(("none", 0))
            continue
        snapped_ms = int(round((overlap_frames / float(fps)) * 1000.0))
        overlap_tails_ms[idx - 1] = snapped_ms
        eff_transitions.append((trans_name, snapped_ms))
    return overlap_tails_ms, eff_transitions


@dataclass
class _RunContext:
    job_id: str
    project_id: str
    opts: PipelineRunOptions
    render_dir: Path
    run_events: list[dict[str, Any]] = field(default_factory=list)
    hook_errors: list[dict[str, Any]] = field(default_factory=list)
    budget_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    reserved_or_committed_credits: int = 0
    deepfilter_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    deepfilter_cache: dict[tuple[str, Path], Path] = field(default_factory=dict)
    resolved_deepfilter_bin: str | None = None
    human_mic_snapshot_path: Path | None = None
    human_mic_dsp_options: tuple[float, bool] | None = None


@dataclass
class _PreflightState:
    spec: ProjectSpecV1
    raw_spec_digest: str
    brand_kit: BrandKitSpec | None
    ad_campaign: AdCampaignSpec | None
    linter_report: QAReportV1
    stitching_eligible: bool
    blocks: list[AudioBlockSpec]
    cached_keys: set[str]
    uncached_credits: int
    media_plugins_used: list[str]
    media_validations: list[dict[str, Any]]
    matting_results: list[dict[str, Any]] = field(default_factory=list)
    human_mic_whole_project: bool = False
    legacy_key_map: dict[str, list[str]] = field(default_factory=dict)
    video_gen_manifest: dict[str, Any] | None = None
    video_gen_manifest_path: Path | None = None
    video_gen_manifest_base_dir: Path | None = None
    video_gen_manifest_base_dir_stat: tuple[int, int] | None = None
    video_gen_local_input_stats: dict[Path, tuple[int, int, str]] = field(default_factory=dict)
    video_gen_credits_estimated: int = 0
    video_gen_plan_summary: dict[str, Any] | None = None
    allow_legacy_cas_regeneration: bool = False
    campaign_eval_now: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class _TtsPhaseState:
    voice_provider: Any
    block_artifacts: list[dict[str, Any]]
    blocks_cached: int
    blocks_synthesized: int
    credits_spent: int


class ModularPipelineRunner:
    """End-to-end 9-contract pipeline orchestrator with HookBus, CAS, and redacted SSE history."""

    def __init__(
        self,
        container: StudioContainer,
        *,
        max_jobs: int = 200,
        preview_dispatcher: Callable[..., Any] | None = None,
        matting_worker: Any | None = None,
    ) -> None:
        self.container = container
        self._max_jobs = max(1, max_jobs)
        self._preview_dispatcher = preview_dispatcher
        self._matting_worker = matting_worker
        self._job_events: OrderedDict[str, deque[dict[str, Any]]] = OrderedDict()
        self._cache_key_locks: OrderedDict[str, asyncio.Lock] = OrderedDict()
        self._active_job_ids: set[str] = set()

    def get_job_events(self, job_id: str) -> list[dict[str, Any]]:
        """Return a copy of all redacted events recorded for `job_id` for SSE replay."""
        events = self._job_events.get(job_id)
        if events is None:
            return []
        self._job_events.move_to_end(job_id)
        return [dict(ev) for ev in events]

    def _get_cache_key_lock(self, cache_key: str) -> asyncio.Lock:
        lock = self._cache_key_locks.get(cache_key)
        if lock is not None:
            self._cache_key_locks.move_to_end(cache_key)
            return lock
        lock = asyncio.Lock()
        self._cache_key_locks[cache_key] = lock
        if len(self._cache_key_locks) > 512:
            for old_key, old_lock in list(self._cache_key_locks.items()):
                if old_key != cache_key and not old_lock.locked():
                    self._cache_key_locks.pop(old_key, None)
                if len(self._cache_key_locks) <= 512:
                    break
        return lock

    def _record_event(
        self,
        job_id: str,
        event_type: str,
        *,
        stage: str,
        run_events: list[dict[str, Any]],
        **fields: Any,
    ) -> dict[str, Any]:
        raw_event: dict[str, Any] = {
            "job_id": job_id,
            "event": event_type,
            "stage": stage,
            "timestamp": utc_now_iso(),
            **fields,
        }
        safe_event = redact_value(raw_event)
        if job_id in self._job_events:
            self._job_events.move_to_end(job_id)
            self._job_events[job_id].append(safe_event)
        else:
            self._job_events[job_id] = deque([safe_event], maxlen=256)
            while len(self._job_events) > self._max_jobs:
                self._job_events.popitem(last=False)
        run_events.append(safe_event)
        return safe_event

    def _persist_step(
        self,
        job_id: str,
        step_key: str,
        stage: JobStage,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        safe_payload = redact_value(payload) if payload is not None else None
        idempotency_key = f"{job_id}:{step_key}"
        return self.container.db.upsert_job_step(
            job_id=job_id,
            step_key=step_key,
            stage=stage.value,
            idempotency_key=idempotency_key,
            payload=safe_payload,
        )

    async def _persist_step_async(
        self,
        job_id: str,
        step_key: str,
        stage: JobStage,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return await _run_in_thread_held_until_settled(
            self._persist_step,
            job_id,
            step_key,
            stage,
            payload,
        )

    async def _emit_hook(
        self,
        hook_event: HookEvent,
        payload: dict[str, Any],
        *,
        ctx: _RunContext,
        stage: JobStage,
    ) -> dict[str, Any]:
        out_payload, errs = await self.container.hooks.emit(
            hook_event,
            {"job_id": ctx.job_id, "project_id": ctx.project_id, **payload},
        )
        ctx.hook_errors.extend(redact_value(errs))
        self._record_event(
            ctx.job_id,
            f"hook.{hook_event.value}",
            stage=stage.value,
            run_events=ctx.run_events,
            hook_event=hook_event.value,
            payload=out_payload,
        )
        return out_payload

    async def _checkpoint_stage(
        self,
        ctx: _RunContext,
        step_key: str,
        stage: JobStage,
        event_type: str,
        payload: dict[str, Any],
        **extra_event_fields: Any,
    ) -> None:
        await self._persist_step_async(ctx.job_id, step_key, stage, payload)
        self._record_event(
            ctx.job_id,
            event_type,
            stage=stage.value,
            run_events=ctx.run_events,
            **{**payload, **extra_event_fields},
        )

    def _load_raw_project_context(
        self, project_id: str
    ) -> tuple[ProjectSpecV1, BrandKitSpec | None, AdCampaignSpec | None]:
        try:
            spec, brand_kit, ad_campaign = self.container.load_project_context(project_id)
        except ProjectNotFoundError as exc:
            raise PipelineExecutionError(
                str(exc), status_code=404, code="project_not_found"
            ) from exc
        except MissingProjectReferenceError as exc:
            raise PipelineExecutionError(
                str(exc),
                status_code=422,
                code="missing_project_reference",
                details={"ref_kind": exc.ref_kind, "ref_id": exc.ref_id},
            ) from exc
        except ValidationError as exc:
            raise PipelineExecutionError(
                f"Invalid project specification for '{project_id}': {exc}",
                status_code=422,
                code="invalid_project_spec",
            ) from exc
        return spec, brand_kit, ad_campaign

    def _resolve_overlay_provider(
        self,
        layer: ResolvedOverlayLayer,
        *,
        render_profile: RenderProfileSpec | None = None,
    ) -> Any:
        overlay_chain = self.container.registry.resolve_chain(PluginKind.OVERLAY)
        by_id = {p.manifest.id: p for p in overlay_chain}

        def _supports(plugin: Any) -> bool:
            supported_fn = getattr(plugin, "supported_layer_types", None)
            return bool(
                plugin is not None
                and callable(supported_fn)
                and layer.layer_type.value in supported_fn()
            )

        if layer.plugin_id in by_id and _supports(by_id[layer.plugin_id]):
            return by_id[layer.plugin_id]

        if render_profile is not None:
            for candidate_id in render_profile.default_overlay_ids:
                plugin = by_id.get(candidate_id)
                if _supports(plugin):
                    return plugin

        matching: list[tuple[int, int, Any]] = []
        for idx, plugin in enumerate(overlay_chain):
            supported_fn = getattr(plugin, "supported_layer_types", None)
            if not callable(supported_fn):
                continue
            supported = supported_fn()
            if layer.layer_type.value in supported:
                matching.append((len(supported), idx, plugin))
        if matching:
            matching.sort(key=lambda item: (item[0], item[1]))
            return matching[0][2]

        return self.container.registry.resolve(PluginKind.OVERLAY)

    async def _validate_audio_assets_preflight(
        self,
        ctx: _RunContext,
        spec: ProjectSpecV1,
        *,
        require_files: bool,
    ) -> None:
        """Validate requested bgm_id and sfx_id references before any paid TTS spend."""
        assets_root = self.container.settings.resolved_assets_dir()
        vault = SfxVault(assets_root / "audio")

        async def _reject_audio_preflight(
            code: str,
            msg: str,
            details: dict[str, Any],
        ) -> None:
            await self._checkpoint_stage(
                ctx,
                "audio_preflight",
                JobStage.FAILED,
                "audio_preflight_rejected",
                {"reason": code, **details},
            )
            await self._checkpoint_stage(
                ctx,
                "finalize",
                JobStage.FAILED,
                "pipeline_failed",
                {
                    "dry_run": ctx.opts.dry_run,
                    "qa_passed": False,
                    "disclosure_persisted": False,
                    "code": code,
                    **details,
                },
            )
            raise PipelineExecutionError(
                msg,
                status_code=422,
                code=code,
                details=details,
            )

        raw_bgm_id = getattr(spec.audio_config, "bgm_id", None)
        if (
            isinstance(raw_bgm_id, str)
            and raw_bgm_id.strip()
            and raw_bgm_id.strip().lower() != "none"
        ):
            clean_bgm = raw_bgm_id.strip()
            try:
                resolved_bgm = await asyncio.to_thread(vault.resolve, clean_bgm, kind="bgm")
            except ValueError as exc:
                await _reject_audio_preflight(
                    "invalid_audio_asset_id",
                    str(exc),
                    {"kind": "bgm", "asset_id": clean_bgm},
                )
                return
            if require_files and resolved_bgm is None:
                msg = (
                    f"Requested bgm_id '{clean_bgm}' could not be resolved in local audio vault "
                    f"({assets_root / 'audio' / 'bgm'})"
                )
                await _reject_audio_preflight(
                    "missing_audio_asset",
                    msg,
                    {"kind": "bgm", "asset_id": clean_bgm},
                )

        # Validate SFX ID syntax across all declared beats (including hook variants),
        # but require local files only for primary spec.beats that the render mixer consumes.
        beat_checks: list[tuple[BeatSpec, bool]] = [(beat, True) for beat in spec.beats]
        for variant in spec.hook_variants:
            beat_checks.extend((beat, False) for beat in variant)
        for beat, will_mix in beat_checks:
            for cue in getattr(beat, "sfx_cues", None) or []:
                raw_sfx_id = getattr(cue, "sfx_id", None)
                if not isinstance(raw_sfx_id, str) or not raw_sfx_id.strip():
                    await _reject_audio_preflight(
                        "invalid_audio_asset_id",
                        f"Declared SFX cue on beat '{beat.id}' has a blank or invalid sfx_id",
                        {"kind": "sfx", "asset_id": str(raw_sfx_id or ""), "beat_id": beat.id},
                    )
                    return
                clean_sfx = raw_sfx_id.strip()
                try:
                    resolved_sfx = await asyncio.to_thread(vault.resolve, clean_sfx, kind="sfx")
                except ValueError as exc:
                    await _reject_audio_preflight(
                        "invalid_audio_asset_id",
                        str(exc),
                        {"kind": "sfx", "asset_id": clean_sfx, "beat_id": beat.id},
                    )
                    return
                if require_files and will_mix and resolved_sfx is None:
                    msg = (
                        f"Requested sfx_id '{clean_sfx}' on beat '{beat.id}' could not be "
                        f"resolved in local audio vault ({assets_root / 'audio' / 'sfx'})"
                    )
                    await _reject_audio_preflight(
                        "missing_audio_asset",
                        msg,
                        {"kind": "sfx", "asset_id": clean_sfx, "beat_id": beat.id},
                    )

        await self._checkpoint_stage(
            ctx,
            "audio_preflight",
            JobStage.MEDIA_READY,
            "audio_preflight_passed",
            {"require_files": require_files},
        )

    def _validate_media_assets(self, spec: ProjectSpecV1) -> tuple[list[str], list[dict[str, Any]]]:
        media_chain = self.container.registry.resolve_chain(PluginKind.MEDIA)
        by_id = {p.manifest.id: p for p in media_chain}
        mode_to_plugin = {
            "hero_art": "hero_art",
            "real_photo": "real_photo_tasl",
            "vector_motion": "vector_motion",
            "user_upload": "user_upload",
            "video_plate": "user_upload",
        }
        assets_root = self.container.settings.resolved_assets_dir().resolve()
        used_ids: set[str] = set()
        validations: list[dict[str, Any]] = []

        all_beats = [*spec.beats, *(b for variant in spec.hook_variants for b in variant)]
        for beat in all_beats:
            target_id = mode_to_plugin.get(beat.visual_mode)
            plugin = by_id.get(target_id) if target_id else None
            use_real_photo_fallback = (
                beat.visual_mode == "real_photo" and plugin is None
            )
            if not use_real_photo_fallback and plugin is None and media_chain:
                plugin = media_chain[0]
            if not use_real_photo_fallback and plugin is None:
                continue
            active_plugin_id = (
                "real_photo_technical_fallback"
                if use_real_photo_fallback or plugin is None
                else str(plugin.manifest.id)
            )
            used_ids.add(active_plugin_id)
            beat_refs: list[str] = list(beat.asset_refs)
            seen_refs: set[str] = set(beat_refs)
            if isinstance(beat.scene_props, dict):
                for prop_key in _SCENE_MEDIA_PROP_KEYS:
                    if prop_key not in beat.scene_props:
                        continue
                    raw_val = beat.scene_props.get(prop_key)
                    norm_ref = _normalize_scene_asset_key(raw_val)
                    if norm_ref is None:
                        if prop_key in ("video_plate_url", "hud_png_ref") and raw_val is not None:
                            beat_refs.append(str(raw_val))
                        continue
                    if prop_key == "video_plate_url" and Path(norm_ref).suffix.lower() not in {
                        ".mp4",
                        ".png",
                        ".jpg",
                        ".jpeg",
                        ".webp",
                    }:
                        ext = Path(norm_ref).suffix.lower()
                        validations.append(
                            {
                                "valid": False,
                                "asset_ref": norm_ref,
                                "plugin_id": active_plugin_id,
                                "reason": f"unsupported_plate_extension:{ext}",
                            }
                        )
                        continue
                    if prop_key == "hud_png_ref" and Path(norm_ref).suffix.lower() not in {
                        ".png",
                        ".webp",
                    }:
                        ext = Path(norm_ref).suffix.lower()
                        validations.append(
                            {
                                "valid": False,
                                "asset_ref": norm_ref,
                                "plugin_id": active_plugin_id,
                                "reason": f"unsupported_hud_extension:{ext}",
                            }
                        )
                        continue
                    if norm_ref in seen_refs:
                        continue
                    resolved_candidate = (assets_root / norm_ref).resolve()
                    if (
                        resolved_candidate.is_relative_to(assets_root)
                        and resolved_candidate.is_file()
                    ) or prop_key in ("video_plate_url", "hud_png_ref"):
                        beat_refs.append(norm_ref)
                        seen_refs.add(norm_ref)
                for _nested_key, nested_val in _iter_nested_scene_media_refs(beat.scene_props):
                    norm_ref = _normalize_scene_asset_key(nested_val)
                    if norm_ref is None or norm_ref in seen_refs:
                        continue
                    resolved_candidate = (assets_root / norm_ref).resolve()
                    if (
                        resolved_candidate.is_relative_to(assets_root)
                        and resolved_candidate.is_file()
                    ):
                        beat_refs.append(norm_ref)
                        seen_refs.add(norm_ref)
                if _HUD_ANCHOR_PROP_KEY in beat.scene_props:
                    raw_anchors = beat.scene_props.get(_HUD_ANCHOR_PROP_KEY)
                    if raw_anchors is not None:
                        norm_anchors = (
                            _normalize_scene_asset_key(raw_anchors)
                            if isinstance(raw_anchors, str)
                            else None
                        )
                        if norm_anchors is None or Path(norm_anchors).suffix.lower() != ".json":
                            validations.append(
                                {
                                    "valid": False,
                                    "asset_ref": str(raw_anchors),
                                    "plugin_id": active_plugin_id,
                                    "reason": "invalid_hud_anchors_json",
                                }
                            )
            for idx, asset_ref in enumerate(beat_refs):
                meta: dict[str, Any] = {"beat_id": beat.id, "visual_mode": beat.visual_mode}
                if _is_safe_asset_ref(asset_ref):
                    candidate_file = (assets_root / asset_ref.lstrip("/")).resolve()
                    if candidate_file.is_relative_to(assets_root) and candidate_file.is_file():
                        meta["size_bytes"] = candidate_file.stat().st_size
                if beat.visual_mode == "real_photo" and idx < len(beat.tasl_attributions):
                    meta["tasl"] = beat.tasl_attributions[idx].model_dump()
                elif beat.visual_mode == "real_photo" and beat.tasl_attributions:
                    meta["tasl"] = beat.tasl_attributions[0].model_dump()
                if use_real_photo_fallback:
                    validations.append(_validate_real_photo_technical_fallback(asset_ref, meta))
                    continue
                validate_fn = getattr(plugin, "validate_asset", None)
                result = validate_fn(asset_ref, meta) if callable(validate_fn) else None
                if isinstance(result, dict):
                    validations.append(result)
                else:
                    validations.append(
                        {
                            "valid": False,
                            "asset_ref": asset_ref,
                            "plugin_id": active_plugin_id,
                            "reason": (
                                "media_provider_invalid_validation_result"
                                if callable(validate_fn)
                                else "media_provider_missing_validate_asset"
                            ),
                        }
                    )

        return sorted(used_ids), validations

    def _resolve_render_dir(
        self,
        project_id: str,
        job_id: str,
        *,
        aspect_ratio: str | None = None,
    ) -> Path:
        renders_root = (self.container.settings.resolved_data_dir() / "renders").resolve()
        aspect_slug = (aspect_ratio or "default").replace(":", "x")
        exec_subdir = f"run_{aspect_slug}_{uuid.uuid4().hex[:8]}"
        render_dir = (renders_root / project_id / job_id / exec_subdir).resolve()
        if not render_dir.is_relative_to(renders_root):
            raise PipelineExecutionError(
                "Resolved render directory escapes renders root",
                status_code=422,
                code="invalid_render_path",
            )
        return render_dir

    def _resolve_preview_dir(self, project_id: str, preview_job_id: str) -> Path:
        renders_root = (self.container.settings.resolved_data_dir() / "renders").resolve()
        preview_dir = (renders_root / preview_job_id).resolve()
        if not preview_dir.is_relative_to(renders_root):
            raise PipelineExecutionError(
                f"Resolved preview directory for '{project_id}' escapes renders root",
                status_code=422,
                code="invalid_render_path",
            )
        return preview_dir

    def _build_render_bundle_base(
        self,
        *,
        job_id: str,
        effective_spec: ProjectSpecV1,
        composition_graph: CompositionGraphV1,
        word_timeline: WordTimelineV1 | None,
        render_plugin: Any,
        dry_run: bool,
        audio_path: str | None,
        block_artifacts: Sequence[Mapping[str, Any]] | None = None,
        post_atempo: float | None = None,
    ) -> tuple[CompositionGraphV1, dict[str, Any], list[dict[str, Any]], int]:
        """Build the shared render-bundle core (assets, timed beats, overlays, theme, canvas)."""
        timing_timeline = word_timeline or WordTimelineV1(
            source_aligner="none",
            total_duration_ms=composition_graph.total_duration_ms,
            words=[],
        )
        config_dir = self.container.settings.resolved_config_dir()
        raw_theme_pack_id = (
            effective_spec.extensions.get("theme_pack")
            or effective_spec.project_meta.style_pack_id
            or DEFAULT_STYLE_PACK_ID
        )
        theme_pack_id = str(raw_theme_pack_id).strip() or DEFAULT_STYLE_PACK_ID
        theme_pack = resolve_theme_tokens(theme_pack_id, config_dir=config_dir)
        theme_tokens = dict(theme_pack.get("css_vars") or {})
        render_profile, _ = resolve_project_render_profile(
            effective_spec,
            theme_pack=theme_pack,
            config_dir=config_dir,
        )

        assets_map = self._build_assets_map(composition_graph, effective_spec)
        timed_beats = _build_timed_render_beats(
            effective_spec,
            timing_timeline,
            max(composition_graph.total_duration_ms, timing_timeline.total_duration_ms),
            assets_map=assets_map,
            render_profile=render_profile,
        )
        beats_end_ms = int(timed_beats[-1]["end_ms"]) if timed_beats else 0
        stretched_total_ms = max(
            composition_graph.total_duration_ms,
            timing_timeline.total_duration_ms,
            beats_end_ms,
        )
        if stretched_total_ms > composition_graph.total_duration_ms:
            composition_graph = _sync_composition_graph_duration(
                composition_graph,
                effective_spec,
                timed_beats,
                stretched_total_ms,
            )

        overlay_descriptors: list[dict[str, Any]] = []
        for resolved_layer in composition_graph.layers:
            overlay_plugin = self._resolve_overlay_provider(
                resolved_layer, render_profile=render_profile
            )
            descriptor = overlay_plugin.build_render_descriptor(
                OverlayLayerSpec(
                    id=resolved_layer.id,
                    layer_type=resolved_layer.layer_type,
                    plugin_id=resolved_layer.plugin_id,
                    enabled=True,
                    z_index=resolved_layer.z_index,
                    anchor=AnchorPosition.CUSTOM_RECT,
                    rect=resolved_layer.rect,
                    opacity=resolved_layer.opacity,
                    time_window=resolved_layer.time_window,
                    safe_zone_policy=resolved_layer.safe_zone_policy,
                    is_paid_promotion=resolved_layer.is_paid_promotion,
                    audio_duck_db=resolved_layer.audio_duck_db,
                    asset_ref=resolved_layer.asset_ref,
                    props=dict(resolved_layer.props),
                )
            )
            descriptor["source"] = resolved_layer.source
            descriptor["safe_zone_ok"] = resolved_layer.safe_zone_ok
            descriptor["safe_zone_violations"] = list(resolved_layer.safe_zone_violations)
            overlay_descriptors.append(descriptor)

        total_frames = max(
            1,
            math.ceil((composition_graph.total_duration_ms / 1000.0) * composition_graph.fps),
        )
        custom_chrome_flags = getattr(render_plugin, "build_chrome_sandbox_flags", None)
        chrome_sandbox_flags = (
            list(custom_chrome_flags(render_port=self.container.settings.port))
            if callable(custom_chrome_flags)
            else list(build_chrome_sandbox_flags(render_port=self.container.settings.port))
        )
        timeline_dump = word_timeline.model_dump() if word_timeline is not None else None
        comp_graph_dump = composition_graph.model_dump()
        lang_code = effective_spec.project_meta.lang
        lang_dir = (
            "rtl" if lang_code.strip().lower().split("-")[0] in _RTL_LANG_PREFIXES else "ltr"
        )

        from persiancraft.providers.audio.viseme_lipsync import build_viseme_bundle_payload

        raw_atempo = (
            float(post_atempo)
            if (
                post_atempo is not None
                and math.isfinite(float(post_atempo))
                and float(post_atempo) > 0.0
            )
            else float(effective_spec.audio_config.post_atempo or 1.0)
        )
        eff_atempo = resolve_effective_post_atempo(raw_atempo) or 1.0
        viseme_payload = build_viseme_bundle_payload(
            word_timeline,
            beats=timed_beats,
            block_artifacts=block_artifacts if not dry_run else None,
            post_atempo=eff_atempo,
            total_duration_ms=composition_graph.total_duration_ms,
        )

        bundle_base: dict[str, Any] = {
            "schema_version": "1.0",
            "job_id": job_id,
            "project_id": effective_spec.project_meta.id,
            "dry_run": dry_run,
            "composition_graph": comp_graph_dump,
            "timeline": timeline_dump,
            "word_timeline": timeline_dump,
            **viseme_payload,
            "audio_path": audio_path,
            "assets": assets_map,
            "canvas": {
                "aspect_ratio": composition_graph.aspect_ratio,
                "width": composition_graph.width,
                "height": composition_graph.height,
                "fps": composition_graph.fps,
                "total_duration_ms": composition_graph.total_duration_ms,
                "total_frames": total_frames,
                "safe_zone_profile": composition_graph.safe_zone_profile,
                "safe_area": composition_graph.safe_area.model_dump(),
            },
            "lang": lang_code,
            "locale": {"lang": lang_code, "dir": lang_dir},
            "style_pack_id": effective_spec.project_meta.style_pack_id,
            "typography_pack_id": effective_spec.project_meta.typography_pack_id,
            "theme_pack": theme_pack,
            "theme_tokens": theme_tokens,
            "render_profile": render_profile.model_dump(),
            "beats": timed_beats,
            "overlay_descriptors": overlay_descriptors,
            "chrome_sandbox_flags": chrome_sandbox_flags,
        }
        return composition_graph, bundle_base, overlay_descriptors, total_frames

    def _build_assets_map(
        self,
        composition_graph: CompositionGraphV1,
        effective_spec: ProjectSpecV1,
    ) -> dict[str, str]:
        assets_root = self.container.settings.resolved_assets_dir().resolve()
        candidate_refs: list[str] = []
        for layer in composition_graph.layers:
            if layer.asset_ref:
                candidate_refs.append(layer.asset_ref)
        for beat in effective_spec.beats:
            candidate_refs.extend(beat.asset_refs)

        assets_map: dict[str, str] = {}
        for ref in candidate_refs:
            if not _is_safe_asset_ref(ref):
                continue
            normalized_key = ref.lstrip("/")
            resolved_path = (assets_root / normalized_key).resolve()
            if resolved_path.is_relative_to(assets_root):
                assets_map[normalized_key] = normalized_key

        for beat in effective_spec.beats:
            if not isinstance(beat.scene_props, dict):
                continue
            for prop_key in (*_SCENE_MEDIA_PROP_KEYS, _HUD_ANCHOR_PROP_KEY):
                norm_ref = _normalize_scene_asset_key(beat.scene_props.get(prop_key))
                if norm_ref is None or norm_ref in assets_map:
                    continue
                if prop_key == _HUD_ANCHOR_PROP_KEY and Path(norm_ref).suffix.lower() != ".json":
                    continue
                resolved_path = (assets_root / norm_ref).resolve()
                if resolved_path.is_relative_to(assets_root) and resolved_path.is_file():
                    assets_map[norm_ref] = norm_ref
            for _nested_key, nested_val in _iter_nested_scene_media_refs(beat.scene_props):
                norm_ref = _normalize_scene_asset_key(nested_val)
                if norm_ref is None or norm_ref in assets_map:
                    continue
                resolved_path = (assets_root / norm_ref).resolve()
                if resolved_path.is_relative_to(assets_root) and resolved_path.is_file():
                    assets_map[norm_ref] = norm_ref
        return assets_map

    @staticmethod
    def _is_zero_credit_local_voice(voice_provider: Any) -> bool:
        """Return True for offline zero-credit local voice providers (piper_farsi, tiny_ava)."""
        if voice_provider is None:
            return False
        manifest = getattr(voice_provider, "manifest", None)
        if manifest is None or bool(getattr(manifest, "requires_network", True)):
            return False
        est_fn = getattr(voice_provider, "estimate_credits", None)
        if not callable(est_fn):
            return False
        try:
            return int(est_fn("probe", str(getattr(manifest, "id", "")))) == 0
        except Exception:
            return False

    def _resolve_waveform_aligner(self, current_aligner: Any) -> Any | None:
        """Return a waveform-capable aligner (not glyph-fallback-only elevenlabs_native_ts)."""
        if current_aligner is not None and getattr(
            getattr(current_aligner, "manifest", None), "id", ""
        ) != "elevenlabs_native_ts":
            return current_aligner
        for pref in ("faster_whisper_stable_ts", "mms_q8_onnx"):
            try:
                cand = self.container.registry.resolve(
                    PluginKind.ALIGNER, preferred_id=pref, strict=True
                )
            except PluginNotFoundError:
                continue
            if cand is not None:
                return cand
        return None

    def _tighten_block_audio_silence(
        self,
        spec: ProjectSpecV1,
        block_artifacts: list[dict[str, Any]],
        render_dir: Path,
        *,
        ffmpeg_bin: str | None = None,
        has_waveform_aligner: bool = True,
    ) -> list[dict[str, Any]]:
        """Opt-in pre-alignment FFmpeg silenceremove keeping word_timeline synced to TTS."""
        raw_cfg = spec.extensions.get("pre_align_smart_pacing")
        if not raw_cfg:
            return block_artifacts
        cfg: dict[str, Any] = raw_cfg if isinstance(raw_cfg, dict) else {}
        try:
            max_pause_s = max(0.1, min(2.0, float(cfg.get("max_pause_s", 0.35))))
        except (TypeError, ValueError):
            max_pause_s = 0.35
        try:
            threshold_db = max(-60.0, min(-15.0, float(cfg.get("threshold_db", -40.0))))
        except (TypeError, ValueError):
            threshold_db = -40.0

        ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
        if not ffmpeg:
            return block_artifacts

        render_dir.mkdir(parents=True, exist_ok=True)
        filter_expr = (
            f"silenceremove=stop_periods=-1:stop_duration={max_pause_s:g}"
            f":stop_threshold={threshold_db:g}dB"
        )
        updated: list[dict[str, Any]] = []
        for idx, artifact in enumerate(block_artifacts):
            # Never discard valid provider timestamps unless a waveform aligner can re-align.
            if not has_waveform_aligner and artifact.get("alignment"):
                updated.append(artifact)
                continue
            raw_path = artifact.get("audio_path")
            if not isinstance(raw_path, str) or not raw_path.strip():
                updated.append(artifact)
                continue
            src = Path(raw_path)
            if not src.is_file():
                updated.append(artifact)
                continue
            block_idx = int(artifact.get("block_index", idx))
            dest = render_dir / f"block_{block_idx}.tightened.wav"
            try:
                proc = subprocess.run(  # noqa: S603
                    [
                        ffmpeg,
                        "-y",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-threads",
                        "2",
                        "-i",
                        str(src),
                        "-af",
                        filter_expr,
                        "-ar",
                        "48000",
                        "-ac",
                        "1",
                        "-c:a",
                        "pcm_s16le",
                        str(dest),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=60,
                )
            except (subprocess.TimeoutExpired, OSError):
                dest.unlink(missing_ok=True)
                updated.append(artifact)
                continue
            if proc.returncode == 0 and dest.is_file() and dest.stat().st_size > 44:
                patched = dict(artifact)
                patched["audio_path"] = str(dest)
                # Clear pre-trim alignment & phoneme timings so downstream uses shortened audio.
                patched["alignment"] = None
                patched.pop("phoneme_timings", None)
                patched["pre_align_tightened"] = True
                updated.append(patched)
            else:
                dest.unlink(missing_ok=True)
                updated.append(artifact)
        return updated

    def _align_all_blocks(
        self,
        project_id: str,
        spec: ProjectSpecV1,
        block_artifacts: list[dict[str, Any]],
        aligner_plugin: Any,
    ) -> WordTimelineV1:
        """Align every audio block against its own beats' display_text and concatenate."""
        beats_by_id = {b.id: b for b in spec.beats}
        all_words: list[WordTiming] = []
        all_crosswalk: list[dict[str, Any]] = []
        block_sources: list[str] = []
        offset_ms = 0
        display_offset = 0
        tts_offset = 0

        for artifact in block_artifacts:
            beat_ids = list(artifact.get("beat_ids") or [])
            block_beats = [beats_by_id[bid] for bid in beat_ids if bid in beats_by_id]
            block_display_text = " ".join(b.display_text for b in block_beats).strip()
            block_audio_path = (
                Path(artifact["audio_path"])
                if artifact.get("audio_path")
                else (
                    self.container.settings.resolved_cas_dir()
                    / f"{project_id}.block_{artifact['block_index']}.dry_run.flac"
                )
            )
            block_raw_alignment = artifact.get("alignment") or None

            block_timeline: WordTimelineV1 = aligner_plugin.align(
                block_audio_path,
                block_display_text,
                raw_alignment=block_raw_alignment,
            )
            raw_src = str(block_timeline.source_aligner or "").strip()
            if raw_src and raw_src not in block_sources:
                block_sources.append(raw_src)

            raw_ws_token_beat_ids: list[str] = []
            ascii_token_beat_ids: list[str] = []
            ws_token_beat_ids: list[str] = []
            for b in block_beats:
                for _tok in b.display_text.split():
                    if _tok:
                        raw_ws_token_beat_ids.append(b.id)
                stripped_b, _ = strip_audio_tags(b.display_text)
                norm_b = normalize_persian(stripped_b)
                for _tok in _ASCII_WS_RE.split(norm_b):
                    if _tok:
                        ascii_token_beat_ids.append(b.id)
                for _tok in _NBSP_SPACE_RE.sub(" ", norm_b).split():
                    if _tok:
                        ws_token_beat_ids.append(b.id)

            indexed_crosswalk = [
                entry
                for entry in (block_timeline.token_crosswalk or [])
                if isinstance(entry, dict)
                and isinstance(entry.get("display_index"), int)
                and not isinstance(entry.get("display_index"), bool)
            ]
            emitted_crosswalk = [
                entry
                for entry in indexed_crosswalk
                if isinstance(entry.get("tts_indices"), list)
                and len(entry["tts_indices"]) > 0
                and (
                    "display_token" not in entry
                    or bool(str(entry.get("display_token") or "").strip())
                )
            ]
            if indexed_crosswalk:
                expected_disp_len = max(e["display_index"] for e in indexed_crosswalk) + 1
                if len(ascii_token_beat_ids) == expected_disp_len:
                    token_beat_ids = ascii_token_beat_ids
                elif len(ws_token_beat_ids) == expected_disp_len:
                    token_beat_ids = ws_token_beat_ids
                else:
                    has_nbsp_in_tokens = any(
                        _NBSP_SPACE_RE.search(str(e.get("display_token") or ""))
                        for e in indexed_crosswalk
                    )
                    token_beat_ids = (
                        ascii_token_beat_ids if has_nbsp_in_tokens else ws_token_beat_ids
                    )
            elif len(raw_ws_token_beat_ids) == len(block_timeline.words):
                token_beat_ids = raw_ws_token_beat_ids
            elif len(ws_token_beat_ids) == len(block_timeline.words):
                token_beat_ids = ws_token_beat_ids
            elif len(ascii_token_beat_ids) == len(block_timeline.words):
                token_beat_ids = ascii_token_beat_ids
            else:
                has_nbsp_in_words = any(
                    _NBSP_SPACE_RE.search(w.display_word) for w in block_timeline.words
                )
                token_beat_ids = (
                    ascii_token_beat_ids if has_nbsp_in_words else raw_ws_token_beat_ids
                )
            default_speaker = block_beats[0].speaker_id if block_beats else "narrator"

            max_word_end = 0
            prev_end_ms = offset_ms
            for word_idx, word in enumerate(block_timeline.words):
                cw_disp_idx: int | None = None
                if word_idx < len(emitted_crosswalk):
                    cw_disp_idx = emitted_crosswalk[word_idx]["display_index"]
                mapped_idx = (
                    cw_disp_idx
                    if cw_disp_idx is not None and 0 <= cw_disp_idx < len(token_beat_ids)
                    else word_idx
                )
                fallback_beat_id = (
                    token_beat_ids[mapped_idx]
                    if 0 <= mapped_idx < len(token_beat_ids)
                    else (block_beats[-1].id if block_beats else None)
                )
                eff_beat_id = word.beat_id or fallback_beat_id
                owning_beat = beats_by_id.get(eff_beat_id) if eff_beat_id else None
                raw_speaker = word.speaker_id
                if (
                    not raw_speaker
                    or (
                        raw_speaker == "narrator"
                        and owning_beat is not None
                        and owning_beat.speaker_id
                        and owning_beat.speaker_id != "narrator"
                    )
                ):
                    eff_speaker = (
                        owning_beat.speaker_id if owning_beat is not None else default_speaker
                    )
                else:
                    eff_speaker = raw_speaker

                w_start = max(prev_end_ms, word.start_ms + offset_ms)
                w_end = max(w_start + 1, word.end_ms + offset_ms)
                prev_end_ms = w_end
                max_word_end = max(max_word_end, w_end - offset_ms)
                all_words.append(
                    word.model_copy(
                        update={
                            "start_ms": w_start,
                            "end_ms": w_end,
                            "beat_id": eff_beat_id,
                            "speaker_id": eff_speaker,
                        }
                    )
                )

            max_display_idx = -1
            max_tts_idx = -1
            for entry in block_timeline.token_crosswalk:
                item = dict(entry)
                raw_disp_idx = item.get("display_index")
                if isinstance(raw_disp_idx, int) and not isinstance(raw_disp_idx, bool):
                    item["display_index"] = raw_disp_idx + display_offset
                    max_display_idx = max(max_display_idx, raw_disp_idx)

                raw_tts_indices = item.get("tts_indices")
                if isinstance(raw_tts_indices, list):
                    shifted_tts: list[int] = []
                    for t_idx in raw_tts_indices:
                        if isinstance(t_idx, int) and not isinstance(t_idx, bool):
                            shifted_tts.append(t_idx + tts_offset)
                            max_tts_idx = max(max_tts_idx, t_idx)
                    item["tts_indices"] = shifted_tts
                else:
                    raw_tts_idx = item.get("tts_index")
                    if isinstance(raw_tts_idx, int) and not isinstance(raw_tts_idx, bool):
                        item["tts_index"] = raw_tts_idx + tts_offset
                        max_tts_idx = max(max_tts_idx, raw_tts_idx)

                item["block_index"] = artifact["block_index"]
                all_crosswalk.append(item)

            display_offset += max_display_idx + 1 if max_display_idx >= 0 else len(
                block_timeline.words
            )
            tts_offset += max_tts_idx + 1 if max_tts_idx >= 0 else len(block_timeline.words)

            block_duration_ms = max(block_timeline.total_duration_ms, max_word_end)
            if block_duration_ms <= 0:
                block_duration_ms = sum(b.target_duration_ms for b in block_beats)
            artifact["aligned_offset_ms"] = offset_ms
            artifact["aligned_duration_ms"] = block_duration_ms
            offset_ms += block_duration_ms

        if len(block_sources) == 1:
            aggregate_source = block_sources[0]
        elif len(block_sources) > 1:
            aggregate_source = f"{aligner_plugin.manifest.id}:mixed"
        else:
            aggregate_source = aligner_plugin.manifest.id

        return WordTimelineV1(
            source_aligner=aggregate_source,
            total_duration_ms=offset_ms,
            words=all_words,
            token_crosswalk=all_crosswalk,
        )

    @asynccontextmanager
    async def _maybe_heavy_lock(
        self,
        *,
        dry_run: bool,
        operation: str = "render_prepare",
        enforce_t3_circuit_breaker: bool = False,
    ) -> AsyncGenerator[None]:
        if dry_run:
            yield
            return
        try:
            async with self.container.governor.acquire_heavy_lock(
                operation,
                enforce_t3_circuit_breaker=enforce_t3_circuit_breaker,
            ):
                yield
        except InsufficientResourcesError as exc:
            raise PipelineExecutionError(
                str(exc),
                status_code=503,
                code="insufficient_resources",
            ) from exc

    def _resolve_video_gen_manifest_input(
        self, spec: ProjectSpecV1
    ) -> tuple[dict[str, Any] | None, Path | None]:
        """Extract an optional `shot_manifest` / `video_gen_manifest` from `spec.extensions`."""
        raw = spec.extensions.get("shot_manifest")
        if raw is None:
            raw = spec.extensions.get("video_gen_manifest")
        if raw is None:
            return None, None
        def _merge_project_character_sheets(manifest_dict: dict[str, Any]) -> dict[str, Any]:
            if not spec.character_sheets:
                return manifest_dict
            merged = dict(manifest_dict)
            proj_sheets = {
                cid: sheet.model_dump(mode="json")
                for cid, sheet in spec.character_sheets.items()
            }
            raw_m_sheets = merged.get("character_sheets")
            manifest_sheets = dict(raw_m_sheets) if isinstance(raw_m_sheets, Mapping) else {}
            # Manifest-level sheets take precedence over project-level sheets per character id.
            merged["character_sheets"] = {**proj_sheets, **manifest_sheets}
            return merged

        if isinstance(raw, Mapping):
            return _merge_project_character_sheets(dict(raw)), None
        if isinstance(raw, (str, Path)):
            raw_str = str(raw).strip()
            if not raw_str:
                return None, None
            assets_root = self.container.settings.resolved_assets_dir().resolve()
            candidate = Path(raw_str)
            if not candidate.is_absolute():
                candidate = (assets_root / candidate).resolve()
            else:
                candidate = candidate.resolve()
            if not candidate.is_relative_to(assets_root):
                raise PipelineExecutionError(
                    "shot_manifest path escapes assets root directory",
                    status_code=422,
                    code="invalid_shot_manifest",
                )
            if not candidate.is_file():
                raise PipelineExecutionError(
                    f"shot_manifest file not found: {raw_str}",
                    status_code=422,
                    code="invalid_shot_manifest",
                )
            try:
                loaded = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise PipelineExecutionError(
                    f"Failed to parse shot_manifest JSON: {exc}",
                    status_code=422,
                    code="invalid_shot_manifest",
                ) from exc
            if not isinstance(loaded, dict):
                raise PipelineExecutionError(
                    "shot_manifest JSON root must be an object",
                    status_code=422,
                    code="invalid_shot_manifest",
                )
            return _merge_project_character_sheets(loaded), candidate
        raise PipelineExecutionError(
            "spec.extensions shot_manifest/video_gen_manifest must be an object or path string",
            status_code=422,
            code="invalid_shot_manifest",
        )

    async def _preflight_video_gen_manifest(
        self,
        ctx: _RunContext,
        raw_manifest: Mapping[str, Any],
        manifest_path: Path | None,
        *,
        manifest_base_dir: Path | None = None,
        allow_legacy_cas_regeneration: bool = False,
        video_gen_run_qa: bool = True,
    ) -> tuple[dict[str, Any], int, dict[str, Any], dict[Path, tuple[int, int, str]]]:
        """Phase 1 VideoGen validation: validate all beats + check aggregate CreditLedger caps."""
        from persiancraft.providers.render.plate_mux import validate_shot_manifest
        from persiancraft.providers.video_gen.base import BaseVideoGenAdapter
        from persiancraft.providers.video_gen.cas import (
            build_video_cas_input_fingerprint,
            compute_conditioning_digests,
            compute_legacy_video_cas_key_v1,
            compute_legacy_video_cas_key_v2,
            compute_normalized_plate_key,
            compute_video_cas_key,
        )
        from persiancraft.providers.video_gen.config import load_video_providers_catalog
        from persiancraft.providers.video_gen.plate_bridge import (
            _build_shot_request,
            _check_recoverable_staged_clip_status,
            _collect_video_adapters,
            _derive_legacy_shot_workflow_hash_v1,
            _derive_shot_workflow_hash,
            _detect_unverified_legacy_v1,
            _estimate_keyframe_cost_usd,
            _is_legacy_duration_compatible,
            _normalized_receipt_matches_blob,
            _pre_recover_settled_staged_clips,
            _resolve_billed_duration_sec,
            _sha256_file_bytes,
        )
        from persiancraft.providers.video_gen.router_policy import (
            BeatRoutingCandidate,
            route_manifest_beats,
        )

        base_dir = (
            manifest_base_dir
            if manifest_base_dir is not None
            else (manifest_path.resolve().parent if manifest_path is not None else None)
        )
        try:
            manifest = await asyncio.to_thread(
                validate_shot_manifest, raw_manifest, base_dir=base_dir
            )
        except (ValueError, SecurityViolationError) as exc:
            await self._checkpoint_stage(
                ctx,
                "videogen_preflight",
                JobStage.FAILED,
                "videogen_preflight_rejected",
                {"reason": "invalid_shot_manifest", "error": redact_secrets(str(exc))},
            )
            raise PipelineExecutionError(
                f"Invalid VideoGen shot_manifest: {redact_secrets(str(exc))}",
                status_code=422,
                code="invalid_shot_manifest",
            ) from exc

        fps = int(manifest["fps"])
        width, height = int(manifest["resolution"][0]), int(manifest["resolution"][1])
        catalog = (
            self.container.video_providers_catalog
            if self.container.video_providers_catalog is not None
            else await asyncio.to_thread(load_video_providers_catalog, self.container.settings)
        )

        candidates: list[BeatRoutingCandidate] = []
        shot_requests: dict[str, Any] = {}
        shot_cond_digests: dict[str, tuple[str, ...]] = {}
        shot_wf_hashes: dict[str, str] = {}
        shot_by_id: dict[str, dict[str, Any]] = {}
        local_input_stats: dict[Path, tuple[int, int, str]] = {}

        raw_manifest_chars = manifest.get("character_sheets")
        manifest_character_sheets = (
            raw_manifest_chars if isinstance(raw_manifest_chars, Mapping) else None
        )

        for shot in manifest["shots"]:
            sid = str(shot["id"])
            try:
                req = _build_shot_request(
                    shot,
                    width=width,
                    height=height,
                    fps=fps,
                    base_dir=base_dir,
                    character_sheets=manifest_character_sheets,
                )
                cond_digests = await asyncio.to_thread(
                    compute_conditioning_digests,
                    req.conditioning,
                    allow_local_files=True,
                    require_existing_files=True,
                )
                wf_hash = _derive_shot_workflow_hash(shot, req)
            except (ValueError, SecurityViolationError) as exc:
                await self._checkpoint_stage(
                    ctx,
                    "videogen_preflight",
                    JobStage.FAILED,
                    "videogen_preflight_rejected",
                    {
                        "reason": "videogen_preflight_invalid",
                        "beat_id": sid,
                        "error": redact_secrets(str(exc)),
                    },
                )
                raise PipelineExecutionError(
                    f"VideoGen beat '{sid}' preflight failed: {redact_secrets(str(exc))}",
                    status_code=422,
                    code="videogen_preflight_invalid",
                    details={"beat_id": sid},
                ) from exc
            for cond_idx, cond_item in enumerate(req.conditioning):
                raw_ref = cond_item.ref.strip()
                if raw_ref and not raw_ref.lower().startswith(("http://", "https://")):
                    cond_path = Path(raw_ref)
                    digest_entry = cond_digests[cond_idx] if cond_idx < len(cond_digests) else ""
                    cond_sha: str | None = None
                    if ":file:" in digest_entry:
                        candidate_sha = digest_entry.split(":file:", 1)[1].split(":", 1)[0]
                        if len(candidate_sha) == 64:
                            cond_sha = candidate_sha
                    with contextlib.suppress(OSError):
                        st_cond = cond_path.stat()
                        if stat.S_ISREG(st_cond.st_mode):
                            if cond_sha is None:
                                cond_sha = await asyncio.to_thread(_sha256_file_bytes, cond_path)
                            new_id = (st_cond.st_dev, st_cond.st_ino, cond_sha)
                            prev_id = local_input_stats.get(cond_path)
                            if prev_id is not None and prev_id != new_id:
                                raise PipelineExecutionError(
                                    f"VideoGen conditioning file '{cond_path.name}' changed "
                                    "during preflight",
                                    status_code=409,
                                    code="videogen_manifest_dir_changed",
                                    details={"path": str(cond_path)},
                                )
                            local_input_stats[cond_path] = new_id
            shot_requests[sid] = req
            shot_cond_digests[sid] = cond_digests
            shot_wf_hashes[sid] = wf_hash
            shot_by_id[sid] = shot
            candidates.append(
                BeatRoutingCandidate(
                    beat_id=sid,
                    request=req,
                    requested_provider=str(shot.get("provider_id") or "").strip() or None,
                    is_hook=bool(shot.get("is_hook", False)),
                    scene_role=str(shot.get("scene_role") or "body"),
                    conditioning_sha256s=cond_digests,
                    workflow_hash=wf_hash,
                    hero_consistency=bool(shot.get("hero_consistency", False)),
                )
            )

        video_adapters = _collect_video_adapters(self.container)
        has_configured_cloud = any(
            a.is_configured()
            for a in video_adapters.values()
            if a.config.billing_mode == "paid_cloud"
        )
        route_adapters = video_adapters if (not ctx.opts.dry_run or has_configured_cloud) else None
        assets_root = self.container.settings.resolved_assets_dir().resolve()
        candidate_plates_dir = (assets_root / "plates" / ctx.project_id / ctx.job_id).resolve()
        staging_dir: Path | None = (
            candidate_plates_dir / ".videogen_staging"
            if candidate_plates_dir.is_relative_to(assets_root)
            else None
        )
        if not ctx.opts.dry_run and staging_dir is not None and staging_dir.is_dir():
            await _pre_recover_settled_staged_clips(
                candidates,
                staging_dir=staging_dir,
                catalog=catalog,
                container=self.container,
                loop=asyncio.get_running_loop(),
                adapters=route_adapters,
            )
        try:
            decisions = await asyncio.to_thread(
                route_manifest_beats,
                candidates,
                policy=catalog.routing_policy,
                providers=catalog.providers,
                cas=self.container.video_cas,
                adapters=route_adapters,
            )
        except (ValueError, SecurityViolationError) as exc:
            await self._checkpoint_stage(
                ctx,
                "videogen_preflight",
                JobStage.FAILED,
                "videogen_preflight_rejected",
                {"reason": "videogen_preflight_invalid", "error": redact_secrets(str(exc))},
            )
            raise PipelineExecutionError(
                f"VideoGen routing preflight failed: {redact_secrets(str(exc))}",
                status_code=422,
                code="videogen_preflight_invalid",
            ) from exc

        total_video_credits = 0
        uncached_paid_beats = 0
        seen_uncached_keys: set[tuple[str, str]] = set()
        planned_shots: list[dict[str, Any]] = []
        raw_prof_vg = str(self.container.settings.runtime_profile or "6gb_studio")
        pb_profile_vg = "4gb_safe" if raw_prof_vg == "4gb_safe" else "6gb_studio"
        norm_profile_vg = f"bt709_tv:{pb_profile_vg}"
        needs_ffmpeg_normalization = False

        def _shot_hits_normalized_cas_sync(
            *,
            shot_cas_key: str,
            raw_source_path: Path | None,
            raw_source_from_cas: bool,
            shot_n_frames: int,
        ) -> bool:
            if raw_source_path is None or not raw_source_path.is_file():
                return False
            raw_blob_sha: str | None = None
            if raw_source_from_cas:
                raw_meta = self.container.video_cas.read_metadata(shot_cas_key)
                if isinstance(raw_meta, Mapping):
                    meta_fname = str(raw_meta.get("filename") or "").strip()
                    meta_sha = raw_meta.get("sha256")
                    if (
                        (not meta_fname or meta_fname == raw_source_path.name)
                        and isinstance(meta_sha, str)
                        and len(meta_sha.strip()) == 64
                        and all(c in "0123456789abcdef" for c in meta_sha.strip().lower())
                    ):
                        raw_blob_sha = meta_sha.strip().lower()
            if raw_blob_sha is None:
                try:
                    raw_blob_sha = _sha256_file_bytes(raw_source_path)
                except OSError:
                    return False
            norm_raw_key = hashlib.sha256(f"{shot_cas_key}:{raw_blob_sha}".encode()).hexdigest()
            norm_key = compute_normalized_plate_key(
                norm_raw_key,
                width=width,
                height=height,
                fps=fps,
                frame_count=shot_n_frames,
                profile=norm_profile_vg,
            )
            cached_norm = self.container.video_cas.lookup_normalized_plate(norm_key)
            if cached_norm is None or not cached_norm[0].is_file():
                return False
            if not video_gen_run_qa:
                return True
            return _normalized_receipt_matches_blob(cached_norm[0], cached_norm[1])

        for dec in decisions:
            shot = shot_by_id[dec.beat_id]
            req = shot_requests[dec.beat_id]
            cond_digests = shot_cond_digests[dec.beat_id]
            wf_hash = shot_wf_hashes[dec.beat_id]
            try:
                adapter = self.container.registry.get(dec.assigned_provider)
            except PluginNotFoundError as exc:
                await self._checkpoint_stage(
                    ctx,
                    "videogen_preflight",
                    JobStage.FAILED,
                    "videogen_preflight_rejected",
                    {
                        "reason": "videogen_provider_unavailable",
                        "beat_id": dec.beat_id,
                        "provider_id": dec.assigned_provider,
                    },
                )
                raise PipelineExecutionError(
                    f"VideoGen provider '{dec.assigned_provider}' for beat '{dec.beat_id}' "
                    "is not registered",
                    status_code=422,
                    code="videogen_provider_unavailable",
                    details={"beat_id": dec.beat_id, "provider_id": dec.assigned_provider},
                ) from exc
            if not isinstance(adapter, BaseVideoGenAdapter):
                raise PipelineExecutionError(
                    f"Assigned provider '{dec.assigned_provider}' is not a video_gen adapter",
                    status_code=422,
                    code="videogen_provider_unavailable",
                    details={"beat_id": dec.beat_id, "provider_id": dec.assigned_provider},
                )

            if dec.reason == "explicit_duration_invalid":
                raise PipelineExecutionError(
                    f"VideoGen beat '{dec.beat_id}' duration {req.duration_sec:g}s is not "
                    f"supported by provider '{adapter.config.id}' model '{dec.model_id}'",
                    status_code=422,
                    code="videogen_preflight_invalid",
                    details={"beat_id": dec.beat_id, "provider_id": adapter.config.id},
                )

            resolved_model_id = (
                dec.model_id
                if dec.model_id and dec.model_id != "default"
                else adapter._resolve_model_id(req)
            )
            eff_mode = dec.effective_mode or req.mode
            cas_req = req if eff_mode == req.mode else req.model_copy(update={"mode": eff_mode})
            billed_dur = (
                dec.billed_duration_sec
                if (
                    dec.model_id
                    and resolved_model_id == dec.model_id
                    and dec.billed_duration_sec is not None
                )
                else _resolve_billed_duration_sec(adapter.config, resolved_model_id, cas_req)
            )
            computed_key, eff_seed = compute_video_cas_key(
                provider=adapter.config.id,
                model_id=resolved_model_id,
                req=cas_req,
                conditioning_sha256s=cond_digests,
                workflow_hash=wf_hash,
                billed_duration_sec=billed_dur,
                keyframe_provider=dec.keyframe_provider_id,
                keyframe_model=dec.keyframe_model_id,
            )
            effective_cas_key = (
                dec.cas_key
                if (dec.model_id and resolved_model_id == dec.model_id and len(dec.cas_key) == 64)
                else computed_key
            )
            has_kf_recipe = bool(dec.keyframe_provider_id or dec.keyframe_model_id)
            dur_compat = _is_legacy_duration_compatible(cas_req.duration_sec, billed_dur)
            legacy_v2_key: str | None = None
            legacy_v2_seed: int | None = None
            legacy_v1_key: str | None = None
            legacy_v1_candidate_key: str | None = None
            if not has_kf_recipe:
                legacy_wf = _derive_legacy_shot_workflow_hash_v1(cas_req, v2_workflow_hash=wf_hash)
                legacy_v1_candidate_key, _ = compute_legacy_video_cas_key_v1(
                    provider=adapter.config.id,
                    model_id=resolved_model_id,
                    req=cas_req,
                    conditioning_sha256s=cond_digests,
                    workflow_hash=legacy_wf,
                )
                if dur_compat:
                    legacy_v2_key, legacy_v2_seed = compute_legacy_video_cas_key_v2(
                        provider=adapter.config.id,
                        model_id=resolved_model_id,
                        req=cas_req,
                        conditioning_sha256s=cond_digests,
                        workflow_hash=wf_hash,
                    )
                    legacy_v1_key = legacy_v1_candidate_key
            v2_inputs = build_video_cas_input_fingerprint(cas_req)
            cached_path, cas_lookup_status = await asyncio.to_thread(
                self.container.video_cas.lookup_or_migrate_v1,
                effective_cas_key,
                legacy_v1_key=legacy_v1_key,
                legacy_v2_key=legacy_v2_key,
                expected_v2_inputs=v2_inputs,
                expected_billed_duration_sec=billed_dur,
                legacy_v2_duration_sec=cas_req.duration_sec,
                expected_seed=eff_seed,
                legacy_v2_seed=legacy_v2_seed,
            )
            staged_status = "miss"
            if (
                cached_path is None
                and adapter.config.billing_mode == "paid_cloud"
                and staging_dir is not None
                and staging_dir.is_dir()
            ):
                staged_status = await asyncio.to_thread(
                    _check_recoverable_staged_clip_status,
                    staging_dir=staging_dir,
                    cas_key=effective_cas_key,
                    container=self.container,
                    legacy_v2_key=legacy_v2_key,
                    legacy_v1_key=legacy_v1_key,
                    expected_v2_inputs=v2_inputs,
                    expected_billed_duration_sec=billed_dur,
                    legacy_v2_duration_sec=cas_req.duration_sec,
                    expected_seed=eff_seed,
                    legacy_v2_seed=legacy_v2_seed,
                )
            has_reusable_clip = (cached_path is not None) or (
                staged_status
                in {
                    "recoverable_v2",
                    "recoverable_legacy_v2",
                    "recoverable_legacy_v2_in_place",
                    "recoverable_v1",
                }
            )
            resolved_cas_key = (
                legacy_v2_key
                if (
                    (
                        cas_lookup_status == "legacy_v2_hit"
                        or staged_status == "recoverable_legacy_v2_in_place"
                    )
                    and legacy_v2_key is not None
                )
                else effective_cas_key
            )
            if (
                not has_reusable_clip
                and adapter.config.billing_mode == "paid_cloud"
                and cas_lookup_status != "legacy_v1_unverified"
                and staged_status != "legacy_v1_staged_unverified"
                and legacy_v1_candidate_key is not None
            ):
                unverified_v1_status = await asyncio.to_thread(
                    _detect_unverified_legacy_v1,
                    container=self.container,
                    legacy_v1_key=legacy_v1_candidate_key,
                    cas_key=effective_cas_key,
                    expected_v2_inputs=v2_inputs,
                    staging_dir=staging_dir,
                )
                if unverified_v1_status == "legacy_v1_unverified":
                    cas_lookup_status = "legacy_v1_unverified"
                    legacy_v1_key = legacy_v1_candidate_key
                elif unverified_v1_status == "legacy_v1_staged_unverified":
                    staged_status = "legacy_v1_staged_unverified"
                    legacy_v1_key = legacy_v1_candidate_key
            legacy_unverified = (
                not has_reusable_clip
                and (
                    cas_lookup_status == "legacy_v1_unverified"
                    or staged_status == "legacy_v1_staged_unverified"
                )
                and adapter.config.billing_mode == "paid_cloud"
                and not allow_legacy_cas_regeneration
            )
            if legacy_unverified and not ctx.opts.dry_run:
                source_label = (
                    "staged clip"
                    if staged_status == "legacy_v1_staged_unverified"
                    else "Video CAS entry"
                )
                await self._checkpoint_stage(
                    ctx,
                    "videogen_preflight",
                    JobStage.FAILED,
                    "videogen_preflight_rejected",
                    {
                        "reason": "legacy_video_cas_unverified",
                        "beat_id": dec.beat_id,
                        "provider_id": adapter.config.id,
                        "legacy_cas_key": legacy_v1_key,
                    },
                )
                raise PipelineExecutionError(
                    f"Unverified pre-v2 {source_label} '{legacy_v1_key}' exists for beat "
                    f"'{dec.beat_id}'; migrate verified metadata or explicitly enable "
                    "allow_legacy_cas_regeneration before incurring paid generation",
                    status_code=409,
                    code="legacy_video_cas_unverified",
                    details={
                        "beat_id": dec.beat_id,
                        "provider_id": adapter.config.id,
                        "legacy_cas_key": legacy_v1_key,
                    },
                )

            validated_local_path: Path | None = None
            raw_local = shot.get("source_video") or req.provider_params.get("plate_path")
            if isinstance(raw_local, str) and raw_local.strip():
                candidate_local = Path(raw_local.strip())
                if not candidate_local.is_absolute() and base_dir is not None:
                    candidate_local = base_dir / candidate_local
                try:
                    st_local = candidate_local.stat()
                except OSError:
                    st_local = None
                if (
                    st_local is not None
                    and stat.S_ISREG(st_local.st_mode)
                    and st_local.st_size > 0
                ):
                    validated_local_path = candidate_local
                    if adapter.config.billing_mode == "free_local" and not has_reusable_clip:
                        local_sha = await asyncio.to_thread(_sha256_file_bytes, candidate_local)
                        local_input_stats[candidate_local] = (
                            st_local.st_dev,
                            st_local.st_ino,
                            local_sha,
                        )

            if (
                adapter.config.billing_mode == "free_local"
                and not has_reusable_clip
                and validated_local_path is None
                and not ctx.opts.dry_run
            ):
                await self._checkpoint_stage(
                    ctx,
                    "videogen_preflight",
                    JobStage.FAILED,
                    "videogen_preflight_rejected",
                    {
                        "reason": "videogen_local_source_missing",
                        "beat_id": dec.beat_id,
                        "provider_id": adapter.config.id,
                    },
                )
                raise PipelineExecutionError(
                    f"VideoGen beat '{dec.beat_id}' routed to free_local provider "
                    f"'{adapter.config.id}' requires an existing non-empty local source_video "
                    "or plate_path before TTS",
                    status_code=422,
                    code="videogen_local_source_missing",
                    details={"beat_id": dec.beat_id, "provider_id": adapter.config.id},
                )

            if not ctx.opts.dry_run and not needs_ffmpeg_normalization:
                shot_n_frames = max(1, round(float(shot["duration_s"]) * fps))
                if cached_path is not None:
                    shot_norm_hit = await asyncio.to_thread(
                        _shot_hits_normalized_cas_sync,
                        shot_cas_key=resolved_cas_key,
                        raw_source_path=cached_path,
                        raw_source_from_cas=True,
                        shot_n_frames=shot_n_frames,
                    )
                elif (
                    adapter.config.billing_mode == "free_local"
                    and validated_local_path is not None
                ):
                    shot_norm_hit = await asyncio.to_thread(
                        _shot_hits_normalized_cas_sync,
                        shot_cas_key=resolved_cas_key,
                        raw_source_path=validated_local_path,
                        raw_source_from_cas=False,
                        shot_n_frames=shot_n_frames,
                    )
                else:
                    shot_norm_hit = False
                if not shot_norm_hit:
                    needs_ffmpeg_normalization = True

            if (
                has_reusable_clip
                or adapter.config.billing_mode == "free_local"
                or dec.deduplicated_of_beat_id is not None
            ):
                planned_shots.append(
                    {
                        "shot_id": dec.beat_id,
                        "provider_id": adapter.config.id,
                        "model_id": resolved_model_id,
                        "cas_key": resolved_cas_key,
                        "cas_hit": has_reusable_clip,
                        "estimated_credits": 0,
                        "routing_reason": dec.reason,
                    }
                )
                continue

            if not ctx.opts.dry_run and not adapter.is_configured():
                await self._checkpoint_stage(
                    ctx,
                    "videogen_preflight",
                    JobStage.FAILED,
                    "videogen_preflight_rejected",
                    {
                        "reason": "videogen_provider_unconfigured",
                        "beat_id": dec.beat_id,
                        "provider_id": adapter.config.id,
                    },
                )
                raise PipelineExecutionError(
                    f"VideoGen provider '{adapter.config.id}' for beat '{dec.beat_id}' "
                    "is not configured (missing API key or endpoint base_url)",
                    status_code=422,
                    code="videogen_provider_unconfigured",
                    details={"beat_id": dec.beat_id, "provider_id": adapter.config.id},
                )

            submit_req = cas_req.model_copy(
                update={"model_id": resolved_model_id, "seed": eff_seed}
            )
            kf_provider_id = dec.keyframe_provider_id
            kf_model_id = dec.keyframe_model_id
            has_existing_image = bool(str(shot.get("image_path") or "").strip()) or any(
                c.role in {"first_frame", "reference_image"} for c in submit_req.conditioning
            )
            use_kf_arbitrage = bool(kf_provider_id) and not has_existing_image

            try:
                kf_est_usd = Decimal("0")
                if use_kf_arbitrage:
                    raw_kf = self.container.registry.get(str(kf_provider_id))
                    if not isinstance(raw_kf, BaseVideoGenAdapter) or not callable(
                        getattr(raw_kf, "generate_keyframe", None)
                    ):
                        raise ValueError(
                            f"Keyframe provider '{kf_provider_id}' does not support "
                            "generate_keyframe()"
                        )
                    if not ctx.opts.dry_run and not raw_kf.is_configured():
                        await self._checkpoint_stage(
                            ctx,
                            "videogen_preflight",
                            JobStage.FAILED,
                            "videogen_preflight_rejected",
                            {
                                "reason": "videogen_provider_unconfigured",
                                "beat_id": dec.beat_id,
                                "provider_id": raw_kf.config.id,
                            },
                        )
                        raise PipelineExecutionError(
                            f"VideoGen keyframe provider '{raw_kf.config.id}' for beat "
                            f"'{dec.beat_id}' is not configured (missing API key or base_url)",
                            status_code=422,
                            code="videogen_provider_unconfigured",
                            details={"beat_id": dec.beat_id, "provider_id": raw_kf.config.id},
                        )
                    kf_est_usd = _estimate_keyframe_cost_usd(
                        raw_kf, str(kf_model_id) if kf_model_id else None, dec
                    )
                    val_req = submit_req.model_copy(update={"mode": "i2v"})
                else:
                    val_req = submit_req
                _call_with_supported_kwargs(
                    adapter.validate_request,
                    val_req,
                    require_workflow=True,
                    has_pending_keyframe=use_kf_arbitrage,
                )
                est = await _call_with_supported_kwargs(
                    adapter.estimate_l2,
                    val_req,
                    live_estimate=False,
                    has_pending_keyframe=use_kf_arbitrage,
                )
            except PipelineExecutionError:
                raise
            except (ValueError, SecurityViolationError, PluginNotFoundError, RuntimeError) as exc:
                await self._checkpoint_stage(
                    ctx,
                    "videogen_preflight",
                    JobStage.FAILED,
                    "videogen_preflight_rejected",
                    {
                        "reason": "videogen_preflight_invalid",
                        "beat_id": dec.beat_id,
                        "provider_id": adapter.config.id,
                        "error": redact_secrets(str(exc)),
                    },
                )
                raise PipelineExecutionError(
                    f"VideoGen beat '{dec.beat_id}' validation failed: "
                    f"{redact_secrets(str(exc))}",
                    status_code=422,
                    code="videogen_preflight_invalid",
                    details={"beat_id": dec.beat_id, "provider_id": adapter.config.id},
                ) from exc

            combined_usd = (est.estimated_usd + kf_est_usd).quantize(Decimal("0.000001"))
            beat_credits = (
                max(1, usd_to_canonical_credits(combined_usd))
                if kf_est_usd > Decimal("0")
                else max(1, est.estimated_credits)
            )
            dedup_key = (adapter.config.id, effective_cas_key)
            if dedup_key not in seen_uncached_keys:
                seen_uncached_keys.add(dedup_key)
                total_video_credits += beat_credits
                uncached_paid_beats += 1
                counted_credits = beat_credits
            else:
                counted_credits = 0
            planned_shots.append(
                {
                    "shot_id": dec.beat_id,
                    "provider_id": adapter.config.id,
                    "model_id": resolved_model_id,
                    "cas_key": effective_cas_key,
                    "cas_hit": False,
                    "estimated_credits": counted_credits,
                    "routing_reason": dec.reason,
                }
            )

        if not ctx.opts.dry_run and needs_ffmpeg_normalization:
            missing_bins: list[str] = []
            if not shutil.which("ffmpeg"):
                missing_bins.append("ffmpeg")
            if video_gen_run_qa and not shutil.which("ffprobe"):
                missing_bins.append("ffprobe")
            if missing_bins:
                await self._checkpoint_stage(
                    ctx,
                    "videogen_preflight",
                    JobStage.FAILED,
                    "videogen_preflight_rejected",
                    {
                        "reason": "render_prerequisites_missing",
                        "missing_binaries": missing_bins,
                        "video_gen_manifest": True,
                    },
                )
                raise PipelineExecutionError(
                    "VideoGen plate normalization prerequisites are missing before TTS "
                    f"({', '.join(missing_bins)} unavailable in PATH)",
                    status_code=503,
                    code="render_prerequisites_missing",
                    details={
                        "missing_binaries": missing_bins,
                        "video_gen_manifest": True,
                    },
                )

        if not ctx.opts.dry_run and (uncached_paid_beats > 0 or total_video_credits > 0):

            def _read_video_ledger() -> tuple[int, int, bool]:
                return (
                    self.container.ledger.project_spent_or_reserved(
                        ctx.project_id, spend_category="video_gen"
                    ),
                    self.container.ledger.daily_spent_or_reserved(spend_category="video_gen"),
                    self.container.ledger.is_kill_switch_active(),
                )

            proj_vid_used, daily_vid_used, vid_kill_switch = await asyncio.to_thread(
                _read_video_ledger
            )
            if vid_kill_switch:
                exc_ks = KillSwitchActiveError(
                    "Synthesis kill-switch is active; refusing paid cloud video generation"
                )
                await self._checkpoint_stage(
                    ctx,
                    "videogen_preflight",
                    JobStage.FAILED,
                    "credit_governor_rejected",
                    {"reason": "kill_switch_active", "video_credits": total_video_credits},
                    error_type=type(exc_ks).__name__,
                    error=str(exc_ks),
                )
                raise exc_ks

            cfg = self.container.settings
            vid_reasons: list[str] = []
            if not cfg.video_budget_enabled:
                vid_reasons.append(
                    "Paid cloud video budget is disabled (video_budget_enabled=False)"
                )
            if proj_vid_used + total_video_credits > cfg.video_max_credits_per_job:
                vid_reasons.append(
                    f"Video job credits ({proj_vid_used} + {total_video_credits}) exceed "
                    f"video_max_credits_per_job ({cfg.video_max_credits_per_job})"
                )
            if daily_vid_used + total_video_credits > cfg.video_daily_credit_cap:
                vid_reasons.append(
                    f"Rolling 24h video credits ({daily_vid_used} + {total_video_credits}) exceed "
                    f"video_daily_credit_cap ({cfg.video_daily_credit_cap})"
                )
            if vid_reasons:
                msg = f"VideoGen preflight rejected: {'; '.join(vid_reasons)}"
                await self._checkpoint_stage(
                    ctx,
                    "videogen_preflight",
                    JobStage.FAILED,
                    "preflight_rejected",
                    {
                        "reason": "preflight_rejected",
                        "reasons": vid_reasons,
                        "video_credits": total_video_credits,
                    },
                )
                raise PipelineExecutionError(
                    msg,
                    status_code=409,
                    code="preflight_rejected",
                    details={"reasons": vid_reasons, "video_credits": total_video_credits},
                )

        plan_summary: dict[str, Any] = {
            "dry_run": ctx.opts.dry_run,
            "subject_id": str(manifest["subject_id"]),
            "video_credits_estimated": total_video_credits,
            "uncached_paid_beats": uncached_paid_beats,
            "shots": planned_shots,
        }
        return manifest, total_video_credits, plan_summary, local_input_stats

    async def _invoke_synthesizer(
        self,
        block: AudioBlockSpec,
        spec: ProjectSpecV1,
        voice_provider: Any,
        synthesizer: Callable[..., Any] | None,
        *,
        previous_request_ids: list[str] | None = None,
        cancel_event: threading.Event | None = None,
        on_dispatch: Callable[[], None] | None = None,
        try_begin_dispatch: Callable[[], bool] | None = None,
    ) -> Any:
        async def _call_guarded(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
            target_fn: Any = fn
            while isinstance(target_fn, functools.partial):
                target_fn = target_fn.func
            is_async_fn = inspect.iscoroutinefunction(target_fn) or (
                callable(target_fn)
                and not inspect.isclass(target_fn)
                and inspect.iscoroutinefunction(target_fn.__call__)
            )
            if is_async_fn:
                accepts_dispatch_cb = False
                if try_begin_dispatch is not None:
                    with contextlib.suppress(TypeError, ValueError):
                        accepts_dispatch_cb = (
                            "try_begin_dispatch" in inspect.signature(fn).parameters
                        )
                if accepts_dispatch_cb and try_begin_dispatch is not None:
                    if cancel_event is not None and cancel_event.is_set():
                        raise _PreDispatchCancelError(
                            "TTS block cancelled before async dispatch"
                        )
                    return await _call_with_supported_kwargs(
                        fn, *args, try_begin_dispatch=try_begin_dispatch, **kwargs
                    )
                if try_begin_dispatch is not None:
                    if not try_begin_dispatch():
                        raise _PreDispatchCancelError(
                            "TTS block cancelled before async dispatch"
                        )
                else:
                    if cancel_event is not None and cancel_event.is_set():
                        raise _PreDispatchCancelError(
                            "TTS block cancelled before async dispatch"
                        )
                    if on_dispatch is not None:
                        on_dispatch()
                return await _call_with_supported_kwargs(fn, *args, **kwargs)

            def _run_sync() -> Any:
                if try_begin_dispatch is not None:
                    if not try_begin_dispatch():
                        raise _PreDispatchCancelError(
                            "TTS block cancelled before thread dispatch"
                        )
                else:
                    if cancel_event is not None and cancel_event.is_set():
                        raise _PreDispatchCancelError(
                            "TTS block cancelled before thread dispatch"
                        )
                    if on_dispatch is not None:
                        on_dispatch()
                return _call_with_supported_kwargs(fn, *args, **kwargs)

            res = await asyncio.to_thread(_run_sync)
            return await res if inspect.isawaitable(res) else res

        if synthesizer is not None:
            return await _call_guarded(
                synthesizer, block, previous_request_ids=previous_request_ids
            )
        synth_fn = getattr(voice_provider, "synthesize", None)
        can_live_fn = getattr(voice_provider, "can_synthesize_live", None)
        live_ready = callable(synth_fn) and (
            bool(can_live_fn()) if callable(can_live_fn) else True
        )
        if live_ready and callable(synth_fn):
            set_http_client = getattr(voice_provider, "set_http_client", None)
            if callable(set_http_client) and getattr(voice_provider, "_http_client", None) is None:
                shared_client = self.container.http_client
                if getattr(voice_provider, "_http_client", None) is None:
                    set_http_client(shared_client)
            raw_ext_effects = spec.extensions.get("effects_spec")
            effects_spec_arg = dict(raw_ext_effects) if isinstance(raw_ext_effects, dict) else None
            prefer_mp3_stereo_arg = bool(spec.extensions.get("prefer_mp3_stereo"))
            raw_ext_format = spec.extensions.get("output_format")
            explicit_output_format_arg = (
                str(raw_ext_format).strip() or None if raw_ext_format is not None else None
            )
            synth_kwargs: dict[str, Any] = {
                "audio_config": spec.audio_config,
                "lang": spec.project_meta.lang,
                "api_key": self.container.settings.get_elevenlabs_api_key(),
                "previous_request_ids": previous_request_ids,
                "effects_spec": effects_spec_arg,
                "prefer_mp3_stereo": prefer_mp3_stereo_arg,
            }
            if explicit_output_format_arg is not None:
                synth_kwargs["output_format"] = explicit_output_format_arg
            return await _call_guarded(synth_fn, block, **synth_kwargs)
        raise PipelineExecutionError(
            f"Active voice plugin '{voice_provider.manifest.id}' does not expose live synthesis "
            "and no synthesizer callable was provided",
            status_code=400,
            code="voice_synthesis_unavailable",
        )

    @staticmethod
    def _recovery_step_key(cache_key: str) -> str:
        return f"audio_recovery_{cache_key}"

    @staticmethod
    def _normalize_recovery_attempt(raw: dict[str, Any]) -> dict[str, Any] | None:
        if not isinstance(raw, dict):
            return None
        hist_id = str(raw.get("history_item_id") or "").strip()
        req_id = str(raw.get("request_id") or "").strip()
        res_id = str(
            raw.get("recovery_reservation_id") or raw.get("reservation_id") or ""
        ).strip()
        if not hist_id and not req_id and not res_id:
            return None
        raw_reported = raw.get("reported_credits")
        reported_credits = (
            int(raw_reported)
            if isinstance(raw_reported, int)
            and not isinstance(raw_reported, bool)
            and raw_reported >= 0
            else None
        )
        raw_align = raw.get("alignment")
        return {
            "reservation_id": res_id,
            "reported_credits": reported_credits,
            "history_item_id": hist_id,
            "request_id": req_id,
            "output_format": str(raw.get("output_format") or "").strip(),
            "ext": str(raw.get("ext") or "").strip(),
            "alignment": dict(raw_align) if isinstance(raw_align, dict) else {},
            "voice_id": str(raw.get("voice_id") or "").strip(),
            "provider": str(raw.get("provider") or "").strip(),
            "settled": bool(raw.get("settled", False)),
        }

    @staticmethod
    def _merge_recovery_attempt(
        existing: dict[str, Any],
        incoming: dict[str, Any],
    ) -> dict[str, Any]:
        merged = dict(existing)
        if incoming.get("history_item_id"):
            merged["history_item_id"] = incoming["history_item_id"]
        if incoming.get("request_id"):
            merged["request_id"] = incoming["request_id"]
        if incoming.get("reservation_id"):
            merged["reservation_id"] = incoming["reservation_id"]
        if incoming.get("reported_credits") is not None:
            merged["reported_credits"] = incoming["reported_credits"]
        if incoming.get("output_format"):
            merged["output_format"] = incoming["output_format"]
        if incoming.get("ext"):
            merged["ext"] = incoming["ext"]
        if incoming.get("alignment"):
            merged["alignment"] = dict(incoming["alignment"])
        if incoming.get("voice_id"):
            merged["voice_id"] = incoming["voice_id"]
        if incoming.get("provider"):
            merged["provider"] = incoming["provider"]
        merged["settled"] = bool(existing.get("settled")) or bool(incoming.get("settled"))
        return merged

    @classmethod
    def _upsert_attempt_list(
        cls,
        attempts: list[dict[str, Any]],
        incoming: dict[str, Any],
    ) -> list[dict[str, Any]]:
        result = [dict(a) for a in attempts]
        in_res = str(incoming.get("reservation_id") or "").strip()
        in_hist = str(incoming.get("history_item_id") or "").strip()
        in_req = str(incoming.get("request_id") or "").strip()
        for idx, existing in enumerate(result):
            ex_res = str(existing.get("reservation_id") or "").strip()
            ex_hist = str(existing.get("history_item_id") or "").strip()
            ex_req = str(existing.get("request_id") or "").strip()
            same_res = bool(in_res and ex_res and in_res == ex_res)
            same_id_without_res_conflict = (
                not (in_res and ex_res and in_res != ex_res)
                and (
                    (bool(in_hist) and in_hist == ex_hist)
                    or (bool(in_req) and in_req == ex_req)
                )
            )
            if same_res or same_id_without_res_conflict:
                result[idx] = cls._merge_recovery_attempt(existing, incoming)
                return result
        result.append(dict(incoming))
        return result

    @staticmethod
    def _select_best_recovery_attempt(attempts: list[dict[str, Any]]) -> dict[str, Any] | None:
        for att in reversed(attempts):
            if att.get("history_item_id"):
                return dict(att)
        for att in reversed(attempts):
            if att.get("request_id"):
                return dict(att)
        return None

    def _load_recovery_state(self, cache_key: str) -> dict[str, Any]:
        """Load normalized multi-attempt recovery state from audio_recovery + legacy steps."""
        empty_state: dict[str, Any] = {
            "exists": False,
            "stage": "",
            "cache_key": cache_key,
            "audio_path": "",
            "attempts": [],
        }
        if not cache_key:
            return empty_state
        rec_step_key = self._recovery_step_key(cache_key)
        with self.container.db.read_connection() as conn:
            rec_row = conn.execute(
                "SELECT stage, payload_json FROM job_steps WHERE job_id = ? AND step_key = ?",
                (_AUDIO_RECOVERY_JOB_ID, rec_step_key),
            ).fetchone()
            legacy_rows = conn.execute(
                "SELECT step_key, stage, payload_json FROM job_steps "
                "WHERE step_key LIKE 'audio_block_%' "
                "  AND stage != ? "
                "  AND payload_json IS NOT NULL "
                "  AND payload_json LIKE ? "
                "ORDER BY updated_at ASC LIMIT 20",
                (JobStage.CAS_COMMITTED.value, f"%{cache_key}%"),
            ).fetchall()

        attempts: list[dict[str, Any]] = []
        audio_path = ""
        stage = ""
        exists = False
        if rec_row is not None:
            exists = True
            stage = str(rec_row["stage"] or "")
            try:
                rec_payload = json.loads(rec_row["payload_json"] or "{}")
            except (TypeError, ValueError):
                rec_payload = {}
            if isinstance(rec_payload, dict) and rec_payload.get("cache_key") == cache_key:
                audio_path = str(rec_payload.get("audio_path") or "").strip()
                raw_attempts = rec_payload.get("attempts")
                if isinstance(raw_attempts, list):
                    for item in raw_attempts:
                        norm = self._normalize_recovery_attempt(item)
                        if norm is not None:
                            attempts = self._upsert_attempt_list(attempts, norm)
                else:
                    norm = self._normalize_recovery_attempt(rec_payload)
                    if norm is not None:
                        if stage == JobStage.CAS_COMMITTED.value and not norm.get("reservation_id"):
                            norm["settled"] = True
                        attempts = self._upsert_attempt_list(attempts, norm)

        if stage != JobStage.CAS_COMMITTED.value:
            for row in legacy_rows:
                try:
                    payload = json.loads(row["payload_json"])
                except (TypeError, ValueError):
                    continue
                if not isinstance(payload, dict) or payload.get("cache_key") != cache_key:
                    continue
                if not (payload.get("history_item_id") or payload.get("request_id")):
                    continue
                norm = self._normalize_recovery_attempt(payload)
                if norm is not None:
                    attempts = self._upsert_attempt_list(attempts, norm)

        return {
            "exists": exists,
            "stage": stage,
            "cache_key": cache_key,
            "audio_path": audio_path,
            "attempts": attempts,
        }

    def _write_recovery_state(self, cache_key: str, state: dict[str, Any]) -> None:
        if not cache_key:
            return
        attempts = list(state.get("attempts") or [])
        audio_path = str(state.get("audio_path") or "").strip()
        has_unsettled = any(
            not att.get("settled") and bool(att.get("reservation_id")) for att in attempts
        )
        target_stage = (
            JobStage.CAS_COMMITTED
            if (audio_path and not has_unsettled)
            else JobStage.CALLING_CLOUD
        )
        best = self._select_best_recovery_attempt(attempts)
        payload: dict[str, Any] = {
            "cache_key": cache_key,
            "attempts": attempts,
        }
        if audio_path:
            payload["audio_path"] = audio_path
        if best is not None:
            payload["history_item_id"] = best["history_item_id"]
            payload["request_id"] = best["request_id"]
            payload["reservation_id"] = best["reservation_id"]
            payload["recovery_reservation_id"] = best["reservation_id"]
            payload["reported_credits"] = best["reported_credits"]
            payload["output_format"] = best["output_format"]
            payload["ext"] = best["ext"]
            payload["alignment"] = best["alignment"]
        self._persist_step(
            _AUDIO_RECOVERY_JOB_ID,
            self._recovery_step_key(cache_key),
            target_stage,
            payload,
        )

    def _persist_recovery_record(
        self,
        cache_key: str,
        payload: dict[str, Any],
        *,
        audio_path: str | None = None,
    ) -> None:
        """Append/merge an independent paid attempt into the recovery record without clobbering."""
        if not cache_key:
            return
        norm = self._normalize_recovery_attempt(payload)
        if norm is None:
            return
        state = self._load_recovery_state(cache_key)
        state["attempts"] = self._upsert_attempt_list(state["attempts"], norm)
        if audio_path:
            state["audio_path"] = str(audio_path)
        self._write_recovery_state(cache_key, state)

    def _find_recoverable_history_step(self, cache_key: str) -> dict[str, Any] | None:
        """Find the best recoverable attempt (preferring history_item_id) for `cache_key`."""
        if not cache_key:
            return None
        state = self._load_recovery_state(cache_key)
        attempts = list(state.get("attempts") or [])
        has_unsettled = any(
            not att.get("settled") and bool(att.get("reservation_id")) for att in attempts
        )
        if state["stage"] == JobStage.CAS_COMMITTED.value and not has_unsettled:
            return None
        best = self._select_best_recovery_attempt(attempts)
        if best is None:
            return None
        best["all_attempts"] = attempts
        return best

    def _settle_pending_recovery_attempts(
        self,
        cache_key: str,
        *,
        audio_path: str | None = None,
        skip_reservation_ids: set[str] | None = None,
    ) -> tuple[dict[str, int], list[tuple[str, Exception]]]:
        """Settle all unsettled paid attempts for `cache_key`; retain any failed attempts."""
        if not cache_key:
            return {}, []
        state = self._load_recovery_state(cache_key)
        attempts = list(state.get("attempts") or [])
        unsettled_indices = [
            idx
            for idx, att in enumerate(attempts)
            if not att.get("settled") and bool(att.get("reservation_id"))
        ]
        if not unsettled_indices:
            if state["exists"] and state["stage"] != JobStage.CAS_COMMITTED.value and audio_path:
                state["audio_path"] = str(audio_path)
                self._write_recovery_state(cache_key, state)
            return {}, []

        if audio_path:
            state["audio_path"] = str(audio_path)
        skip_ids = {str(rid).strip() for rid in (skip_reservation_ids or set()) if str(rid).strip()}
        settled_map: dict[str, int] = {}
        failures: list[tuple[str, Exception]] = []

        for idx in unsettled_indices:
            att = dict(attempts[idx])
            res_id = str(att["reservation_id"]).strip()
            if res_id in skip_ids:
                att["settled"] = True
                attempts[idx] = att
                continue
            try:
                settled_credits = self._settle_recovered_reservation(
                    res_id,
                    att.get("reported_credits"),
                )
            except CreditGovernorError as exc:
                failures.append((res_id, exc))
                continue
            att["settled"] = True
            attempts[idx] = att
            if settled_credits is not None:
                settled_map[res_id] = settled_credits

        state["attempts"] = attempts
        self._write_recovery_state(cache_key, state)
        return settled_map, failures

    def _settle_recovered_reservation(
        self,
        reservation_id: str,
        reported_credits: int | None,
    ) -> int | None:
        """Idempotently settle a paid reservation after history recovery or CAS commit."""
        cleaned_id = str(reservation_id or "").strip()
        if not cleaned_id:
            return None
        with self.container.db.read_connection() as conn:
            row = conn.execute(
                "SELECT status, est_credits, actual_credits FROM credit_ledger "
                "WHERE reservation_id = ?",
                (cleaned_id,),
            ).fetchone()
        if row is None:
            return None
        status = str(row["status"])
        est_credits = int(row["est_credits"])
        settle_credits = (
            int(reported_credits)
            if isinstance(reported_credits, int)
            and not isinstance(reported_credits, bool)
            and reported_credits >= 0
            else est_credits
        )
        if status == "COMMITTED":
            actual_val = row["actual_credits"]
            return int(actual_val) if actual_val is not None else settle_credits
        if status == "RELEASED" and settle_credits == 0:
            return 0
        self.container.ledger.commit(cleaned_id, settle_credits)
        return settle_credits

    @staticmethod
    def _resolve_deepfilter_dsp_options(df_provider: Any | None) -> tuple[float, bool]:
        """Resolve (attenuation_limit_db, compensate_delay) once for both CAS key & denoise."""
        cfg = getattr(getattr(df_provider, "manifest", None), "config", None)
        cfg_dict = cfg if isinstance(cfg, dict) else {}
        raw_atten = cfg_dict.get("attenuation_limit_db", 18)
        atten = (
            float(raw_atten)
            if isinstance(raw_atten, (int, float)) and not isinstance(raw_atten, bool)
            else 18.0
        )
        comp_delay = bool(cfg_dict.get("compensate_delay", True))
        return atten, comp_delay

    def _compute_human_mic_identity_from_bytes(
        self,
        mic_bytes: bytes,
        df_provider: Any | None,
    ) -> tuple[dict[str, Any], tuple[float, bool]]:
        """Derive CAS cache identity and resolved DSP options from exact mic bytes."""
        atten, comp_delay = self._resolve_deepfilter_dsp_options(df_provider)
        identity = {
            "kind": "human_deepfilter_mic_v1",
            "input_sha256": hashlib.sha256(mic_bytes).hexdigest(),
            "input_size_bytes": len(mic_bytes),
            "attenuation_limit_db": atten,
            "compensate_delay": comp_delay,
        }
        return identity, (atten, comp_delay)

    def _compute_human_mic_identity(
        self,
        human_mic_path: Path,
        df_provider: Any | None,
    ) -> dict[str, Any]:
        """Hash the authorized mic recording bytes + denoise settings for CAS cache identity."""
        identity, _opts = self._compute_human_mic_identity_from_bytes(
            human_mic_path.read_bytes(), df_provider
        )
        return identity

    def _snapshot_human_mic_for_run(
        self,
        human_mic_path: Path,
        render_dir: Path,
        df_provider: Any | None,
    ) -> tuple[Path, dict[str, Any], tuple[float, bool]]:
        """Read mic bytes once, derive identity, and write a run-scoped immutable snapshot."""
        mic_bytes = human_mic_path.read_bytes()
        identity, dsp_options = self._compute_human_mic_identity_from_bytes(mic_bytes, df_provider)
        snap_dir = render_dir / "deepfilter_input"
        snap_dir.mkdir(parents=True, exist_ok=True)
        safe_name = Path(human_mic_path.name).name or "human_mic.wav"
        snap_path = snap_dir / safe_name
        tmp_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=snap_dir,
                prefix=f".{safe_name}.",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = Path(fh.name)
                fh.write(mic_bytes)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, snap_path)
            tmp_path = None
        finally:
            if tmp_path is not None:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
        return snap_path.resolve(), identity, dsp_options

    def _resolve_human_mic_path(self, spec: ProjectSpecV1) -> Path | None:
        """Resolve an optional human_mic_path under assets_root with strict path containment."""
        raw_ref = spec.extensions.get("human_mic_path")
        if raw_ref is None:
            raw_ref = getattr(spec.audio_config, "human_mic_path", None)
        if raw_ref is None:
            return None
        if not isinstance(raw_ref, str) or not _is_safe_asset_ref(raw_ref):
            raise PipelineExecutionError(
                f"Unsafe or invalid human_mic_path rejected: {raw_ref!r}",
                status_code=422,
                code="invalid_human_mic_path",
            )
        assets_root = self.container.settings.resolved_assets_dir().resolve()
        candidate = (assets_root / raw_ref.lstrip("/")).resolve()
        if not candidate.is_relative_to(assets_root):
            raise PipelineExecutionError(
                f"human_mic_path escapes assets root: {raw_ref!r}",
                status_code=422,
                code="invalid_human_mic_path",
            )
        if not candidate.is_file():
            raise PipelineExecutionError(
                f"human_mic_path file not found under assets root: {raw_ref!r}",
                status_code=422,
                code="invalid_human_mic_path",
            )
        return candidate

    async def _denoise_human_mic_once(
        self,
        ctx: _RunContext,
        df_provider: Any,
        human_mic_path: Path,
    ) -> Path:
        """Deduplicate HumanDeepFilterProvider.denoise_wav across concurrent blocks in a run."""
        provider_id = str(
            getattr(getattr(df_provider, "manifest", None), "id", "human_deepfilter")
        )
        resolved_input = human_mic_path.resolve()
        cache_key = (provider_id, resolved_input)
        async with ctx.deepfilter_lock:
            cached = ctx.deepfilter_cache.get(cache_key)
            if cached is not None and cached.is_file():
                return cached
            assets_root = self.container.settings.resolved_assets_dir().resolve()
            if (
                ctx.human_mic_snapshot_path is not None
                and resolved_input == ctx.human_mic_snapshot_path.resolve()
            ):
                allowed_in_root = ctx.human_mic_snapshot_path.parent.resolve()
            else:
                allowed_in_root = assets_root
            atten, comp_delay = (
                ctx.human_mic_dsp_options
                if ctx.human_mic_dsp_options is not None
                else self._resolve_deepfilter_dsp_options(df_provider)
            )
            df_out_dir = ctx.render_dir / "deepfilter"
            denoise_kwargs: dict[str, Any] = {
                "allowed_input_root": allowed_in_root,
                "allowed_output_root": ctx.render_dir,
                "attenuation_limit_db": atten,
                "compensate_delay": comp_delay,
            }
            if "denoise_wav" not in getattr(df_provider, "__dict__", {}):
                resolved_bin = ctx.resolved_deepfilter_bin
                if resolved_bin is None:
                    resolve_bin_fn = getattr(df_provider, "resolve_deepfilter_bin", None)
                    if callable(resolve_bin_fn):
                        resolved_bin = await asyncio.to_thread(resolve_bin_fn)
                if resolved_bin is not None:
                    denoise_kwargs["deepfilter_bin"] = resolved_bin
            denoised_wav = await asyncio.to_thread(
                _call_with_supported_kwargs,
                df_provider.denoise_wav,
                resolved_input,
                df_out_dir,
                **denoise_kwargs,
            )
            resolved_out = Path(denoised_wav).resolve()
            ctx.deepfilter_cache[cache_key] = resolved_out
            return resolved_out

    async def _validate_human_mic_preflight(
        self,
        ctx: _RunContext,
        spec: ProjectSpecV1,
        *,
        skip_bin_check: bool = False,
    ) -> None:
        """Validate human_mic_path and deep-filter CLI availability BEFORE any paid TTS spend."""
        if ctx.opts.dry_run:
            return
        raw_ref = spec.extensions.get("human_mic_path")
        if raw_ref is None:
            raw_ref = getattr(spec.audio_config, "human_mic_path", None)
        if raw_ref is None:
            return

        try:
            df_plugin = self.container.registry.get("human_deepfilter")
        except PluginNotFoundError:
            df_plugin = None
        df_enabled = bool(
            df_plugin is not None
            and getattr(getattr(df_plugin, "manifest", None), "enabled", False)
        )
        needs_mic_denoise = (
            spec.audio_config.voice_provider == "human_deepfilter" or df_enabled
        )
        if not needs_mic_denoise:
            return

        if ctx.human_mic_snapshot_path is None:
            try:
                self._resolve_human_mic_path(spec)
            except PipelineExecutionError as exc:
                await self._checkpoint_stage(
                    ctx,
                    "audio_preflight",
                    JobStage.FAILED,
                    "audio_preflight_rejected",
                    {"reason": exc.code, "human_mic_path": str(raw_ref)},
                )
                await self._checkpoint_stage(
                    ctx,
                    "finalize",
                    JobStage.FAILED,
                    "pipeline_failed",
                    {
                        "dry_run": ctx.opts.dry_run,
                        "qa_passed": False,
                        "disclosure_persisted": False,
                        "code": exc.code,
                    },
                )
                raise

        # Check deep-filter CLI availability unless denoise_wav was explicitly overridden or cached.
        if (
            not skip_bin_check
            and df_plugin is not None
            and callable(getattr(df_plugin, "denoise_wav", None))
            and "denoise_wav" not in getattr(df_plugin, "__dict__", {})
        ):
            resolve_bin_fn = getattr(df_plugin, "resolve_deepfilter_bin", None)
            try:
                if callable(resolve_bin_fn):
                    ctx.resolved_deepfilter_bin = str(await asyncio.to_thread(resolve_bin_fn))
                else:
                    found_bin = shutil.which("deep-filter")
                    if not found_bin:
                        raise FileNotFoundError(
                            "DeepFilterNet3 CLI executable 'deep-filter' not found on PATH"
                        )
                    ctx.resolved_deepfilter_bin = found_bin
            except (FileNotFoundError, ValueError) as exc:
                await self._checkpoint_stage(
                    ctx,
                    "audio_preflight",
                    JobStage.FAILED,
                    "audio_preflight_rejected",
                    {"reason": "deepfilter_unavailable", "error": str(exc)},
                )
                await self._checkpoint_stage(
                    ctx,
                    "finalize",
                    JobStage.FAILED,
                    "pipeline_failed",
                    {
                        "dry_run": ctx.opts.dry_run,
                        "qa_passed": False,
                        "disclosure_persisted": False,
                        "code": "deepfilter_unavailable",
                    },
                )
                raise PipelineExecutionError(
                    f"DeepFilterNet3 preflight failed before TTS: {exc}",
                    status_code=422,
                    code="deepfilter_unavailable",
                    details={"human_mic_path": str(raw_ref)},
                ) from exc

    async def _resolve_beat_still_matting(
        self,
        ctx: _RunContext,
        spec: ProjectSpecV1,
    ) -> tuple[ProjectSpecV1, list[dict[str, Any]]]:
        """Run StillOnnxMattingWorker for beats declaring matte_subject or needs_matting=True."""
        assets_root = self.container.settings.resolved_assets_dir().resolve()
        matting_results: list[dict[str, Any]] = []
        updated_beats: list[BeatSpec] = []
        changed = False
        worker: Any | None = self._matting_worker

        for beat in spec.beats:
            props = beat.scene_props if isinstance(beat.scene_props, dict) else {}
            matte_prop = props.get("matte_subject")
            needs_matting = bool(props.get("needs_matting")) or bool(matte_prop)
            if not needs_matting:
                updated_beats.append(beat)
                continue

            raw_ref: Any = (
                matte_prop if isinstance(matte_prop, str) and matte_prop.strip() else None
            )
            if raw_ref is None:
                for key in ("image_url", "media_ref", "asset_ref"):
                    cand = props.get(key)
                    if isinstance(cand, str) and cand.strip():
                        raw_ref = cand
                        break
            if raw_ref is None and beat.asset_refs:
                raw_ref = beat.asset_refs[0]

            norm_ref = _normalize_scene_asset_key(raw_ref) if isinstance(raw_ref, str) else None
            candidate_path = (assets_root / norm_ref).resolve() if norm_ref is not None else None
            if (
                norm_ref is None
                or candidate_path is None
                or not candidate_path.is_relative_to(assets_root)
                or not candidate_path.is_file()
            ):
                if ctx.opts.dry_run:
                    matting_results.append(
                        {
                            "beat_id": beat.id,
                            "asset_ref": str(raw_ref) if raw_ref is not None else None,
                            "ok": False,
                            "skipped_dry_run": True,
                            "reason": "still_matting_input_missing",
                        }
                    )
                    updated_beats.append(beat)
                    continue
                raise PipelineExecutionError(
                    f"Required still matting input is missing or invalid on beat '{beat.id}': "
                    f"{raw_ref!r}",
                    status_code=422,
                    code="still_matting_input_missing",
                    details={
                        "beat_id": beat.id,
                        "asset_ref": str(raw_ref) if raw_ref is not None else None,
                    },
                )

            from persiancraft.workers.onnx_matting import (
                MattingRuntimeUnavailableError,
                MattingValidationError,
                StillOnnxMattingWorker,
            )

            if worker is None:
                worker = StillOnnxMattingWorker(
                    cache_dir=assets_root / "matting_cas",
                    runtime_profile=self.container.settings.runtime_profile,
                    allow_unrestricted_licenses=bool(
                        getattr(self.container.settings, "unrestricted_licenses", True)
                    ),
                )

            requested_model = props.get("matting_model")
            req_model_str = (
                requested_model.strip()
                if isinstance(requested_model, str) and requested_model.strip()
                else None
            )
            try:
                matte_res = await worker.matte_still_governed(
                    candidate_path,
                    governor=self.container.governor,
                    requested_model=req_model_str,
                    allowed_root=assets_root,
                )
            except InsufficientResourcesError as exc:
                raise PipelineExecutionError(
                    str(exc),
                    status_code=503,
                    code="insufficient_resources",
                ) from exc
            except MattingValidationError as exc:
                raise PipelineExecutionError(
                    f"Still matting validation failed on beat '{beat.id}': {exc}",
                    status_code=422,
                    code="still_matting_failed",
                    details={"beat_id": beat.id, "asset_ref": norm_ref},
                ) from exc
            except MattingRuntimeUnavailableError as exc:
                if ctx.opts.dry_run:
                    matting_results.append(
                        {
                            "beat_id": beat.id,
                            "asset_ref": norm_ref,
                            "ok": False,
                            "skipped_dry_run": True,
                            "reason": str(exc),
                        }
                    )
                    updated_beats.append(beat)
                    continue
                raise PipelineExecutionError(
                    f"Still matting runtime unavailable on beat '{beat.id}': {exc}",
                    status_code=422,
                    code="still_matting_unavailable",
                    details={"beat_id": beat.id, "asset_ref": norm_ref},
                ) from exc

            cutout_path = Path(str(matte_res["cutout_path"])).resolve()
            new_props = dict(props)
            new_props["matte_cutout_path"] = str(cutout_path)
            rel_cutout: str | None = None
            if cutout_path.is_relative_to(assets_root):
                rel_cutout = cutout_path.relative_to(assets_root).as_posix()
                new_props["cutout_png_ref"] = rel_cutout
                new_props["cutout_url"] = rel_cutout
            updated_beats.append(beat.model_copy(update={"scene_props": new_props}))
            changed = True
            matting_results.append(
                {
                    "beat_id": beat.id,
                    "asset_ref": norm_ref,
                    "ok": True,
                    "model_id": matte_res.get("model_id"),
                    "cache_hit": bool(matte_res.get("cache_hit", False)),
                    "cache_key": matte_res.get("cache_key"),
                    "cutout_path": str(cutout_path),
                    "cutout_png_ref": rel_cutout,
                    "cutout_url": rel_cutout,
                }
            )

        if not changed:
            return spec, matting_results
        return spec.model_copy(update={"beats": updated_beats}), matting_results

    async def _process_audio_block(
        self,
        *,
        ctx: _RunContext,
        block: AudioBlockSpec,
        spec: ProjectSpecV1,
        voice_provider: Any,
        default_ext: str,
        synthesizer: Callable[..., Any] | None,
        previous_request_ids: list[str] | None = None,
        cancel_event: threading.Event | None = None,
        first_error: list[Exception] | None = None,
        legacy_cache_keys: list[str] | None = None,
    ) -> tuple[dict[str, Any], bool, int]:
        """Process one audio block under a per-cache_key lock to prevent concurrent double-spend."""
        step_key = f"audio_block_{block.block_index}"
        block_ref: dict[str, Any] = {
            "block_index": block.block_index,
            "cache_key": block.cache_key,
        }
        base_artifact: dict[str, Any] = {
            **block_ref,
            "is_hook_block": block.is_hook_block,
            "beat_ids": block.beat_ids,
            "speaker_id": block.speaker_id,
        }

        async with self._get_cache_key_lock(block.cache_key):
            cas_entry = await asyncio.to_thread(self.container.cas.get_entry, block.cache_key)
            matched_cas_key = block.cache_key
            matched_legacy_key: str | None = None
            if (
                cas_entry is None or str(cas_entry.get("key", "")) != block.cache_key
            ) and legacy_cache_keys:
                for cand_legacy_key in legacy_cache_keys:
                    cand_entry = await asyncio.to_thread(
                        self.container.cas.get_entry, cand_legacy_key
                    )
                    if is_compatible_legacy_cas_entry(
                        cand_entry,
                        block,
                        expected_provider=voice_provider.manifest.id,
                    ):
                        cas_entry = cand_entry
                        matched_cas_key = cand_legacy_key
                        matched_legacy_key = cand_legacy_key
                        break

            if cas_entry is not None and str(cas_entry.get("key", "")) == matched_cas_key:
                if block.is_hook_block and not cas_entry.get("pinned"):
                    await asyncio.to_thread(self.container.cas.set_pinned, matched_cas_key, True)
                audio_path_str = str(cas_entry["audio_path"])
                # Finish any unsettled recovery/commit reservations without re-downloading audio
                # or re-emitting AFTER_AUDIO_COMMIT; re-raise cancellation once settlement finishes.
                _hit_settled, hit_settle_failures = await _run_in_thread_held_until_settled(
                    self._settle_pending_recovery_attempts,
                    block.cache_key,
                    audio_path=audio_path_str,
                )
                if hit_settle_failures:
                    raise hit_settle_failures[0][1]
                cached_meta = cas_entry.get("meta")
                cached_req_id = (
                    str(cached_meta.get("request_id") or "").strip()
                    if isinstance(cached_meta, dict)
                    else ""
                )
                hit_cp_payload: dict[str, Any] = {
                    **block_ref,
                    "is_hook_block": block.is_hook_block,
                    "credits_spent": 0,
                    "audio_path": audio_path_str,
                }
                if matched_legacy_key is not None:
                    hit_cp_payload["legacy_cache_key"] = matched_legacy_key
                await self._checkpoint_stage(
                    ctx,
                    step_key,
                    JobStage.CAS_HIT,
                    "audio_block_cas_hit",
                    hit_cp_payload,
                )
                hit_artifact: dict[str, Any] = {
                    **base_artifact,
                    "status": JobStage.CAS_HIT.value,
                    "credits_spent": 0,
                    "audio_path": audio_path_str,
                    "alignment": cas_entry["alignment"],
                }
                if matched_legacy_key is not None:
                    hit_artifact["legacy_cache_key"] = matched_legacy_key
                if cached_req_id:
                    hit_artifact["request_id"] = cached_req_id
                if isinstance(cached_meta, dict):
                    cached_out_fmt = str(cached_meta.get("output_format") or "").strip()
                    if cached_out_fmt:
                        hit_artifact["output_format"] = cached_out_fmt
                    for passthrough_key in ("sample_rate_hz", "channels", "phoneme_timings"):
                        if cached_meta.get(passthrough_key) is not None:
                            hit_artifact[passthrough_key] = cached_meta[passthrough_key]
                    cached_df_path = cached_meta.get("human_mic_denoised_path")
                    if isinstance(cached_df_path, str) and Path(cached_df_path).is_file():
                        hit_artifact["human_mic_denoised_path"] = cached_df_path
                    elif cached_meta.get("provider") == "human_deepfilter":
                        hit_artifact["human_mic_denoised_path"] = audio_path_str
                return hit_artifact, True, 0

            if ctx.opts.dry_run:
                preview_alignment: dict[str, Any] = {}
                preview_meta: dict[str, Any] = {}
                try:
                    preview_provider = self.container.registry.get("tiny_ava_v2")
                except PluginNotFoundError:
                    preview_provider = None
                preview_synth = (
                    getattr(preview_provider, "synthesize", None)
                    if preview_provider is not None
                    else None
                )
                if (
                    preview_provider is not None
                    and getattr(preview_provider, "manifest", None) is not None
                    and preview_provider.manifest.enabled
                    and callable(preview_synth)
                ):
                    preview_out = await asyncio.to_thread(
                        _call_with_supported_kwargs,
                        preview_synth,
                        block,
                        dry_run=True,
                    )
                    if isinstance(preview_out, dict):
                        raw_preview_align = preview_out.get("alignment")
                        if isinstance(raw_preview_align, dict):
                            preview_alignment = dict(raw_preview_align)
                        preview_meta = {
                            "preview_provider": preview_provider.manifest.id,
                            "preview_mode": str(preview_out.get("mode") or "offline_fallback"),
                            "sample_rate_hz": int(preview_out.get("sample_rate_hz") or 24000),
                        }
                await self._checkpoint_stage(
                    ctx,
                    step_key,
                    JobStage.PREVIEW_LOCAL,
                    "audio_block_dry_run",
                    {
                        **block_ref,
                        "is_hook_block": block.is_hook_block,
                        "dry_run": True,
                        "credits_spent": 0,
                        **preview_meta,
                    },
                )
                return (
                    {
                        **base_artifact,
                        "status": JobStage.PREVIEW_LOCAL.value,
                        "credits_spent": 0,
                        "audio_path": None,
                        "alignment": preview_alignment,
                        **preview_meta,
                    },
                    False,
                    0,
                )

            # 0-credit local HumanDeepFilterProvider path when human_mic_path is configured.
            if (
                synthesizer is None
                and getattr(getattr(voice_provider, "manifest", None), "id", None)
                == "human_deepfilter"
                and callable(getattr(voice_provider, "denoise_wav", None))
            ):
                human_mic_path = (
                    ctx.human_mic_snapshot_path
                    if ctx.human_mic_snapshot_path is not None
                    else self._resolve_human_mic_path(spec)
                )
                if human_mic_path is not None:
                    denoised_wav = await self._denoise_human_mic_once(
                        ctx, voice_provider, human_mic_path
                    )
                    denoised_bytes = await asyncio.to_thread(denoised_wav.read_bytes)
                    cas_entry = await asyncio.to_thread(
                        self.container.cas.put_atomic,
                        key=block.cache_key,
                        audio_bytes=denoised_bytes,
                        alignment_dict={},
                        meta_dict={
                            "project_id": ctx.project_id,
                            "job_id": ctx.job_id,
                            "block_index": block.block_index,
                            "is_hook_block": block.is_hook_block,
                            "beat_ids": block.beat_ids,
                            "provider": voice_provider.manifest.id,
                            "model_id": block.model_id,
                            "voice_id": block.voice_id,
                            "output_format": "wav",
                            "human_mic_denoised_path": str(denoised_wav),
                        },
                        ext="wav",
                        pinned=block.is_hook_block,
                    )
                    audio_path_str = str(cas_entry["audio_path"])
                    await self._checkpoint_stage(
                        ctx,
                        step_key,
                        JobStage.CAS_COMMITTED,
                        "audio_block_cas_committed",
                        {
                            **block_ref,
                            "is_hook_block": block.is_hook_block,
                            "actual_credits": 0,
                            "provider": voice_provider.manifest.id,
                            "audio_path": audio_path_str,
                            "human_mic_denoised_path": str(denoised_wav),
                        },
                    )
                    return (
                        {
                            **base_artifact,
                            "status": JobStage.CAS_COMMITTED.value,
                            "credits_spent": 0,
                            "audio_path": audio_path_str,
                            "alignment": {},
                            "output_format": "wav",
                            "human_mic_denoised_path": str(denoised_wav),
                        },
                        False,
                        0,
                    )

            # 0-credit crash recovery via persisted recovery/job_steps history_item_id.
            prior_recoverable = await asyncio.to_thread(
                self._find_recoverable_history_step, block.cache_key
            )
            recover_fn = getattr(voice_provider, "recover_history_audio", None)
            if callable(recover_fn) and prior_recoverable is not None:
                set_http_client = getattr(voice_provider, "set_http_client", None)
                if (
                    callable(set_http_client)
                    and getattr(voice_provider, "_http_client", None) is None
                ):
                    set_http_client(self.container.http_client)
                raw_all_attempts = prior_recoverable.get("all_attempts")
                candidate_attempts: list[dict[str, Any]] = (
                    [dict(a) for a in reversed(raw_all_attempts) if isinstance(a, dict)]
                    if isinstance(raw_all_attempts, list) and raw_all_attempts
                    else [dict(prior_recoverable)]
                )
                # Prefer attempts that already have a resolved history_item_id first.
                candidate_attempts.sort(
                    key=lambda a: 0 if str(a.get("history_item_id") or "").strip() else 1
                )
                resolve_hist_fn = getattr(voice_provider, "resolve_history_item_id", None)
                seen_tried_hids: set[str] = set()
                incomplete_download_err: tuple[str, Exception] | None = None
                for cand in candidate_attempts:
                    hist_id = str(cand.get("history_item_id") or "").strip()
                    req_id = str(cand.get("request_id") or "").strip()
                    if not hist_id and req_id and callable(resolve_hist_fn):
                        try:
                            resolved_id = await _call_with_supported_kwargs(
                                resolve_hist_fn,
                                req_id,
                                voice_id=block.voice_id,
                                api_key=self.container.settings.get_elevenlabs_api_key(),
                            )
                            hist_id = str(resolved_id or "").strip()
                        except HistoryLookupIncompleteError as inc_exc:
                            await self._checkpoint_stage(
                                ctx,
                                step_key,
                                JobStage.FAILED,
                                "history_recovery_incomplete",
                                {
                                    **block_ref,
                                    "request_id": req_id,
                                    "error": str(inc_exc),
                                },
                            )
                            raise PipelineExecutionError(
                                f"History lookup incomplete for block {block.block_index} "
                                f"(request_id={req_id}); refusing to re-bill synthesis: {inc_exc}",
                                status_code=503,
                                code="history_recovery_incomplete",
                                details={"block_index": block.block_index, "request_id": req_id},
                            ) from inc_exc
                        except Exception as res_exc:
                            logger.warning(
                                "History ID resolution failed for block %s (req=%s): %s",
                                block.block_index,
                                req_id,
                                res_exc,
                            )
                            hist_id = ""
                        if hist_id:
                            cand["history_item_id"] = hist_id
                            await _run_in_thread_held_until_settled(
                                self._persist_recovery_record,
                                block.cache_key,
                                {
                                    "cache_key": block.cache_key,
                                    **cand,
                                    "history_item_id": hist_id,
                                },
                            )
                    if not hist_id or hist_id in seen_tried_hids:
                        continue
                    seen_tried_hids.add(hist_id)
                    try:
                        rec_out = await _call_with_supported_kwargs(
                            recover_fn,
                            [hist_id],
                            api_key=self.container.settings.get_elevenlabs_api_key(),
                        )
                    except Exception as rec_exc:
                        resp_obj = getattr(rec_exc, "response", None)
                        status_code = getattr(resp_obj, "status_code", None)
                        req_obj = getattr(rec_exc, "request", None) or getattr(
                            resp_obj, "request", None
                        )
                        req_url = str(getattr(req_obj, "url", "") or "")
                        is_confirmed_absent = (
                            not isinstance(rec_exc, HistoryLookupIncompleteError)
                            and status_code in {404, 410}
                            and "/v1/history" in req_url
                        )
                        logger.warning(
                            "History recovery failed for block %s (%s, confirmed_absent=%s): %s",
                            block.block_index,
                            hist_id,
                            is_confirmed_absent,
                            rec_exc,
                        )
                        if not is_confirmed_absent and incomplete_download_err is None:
                            incomplete_download_err = (hist_id, rec_exc)
                        rec_out = None
                    if (
                        isinstance(rec_out, dict)
                        and isinstance(rec_out.get("audio_bytes"), (bytes, bytearray))
                        and len(rec_out["audio_bytes"]) > 0
                    ):
                        rec_bytes = bytes(rec_out["audio_bytes"])
                        rec_ext, rec_out_fmt = _sniff_recovered_audio_format(
                            rec_bytes,
                            str(rec_out.get("content_type") or ""),
                            cand,
                            default_ext,
                        )
                        rec_align = cand.get("alignment") or {}
                        cas_meta_rec: dict[str, Any] = {
                            "project_id": ctx.project_id,
                            "job_id": ctx.job_id,
                            "block_index": block.block_index,
                            "is_hook_block": block.is_hook_block,
                            "beat_ids": block.beat_ids,
                            "provider": voice_provider.manifest.id,
                            "model_id": block.model_id,
                            "voice_id": block.voice_id,
                            "request_id": req_id,
                            "history_item_id": hist_id,
                            "output_format": rec_out_fmt,
                            "recovered_from_history": True,
                        }
                        cas_entry = await asyncio.to_thread(
                            self.container.cas.put_atomic,
                            key=block.cache_key,
                            audio_bytes=rec_bytes,
                            alignment_dict=rec_align,
                            meta_dict=cas_meta_rec,
                            ext=rec_ext,
                            pinned=block.is_hook_block,
                        )
                        audio_path_str = str(cas_entry["audio_path"])
                        # Retain pending reservation records until settlement succeeds; if
                        # interrupted, finish the write then re-raise cancellation cleanly.
                        settled_map, settle_failures = await _run_in_thread_held_until_settled(
                            self._settle_pending_recovery_attempts,
                            block.cache_key,
                            audio_path=audio_path_str,
                        )
                        if settle_failures:
                            raise settle_failures[0][1]
                        orig_res_id = str(cand.get("reservation_id") or "").strip()
                        settled_original_credits = (
                            settled_map.get(orig_res_id) if orig_res_id else None
                        )
                        rec_cp_payload: dict[str, Any] = {
                            **block_ref,
                            "is_hook_block": block.is_hook_block,
                            "credits_spent": 0,
                            "recovered_from_history": True,
                            "history_item_id": hist_id,
                            "request_id": req_id,
                            "audio_path": audio_path_str,
                        }
                        if orig_res_id:
                            rec_cp_payload["original_reservation_id"] = orig_res_id
                        if settled_original_credits is not None:
                            rec_cp_payload["settled_original_credits"] = settled_original_credits
                        if settled_map:
                            rec_cp_payload["settled_reservations"] = settled_map
                        await self._checkpoint_stage(
                            ctx,
                            step_key,
                            JobStage.CAS_COMMITTED,
                            "audio_block_history_recovered",
                            rec_cp_payload,
                        )
                        await self._emit_hook(
                            HookEvent.AFTER_AUDIO_COMMIT,
                            {
                                **block_ref,
                                "is_hook_block": block.is_hook_block,
                                "audio_path": audio_path_str,
                                "actual_credits": 0,
                                "recovered_from_history": True,
                                "history_item_id": hist_id,
                            },
                            ctx=ctx,
                            stage=JobStage.CAS_COMMITTED,
                        )
                        rec_artifact: dict[str, Any] = {
                            **base_artifact,
                            "status": JobStage.CAS_COMMITTED.value,
                            "credits_spent": 0,
                            "audio_path": audio_path_str,
                            "alignment": rec_align,
                            "request_id": req_id,
                            "history_item_id": hist_id,
                            "output_format": rec_out_fmt,
                            "recovered_from_history": True,
                        }
                        return rec_artifact, True, 0
                    elif rec_out is not None and incomplete_download_err is None:
                        incomplete_download_err = (
                            hist_id,
                            RuntimeError("History download returned empty audio payload"),
                        )

                if incomplete_download_err is not None:
                    inc_hid, inc_err = incomplete_download_err
                    # Persist known candidate attempts before updating the step checkpoint so a
                    # retry never loses reservation/request metadata from an interrupted prior run.
                    for rec_cand in candidate_attempts:
                        await _run_in_thread_held_until_settled(
                            self._persist_recovery_record,
                            block.cache_key,
                            {"cache_key": block.cache_key, **rec_cand},
                        )
                    await self._checkpoint_stage(
                        ctx,
                        step_key,
                        JobStage.FAILED,
                        "history_recovery_incomplete",
                        {
                            **block_ref,
                            "history_item_id": inc_hid,
                            "error": str(inc_err),
                        },
                    )
                    raise PipelineExecutionError(
                        f"History download failed for block {block.block_index} "
                        f"(history_item_id={inc_hid}); refusing to re-bill synthesis: {inc_err}",
                        status_code=503,
                        code="history_recovery_incomplete",
                        details={"block_index": block.block_index, "history_item_id": inc_hid},
                    ) from inc_err

            # Enforce kill-switch and synthesizer availability BEFORE reserving any credits.
            if await asyncio.to_thread(self.container.ledger.is_kill_switch_active):
                exc = KillSwitchActiveError(
                    "Synthesis kill-switch is active; refusing to reserve credits"
                )
                await self._checkpoint_stage(
                    ctx,
                    step_key,
                    JobStage.FAILED,
                    "credit_governor_rejected",
                    {**block_ref, "error_type": type(exc).__name__, "error": str(exc)},
                )
                raise exc

            if synthesizer is None:
                synth_fn = getattr(voice_provider, "synthesize", None)
                can_live_fn = getattr(voice_provider, "can_synthesize_live", None)
                live_ready = callable(synth_fn) and (
                    bool(can_live_fn()) if callable(can_live_fn) else True
                )
                if not live_ready:
                    await self._checkpoint_stage(
                        ctx,
                        step_key,
                        JobStage.FAILED,
                        "audio_block_failed",
                        {**block_ref, "code": "voice_synthesis_unavailable"},
                    )
                    raise PipelineExecutionError(
                        f"Active voice plugin '{voice_provider.manifest.id}' does not expose live "
                        "synthesis and no synthesizer callable was provided",
                        status_code=400,
                        code="voice_synthesis_unavailable",
                    )

            # Live 2-phase reserve -> synthesize -> pre-CAS checkpoint -> CAS -> commit.
            text_normalizer, sanitize_for_rest = _resolve_synthesizer_text_policy(
                voice_provider.manifest.id,
                synthesizer,
            )
            billable_block_text = resolve_billable_tts_text(
                block.combined_tts_text,
                block.model_id,
                voice_provider=voice_provider.manifest.id,
                text_normalizer=text_normalizer,
                sanitize_for_rest=sanitize_for_rest,
            )
            block_est = (
                0
                if self._is_zero_credit_local_voice(voice_provider)
                else estimate_tts_credits(
                    billable_block_text,
                    block.model_id,
                    promo_mult=ctx.opts.promo_mult,
                )
            )

            # Enforce cumulative run expected_max_credits ceiling live (guards mid-run CAS GC).
            budget_claimed = 0
            budget_exceeded_details: dict[str, Any] | None = None
            projected_credits = 0
            async with ctx.budget_lock:
                projected_credits = ctx.reserved_or_committed_credits + block_est
                if projected_credits > ctx.opts.expected_max_credits:
                    budget_exceeded_details = {
                        **block_ref,
                        "credits_estimated": projected_credits,
                        "reserved_or_committed_credits": ctx.reserved_or_committed_credits,
                        "block_estimated_credits": block_est,
                        "expected_max_credits": ctx.opts.expected_max_credits,
                    }
                else:
                    ctx.reserved_or_committed_credits += block_est
                    budget_claimed = block_est

            if budget_exceeded_details is not None:
                msg = (
                    f"Live synthesis credits ({projected_credits}) exceed operator "
                    f"expected_max_credits ({ctx.opts.expected_max_credits})"
                )
                await self._checkpoint_stage(
                    ctx,
                    step_key,
                    JobStage.FAILED,
                    "budget_guard_rejected",
                    {"reason": "expected_max_credits_exceeded", **budget_exceeded_details},
                )
                raise PipelineExecutionError(
                    msg,
                    status_code=409,
                    code="expected_max_credits_exceeded",
                    details=budget_exceeded_details,
                )

            reservation_id: str | None = None
            reserve_task: asyncio.Task[str] | None = None
            put_task: asyncio.Task[dict[str, Any]] | None = None
            commit_task: asyncio.Task[None] | None = None
            reserve_rejected = False
            dispatched = False
            synth_returned = False
            local_cancelled = False
            dispatch_lock = threading.Lock()
            cas_published = False
            committed = False
            marked_unknown = False
            actual_credits = block_est
            reported_credits: int | None = None
            persisted_recovery_fields: dict[str, Any] = {}
            if prior_recoverable is not None and prior_recoverable.get("history_item_id"):
                persisted_recovery_fields = {
                    "request_id": prior_recoverable["request_id"],
                    "history_item_id": prior_recoverable["history_item_id"],
                    "recovery_reservation_id": prior_recoverable["reservation_id"],
                    "reported_credits": prior_recoverable["reported_credits"],
                    "output_format": prior_recoverable["output_format"],
                    "ext": prior_recoverable["ext"],
                    "alignment": prior_recoverable["alignment"],
                }

            try:
                if cancel_event is not None and cancel_event.is_set():
                    raise _PreDispatchCancelError("TTS block cancelled before credit reservation")
                with contextlib.ExitStack() as active_stack:
                    active_stack.enter_context(self.container.ledger.track_active_job(ctx.job_id))
                    try:
                        reserve_task = asyncio.create_task(
                            asyncio.to_thread(
                                self.container.ledger.reserve,
                                project_id=ctx.project_id,
                                block_hash=block.cache_key,
                                provider=voice_provider.manifest.id,
                                model_id=block.model_id,
                                est_credits=block_est,
                                char_count=len(billable_block_text),
                            )
                        )
                        try:
                            reservation_id = await asyncio.shield(reserve_task)
                        except CreditGovernorError as exc:
                            reserve_rejected = True
                            await self._checkpoint_stage(
                                ctx,
                                step_key,
                                JobStage.FAILED,
                                "credit_governor_rejected",
                                {
                                    **block_ref,
                                    "error_type": type(exc).__name__,
                                    "error": str(exc),
                                    **persisted_recovery_fields,
                                },
                            )
                            raise

                        active_stack.enter_context(
                            self.container.ledger.track_active_job(reservation_id)
                        )
                        await self._checkpoint_stage(
                            ctx,
                            step_key,
                            JobStage.BUDGET_RESERVED,
                            "audio_block_budget_reserved",
                            {
                                **block_ref,
                                "reservation_id": reservation_id,
                                "est_credits": block_est,
                                **persisted_recovery_fields,
                            },
                        )
                        if cancel_event is not None and cancel_event.is_set():
                            raise _PreDispatchCancelError("TTS block cancelled before cloud call")
                        await self._checkpoint_stage(
                            ctx,
                            step_key,
                            JobStage.CALLING_CLOUD,
                            "audio_block_calling_cloud",
                            {
                                **block_ref,
                                "reservation_id": reservation_id,
                                "provider": voice_provider.manifest.id,
                                **persisted_recovery_fields,
                            },
                        )

                        def _try_begin_dispatch() -> bool:
                            nonlocal dispatched
                            with dispatch_lock:
                                if local_cancelled or (
                                    cancel_event is not None and cancel_event.is_set()
                                ):
                                    return False
                                dispatched = True
                                return True

                        async with hold_product_semaphore("tts"):
                            if cancel_event is not None and cancel_event.is_set():
                                raise _PreDispatchCancelError(
                                    "TTS block cancelled before provider dispatch"
                                )
                            try:
                                raw_output = await self._invoke_synthesizer(
                                    block,
                                    spec,
                                    voice_provider,
                                    synthesizer,
                                    previous_request_ids=previous_request_ids,
                                    cancel_event=cancel_event,
                                    try_begin_dispatch=_try_begin_dispatch,
                                )
                                synth_returned = True
                            except BaseException:
                                # Atomically halt local thread dispatch and queued siblings
                                # BEFORE releasing the TTS semaphore slot.
                                with dispatch_lock:
                                    local_cancelled = True
                                    if cancel_event is not None:
                                        cancel_event.set()
                                raise
                        audio_bytes, alignment_dict, actual_credits, block_ext, extra_meta = (
                            _normalize_synthesis_output(
                                raw_output, default_credits=block_est, default_ext=default_ext
                            )
                        )
                        reported_credits = actual_credits
                        raw_out_fmt = (
                            raw_output.get("output_format")
                            if isinstance(raw_output, dict)
                            else None
                        )
                        resolved_out_fmt = str(
                            extra_meta.get("output_format") or raw_out_fmt or ""
                        ).strip()
                        cas_meta_payload: dict[str, Any] = {
                            "project_id": ctx.project_id,
                            "job_id": ctx.job_id,
                            "block_index": block.block_index,
                            "is_hook_block": block.is_hook_block,
                            "beat_ids": block.beat_ids,
                            "provider": voice_provider.manifest.id,
                            "model_id": block.model_id,
                            "voice_id": block.voice_id,
                            **extra_meta,
                        }
                        if resolved_out_fmt:
                            cas_meta_payload.setdefault("output_format", resolved_out_fmt)

                        synth_req_id = str(extra_meta.get("request_id") or "").strip()
                        synth_hist_id = str(extra_meta.get("history_item_id") or "").strip()
                        if synth_hist_id or synth_req_id:
                            attempt_payload = {
                                **block_ref,
                                "reservation_id": reservation_id,
                                "recovery_reservation_id": reservation_id,
                                "reported_credits": actual_credits,
                                "provider": voice_provider.manifest.id,
                                "voice_id": block.voice_id,
                                "request_id": synth_req_id,
                                "history_item_id": synth_hist_id,
                                "output_format": resolved_out_fmt or block_ext,
                                "ext": block_ext,
                                "alignment": alignment_dict,
                            }
                            if synth_hist_id or not persisted_recovery_fields.get(
                                "history_item_id"
                            ):
                                persisted_recovery_fields = {
                                    "request_id": synth_req_id,
                                    "history_item_id": synth_hist_id,
                                    "recovery_reservation_id": reservation_id,
                                    "reported_credits": actual_credits,
                                    "output_format": resolved_out_fmt or block_ext,
                                    "ext": block_ext,
                                    "alignment": alignment_dict,
                                }
                            await self._persist_step_async(
                                ctx.job_id,
                                step_key,
                                JobStage.CALLING_CLOUD,
                                attempt_payload,
                            )
                            # Always append this paid attempt independently without clobbering
                            # any prior unsettled attempt or valid history_item_id.
                            await _run_in_thread_held_until_settled(
                                self._persist_recovery_record,
                                block.cache_key,
                                attempt_payload,
                            )

                        put_task = asyncio.create_task(
                            asyncio.to_thread(
                                self.container.cas.put_atomic,
                                key=block.cache_key,
                                audio_bytes=audio_bytes,
                                alignment_dict=alignment_dict,
                                meta_dict=cas_meta_payload,
                                ext=block_ext,
                                pinned=block.is_hook_block,
                            )
                        )
                        cas_entry = await asyncio.shield(put_task)
                        cas_published = True

                        commit_task = asyncio.create_task(
                            asyncio.to_thread(
                                self.container.ledger.commit, reservation_id, actual_credits
                            )
                        )
                        await asyncio.shield(commit_task)
                        committed = True
                        # Settle any earlier unsettled recovery attempts now that CAS is live
                        # and current reservation is committed; propagate cancellation afterward.
                        _settled_prior, prior_settle_failures = (
                            await _run_in_thread_held_until_settled(
                                self._settle_pending_recovery_attempts,
                                block.cache_key,
                                audio_path=str(cas_entry["audio_path"]),
                                skip_reservation_ids={reservation_id},
                            )
                        )
                        if prior_settle_failures:
                            raise prior_settle_failures[0][1]
                    except BaseException as exc:
                        if (
                            first_error is not None
                            and not first_error
                            and isinstance(exc, Exception)
                        ):
                            first_error.append(
                                exc
                                if isinstance(exc, (PipelineExecutionError, CreditGovernorError))
                                else PipelineExecutionError(
                                    f"Audio block {block.block_index} synthesis failed: {exc}",
                                    status_code=422,
                                    code="audio_synthesis_failed",
                                    details={
                                        "block_index": block.block_index,
                                        "error_type": type(exc).__name__,
                                    },
                                )
                            )
                        with dispatch_lock:
                            local_cancelled = True
                            if cancel_event is not None:
                                cancel_event.set()
                            was_dispatched = dispatched
                        if reserve_rejected:
                            raise
                        if reservation_id is None and reserve_task is not None:
                            with contextlib.suppress(BaseException):
                                reservation_id = await _await_uninterruptibly(reserve_task)
                        if not cas_published and put_task is not None:
                            with contextlib.suppress(BaseException):
                                cas_entry = await _await_uninterruptibly(put_task)
                                cas_published = True
                        if reservation_id is not None and not committed:
                            if cas_published:
                                with contextlib.suppress(CreditGovernorError):
                                    if commit_task is not None:
                                        await _await_uninterruptibly(commit_task)
                                    else:
                                        await _run_in_thread_uninterruptibly(
                                            self.container.ledger.commit,
                                            reservation_id,
                                            actual_credits,
                                        )
                                    committed = True
                                published_audio_path = (
                                    str(cas_entry["audio_path"])
                                    if isinstance(cas_entry, dict) and cas_entry.get("audio_path")
                                    else None
                                )
                                if not committed:
                                    # Keep current reservation pending so next CAS hit finishes it.
                                    with contextlib.suppress(Exception):
                                        await _run_in_thread_uninterruptibly(
                                            self._persist_recovery_record,
                                            block.cache_key,
                                            {
                                                **block_ref,
                                                "reservation_id": reservation_id,
                                                "reported_credits": actual_credits,
                                                "settled": False,
                                            },
                                            audio_path=published_audio_path,
                                        )
                                else:
                                    with contextlib.suppress(Exception):
                                        await _run_in_thread_uninterruptibly(
                                            self._settle_pending_recovery_attempts,
                                            block.cache_key,
                                            audio_path=published_audio_path,
                                            skip_reservation_ids={reservation_id},
                                        )
                            elif was_dispatched or synth_returned:
                                if isinstance(exc, asyncio.CancelledError):
                                    reason = "tts_cancelled_after_dispatch"
                                elif synth_returned:
                                    reason = f"tts_post_response_failure:{type(exc).__name__}"
                                elif _is_ambiguous_tts_failure(exc):
                                    reason = f"tts_ambiguous_after_dispatch:{type(exc).__name__}"
                                else:
                                    reason = f"tts_failed_after_dispatch:{type(exc).__name__}"
                                with contextlib.suppress(CreditGovernorError):
                                    await _run_in_thread_uninterruptibly(
                                        self.container.ledger.mark_unknown_outcome,
                                        reservation_id,
                                        reason=reason,
                                        reported_credits=reported_credits,
                                    )
                                    marked_unknown = True
                            else:
                                with contextlib.suppress(CreditGovernorError):
                                    await _run_in_thread_uninterruptibly(
                                        self.container.ledger.release, reservation_id
                                    )
                        if not isinstance(exc, Exception):
                            raise
                        await self._checkpoint_stage(
                            ctx,
                            step_key,
                            JobStage.FAILED,
                            "audio_block_failed",
                            {
                                **block_ref,
                                "reservation_id": reservation_id,
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                                **persisted_recovery_fields,
                            },
                        )
                        if isinstance(exc, (PipelineExecutionError, CreditGovernorError)):
                            raise
                        raise PipelineExecutionError(
                            f"Audio block {block.block_index} synthesis failed: {exc}",
                            status_code=422,
                            code="audio_synthesis_failed",
                            details={
                                "block_index": block.block_index,
                                "error_type": type(exc).__name__,
                            },
                        ) from exc
            finally:
                if committed:
                    ctx.reserved_or_committed_credits = max(
                        0,
                        ctx.reserved_or_committed_credits + (actual_credits - budget_claimed),
                    )
                elif marked_unknown:
                    if reported_credits is not None and reported_credits > budget_claimed:
                        ctx.reserved_or_committed_credits += reported_credits - budget_claimed
                else:
                    ctx.reserved_or_committed_credits = max(
                        0,
                        ctx.reserved_or_committed_credits - budget_claimed,
                    )

            audio_path_str = str(cas_entry["audio_path"])
            await self._checkpoint_stage(
                ctx,
                step_key,
                JobStage.CAS_COMMITTED,
                "audio_block_cas_committed",
                {
                    **block_ref,
                    "is_hook_block": block.is_hook_block,
                    "reservation_id": reservation_id,
                    "actual_credits": actual_credits,
                    "audio_path": audio_path_str,
                },
            )
            await self._emit_hook(
                HookEvent.AFTER_AUDIO_COMMIT,
                {
                    **block_ref,
                    "is_hook_block": block.is_hook_block,
                    "audio_path": audio_path_str,
                    "actual_credits": actual_credits,
                },
                ctx=ctx,
                stage=JobStage.CAS_COMMITTED,
            )

            committed_artifact: dict[str, Any] = {
                **base_artifact,
                "status": JobStage.CAS_COMMITTED.value,
                "credits_spent": actual_credits,
                "audio_path": audio_path_str,
                "alignment": alignment_dict,
            }
            req_id = str(extra_meta.get("request_id") or "").strip()
            if req_id:
                committed_artifact["request_id"] = req_id
            if resolved_out_fmt:
                committed_artifact["output_format"] = resolved_out_fmt
            for passthrough_key in ("sample_rate_hz", "channels", "phoneme_timings"):
                if extra_meta.get(passthrough_key) is not None:
                    committed_artifact[passthrough_key] = extra_meta[passthrough_key]
            return committed_artifact, False, actual_credits

    async def _run_lint_and_preflight_phase(
        self,
        ctx: _RunContext,
        *,
        synthesizer: Callable[..., Any] | None = None,
    ) -> _PreflightState:
        """Phase 1: Load context, lint, build semantic blocks, enforce budget & media guards."""
        raw_spec, brand_kit, ad_campaign = await asyncio.to_thread(
            self._load_raw_project_context, ctx.project_id
        )
        campaign_eval_now = datetime.now(UTC)
        spec_base = resolve_effective_spec(raw_spec, brand_kit)
        approval_safe_area = resolve_safe_area_rect(
            spec_base, safe_zones_path=self.container.safe_zones_path()
        )
        raw_spec_digest = _compute_hero_approval_digest(
            raw_spec,
            brand_kit=brand_kit,
            ad_campaign=ad_campaign,
            safe_area=approval_safe_area,
            now=campaign_eval_now,
        )
        spec = _apply_aspect_ratio_override(spec_base, ctx.opts.aspect_ratio)
        self._record_event(
            ctx.job_id,
            "pipeline_started",
            stage=JobStage.DRAFT.value,
            run_events=ctx.run_events,
            project_id=ctx.project_id,
            dry_run=ctx.opts.dry_run,
            expected_max_credits=ctx.opts.expected_max_credits,
        )

        # Resolve optional VideoGen shot_manifest / video_gen_manifest early so we know which
        # video_plate beats will be materialized during this run (using validated/trimmed IDs).
        raw_vg_manifest, vg_manifest_path = self._resolve_video_gen_manifest_input(spec)
        vg_manifest_base_dir: Path | None = (
            vg_manifest_path.parent if vg_manifest_path is not None else None
        )
        vg_manifest_base_dir_stat: tuple[int, int] | None = None
        if vg_manifest_base_dir is not None:
            with contextlib.suppress(OSError):
                st_vg_base = vg_manifest_base_dir.stat()
                vg_manifest_base_dir_stat = (st_vg_base.st_dev, st_vg_base.st_ino)
        vg_shot_ids: set[str] = set()
        vg_shot_planned_dur_ms: dict[str, int] = {}
        if isinstance(raw_vg_manifest, Mapping):
            from persiancraft.providers.render.plate_mux import validate_shot_manifest

            try:
                validated_early_vg = await asyncio.to_thread(
                    validate_shot_manifest, raw_vg_manifest, base_dir=vg_manifest_base_dir
                )
            except (ValueError, SecurityViolationError):
                validated_early_vg = None
            if validated_early_vg is not None:
                vg_fps = int(validated_early_vg["fps"])
                for s_item in validated_early_vg["shots"]:
                    sid = str(s_item["id"])
                    vg_shot_ids.add(sid)
                    n_frames = max(1, round(float(s_item["duration_s"]) * vg_fps))
                    vg_shot_planned_dur_ms[sid] = int(round((n_frames / vg_fps) * 1000.0))
            elif isinstance(raw_vg_manifest.get("shots"), Sequence):
                raw_fps = raw_vg_manifest.get("fps")
                parsed_fps = (
                    int(raw_fps)
                    if isinstance(raw_fps, int) and not isinstance(raw_fps, bool) and raw_fps > 0
                    else None
                )
                for s_item in raw_vg_manifest["shots"]:
                    if isinstance(s_item, Mapping) and s_item.get("id"):
                        trimmed_sid = str(s_item["id"]).strip()
                        if trimmed_sid:
                            vg_shot_ids.add(trimmed_sid)
                            raw_dur = s_item.get("duration_s")
                            if (
                                parsed_fps is not None
                                and isinstance(raw_dur, (int, float))
                                and not isinstance(raw_dur, bool)
                                and math.isfinite(float(raw_dur))
                                and float(raw_dur) > 0
                            ):
                                n_frames = max(1, round(float(raw_dur) * parsed_fps))
                                vg_shot_planned_dur_ms[trimmed_sid] = int(
                                    round((n_frames / parsed_fps) * 1000.0)
                                )

        # Validate video_plate beats pre-TTS on ALL live runs (execute_render=False or True)
        # across ALL video_plate beats (deferring ONLY file-existence/duration checks for
        # generated-plate beats), BEFORE split-worker or local FFmpeg/Chrome healthchecks.
        # Hybrid specs validate ONLY their video_plate beats so a Short can mix AI VideoGen
        # plates, 2D CDP & 3D cutaways.
        plate_beats_spec = [b for b in spec.beats if b.visual_mode == "video_plate"]
        cdp_beats_spec = [b for b in spec.beats if b.visual_mode != "video_plate"]
        has_video_plate_spec = bool(plate_beats_spec)
        is_hybrid_spec = bool(plate_beats_spec and cdp_beats_spec)
        resolved_plate_hud_mode: str | None = None
        if not ctx.opts.dry_run and has_video_plate_spec:
            from persiancraft.providers.render import cdp_ffmpeg

            all_plate_beats = [b.model_dump() for b in plate_beats_spec]
            static_plate_beats = [
                b for b in all_plate_beats if str(b.get("id") or "") not in vg_shot_ids
            ]
            preflight_layers: list[dict[str, Any]] = []
            with contextlib.suppress(Exception):
                vp_graph = await asyncio.to_thread(
                    self.container.compositor.compile,
                    spec,
                    brand_kit=brand_kit,
                    ad_campaign=ad_campaign,
                    safe_zones_path=self.container.safe_zones_path(),
                    now=campaign_eval_now,
                )
                raw_pf_layers = [layer.model_dump() for layer in vp_graph.layers]
                if is_hybrid_spec:
                    pf_plate_windows: list[tuple[int, int]] = []
                    pf_cursor = 0
                    for b_item in spec.beats:
                        b_dur_pf = max(1, int(b_item.target_duration_ms))
                        if b_item.visual_mode == "video_plate":
                            pf_plate_windows.append((pf_cursor, pf_cursor + b_dur_pf))
                        pf_cursor += b_dur_pf
                    pf_total_ms = max(1, pf_cursor)
                    for ly in raw_pf_layers:
                        is_br_ly, _is_req_ly = cdp_ffmpeg._inspect_browser_only_overlays([ly])
                        if is_br_ly and not any(
                            _layer_overlaps_window(ly, pw_s, pw_e, pf_total_ms)
                            for pw_s, pw_e in pf_plate_windows
                        ):
                            continue
                        preflight_layers.append(ly)
                else:
                    preflight_layers = raw_pf_layers

            assets_root_vp = self.container.settings.resolved_assets_dir()

            def _validate_all_plate_beats_preflight() -> str:
                resolved_assets = Path(assets_root_vp).resolve()
                # 1. Pure-static projects validate 100% of beats in one pass.
                if static_plate_beats and not vg_shot_ids:
                    _segs, _ov, hud_m = cdp_ffmpeg.validate_video_plate_beats(
                        static_plate_beats,
                        assets_root=resolved_assets,
                        composition_layers=preflight_layers,
                        require_local_hud_runtime=ctx.opts.execute_render,
                    )
                    return str(hud_m)

                # 2. Mixed or generated-plate projects: validate static plate files & trims on
                # static beats while resolving shared HUD mode & runtime prerequisites ONCE across
                # the FULL beat list (matching cdp_ffmpeg renderer precedence).
                validator = cdp_ffmpeg.UserUploadMediaProvider()
                ffprobe_bin = shutil.which("ffprobe")
                requested_hud_mode = "auto"
                has_hud_png_overlay = False
                for beat in all_plate_beats:
                    visual_mode = str(beat.get("visual_mode") or "").strip()
                    if visual_mode != "video_plate":
                        raise cdp_ffmpeg.VideoPlateRenderError(
                            f"beat '{beat.get('id', '?')}' has visual_mode={visual_mode!r}; "
                            "all beats must use 'video_plate' for video_plate rendering",
                            code="video_plate_invalid",
                        )
                    raw_props = beat.get("scene_props")
                    props: dict[str, Any] = raw_props if isinstance(raw_props, dict) else {}
                    if props.get("hud_mode"):
                        requested_hud_mode = str(props["hud_mode"])
                    beat_id_str = str(beat.get("id") or "")
                    in_ms = (
                        cdp_ffmpeg._coerce_non_neg_ms(props["plate_in_ms"], "plate_in_ms")
                        if props.get("plate_in_ms") is not None
                        else 0
                    )
                    out_ms: int | None = None
                    if props.get("plate_out_ms") is not None:
                        out_ms = cdp_ffmpeg._coerce_non_neg_ms(
                            props["plate_out_ms"], "plate_out_ms"
                        )
                        if out_ms <= in_ms:
                            beat_id = beat.get("id", "?")
                            raise cdp_ffmpeg.VideoPlateRenderError(
                                f"beat '{beat_id}' plate_out_ms ({out_ms}) must be > "
                                f"plate_in_ms ({in_ms})",
                                code="video_plate_invalid",
                            )
                    loop_flag = bool(props.get("plate_loop", True))
                    if beat_id_str not in vg_shot_ids:
                        raw_refs = beat.get("asset_refs")
                        asset_refs: list[Any] = raw_refs if isinstance(raw_refs, list) else []
                        raw_plate = props.get("video_plate_url") or (
                            asset_refs[0] if asset_refs else None
                        )
                        plate_path = cdp_ffmpeg._resolve_and_validate_plate_asset(
                            raw_plate,
                            assets_root=resolved_assets,
                            validator=validator,
                            allowed_exts=cdp_ffmpeg._PLATE_ALLOWED_EXTS,
                            label=f"beat '{beat.get('id', '?')}' video_plate_url",
                        )
                        if (
                            in_ms > 0
                            and (not loop_flag or out_ms is not None)
                            and ffprobe_bin is not None
                            and plate_path.suffix.lower() not in cdp_ffmpeg._PREVIEW_IMAGE_EXTS
                        ):
                            src_dur_ms = cdp_ffmpeg._probe_media_duration_ms(
                                plate_path, ffprobe_bin
                            )
                            if src_dur_ms is not None and in_ms >= src_dur_ms:
                                raise cdp_ffmpeg.VideoPlateRenderError(
                                    f"beat '{beat.get('id', '?')}' plate_in_ms ({in_ms}) >= "
                                    f"source duration ({src_dur_ms}ms)",
                                    code="video_plate_invalid",
                                )
                    else:
                        planned_dur_ms = vg_shot_planned_dur_ms.get(beat_id_str)
                        if (
                            in_ms > 0
                            and (not loop_flag or out_ms is not None)
                            and planned_dur_ms is not None
                            and in_ms >= planned_dur_ms
                        ):
                            raise cdp_ffmpeg.VideoPlateRenderError(
                                f"beat '{beat.get('id', '?')}' plate_in_ms ({in_ms}) >= "
                                f"planned generated plate duration ({planned_dur_ms}ms)",
                                code="video_plate_invalid",
                            )
                    if props.get("hud_png_ref") is not None:
                        cdp_ffmpeg._resolve_and_validate_plate_asset(
                            props["hud_png_ref"],
                            assets_root=resolved_assets,
                            validator=validator,
                            allowed_exts=cdp_ffmpeg._HUD_PNG_ALLOWED_EXTS,
                            label=f"beat '{beat.get('id', '?')}' hud_png_ref",
                        )
                        has_hud_png_overlay = True

                has_browser_only_overlay = False
                has_required_custom_html = False
                for layer in preflight_layers:
                    if not isinstance(layer, dict) or not bool(layer.get("enabled", True)):
                        continue
                    layer_id = str(layer.get("id") or "")
                    layer_type = str(layer.get("layer_type") or layer.get("type") or "")
                    if layer_id == "system_rtl_captions" or layer_type == "system_rtl_captions":
                        continue
                    raw_img = (
                        layer.get("image_path")
                        or layer.get("asset_path")
                        or layer.get("asset_ref")
                        or layer.get("png_path")
                        or layer.get("src")
                    )
                    if isinstance(raw_img, str) and raw_img.strip():
                        cdp_ffmpeg._resolve_and_validate_plate_asset(
                            raw_img,
                            assets_root=resolved_assets,
                            validator=validator,
                            allowed_exts=cdp_ffmpeg._HUD_PNG_ALLOWED_EXTS,
                            label=f"overlay layer '{layer_id or layer_type}' image",
                        )
                        has_hud_png_overlay = True
                    else:
                        if cdp_ffmpeg._is_assetless_qr_promo_layer(layer):
                            raise cdp_ffmpeg.VideoPlateRenderError(
                                "Assetless qr_promo layer requires a pre-rendered QR PNG image "
                                "asset (browser HUD does not encode scannable QR codes)",
                                code="video_plate_invalid",
                            )
                        is_br_ly, is_req_ly = cdp_ffmpeg._inspect_browser_only_overlays([layer])
                        if is_br_ly:
                            has_browser_only_overlay = True
                            if is_req_ly:
                                has_required_custom_html = True

                req_norm = str(requested_hud_mode or "auto").strip().lower()
                if ctx.opts.execute_render:
                    needs_chrome_probe = req_norm == "cdp_transparent" or (
                        req_norm == "auto" and has_browser_only_overlay
                    )
                    chrome_ok = (
                        cdp_ffmpeg.resolve_chrome_binary() is not None
                        if needs_chrome_probe
                        else False
                    )
                    full_hud_mode = str(
                        cdp_ffmpeg.resolve_hud_mode(
                            req_norm,
                            pictex_available=has_hud_png_overlay,
                            chrome_available=chrome_ok,
                            has_browser_only_overlays=has_browser_only_overlay,
                        )
                    )
                else:
                    full_hud_mode = str(
                        cdp_ffmpeg.resolve_hud_mode(
                            req_norm,
                            pictex_available=has_hud_png_overlay,
                            chrome_available=(
                                (req_norm == "cdp_transparent") or has_browser_only_overlay
                            ),
                            has_browser_only_overlays=has_browser_only_overlay,
                        )
                    )
                if has_required_custom_html and full_hud_mode != "cdp_transparent":
                    raise cdp_ffmpeg.VideoPlateRenderError(
                        "Required custom_html overlay layer requires cdp_transparent "
                        "(Chromium/Chrome)",
                        code="video_plate_invalid",
                    )
                return full_hud_mode

            try:
                resolved_plate_hud_mode = await asyncio.to_thread(
                    _validate_all_plate_beats_preflight
                )
            except cdp_ffmpeg.VideoPlateRenderError as exc:
                await self._checkpoint_stage(
                    ctx,
                    "render_preflight",
                    JobStage.FAILED,
                    "render_preflight_rejected",
                    {"reason": exc.code, "error": str(exc)},
                )
                raise PipelineExecutionError(
                    str(exc),
                    status_code=422,
                    code=exc.code,
                ) from exc

        # Fail fast BEFORE paid TTS synthesis when live rendering or in-process VideoGen plate
        # materialization/normalization is requested on a split API node, or when render
        # prerequisites (Chromium/Node/FFmpeg/cdp_pipe.mjs) are missing.
        if not ctx.opts.dry_run and self.container.settings.split_render_worker:
            if ctx.opts.execute_render:
                msg = (
                    "In-process live render (execute_render=True) is blocked when "
                    "split_render_worker=True; run live rendering on the dedicated "
                    "persiancraft-render worker"
                )
                await self._checkpoint_stage(
                    ctx,
                    "render_preflight",
                    JobStage.FAILED,
                    "render_preflight_rejected",
                    {"reason": "split_render_worker_required"},
                )
                raise PipelineExecutionError(
                    msg,
                    status_code=409,
                    code="split_render_worker_required",
                    details={"split_render_worker": True},
                )
            if raw_vg_manifest is not None:
                msg = (
                    "In-process VideoGen plate materialization/normalization is blocked when "
                    "split_render_worker=True; materialize plates on a render-capable host via "
                    "`persiancraft materialize-plates <manifest.json> --project <project_id> "
                    "--output-dir <assets_dir>/plates/<project_id>`, set each beat's "
                    "`scene_props.video_plate_url` to `plates/<project_id>/<beat_id>.mp4`, set "
                    "`disclosure.realistic_synthetic_visuals=true` when attaching cloud-generated "
                    "plates, and remove `shot_manifest` / `video_gen_manifest` before retrying"
                )
                await self._checkpoint_stage(
                    ctx,
                    "render_preflight",
                    JobStage.FAILED,
                    "render_preflight_rejected",
                    {
                        "reason": "split_render_worker_required",
                        "video_gen_manifest": True,
                    },
                )
                raise PipelineExecutionError(
                    msg,
                    status_code=409,
                    code="split_render_worker_required",
                    details={"split_render_worker": True, "video_gen_manifest": True},
                )

        if not ctx.opts.dry_run and ctx.opts.execute_render:

            required_render_fns: tuple[str, ...] = (
                ("execute_render_bundle", "execute_video_plate_render")
                if is_hybrid_spec
                else (
                    ("execute_video_plate_render",)
                    if has_video_plate_spec
                    else ("execute_render_bundle",)
                )
            )
            render_plugin: Any = self.container.registry.resolve(PluginKind.RENDER)
            for req_render_fn in required_render_fns:
                if not callable(getattr(render_plugin, req_render_fn, None)):
                    await self._checkpoint_stage(
                        ctx,
                        "render_preflight",
                        JobStage.FAILED,
                        "render_preflight_rejected",
                        {
                            "reason": "live_render_unavailable",
                            "render_plugin": render_plugin.manifest.id,
                        },
                    )
                    raise PipelineExecutionError(
                        f"Active render plugin '{render_plugin.manifest.id}' does not expose "
                        f"live {req_render_fn}()",
                        status_code=400,
                        code="live_render_unavailable",
                    )

            health_fn = getattr(render_plugin, "healthcheck", None)
            if callable(health_fn):
                health = await asyncio.to_thread(health_fn)
                needs_full_cdp = (
                    (not has_video_plate_spec)
                    or is_hybrid_spec
                    or (resolved_plate_hud_mode == "cdp_transparent")
                )
                ready_key = "live_render_ready" if needs_full_cdp else "ffmpeg_available"
                if isinstance(health, dict) and not bool(
                    health.get(ready_key, health.get("ok", False))
                ):
                    await self._checkpoint_stage(
                        ctx,
                        "render_preflight",
                        JobStage.FAILED,
                        "render_preflight_rejected",
                        {
                            "reason": "render_prerequisites_missing",
                            "render_plugin": render_plugin.manifest.id,
                            "health": health,
                        },
                    )
                    raise PipelineExecutionError(
                        f"Live render prerequisites are missing for '{render_plugin.manifest.id}' "
                        "(Chromium, Node.js, FFmpeg, or cdp_pipe.mjs unavailable)",
                        status_code=503,
                        code="render_prerequisites_missing",
                        details={
                            "render_plugin": render_plugin.manifest.id,
                            "health": health,
                        },
                    )
        await self._emit_hook(
            HookEvent.BEFORE_SCRIPT_LOCK,
            {
                "dry_run": ctx.opts.dry_run,
                "beat_count": len(spec.beats),
                "title": spec.project_meta.title,
            },
            ctx=ctx,
            stage=JobStage.DRAFT,
        )

        linter_report = await asyncio.to_thread(
            _call_with_supported_kwargs,
            self.container.linter.lint,
            spec,
            brand_kit=brand_kit,
            ad_campaign=ad_campaign,
            safe_zones_path=self.container.safe_zones_path(),
            config_dir=self.container.settings.resolved_config_dir(),
            now=campaign_eval_now,
            live_run=not ctx.opts.dry_run,
            enforce_commercial_licenses=not bool(self.container.settings.unrestricted_licenses),
        )
        if not linter_report.passed:
            error_issues = [i for i in linter_report.issues if i.severity == "ERROR"]
            error_rules = [i.rule_id for i in error_issues]
            await self._checkpoint_stage(
                ctx,
                "script_lock",
                JobStage.FAILED,
                "script_lock_failed",
                {
                    "reason": "linter_failed",
                    "error_rules": error_rules,
                    "error_count": linter_report.error_count,
                },
            )
            raise PipelineExecutionError(
                f"Project linter failed before script lock: {', '.join(error_rules)}",
                status_code=422,
                code="linter_failed",
                details={
                    "error_rules": error_rules,
                    "issues": [i.model_dump() for i in error_issues],
                },
            )

        await self._checkpoint_stage(
            ctx,
            "script_lock",
            JobStage.SCRIPT_LOCKED,
            "script_locked",
            {
                "qa_passed": True,
                "warn_count": linter_report.warn_count,
                "rules_evaluated": linter_report.metrics.get("rules_evaluated", 16),
            },
        )

        # Phase 1 Cost-Gated Contract Preflight (BEFORE reserving credits or calling Beat 0):
        # 1) Compile preflight composition graph
        # 2) Validate RenderBackend does not emit forbidden `-use_editlist`
        # 3) Verify publish-sheet export provider is enabled
        # 4) Run QA critic contract evaluation (fail fast on live runs at 0 credits)
        preflight_graph = await asyncio.to_thread(
            self.container.compositor.compile,
            spec,
            brand_kit=brand_kit,
            ad_campaign=ad_campaign,
            safe_zones_path=self.container.safe_zones_path(),
            now=campaign_eval_now,
        )
        preflight_render_plugin: Any = self.container.registry.resolve(PluginKind.RENDER)
        preflight_ffmpeg_args: list[str] = await asyncio.to_thread(
            _call_with_supported_kwargs,
            preflight_render_plugin.build_ffmpeg_args,
            preflight_graph,
            ctx.render_dir / "master_audio.m4a",
            ctx.render_dir / f"{ctx.project_id}.mp4",
            profile=self.container.settings.runtime_profile,
            audio_stream_copy=True,
        )
        if "-use_editlist" in preflight_ffmpeg_args:
            await self._checkpoint_stage(
                ctx,
                "render_preflight",
                JobStage.FAILED,
                "render_preflight_rejected",
                {"reason": "forbidden_ffmpeg_flag"},
            )
            raise PipelineExecutionError(
                "RenderBackend emitted forbidden -use_editlist flag",
                status_code=422,
                code="forbidden_ffmpeg_flag",
            )

        preflight_exporter = resolve_publish_sheet_exporter(self.container.registry)
        if preflight_exporter is None:
            await self._checkpoint_stage(
                ctx,
                "export_preflight",
                JobStage.FAILED,
                "export_preflight_rejected",
                {"reason": "export_provider_unavailable"},
            )
            raise PipelineExecutionError(
                "No publish-sheet export provider is enabled",
                status_code=400,
                code="export_provider_unavailable",
            )

        preflight_qa_plugin: Any = self.container.registry.resolve(PluginKind.QA_CRITIC)
        enforce_commercial_licenses = not bool(self.container.settings.unrestricted_licenses)
        preflight_qa_report = await asyncio.to_thread(
            _call_with_supported_kwargs,
            preflight_qa_plugin.evaluate,
            spec,
            preflight_graph,
            enforce_commercial_licenses=enforce_commercial_licenses,
        )
        if (
            not enforce_commercial_licenses
            and getattr(getattr(preflight_qa_plugin, "manifest", None), "id", "")
            in {"deterministic_qa_critic", "default_qa_critic"}
            and not _callable_accepts_kwarg(
                preflight_qa_plugin.evaluate, "enforce_commercial_licenses"
            )
        ):
            preflight_qa_report = _reconcile_unrestricted_qa_critic_report(preflight_qa_report)
        if not ctx.opts.dry_run and not preflight_qa_report.passed:
            qa_errors = [
                i.model_dump() for i in preflight_qa_report.issues if i.severity == "ERROR"
            ]
            await self._checkpoint_stage(
                ctx,
                "qa_preflight",
                JobStage.FAILED,
                "qa_preflight_rejected",
                {
                    "reason": "qa_critic_failed",
                    "error_count": preflight_qa_report.error_count,
                },
            )
            raise PipelineExecutionError(
                "QA critic failed before paid spend; refusing live execution",
                status_code=422,
                code="qa_critic_failed",
                details={"issues": qa_errors, "error_count": preflight_qa_report.error_count},
            )

        await asyncio.to_thread(self.container.ledger.reconcile_stale_reservations)
        raw_ext_output_format = spec.extensions.get("output_format")
        if _is_g711_output_format(
            str(raw_ext_output_format) if raw_ext_output_format is not None else None
        ):
            cleaned_g711_fmt = str(raw_ext_output_format).strip()
            await self._checkpoint_stage(
                ctx,
                "audio_preflight",
                JobStage.FAILED,
                "audio_preflight_rejected",
                {"reason": "unsupported_output_format", "output_format": cleaned_g711_fmt},
            )
            raise PipelineExecutionError(
                f"Unsupported headerless G.711 output_format override '{cleaned_g711_fmt}'; "
                "use pcm_*, opus_*, mp3_*, wav, or flac",
                status_code=422,
                code="unsupported_output_format",
                details={"output_format": cleaned_g711_fmt},
            )
        run_model_id = (spec.audio_config.model_id or "").strip()
        stitching_eligible = bool(
            ctx.opts.stitch_prosody and supports_request_stitching(run_model_id)
        )
        raw_human_mic_ref = spec.extensions.get("human_mic_path")
        if raw_human_mic_ref is None:
            raw_human_mic_ref = getattr(spec.audio_config, "human_mic_path", None)

        human_mic_whole_project = False
        text_normalizer, sanitize_for_rest = _resolve_synthesizer_text_policy(
            spec.audio_config.voice_provider,
            synthesizer,
        )
        if (
            not ctx.opts.dry_run
            and synthesizer is None
            and spec.audio_config.voice_provider == "human_deepfilter"
            and raw_human_mic_ref is not None
        ):
            try:
                resolved_mic = self._resolve_human_mic_path(spec)
            except PipelineExecutionError as exc:
                await self._checkpoint_stage(
                    ctx,
                    "audio_preflight",
                    JobStage.FAILED,
                    "audio_preflight_rejected",
                    {"reason": exc.code, "human_mic_path": str(raw_human_mic_ref)},
                )
                await self._checkpoint_stage(
                    ctx,
                    "finalize",
                    JobStage.FAILED,
                    "pipeline_failed",
                    {
                        "dry_run": ctx.opts.dry_run,
                        "qa_passed": False,
                        "disclosure_persisted": False,
                        "code": exc.code,
                    },
                )
                raise
            try:
                df_plugin_for_key = self.container.registry.get("human_deepfilter")
            except PluginNotFoundError:
                df_plugin_for_key = None
            assert resolved_mic is not None
            # Read mic bytes ONCE, derive identity from those bytes, and snapshot them for Phase 2
            # so a recording replacement after BEFORE_TTS_SPEND never corrupts the CAS key.
            snapshot_path, mic_identity, dsp_options = await asyncio.to_thread(
                self._snapshot_human_mic_for_run,
                resolved_mic,
                ctx.render_dir,
                df_plugin_for_key,
            )
            ctx.human_mic_snapshot_path = snapshot_path
            ctx.human_mic_dsp_options = dsp_options
            blocks = [
                await asyncio.to_thread(
                    build_whole_project_local_audio_block,
                    spec,
                    local_audio_identity=mic_identity,
                )
            ]
            human_mic_whole_project = True
            stitching_eligible = False
            legacy_key_map: dict[str, list[str]] = {}
        else:
            blocks = await asyncio.to_thread(
                build_semantic_audio_blocks,
                spec,
                stitch_body_context=stitching_eligible,
                hybrid_hook_body=ctx.opts.hybrid_hook_body,
                text_normalizer=text_normalizer,
                sanitize_for_rest=sanitize_for_rest,
            )
            legacy_key_map = await asyncio.to_thread(
                compute_legacy_dry_mono_cache_keys,
                spec,
                blocks,
                stitch_body_context=stitching_eligible,
                text_normalizer=text_normalizer,
                sanitize_for_rest=sanitize_for_rest,
            )

        def _resolve_cached_keys() -> set[str]:
            found: set[str] = set()
            for blk in blocks:
                if self.container.cas.has(blk.cache_key):
                    found.add(blk.cache_key)
                    continue
                for leg_key in legacy_key_map.get(blk.cache_key, ()):
                    leg_entry = self.container.cas.get_entry(leg_key)
                    if is_compatible_legacy_cas_entry(
                        leg_entry,
                        blk,
                        expected_provider=spec.audio_config.voice_provider,
                    ):
                        found.add(blk.cache_key)
                        break
            return found

        cached_keys = await asyncio.to_thread(_resolve_cached_keys)
        preflight_zero_cost_keys = set(cached_keys)
        try:
            registered_voice = self.container.registry.get(spec.audio_config.voice_provider)
        except PluginNotFoundError:
            registered_voice = None
        if registered_voice is not None and callable(
            getattr(registered_voice, "recover_history_audio", None)
        ):
            set_http_client = getattr(registered_voice, "set_http_client", None)
            resolve_hist_fn = getattr(registered_voice, "resolve_history_item_id", None)
            for blk in blocks:
                if blk.cache_key in cached_keys:
                    continue
                rec = await asyncio.to_thread(self._find_recoverable_history_step, blk.cache_key)
                if rec is None:
                    continue
                if rec.get("history_item_id"):
                    preflight_zero_cost_keys.add(blk.cache_key)
                    continue
                if not ctx.opts.dry_run and callable(resolve_hist_fn):
                    if (
                        callable(set_http_client)
                        and getattr(registered_voice, "_http_client", None) is None
                    ):
                        set_http_client(self.container.http_client)
                    raw_all = rec.get("all_attempts")
                    req_candidates = (
                        [
                            a
                            for a in reversed(raw_all)
                            if isinstance(a, dict) and a.get("request_id")
                        ]
                        if isinstance(raw_all, list) and raw_all
                        else ([rec] if rec.get("request_id") else [])
                    )
                    for req_cand in req_candidates:
                        req_id_val = str(req_cand.get("request_id") or "").strip()
                        if not req_id_val:
                            continue
                        try:
                            resolved_hid = await _call_with_supported_kwargs(
                                resolve_hist_fn,
                                req_id_val,
                                voice_id=blk.voice_id,
                                api_key=self.container.settings.get_elevenlabs_api_key(),
                            )
                        except HistoryLookupIncompleteError as inc_exc:
                            await self._checkpoint_stage(
                                ctx,
                                "audio_preflight",
                                JobStage.FAILED,
                                "history_recovery_incomplete",
                                {
                                    "block_index": blk.block_index,
                                    "cache_key": blk.cache_key,
                                    "request_id": req_id_val,
                                    "error": str(inc_exc),
                                },
                            )
                            raise PipelineExecutionError(
                                f"History lookup incomplete for block {blk.block_index} "
                                f"(request_id={req_id_val}); refusing to re-bill synthesis: "
                                f"{inc_exc}",
                                status_code=503,
                                code="history_recovery_incomplete",
                                details={
                                    "block_index": blk.block_index,
                                    "request_id": req_id_val,
                                },
                            ) from inc_exc
                        except Exception as res_exc:
                            logger.warning(
                                "Preflight history ID resolution failed for block %s (req=%s): %s",
                                blk.block_index,
                                req_id_val,
                                res_exc,
                            )
                            continue
                        cleaned_hid = str(resolved_hid or "").strip()
                        if cleaned_hid:
                            await _run_in_thread_held_until_settled(
                                self._persist_recovery_record,
                                blk.cache_key,
                                {
                                    "cache_key": blk.cache_key,
                                    **req_cand,
                                    "history_item_id": cleaned_hid,
                                },
                            )
                            preflight_zero_cost_keys.add(blk.cache_key)
                            break
        if (
            human_mic_whole_project
            or (
                spec.audio_config.voice_provider == "human_deepfilter"
                and raw_human_mic_ref is not None
            )
            or self._is_zero_credit_local_voice(registered_voice)
        ):
            preflight_zero_cost_keys.update(b.cache_key for b in blocks)
        billable_blocks = prepare_billable_audio_blocks(
            blocks,
            voice_provider=spec.audio_config.voice_provider,
            text_normalizer=text_normalizer,
            sanitize_for_rest=sanitize_for_rest,
        )
        preflight = await asyncio.to_thread(
            self.container.ledger.estimate_project_preflight,
            billable_blocks,
            preflight_zero_cost_keys,
            promo_mult=ctx.opts.promo_mult,
            project_id=ctx.project_id,
        )
        audio_uncached_credits = int(preflight["total_estimated_credits"])

        # Phase 1 VideoGen Preflight: validate ALL VideoGen beats + check VideoGen caps
        # BEFORE reserving any credits or dispatching Beat 0 to ElevenLabs or VideoGen.
        allow_legacy_cas_regeneration = False
        if "allow_legacy_cas_regeneration" in spec.extensions:
            raw_allow_legacy = spec.extensions["allow_legacy_cas_regeneration"]
            if not isinstance(raw_allow_legacy, bool):
                await self._checkpoint_stage(
                    ctx,
                    "videogen_preflight",
                    JobStage.FAILED,
                    "videogen_preflight_rejected",
                    {
                        "reason": "invalid_allow_legacy_cas_regeneration",
                        "extension": "allow_legacy_cas_regeneration",
                        "value_type": type(raw_allow_legacy).__name__,
                    },
                )
                raise PipelineExecutionError(
                    "spec.extensions.allow_legacy_cas_regeneration must be a boolean "
                    "(true or false)",
                    status_code=422,
                    code="videogen_preflight_invalid",
                    details={
                        "extension": "allow_legacy_cas_regeneration",
                        "value_type": type(raw_allow_legacy).__name__,
                    },
                )
            allow_legacy_cas_regeneration = raw_allow_legacy

        validated_vg_manifest: dict[str, Any] | None = None
        vg_credits_estimated = 0
        vg_plan_summary: dict[str, Any] | None = None
        vg_local_input_stats: dict[Path, tuple[int, int, str]] = {}
        if raw_vg_manifest is not None:
            (
                validated_vg_manifest,
                vg_credits_estimated,
                vg_plan_summary,
                vg_local_input_stats,
            ) = await self._preflight_video_gen_manifest(
                ctx,
                raw_vg_manifest,
                vg_manifest_path,
                manifest_base_dir=vg_manifest_base_dir,
                allow_legacy_cas_regeneration=allow_legacy_cas_regeneration,
                video_gen_run_qa=bool(spec.extensions.get("video_gen_run_qa", True)),
            )

        uncached_credits = audio_uncached_credits + vg_credits_estimated

        if not ctx.opts.dry_run and uncached_credits > ctx.opts.expected_max_credits:
            msg = (
                f"Estimated credits ({uncached_credits}) exceed operator "
                f"expected_max_credits ({ctx.opts.expected_max_credits})"
            )
            budget_details = {
                "credits_estimated": uncached_credits,
                "audio_credits_estimated": audio_uncached_credits,
                "video_credits_estimated": vg_credits_estimated,
                "expected_max_credits": ctx.opts.expected_max_credits,
            }
            await self._checkpoint_stage(
                ctx,
                "budget_guard",
                JobStage.FAILED,
                "budget_guard_rejected",
                {"reason": "expected_max_credits_exceeded", **budget_details},
            )
            raise PipelineExecutionError(
                msg,
                status_code=409,
                code="expected_max_credits_exceeded",
                details=budget_details,
            )

        if not ctx.opts.dry_run and not preflight["can_proceed"]:
            reasons = list(preflight.get("reasons") or [])
            if preflight.get("kill_switch_active") and preflight.get("uncached_count", 0) > 0:
                exc_ks = KillSwitchActiveError(
                    "Synthesis kill-switch is active; refusing to reserve credits"
                )
                await self._checkpoint_stage(
                    ctx,
                    "preflight",
                    JobStage.FAILED,
                    "credit_governor_rejected",
                    {"reason": "kill_switch_active", "reasons": reasons},
                    error_type=type(exc_ks).__name__,
                    error=str(exc_ks),
                )
                raise exc_ks
            msg = f"Preflight rejected: {'; '.join(reasons) or 'quota cap exceeded'}"
            await self._checkpoint_stage(
                ctx,
                "preflight",
                JobStage.FAILED,
                "preflight_rejected",
                {"reason": "preflight_rejected", "reasons": reasons},
            )
            raise PipelineExecutionError(
                msg, status_code=409, code="preflight_rejected", details={"reasons": reasons}
            )

        # Domain 8 (pre-TTS): Validate bgm_id and sfx_id references BEFORE any paid TTS spend.
        await self._validate_audio_assets_preflight(
            ctx,
            spec,
            require_files=bool((not ctx.opts.dry_run) and ctx.opts.execute_render),
        )
        all_mic_cached = bool(
            human_mic_whole_project and blocks and all(b.cache_key in cached_keys for b in blocks)
        )
        await self._validate_human_mic_preflight(
            ctx,
            spec,
            skip_bin_check=all_mic_cached,
        )

        # Contract 4 (pre-TTS): Validate media assets BEFORE paid cloud TTS.
        try:
            media_plugins_used, media_validations = await asyncio.to_thread(
                self._validate_media_assets, spec
            )
        except PolicyViolationError as exc:
            await self._checkpoint_stage(
                ctx,
                "media_ready",
                JobStage.FAILED,
                "policy_violation_rejected",
                {"reason": exc.code, **exc.details},
            )
            await self._checkpoint_stage(
                ctx,
                "finalize",
                JobStage.FAILED,
                "pipeline_failed",
                {
                    "dry_run": ctx.opts.dry_run,
                    "qa_passed": False,
                    "disclosure_persisted": False,
                    "code": exc.code,
                    **exc.details,
                },
            )
            raise
        invalid_media = [item for item in media_validations if item.get("valid") is False]
        if invalid_media:
            await self._checkpoint_stage(
                ctx,
                "media_ready",
                JobStage.FAILED,
                "media_validation_failed",
                {
                    "reason": "media_validation_failed",
                    "invalid_count": len(invalid_media),
                    "invalid_assets": invalid_media,
                },
            )
            raise PipelineExecutionError(
                f"Media asset validation failed for {len(invalid_media)} asset(s)",
                status_code=422,
                code="media_validation_failed",
                details={"invalid_assets": invalid_media},
            )

        await self._checkpoint_stage(
            ctx,
            "media_ready",
            JobStage.MEDIA_READY,
            "media_ready",
            {
                "media_plugins": media_plugins_used,
                "validated_assets": len(media_validations),
            },
        )

        # Resolve required still matting BEFORE paid TTS so missing runtime fails at 0 credits.
        try:
            spec, matting_results = await self._resolve_beat_still_matting(ctx, spec)
        except PipelineExecutionError as exc:
            await self._checkpoint_stage(
                ctx,
                "still_matting",
                JobStage.FAILED,
                "still_matting_failed",
                {"reason": exc.code, "error": str(exc), **exc.details},
            )
            raise

        return _PreflightState(
            spec=spec,
            raw_spec_digest=raw_spec_digest,
            brand_kit=brand_kit,
            ad_campaign=ad_campaign,
            linter_report=linter_report,
            stitching_eligible=stitching_eligible,
            blocks=blocks,
            cached_keys=cached_keys,
            uncached_credits=uncached_credits,
            media_plugins_used=media_plugins_used,
            media_validations=media_validations,
            matting_results=matting_results,
            human_mic_whole_project=human_mic_whole_project,
            legacy_key_map=legacy_key_map,
            video_gen_manifest=validated_vg_manifest,
            video_gen_manifest_path=vg_manifest_path,
            video_gen_manifest_base_dir=vg_manifest_base_dir,
            video_gen_manifest_base_dir_stat=vg_manifest_base_dir_stat,
            video_gen_local_input_stats=vg_local_input_stats,
            video_gen_credits_estimated=vg_credits_estimated,
            video_gen_plan_summary=vg_plan_summary,
            allow_legacy_cas_regeneration=allow_legacy_cas_regeneration,
            campaign_eval_now=campaign_eval_now,
        )

    async def _run_tts_phase(
        self,
        ctx: _RunContext,
        preflight: _PreflightState,
        *,
        synthesizer: Callable[..., Any] | None,
    ) -> _TtsPhaseState:
        """Phase 2: Parallel or stitched TTS synthesis with CAS hit/commit accounting."""
        hero_gate_required = bool(
            ctx.opts.require_hero_approval
            or preflight.spec.extensions.get("require_hero_approval")
        )
        persisted_approved = bool(preflight.spec.extensions.get("hero_approved"))
        if persisted_approved:
            stored_digest = preflight.spec.extensions.get("hero_approved_digest")
            if (
                isinstance(stored_digest, str)
                and stored_digest.strip()
                and stored_digest.strip() != preflight.raw_spec_digest
            ):
                persisted_approved = False
        hero_already_approved = bool(ctx.opts.hero_approved or persisted_approved)
        hook_payload = await self._emit_hook(
            HookEvent.BEFORE_TTS_SPEND,
            {
                "dry_run": ctx.opts.dry_run,
                "blocks_total": len(preflight.blocks),
                "blocks_cached": len(preflight.cached_keys),
                "credits_estimated": preflight.uncached_credits,
                "expected_max_credits": ctx.opts.expected_max_credits,
                "require_hero_approval": hero_gate_required,
                "hero_approved": hero_already_approved,
            },
            ctx=ctx,
            stage=JobStage.SCRIPT_LOCKED,
        )

        effective_hero_required = hero_gate_required or bool(
            hook_payload.get("require_hero_approval")
        )
        effective_hero_approved = hero_already_approved or bool(
            hook_payload.get("hero_approved")
        )
        if not ctx.opts.dry_run and effective_hero_required and not effective_hero_approved:
            gate_details: dict[str, Any] = {
                "project_id": ctx.project_id,
                "job_id": ctx.job_id,
                "credits_spent": 0,
                "uncached_credits": preflight.uncached_credits,
            }
            await self._checkpoint_stage(
                ctx,
                "hero_approval_gate",
                JobStage.FAILED,
                "hero_approval_required",
                {
                    "reason": "hero_approval_required",
                    "project_id": ctx.project_id,
                    "credits_spent": 0,
                    "uncached_credits": preflight.uncached_credits,
                },
            )
            raise PipelineExecutionError(
                "Hero contact-sheet approval is required before live TTS spend: render the "
                "hero contact sheet, review it, record approval with its contact_sheet_path "
                "(MCP: approve_and_render(approve_hero=true, contact_sheet_path=...)), then "
                "re-run.",
                status_code=412,
                code="hero_approval_required",
                details=gate_details,
            )

        voice_provider = self.container.registry.resolve(
            PluginKind.VOICE,
            preferred_id=preflight.spec.audio_config.voice_provider or None,
            strict=True,
        )
        default_ext = _sanitize_cas_ext(
            str(preflight.spec.extensions.get("output_format", "flac"))
        )

        block_results: list[tuple[dict[str, Any], bool, int]] = []
        cancel_event = threading.Event()
        first_error: list[Exception] = []
        if (not ctx.opts.dry_run) and (not preflight.stitching_eligible):
            tasks = [
                asyncio.create_task(
                    self._process_audio_block(
                        ctx=ctx,
                        block=block,
                        spec=preflight.spec,
                        voice_provider=voice_provider,
                        default_ext=default_ext,
                        synthesizer=synthesizer,
                        previous_request_ids=None,
                        cancel_event=cancel_event,
                        first_error=first_error,
                        legacy_cache_keys=preflight.legacy_key_map.get(block.cache_key),
                    )
                )
                for block in preflight.blocks
            ]
            try:
                block_results = list(await asyncio.gather(*tasks))
            except BaseException as exc:
                cancel_event.set()
                for task in tasks:
                    if not task.done():
                        task.cancel()
                outcomes = await _await_uninterruptibly(
                    asyncio.gather(*tasks, return_exceptions=True)
                )
                if isinstance(exc, _PreDispatchCancelError):
                    for item in outcomes:
                        if isinstance(item, Exception):
                            raise item from None
                    if first_error:
                        raise first_error[0] from None
                raise
        else:
            body_request_ids: list[str] = []
            try:
                for block in preflight.blocks:
                    prev_ids: list[str] | None = (
                        list(body_request_ids[-3:])
                        if (
                            not ctx.opts.dry_run
                            and preflight.stitching_eligible
                            and not block.is_hook_block
                            and body_request_ids
                        )
                        else None
                    )
                    res = await self._process_audio_block(
                        ctx=ctx,
                        block=block,
                        spec=preflight.spec,
                        voice_provider=voice_provider,
                        default_ext=default_ext,
                        synthesizer=synthesizer,
                        previous_request_ids=prev_ids,
                        cancel_event=cancel_event,
                        legacy_cache_keys=preflight.legacy_key_map.get(block.cache_key),
                    )
                    block_results.append(res)
                    # Keep Hook block strictly isolated; chain Body request_ids only.
                    if preflight.stitching_eligible and not block.is_hook_block:
                        block_req_id = str(res[0].get("request_id") or "").strip()
                        if block_req_id:
                            body_request_ids.append(block_req_id)
            except BaseException:
                cancel_event.set()
                raise

        block_artifacts: list[dict[str, Any]] = []
        blocks_cached = 0
        blocks_synthesized = 0
        credits_spent = 0
        for artifact, was_cached, block_spent in block_results:
            block_artifacts.append(artifact)
            if was_cached:
                blocks_cached += 1
            elif not ctx.opts.dry_run:
                blocks_synthesized += 1
                credits_spent += block_spent

        return _TtsPhaseState(
            voice_provider=voice_provider,
            block_artifacts=block_artifacts,
            blocks_cached=blocks_cached,
            blocks_synthesized=blocks_synthesized,
            credits_spent=credits_spent,
        )

    def _execute_hybrid_render(
        self,
        render_plugin: Any,
        render_bundle: dict[str, Any],
        output_video_path: Path,
        *,
        render_dir: Path,
        audio_path: Path | None,
        assets_root: Path,
        profile: str,
        audio_stream_copy: bool,
        render_tier: str | None = None,
    ) -> dict[str, Any]:
        """Assemble mixed video_plate + 2D CDP Shorts via Pattern A or Pattern B."""
        from persiancraft.providers.render import cdp_ffmpeg as cdp_mod

        timed_beats = list(render_bundle.get("beats") or [])
        runs = _partition_hybrid_beat_runs(timed_beats)
        if not runs:
            raise RuntimeError("Hybrid render bundle contains no beats")

        raw_rp = render_bundle.get("render_profile")
        render_profile = (
            RenderProfileSpec.model_validate(raw_rp)
            if isinstance(raw_rp, Mapping)
            else RenderProfileSpec()
        )
        pattern = _select_hybrid_assembly_pattern(
            runs,
            render_profile=render_profile,
            render_bundle=render_bundle,
        )

        canvas = render_bundle.get("canvas") or render_bundle.get("composition_graph") or {}
        src_width = int(canvas.get("width") or 1080)
        src_height = int(canvas.get("height") or 1920)
        src_fps = int(canvas.get("fps") or 30)
        validated_tier = cdp_mod.validate_render_tier(render_tier)
        width, height, fps = cdp_mod.resolve_render_tier_canvas(
            src_width, src_height, src_fps, validated_tier
        )
        render_dir.mkdir(parents=True, exist_ok=True)
        resolved_assets = Path(assets_root).resolve()
        hybrid_allowed_roots: list[Path] = [
            render_dir.resolve(),
            resolved_assets,
            output_video_path.resolve().parent,
        ]
        if audio_path is not None:
            hybrid_allowed_roots.append(Path(audio_path).resolve().parent)

        with tempfile.TemporaryDirectory(prefix="pc_hybrid_", dir=render_dir) as tmp:
            hybrid_dir = Path(tmp)
            captions_disabled = render_profile.caption_mode == "none"

            def _render_cdp_run(
                run: dict[str, Any],
                *,
                suppress_captions: bool,
                overlap_tail_ms: int = 0,
                suppress_layer_ids: frozenset[str] | None = None,
                target_frames: int | None = None,
                clear_timeline_words: bool = False,
            ) -> Path:
                seg_bundle = _build_hybrid_segment_sub_bundle(
                    render_bundle,
                    run,
                    suppress_captions=suppress_captions,
                    overlap_tail_ms=overlap_tail_ms,
                    suppress_layer_ids=suppress_layer_ids,
                    target_frames=target_frames,
                    clear_timeline_words=clear_timeline_words,
                    effective_fps=fps,
                )
                seg_mp4 = hybrid_dir / f"seg_{run['index']:02d}_cdp.mp4"
                seg_json = hybrid_dir / f"seg_{run['index']:02d}_cdp.bundle.json"
                _call_with_supported_kwargs(
                    render_plugin.execute_render_bundle,
                    seg_bundle,
                    seg_mp4,
                    bundle_path=seg_json,
                    audio_path=None,
                    assets_root=resolved_assets,
                    profile=profile,
                    audio_stream_copy=False,
                    no_audio=True,
                    **({"render_tier": render_tier} if render_tier is not None else {}),
                )
                if not seg_mp4.is_file() or seg_mp4.stat().st_size <= 0:
                    raise RuntimeError(
                        f"Hybrid CDP segment {run['index']} produced no output MP4"
                    )
                return seg_mp4

            def _render_plate_run(
                run: dict[str, Any],
                *,
                target_frames: int | None = None,
            ) -> Path:
                seg_bundle = _build_hybrid_segment_sub_bundle(
                    render_bundle,
                    run,
                    suppress_captions=captions_disabled,
                    target_frames=target_frames,
                    clear_timeline_words=captions_disabled,
                    effective_fps=fps,
                )
                seg_mp4 = hybrid_dir / f"seg_{run['index']:02d}_plate.mp4"
                seg_json = hybrid_dir / f"seg_{run['index']:02d}_plate.bundle.json"
                _call_with_supported_kwargs(
                    render_plugin.execute_video_plate_render,
                    seg_bundle,
                    seg_mp4,
                    bundle_path=seg_json,
                    audio_path=None,
                    assets_root=resolved_assets,
                    profile=profile,
                    audio_stream_copy=False,
                    no_audio=True,
                    **({"render_tier": render_tier} if render_tier is not None else {}),
                )
                if not seg_mp4.is_file() or seg_mp4.stat().st_size <= 0:
                    raise RuntimeError(
                        f"Hybrid plate segment {run['index']} produced no output MP4"
                    )
                return seg_mp4

            def _render_plate_hud_segment(
                beat: Mapping[str, Any],
                *,
                seg_idx: int,
                b_start: int,
                b_end: int,
                overlap_tail_ms: int,
                suppress_captions: bool,
                suppress_layer_ids: frozenset[str],
                strip_beat_ass_overlays: bool = False,
                clear_timeline_words: bool = False,
            ) -> Path:
                beat_copy = dict(beat)
                raw_sp = beat_copy.get("scene_props")
                sp_copy: dict[str, Any] = dict(raw_sp) if isinstance(raw_sp, Mapping) else {}
                sp_copy["hud_mode"] = "cdp_transparent"
                # Beat-local hud_png_ref is already collected in global hud_overlays for final
                # xfade assembly; strip it here so it is composited exactly once in exact z-order.
                sp_copy.pop("hud_png_ref", None)
                if strip_beat_ass_overlays:
                    sp_copy.pop("callout_title", None)
                    sp_copy.pop("badge", None)
                beat_copy["scene_props"] = sp_copy
                single_run: dict[str, Any] = {
                    "index": seg_idx,
                    "kind": "video_plate",
                    "beats": [beat_copy],
                    "start_ms": b_start,
                    "end_ms": b_end,
                    "duration_ms": max(1, b_end - b_start),
                    "transition_in": "cut",
                    "transition_ms": 0,
                }
                seg_bundle = _build_hybrid_segment_sub_bundle(
                    render_bundle,
                    single_run,
                    suppress_captions=suppress_captions,
                    overlap_tail_ms=overlap_tail_ms,
                    suppress_layer_ids=suppress_layer_ids,
                    clear_timeline_words=clear_timeline_words or suppress_captions,
                    effective_fps=fps,
                )
                seg_mp4 = hybrid_dir / f"seg_{seg_idx:02d}_plate_hud.mp4"
                seg_json = hybrid_dir / f"seg_{seg_idx:02d}_plate_hud.bundle.json"
                _call_with_supported_kwargs(
                    render_plugin.execute_video_plate_render,
                    seg_bundle,
                    seg_mp4,
                    bundle_path=seg_json,
                    audio_path=None,
                    assets_root=resolved_assets,
                    profile=profile,
                    audio_stream_copy=False,
                    no_audio=True,
                    **({"render_tier": render_tier} if render_tier is not None else {}),
                )
                if not seg_mp4.is_file() or seg_mp4.stat().st_size <= 0:
                    raise RuntimeError(
                        f"Hybrid plate HUD segment {seg_idx} produced no output MP4"
                    )
                return seg_mp4

            if pattern == "concat_copy":
                raw_canvas_tf = canvas.get("total_frames") if isinstance(canvas, Mapping) else None
                project_total_frames = (
                    int(raw_canvas_tf)
                    if isinstance(raw_canvas_tf, int)
                    and not isinstance(raw_canvas_tf, bool)
                    and raw_canvas_tf > 0
                    else None
                )
                if project_total_frames is not None and fps != src_fps and src_fps > 0:
                    project_total_frames = max(
                        1, (project_total_frames * fps + src_fps - 1) // src_fps
                    )
                run_frame_budgets = _allocate_hybrid_run_frames(
                    runs, fps=fps, total_frames=project_total_frames
                )
                seg_paths: list[Path] = []
                for run, run_frames in zip(runs, run_frame_budgets, strict=True):
                    if run["kind"] == "video_plate":
                        seg_paths.append(_render_plate_run(run, target_frames=run_frames))
                    else:
                        seg_paths.append(
                            _render_cdp_run(
                                run,
                                suppress_captions=captions_disabled,
                                target_frames=run_frames,
                                clear_timeline_words=captions_disabled,
                            )
                        )

                concat_fn = getattr(
                    render_plugin, "assemble_hybrid_segments_concat_copy", None
                ) or getattr(cdp_mod, "assemble_hybrid_segments_concat_copy", None)
                if callable(concat_fn):
                    res = _call_with_supported_kwargs(
                        concat_fn,
                        seg_paths,
                        audio_path,
                        output_video_path,
                        audio_stream_copy=audio_stream_copy,
                        allowed_roots=hybrid_allowed_roots,
                    )
                    if not output_video_path.is_file() or output_video_path.stat().st_size <= 0:
                        raise RuntimeError(
                            "Hybrid concat-copy assembly produced missing or empty MP4: "
                            f"{output_video_path}"
                        )
                    return {
                        **(res if isinstance(res, dict) else {}),
                        "output_mp4": str(output_video_path),
                        "bytes": output_video_path.stat().st_size,
                        "hybrid_pattern": "concat_copy",
                        "segment_count": len(seg_paths),
                    }

                ffmpeg_bin = shutil.which("ffmpeg")
                if not ffmpeg_bin:
                    raise RuntimeError(
                        "ffmpeg binary is required for hybrid concat-copy assembly"
                    )
                manifest_path = hybrid_dir / "hybrid_segments.concat.txt"
                manifest_path.write_text(format_concat_manifest(seg_paths), encoding="utf-8")
                cmd = build_hybrid_concat_copy_cmd(
                    manifest_path,
                    output_video_path,
                    audio_path=audio_path,
                    audio_stream_copy=audio_stream_copy,
                    ffmpeg_bin=ffmpeg_bin,
                )
                proc = subprocess.run(  # noqa: S603
                    cmd, capture_output=True, text=True, check=False, timeout=300
                )
                if (
                    proc.returncode != 0
                    or not output_video_path.is_file()
                    or output_video_path.stat().st_size <= 0
                ):
                    err_tail = redact_secrets((proc.stderr or "").strip()[-400:])
                    raise RuntimeError(
                        f"Hybrid concat-copy assembly failed (rc={proc.returncode}): {err_tail}"
                    )
                return {
                    "output_mp4": str(output_video_path),
                    "bytes": output_video_path.stat().st_size,
                    "hybrid_pattern": "concat_copy",
                    "segment_count": len(seg_paths),
                }

            # Pattern B: xfade + global ASS/disclosures/HUD overlays in ONE filter_complex
            candidate_fonts = resolved_assets / "fonts"
            eff_fonts_dir: Path | None = candidate_fonts if candidate_fonts.is_dir() else None

            plate_beats = [
                dict(beat)
                for beat in timed_beats
                if str(beat.get("visual_mode") or "").strip() == "video_plate"
            ]
            has_video_plate_beats = bool(plate_beats)
            total_hybrid_dur_ms = max(
                1,
                sum(
                    max(1, int(b.get("end_ms", 0) or 0) - int(b.get("start_ms", 0) or 0))
                    for b in timed_beats
                ),
            )
            raw_comp_graph = render_bundle.get("composition_graph")
            raw_comp_layers = (
                raw_comp_graph.get("layers")
                if isinstance(raw_comp_graph, Mapping)
                and raw_comp_graph.get("layers") is not None
                else render_bundle.get("layers")
            )
            normalized_comp_layers = _normalize_hybrid_comp_layers(
                raw_comp_layers, total_dur_ms=total_hybrid_dur_ms
            )

            plate_windows = [
                (
                    max(0, int(b.get("start_ms", 0) or 0)),
                    max(1, int(b.get("end_ms", 0) or 0)),
                )
                for b in plate_beats
            ]
            plate_validation_layers: list[dict[str, Any]] = []
            for ly in normalized_comp_layers:
                is_br_ly, _is_req_ly = cdp_mod._inspect_browser_only_overlays([ly])
                if is_br_ly:
                    if any(
                        _layer_overlaps_window(ly, pw_s, pw_e, total_hybrid_dur_ms)
                        for pw_s, pw_e in plate_windows
                    ):
                        plate_validation_layers.append(ly)
                else:
                    plate_validation_layers.append(ly)

            validated_plate_segments: list[dict[str, Any]] = []
            hud_overlays: list[dict[str, Any]] = []
            plate_hud_mode = "ass_only"
            if has_video_plate_beats:
                validated_plate_segments, hud_overlays, plate_hud_mode = (
                    cdp_mod.validate_video_plate_beats(
                        plate_beats,
                        assets_root=resolved_assets,
                        composition_layers=plate_validation_layers or None,
                        require_local_hud_runtime=True,
                    )
                )

            timeline_obj = render_bundle.get("word_timeline") or render_bundle.get("timeline")
            has_timeline_words = isinstance(timeline_obj, Mapping) and bool(
                timeline_obj.get("words")
            )
            want_global_ass = bool(
                has_video_plate_beats
                or (render_profile.caption_mode == "ass_rtl" and has_timeline_words)
            )
            ass_path: Path | None = None
            scrim_png_path: Path | None = None
            ass_lifted_ids: set[str] = set()
            if want_global_ass:
                ass_bundle: dict[str, Any] = dict(render_bundle)
                locale_obj = render_bundle.get("locale")
                if not ass_bundle.get("lang") and isinstance(locale_obj, Mapping):
                    ass_bundle["lang"] = str(locale_obj.get("lang") or "fa")
                if isinstance(raw_comp_graph, Mapping):
                    ass_bundle["composition_graph"] = {
                        **dict(raw_comp_graph),
                        "layers": normalized_comp_layers,
                    }
                elif normalized_comp_layers:
                    ass_bundle["layers"] = normalized_comp_layers
                if render_profile.caption_mode == "none":
                    ass_bundle["word_timeline"] = {"words": []}
                    ass_bundle["timeline"] = {"words": []}
                all_beat_segments = [
                    {
                        "duration_ms": max(
                            1,
                            int(b.get("end_ms", 0) or 0) - int(b.get("start_ms", 0) or 0),
                        )
                    }
                    for b in timed_beats
                ]
                ass_fn = cdp_mod._build_video_plate_ass_file
                ass_accepts_lifted = _callable_accepts_kwarg(ass_fn, "lifted_layer_ids_out")
                ass_path = _call_with_supported_kwargs(
                    ass_fn,
                    ass_bundle,
                    all_beat_segments,
                    width=width,
                    height=height,
                    fps=fps,
                    hud_mode="ass_only",
                    fonts_dir=eff_fonts_dir,
                    ass_out_path=hybrid_dir / "hybrid_global.ass",
                    lifted_layer_ids_out=ass_lifted_ids,
                )
                if ass_path is not None and not ass_accepts_lifted:
                    cdp_mod._extract_ass_pill_events(
                        normalized_comp_layers,
                        total_dur_ms=total_hybrid_dur_ms,
                        lang=str(ass_bundle.get("lang") or "fa"),
                        lifted_ids_out=ass_lifted_ids,
                    )
                if ass_path is not None:
                    raw_theme_pack = render_bundle.get("theme_pack")
                    raw_theme = (
                        raw_theme_pack
                        if isinstance(raw_theme_pack, Mapping)
                        else render_bundle.get("theme")
                    )
                    theme_caps = (
                        raw_theme.get("captions") if isinstance(raw_theme, Mapping) else None
                    )
                    theme_caption_style = (
                        str(theme_caps.get("style") or "").strip().lower()
                        if isinstance(theme_caps, Mapping)
                        else ""
                    )
                    if theme_caption_style == "bold_outline":
                        scrim_fn = getattr(cdp_mod, "ensure_bottom_gradient_scrim_png", None)
                        if callable(scrim_fn):
                            scrim_png_path = scrim_fn(width, height, hybrid_dir)

            use_global_ass = ass_path is not None
            lifted_ids: set[str] = set()
            if use_global_ass:
                lifted_ids.add("system_rtl_captions")
                lifted_ids.update(ass_lifted_ids)
            for ov in hud_overlays:
                if isinstance(ov, Mapping):
                    ov_layer_id = str(ov.get("layer_id") or "")
                    if ov_layer_id:
                        lifted_ids.add(ov_layer_id)
            suppressed_layer_ids = frozenset(lifted_ids)

            planned_segments: list[dict[str, Any]] = []
            plate_seg_idx = 0
            for run in runs:
                if run["kind"] == "cdp":
                    planned_segments.append(
                        {
                            "kind": "cdp",
                            "run": run,
                            "base_duration_ms": max(1, int(run["duration_ms"])),
                            "transition_in": str(run["transition_in"]),
                            "transition_ms": max(0, int(run["transition_ms"])),
                        }
                    )
                else:
                    for b_idx, beat in enumerate(run["beats"]):
                        validated_seg = validated_plate_segments[plate_seg_idx]
                        plate_seg_idx += 1
                        b_start = max(0, int(beat.get("start_ms", 0) or 0))
                        b_end = max(b_start + 1, int(beat.get("end_ms", b_start + 1) or 0))
                        b_dur = max(1, b_end - b_start)
                        b_tr_in = (
                            run["transition_in"]
                            if b_idx == 0
                            else str(beat.get("transition_in") or "cut")
                        )
                        b_tr_ms = (
                            int(run["transition_ms"])
                            if b_idx == 0
                            else int(beat.get("transition_ms", 0) or 0)
                        )
                        beat_browser_layers = [
                            ly
                            for ly in normalized_comp_layers
                            if cdp_mod._inspect_browser_only_overlays([ly])[0]
                            and _layer_overlaps_window(ly, b_start, b_end, total_hybrid_dur_ms)
                        ]
                        beat_has_req_html = any(
                            cdp_mod._inspect_browser_only_overlays([ly])[1]
                            for ly in beat_browser_layers
                        )
                        raw_sp = beat.get("scene_props")
                        beat_hud_req = (
                            str(raw_sp.get("hud_mode") or "").strip().lower()
                            if isinstance(raw_sp, Mapping)
                            else ""
                        )
                        needs_cdp_hud = bool(
                            beat_browser_layers
                            and (
                                plate_hud_mode == "cdp_transparent"
                                or beat_has_req_html
                                or beat_hud_req == "cdp_transparent"
                            )
                        )
                        planned_segments.append(
                            {
                                "kind": "video_plate",
                                "beat": beat,
                                "b_start": b_start,
                                "b_end": b_end,
                                "needs_cdp_hud": needs_cdp_hud,
                                "validated_seg": validated_seg,
                                "base_duration_ms": b_dur,
                                "transition_in": str(b_tr_in),
                                "transition_ms": max(0, b_tr_ms),
                            }
                        )

            overlap_tails_ms, eff_transitions = _compute_hybrid_xfade_overlaps(
                planned_segments, fps=fps
            )
            segment_specs: list[dict[str, Any]] = []
            for seg_idx, plan in enumerate(planned_segments):
                tail_ms = overlap_tails_ms[seg_idx]
                eff_dur_ms = int(plan["base_duration_ms"]) + tail_ms
                tr_name, tr_ms = eff_transitions[seg_idx]
                if plan["kind"] == "cdp":
                    cdp_mp4 = _render_cdp_run(
                        plan["run"],
                        suppress_captions=(captions_disabled or use_global_ass),
                        overlap_tail_ms=tail_ms,
                        suppress_layer_ids=suppressed_layer_ids,
                        clear_timeline_words=captions_disabled,
                    )
                    segment_specs.append(
                        {
                            "path": str(cdp_mp4),
                            "duration_ms": eff_dur_ms,
                            "loop": False,
                            "transition": tr_name,
                            "transition_duration_ms": tr_ms,
                        }
                    )
                elif plan.get("needs_cdp_hud"):
                    plate_hud_mp4 = _render_plate_hud_segment(
                        plan["beat"],
                        seg_idx=seg_idx,
                        b_start=int(plan["b_start"]),
                        b_end=int(plan["b_end"]),
                        overlap_tail_ms=tail_ms,
                        suppress_captions=(captions_disabled or use_global_ass),
                        suppress_layer_ids=suppressed_layer_ids,
                        strip_beat_ass_overlays=use_global_ass,
                        clear_timeline_words=(captions_disabled or use_global_ass),
                    )
                    segment_specs.append(
                        {
                            "path": str(plate_hud_mp4),
                            "duration_ms": eff_dur_ms,
                            "in_ms": 0,
                            "loop": False,
                            "transition": tr_name,
                            "transition_duration_ms": tr_ms,
                        }
                    )
                else:
                    validated_seg = plan["validated_seg"]
                    seg_entry: dict[str, Any] = {
                        "path": str(validated_seg["path"]),
                        "duration_ms": eff_dur_ms,
                        "in_ms": int(validated_seg.get("in_ms", 0) or 0),
                        "loop": bool(validated_seg.get("loop", True)),
                        "transition": tr_name,
                        "transition_duration_ms": tr_ms,
                    }
                    if validated_seg.get("out_ms") is not None:
                        seg_entry["out_ms"] = int(validated_seg["out_ms"])
                    segment_specs.append(seg_entry)

            xfade_fn = getattr(
                render_plugin, "assemble_hybrid_segments_xfade", None
            ) or getattr(cdp_mod, "assemble_hybrid_segments_xfade", None)
            if callable(xfade_fn):
                res = _call_with_supported_kwargs(
                    xfade_fn,
                    segment_specs,
                    audio_path,
                    output_video_path,
                    width=width,
                    height=height,
                    fps=fps,
                    audio_stream_copy=audio_stream_copy,
                    ass_path=ass_path,
                    fonts_dir=eff_fonts_dir,
                    scrim_png_path=scrim_png_path,
                    hud_overlays=hud_overlays or None,
                    profile=profile,
                    allowed_roots=hybrid_allowed_roots,
                )
                if not output_video_path.is_file() or output_video_path.stat().st_size <= 0:
                    raise RuntimeError(
                        "Hybrid xfade assembly produced missing or empty MP4: "
                        f"{output_video_path}"
                    )
                return {
                    **(res if isinstance(res, dict) else {}),
                    "output_mp4": str(output_video_path),
                    "bytes": output_video_path.stat().st_size,
                    "hybrid_pattern": "xfade",
                    "segment_count": len(segment_specs),
                }

            ffmpeg_bin = shutil.which("ffmpeg")
            if not ffmpeg_bin:
                raise RuntimeError("ffmpeg binary is required for hybrid xfade assembly")
            cmd = build_hybrid_xfade_cmd(
                segment_specs,
                output_video_path,
                width=width,
                height=height,
                fps=fps,
                audio_path=audio_path,
                audio_stream_copy=audio_stream_copy,
                ass_path=ass_path,
                fonts_dir=eff_fonts_dir,
                scrim_png_path=scrim_png_path,
                hud_overlays=hud_overlays or None,
                profile=profile,
                ffmpeg_bin=ffmpeg_bin,
            )
            proc = subprocess.run(  # noqa: S603
                cmd, capture_output=True, text=True, check=False, timeout=600
            )
            if (
                proc.returncode != 0
                or not output_video_path.is_file()
                or output_video_path.stat().st_size <= 0
            ):
                err_tail = redact_secrets((proc.stderr or "").strip()[-400:])
                raise RuntimeError(
                    f"Hybrid xfade assembly failed (rc={proc.returncode}): {err_tail}"
                )
            return {
                "output_mp4": str(output_video_path),
                "bytes": output_video_path.stat().st_size,
                "hybrid_pattern": "xfade",
                "segment_count": len(segment_specs),
            }

    async def _run_compose_render_qa_export_phase(
        self,
        ctx: _RunContext,
        preflight: _PreflightState,
        tts_state: _TtsPhaseState,
    ) -> PipelineRunResult:
        """Phase 3: Compose layers, align, audio master, render plan, QA critic, and export."""
        before_compose_payload = await self._emit_hook(
            HookEvent.BEFORE_COMPOSE_LAYERS,
            {
                "brand_kit_id": preflight.spec.project_meta.brand_kit_id,
                "ad_campaign_id": preflight.spec.project_meta.ad_campaign_id,
                "extra_overlays": [],
            },
            ctx=ctx,
            stage=JobStage.MEDIA_READY,
        )

        raw_extra_overlays = before_compose_payload.get("extra_overlays") or []
        injected_overlays: list[OverlayLayerSpec] = []
        if isinstance(raw_extra_overlays, list):
            for item in raw_extra_overlays:
                if isinstance(item, OverlayLayerSpec):
                    injected_overlays.append(item)
                elif isinstance(item, dict):
                    injected_overlays.append(OverlayLayerSpec.model_validate(item))

        effective_spec = preflight.spec.model_copy(
            update={
                "custom_overlays": [*preflight.spec.custom_overlays, *injected_overlays],
                "project_meta": preflight.spec.project_meta.model_copy(
                    update={
                        "clean_plate_export": (
                            preflight.spec.project_meta.clean_plate_export
                            or ctx.opts.include_clean_plate
                        )
                    }
                ),
            }
        )

        composition_graph = await asyncio.to_thread(
            self.container.compositor.compile,
            effective_spec,
            brand_kit=preflight.brand_kit,
            ad_campaign=preflight.ad_campaign,
            safe_zones_path=self.container.safe_zones_path(),
            now=preflight.campaign_eval_now,
        )
        await self._emit_hook(
            HookEvent.AFTER_COMPOSE_LAYERS,
            {
                "layer_count": len(composition_graph.layers),
                "auto_paid_placement_triggered": composition_graph.auto_paid_placement_triggered,
                "injected_overlay_count": len(injected_overlays),
            },
            ctx=ctx,
            stage=JobStage.MEDIA_READY,
        )

        director_plugin: Any = self.container.registry.resolve(PluginKind.DIRECTOR)
        director_handoff = await asyncio.to_thread(director_plugin.prepare_handoff, effective_spec)

        # Still matting was already resolved pre-TTS in Phase 1 to prevent wasted TTS spend.
        matting_results = list(preflight.matting_results)

        # Optional human mic / IVC DeepFilterNet3 denoising when configured alongside other voices.
        human_mic_denoised_path: str | None = None
        for art in tts_state.block_artifacts:
            if isinstance(art, dict) and art.get("human_mic_denoised_path"):
                human_mic_denoised_path = str(art["human_mic_denoised_path"])
                break
        if (
            human_mic_denoised_path is None
            and not ctx.opts.dry_run
            and (
                effective_spec.extensions.get("human_mic_path") is not None
                or getattr(effective_spec.audio_config, "human_mic_path", None) is not None
            )
        ):
            try:
                df_plugin = self.container.registry.get("human_deepfilter")
            except PluginNotFoundError:
                df_plugin = None
            df_enabled = bool(
                df_plugin is not None
                and getattr(getattr(df_plugin, "manifest", None), "enabled", False)
            )
            denoise_fn = getattr(df_plugin, "denoise_wav", None) if df_enabled else None
            if callable(denoise_fn):
                resolved_mic = (
                    ctx.human_mic_snapshot_path
                    if ctx.human_mic_snapshot_path is not None
                    else self._resolve_human_mic_path(effective_spec)
                )
                if resolved_mic is not None:
                    denoised_out = await self._denoise_human_mic_once(
                        ctx, df_plugin, resolved_mic
                    )
                    human_mic_denoised_path = str(denoised_out)

        # Resolve optional VideoGen shot_manifest / video_gen_manifest plates (outside heavy lock).
        video_gen_plates: dict[str, Any] | None = preflight.video_gen_plan_summary
        video_credits_spent = 0
        video_paid_cloud_used = False
        if preflight.video_gen_manifest is not None and not ctx.opts.dry_run:
            if self.container.settings.split_render_worker:
                msg = (
                    "In-process VideoGen plate materialization/normalization is blocked when "
                    "split_render_worker=True; materialize plates on a render-capable host via "
                    "`persiancraft materialize-plates <manifest.json> --project <project_id> "
                    "--output-dir <assets_dir>/plates/<project_id>`, set each beat's "
                    "`scene_props.video_plate_url` to `plates/<project_id>/<beat_id>.mp4`, set "
                    "`disclosure.realistic_synthetic_visuals=true` when attaching cloud-generated "
                    "plates, and remove `shot_manifest` / `video_gen_manifest` before retrying"
                )
                await self._checkpoint_stage(
                    ctx,
                    "videogen_plates",
                    JobStage.FAILED,
                    "videogen_plates_failed",
                    {
                        "reason": "split_render_worker_required",
                        "video_gen_manifest": True,
                        "run_credits_spent": tts_state.credits_spent,
                    },
                )
                raise PipelineExecutionError(
                    msg,
                    status_code=409,
                    code="split_render_worker_required",
                    details={
                        "split_render_worker": True,
                        "video_gen_manifest": True,
                        "run_credits_spent": tts_state.credits_spent,
                    },
                )
            from persiancraft.providers.video_gen.plate_bridge import (
                PlateBridgeOptions,
                RunCreditBudgetExceededError,
                _sha256_file_bytes,
                materialize_shot_manifest_plates,
            )

            assets_root = self.container.settings.resolved_assets_dir().resolve()
            plates_dir = (assets_root / "plates" / ctx.project_id / ctx.job_id).resolve()
            if not plates_dir.is_relative_to(assets_root):
                await self._checkpoint_stage(
                    ctx,
                    "videogen_plates",
                    JobStage.FAILED,
                    "videogen_plates_failed",
                    {
                        "reason": "invalid_plates_dir",
                        "run_credits_spent": tts_state.credits_spent,
                    },
                )
                raise PipelineExecutionError(
                    "VideoGen plates output directory escapes assets root",
                    status_code=422,
                    code="invalid_plates_dir",
                    details={"run_credits_spent": tts_state.credits_spent},
                )

            def _verify_videogen_input_identities() -> tuple[str, dict[str, Any]] | None:
                if (
                    preflight.video_gen_manifest_base_dir is not None
                    and preflight.video_gen_manifest_base_dir_stat is not None
                ):
                    try:
                        cur_base = preflight.video_gen_manifest_base_dir.stat()
                    except OSError:
                        return (
                            "VideoGen manifest base directory is no longer accessible after TTS",
                            {"base_dir": str(preflight.video_gen_manifest_base_dir)},
                        )
                    if (
                        cur_base.st_dev,
                        cur_base.st_ino,
                    ) != preflight.video_gen_manifest_base_dir_stat:
                        return (
                            "VideoGen manifest base directory changed between preflight and "
                            "plate materialization; aborting to prevent relative input "
                            "substitution",
                            {"base_dir": str(preflight.video_gen_manifest_base_dir)},
                        )
                for src_path, expected_id in preflight.video_gen_local_input_stats.items():
                    try:
                        cur_st = src_path.stat()
                        cur_sha = _sha256_file_bytes(src_path)
                    except OSError:
                        return (
                            f"VideoGen local input '{src_path.name}' disappeared between "
                            "preflight and plate materialization",
                            {"path": str(src_path)},
                        )
                    if (cur_st.st_dev, cur_st.st_ino, cur_sha) != expected_id:
                        return (
                            f"VideoGen local input '{src_path.name}' changed identity or content "
                            "between preflight and plate materialization",
                            {"path": str(src_path)},
                        )
                return None

            vg_identity_err = await asyncio.to_thread(_verify_videogen_input_identities)
            if vg_identity_err is not None:
                id_err_msg, id_err_details = vg_identity_err
                id_details = {
                    **id_err_details,
                    "run_credits_spent": tts_state.credits_spent,
                }
                await self._checkpoint_stage(
                    ctx,
                    "videogen_plates",
                    JobStage.FAILED,
                    "videogen_plates_failed",
                    {
                        "reason": "videogen_manifest_dir_changed",
                        "error": id_err_msg,
                        **id_details,
                    },
                    error_type="PipelineExecutionError",
                    error=id_err_msg,
                )
                raise PipelineExecutionError(
                    id_err_msg,
                    status_code=409,
                    code="videogen_manifest_dir_changed",
                    details=id_details,
                )

            raw_prof = str(self.container.settings.runtime_profile or "6gb_studio")
            pb_profile: Literal["4gb_safe", "6gb_studio"] = (
                "4gb_safe" if raw_prof == "4gb_safe" else "6gb_studio"
            )
            used_before_video = max(ctx.reserved_or_committed_credits, tts_state.credits_spent)
            remaining_run_credits = max(0, ctx.opts.expected_max_credits - used_before_video)
            pb_opts = PlateBridgeOptions(
                project_id=ctx.project_id,
                output_dir=plates_dir,
                profile=pb_profile,
                run_qa=bool(effective_spec.extensions.get("video_gen_run_qa", True)),
                allow_legacy_cas_regeneration=preflight.allow_legacy_cas_regeneration,
                max_run_credits=remaining_run_credits,
            )

            def _extract_video_credits_spent(exc_obj: BaseException) -> int:
                raw_attr = getattr(exc_obj, "video_credits_spent", 0)
                if isinstance(raw_attr, int) and not isinstance(raw_attr, bool) and raw_attr > 0:
                    return raw_attr
                raw_details = getattr(exc_obj, "details", None)
                if isinstance(raw_details, Mapping):
                    raw_det = raw_details.get("video_credits_spent", 0)
                    if isinstance(raw_det, int) and not isinstance(raw_det, bool) and raw_det > 0:
                        return raw_det
                return 0

            try:
                video_gen_plates = await materialize_shot_manifest_plates(
                    preflight.video_gen_manifest,
                    self.container,
                    pb_opts,
                    manifest_base_dir=preflight.video_gen_manifest_base_dir,
                )
            except RunCreditBudgetExceededError as exc:
                safe_err = redact_secrets(str(exc))
                spent_vid = _extract_video_credits_spent(exc)
                run_spent = tts_state.credits_spent + spent_vid
                budget_details = {
                    "expected_max_credits": ctx.opts.expected_max_credits,
                    "used_before_video_credits": used_before_video,
                    "remaining_run_credits": remaining_run_credits,
                    **exc.details,
                    "video_credits_spent": spent_vid,
                    "run_credits_spent": run_spent,
                }
                await self._checkpoint_stage(
                    ctx,
                    "videogen_plates",
                    JobStage.FAILED,
                    "budget_guard_rejected",
                    {
                        "reason": "expected_max_credits_exceeded",
                        "error_type": type(exc).__name__,
                        "error": safe_err,
                        **budget_details,
                    },
                    error_type=type(exc).__name__,
                    error=safe_err,
                )
                raise PipelineExecutionError(
                    safe_err,
                    status_code=409,
                    code="expected_max_credits_exceeded",
                    details=budget_details,
                ) from exc
            except (PipelineExecutionError, CreditGovernorError) as exc:
                safe_err = redact_secrets(str(exc))
                spent_vid = _extract_video_credits_spent(exc)
                run_spent = tts_state.credits_spent + spent_vid
                await self._checkpoint_stage(
                    ctx,
                    "videogen_plates",
                    JobStage.FAILED,
                    "videogen_plates_failed",
                    {
                        "reason": (
                            "credit_governor_rejected"
                            if isinstance(exc, CreditGovernorError)
                            else exc.code
                        ),
                        "error_type": type(exc).__name__,
                        "error": safe_err,
                        "video_credits_spent": spent_vid,
                        "run_credits_spent": run_spent,
                    },
                    error_type=type(exc).__name__,
                    error=safe_err,
                )
                if isinstance(exc, PipelineExecutionError):
                    exc.details = {
                        **exc.details,
                        "video_credits_spent": spent_vid,
                        "run_credits_spent": run_spent,
                    }
                else:
                    run_spent_attr = "run_credits_spent"
                    with contextlib.suppress(AttributeError, TypeError):
                        setattr(exc, run_spent_attr, run_spent)
                raise
            except Exception as exc:
                safe_err = redact_secrets(str(exc))
                spent_vid = _extract_video_credits_spent(exc)
                run_spent = tts_state.credits_spent + spent_vid
                await self._checkpoint_stage(
                    ctx,
                    "videogen_plates",
                    JobStage.FAILED,
                    "videogen_plates_failed",
                    {
                        "reason": "videogen_plate_materialization_failed",
                        "error_type": type(exc).__name__,
                        "error": safe_err,
                        "video_credits_spent": spent_vid,
                        "run_credits_spent": run_spent,
                    },
                    error_type=type(exc).__name__,
                    error=safe_err,
                )
                err_status = (
                    422 if isinstance(exc, (ValueError, SecurityViolationError)) else 500
                )
                raise PipelineExecutionError(
                    f"VideoGen plate materialization failed: {safe_err}",
                    status_code=err_status,
                    code="videogen_plate_materialization_failed",
                    details={
                        "error_type": type(exc).__name__,
                        "video_credits_spent": spent_vid,
                        "run_credits_spent": run_spent,
                    },
                ) from exc
            shots_by_id: dict[str, dict[str, Any]] = {}
            for s_res in video_gen_plates.get("shots", []):
                if not isinstance(s_res, dict):
                    continue
                sid = str(s_res.get("shot_id") or "")
                if sid:
                    shots_by_id[sid] = s_res
                s_cr = int(s_res.get("credits_spent") or 0)
                video_credits_spent += s_cr
                if "cloud_generated" in s_res:
                    if bool(s_res.get("cloud_generated")):
                        video_paid_cloud_used = True
                elif s_cr > 0:
                    video_paid_cloud_used = True
                else:
                    s_pid = str(s_res.get("provider_id") or "")
                    if s_pid and s_pid != "blender_local" and s_res.get("cas_hit"):
                        video_paid_cloud_used = True
            ctx.reserved_or_committed_credits += video_credits_spent

            required_shot_ids = [
                str(s["id"]).strip()
                for s in preflight.video_gen_manifest.get("shots", [])
                if isinstance(s, Mapping) and s.get("id")
            ]
            incomplete_shots: list[dict[str, Any]] = []
            for req_sid in required_shot_ids:
                s_res = shots_by_id.get(req_sid)
                if s_res is None:
                    incomplete_shots.append(
                        {
                            "shot_id": req_sid,
                            "status": "missing",
                            "error": "Requested shot omitted from materialization result",
                        }
                    )
                    continue
                raw_plate = s_res.get("plate_mp4")
                s_status = str(s_res.get("status") or "")
                if (
                    s_status == "local_render_required"
                    or not isinstance(raw_plate, str)
                    or not raw_plate.strip()
                    or not Path(raw_plate.strip()).is_file()
                ):
                    incomplete_shots.append(
                        {
                            "shot_id": req_sid,
                            "status": s_status or "missing_plate",
                            "error": s_res.get("error") or "Materialized plate_mp4 is missing",
                        }
                    )
            if incomplete_shots:
                missing_ids = [item["shot_id"] for item in incomplete_shots]
                err_msg = (
                    "VideoGen plate materialization incomplete for required shot(s): "
                    f"{', '.join(missing_ids)}"
                )
                run_spent = tts_state.credits_spent + video_credits_spent
                await self._checkpoint_stage(
                    ctx,
                    "videogen_plates",
                    JobStage.FAILED,
                    "videogen_plates_failed",
                    {
                        "reason": "videogen_plate_incomplete",
                        "incomplete_shots": incomplete_shots,
                        "video_credits_spent": video_credits_spent,
                        "run_credits_spent": run_spent,
                    },
                )
                raise PipelineExecutionError(
                    err_msg,
                    status_code=422,
                    code="videogen_plate_incomplete",
                    details={
                        "incomplete_shots": incomplete_shots,
                        "video_credits_spent": video_credits_spent,
                        "run_credits_spent": run_spent,
                    },
                )

            if shots_by_id:
                updated_beats: list[BeatSpec] = []
                beats_changed = False
                for beat in effective_spec.beats:
                    matched_shot = shots_by_id.get(beat.id)
                    raw_plate = matched_shot.get("plate_mp4") if matched_shot else None
                    if isinstance(raw_plate, str) and raw_plate.strip():
                        plate_abs = Path(raw_plate).resolve()
                        rel_plate = (
                            plate_abs.relative_to(assets_root).as_posix()
                            if plate_abs.is_relative_to(assets_root)
                            else raw_plate
                        )
                        new_props = dict(beat.scene_props)
                        new_props["video_plate_url"] = rel_plate
                        raw_anc = matched_shot.get("anchors_json") if matched_shot else None
                        if isinstance(raw_anc, str) and raw_anc.strip():
                            anc_abs = Path(raw_anc).resolve()
                            new_props[_HUD_ANCHOR_PROP_KEY] = (
                                anc_abs.relative_to(assets_root).as_posix()
                                if anc_abs.is_relative_to(assets_root)
                                else raw_anc
                            )
                        updated_beats.append(beat.model_copy(update={"scene_props": new_props}))
                        beats_changed = True
                    else:
                        updated_beats.append(beat)
                if beats_changed:
                    effective_spec = effective_spec.model_copy(update={"beats": updated_beats})

        total_credits_spent = tts_state.credits_spent + video_credits_spent

        # Narrow heavy lock: hold ONLY across CPU-heavy alignment, never across DB/hook I/O.
        aligner_plugin: Any = self.container.registry.resolve(PluginKind.ALIGNER)
        async with self._maybe_heavy_lock(dry_run=ctx.opts.dry_run, operation="align"):
            if not ctx.opts.dry_run and effective_spec.extensions.get("pre_align_smart_pacing"):
                waveform_aligner = self._resolve_waveform_aligner(aligner_plugin)
                tts_state.block_artifacts = await asyncio.to_thread(
                    self._tighten_block_audio_silence,
                    effective_spec,
                    tts_state.block_artifacts,
                    ctx.render_dir,
                    has_waveform_aligner=waveform_aligner is not None,
                )
                if waveform_aligner is not None and any(
                    a.get("pre_align_tightened") for a in tts_state.block_artifacts
                ):
                    aligner_plugin = waveform_aligner
            word_timeline = await asyncio.to_thread(
                self._align_all_blocks,
                ctx.project_id,
                preflight.spec,
                tts_state.block_artifacts,
                aligner_plugin,
            )
        await self._checkpoint_stage(
            ctx,
            "align",
            JobStage.ALIGNED,
            "aligned",
            {
                "aligner_id": aligner_plugin.manifest.id,
                "word_count": len(word_timeline.words),
                "total_duration_ms": word_timeline.total_duration_ms,
            },
        )

        word_timeline = _rescale_word_timeline_for_atempo(
            word_timeline, effective_spec.audio_config.post_atempo
        )
        master_audio_path = ctx.render_dir / "master_audio.m4a"
        output_video_path = ctx.render_dir / f"{ctx.project_id}.mp4"

        render_plugin: Any = self.container.registry.resolve(PluginKind.RENDER)
        (
            composition_graph,
            bundle_base,
            overlay_descriptors,
            total_frames,
        ) = await asyncio.to_thread(
            self._build_render_bundle_base,
            job_id=ctx.job_id,
            effective_spec=effective_spec,
            composition_graph=composition_graph,
            word_timeline=word_timeline,
            render_plugin=render_plugin,
            dry_run=ctx.opts.dry_run,
            audio_path=str(master_audio_path),
            block_artifacts=tts_state.block_artifacts,
            post_atempo=effective_spec.audio_config.post_atempo,
        )

        audio_master_plugin: Any = self.container.registry.resolve(PluginKind.AUDIO_MASTER)
        audio_filtergraph: list[str] = await asyncio.to_thread(
            _call_with_supported_kwargs,
            audio_master_plugin.build_master_filtergraph,
            effective_spec,
            ad_duck_windows=composition_graph.audio_duck_windows,
        )

        ffmpeg_args: list[str] = await asyncio.to_thread(
            _call_with_supported_kwargs,
            render_plugin.build_ffmpeg_args,
            composition_graph,
            master_audio_path,
            output_video_path,
            profile=self.container.settings.runtime_profile,
            audio_stream_copy=True,
        )
        if "-use_editlist" in ffmpeg_args:
            raise PipelineExecutionError(
                "RenderBackend emitted forbidden -use_editlist flag",
                status_code=422,
                code="forbidden_ffmpeg_flag",
            )

        hook_ab_plan: dict[str, Any] | None = None
        if ctx.opts.include_hook_ab:
            hook_mp4 = ctx.render_dir / "hook_variant.mp4"
            body_mp4 = ctx.render_dir / "body_shared.mp4"
            spliced_mp4 = ctx.render_dir / f"{ctx.project_id}.hook_ab.mp4"
            concat_path = ctx.render_dir / "hook_ab.concat.txt"
            splice_fn = getattr(render_plugin, "build_hook_ab_splice_args", None)
            manifest_fn = getattr(render_plugin, "format_concat_manifest", None)
            hook_ab_plan = {
                "hook_path": str(hook_mp4),
                "body_path": str(body_mp4),
                "output_path": str(spliced_mp4),
                "concat_manifest": (
                    manifest_fn(hook_mp4, body_mp4) if callable(manifest_fn) else None
                ),
                "ffmpeg_splice_args": (
                    splice_fn(
                        hook_mp4, body_mp4, spliced_mp4, concat_list_path=concat_path
                    )
                    if callable(splice_fn)
                    else []
                ),
            }

        qa_plugin: Any = self.container.registry.resolve(PluginKind.QA_CRITIC)
        enforce_commercial_licenses = not bool(self.container.settings.unrestricted_licenses)
        qa_critic_report = await asyncio.to_thread(
            _call_with_supported_kwargs,
            qa_plugin.evaluate,
            effective_spec,
            composition_graph,
            enforce_commercial_licenses=enforce_commercial_licenses,
            config_dir=self.container.settings.resolved_config_dir(),
        )
        if (
            not enforce_commercial_licenses
            and getattr(getattr(qa_plugin, "manifest", None), "id", "")
            in {"deterministic_qa_critic", "default_qa_critic"}
            and not _callable_accepts_kwarg(qa_plugin.evaluate, "enforce_commercial_licenses")
        ):
            qa_critic_report = _reconcile_unrestricted_qa_critic_report(qa_critic_report)
        qa_passed = bool(preflight.linter_report.passed and qa_critic_report.passed)

        export_plugin = resolve_publish_sheet_exporter(self.container.registry)
        if export_plugin is None:
            raise PipelineExecutionError(
                "No publish-sheet export provider is enabled",
                status_code=400,
                code="export_provider_unavailable",
            )
        effective_disclosure = effective_spec.disclosure
        if video_paid_cloud_used and not effective_disclosure.realistic_synthetic_visuals:
            effective_disclosure = effective_disclosure.model_copy(
                update={"realistic_synthetic_visuals": True}
            )
        effective_youtube_synthetic_media = effective_disclosure.requires_youtube_synthetic_label()
        export_spec = (
            effective_spec.model_copy(update={"disclosure": effective_disclosure})
            if effective_disclosure is not effective_spec.disclosure
            else effective_spec
        )
        export_manifest = await asyncio.to_thread(
            export_plugin.build_export_manifest, export_spec, composition_graph
        )

        render_manifest: dict[str, Any] = {
            "executed": False,
            "render_plugin": render_plugin.manifest.id,
            "output_mp4": None,
            "output_bytes": 0,
        }
        media_qa_unverified = False
        media_qa_verified = False

        has_plate_eff = any(b.visual_mode == "video_plate" for b in effective_spec.beats)
        has_cdp_eff = any(b.visual_mode != "video_plate" for b in effective_spec.beats)
        render_backend = (
            "hybrid"
            if (has_plate_eff and has_cdp_eff)
            else ("video_plate" if has_plate_eff else "cdp_pipe")
        )
        render_bundle: dict[str, Any] = {
            **bundle_base,
            "render_backend": render_backend,
            "audio_blocks": tts_state.block_artifacts,
            "audio_master_filtergraph": audio_filtergraph,
            "audio_duck_windows": composition_graph.audio_duck_windows,
            "ffmpeg_args": ffmpeg_args,
            "output_paths": {
                "audio_master": str(master_audio_path),
                "video_mp4": str(output_video_path),
                "clean_plate_mp4": (
                    str(ctx.render_dir / f"{ctx.project_id}.clean_plate.mp4")
                    if effective_spec.project_meta.clean_plate_export
                    else None
                ),
            },
            "render_manifest": render_manifest,
            "hook_ab_plan": hook_ab_plan,
            "media_validations": preflight.media_validations,
            "matting_results": matting_results,
            "human_mic_denoised_path": human_mic_denoised_path,
            "director_handoff": director_handoff,
            **({"video_gen_plates": video_gen_plates} if video_gen_plates is not None else {}),
            "qa": {
                "linter": preflight.linter_report.model_dump(),
                "critic": qa_critic_report.model_dump(),
            },
            "plugins": {
                "director": director_plugin.manifest.id,
                "voice": tts_state.voice_provider.manifest.id,
                "aligner": aligner_plugin.manifest.id,
                "media": preflight.media_plugins_used,
                "overlay": sorted({str(d["plugin_id"]) for d in overlay_descriptors}),
                "audio_master": audio_master_plugin.manifest.id,
                "render": render_plugin.manifest.id,
                "qa_critic": qa_plugin.manifest.id,
                "export": export_plugin.manifest.id,
            },
        }

        await self._emit_hook(
            HookEvent.BEFORE_RENDER,
            {
                "dry_run": ctx.opts.dry_run,
                "execute_render": ctx.opts.execute_render,
                "total_frames": total_frames,
                "overlay_count": len(overlay_descriptors),
            },
            ctx=ctx,
            stage=JobStage.MEDIA_READY,
        )

        render_checkpointed = False
        master_audio_meta: dict[str, Any] = {}
        if not ctx.opts.dry_run and ctx.opts.execute_render and qa_passed:
            await asyncio.to_thread(ctx.render_dir.mkdir, parents=True, exist_ok=True)
            is_hybrid_render = render_backend == "hybrid"
            req_exec_fns: tuple[str, ...] = (
                ("execute_render_bundle", "execute_video_plate_render")
                if is_hybrid_render
                else (
                    ("execute_video_plate_render",)
                    if render_backend == "video_plate"
                    else ("execute_render_bundle",)
                )
            )
            for fn_name in req_exec_fns:
                if not callable(getattr(render_plugin, fn_name, None)):
                    raise PipelineExecutionError(
                        f"Active render plugin '{render_plugin.manifest.id}' does not expose "
                        f"live {fn_name}()",
                        status_code=400,
                        code="live_render_unavailable",
                    )
            exec_render_fn = getattr(render_plugin, req_exec_fns[0])

            effective_audio_path: Path | None = None
            audio_copy_verified = False
            live_render_result: Any = None
            master_err: Exception | None = None
            render_err: Exception | None = None
            # Narrow heavy lock: hold ONLY during CPU/RAM-heavy audio mastering & live render.
            async with self._maybe_heavy_lock(
                dry_run=ctx.opts.dry_run,
                operation="render_execute",
                enforce_t3_circuit_breaker=self.container.settings.min_free_ram_mib >= 400,
            ):
                try:
                    effective_audio_path, audio_copy_verified = (
                        await _run_in_thread_held_until_settled(
                            _master_live_audio_for_render,
                            effective_spec,
                            tts_state.block_artifacts,
                            audio_master_plugin,
                            composition_graph.audio_duck_windows,
                            ctx.render_dir,
                            master_audio_path,
                            min_duration_s=total_frames / float(composition_graph.fps),
                            assets_root=self.container.settings.resolved_assets_dir(),
                            timed_beats=render_bundle.get("beats"),
                            word_timeline=render_bundle.get("word_timeline"),
                            master_meta=master_audio_meta,
                            governor=self.container.governor,
                        )
                    )
                except Exception as exc:
                    master_err = exc
                if master_err is None:
                    render_bundle["audio_path"] = (
                        str(effective_audio_path) if effective_audio_path is not None else None
                    )
                    try:
                        if is_hybrid_render:
                            live_render_result = await _run_in_thread_held_until_settled(
                                self._execute_hybrid_render,
                                render_plugin,
                                render_bundle,
                                output_video_path,
                                render_dir=ctx.render_dir,
                                audio_path=effective_audio_path,
                                assets_root=self.container.settings.resolved_assets_dir(),
                                profile=self.container.settings.runtime_profile,
                                audio_stream_copy=audio_copy_verified,
                                render_tier=ctx.opts.render_tier,
                            )
                        else:
                            render_extra_kwargs: dict[str, Any] = {}
                            if ctx.opts.render_tier is not None:
                                render_extra_kwargs["render_tier"] = ctx.opts.render_tier
                            live_render_result = await _run_in_thread_held_until_settled(
                                _call_with_supported_kwargs,
                                exec_render_fn,
                                render_bundle,
                                output_video_path,
                                bundle_path=ctx.render_dir / "render_bundle.json",
                                audio_path=effective_audio_path,
                                assets_root=self.container.settings.resolved_assets_dir(),
                                profile=self.container.settings.runtime_profile,
                                audio_stream_copy=audio_copy_verified,
                                **render_extra_kwargs,
                            )
                    except Exception as exc:
                        render_err = exc

            if master_err is not None:
                await self._checkpoint_stage(
                    ctx,
                    "render",
                    JobStage.FAILED,
                    "render_failed",
                    {
                        "failed_phase": "audio_master",
                        "error_type": type(master_err).__name__,
                        "error": str(master_err),
                    },
                )
                if isinstance(master_err, PipelineExecutionError):
                    raise master_err
                raise PipelineExecutionError(
                    f"Audio mastering failed: {master_err}",
                    status_code=422,
                    code="audio_master_failed",
                ) from master_err

            if render_err is not None:
                await self._checkpoint_stage(
                    ctx,
                    "render",
                    JobStage.FAILED,
                    "render_failed",
                    {
                        "render_plugin": render_plugin.manifest.id,
                        "error_type": type(render_err).__name__,
                        "error": str(render_err),
                    },
                )
                if isinstance(render_err, PipelineExecutionError):
                    raise render_err
                exc_code = getattr(render_err, "code", None)
                if isinstance(exc_code, str) and exc_code.startswith("video_plate_"):
                    raise PipelineExecutionError(
                        str(render_err),
                        status_code=422,
                        code=exc_code,
                        details={"error_type": type(render_err).__name__},
                    ) from render_err
                raise PipelineExecutionError(
                    f"Live render execution failed: {render_err}",
                    status_code=500,
                    code="live_render_failed",
                    details={"error_type": type(render_err).__name__},
                ) from render_err

            res_dict = live_render_result if isinstance(live_render_result, dict) else {}
            rendered_mp4 = str(res_dict.get("output_mp4") or output_video_path)
            rendered_bytes = int(res_dict.get("bytes") or 0)
            if rendered_bytes <= 0:
                mp4_candidate = Path(rendered_mp4)
                if mp4_candidate.is_file():
                    rendered_bytes = mp4_candidate.stat().st_size

            render_manifest.update(
                {
                    "executed": True,
                    "output_mp4": rendered_mp4,
                    "output_bytes": rendered_bytes,
                    "elapsed_ms": res_dict.get("elapsed_ms"),
                    "chrome_path": res_dict.get("chrome_path"),
                    "audio_path": (
                        str(effective_audio_path) if effective_audio_path is not None else None
                    ),
                }
            )
            export_manifest["output_mp4"] = rendered_mp4
            export_manifest["output_bytes"] = rendered_bytes

            async def _best_effort_checkpoint(
                step_key: str,
                stage: JobStage,
                event_type: str,
                payload: dict[str, Any],
            ) -> None:
                try:
                    await self._checkpoint_stage(ctx, step_key, stage, event_type, payload)
                except Exception as cp_exc:
                    logger.warning(
                        "Best-effort checkpoint '%s' (%s) failed for job '%s': %s",
                        step_key,
                        stage.value,
                        ctx.job_id,
                        cp_exc,
                    )

            await _best_effort_checkpoint(
                "render",
                JobStage.RENDERED,
                "rendered",
                {
                    "render_plugin": render_plugin.manifest.id,
                    "total_frames": total_frames,
                    "dry_run": ctx.opts.dry_run,
                    "executed": render_manifest["executed"],
                    "output_mp4": render_manifest["output_mp4"],
                    "output_bytes": render_manifest["output_bytes"],
                },
            )
            render_checkpointed = True

            async def _checkpoint_finalize_media_qa_failed() -> None:
                await _best_effort_checkpoint(
                    "finalize",
                    JobStage.FAILED,
                    "pipeline_failed",
                    {
                        "dry_run": ctx.opts.dry_run,
                        "qa_passed": False,
                        "disclosure_persisted": False,
                        "blocks_total": len(preflight.blocks),
                        "blocks_cached": tts_state.blocks_cached,
                        "blocks_synthesized": tts_state.blocks_synthesized,
                        "credits_estimated": preflight.uncached_credits,
                        "credits_spent": total_credits_spent,
                        "code": "media_qa_failed",
                    },
                )

            # Post-render media QA: measure the actual file and write a signed receipt.
            try:
                caption_end_s: float | None = (
                    round(word_timeline.words[-1].end_ms / 1000.0, 3)
                    if word_timeline.words and word_timeline.words[-1].end_ms > 0
                    else None
                )
                raw_cap_bboxes = effective_spec.extensions.get("media_qa_caption_bboxes")
                raw_hud_bboxes = effective_spec.extensions.get("media_qa_hud_bboxes")
                qa_safe_zone = (
                    composition_graph.safe_area.model_dump()
                    if (isinstance(raw_cap_bboxes, list) or isinstance(raw_hud_bboxes, list))
                    else None
                )
                from persiancraft.providers.render import cdp_ffmpeg as cdp_mod

                qa_width, qa_height, qa_fps = cdp_mod.resolve_render_tier_canvas(
                    composition_graph.width,
                    composition_graph.height,
                    composition_graph.fps,
                    ctx.opts.render_tier,
                )
                media_receipt = await _run_in_thread_held_until_settled(
                    run_media_qa,
                    Path(rendered_mp4),
                    MediaExpectations(
                        width=qa_width,
                        height=qa_height,
                        fps=float(qa_fps),
                        duration_s=total_frames / float(composition_graph.fps),
                        target_lufs=effective_spec.audio_config.target_lufs,
                        require_audio=bool(
                            effective_audio_path is not None or tts_state.block_artifacts
                        ),
                        allowed_tail_silence_from_s=master_audio_meta.get(
                            "allowed_tail_silence_from_s"
                        ),
                        caption_end_s=caption_end_s,
                        caption_bboxes=raw_cap_bboxes if isinstance(raw_cap_bboxes, list) else None,
                        hud_bboxes=raw_hud_bboxes if isinstance(raw_hud_bboxes, list) else None,
                        safe_zone_rect=qa_safe_zone,
                    ),
                    spec_sha256=hashlib.sha256(
                        effective_spec.model_dump_json().encode("utf-8")
                    ).hexdigest(),
                    tool_version=__version__,
                )
                receipt_path = await _run_in_thread_held_until_settled(
                    write_receipt, media_receipt, ctx.render_dir / "qa_receipt.json"
                )
            except Exception as exc:
                err_details = {
                    "output_mp4": rendered_mp4,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "run_credits_spent": total_credits_spent,
                }
                await _best_effort_checkpoint(
                    "media_qa",
                    JobStage.FAILED,
                    "media_qa_failed",
                    err_details,
                )
                await _checkpoint_finalize_media_qa_failed()
                if isinstance(exc, PipelineExecutionError):
                    exc.details = {
                        "run_credits_spent": total_credits_spent,
                        **exc.details,
                    }
                    raise
                raise PipelineExecutionError(
                    f"Post-render media QA failed: {exc}",
                    status_code=500,
                    code="media_qa_failed",
                    details={
                        "error_type": type(exc).__name__,
                        "run_credits_spent": total_credits_spent,
                    },
                ) from exc
            raw_artifact = (
                media_receipt.get("artifact") if isinstance(media_receipt, dict) else None
            )
            artifact_sha256 = (
                raw_artifact.get("sha256") if isinstance(raw_artifact, dict) else None
            )
            raw_failed = (
                media_receipt.get("failed_ids") if isinstance(media_receipt, dict) else None
            )
            raw_warn = (
                media_receipt.get("warning_ids") if isinstance(media_receipt, dict) else None
            )
            verdict = media_receipt.get("verdict") if isinstance(media_receipt, dict) else None
            media_summary = {
                "qa_receipt_path": str(receipt_path),
                "media_qa_verdict": verdict,
                "media_qa_failed_ids": list(raw_failed) if isinstance(raw_failed, list) else [],
                "media_qa_warning_ids": list(raw_warn) if isinstance(raw_warn, list) else [],
                "artifact_sha256": artifact_sha256,
                "receipt_sha256": (
                    media_receipt.get("receipt_sha256")
                    if isinstance(media_receipt, dict)
                    else None
                ),
            }
            render_manifest.update(media_summary)
            export_manifest.update(media_summary)
            if verdict == "PASS":
                ok_receipt, receipt_problems = await _run_in_thread_held_until_settled(
                    verify_receipt,
                    receipt_path,
                    expected_artifact=Path(rendered_mp4),
                )
                if not ok_receipt:
                    fail_details = {
                        **media_summary,
                        "receipt_verification_problems": receipt_problems,
                        "run_credits_spent": total_credits_spent,
                    }
                    await _best_effort_checkpoint(
                        "media_qa",
                        JobStage.FAILED,
                        "media_qa_failed",
                        fail_details,
                    )
                    await _checkpoint_finalize_media_qa_failed()
                    raise PipelineExecutionError(
                        "QA receipt verification failed: " + "; ".join(receipt_problems),
                        status_code=422,
                        code="media_qa_failed",
                        details=fail_details,
                    )
                media_qa_verified = True
                await self._checkpoint_stage(
                    ctx,
                    "media_qa",
                    JobStage.QA_PASS,
                    "media_qa_passed",
                    media_summary,
                )
            elif verdict == "UNVERIFIED":
                media_qa_unverified = True
                qa_passed = False
                await self._checkpoint_stage(
                    ctx,
                    "media_qa",
                    JobStage.RENDERED,
                    "media_qa_unverified",
                    media_summary,
                )
            else:
                fail_details = {
                    **media_summary,
                    "run_credits_spent": total_credits_spent,
                }
                await _best_effort_checkpoint(
                    "media_qa",
                    JobStage.FAILED,
                    "media_qa_failed",
                    fail_details,
                )
                await _checkpoint_finalize_media_qa_failed()
                failed_list = media_summary["media_qa_failed_ids"] or [str(verdict)]
                raise PipelineExecutionError(
                    "Rendered video failed media QA: " + ", ".join(str(x) for x in failed_list),
                    status_code=422,
                    code="media_qa_failed",
                    details=fail_details,
                )

        if not render_checkpointed:
            await self._checkpoint_stage(
                ctx,
                "render",
                JobStage.RENDERED,
                "rendered",
                {
                    "render_plugin": render_plugin.manifest.id,
                    "total_frames": total_frames,
                    "dry_run": ctx.opts.dry_run,
                    "executed": render_manifest["executed"],
                    "output_mp4": render_manifest["output_mp4"],
                    "output_bytes": render_manifest["output_bytes"],
                },
            )
        await self._checkpoint_stage(
            ctx,
            "master",
            JobStage.MASTERED,
            "mastered",
            {
                "audio_master_plugin": audio_master_plugin.manifest.id,
                "filter_count": len(audio_filtergraph),
            },
        )
        await self._emit_hook(
            HookEvent.AFTER_RENDER,
            {"dry_run": ctx.opts.dry_run, "output_video": str(output_video_path)},
            ctx=ctx,
            stage=JobStage.MASTERED,
        )
        await self._emit_hook(
            HookEvent.BEFORE_EXPORT,
            {
                "dry_run": ctx.opts.dry_run,
                "clean_plate_export": effective_spec.project_meta.clean_plate_export,
                "export_plugin": export_plugin.manifest.id,
            },
            ctx=ctx,
            stage=JobStage.MASTERED,
        )

        live_render_qa_ok = (not ctx.opts.execute_render) or media_qa_verified
        if media_qa_unverified or (
            not ctx.opts.dry_run and ctx.opts.execute_render and qa_passed and not media_qa_verified
        ):
            final_stage = JobStage.RENDERED
        elif not qa_passed:
            final_stage = JobStage.FAILED
        elif ctx.opts.dry_run:
            final_stage = JobStage.QA_PASS
        else:
            final_stage = JobStage.EXPORTED

        # Persist write-only YouTube/C2PA/EU Art. 50 disclosure state atomically with finalize
        # step on live export only, recording c2pa_applied only when actual embedding succeeded.
        c2pa_applied = bool(export_manifest.get("c2pa_applied", False))
        disclosure_persisted = (
            not ctx.opts.dry_run and qa_passed and not media_qa_unverified and live_render_qa_ok
        )
        export_manifest["media_qa_verified"] = media_qa_verified
        export_manifest["disclosure_persisted"] = disclosure_persisted
        finalize_payload: dict[str, Any] = {
            "dry_run": ctx.opts.dry_run,
            "qa_passed": qa_passed,
            "disclosure_persisted": disclosure_persisted,
            "blocks_total": len(preflight.blocks),
            "blocks_cached": tts_state.blocks_cached,
            "blocks_synthesized": tts_state.blocks_synthesized,
            "credits_estimated": preflight.uncached_credits,
            "credits_spent": total_credits_spent,
        }
        if disclosure_persisted:
            safe_finalize_payload = redact_value(finalize_payload)
            finalize_task: asyncio.Task[tuple[dict[str, Any], dict[str, Any]]] = (
                asyncio.create_task(
                    asyncio.to_thread(
                        self.container.db.finalize_live_export_with_disclosure,
                        project_id=effective_spec.project_meta.id,
                        youtube_contains_synthetic_media=effective_youtube_synthetic_media,
                        c2pa_applied=c2pa_applied,
                        eu_ai_act_art50=bool(effective_spec.disclosure.eu_ai_act_art50_enabled),
                        job_id=ctx.job_id,
                        step_key="finalize",
                        stage=final_stage.value,
                        idempotency_key=f"{ctx.job_id}:finalize",
                        payload=safe_finalize_payload,
                    )
                )
            )
            try:
                await asyncio.shield(finalize_task)
            except asyncio.CancelledError:
                with contextlib.suppress(BaseException):
                    await _await_uninterruptibly(finalize_task)
                raise
            self._record_event(
                ctx.job_id,
                "pipeline_completed",
                stage=final_stage.value,
                run_events=ctx.run_events,
                **finalize_payload,
            )
        else:
            await self._checkpoint_stage(
                ctx,
                "finalize",
                final_stage,
                "pipeline_completed",
                finalize_payload,
            )
        await asyncio.to_thread(
            self.container.db.append_audit_log,
            "system",
            "pipeline_run",
            target=ctx.project_id,
            detail={
                "job_id": ctx.job_id,
                "final_stage": final_stage.value,
                "dry_run": ctx.opts.dry_run,
                "credits_spent": total_credits_spent,
            },
        )

        if not qa_passed and not media_qa_unverified and not ctx.opts.dry_run:
            qa_errors = [i.model_dump() for i in qa_critic_report.issues if i.severity == "ERROR"]
            raise PipelineExecutionError(
                "QA critic failed; refusing live export",
                status_code=422,
                code="qa_critic_failed",
                details={"issues": qa_errors, "error_count": qa_critic_report.error_count},
            )

        return PipelineRunResult(
            job_id=ctx.job_id,
            project_id=ctx.project_id,
            final_stage=final_stage,
            dry_run=ctx.opts.dry_run,
            qa_passed=qa_passed,
            blocks_total=len(preflight.blocks),
            blocks_cached=tts_state.blocks_cached,
            blocks_synthesized=tts_state.blocks_synthesized,
            credits_estimated=preflight.uncached_credits,
            credits_spent=total_credits_spent,
            composition_graph=composition_graph,
            render_bundle=render_bundle,
            export_manifest=export_manifest,
            hook_errors=ctx.hook_errors,
            events=ctx.run_events,
        )

    async def run(
        self,
        project_id: str,
        options: PipelineRunOptions | None = None,
        *,
        synthesizer: Callable[..., Any] | None = None,
    ) -> PipelineRunResult:
        """Execute the full 9-contract modular pipeline with budget safety and CAS resume."""
        opts = options or PipelineRunOptions()
        job_id = (opts.job_id or "").strip() or f"job_{uuid.uuid4().hex[:12]}"
        if not _SAFE_JOB_ID_RE.match(job_id):
            raise PipelineExecutionError(
                f"Invalid job_id '{job_id}': must match ^[A-Za-z0-9_-]{{1,64}}$",
                status_code=422,
                code="invalid_job_id",
            )
        if job_id in self._active_job_ids:
            raise PipelineExecutionError(
                f"Job '{job_id}' is already running",
                status_code=409,
                code="job_already_running",
                details={"job_id": job_id},
            )
        self._active_job_ids.add(job_id)
        try:
            ctx = _RunContext(
                job_id=job_id,
                project_id=project_id,
                opts=opts,
                render_dir=self._resolve_render_dir(
                    project_id,
                    job_id,
                    aspect_ratio=opts.aspect_ratio,
                ),
            )
            preflight = await _call_with_supported_kwargs(
                self._run_lint_and_preflight_phase,
                ctx,
                synthesizer=synthesizer,
            )
            tts_state = await self._run_tts_phase(ctx, preflight, synthesizer=synthesizer)
            return await self._run_compose_render_qa_export_phase(ctx, preflight, tts_state)
        finally:
            self._active_job_ids.discard(job_id)

    def has_persisted_hero_approval(self, project_id: str) -> bool:
        """Return True iff the stored project carries a non-stale persisted hero approval."""
        raw_spec, brand_kit, ad_campaign = self._load_raw_project_context(project_id)
        spec_base = resolve_effective_spec(raw_spec, brand_kit)
        if not bool(spec_base.extensions.get("hero_approved")):
            return False
        stored_digest = spec_base.extensions.get("hero_approved_digest")
        if isinstance(stored_digest, str) and stored_digest.strip():
            approval_safe_area = resolve_safe_area_rect(
                spec_base, safe_zones_path=self.container.safe_zones_path()
            )
            current_digest = _compute_hero_approval_digest(
                raw_spec,
                brand_kit=brand_kit,
                ad_campaign=ad_campaign,
                safe_area=approval_safe_area,
                now=datetime.now(UTC),
            )
            if stored_digest.strip() != current_digest:
                return False
        return True

    def approve_hero(
        self,
        project_id: str,
        *,
        contact_sheet_path: str | None = None,
        note: str | None = None,
        expected_updated_at: str | None = None,
    ) -> dict[str, Any]:
        """Atomically persist revision-bound hero approval so live TTS may proceed."""
        approved_at = ""
        approval_digest = ""

        def _apply_approval(
            live_row: dict[str, Any], now_iso: str
        ) -> tuple[str, str, str, str | None, str | None]:
            nonlocal approved_at, approval_digest
            try:
                live_spec = validate_stored_project_json(live_row["spec_json"])
            except ValidationError as exc:
                raise PipelineExecutionError(
                    f"Invalid project specification for '{project_id}': {exc}",
                    status_code=422,
                    code="invalid_project_spec",
                ) from exc

            normalized_live_spec = normalize_project_references(live_spec)
            live_brand_kit: BrandKitSpec | None = None
            if normalized_live_spec.project_meta.brand_kit_id is not None:
                bk_row = self.container.db.get_brand_kit(
                    normalized_live_spec.project_meta.brand_kit_id
                )
                if bk_row is not None:
                    live_brand_kit = BrandKitSpec.model_validate_json(bk_row["spec_json"])
            live_ad_campaign: AdCampaignSpec | None = None
            if normalized_live_spec.project_meta.ad_campaign_id is not None:
                ad_row = self.container.db.get_ad_campaign(
                    normalized_live_spec.project_meta.ad_campaign_id
                )
                if ad_row is not None:
                    live_ad_campaign = AdCampaignSpec.model_validate_json(ad_row["spec_json"])

            approved_at = now_iso
            approval_now = datetime.now(UTC)
            if contact_sheet_path is not None:
                sheet_meta = _read_contact_sheet_digest_meta(Path(contact_sheet_path))
                if sheet_meta is not None:
                    recorded_pid = sheet_meta.get("project_id")
                    if (
                        isinstance(recorded_pid, str)
                        and recorded_pid.strip()
                        and recorded_pid.strip() != project_id
                    ):
                        raise PipelineExecutionError(
                            f"Contact sheet belongs to project '{recorded_pid}', not "
                            f"'{project_id}'; generate a fresh hero contact sheet before approval.",
                            status_code=409,
                            code="hero_contact_sheet_stale",
                            details={
                                "project_id": project_id,
                                "sheet_project_id": recorded_pid,
                            },
                        )
                    from persiancraft.pipeline.preview_queue import (
                        compute_live_effective_composition_digest,
                        compute_project_revision_digest,
                    )

                    raw_sheet_ar = sheet_meta.get("aspect_ratio")
                    if raw_sheet_ar is None and isinstance(sheet_meta.get("canvas"), Mapping):
                        raw_sheet_ar = sheet_meta["canvas"].get("aspect_ratio")
                    recorded_ar: Literal["9:16", "16:9", "1:1", "4:5"] | None = None
                    if raw_sheet_ar == "9:16":
                        recorded_ar = "9:16"
                    elif raw_sheet_ar == "16:9":
                        recorded_ar = "16:9"
                    elif raw_sheet_ar == "1:1":
                        recorded_ar = "1:1"
                    elif raw_sheet_ar == "4:5":
                        recorded_ar = "4:5"
                    live_comp_digest = compute_live_effective_composition_digest(
                        self.container,
                        normalized_live_spec,
                        brand_kit=live_brand_kit,
                        ad_campaign=live_ad_campaign,
                        aspect_ratio=recorded_ar,
                        now=approval_now,
                    )
                    live_spec_digest = compute_project_revision_digest(normalized_live_spec)
                    raw_recorded_comp = sheet_meta.get(
                        "effective_composition_digest"
                    ) or sheet_meta.get("composition_digest")
                    raw_recorded_spec = sheet_meta.get("project_spec_digest") or sheet_meta.get(
                        "spec_digest"
                    )
                    comp_matches = (
                        isinstance(raw_recorded_comp, str)
                        and raw_recorded_comp.strip() == live_comp_digest
                    )
                    spec_matches = (
                        not isinstance(raw_recorded_spec, str)
                        or not raw_recorded_spec.strip()
                        or raw_recorded_spec.strip() == live_spec_digest
                    )
                    if not (comp_matches and spec_matches):
                        raise PipelineExecutionError(
                            "Hero contact sheet is stale for the current project, brand kit, "
                            "ad campaign schedule, or render configuration; generate a fresh "
                            "hero contact sheet before approval.",
                            status_code=409,
                            code="hero_contact_sheet_stale",
                            details={
                                "project_id": project_id,
                                "expected_composition_digest": live_comp_digest,
                                "sheet_composition_digest": (
                                    raw_recorded_comp.strip()
                                    if isinstance(raw_recorded_comp, str)
                                    else None
                                ),
                            },
                        )

            approval_safe_area = resolve_safe_area_rect(
                resolve_effective_spec(normalized_live_spec, live_brand_kit),
                safe_zones_path=self.container.safe_zones_path(),
            )
            approval_digest = _compute_hero_approval_digest(
                normalized_live_spec,
                brand_kit=live_brand_kit,
                ad_campaign=live_ad_campaign,
                safe_area=approval_safe_area,
                now=approval_now,
            )
            updated_extensions = dict(live_spec.extensions)
            updated_extensions["hero_approved"] = True
            updated_extensions["hero_approved_at"] = approved_at
            updated_extensions["hero_approved_digest"] = approval_digest
            if contact_sheet_path is not None:
                updated_extensions["hero_contact_sheet_path"] = redact_secrets(
                    str(contact_sheet_path)
                )
            if note is not None:
                updated_extensions["hero_approval_note"] = redact_secrets(str(note))

            try:
                raw_payload = json.loads(live_row["spec_json"])
            except json.JSONDecodeError:
                raw_payload = None
            if isinstance(raw_payload, dict):
                raw_payload["extensions"] = updated_extensions
                updated_spec = validate_stored_project_dict(raw_payload)
                serialized_spec_json = json.dumps(raw_payload, ensure_ascii=False)
            else:
                updated_spec = live_spec.model_copy(update={"extensions": updated_extensions})
                serialized_spec_json = serialize_project_spec_json(updated_spec)

            return (
                updated_spec.project_meta.title,
                updated_spec.project_meta.status.value,
                serialized_spec_json,
                updated_spec.project_meta.brand_kit_id,
                updated_spec.project_meta.ad_campaign_id,
            )

        try:
            updated_row = self.container.db.update_project_spec_atomic(
                project_id,
                _apply_approval,
                expected_updated_at=expected_updated_at,
            )
        except ProjectRevisionConflictError as exc:
            raise PipelineExecutionError(
                str(exc),
                status_code=409,
                code="stale_project_revision",
                details={
                    "project_id": project_id,
                    "expected_updated_at": exc.expected_updated_at,
                    "actual_updated_at": exc.actual_updated_at,
                },
            ) from exc

        if updated_row is None:
            raise PipelineExecutionError(
                f"Project '{project_id}' not found",
                status_code=404,
                code="project_not_found",
            )

        updated_at = str(updated_row["updated_at"])
        audit_detail: dict[str, Any] = {
            "project_id": project_id,
            "hero_approved": True,
            "hero_approved_at": approved_at,
            "hero_approved_digest": approval_digest,
            "updated_at": updated_at,
        }
        if contact_sheet_path is not None:
            audit_detail["hero_contact_sheet_path"] = redact_secrets(str(contact_sheet_path))
        if note is not None:
            audit_detail["hero_approval_note"] = redact_secrets(str(note))
        self.container.db.append_audit_log(
            "operator",
            "hero_approved",
            target=project_id,
            detail=audit_detail,
        )

        result: dict[str, Any] = {
            "ok": True,
            "project_id": project_id,
            "hero_approved": True,
            "hero_approved_at": approved_at,
            "hero_approved_digest": approval_digest,
            "updated_at": updated_at,
        }
        if contact_sheet_path is not None:
            result["hero_contact_sheet_path"] = str(contact_sheet_path)
        if note is not None:
            result["hero_approval_note"] = str(note)
        return redact_value(result)

    async def generate_preview_frames(
        self,
        project_id: str,
        *,
        preview_frames: Sequence[int] | None = None,
        contact_sheet: str | tuple[int, int] | None = None,
        aspect_ratio: Literal["9:16", "16:9", "1:1", "4:5"] | None = None,
        output_path: Path | None = None,
        frame_format: str = "jpeg",
        jpeg_quality: int = 85,
        preview_dispatcher: Callable[..., Any] | None = None,
        timeout_seconds: float = 90.0,
        expected_spec_digest: str | None = None,
        expected_legacy_spec_digest: str | None = None,
    ) -> dict[str, Any]:
        """Render or dispatch zero-credit preview frames / contact sheet without invoking TTS."""
        raw_spec, brand_kit, ad_campaign = await asyncio.to_thread(
            self._load_raw_project_context, project_id
        )
        from persiancraft.pipeline.preview_queue import (
            compute_effective_composition_digest,
            compute_legacy_project_revision_digest,
            compute_project_revision_digest,
        )

        project_spec_digest = compute_project_revision_digest(raw_spec)
        if expected_spec_digest is not None and project_spec_digest != expected_spec_digest:
            raise PipelineExecutionError(
                f"Project '{project_id}' spec revision changed before preview render executed.",
                status_code=409,
                code="preview_project_revision_mismatch",
                details={
                    "project_id": project_id,
                    "expected_spec_digest": expected_spec_digest,
                    "actual_spec_digest": project_spec_digest,
                },
            )
        if expected_legacy_spec_digest is not None:
            actual_legacy_digest = compute_legacy_project_revision_digest(raw_spec)
            if actual_legacy_digest != expected_legacy_spec_digest:
                raise PipelineExecutionError(
                    f"Project '{project_id}' spec revision changed before preview render executed.",
                    status_code=409,
                    code="preview_project_revision_mismatch",
                    details={
                        "project_id": project_id,
                        "expected_legacy_spec_digest": expected_legacy_spec_digest,
                        "actual_legacy_spec_digest": actual_legacy_digest,
                        "actual_spec_digest": project_spec_digest,
                    },
                )
        spec = resolve_effective_spec(raw_spec, brand_kit)
        effective_spec = _apply_aspect_ratio_override(spec, aspect_ratio)
        compile_now = datetime.now(UTC)
        composition_graph = await asyncio.to_thread(
            self.container.compositor.compile,
            effective_spec,
            brand_kit=brand_kit,
            ad_campaign=ad_campaign,
            safe_zones_path=self.container.safe_zones_path(),
            now=compile_now,
        )
        render_plugin: Any = self.container.registry.resolve(PluginKind.RENDER)
        preview_job_id = f"preview_{project_id}_{uuid.uuid4().hex[:8]}"
        (
            composition_graph,
            bundle_base,
            overlay_descriptors,
            _total_frames,
        ) = await asyncio.to_thread(
            self._build_render_bundle_base,
            job_id=preview_job_id,
            effective_spec=effective_spec,
            composition_graph=composition_graph,
            word_timeline=None,
            render_plugin=render_plugin,
            dry_run=True,
            audio_path=None,
        )
        effective_composition_digest = compute_effective_composition_digest(
            raw_spec,
            brand_kit=brand_kit,
            ad_campaign=ad_campaign,
            campaign_active=(ad_campaign is not None and ad_campaign.is_active_at(compile_now)),
            theme_pack=bundle_base.get("theme_pack"),
            render_profile=bundle_base.get("render_profile"),
            safe_area=composition_graph.safe_area,
        )
        bundle_payload: dict[str, Any] = {
            **bundle_base,
            "project_spec_digest": project_spec_digest,
            "effective_composition_digest": effective_composition_digest,
            "credits_spent": 0,
            "audio_blocks": [],
            "audio_duck_windows": composition_graph.audio_duck_windows,
            "plugins": {
                "overlay": sorted({str(d["plugin_id"]) for d in overlay_descriptors}),
                "render": render_plugin.manifest.id,
            },
        }

        if output_path is None:
            preview_dir = self._resolve_preview_dir(project_id, preview_job_id)
            default_ext = ".png" if frame_format == "png" else ".jpg"
            default_name = (
                f"contact_sheet{default_ext}"
                if contact_sheet is not None
                else f"preview{default_ext}"
            )
            target_output = preview_dir / default_name
        else:
            preview_dir = self._resolve_preview_dir(project_id, preview_job_id)
            target_output = Path(output_path)

        if self.container.settings.split_render_worker:
            active_dispatcher = preview_dispatcher or self._preview_dispatcher
            if active_dispatcher is None:
                raise PipelineExecutionError(
                    "Local preview rendering is blocked when split_render_worker=True and no "
                    "preview_dispatcher is configured.",
                    status_code=409,
                    code="split_render_worker_blocked",
                    details={"split_render_worker": True, "project_id": project_id},
                )
            bundle_path = preview_dir / "preview_bundle.json"
            await asyncio.to_thread(_write_json_atomic, bundle_path, bundle_payload)
            try:
                dispatch_res = await _call_async_or_thread(
                    active_dispatcher,
                    bundle_payload=bundle_payload,
                    bundle_path=bundle_path,
                    output_path=target_output,
                    preview_frames=(
                        list(preview_frames) if preview_frames is not None else None
                    ),
                    contact_sheet=contact_sheet,
                    frame_format=frame_format,
                    jpeg_quality=jpeg_quality,
                    aspect_ratio=effective_spec.project_meta.aspect_ratio,
                    timeout_seconds=timeout_seconds,
                    expected_spec_digest=project_spec_digest,
                    expected_composition_digest=effective_composition_digest,
                )
            except PipelineExecutionError:
                raise
            except ValueError as exc:
                raise PipelineExecutionError(
                    f"Invalid preview render options: {exc}",
                    status_code=400,
                    code="invalid_preview_options",
                ) from exc
            except Exception as exc:
                raise PipelineExecutionError(
                    f"Preview worker dispatch failed: {exc}",
                    status_code=502,
                    code="preview_dispatch_failed",
                    details={"project_id": project_id, "delegated_to": "persiancraft-render"},
                ) from exc

            if not isinstance(dispatch_res, dict) or dispatch_res.get("ok") is not True:
                raise PipelineExecutionError(
                    "Preview dispatcher did not return ok=True.",
                    status_code=502,
                    code="preview_dispatch_invalid_response",
                    details={"project_id": project_id, "delegated_to": "persiancraft-render"},
                )
            raw_images = dispatch_res.get("images")
            if not isinstance(raw_images, (list, tuple)):
                raw_images = []
            images = [str(p) for p in raw_images if isinstance(p, (str, Path)) and str(p).strip()]
            if not images:
                raise PipelineExecutionError(
                    "Preview dispatcher returned no rendered preview images.",
                    status_code=502,
                    code="preview_dispatch_invalid_response",
                    details={"project_id": project_id, "delegated_to": "persiancraft-render"},
                )

            dispatched_comp_digest = (
                str(dispatch_res["effective_composition_digest"]).strip()
                if isinstance(dispatch_res.get("effective_composition_digest"), str)
                and str(dispatch_res["effective_composition_digest"]).strip()
                else effective_composition_digest
            )
            dispatched_spec_digest = (
                str(dispatch_res["project_spec_digest"]).strip()
                if isinstance(dispatch_res.get("project_spec_digest"), str)
                and str(dispatch_res["project_spec_digest"]).strip()
                else project_spec_digest
            )

            resolved_contact_sheet_path: str | None = None
            if contact_sheet is not None:
                raw_sheet_path = dispatch_res.get("contact_sheet_path") or dispatch_res.get(
                    "output_path"
                )
                if isinstance(raw_sheet_path, (str, Path)) and str(raw_sheet_path).strip():
                    resolved_contact_sheet_path = str(raw_sheet_path)
                else:
                    resolved_contact_sheet_path = images[-1]
                await asyncio.to_thread(
                    _write_contact_sheet_digest_meta,
                    Path(resolved_contact_sheet_path),
                    project_id=project_id,
                    aspect_ratio=effective_spec.project_meta.aspect_ratio,
                    project_spec_digest=dispatched_spec_digest,
                    effective_composition_digest=dispatched_comp_digest,
                    generated_at_utc=compile_now.isoformat(),
                    overwrite=False,
                )

            sheet_label = (
                f"{contact_sheet[0]}x{contact_sheet[1]}"
                if isinstance(contact_sheet, tuple) and len(contact_sheet) == 2
                else contact_sheet
            )
            step_payload: dict[str, Any] = {
                "project_id": project_id,
                "aspect_ratio": effective_spec.project_meta.aspect_ratio,
                "bundle_path": str(bundle_path),
                "preview_frames": list(preview_frames) if preview_frames is not None else None,
                "contact_sheet": sheet_label,
                "frame_format": frame_format,
                "jpeg_quality": jpeg_quality,
                "delegated_to": "persiancraft-render",
                "images": images,
                "contact_sheet_path": resolved_contact_sheet_path,
                "credits_spent": 0,
            }
            await self._persist_step_async(
                preview_job_id,
                "dispatched_preview_render",
                JobStage.PREVIEW_LOCAL,
                step_payload,
            )
            return redact_value(
                {
                    "ok": True,
                    "mode": "dispatched",
                    "delegated_to": "persiancraft-render",
                    "project_id": project_id,
                    "job_id": preview_job_id,
                    "aspect_ratio": effective_spec.project_meta.aspect_ratio,
                    "width": effective_spec.project_meta.width,
                    "height": effective_spec.project_meta.height,
                    "bundle_path": str(bundle_path),
                    "project_spec_digest": dispatched_spec_digest,
                    "effective_composition_digest": dispatched_comp_digest,
                    "images": images,
                    "contact_sheet_path": resolved_contact_sheet_path,
                    "elapsed_ms": dispatch_res.get("elapsed_ms"),
                    "credits_spent": 0,
                }
            )

        exec_preview_fn = getattr(render_plugin, "execute_preview_frames", None)
        if not callable(exec_preview_fn):
            raise PipelineExecutionError(
                f"Active render plugin '{render_plugin.manifest.id}' does not expose "
                "execute_preview_frames()",
                status_code=400,
                code="preview_render_unavailable",
            )

        try:
            async with self.container.governor.acquire_heavy_lock(
                "preview_render",
                enforce_t3_circuit_breaker=self.container.settings.min_free_ram_mib >= 400,
            ):
                preview_res = await _run_in_thread_held_until_settled(
                    _call_with_supported_kwargs,
                    exec_preview_fn,
                    bundle_payload,
                    target_output,
                    preview_frames=preview_frames,
                    contact_sheet=contact_sheet,
                    assets_root=self.container.settings.resolved_assets_dir(),
                    frame_format=frame_format,
                    jpeg_quality=jpeg_quality,
                    timeout_seconds=timeout_seconds,
                )
        except InsufficientResourcesError as exc:
            raise PipelineExecutionError(
                str(exc),
                status_code=503,
                code="insufficient_resources",
            ) from exc
        except ResourceGovernorError as exc:
            raise PipelineExecutionError(
                str(exc),
                status_code=503,
                code="resource_admission_denied",
            ) from exc
        except ValueError as exc:
            raise PipelineExecutionError(
                f"Invalid preview render options: {exc}",
                status_code=400,
                code="invalid_preview_options",
            ) from exc
        except RuntimeError as exc:
            raise PipelineExecutionError(
                f"Preview frame rendering failed: {exc}",
                status_code=422,
                code="preview_render_failed",
            ) from exc

        res_dict = preview_res if isinstance(preview_res, dict) else {}
        images = [str(p) for p in (res_dict.get("images") or [])]
        resolved_contact_sheet_path = None
        if contact_sheet is not None:
            raw_sheet_path = res_dict.get("contact_sheet_path") or res_dict.get("output_path")
            if isinstance(raw_sheet_path, str) and raw_sheet_path.strip():
                resolved_contact_sheet_path = raw_sheet_path
            elif images:
                resolved_contact_sheet_path = images[-1]
            if resolved_contact_sheet_path is not None:
                await asyncio.to_thread(
                    _write_contact_sheet_digest_meta,
                    Path(resolved_contact_sheet_path),
                    project_id=project_id,
                    aspect_ratio=effective_spec.project_meta.aspect_ratio,
                    project_spec_digest=project_spec_digest,
                    effective_composition_digest=effective_composition_digest,
                    generated_at_utc=compile_now.isoformat(),
                    overwrite=True,
                )

        return redact_value(
            {
                "ok": True,
                "mode": "rendered",
                "project_id": project_id,
                "aspect_ratio": effective_spec.project_meta.aspect_ratio,
                "width": effective_spec.project_meta.width,
                "height": effective_spec.project_meta.height,
                "project_spec_digest": project_spec_digest,
                "effective_composition_digest": effective_composition_digest,
                "images": images,
                "contact_sheet_path": resolved_contact_sheet_path,
                "elapsed_ms": res_dict.get("elapsed_ms"),
                "credits_spent": 0,
            }
        )

    async def generate_hero_contact_sheet(
        self,
        project_id: str,
        *,
        cols: int = 3,
        rows: int = 2,
        aspect_ratio: Literal["9:16", "16:9", "1:1", "4:5"] | None = None,
        output_path: Path | None = None,
        frame_format: str = "jpeg",
        jpeg_quality: int = 85,
        preview_dispatcher: Callable[..., Any] | None = None,
        timeout_seconds: float = 90.0,
    ) -> dict[str, Any]:
        """Generate a zero-credit cols x rows hero contact sheet for visual approval."""
        return await self.generate_preview_frames(
            project_id,
            contact_sheet=(cols, rows),
            aspect_ratio=aspect_ratio,
            output_path=output_path,
            frame_format=frame_format,
            jpeg_quality=jpeg_quality,
            preview_dispatcher=preview_dispatcher,
            timeout_seconds=timeout_seconds,
        )
