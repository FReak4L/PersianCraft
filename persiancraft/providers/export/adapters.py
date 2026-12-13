"""Multi-platform publish sheets and zero-dep OTIO v0.16 / FCPXML 1.10 agency timeline export."""

from __future__ import annotations

import json
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import quote

from persiancraft.core.domain import (
    EU_AI_ACT_ART50_ENFORCEABLE_DATE,
    CompositionGraphV1,
    PluginKind,
    PluginManifest,
    ProjectSpecV1,
    VoiceProvenance,
)
from persiancraft.core.plugins import PluginRegistry

_YT_TITLE_MAX = 100
_YT_DESC_MAX = 5000
_REELS_CAPTION_MAX = 2200
_TIKTOK_CAPTION_MAX = 2200
_APARAT_TITLE_MAX = 100
_APARAT_DESC_MAX = 3000
_APARAT_MAX_TAGS = 10
_TELEGRAM_CAPTION_MAX = 1024
_YOUTUBE_STUDIO_UPLOAD_DEEP_LINK = "https://studio.youtube.com/channel/UC/videos/upload?d=ud"

_ZWNJ = "\u200c"
_SAFE_PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_ILLEGAL_XML_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
_OTIO_TRANSITION_MAP: dict[str, str] = {
    "crossfade": "SMPTE_Dissolve",
    "slide_rtl": "Custom_Transition",
    "zoom_through": "Custom_Transition",
    "wipe": "Custom_Transition",
}
_FCPXML_TRANSITION_MAP: dict[str, tuple[str, str, str]] = {
    "crossfade": (
        "r_fx_crossfade",
        "Cross Dissolve",
        (
            ".../Transitions.localized/Dissolves.localized/"
            "Cross Dissolve.localized/Cross Dissolve.motn"
        ),
    ),
    "wipe": (
        "r_fx_wipe",
        "Wipe",
        ".../Transitions.localized/Wipes.localized/Edge Wipe.localized/Edge Wipe.motn",
    ),
    "slide_rtl": (
        "r_fx_slide",
        "Slide",
        ".../Transitions.localized/Movements.localized/Slide.localized/Slide.motn",
    ),
}
_PUBLISH_SHEET_CAPABILITIES: frozenset[str] = frozenset({"publish_sheet", "youtube_shorts"})


def resolve_publish_sheet_exporter(registry: PluginRegistry) -> Any | None:
    """Return the first enabled EXPORT plugin supporting social publish sheets, or None.

    Walks ``registry.resolve_chain(PluginKind.EXPORT)`` and requires ``publish_sheet`` or
    ``youtube_shorts`` capability plus ``build_export_manifest`` so timeline-only exporters
    such as ``opentimeline_export`` are never substituted into publish-sheet flows.
    """
    for plugin in registry.resolve_chain(PluginKind.EXPORT):
        capabilities = getattr(plugin.manifest, "capabilities", ())
        if any(cap in _PUBLISH_SHEET_CAPABILITIES for cap in capabilities) and callable(
            getattr(plugin, "build_export_manifest", None)
        ):
            return plugin
    return None


def build_youtube_status_update_payload(
    existing_status: Mapping[str, Any] | None,
    *,
    contains_synthetic_media: bool,
    privacy_status: str | None = None,
) -> dict[str, Any]:
    """Build a YouTube ``videos.update(part="status")`` payload via read-modify-write.

    Preserves existing status fields (``privacyStatus``, ``embeddable``,
    ``publicStatsViewable``, ``license``, etc.) so updating ``containsSyntheticMedia``
    never clobbers previously configured YouTube metadata.
    """
    if existing_status is not None and not isinstance(existing_status, Mapping):
        raise TypeError(
            f"existing_status must be a Mapping or None, got {type(existing_status).__name__}"
        )
    merged: dict[str, Any] = dict(existing_status) if existing_status is not None else {}
    if privacy_status is not None:
        merged["privacyStatus"] = privacy_status
    elif not merged.get("privacyStatus"):
        merged["privacyStatus"] = "private"
    merged["containsSyntheticMedia"] = bool(contains_synthetic_media)
    return merged


def _truncate_persian_caption(
    text: str,
    max_chars: int = _TELEGRAM_CAPTION_MAX,
) -> tuple[str, bool]:
    """Truncate text to <= max_chars at a word boundary without splitting Persian ZWNJ words."""
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    if len(text) <= max_chars:
        return text, False
    if max_chars == 1:
        return "…", True

    limit = max_chars - 1
    prefix = text[:limit]

    if text[limit].isspace():
        candidate = prefix.rstrip().rstrip(_ZWNJ)
        if candidate:
            return f"{candidate}…", True

    last_ws = -1
    for idx in range(len(prefix) - 1, -1, -1):
        if prefix[idx].isspace():
            last_ws = idx
            break

    if last_ws > 0:
        candidate = prefix[:last_ws].rstrip().rstrip(_ZWNJ)
        if candidate:
            return f"{candidate}…", True

    # No whitespace boundary available; avoid splitting directly across a ZWNJ join.
    cut = limit
    if cut > 0 and (text[cut] == _ZWNJ or prefix[cut - 1] == _ZWNJ):
        zwnj_idx = prefix.rfind(_ZWNJ)
        if zwnj_idx > 0:
            cut = zwnj_idx
    hard = prefix[:cut].rstrip().rstrip(_ZWNJ)
    if not hard:
        hard = prefix[:limit]
    return f"{hard}…", True


def _validate_fps(fps: int) -> int:
    if isinstance(fps, bool) or not isinstance(fps, int) or fps <= 0:
        raise ValueError(f"fps must be a positive integer, got {fps!r}")
    return fps


def _ms_to_frames(ms: int, fps: int, *, min_frames: int = 0) -> int:
    """Convert milliseconds to exact integer frames via rational arithmetic (zero float drift)."""
    valid_fps = _validate_fps(fps)
    frames = int(round(Fraction(max(0, ms) * valid_fps, 1000)))
    return max(min_frames, frames)


def _sanitize_timeline_text(value: str) -> str:
    """Strip NUL bytes and illegal XML 1.0 control/surrogate characters while preserving UTF-8."""
    if not value:
        return ""
    return _ILLEGAL_XML_CTRL_RE.sub("", value)


def _has_control_or_unsafe_chars(raw: str) -> bool:
    for ch in raw:
        cp = ord(ch)
        if cp < 0x20 or cp == 0x7F:
            return True
    return False


def _sanitize_media_prefix(media_dir_prefix: str) -> str:
    """Validate and normalize an optional relative media directory prefix."""
    if not media_dir_prefix:
        return ""
    if (
        _has_control_or_unsafe_chars(media_dir_prefix)
        or "\\" in media_dir_prefix
        or ":" in media_dir_prefix
        or "?" in media_dir_prefix
        or "#" in media_dir_prefix
        or "%" in media_dir_prefix
        or media_dir_prefix.startswith(("/", "~"))
    ):
        raise ValueError("Unsafe media_dir_prefix rejected")

    segments = [seg for seg in media_dir_prefix.split("/") if seg]
    for seg in segments:
        if seg in (".", "..") or seg.startswith("."):
            raise ValueError("Unsafe media_dir_prefix segment rejected")
    return "/".join(segments)


def _sanitize_asset_ref(raw_ref: str | None, *, media_dir_prefix: str = "") -> str | None:
    """Sanitize a media asset reference into a safe relative URL, or return None if unsafe."""
    clean_prefix = _sanitize_media_prefix(media_dir_prefix)
    if not isinstance(raw_ref, str):
        return None
    stripped = raw_ref.strip()
    if not stripped:
        return None
    lower = stripped.lower()
    if (
        _has_control_or_unsafe_chars(stripped)
        or "\\" in stripped
        or "://" in stripped
        or lower.startswith("file:")
        or ":" in stripped
        or "?" in stripped
        or "#" in stripped
        or "%" in stripped
        or stripped.startswith(("/", "~"))
    ):
        return None

    segments = stripped.split("/")
    if any(seg in ("", ".", "..") or seg.startswith(".") for seg in segments):
        return None

    if clean_prefix:
        rel_path = f"{clean_prefix}/{'/'.join(segments)}"
    elif segments[0] == "assets":
        rel_path = "/".join(segments)
    else:
        rel_path = f"assets/{'/'.join(segments)}"
    return quote(rel_path, safe="/._-")


def _rational_time(frames: int, fps: int) -> dict[str, Any]:
    return {
        "OTIO_SCHEMA": "RationalTime.1",
        "rate": float(fps),
        "value": float(frames),
    }


def _time_range(start_frames: int, duration_frames: int, fps: int) -> dict[str, Any]:
    return {
        "OTIO_SCHEMA": "TimeRange.1",
        "start_time": _rational_time(start_frames, fps),
        "duration": _rational_time(duration_frames, fps),
    }


def _atomic_write_text(target: Path, content: str) -> int:
    """Atomically write UTF-8 text via sibling temporary file + fsync + os.replace."""
    encoded = content.encode("utf-8")
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return len(encoded)


class MultiPlatformExportProvider:
    """Generates compliant export manifests for Shorts, Reels, TikTok, Aparat, and Telegram."""

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="multi_platform_export",
            kind=PluginKind.EXPORT,
            name="Multi-Platform Shorts/Reels/TikTok/Aparat/Telegram Export Provider",
            version="1.1.0",
            enabled=True,
            priority=10,
            ram_budget_mb=32,
            requires_network=False,
            requires_subprocess=False,
            capabilities=[
                "publish_sheet",
                "youtube_shorts",
                "instagram_reels",
                "tiktok",
                "aparat",
                "telegram_channel",
                "paid_product_placement",
                "synthetic_disclosure_checklist",
            ],
            config={"youtube_default_privacy": "private"},
            description=(
                "Builds upload-safe private YT Shorts, Reels, TikTok, Aparat, and "
                "Telegram Channel publish sheets."
            ),
        )

    def healthcheck(self) -> dict[str, Any]:
        return {
            "ok": True,
            "platforms": [
                "youtube_shorts",
                "instagram_reels",
                "tiktok",
                "aparat",
                "telegram_channel",
            ],
            "youtube_default_privacy": "private",
        }

    def build_export_manifest(
        self,
        spec: ProjectSpecV1,
        graph: CompositionGraphV1,
    ) -> dict[str, Any]:
        paid_placement = bool(
            spec.disclosure.has_paid_product_placement or graph.auto_paid_placement_triggered
        )
        requires_synthetic = spec.disclosure.requires_youtube_synthetic_label()

        title = spec.project_meta.title.strip()
        summary_lines = [b.display_text.strip() for b in spec.beats[:3] if b.display_text.strip()]
        base_description = "\n".join(summary_lines) or title

        yt_checklist: list[str] = [
            "Upload video as privacyStatus='private' and verify audio/caption sync.",
        ]
        if paid_placement:
            yt_checklist.append(
                "Verify 'Paid promotion' / hasPaidProductPlacement flag is enabled in YT Studio."
            )
        if requires_synthetic:
            yt_checklist.append(
                "MANDATORY: Open YouTube Studio and enable 'Altered or synthetic content' "
                "disclosure before switching visibility from private to public."
            )

        yt_title_valid = 0 < len(title) <= _YT_TITLE_MAX
        yt_desc_valid = len(base_description) <= _YT_DESC_MAX
        reels_caption = f"{title}\n\n{base_description}"
        reels_valid = len(reels_caption) <= _REELS_CAPTION_MAX
        tiktok_caption = f"{title} — {summary_lines[0]}" if summary_lines else title
        tiktok_valid = len(tiktok_caption) <= _TIKTOK_CAPTION_MAX

        aparat_title_valid = 0 < len(title) <= _APARAT_TITLE_MAX
        aparat_desc_valid = len(base_description) <= _APARAT_DESC_MAX

        raw_tg_caption = (
            f"{title}\n\n{base_description}"
            if base_description and base_description != title
            else title
        )
        tg_caption, tg_truncated = _truncate_persian_caption(
            raw_tg_caption,
            max_chars=_TELEGRAM_CAPTION_MAX,
        )
        telegram_caption_valid = 0 < len(tg_caption) <= _TELEGRAM_CAPTION_MAX

        youtube_shorts: dict[str, Any] = {
            "privacyStatus": "private",
            "hasPaidProductPlacement": paid_placement,
            "title": title,
            "title_char_count": len(title),
            "title_max_chars": _YT_TITLE_MAX,
            "title_valid": yt_title_valid,
            "description": base_description,
            "description_char_count": len(base_description),
            "description_max_chars": _YT_DESC_MAX,
            "description_valid": yt_desc_valid,
            "requires_synthetic_disclosure": requires_synthetic,
            "studio_disclosure_confirmed": spec.disclosure.studio_disclosure_confirmed,
            "studio_deep_link": _YOUTUBE_STUDIO_UPLOAD_DEEP_LINK if requires_synthetic else None,
            "publish_checklist": yt_checklist,
            "api_v3_status_patch": {
                "privacyStatus": "private",
                "containsSyntheticMedia": requires_synthetic,
            },
            "api_v3_status_update_strategy": "read_modify_write",
            "api_v3_preserved_status_fields": [
                "privacyStatus",
                "embeddable",
                "publicStatsViewable",
                "license",
            ],
            "api_v3_paid_placement_details": {
                "hasPaidProductPlacement": paid_placement,
            },
            "contains_synthetic_media_write_only": True,
            "persist_disclosure_in_sqlite_required": True,
            "youtube_synthetic_media_submitted": (
                spec.disclosure.youtube_synthetic_media_submitted
            ),
        }

        c2pa_actions = spec.disclosure.build_c2pa_actions_assertion()
        primary_action = c2pa_actions["data"]["actions"][0]
        c2pa_policy: dict[str, Any] = {
            "inject_c2pa": bool(spec.disclosure.c2pa_explicit_opt_in),
            "exempt_from_mandatory_c2pa": not requires_synthetic,
            "spec_version": spec.disclosure.c2pa_spec_version,
            "actions_assertion": c2pa_actions,
            "digital_source_type": primary_action.get("digitalSourceType"),
            "irreversible_studio_warning": (
                "WARNING: Embedding C2PA metadata triggers an irreversible synthetic-media "
                "label in YouTube Studio even for exempt creator-clone or animation videos. "
                "Leave c2pa_explicit_opt_in=False unless explicitly opting in."
            ),
        }

        eu_enabled = bool(spec.disclosure.eu_ai_act_art50_enabled)
        eu_requires_marker = bool(
            eu_enabled
            and (
                requires_synthetic
                or spec.disclosure.voice_provenance == VoiceProvenance.OWN_CLONE
            )
        )
        eu_checklist: list[str] = []
        if eu_enabled:
            eu_checklist.append(
                f"EU AI Act Art. 50 (enforceable {EU_AI_ACT_ART50_ENFORCEABLE_DATE}): "
                "disclose AI-generated or manipulated audio/visual content clearly prior "
                "to EU publication."
            )
            if spec.disclosure.preserve_audio_provenance_watermark:
                eu_checklist.append(
                    "Preserve machine-readable audio provenance watermark without stripping."
                )
            if eu_requires_marker:
                eu_checklist.append(
                    "Attach visible or audible AI disclosure marker for synthetic/cloned voice."
                )

        eu_ai_act_art50: dict[str, Any] = {
            "enabled": eu_enabled,
            "enforceable_since": EU_AI_ACT_ART50_ENFORCEABLE_DATE,
            "requires_disclosure_marker": eu_requires_marker,
            "preserve_audio_provenance_watermark": bool(
                spec.disclosure.preserve_audio_provenance_watermark
            ),
            "compliance_checklist": eu_checklist,
        }

        instagram_reels: dict[str, Any] = {
            "caption": reels_caption,
            "caption_char_count": len(reels_caption),
            "caption_max_chars": _REELS_CAPTION_MAX,
            "caption_valid": reels_valid,
            "paid_partnership_label": paid_placement,
            "ai_info_label_required": requires_synthetic,
            "safe_zone_profile": "instagram_reels",
        }

        tiktok: dict[str, Any] = {
            "caption": tiktok_caption,
            "caption_char_count": len(tiktok_caption),
            "caption_max_chars": _TIKTOK_CAPTION_MAX,
            "caption_valid": tiktok_valid,
            "branded_content_toggle": paid_placement,
            "aigc_disclosure_toggle": requires_synthetic,
            "safe_zone_profile": "tiktok",
        }

        aspect_ratio = spec.project_meta.aspect_ratio
        aparat: dict[str, Any] = {
            "title": title,
            "title_char_count": len(title),
            "title_max_chars": _APARAT_TITLE_MAX,
            "title_valid": aparat_title_valid,
            "description": base_description,
            "description_char_count": len(base_description),
            "description_max_chars": _APARAT_DESC_MAX,
            "description_valid": aparat_desc_valid,
            "max_tags": _APARAT_MAX_TAGS,
            "aspect_ratio": aspect_ratio,
            "safe_zone_profile": (
                "aparat_16x9" if aspect_ratio == "16:9" else graph.safe_zone_profile
            ),
            "category_hint": str(spec.extensions.get("genre_capsule_id") or "education"),
            "paid_promotion_notice": paid_placement,
            "synthetic_disclosure_notice": requires_synthetic,
            "recommended_resolution": f"{spec.project_meta.width}x{spec.project_meta.height}",
            "fps": spec.project_meta.fps,
        }

        telegram_channel: dict[str, Any] = {
            "caption": tg_caption,
            "raw_caption_char_count": len(raw_tg_caption),
            "caption_char_count": len(tg_caption),
            "caption_max_chars": _TELEGRAM_CAPTION_MAX,
            "caption_truncated": tg_truncated,
            "caption_valid": telegram_caption_valid,
            "raw_caption_within_limit": len(raw_tg_caption) <= _TELEGRAM_CAPTION_MAX,
            "aspect_ratio": aspect_ratio,
            "safe_zone_profile": (
                "square_1x1" if aspect_ratio == "1:1" else graph.safe_zone_profile
            ),
            "parse_mode": "HTML",
            "paid_promotion_notice": paid_placement,
            "synthetic_disclosure_notice": requires_synthetic,
        }

        all_char_limits_valid = (
            yt_title_valid and yt_desc_valid and reels_valid and tiktok_valid
        )
        all_extended_limits_valid = (
            all_char_limits_valid
            and aparat_title_valid
            and aparat_desc_valid
            and telegram_caption_valid
        )

        return {
            "schema_version": "1.0",
            "project_id": spec.project_meta.id,
            "provider_id": self.manifest.id,
            "safe_zone_profile": graph.safe_zone_profile,
            "clean_plate_export": spec.project_meta.clean_plate_export,
            "all_char_limits_valid": all_char_limits_valid,
            "all_extended_limits_valid": all_extended_limits_valid,
            "youtube_shorts": youtube_shorts,
            "instagram_reels": instagram_reels,
            "tiktok": tiktok,
            "aparat": aparat,
            "telegram_channel": telegram_channel,
            "c2pa_policy": c2pa_policy,
            "eu_ai_act_art50": eu_ai_act_art50,
        }


class OpenTimelineExportProvider:
    """Zero-dependency OpenTimelineIO (.otio v0.16 JSON) and FCPXML 1.10 timeline exporter."""

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="opentimeline_export",
            kind=PluginKind.EXPORT,
            name="Zero-Dep OpenTimelineIO (.otio) & FCPXML 1.10 Export Provider",
            version="1.0.0",
            enabled=True,
            priority=20,
            ram_budget_mb=32,
            requires_network=False,
            requires_subprocess=False,
            capabilities=[
                "otio_v016_json",
                "fcpxml_1_10",
                "davinci_resolve",
                "premiere_pro",
                "kdenlive",
                "zero_cpp_deps",
            ],
            config={"otio_version": "0.16", "fcpxml_version": "1.10"},
            description=(
                "Pure-stdlib OpenTimelineIO (.otio v0.16 JSON) and FCPXML 1.10 timeline "
                "exporter for DaVinci Resolve, Premiere Pro, and Kdenlive."
            ),
        )

    def healthcheck(self) -> dict[str, Any]:
        return {
            "ok": True,
            "formats": ["otio", "fcpxml"],
            "otio_schema": "Timeline.1",
            "fcpxml_version": "1.10",
            "zero_cpp_deps": True,
        }

    def build_otio_dict(
        self,
        spec: ProjectSpecV1,
        graph: CompositionGraphV1,
        *,
        audio_asset_ref: str | None = None,
        media_dir_prefix: str = "",
    ) -> dict[str, Any]:
        """Build a valid OpenTimelineIO v0.16 Timeline.1 JSON dictionary."""
        fps = _validate_fps(spec.project_meta.fps)
        _sanitize_media_prefix(media_dir_prefix)

        safe_title = _sanitize_timeline_text(spec.project_meta.title.strip()) or "Untitled"
        safe_project_id = _sanitize_timeline_text(spec.project_meta.id)
        safe_style_pack = _sanitize_timeline_text(spec.project_meta.style_pack_id)

        beat_frames = [
            _ms_to_frames(beat.target_duration_ms, fps, min_frames=1) for beat in spec.beats
        ]
        total_frames = sum(beat_frames)
        total_duration_ms = sum(beat.target_duration_ms for beat in spec.beats)

        video_children: list[dict[str, Any]] = []
        for idx, (beat, dur_frames) in enumerate(zip(spec.beats, beat_frames, strict=True)):
            safe_beat_id = _sanitize_timeline_text(beat.id)
            safe_display = _sanitize_timeline_text(beat.display_text)
            safe_scene_type = _sanitize_timeline_text(beat.scene_type)

            if idx > 0 and beat.transition_in != "cut" and beat.transition_ms > 0:
                prev_dur_frames = beat_frames[idx - 1]
                req_trans_frames = _ms_to_frames(beat.transition_ms, fps, min_frames=1)
                max_in = prev_dur_frames // 2
                max_out = dur_frames // 2
                in_frames = min(req_trans_frames // 2, max_in)
                out_frames = min(req_trans_frames - (req_trans_frames // 2), max_out)
                if in_frames > 0 or out_frames > 0:
                    video_children.append(
                        {
                            "OTIO_SCHEMA": "Transition.1",
                            "name": f"{safe_beat_id}_{beat.transition_in}",
                            "transition_type": _OTIO_TRANSITION_MAP.get(
                                beat.transition_in,
                                "SMPTE_Dissolve",
                            ),
                            "in_offset": _rational_time(in_frames, fps),
                            "out_offset": _rational_time(out_frames, fps),
                            "metadata": {
                                "persiancraft": {
                                    "transition_in": beat.transition_in,
                                    "requested_transition_ms": beat.transition_ms,
                                }
                            },
                        }
                    )

            first_ref = beat.asset_refs[0] if beat.asset_refs else None
            safe_ref = _sanitize_asset_ref(first_ref, media_dir_prefix=media_dir_prefix)
            if safe_ref is not None:
                media_ref: dict[str, Any] = {
                    "OTIO_SCHEMA": "ExternalReference.1",
                    "name": safe_ref.rsplit("/", 1)[-1],
                    "target_url": safe_ref,
                    "available_range": _time_range(0, dur_frames, fps),
                    "metadata": {},
                }
            else:
                media_ref = {
                    "OTIO_SCHEMA": "MissingReference.1",
                    "name": "",
                    "metadata": {
                        "persiancraft": {
                            "procedural_scene_type": safe_scene_type,
                        }
                    },
                }

            clip_markers: list[dict[str, Any]] = []
            if beat.is_hook:
                clip_markers.append(
                    {
                        "OTIO_SCHEMA": "Marker.2",
                        "name": "[hook]",
                        "color": "RED",
                        "marked_range": _time_range(0, 1, fps),
                        "metadata": {
                            "persiancraft": {
                                "beat_id": safe_beat_id,
                                "is_hook": True,
                            }
                        },
                    }
                )
            if safe_display:
                clip_markers.append(
                    {
                        "OTIO_SCHEMA": "Marker.2",
                        "name": safe_display,
                        "color": "CYAN",
                        "marked_range": _time_range(0, dur_frames, fps),
                        "metadata": {
                            "persiancraft": {
                                "beat_id": safe_beat_id,
                                "kind": "caption",
                            }
                        },
                    }
                )

            video_children.append(
                {
                    "OTIO_SCHEMA": "Clip.2",
                    "name": safe_beat_id,
                    "source_range": _time_range(0, dur_frames, fps),
                    "media_references": {"DEFAULT_MEDIA": media_ref},
                    "active_media_reference_key": "DEFAULT_MEDIA",
                    "markers": clip_markers,
                    "effects": [],
                    "metadata": {
                        "persiancraft": {
                            "beat_id": safe_beat_id,
                            "scene_type": safe_scene_type,
                            "display_text": safe_display,
                            "transition_in": beat.transition_in,
                            "transition_ms": beat.transition_ms,
                            "is_hook": beat.is_hook,
                        }
                    },
                }
            )

        video_track: dict[str, Any] = {
            "OTIO_SCHEMA": "Track.1",
            "name": "V1_Scenes",
            "kind": "Video",
            "children": video_children,
            "markers": [],
            "effects": [],
            "metadata": {},
        }

        safe_audio_ref = _sanitize_asset_ref(audio_asset_ref, media_dir_prefix=media_dir_prefix)
        if safe_audio_ref is not None:
            audio_media_ref: dict[str, Any] = {
                "OTIO_SCHEMA": "ExternalReference.1",
                "name": safe_audio_ref.rsplit("/", 1)[-1],
                "target_url": safe_audio_ref,
                "available_range": _time_range(0, total_frames, fps),
                "metadata": {},
            }
        else:
            audio_media_ref = {
                "OTIO_SCHEMA": "MissingReference.1",
                "name": "",
                "metadata": {},
            }

        audio_clip: dict[str, Any] = {
            "OTIO_SCHEMA": "Clip.2",
            "name": "A1_Narration_Master",
            "source_range": _time_range(0, total_frames, fps),
            "media_references": {"DEFAULT_MEDIA": audio_media_ref},
            "active_media_reference_key": "DEFAULT_MEDIA",
            "markers": [],
            "effects": [],
            "metadata": {
                "persiancraft": {
                    "project_id": safe_project_id,
                    "target_lufs": spec.audio_config.target_lufs,
                }
            },
        }

        audio_markers: list[dict[str, Any]] = []
        for layer in graph.layers:
            start_f = min(
                _ms_to_frames(layer.time_window.start_ms, fps),
                max(0, total_frames - 1),
            )
            end_f = (
                min(_ms_to_frames(layer.time_window.end_ms, fps), total_frames)
                if layer.time_window.end_ms is not None
                else total_frames
            )
            dur_f = max(1, end_f - start_f)
            safe_layer_id = _sanitize_timeline_text(layer.id)
            audio_markers.append(
                {
                    "OTIO_SCHEMA": "Marker.2",
                    "name": f"{layer.layer_type.value}:{safe_layer_id}",
                    "color": "ORANGE" if layer.is_paid_promotion else "GREEN",
                    "marked_range": _time_range(start_f, dur_f, fps),
                    "metadata": {
                        "persiancraft": {
                            "layer_id": safe_layer_id,
                            "layer_type": layer.layer_type.value,
                            "source": layer.source,
                            "is_paid_promotion": layer.is_paid_promotion,
                        }
                    },
                }
            )

        audio_track: dict[str, Any] = {
            "OTIO_SCHEMA": "Track.1",
            "name": "A1_Narration",
            "kind": "Audio",
            "children": [audio_clip],
            "markers": audio_markers,
            "effects": [],
            "metadata": {},
        }

        return {
            "OTIO_SCHEMA": "Timeline.1",
            "name": safe_title,
            "global_start_time": _rational_time(0, fps),
            "metadata": {
                "persiancraft": {
                    "project_id": safe_project_id,
                    "aspect_ratio": spec.project_meta.aspect_ratio,
                    "width": spec.project_meta.width,
                    "height": spec.project_meta.height,
                    "fps": fps,
                    "style_pack_id": safe_style_pack,
                    "total_duration_ms": total_duration_ms,
                    "total_frames": total_frames,
                }
            },
            "tracks": {
                "OTIO_SCHEMA": "Stack.1",
                "name": "tracks",
                "children": [video_track, audio_track],
                "markers": [],
                "effects": [],
                "metadata": {},
            },
        }

    def dump_otio_json(
        self,
        spec: ProjectSpecV1,
        graph: CompositionGraphV1,
        *,
        audio_asset_ref: str | None = None,
        media_dir_prefix: str = "",
    ) -> str:
        """Serialize the OpenTimelineIO v0.16 timeline to UTF-8 JSON preserving Persian RTL."""
        otio_dict = self.build_otio_dict(
            spec,
            graph,
            audio_asset_ref=audio_asset_ref,
            media_dir_prefix=media_dir_prefix,
        )
        return json.dumps(otio_dict, ensure_ascii=False, indent=2)

    def build_fcpxml_with_report(
        self,
        spec: ProjectSpecV1,
        graph: CompositionGraphV1,
        *,
        audio_asset_ref: str | None = None,
        media_dir_prefix: str = "",
    ) -> tuple[str, list[dict[str, Any]]]:
        """Build a valid FCPXML 1.10 document and return ``(xml_str, downgraded_transitions)``."""
        fps = _validate_fps(spec.project_meta.fps)
        _sanitize_media_prefix(media_dir_prefix)

        width = spec.project_meta.width
        height = spec.project_meta.height
        safe_title = _sanitize_timeline_text(spec.project_meta.title.strip()) or "Untitled"

        beat_frames = [
            _ms_to_frames(beat.target_duration_ms, fps, min_frames=1) for beat in spec.beats
        ]
        total_frames = sum(beat_frames)

        root = ET.Element("fcpxml", {"version": "1.10"})
        resources = ET.SubElement(root, "resources")
        ET.SubElement(
            resources,
            "format",
            {
                "id": "r1",
                "name": f"FFVideoFormat{width}x{height}p{fps}",
                "frameDuration": f"1/{fps}s",
                "width": str(width),
                "height": str(height),
                "colorSpace": "1-1-1 (Rec. 709)",
            },
        )

        # Deduplicate safe video assets and compute max required duration per asset
        video_asset_durations: dict[str, int] = {}
        beat_safe_refs: list[str | None] = []
        for beat, dur_frames in zip(spec.beats, beat_frames, strict=True):
            first_ref = beat.asset_refs[0] if beat.asset_refs else None
            safe_ref = _sanitize_asset_ref(first_ref, media_dir_prefix=media_dir_prefix)
            beat_safe_refs.append(safe_ref)
            if safe_ref is not None:
                prev_max = video_asset_durations.get(safe_ref, 0)
                if dur_frames > prev_max:
                    video_asset_durations[safe_ref] = dur_frames

        next_resource_num = 2
        video_asset_ids: dict[str, str] = {}
        for safe_ref, asset_dur in video_asset_durations.items():
            rid = f"r{next_resource_num}"
            next_resource_num += 1
            video_asset_ids[safe_ref] = rid
            asset_elem = ET.SubElement(
                resources,
                "asset",
                {
                    "id": rid,
                    "name": safe_ref.rsplit("/", 1)[-1],
                    "start": "0s",
                    "duration": f"{asset_dur}/{fps}s",
                    "hasVideo": "1",
                    "hasAudio": "0",
                    "format": "r1",
                },
            )
            ET.SubElement(
                asset_elem,
                "media-rep",
                {
                    "kind": "original-media",
                    "src": safe_ref,
                },
            )

        safe_audio_ref = _sanitize_asset_ref(audio_asset_ref, media_dir_prefix=media_dir_prefix)
        audio_resource_id: str | None = None
        if safe_audio_ref is not None:
            audio_resource_id = f"r{next_resource_num}"
            next_resource_num += 1
            audio_asset_elem = ET.SubElement(
                resources,
                "asset",
                {
                    "id": audio_resource_id,
                    "name": safe_audio_ref.rsplit("/", 1)[-1],
                    "start": "0s",
                    "duration": f"{total_frames}/{fps}s",
                    "hasVideo": "0",
                    "hasAudio": "1",
                    "audioSources": "1",
                    "audioChannels": "2",
                    "audioRate": "48000",
                },
            )
            ET.SubElement(
                audio_asset_elem,
                "media-rep",
                {
                    "kind": "original-media",
                    "src": safe_audio_ref,
                },
            )

        library = ET.SubElement(root, "library")
        event = ET.SubElement(library, "event", {"name": "PersianCraft"})
        project = ET.SubElement(event, "project", {"name": safe_title})
        sequence = ET.SubElement(
            project,
            "sequence",
            {
                "format": "r1",
                "duration": f"{total_frames}/{fps}s",
                "tcStart": "0s",
                "tcFormat": "NDF",
            },
        )
        spine = ET.SubElement(sequence, "spine")

        offset_frames = 0
        added_effect_ids: set[str] = set()
        downgraded_transitions: list[dict[str, Any]] = []
        for idx, (beat, dur_frames, safe_ref) in enumerate(
            zip(spec.beats, beat_frames, beat_safe_refs, strict=True)
        ):
            safe_beat_id = _sanitize_timeline_text(beat.id)
            safe_display = _sanitize_timeline_text(beat.display_text)
            safe_scene_type = _sanitize_timeline_text(beat.scene_type)
            offset_str = f"{offset_frames}/{fps}s"
            dur_str = f"{dur_frames}/{fps}s"

            downgrade_reason: str | None = None
            if idx > 0 and beat.transition_in != "cut":
                fx_spec = _FCPXML_TRANSITION_MAP.get(beat.transition_in)
                prev_frames = beat_frames[idx - 1]
                if fx_spec is None:
                    downgrade_reason = "unsupported_fcpxml_transition"
                elif beat.transition_ms <= 0:
                    downgrade_reason = "zero_transition_duration"
                else:
                    req_frames = _ms_to_frames(beat.transition_ms, fps)
                    trans_frames = min(req_frames, prev_frames // 2, dur_frames // 2)
                    if trans_frames <= 0:
                        downgrade_reason = (
                            "transition_duration_under_one_frame"
                            if req_frames <= 0
                            else "clip_too_short_for_transition"
                        )
                    else:
                        effect_id, effect_name, effect_uid = fx_spec
                        if effect_id not in added_effect_ids:
                            ET.SubElement(
                                resources,
                                "effect",
                                {
                                    "id": effect_id,
                                    "name": effect_name,
                                    "uid": effect_uid,
                                },
                            )
                            added_effect_ids.add(effect_id)
                        trans_offset_frames = max(0, offset_frames - (trans_frames // 2))
                        trans_elem = ET.SubElement(
                            spine,
                            "transition",
                            {
                                "name": effect_name,
                                "offset": f"{trans_offset_frames}/{fps}s",
                                "duration": f"{trans_frames}/{fps}s",
                            },
                        )
                        ET.SubElement(
                            trans_elem,
                            "filter-video",
                            {
                                "ref": effect_id,
                                "name": effect_name,
                            },
                        )

            if downgrade_reason is not None:
                downgraded_transitions.append(
                    {
                        "beat_id": safe_beat_id,
                        "beat_index": idx,
                        "requested_transition": beat.transition_in,
                        "requested_transition_ms": beat.transition_ms,
                        "fallback": "cut",
                        "reason": downgrade_reason,
                    }
                )

            if safe_ref is not None:
                spine_item = ET.SubElement(
                    spine,
                    "asset-clip",
                    {
                        "ref": video_asset_ids[safe_ref],
                        "offset": offset_str,
                        "name": safe_beat_id,
                        "duration": dur_str,
                        "start": "0s",
                        "tcFormat": "NDF",
                    },
                )
            else:
                spine_item = ET.SubElement(
                    spine,
                    "gap",
                    {
                        "name": safe_beat_id,
                        "offset": offset_str,
                        "duration": dur_str,
                        "start": "0s",
                    },
                )

            note_parts = [
                f"scene_type={safe_scene_type}",
                f"is_hook={beat.is_hook}",
                f"transition_in={beat.transition_in}",
            ]
            if downgrade_reason is not None:
                note_parts.append(
                    f"transition_downgraded: {beat.transition_in} -> cut ({downgrade_reason})"
                )
            note_elem = ET.SubElement(spine_item, "note")
            note_elem.text = "; ".join(note_parts)

            # FCPXML 1.10 DTD child order: <note> -> connected <asset-clip lane="-1"> -> <marker>*.
            if idx == 0 and audio_resource_id is not None:
                audio_elem = ET.SubElement(
                    spine_item,
                    "asset-clip",
                    {
                        "ref": audio_resource_id,
                        "lane": "-1",
                        "offset": "0s",
                        "name": "A1_Narration",
                        "duration": f"{total_frames}/{fps}s",
                        "start": "0s",
                        "tcFormat": "NDF",
                    },
                )
                for layer in graph.layers:
                    start_f = min(
                        _ms_to_frames(layer.time_window.start_ms, fps),
                        max(0, total_frames - 1),
                    )
                    safe_layer_id = _sanitize_timeline_text(layer.id)
                    ET.SubElement(
                        audio_elem,
                        "marker",
                        {
                            "start": f"{start_f}/{fps}s",
                            "duration": f"1/{fps}s",
                            "value": f"{layer.layer_type.value}:{safe_layer_id}",
                        },
                    )

            if beat.is_hook:
                ET.SubElement(
                    spine_item,
                    "marker",
                    {
                        "start": "0s",
                        "duration": f"1/{fps}s",
                        "value": "[hook]",
                    },
                )
            if safe_display:
                ET.SubElement(
                    spine_item,
                    "marker",
                    {
                        "start": "0s",
                        "duration": f"1/{fps}s",
                        "value": safe_display,
                    },
                )
            if downgrade_reason is not None:
                ET.SubElement(
                    spine_item,
                    "marker",
                    {
                        "start": "0s",
                        "duration": f"1/{fps}s",
                        "value": (
                            f"transition_downgraded: {beat.transition_in} -> cut "
                            f"({downgrade_reason})"
                        ),
                    },
                )

            offset_frames += dur_frames

        ET.indent(root, space="  ")
        xml_body = ET.tostring(root, encoding="unicode")
        xml_str = f'<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n{xml_body}\n'
        return xml_str, downgraded_transitions

    def build_fcpxml_str(
        self,
        spec: ProjectSpecV1,
        graph: CompositionGraphV1,
        *,
        audio_asset_ref: str | None = None,
        media_dir_prefix: str = "",
    ) -> str:
        """Build a valid FCPXML 1.10 document using xml.etree.ElementTree (no raw XML strings)."""
        xml_str, _ = self.build_fcpxml_with_report(
            spec,
            graph,
            audio_asset_ref=audio_asset_ref,
            media_dir_prefix=media_dir_prefix,
        )
        return xml_str

    def write_exports(
        self,
        spec: ProjectSpecV1,
        graph: CompositionGraphV1,
        output_dir: Path,
        *,
        audio_asset_ref: str | None = None,
        media_dir_prefix: str = "",
    ) -> dict[str, Any]:
        """Atomically write <project_id>.otio and <project_id>.fcpxml into output_dir."""
        project_id = spec.project_meta.id
        if not isinstance(project_id, str) or not _SAFE_PROJECT_ID_RE.match(project_id):
            raise ValueError(f"Unsafe project_id rejected: {project_id!r}")

        base_dir = Path(output_dir).resolve()
        base_dir.mkdir(parents=True, exist_ok=True)

        otio_path = (base_dir / f"{project_id}.otio").resolve()
        fcpxml_path = (base_dir / f"{project_id}.fcpxml").resolve()
        if otio_path.parent != base_dir or fcpxml_path.parent != base_dir:
            raise ValueError("Export target path escapes output_dir")

        manifest = self.build_export_manifest(
            spec,
            graph,
            audio_asset_ref=audio_asset_ref,
            media_dir_prefix=media_dir_prefix,
        )
        otio_bytes = _atomic_write_text(otio_path, manifest["otio_json"])
        fcpxml_bytes = _atomic_write_text(fcpxml_path, manifest["fcpxml_xml"])

        return {
            "project_id": project_id,
            "fps": manifest["fps"],
            "total_frames": manifest["total_frames"],
            "clip_count": manifest["clip_count"],
            "otio_path": str(otio_path),
            "fcpxml_path": str(fcpxml_path),
            "otio_bytes": otio_bytes,
            "fcpxml_bytes": fcpxml_bytes,
        }

    def build_export_manifest(
        self,
        spec: ProjectSpecV1,
        graph: CompositionGraphV1,
        *,
        audio_asset_ref: str | None = None,
        media_dir_prefix: str = "",
    ) -> dict[str, Any]:
        """Implement ExportPublishProvider returning structured OTIO and FCPXML timeline payload."""
        otio_dict = self.build_otio_dict(
            spec,
            graph,
            audio_asset_ref=audio_asset_ref,
            media_dir_prefix=media_dir_prefix,
        )
        otio_json = json.dumps(otio_dict, ensure_ascii=False, indent=2)
        fcpxml_xml, downgraded_transitions = self.build_fcpxml_with_report(
            spec,
            graph,
            audio_asset_ref=audio_asset_ref,
            media_dir_prefix=media_dir_prefix,
        )
        meta = otio_dict["metadata"]["persiancraft"]
        return {
            "schema_version": "1.0",
            "project_id": spec.project_meta.id,
            "provider_id": self.manifest.id,
            "formats": ["otio", "fcpxml"],
            "fps": meta["fps"],
            "total_frames": meta["total_frames"],
            "clip_count": len(spec.beats),
            "otio_json": otio_json,
            "fcpxml_xml": fcpxml_xml,
            "fcpxml_downgraded_transitions": downgraded_transitions,
        }
