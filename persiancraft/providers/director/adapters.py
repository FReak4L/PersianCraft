"""DirectorProviders for interactive LLM prompt handoff, manual editing, and VIDEO.md."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from persiancraft.core.capsules import GenreCapsuleV1, load_genre_capsule
from persiancraft.core.domain import (
    ASPECT_RATIO_DIMENSIONS,
    BeatSpec,
    PluginKind,
    PluginManifest,
    ProjectMeta,
    ProjectSpecV1,
)
from persiancraft.core.security import SecurityViolationError, reject_line_break_spoofing

MAX_VIDEO_MD_BYTES = 256_000
MAX_VIDEO_MD_BEATS = 120

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SLUG_STRIP_RE = re.compile(r"[^A-Za-z0-9_-]+")
_INT_RE = re.compile(r"^-?\d+$")
_FLOAT_RE = re.compile(r"^-?\d+\.\d+$")
_BULLET_KV_RE = re.compile(r"^\s*[-*]\s+([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(.*)$")
_HOOK_SUFFIX_RE = re.compile(r"\s+\[hook\]\s*$", re.IGNORECASE)
_BEAT_PREFIX_RE = re.compile(r"^beat(?:\s+|$)", re.IGNORECASE)

_BEAT_META_KEYS: frozenset[str] = frozenset(
    {
        "scene_type",
        "duration_ms",
        "target_duration_ms",
        "visual_mode",
        "transition_in",
        "transition_ms",
        "tone_tag",
        "speaker_id",
        "voice_id_override",
        "camera_preset",
        "is_hook",
        "scene_props",
        "asset_refs",
        "puppet_state",
        "display",
        "display_text",
        "tts",
        "tts_text",
    }
)

_FRONTMATTER_TEXT_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "title",
        "lang",
        "capsule",
        "genre_capsule",
        "capsule_id",
        "aspect_ratio",
        "style_pack_id",
        "style_pack",
        "typography_pack_id",
        "format_profile",
        "safe_zone_profile",
        "duration_band",
        "brand_kit_id",
        "ad_campaign_id",
        "tone_id",
        "tone",
    }
)

_RESERVED_EXTENSION_KEYS: frozenset[str] = frozenset(
    {"genre_capsule_id", "require_hero_approval", "tone_id"}
)


def _slugify_project_id(title: str) -> str:
    """Derive a safe ASCII project ID from a title, or fall back to 'video_md_project'."""
    slug = _SLUG_STRIP_RE.sub("_", title.strip().lower()).strip("_-")
    if slug and _SAFE_ID_RE.match(slug[:64]):
        return slug[:64]
    return "video_md_project"


def _parse_text_field(raw_value: str) -> str:
    """Parse a single-line text field while preserving Persian ZWNJ/diacritics and audio tags."""
    trimmed = raw_value.strip()
    if len(trimmed) >= 2 and trimmed.startswith('"') and trimmed.endswith('"'):
        try:
            decoded = json.loads(trimmed)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed quoted string value: {trimmed!r}") from exc
        if isinstance(decoded, str):
            return decoded
    if len(trimmed) >= 2 and trimmed.startswith("'") and trimmed.endswith("'"):
        return trimmed[1:-1].replace("''", "'")
    return trimmed


def _parse_md_scalar(raw_value: str) -> Any:
    """Safely parse a frontmatter/bullet scalar or inline JSON object/list without PyYAML."""
    trimmed = raw_value.strip()
    if not trimmed:
        return ""
    if trimmed[0] in ("{", "["):
        try:
            return json.loads(trimmed)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed inline JSON value: {trimmed!r}") from exc
    if len(trimmed) >= 2 and trimmed.startswith('"') and trimmed.endswith('"'):
        try:
            return json.loads(trimmed)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed double-quoted string: {trimmed!r}") from exc
    if len(trimmed) >= 2 and trimmed.startswith("'") and trimmed.endswith("'"):
        return trimmed[1:-1].replace("''", "'")
    lower = trimmed.lower()
    if lower == "true":
        return True
    if lower == "false":
        return False
    if lower in ("null", "none"):
        return None
    if _INT_RE.match(trimmed):
        return int(trimmed)
    if _FLOAT_RE.match(trimmed):
        return float(trimmed)
    return trimmed


def _parse_strict_int(raw_value: Any, field_name: str) -> int:
    """Coerce a frontmatter/beat value to int, rejecting booleans and invalid strings."""
    if isinstance(raw_value, bool):
        raise ValueError(f"Expected integer for '{field_name}', got boolean")
    if isinstance(raw_value, int):
        return raw_value
    if isinstance(raw_value, str) and _INT_RE.match(raw_value.strip()):
        return int(raw_value.strip())
    raise ValueError(f"Expected integer for '{field_name}', got {raw_value!r}")


def _parse_strict_bool(raw_value: Any, field_name: str) -> bool:
    """Coerce a frontmatter/beat value to bool strictly."""
    if isinstance(raw_value, bool):
        return raw_value
    if isinstance(raw_value, str):
        lower = raw_value.strip().lower()
        if lower == "true":
            return True
        if lower == "false":
            return False
    raise ValueError(f"Expected boolean for '{field_name}', got {raw_value!r}")


def _parse_json_dict(raw_value: Any, field_name: str) -> dict[str, Any]:
    """Parse and validate a JSON object (dict) field."""
    parsed: Any
    if isinstance(raw_value, dict):
        parsed = raw_value
    elif isinstance(raw_value, str):
        trimmed = raw_value.strip()
        try:
            parsed = json.loads(trimmed)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON object for '{field_name}': {exc}") from exc
    else:
        raise ValueError(f"Expected JSON object for '{field_name}', got {type(raw_value).__name__}")
    if not isinstance(parsed, dict):
        raise ValueError(f"Field '{field_name}' must be a JSON object, got {type(parsed).__name__}")
    return parsed


def _parse_json_str_list(raw_value: Any, field_name: str) -> list[str]:
    """Parse and validate a JSON list of strings."""
    parsed: Any
    if isinstance(raw_value, list):
        parsed = raw_value
    elif isinstance(raw_value, str):
        try:
            parsed = json.loads(raw_value.strip())
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON array for '{field_name}': {exc}") from exc
    else:
        raise ValueError(f"Expected JSON array for '{field_name}'")
    if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
        raise ValueError(f"Field '{field_name}' must be a JSON array of strings")
    return parsed


def _format_single_line_text(value: str, field_name: str) -> str:
    """Format a text value onto a single safe Markdown line without newline injection."""
    try:
        reject_line_break_spoofing(value)
    except SecurityViolationError as exc:
        raise ValueError(f"Unsafe Unicode in '{field_name}': {exc}") from exc
    if "\x00" in value:
        raise ValueError(f"Null byte forbidden in '{field_name}'")
    if (
        "\n" in value
        or "\r" in value
        or value != value.strip()
        or value.startswith(('"', "'"))
    ):
        return json.dumps(value, ensure_ascii=False)
    return value


def _parse_beat_header(raw_header: str, ordinal: int) -> tuple[str, bool]:
    """Parse a '## ...' beat heading into (beat_id, is_hook)."""
    body = raw_header.strip()
    is_hook = False
    if body.lower() == "[hook]":
        body = ""
        is_hook = True
    elif _HOOK_SUFFIX_RE.search(body):
        is_hook = True
        body = _HOOK_SUFFIX_RE.sub("", body).strip()

    if _BEAT_PREFIX_RE.match(body):
        body = _BEAT_PREFIX_RE.sub("", body, count=1).strip()

    if not body:
        return f"b{ordinal}", is_hook

    if not _SAFE_ID_RE.match(body):
        raise ValueError(
            f"Invalid beat ID {body!r} in heading '## {raw_header.strip()}'; "
            "allowed characters: A-Z, a-z, 0-9, _, -"
        )
    return body, is_hook


class InteractiveHandoffDirector:
    """Builds a structured interactive handoff package for external/human script direction."""

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="interactive_handoff",
            kind=PluginKind.DIRECTOR,
            name="Interactive Handoff Director",
            version="1.0.0",
            enabled=True,
            priority=10,
            ram_budget_mb=32,
            requires_network=False,
            requires_subprocess=False,
            capabilities=["interactive_prompt", "json_schema_handoff", "hook_variants", "fa", "en"],
            config={"include_hook_variants": True},
            description="Produces structured ProjectSpecV1 handoff packets for script iteration.",
        )

    def healthcheck(self) -> dict[str, Any]:
        return {"ok": True, "mode": "interactive_handoff"}

    def prepare_handoff(self, spec: ProjectSpecV1) -> dict[str, Any]:
        beats_summary = [
            {
                "id": b.id,
                "index": b.index,
                "is_hook": b.is_hook,
                "target_duration_ms": b.target_duration_ms,
                "visual_mode": b.visual_mode,
                "display_text": b.display_text,
                "tts_text": b.tts_text,
            }
            for b in spec.beats
        ]
        return {
            "mode": "interactive_handoff",
            "provider_id": self.manifest.id,
            "schema_version": spec.schema_version,
            "project_id": spec.project_meta.id,
            "title": spec.project_meta.title,
            "lang": spec.project_meta.lang,
            "duration_band": spec.project_meta.duration_band,
            "beat_count": len(spec.beats),
            "hook_variant_count": len(spec.hook_variants),
            "total_target_duration_ms": spec.total_target_duration_ms(),
            "beats": beats_summary,
        }


class ManualEditorDirector:
    """Provides direct deterministic beat-table editing handoff without external prompts."""

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="manual_editor",
            kind=PluginKind.DIRECTOR,
            name="Manual Beat Editor Director",
            version="1.0.0",
            enabled=True,
            priority=20,
            ram_budget_mb=16,
            requires_network=False,
            requires_subprocess=False,
            capabilities=["direct_json_edit", "beat_table", "fa", "en"],
            description="Zero-LLM manual script & beat editor handoff provider.",
        )

    def healthcheck(self) -> dict[str, Any]:
        return {"ok": True, "mode": "manual_editor"}

    def prepare_handoff(self, spec: ProjectSpecV1) -> dict[str, Any]:
        return {
            "mode": "manual_editor",
            "provider_id": self.manifest.id,
            "project_id": spec.project_meta.id,
            "title": spec.project_meta.title,
            "lang": spec.project_meta.lang,
            "editable_beats": [b.model_dump() for b in spec.beats],
            "overlay_count": len(spec.custom_overlays),
        }


class MarkdownVideoDirector:
    """Declarative VIDEO.md <-> ProjectSpecV1 director with Genre Capsule support."""

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="markdown_video_director",
            kind=PluginKind.DIRECTOR,
            name="Markdown VIDEO.md & Genre Capsule Director",
            version="1.0.0",
            enabled=True,
            priority=15,
            ram_budget_mb=32,
            requires_network=False,
            requires_subprocess=False,
            capabilities=[
                "video_md_parse",
                "video_md_dump",
                "genre_capsules",
                "roundtrip_spec",
                "fa",
                "en",
            ],
            config={
                "max_bytes": MAX_VIDEO_MD_BYTES,
                "max_beats": MAX_VIDEO_MD_BEATS,
            },
            description=(
                "Lossless VIDEO.md <-> ProjectSpecV1 parser/serializer with declarative "
                "Genre Capsule defaults and zero external YAML dependencies."
            ),
        )

    def healthcheck(self) -> dict[str, Any]:
        return {"ok": True, "mode": "markdown_video_director"}

    def parse_video_md(
        self,
        markdown_text: str,
        *,
        project_id: str | None = None,
        capsule_id: str | None = None,
        config_dir: Path | None = None,
    ) -> ProjectSpecV1:
        """Parse a VIDEO.md document into a validated ProjectSpecV1."""
        if not isinstance(markdown_text, str):
            raise ValueError("VIDEO.md input must be a string")
        raw_bytes = markdown_text.encode("utf-8")
        if len(raw_bytes) > MAX_VIDEO_MD_BYTES:
            raise ValueError(
                f"VIDEO.md input ({len(raw_bytes)} bytes) exceeds "
                f"MAX_VIDEO_MD_BYTES ({MAX_VIDEO_MD_BYTES})"
            )
        if "\x00" in markdown_text:
            raise ValueError("Null bytes are forbidden in VIDEO.md")
        try:
            reject_line_break_spoofing(markdown_text)
        except SecurityViolationError as exc:
            raise ValueError(str(exc)) from exc

        cleaned = markdown_text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
        lines = cleaned.split("\n")

        frontmatter, body_start_idx = self._parse_frontmatter(lines)
        raw_beats, h1_title = self._parse_beat_sections(lines[body_start_idx:])

        if not raw_beats:
            raise ValueError("VIDEO.md must define at least one '## Beat' section")
        if len(raw_beats) > MAX_VIDEO_MD_BEATS:
            raise ValueError(
                f"VIDEO.md beat count ({len(raw_beats)}) exceeds "
                f"MAX_VIDEO_MD_BEATS ({MAX_VIDEO_MD_BEATS})"
            )

        resolved_capsule_id: str | None = capsule_id
        if resolved_capsule_id is None:
            fm_cap = (
                frontmatter.get("capsule")
                or frontmatter.get("genre_capsule")
                or frontmatter.get("capsule_id")
            )
            if isinstance(fm_cap, str) and fm_cap.strip():
                resolved_capsule_id = fm_cap.strip()

        capsule: GenreCapsuleV1 | None = None
        if resolved_capsule_id is not None:
            capsule = load_genre_capsule(resolved_capsule_id, config_dir=config_dir)

        raw_title = frontmatter.get("title")
        if isinstance(raw_title, str) and raw_title.strip():
            title = raw_title
        elif h1_title:
            title = h1_title
        elif isinstance(frontmatter.get("id"), str) and str(frontmatter["id"]).strip():
            title = str(frontmatter["id"]).strip()
        elif project_id:
            title = project_id
        else:
            title = "Untitled Video"

        fm_id = frontmatter.get("id")
        if isinstance(fm_id, str) and fm_id.strip():
            resolved_project_id = fm_id.strip()
        elif project_id and project_id.strip():
            resolved_project_id = project_id.strip()
        else:
            resolved_project_id = _slugify_project_id(title)

        lang = (
            str(frontmatter["lang"]).strip()
            if "lang" in frontmatter and frontmatter["lang"] not in (None, "")
            else (capsule.default_lang if capsule else "fa")
        )
        aspect_ratio = (
            str(frontmatter["aspect_ratio"]).strip()
            if "aspect_ratio" in frontmatter and frontmatter["aspect_ratio"] not in (None, "")
            else (capsule.default_aspect_ratio if capsule else "9:16")
        )
        format_profile = (
            str(frontmatter["format_profile"]).strip()
            if "format_profile" in frontmatter and frontmatter["format_profile"] not in (None, "")
            else (capsule.default_format_profile if capsule else "shorts")
        )
        safe_zone_profile = (
            str(frontmatter["safe_zone_profile"]).strip()
            if "safe_zone_profile" in frontmatter
            and frontmatter["safe_zone_profile"] not in (None, "")
            else (capsule.default_safe_zone_profile if capsule else "universal")
        )
        style_pack_raw = frontmatter.get("style_pack_id") or frontmatter.get("style_pack")
        style_pack_id = (
            str(style_pack_raw).strip()
            if isinstance(style_pack_raw, str) and style_pack_raw.strip()
            else (capsule.default_style_pack_id if capsule else "blueprint_puppet")
        )

        meta_data: dict[str, Any] = {
            "id": resolved_project_id,
            "title": title,
            "lang": lang,
            "aspect_ratio": aspect_ratio,
            "format_profile": format_profile,
            "safe_zone_profile": safe_zone_profile,
            "style_pack_id": style_pack_id,
        }
        if "typography_pack_id" in frontmatter and frontmatter["typography_pack_id"]:
            meta_data["typography_pack_id"] = str(frontmatter["typography_pack_id"]).strip()
        if "duration_band" in frontmatter and frontmatter["duration_band"]:
            meta_data["duration_band"] = str(frontmatter["duration_band"]).strip()
        if "brand_kit_id" in frontmatter and frontmatter["brand_kit_id"]:
            meta_data["brand_kit_id"] = str(frontmatter["brand_kit_id"]).strip()
        if "ad_campaign_id" in frontmatter and frontmatter["ad_campaign_id"]:
            meta_data["ad_campaign_id"] = str(frontmatter["ad_campaign_id"]).strip()
        if "fps" in frontmatter and frontmatter["fps"] not in (None, ""):
            meta_data["fps"] = _parse_strict_int(frontmatter["fps"], "fps")
        if "width" in frontmatter and frontmatter["width"] not in (None, ""):
            meta_data["width"] = _parse_strict_int(frontmatter["width"], "width")
        if "height" in frontmatter and frontmatter["height"] not in (None, ""):
            meta_data["height"] = _parse_strict_int(frontmatter["height"], "height")
        if (
            "clean_plate_export" in frontmatter
            and frontmatter["clean_plate_export"] not in (None, "")
        ):
            meta_data["clean_plate_export"] = _parse_strict_bool(
                frontmatter["clean_plate_export"], "clean_plate_export"
            )

        try:
            project_meta = ProjectMeta.model_validate(meta_data)
        except ValidationError as exc:
            raise ValueError(f"Invalid VIDEO.md project metadata: {exc}") from exc

        extensions: dict[str, Any] = {}
        if "extensions" in frontmatter and frontmatter["extensions"] not in (None, ""):
            extensions.update(_parse_json_dict(frontmatter["extensions"], "extensions"))

        if capsule is not None:
            extensions["genre_capsule_id"] = capsule.id

        if (
            "require_hero_approval" in frontmatter
            and frontmatter["require_hero_approval"] not in (None, "")
        ):
            extensions["require_hero_approval"] = _parse_strict_bool(
                frontmatter["require_hero_approval"], "require_hero_approval"
            )
        elif capsule is not None:
            extensions["require_hero_approval"] = capsule.require_hero_approval

        tone_raw = frontmatter.get("tone_id") or frontmatter.get("tone")
        if isinstance(tone_raw, str) and tone_raw.strip():
            extensions["tone_id"] = tone_raw.strip()
        elif capsule is not None and capsule.default_tone_id is not None:
            extensions["tone_id"] = capsule.default_tone_id

        beats: list[BeatSpec] = []
        seen_ids: set[str] = set()
        for idx, raw_beat in enumerate(raw_beats):
            beat = self._build_beat_spec(raw_beat, idx=idx, capsule=capsule)
            if beat.id in seen_ids:
                raise ValueError(f"Duplicate beat IDs are not allowed: {beat.id!r}")
            seen_ids.add(beat.id)
            beats.append(beat)

        try:
            return ProjectSpecV1(
                project_meta=project_meta,
                beats=beats,
                extensions=extensions,
            )
        except ValidationError as exc:
            raise ValueError(f"Invalid VIDEO.md project spec: {exc}") from exc

    def dump_video_md(self, spec: ProjectSpecV1) -> str:
        """Serialize a ProjectSpecV1 into clean, deterministic VIDEO.md Markdown."""
        meta = spec.project_meta
        if not _SAFE_ID_RE.match(meta.id):
            raise ValueError(f"Unsafe project_meta.id for VIDEO.md dump: {meta.id!r}")

        fm_lines: list[str] = [
            "---",
            f"id: {meta.id}",
            f"title: {_format_single_line_text(meta.title, 'title')}",
            f"lang: {meta.lang}",
        ]

        capsule_id = spec.extensions.get("genre_capsule_id")
        if isinstance(capsule_id, str) and capsule_id.strip():
            fm_lines.append(f"capsule: {_format_single_line_text(capsule_id.strip(), 'capsule')}")

        fm_lines.append(f"aspect_ratio: {meta.aspect_ratio}")
        fm_lines.append(f"style_pack_id: {meta.style_pack_id}")
        if meta.typography_pack_id != "fa_bold_lalezar":
            typo_val = _format_single_line_text(meta.typography_pack_id, "typography_pack_id")
            fm_lines.append(f"typography_pack_id: {typo_val}")
        fm_lines.append(f"format_profile: {meta.format_profile}")
        fm_lines.append(f"safe_zone_profile: {meta.safe_zone_profile}")
        if meta.duration_band != "fast_viral":
            fm_lines.append(f"duration_band: {meta.duration_band}")
        if meta.brand_kit_id:
            fm_lines.append(
                f"brand_kit_id: {_format_single_line_text(meta.brand_kit_id, 'brand_kit_id')}"
            )
        if meta.ad_campaign_id:
            fm_lines.append(
                f"ad_campaign_id: {_format_single_line_text(meta.ad_campaign_id, 'ad_campaign_id')}"
            )

        tone_id = spec.extensions.get("tone_id")
        if isinstance(tone_id, str) and tone_id.strip():
            fm_lines.append(f"tone_id: {_format_single_line_text(tone_id.strip(), 'tone_id')}")

        fm_lines.append(f"fps: {meta.fps}")
        default_w, default_h = ASPECT_RATIO_DIMENSIONS[meta.aspect_ratio]
        if (meta.width, meta.height) != (default_w, default_h):
            fm_lines.append(f"width: {meta.width}")
            fm_lines.append(f"height: {meta.height}")
        if meta.clean_plate_export:
            fm_lines.append("clean_plate_export: true")

        if "require_hero_approval" in spec.extensions:
            hero_flag = "true" if bool(spec.extensions["require_hero_approval"]) else "false"
            fm_lines.append(f"require_hero_approval: {hero_flag}")

        extra_ext = {
            k: v for k, v in spec.extensions.items() if k not in _RESERVED_EXTENSION_KEYS
        }
        if extra_ext:
            fm_lines.append(
                f"extensions: {json.dumps(extra_ext, ensure_ascii=False, sort_keys=True)}"
            )
        fm_lines.append("---")

        sections: list[str] = ["\n".join(fm_lines)]

        for beat in spec.beats:
            if not _SAFE_ID_RE.match(beat.id):
                raise ValueError(f"Unsafe beat.id for VIDEO.md dump: {beat.id!r}")
            header = f"## Beat {beat.id} [hook]" if beat.is_hook else f"## Beat {beat.id}"
            beat_lines: list[str] = [
                header,
                f"- scene_type: {beat.scene_type}",
                f"- duration_ms: {beat.target_duration_ms}",
                f"- visual_mode: {beat.visual_mode}",
                f"- transition_in: {beat.transition_in}",
                f"- transition_ms: {beat.transition_ms}",
            ]
            if beat.tone_tag:
                beat_lines.append(
                    f"- tone_tag: {_format_single_line_text(beat.tone_tag, 'tone_tag')}"
                )
            if beat.speaker_id != "narrator":
                beat_lines.append(
                    f"- speaker_id: {_format_single_line_text(beat.speaker_id, 'speaker_id')}"
                )
            if beat.voice_id_override:
                beat_lines.append(
                    "- voice_id_override: "
                    f"{_format_single_line_text(beat.voice_id_override, 'voice_id_override')}"
                )
            if beat.camera_preset != "static":
                cam_val = _format_single_line_text(beat.camera_preset, "camera_preset")
                beat_lines.append(f"- camera_preset: {cam_val}")
            if beat.asset_refs:
                beat_lines.append(
                    f"- asset_refs: {json.dumps(beat.asset_refs, ensure_ascii=False)}"
                )
            if beat.puppet_state:
                beat_lines.append(
                    "- puppet_state: "
                    f"{json.dumps(beat.puppet_state, ensure_ascii=False, sort_keys=True)}"
                )
            if beat.scene_props:
                beat_lines.append(
                    "- scene_props: "
                    f"{json.dumps(beat.scene_props, ensure_ascii=False, sort_keys=True)}"
                )
            beat_lines.append(
                f"- display: {_format_single_line_text(beat.display_text, 'display_text')}"
            )
            beat_lines.append(
                f"- tts: {_format_single_line_text(beat.tts_text, 'tts_text')}"
            )
            sections.append("\n".join(beat_lines))

        return "\n\n".join(sections) + "\n"

    def prepare_handoff(self, spec: ProjectSpecV1) -> dict[str, Any]:
        return {
            "mode": "markdown_video_director",
            "provider_id": self.manifest.id,
            "schema_version": spec.schema_version,
            "project_id": spec.project_meta.id,
            "title": spec.project_meta.title,
            "lang": spec.project_meta.lang,
            "beat_count": len(spec.beats),
            "genre_capsule_id": spec.extensions.get("genre_capsule_id"),
            "video_md": self.dump_video_md(spec),
        }

    @staticmethod
    def _parse_frontmatter(lines: list[str]) -> tuple[dict[str, Any], int]:
        idx = 0
        while idx < len(lines) and not lines[idx].strip():
            idx += 1
        if idx >= len(lines) or lines[idx].strip() != "---":
            return {}, 0

        end_idx: int | None = None
        for cursor in range(idx + 1, len(lines)):
            if lines[cursor].strip() == "---":
                end_idx = cursor
                break
        if end_idx is None:
            raise ValueError("Unterminated frontmatter block: missing closing '---'")

        frontmatter: dict[str, Any] = {}
        for line in lines[idx + 1 : end_idx]:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            key_raw, sep, val_raw = line.partition(":")
            if not sep:
                raise ValueError(f"Malformed frontmatter line (missing ':'): {line!r}")
            key = key_raw.strip().lower()
            if not key:
                raise ValueError(f"Empty frontmatter key in line: {line!r}")
            if key in _FRONTMATTER_TEXT_KEYS:
                frontmatter[key] = _parse_text_field(val_raw)
            else:
                frontmatter[key] = _parse_md_scalar(val_raw)
        return frontmatter, end_idx + 1

    @staticmethod
    def _parse_beat_sections(lines: list[str]) -> tuple[list[dict[str, Any]], str | None]:
        beats: list[dict[str, Any]] = []
        current: dict[str, Any] | None = None
        h1_title: str | None = None

        for line in lines:
            if line.startswith("# ") and current is None and h1_title is None:
                candidate = line[2:].strip()
                if candidate:
                    h1_title = candidate
                continue

            if line.startswith("## "):
                beat_id, is_hook = _parse_beat_header(line[3:], ordinal=len(beats) + 1)
                current = {
                    "id": beat_id,
                    "is_hook": is_hook,
                    "fields": {},
                    "prose": [],
                }
                beats.append(current)
                continue

            if current is None:
                continue

            bullet_match = _BULLET_KV_RE.match(line)
            if bullet_match is not None:
                key = bullet_match.group(1).strip().lower()
                if key in _BEAT_META_KEYS:
                    current["fields"][key] = bullet_match.group(2)
                    continue

            stripped = line.strip()
            if stripped:
                current["prose"].append(stripped)

        return beats, h1_title

    @staticmethod
    def _build_beat_spec(
        raw_beat: dict[str, Any],
        *,
        idx: int,
        capsule: GenreCapsuleV1 | None,
    ) -> BeatSpec:
        beat_id = str(raw_beat["id"])
        fields: dict[str, str] = raw_beat["fields"]
        prose_lines: list[str] = raw_beat["prose"]

        is_hook = bool(raw_beat["is_hook"])
        if "is_hook" in fields and fields["is_hook"].strip():
            is_hook = _parse_strict_bool(fields["is_hook"], f"beat[{beat_id}].is_hook")

        display_raw = fields.get("display")
        if display_raw is None:
            display_raw = fields.get("display_text")
        if display_raw is not None:
            display_text = _parse_text_field(display_raw)
        elif prose_lines:
            display_text = "\n".join(prose_lines)
        else:
            raise ValueError(f"Beat '{beat_id}' is missing display text or prose content")

        if not display_text.strip():
            raise ValueError(f"Beat '{beat_id}' display text cannot be empty")

        tts_raw = fields.get("tts")
        if tts_raw is None:
            tts_raw = fields.get("tts_text")
        tts_text = _parse_text_field(tts_raw) if tts_raw is not None else display_text
        if not tts_text.strip():
            tts_text = display_text

        scene_type_raw = fields.get("scene_type")
        scene_type = (
            _parse_text_field(scene_type_raw)
            if scene_type_raw is not None and scene_type_raw.strip()
            else (capsule.default_scene_type if capsule else "blueprint_puppet")
        )

        duration_raw = fields.get("duration_ms")
        if duration_raw is None:
            duration_raw = fields.get("target_duration_ms")
        target_duration_ms = (
            _parse_strict_int(duration_raw, f"beat[{beat_id}].duration_ms")
            if duration_raw is not None and duration_raw.strip()
            else (capsule.default_beat_duration_ms if capsule else 2500)
        )

        visual_mode_raw = fields.get("visual_mode")
        visual_mode = (
            _parse_text_field(visual_mode_raw)
            if visual_mode_raw is not None and visual_mode_raw.strip()
            else "vector_motion"
        )

        transition_in_raw = fields.get("transition_in")
        transition_in = (
            _parse_text_field(transition_in_raw)
            if transition_in_raw is not None and transition_in_raw.strip()
            else (capsule.default_transition_in if capsule else "cut")
        )

        transition_ms_raw = fields.get("transition_ms")
        if transition_ms_raw is not None and transition_ms_raw.strip():
            transition_ms = _parse_strict_int(
                transition_ms_raw, f"beat[{beat_id}].transition_ms"
            )
        elif transition_in == "cut":
            transition_ms = 0
        elif capsule is not None:
            transition_ms = capsule.default_transition_ms
        else:
            transition_ms = 0

        beat_data: dict[str, Any] = {
            "id": beat_id,
            "index": idx,
            "is_hook": is_hook,
            "display_text": display_text,
            "tts_text": tts_text,
            "scene_type": scene_type,
            "target_duration_ms": target_duration_ms,
            "visual_mode": visual_mode,
            "transition_in": transition_in,
            "transition_ms": transition_ms,
        }

        if "tone_tag" in fields and fields["tone_tag"].strip():
            beat_data["tone_tag"] = _parse_text_field(fields["tone_tag"])
        if "speaker_id" in fields and fields["speaker_id"].strip():
            beat_data["speaker_id"] = _parse_text_field(fields["speaker_id"])
        if "voice_id_override" in fields and fields["voice_id_override"].strip():
            beat_data["voice_id_override"] = _parse_text_field(fields["voice_id_override"])
        if "camera_preset" in fields and fields["camera_preset"].strip():
            beat_data["camera_preset"] = _parse_text_field(fields["camera_preset"])
        if "scene_props" in fields and fields["scene_props"].strip():
            beat_data["scene_props"] = _parse_json_dict(
                fields["scene_props"], f"beat[{beat_id}].scene_props"
            )
        if "puppet_state" in fields and fields["puppet_state"].strip():
            beat_data["puppet_state"] = _parse_json_dict(
                fields["puppet_state"], f"beat[{beat_id}].puppet_state"
            )
        if "asset_refs" in fields and fields["asset_refs"].strip():
            beat_data["asset_refs"] = _parse_json_str_list(
                fields["asset_refs"], f"beat[{beat_id}].asset_refs"
            )

        try:
            return BeatSpec.model_validate(beat_data)
        except ValidationError as exc:
            raise ValueError(f"Invalid beat '{beat_id}' in VIDEO.md: {exc}") from exc
