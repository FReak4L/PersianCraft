"""DirectorProviders for interactive LLM prompt handoff, manual editing, and VIDEO.md."""

from __future__ import annotations

import inspect
import json
import re
from collections.abc import Awaitable, Callable, Mapping
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from persiancraft.core.capsules import (
    REGISTERED_SCENE_TYPES,
    GenreCapsuleV1,
    load_genre_capsule,
)
from persiancraft.core.domain import (
    ASPECT_RATIO_DIMENSIONS,
    AudioConfigSpec,
    BeatSpec,
    DisclosureProfile,
    JobStage,
    OverlayLayerSpec,
    PluginKind,
    PluginManifest,
    ProjectMeta,
    ProjectSpecV1,
    SfxCue,
    TaslAttribution,
)
from persiancraft.core.persian_tones import PERSIAN_TONE_PRESETS, apply_tone_to_audio_config
from persiancraft.core.security import SecurityViolationError, reject_line_break_spoofing
from persiancraft.core.strict_input import repair_persian_text, suggest
from persiancraft.core.themes import (
    DEFAULT_STYLE_PACK_ID,
    RenderProfileSpec,
    resolve_theme_tokens,
)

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
        "visual_offset_ms",
        "world_id",
        "tone_tag",
        "speaker_id",
        "voice_id_override",
        "camera_preset",
        "is_hook",
        "scene_props",
        "asset_refs",
        "tasl_attributions",
        "sfx_cues",
        "puppet_state",
        "beat_overlays",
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
        "status",
        "tone_id",
        "tone",
    }
)

_FRONTMATTER_OTHER_KEYS: frozenset[str] = frozenset(
    {
        "fps",
        "width",
        "height",
        "clean_plate_export",
        "require_hero_approval",
        "hero_approved",
        "extensions",
        "audio_config",
        "disclosure",
        "custom_overlays",
        "hook_variants",
    }
)
_FRONTMATTER_KEYS: frozenset[str] = _FRONTMATTER_TEXT_KEYS | _FRONTMATTER_OTHER_KEYS
_FRONTMATTER_ALIASES: dict[str, str] = {
    "aspect": "aspect_ratio",
    "ratio": "aspect_ratio",
    "style": "style_pack_id",
    "name": "title",
    "language": "lang",
    "genre": "capsule",
}
# Near-miss beat bullet keys a model is likely to write -> the canonical bullet key.
_BEAT_BULLET_ALIASES: dict[str, str] = {
    "duration": "duration_ms",
    "length_ms": "duration_ms",
    "scene": "scene_type",
    "text": "display",
    "caption": "display",
    "subtitle": "display",
    "on_screen": "display",
    "narration": "tts",
    "voiceover": "tts",
    "voice_over": "tts",
    "speech": "tts",
    # Note: beat tone_tag allows free-form legacy tags (linter R22 warns if not a preset).
    "tone": "tone_tag",
    "transition": "transition_in",
    "camera": "camera_preset",
    "props": "scene_props",
    "hook": "is_hook",
}

_FRONTMATTER_EQUIVALENTS: dict[str, tuple[str, ...]] = {
    "capsule": ("capsule", "capsule_id", "genre_capsule"),
    "capsule_id": ("capsule", "capsule_id", "genre_capsule"),
    "genre_capsule": ("capsule", "capsule_id", "genre_capsule"),
    "style_pack_id": ("style_pack_id", "style_pack"),
    "style_pack": ("style_pack_id", "style_pack"),
    "tone_id": ("tone_id", "tone"),
    "tone": ("tone_id", "tone"),
}

_BEAT_EQUIVALENTS: dict[str, tuple[str, ...]] = {
    "display": ("display", "display_text"),
    "display_text": ("display", "display_text"),
    "tts": ("tts", "tts_text"),
    "tts_text": ("tts", "tts_text"),
    "duration_ms": ("duration_ms", "target_duration_ms"),
    "target_duration_ms": ("duration_ms", "target_duration_ms"),
}


def _resolve_md_key(
    key: str,
    *,
    allowed: frozenset[str],
    aliases: dict[str, str],
    equivalents: dict[str, tuple[str, ...]],
    already: dict[str, Any],
    where: str,
    notes: list[str] | None,
) -> str:
    """Map a VIDEO.md key to its canonical name or raise on unknown/conflicting keys."""
    if key in allowed:
        resolved = key
        is_alias = False
    elif key in aliases:
        resolved = aliases[key]
        is_alias = True
    else:
        hint = suggest(key, allowed, aliases)
        tip = f" Did you mean '{hint}'?" if hint else ""
        raise ValueError(
            f"Unknown VIDEO.md key '{key}' in {where}.{tip} "
            f"Allowed keys: {', '.join(sorted(allowed))}."
            " If this line is caption text, write it as '- display: ...'."
            if where.startswith("beat")
            else f"Unknown VIDEO.md key '{key}' in {where}.{tip} "
            f"Allowed keys: {', '.join(sorted(allowed))}."
        )

    family = equivalents.get(resolved, (resolved,))
    existing = next((cand for cand in family if cand in already), None)
    if existing is not None:
        raise ValueError(
            f"Duplicate or conflicting VIDEO.md key '{key}' in {where}: "
            f"conflicts with already-set '{existing}'."
        )
    if is_alias and notes is not None:
        notes.append(f"{where}: '{key}' read as '{resolved}'")
    return resolved


def _validate_registered_scene_type(beat: BeatSpec, where: str) -> None:
    """Reject unregistered beat scene_types with a closest-match suggestion."""
    if beat.scene_type not in REGISTERED_SCENE_TYPES:
        hint = suggest(beat.scene_type, set(REGISTERED_SCENE_TYPES), {})
        tip = f" Did you mean '{hint}'?" if hint else ""
        raise ValueError(
            f"{where} has unknown scene_type '{beat.scene_type}'.{tip} "
            f"Known scenes: {', '.join(sorted(REGISTERED_SCENE_TYPES))}."
        )


_DEFAULT_AUDIO_CONFIG_JSON: dict[str, Any] = AudioConfigSpec().model_dump(mode="json")
_DEFAULT_DISCLOSURE_JSON: dict[str, Any] = DisclosureProfile().model_dump(mode="json")
_DEFAULT_TYPOGRAPHY_PACK_ID: str = str(ProjectMeta.model_fields["typography_pack_id"].default)
_DEFAULT_DURATION_BAND: str = str(ProjectMeta.model_fields["duration_band"].default)
_DEFAULT_BEAT_SPEAKER_ID: str = str(BeatSpec.model_fields["speaker_id"].default)
_DEFAULT_BEAT_CAMERA_PRESET: str = str(BeatSpec.model_fields["camera_preset"].default)


_TONE_AUDIO_FIELDS: tuple[str, ...] = ("model_id", "stability", "similarity_boost", "post_atempo")


def _apply_tone_defaults(cfg: AudioConfigSpec, tone_id: str, notes: list[str]) -> AudioConfigSpec:
    """Fill voice settings from the tone preset unless the author set them explicitly."""
    toned = apply_tone_to_audio_config(cfg, tone_id)
    updates = {
        field: getattr(toned, field)
        for field in _TONE_AUDIO_FIELDS
        if field not in cfg.model_fields_set and getattr(toned, field) != getattr(cfg, field)
    }
    if updates:
        notes.append(f"tone '{tone_id}' applied to audio_config: {', '.join(sorted(updates))}")
        return cfg.model_copy(update=updates)
    return cfg


def _repair_beat_text(beat: BeatSpec, where: str, notes: list[str]) -> BeatSpec:
    """Apply safe Persian repairs to a beat's display/tts text and record what changed."""
    updates: dict[str, str] = {}
    for field in ("display_text", "tts_text"):
        repaired, kinds = repair_persian_text(getattr(beat, field))
        if kinds:
            updates[field] = repaired
            notes.extend(f"{where}.{field}: {kind}" for kind in kinds)
    return beat.model_copy(update=updates) if updates else beat


_JSON_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def _strip_trailing_commas_outside_strings(text: str) -> str:
    """Remove trailing commas before ``}`` or ``]`` ONLY outside quoted JSON strings."""
    out: list[str] = []
    in_str = False
    escaped = False
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            i += 1
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            if j < n and text[j] in "}]":
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def salvage_json_payload(raw_text: str) -> Any:
    """Recover JSON from markdown fences, trailing commas, or truncated LLM output.

    Inspired by ``zhouxiaoka/autoclip`` ``json_salvage.py``. Never executes code (pure
    ``json.loads`` after structural delimiter balancing) and raises ``ValueError`` when no
    valid JSON object or array can be salvaged.
    """
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Cannot salvage JSON from empty payload")

    cleaned = raw_text.lstrip("\ufeff").strip()
    cleaned = _JSON_FENCE_RE.sub("", cleaned).strip()

    # Fast path: already valid JSON.
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Locate the first JSON container start ('{' or '[').
    first_obj = cleaned.find("{")
    first_arr = cleaned.find("[")
    starts = [idx for idx in (first_obj, first_arr) if idx >= 0]
    if not starts:
        raise ValueError("No JSON object or array delimiter found in payload")
    start_idx = min(starts)
    candidate = cleaned[start_idx:]

    # Trim any trailing prose after the last matching closing delimiter when present.
    close_ch = "}" if candidate[0] == "{" else "]"
    last_close = candidate.rfind(close_ch)
    if last_close > 0:
        sliced = _strip_trailing_commas_outside_strings(candidate[: last_close + 1])
        try:
            return json.loads(sliced)
        except json.JSONDecodeError:
            pass

    # Structural repair for truncated LLM JSON: track string/escape state & open container stack.
    stack: list[str] = []
    in_str = False
    escaped = False
    last_complete_item_end = -1
    for idx, ch in enumerate(candidate):
        if in_str:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in ("{", "["):
            stack.append("}" if ch == "{" else "]")
        elif ch in ("}", "]") and stack and stack[-1] == ch:
            stack.pop()
            if len(stack) == 1 and candidate[0] == "[":
                last_complete_item_end = idx
            elif not stack:
                attempt = _strip_trailing_commas_outside_strings(candidate[: idx + 1])
                try:
                    return json.loads(attempt)
                except json.JSONDecodeError:
                    break

    # If top-level is an array with at least one full element before truncation, recover it.
    if candidate[0] == "[" and last_complete_item_end > 0:
        recovered_arr = _strip_trailing_commas_outside_strings(
            candidate[: last_complete_item_end + 1] + "]"
        )
        try:
            return json.loads(recovered_arr)
        except json.JSONDecodeError:
            pass

    # Otherwise close any dangling string, strip incomplete trailing key/comma, and close stack.
    repaired = candidate
    if in_str:
        if repaired.endswith("\\"):
            repaired = repaired[:-1]
        repaired += '"'
    repaired = re.sub(r",\s*$", "", repaired.rstrip())
    repaired = re.sub(r':\s*$', ": null", repaired)
    repaired = _strip_trailing_commas_outside_strings(repaired)
    if stack:
        repaired += "".join(reversed(stack))
    repaired = _strip_trailing_commas_outside_strings(repaired)
    try:
        return json.loads(repaired)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to salvage malformed JSON payload: {exc}") from exc


async def proofread_draft_beats_batched(
    spec: ProjectSpecV1,
    *,
    enabled: bool = False,
    stage: JobStage | str = JobStage.DRAFT,
    proofreader_fn: Callable[
        [list[dict[str, str]]],
        Awaitable[list[dict[str, str]] | str] | list[dict[str, str]] | str,
    ]
    | None = None,
) -> tuple[ProjectSpecV1, list[str]]:
    """Opt-in Pre-TTS batched LLM subtitle proofreader restricted strictly to DRAFT stage.

    Disabled by default (`enabled=False` -> 0 ms / 0 calls). Re-validates every suggestion with
    `reject_line_break_spoofing()` and `_repair_beat_text()` before returning the updated spec.
    """
    if not enabled:
        return spec, []

    norm_stage = stage.value if isinstance(stage, JobStage) else str(stage or "").strip().upper()
    if norm_stage != JobStage.DRAFT.value:
        raise ValueError(
            f"Pre-TTS subtitle proofreader may only run in DRAFT stage (got stage={norm_stage!r})"
        )
    if proofreader_fn is None:
        return spec, ["proofreader_skipped:no_callback"]

    batch_payload = [
        {"id": b.id, "display_text": b.display_text, "tts_text": b.tts_text}
        for b in spec.beats
    ]
    raw_result = proofreader_fn(batch_payload)
    edited_items: Any = await raw_result if inspect.isawaitable(raw_result) else raw_result
    if isinstance(edited_items, str):
        edited_items = salvage_json_payload(edited_items)
    if not isinstance(edited_items, list) or len(edited_items) != len(spec.beats):
        raise ValueError(
            "Batched proofreader must return one entry per beat in identical order"
        )

    notes: list[str] = []
    updated_beats: list[BeatSpec] = []
    for beat, candidate in zip(spec.beats, edited_items, strict=True):
        if not isinstance(candidate, Mapping) or str(candidate.get("id") or "") != beat.id:
            raise ValueError(
                f"Batched proofreader beat id mismatch (expected {beat.id!r})"
            )
        updates: dict[str, str] = {}
        for field in ("display_text", "tts_text"):
            if field in candidate and candidate[field] is not None:
                val = str(candidate[field]).strip()
                if not val:
                    raise ValueError(f"Proofreader returned empty {field} for beat '{beat.id}'")
                reject_line_break_spoofing(val)
                if val != getattr(beat, field):
                    updates[field] = val
        if updates:
            # Re-validate via omission-preserving payload so validators run & unset stay unset.
            beat_payload = {**beat.model_dump(exclude_unset=True), **updates}
            next_beat = BeatSpec.model_validate(
                beat_payload,
                context={"allow_legacy_beat_ids": True},
            )
        else:
            next_beat = beat
        if spec.project_meta.lang == "fa":
            next_beat = _repair_beat_text(next_beat, f"proofread.{beat.id}", notes)
        # Re-check UTS #55 after Persian repairs as defense-in-depth.
        reject_line_break_spoofing(next_beat.display_text)
        reject_line_break_spoofing(next_beat.tts_text)
        if updates:
            notes.append(f"proofread.{beat.id}: updated {', '.join(sorted(updates))}")
        updated_beats.append(next_beat)

    return spec.model_copy(update={"beats": updated_beats}), notes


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


def _parse_json_dict_list(raw_value: Any, field_name: str) -> list[dict[str, Any]]:
    """Parse and validate a JSON list of objects."""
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
    if not isinstance(parsed, list) or not all(isinstance(item, dict) for item in parsed):
        raise ValueError(f"Field '{field_name}' must be a JSON array of objects")
    return parsed


def _parse_hook_variants(raw_value: Any) -> list[list[BeatSpec]]:
    """Parse and validate hook_variants (JSON array of beat-object arrays)."""
    parsed: Any
    if isinstance(raw_value, list):
        parsed = raw_value
    elif isinstance(raw_value, str):
        try:
            parsed = json.loads(raw_value.strip())
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON array for 'hook_variants': {exc}") from exc
    else:
        raise ValueError("Expected JSON array for 'hook_variants'")
    if not isinstance(parsed, list):
        raise ValueError("Field 'hook_variants' must be a JSON array of beat arrays")
    variants: list[list[BeatSpec]] = []
    for v_idx, raw_variant in enumerate(parsed):
        if not isinstance(raw_variant, list):
            raise ValueError(
                f"Field 'hook_variants[{v_idx}]' must be a JSON array of beat objects"
            )
        variant_beats: list[BeatSpec] = []
        for b_idx, raw_beat in enumerate(raw_variant):
            if not isinstance(raw_beat, dict):
                raise ValueError(
                    f"Field 'hook_variants[{v_idx}][{b_idx}]' must be a JSON object"
                )
            try:
                variant_beats.append(BeatSpec.model_validate(raw_beat))
            except ValidationError as exc:
                raise ValueError(
                    f"Invalid beat in 'hook_variants[{v_idx}][{b_idx}]': {exc}"
                ) from exc
        variants.append(variant_beats)
    return variants


def _diff_json_dict(
    current: dict[str, Any],
    defaults: dict[str, Any],
) -> dict[str, Any]:
    """Return only keys whose value or exact type differs from defaults."""
    diff: dict[str, Any] = {}
    for key, value in current.items():
        default_value = defaults.get(key)
        if (
            key not in defaults
            or type(value) is not type(default_value)
            or value != default_value
        ):
            diff[key] = value
    return diff


def _validate_no_unsafe_control_chars(
    value: str,
    field_name: str,
    *,
    allow_newlines: bool = True,
) -> None:
    """Reject UTS #55 spoofing, NUL bytes, and disallowed control characters."""
    try:
        reject_line_break_spoofing(value)
    except SecurityViolationError as exc:
        raise ValueError(f"Unsafe Unicode in '{field_name}': {exc}") from exc
    if "\x00" in value:
        raise ValueError(f"Null byte forbidden in '{field_name}'")
    for ch in value:
        code = ord(ch)
        if allow_newlines and ch in ("\t", "\n", "\r"):
            continue
        if code < 0x20 or 0x7F <= code <= 0x9F:
            raise ValueError(
                f"Control character U+{code:04X} forbidden in '{field_name}'"
            )


def _validate_nested_strings(value: Any, field_name: str) -> None:
    """Recursively validate strings inside structured JSON payloads before dumping."""
    if isinstance(value, str):
        _validate_no_unsafe_control_chars(value, field_name, allow_newlines=True)
    elif isinstance(value, dict):
        for k, v in value.items():
            if isinstance(k, str):
                _validate_no_unsafe_control_chars(k, field_name, allow_newlines=True)
            _validate_nested_strings(v, field_name)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _validate_nested_strings(item, field_name)


def _format_json_field(value: Any, field_name: str) -> str:
    """Validate and serialize a structured value as compact single-line JSON."""
    _validate_nested_strings(value, field_name)
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _validate_beat_id(beat_id: str, context: str = "beat.id") -> str:
    """Validate any BeatSpec.id (1..64 chars) safe for '## Beat <id>' headings."""
    if not beat_id or not beat_id.strip():
        raise ValueError(f"Empty {context} is not allowed")
    if beat_id != beat_id.strip():
        raise ValueError(
            f"Invalid {context} {beat_id!r}: leading or trailing whitespace is not allowed"
        )
    if len(beat_id) > 64:
        raise ValueError(f"Invalid {context} {beat_id!r}: exceeds 64 characters")
    _validate_no_unsafe_control_chars(beat_id, context, allow_newlines=False)
    for ch in beat_id:
        if ch in "[]":
            raise ValueError(
                f"Bracket character {ch!r} forbidden in {context}: {beat_id!r}"
            )
    return beat_id


def _format_single_line_text(value: str, field_name: str) -> str:
    """Format a text value onto a single safe Markdown line without newline injection."""
    _validate_no_unsafe_control_chars(value, field_name, allow_newlines=True)
    if (
        "\n" in value
        or "\r" in value
        or "\t" in value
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

    _validate_beat_id(body, context=f"beat ID in heading '## {raw_header.strip()}'")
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
            priority=30,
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
        spec, _notes = self.parse_video_md_with_report(
            markdown_text, project_id=project_id, capsule_id=capsule_id, config_dir=config_dir
        )
        return spec

    def parse_video_md_with_report(
        self,
        markdown_text: str,
        *,
        project_id: str | None = None,
        capsule_id: str | None = None,
        config_dir: Path | None = None,
    ) -> tuple[ProjectSpecV1, list[str]]:
        """Parse VIDEO.md and also return the list of automatic repairs that were applied.

        Repairs: near-miss keys (e.g. '- duration:' -> duration_ms) and, for lang fa,
        Arabic letters/digits folded to Persian plus safe half-space insertion.
        Unknown keys raise ValueError with a 'did you mean' suggestion.
        """
        notes: list[str] = []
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

        frontmatter, body_start_idx = self._parse_frontmatter(lines, notes=notes)
        raw_beats, h1_title = self._parse_beat_sections(lines[body_start_idx:], notes=notes)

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
            else (capsule.default_style_pack_id if capsule else DEFAULT_STYLE_PACK_ID)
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
        if "status" in frontmatter and frontmatter["status"] not in (None, ""):
            meta_data["status"] = str(frontmatter["status"]).strip()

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

        if "hero_approved" in frontmatter and frontmatter["hero_approved"] not in (None, ""):
            extensions["hero_approved"] = _parse_strict_bool(
                frontmatter["hero_approved"], "hero_approved"
            )

        tone_raw = frontmatter.get("tone_id") or frontmatter.get("tone")
        if isinstance(tone_raw, str) and tone_raw.strip():
            extensions["tone_id"] = tone_raw.strip()
        elif capsule is not None and capsule.default_tone_id is not None:
            extensions["tone_id"] = capsule.default_tone_id

        audio_config = AudioConfigSpec()
        if "audio_config" in frontmatter and frontmatter["audio_config"] not in (None, ""):
            raw_audio = _parse_json_dict(frontmatter["audio_config"], "audio_config")
            try:
                audio_config = AudioConfigSpec.model_validate(raw_audio)
            except ValidationError as exc:
                raise ValueError(f"Invalid VIDEO.md audio_config: {exc}") from exc

        tone_id = extensions.get("tone_id")
        if isinstance(tone_id, str):
            if tone_id not in PERSIAN_TONE_PRESETS:
                hint = suggest(tone_id, set(PERSIAN_TONE_PRESETS), {})
                tip = f" Did you mean '{hint}'?" if hint else ""
                raise ValueError(
                    f"Unknown tone_id '{tone_id}'.{tip} "
                    f"Known tones: {', '.join(sorted(PERSIAN_TONE_PRESETS))}."
                )
            audio_config = _apply_tone_defaults(audio_config, tone_id, notes)

        disclosure = DisclosureProfile()
        if "disclosure" in frontmatter and frontmatter["disclosure"] not in (None, ""):
            raw_disclosure = _parse_json_dict(frontmatter["disclosure"], "disclosure")
            try:
                disclosure = DisclosureProfile.model_validate(raw_disclosure)
            except ValidationError as exc:
                raise ValueError(f"Invalid VIDEO.md disclosure: {exc}") from exc

        custom_overlays: list[OverlayLayerSpec] = []
        if "custom_overlays" in frontmatter and frontmatter["custom_overlays"] not in (None, ""):
            raw_overlays = _parse_json_dict_list(
                frontmatter["custom_overlays"], "custom_overlays"
            )
            try:
                custom_overlays = [
                    OverlayLayerSpec.model_validate(item) for item in raw_overlays
                ]
            except ValidationError as exc:
                raise ValueError(f"Invalid VIDEO.md custom_overlays: {exc}") from exc

        hook_variants: list[list[BeatSpec]] = []
        if "hook_variants" in frontmatter and frontmatter["hook_variants"] not in (None, ""):
            hook_variants = _parse_hook_variants(frontmatter["hook_variants"])
            for v_idx, variant in enumerate(hook_variants):
                for b_idx, variant_beat in enumerate(variant):
                    _validate_registered_scene_type(
                        variant_beat,
                        f"hook_variants[{v_idx}][{b_idx}] (beat '{variant_beat.id}')",
                    )

        effective_theme_id = style_pack_id
        raw_ext_theme = extensions.get("theme_pack")
        if isinstance(raw_ext_theme, str) and raw_ext_theme.strip():
            effective_theme_id = raw_ext_theme.strip()
        theme_tokens = resolve_theme_tokens(effective_theme_id, config_dir=config_dir)
        raw_theme_rp = theme_tokens.get("render_profile")
        theme_render_profile: RenderProfileSpec | None = (
            RenderProfileSpec.model_validate(raw_theme_rp)
            if isinstance(raw_theme_rp, Mapping)
            else None
        )

        # Effective render profile cascade: theme -> capsule -> project extensions.render_profile
        effective_render_profile = RenderProfileSpec()
        if theme_render_profile is not None:
            effective_render_profile = effective_render_profile.merged_with(theme_render_profile)
        if capsule is not None:
            if "default_scene_type" not in capsule.render_profile.model_fields_set:
                effective_render_profile = effective_render_profile.merged_with(
                    {"default_scene_type": capsule.default_scene_type}
                )
            effective_render_profile = effective_render_profile.merged_with(capsule.render_profile)
        raw_ext_rp = extensions.get("render_profile")
        if isinstance(raw_ext_rp, (RenderProfileSpec, Mapping)):
            try:
                effective_render_profile = effective_render_profile.merged_with(raw_ext_rp)
            except (ValidationError, ValueError) as exc:
                raise ValueError(f"Invalid VIDEO.md extensions.render_profile: {exc}") from exc

        vg_shot_ids_set: set[str] = set()
        raw_vg_manifest = extensions.get("shot_manifest")
        if raw_vg_manifest is None:
            raw_vg_manifest = extensions.get("video_gen_manifest")
        if isinstance(raw_vg_manifest, Mapping):
            raw_shots = raw_vg_manifest.get("shots")
            if isinstance(raw_shots, list):
                for s_item in raw_shots:
                    if isinstance(s_item, Mapping) and s_item.get("id"):
                        trimmed_sid = str(s_item["id"]).strip()
                        if trimmed_sid:
                            vg_shot_ids_set.add(trimmed_sid)
        vg_shot_ids = frozenset(vg_shot_ids_set)

        beats: list[BeatSpec] = []
        seen_ids: set[str] = set()
        for idx, raw_beat in enumerate(raw_beats):
            beat = self._build_beat_spec(
                raw_beat,
                idx=idx,
                capsule=capsule,
                theme_render_profile=theme_render_profile,
                effective_render_profile=effective_render_profile,
                vg_shot_ids=vg_shot_ids,
            )
            if beat.id in seen_ids:
                raise ValueError(f"Duplicate beat IDs are not allowed: {beat.id!r}")
            _validate_registered_scene_type(beat, f"Beat '{beat.id}'")
            seen_ids.add(beat.id)
            beats.append(beat)

        if project_meta.lang == "fa":
            beats = [_repair_beat_text(beat, f"beat {beat.id}", notes) for beat in beats]
            hook_variants = [
                [_repair_beat_text(b, f"hook_variant {i} beat {b.id}", notes) for b in variant]
                for i, variant in enumerate(hook_variants)
            ]

        try:
            spec = ProjectSpecV1(
                project_meta=project_meta,
                beats=beats,
                hook_variants=hook_variants,
                audio_config=audio_config,
                custom_overlays=custom_overlays,
                disclosure=disclosure,
                extensions=extensions,
            )
        except ValidationError as exc:
            raise ValueError(f"Invalid VIDEO.md project spec: {exc}") from exc
        return spec, notes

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

        emitted_ext_keys: set[str] = set()
        capsule_id = spec.extensions.get("genre_capsule_id")
        if isinstance(capsule_id, str) and capsule_id.strip():
            fm_lines.append(f"capsule: {_format_single_line_text(capsule_id.strip(), 'capsule')}")
            emitted_ext_keys.add("genre_capsule_id")

        fm_lines.append(f"aspect_ratio: {meta.aspect_ratio}")
        fm_lines.append(
            f"style_pack_id: {_format_single_line_text(meta.style_pack_id, 'style_pack_id')}"
        )
        if meta.typography_pack_id != _DEFAULT_TYPOGRAPHY_PACK_ID:
            typo_val = _format_single_line_text(meta.typography_pack_id, "typography_pack_id")
            fm_lines.append(f"typography_pack_id: {typo_val}")
        fm_lines.append(f"format_profile: {meta.format_profile}")
        fm_lines.append(f"safe_zone_profile: {meta.safe_zone_profile}")
        if meta.duration_band != _DEFAULT_DURATION_BAND:
            fm_lines.append(f"duration_band: {meta.duration_band}")
        if meta.brand_kit_id:
            fm_lines.append(
                f"brand_kit_id: {_format_single_line_text(meta.brand_kit_id, 'brand_kit_id')}"
            )
        if meta.ad_campaign_id:
            fm_lines.append(
                f"ad_campaign_id: {_format_single_line_text(meta.ad_campaign_id, 'ad_campaign_id')}"
            )
        if meta.status != JobStage.DRAFT:
            fm_lines.append(f"status: {meta.status.value}")

        tone_id = spec.extensions.get("tone_id")
        if isinstance(tone_id, str) and tone_id.strip():
            fm_lines.append(f"tone_id: {_format_single_line_text(tone_id.strip(), 'tone_id')}")
            emitted_ext_keys.add("tone_id")

        fm_lines.append(f"fps: {meta.fps}")
        default_w, default_h = ASPECT_RATIO_DIMENSIONS[meta.aspect_ratio]
        if (meta.width, meta.height) != (default_w, default_h):
            fm_lines.append(f"width: {meta.width}")
            fm_lines.append(f"height: {meta.height}")
        if meta.clean_plate_export:
            fm_lines.append("clean_plate_export: true")

        if "require_hero_approval" in spec.extensions and isinstance(
            spec.extensions["require_hero_approval"], bool
        ):
            hero_flag = "true" if spec.extensions["require_hero_approval"] else "false"
            fm_lines.append(f"require_hero_approval: {hero_flag}")
            emitted_ext_keys.add("require_hero_approval")

        if "hero_approved" in spec.extensions and isinstance(
            spec.extensions["hero_approved"], bool
        ):
            approved_flag = "true" if spec.extensions["hero_approved"] else "false"
            fm_lines.append(f"hero_approved: {approved_flag}")
            emitted_ext_keys.add("hero_approved")

        normalized_tone = (
            tone_id.strip() if isinstance(tone_id, str) and tone_id.strip() else None
        )
        has_valid_tone = bool(normalized_tone and normalized_tone in PERSIAN_TONE_PRESETS)
        has_capsule = isinstance(capsule_id, str) and bool(capsule_id.strip())
        audio_dump = spec.audio_config.model_dump(mode="json")
        if has_valid_tone and normalized_tone is not None:
            audio_baseline = apply_tone_to_audio_config(
                AudioConfigSpec(), normalized_tone
            ).model_dump(mode="json")
        else:
            audio_baseline = _DEFAULT_AUDIO_CONFIG_JSON
        audio_diff = _diff_json_dict(audio_dump, audio_baseline)
        if has_capsule and not has_valid_tone:
            for field in _TONE_AUDIO_FIELDS:
                audio_diff.setdefault(field, audio_dump[field])
        if audio_diff:
            fm_lines.append(f"audio_config: {_format_json_field(audio_diff, 'audio_config')}")

        disclosure_diff = _diff_json_dict(
            spec.disclosure.model_dump(mode="json"),
            _DEFAULT_DISCLOSURE_JSON,
        )
        if disclosure_diff:
            fm_lines.append(
                f"disclosure: {_format_json_field(disclosure_diff, 'disclosure')}"
            )

        if spec.custom_overlays:
            overlays_payload = [layer.model_dump(mode="json") for layer in spec.custom_overlays]
            fm_lines.append(
                f"custom_overlays: {_format_json_field(overlays_payload, 'custom_overlays')}"
            )

        if spec.hook_variants:
            variants_payload = [
                [beat.model_dump(mode="json") for beat in variant]
                for variant in spec.hook_variants
            ]
            fm_lines.append(
                f"hook_variants: {_format_json_field(variants_payload, 'hook_variants')}"
            )

        extra_ext = {
            k: v for k, v in spec.extensions.items() if k not in emitted_ext_keys
        }
        if extra_ext:
            fm_lines.append(f"extensions: {_format_json_field(extra_ext, 'extensions')}")
        fm_lines.append("---")

        sections: list[str] = ["\n".join(fm_lines)]

        for beat in spec.beats:
            _validate_beat_id(beat.id, context="beat.id for VIDEO.md dump")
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
            if beat.speaker_id != _DEFAULT_BEAT_SPEAKER_ID:
                beat_lines.append(
                    f"- speaker_id: {_format_single_line_text(beat.speaker_id, 'speaker_id')}"
                )
            if beat.voice_id_override:
                beat_lines.append(
                    "- voice_id_override: "
                    f"{_format_single_line_text(beat.voice_id_override, 'voice_id_override')}"
                )
            if beat.camera_preset != _DEFAULT_BEAT_CAMERA_PRESET:
                cam_val = _format_single_line_text(beat.camera_preset, "camera_preset")
                beat_lines.append(f"- camera_preset: {cam_val}")
            if beat.visual_offset_ms != 0:
                beat_lines.append(f"- visual_offset_ms: {int(beat.visual_offset_ms)}")
            if beat.world_id:
                world_val = _format_single_line_text(beat.world_id, "world_id")
                beat_lines.append(f"- world_id: {world_val}")
            if beat.asset_refs:
                beat_lines.append(
                    f"- asset_refs: {_format_json_field(beat.asset_refs, 'asset_refs')}"
                )
            if beat.tasl_attributions:
                tasl_payload = [item.model_dump(mode="json") for item in beat.tasl_attributions]
                beat_lines.append(
                    "- tasl_attributions: "
                    f"{_format_json_field(tasl_payload, 'tasl_attributions')}"
                )
            if beat.sfx_cues:
                sfx_payload = [cue.model_dump(mode="json") for cue in beat.sfx_cues]
                beat_lines.append(
                    f"- sfx_cues: {_format_json_field(sfx_payload, 'sfx_cues')}"
                )
            if beat.puppet_state:
                beat_lines.append(
                    "- puppet_state: "
                    f"{_format_json_field(beat.puppet_state, 'puppet_state')}"
                )
            if beat.beat_overlays:
                beat_ov_payload = [ov.model_dump(mode="json") for ov in beat.beat_overlays]
                beat_lines.append(
                    "- beat_overlays: "
                    f"{_format_json_field(beat_ov_payload, 'beat_overlays')}"
                )
            if beat.scene_props:
                beat_lines.append(
                    f"- scene_props: {_format_json_field(beat.scene_props, 'scene_props')}"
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
    def _parse_frontmatter(
        lines: list[str], notes: list[str] | None = None
    ) -> tuple[dict[str, Any], int]:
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
            key = _resolve_md_key(
                key,
                allowed=_FRONTMATTER_KEYS,
                aliases=_FRONTMATTER_ALIASES,
                equivalents=_FRONTMATTER_EQUIVALENTS,
                already=frontmatter,
                where="frontmatter",
                notes=notes,
            )
            if key in _FRONTMATTER_TEXT_KEYS:
                frontmatter[key] = _parse_text_field(val_raw)
            else:
                frontmatter[key] = _parse_md_scalar(val_raw)
        return frontmatter, end_idx + 1

    @staticmethod
    def _parse_beat_sections(
        lines: list[str], notes: list[str] | None = None
    ) -> tuple[list[dict[str, Any]], str | None]:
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
                key = _resolve_md_key(
                    bullet_match.group(1).strip().lower(),
                    allowed=_BEAT_META_KEYS,
                    aliases=_BEAT_BULLET_ALIASES,
                    equivalents=_BEAT_EQUIVALENTS,
                    already=current["fields"],
                    where=f"beat {current['id']}",
                    notes=notes,
                )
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
        theme_render_profile: RenderProfileSpec | None = None,
        effective_render_profile: RenderProfileSpec | None = None,
        vg_shot_ids: frozenset[str] = frozenset(),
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

        parsed_scene_props: dict[str, Any] | None = None
        if "scene_props" in fields and fields["scene_props"].strip():
            parsed_scene_props = _parse_json_dict(
                fields["scene_props"], f"beat[{beat_id}].scene_props"
            )

        parsed_asset_refs: list[str] | None = None
        if "asset_refs" in fields and fields["asset_refs"].strip():
            parsed_asset_refs = _parse_json_str_list(
                fields["asset_refs"], f"beat[{beat_id}].asset_refs"
            )

        scene_type_raw = fields.get("scene_type")
        if scene_type_raw is not None and scene_type_raw.strip():
            scene_type = _parse_text_field(scene_type_raw)
        elif effective_render_profile is not None:
            scene_type = effective_render_profile.resolve_scene_for_props(
                parsed_scene_props,
                fallback=effective_render_profile.default_scene_type or "kinetic_typo",
            )
        elif capsule is not None:
            rp_default_scene = (
                capsule.render_profile.default_scene_type
                if "default_scene_type" in capsule.render_profile.model_fields_set
                else None
            )
            scene_type = capsule.render_profile.resolve_scene_for_props(
                parsed_scene_props,
                fallback=rp_default_scene or capsule.default_scene_type,
            )
        elif theme_render_profile is not None:
            scene_type = theme_render_profile.resolve_scene_for_props(
                parsed_scene_props,
                fallback=theme_render_profile.default_scene_type or "kinetic_typo",
            )
        else:
            scene_type = "kinetic_typo"

        duration_raw = fields.get("duration_ms")
        if duration_raw is None:
            duration_raw = fields.get("target_duration_ms")
        target_duration_ms = (
            _parse_strict_int(duration_raw, f"beat[{beat_id}].duration_ms")
            if duration_raw is not None and duration_raw.strip()
            else (capsule.default_beat_duration_ms if capsule else 2500)
        )

        visual_mode_raw = fields.get("visual_mode")
        if visual_mode_raw is not None and visual_mode_raw.strip():
            visual_mode = _parse_text_field(visual_mode_raw)
        else:
            if effective_render_profile is not None:
                implicit_mode = effective_render_profile.default_visual_mode
            elif capsule is not None:
                implicit_mode = capsule.render_profile.default_visual_mode
            elif theme_render_profile is not None:
                implicit_mode = theme_render_profile.default_visual_mode
            else:
                implicit_mode = "vector_motion"

            has_explicit_plate_url = (
                isinstance(parsed_scene_props, Mapping)
                and isinstance(parsed_scene_props.get("video_plate_url"), str)
                and bool(parsed_scene_props["video_plate_url"].strip())
            )
            has_plate_source = (
                has_explicit_plate_url
                or (
                    bool(parsed_asset_refs)
                    and isinstance(parsed_asset_refs[0], str)
                    and bool(parsed_asset_refs[0].strip())
                )
                or (beat_id in vg_shot_ids)
            )
            if implicit_mode == "video_plate":
                visual_mode = "video_plate" if has_plate_source else "vector_motion"
            elif has_explicit_plate_url:
                visual_mode = "video_plate"
            else:
                visual_mode = implicit_mode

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
        if "visual_offset_ms" in fields and fields["visual_offset_ms"].strip():
            try:
                beat_data["visual_offset_ms"] = int(fields["visual_offset_ms"].strip())
            except ValueError as exc:
                raise ValueError(
                    f"Invalid beat[{beat_id}].visual_offset_ms in VIDEO.md: {exc}"
                ) from exc
        if "world_id" in fields and fields["world_id"].strip():
            beat_data["world_id"] = _parse_text_field(fields["world_id"])
        if parsed_scene_props is not None:
            beat_data["scene_props"] = parsed_scene_props
        if "puppet_state" in fields and fields["puppet_state"].strip():
            beat_data["puppet_state"] = _parse_json_dict(
                fields["puppet_state"], f"beat[{beat_id}].puppet_state"
            )
        if parsed_asset_refs is not None:
            beat_data["asset_refs"] = parsed_asset_refs
        if "tasl_attributions" in fields and fields["tasl_attributions"].strip():
            raw_tasl = _parse_json_dict_list(
                fields["tasl_attributions"], f"beat[{beat_id}].tasl_attributions"
            )
            try:
                beat_data["tasl_attributions"] = [
                    TaslAttribution.model_validate(item) for item in raw_tasl
                ]
            except ValidationError as exc:
                raise ValueError(
                    f"Invalid beat[{beat_id}].tasl_attributions in VIDEO.md: {exc}"
                ) from exc
        if "sfx_cues" in fields and fields["sfx_cues"].strip():
            raw_sfx = _parse_json_dict_list(
                fields["sfx_cues"], f"beat[{beat_id}].sfx_cues"
            )
            try:
                beat_data["sfx_cues"] = [SfxCue.model_validate(item) for item in raw_sfx]
            except ValidationError as exc:
                raise ValueError(
                    f"Invalid beat[{beat_id}].sfx_cues in VIDEO.md: {exc}"
                ) from exc
        if "beat_overlays" in fields and fields["beat_overlays"].strip():
            raw_beat_overlays = _parse_json_dict_list(
                fields["beat_overlays"], f"beat[{beat_id}].beat_overlays"
            )
            try:
                beat_data["beat_overlays"] = [
                    OverlayLayerSpec.model_validate(item) for item in raw_beat_overlays
                ]
            except ValidationError as exc:
                raise ValueError(
                    f"Invalid beat[{beat_id}].beat_overlays in VIDEO.md: {exc}"
                ) from exc

        try:
            return BeatSpec.model_validate(beat_data)
        except ValidationError as exc:
            raise ValueError(f"Invalid beat '{beat_id}' in VIDEO.md: {exc}") from exc
