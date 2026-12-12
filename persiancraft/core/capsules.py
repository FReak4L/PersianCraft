"""Declarative Genre Capsules (GenreCapsuleV1) loader and catalog for PersianCraft Studio."""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from persiancraft.core.domain import (
    AspectRatio,
    FormatProfile,
    SafeZoneProfileName,
    TransitionInKind,
)
from persiancraft.core.persian_tones import PERSIAN_TONE_PRESETS

DEFAULT_CAPSULES_DIR = Path(__file__).resolve().parents[2] / "config" / "genre_capsules"

REGISTERED_SCENE_TYPES: frozenset[str] = frozenset(
    {
        "blueprint_puppet",
        "kinetic_typo",
        "photo_kenburns",
        "split_compare",
        "data_kpi_chart",
        "whiteboard_stroke",
        "depth_cutout",
        "code_walkthrough",
        "comic_drama",
        "product_showcase",
    }
)

_SAFE_CAPSULE_ID_PATTERN = r"^[a-z0-9][a-z0-9_-]{0,63}$"
_SAFE_CAPSULE_ID_RE = re.compile(_SAFE_CAPSULE_ID_PATTERN)


class GenreCapsuleV1(BaseModel):
    """Declarative genre preset bundling style pack, scene types, aspect ratio, and pacing."""

    id: str = Field(min_length=1, max_length=64, pattern=_SAFE_CAPSULE_ID_PATTERN)
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=600)
    default_lang: Literal["fa", "en"] = "fa"
    default_aspect_ratio: AspectRatio = "9:16"
    default_format_profile: FormatProfile = "shorts"
    default_safe_zone_profile: SafeZoneProfileName = "universal"
    default_style_pack_id: str = Field(
        min_length=1,
        max_length=64,
        pattern=_SAFE_CAPSULE_ID_PATTERN,
    )
    default_tone_id: str | None = None
    default_scene_type: str
    recommended_scene_types: list[str] = Field(min_length=1)
    default_transition_in: TransitionInKind = "cut"
    default_transition_ms: int = Field(default=240, ge=0, le=1200)
    require_hero_approval: bool = True
    beat_structure_hints: list[str] = Field(default_factory=list)
    default_beat_duration_ms: int = Field(default=2600, ge=400, le=30000)
    extensions: dict[str, Any] = Field(default_factory=dict)

    @field_validator("default_tone_id")
    @classmethod
    def _validate_tone_id(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = value.strip()
        if not cleaned:
            return None
        if cleaned not in PERSIAN_TONE_PRESETS:
            valid = ", ".join(sorted(PERSIAN_TONE_PRESETS))
            raise ValueError(
                f"Unknown default_tone_id {value!r}; must match PERSIAN_TONE_PRESETS ({valid})"
            )
        return cleaned

    @field_validator("default_scene_type")
    @classmethod
    def _validate_default_scene_type(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned not in REGISTERED_SCENE_TYPES:
            valid = ", ".join(sorted(REGISTERED_SCENE_TYPES))
            raise ValueError(
                f"Unknown default_scene_type {value!r}; must be one of: {valid}"
            )
        return cleaned

    @field_validator("recommended_scene_types")
    @classmethod
    def _validate_recommended_scene_types(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("recommended_scene_types must be a non-empty list")
        normalized: list[str] = []
        seen: set[str] = set()
        for item in value:
            cleaned = item.strip()
            if cleaned not in REGISTERED_SCENE_TYPES:
                valid = ", ".join(sorted(REGISTERED_SCENE_TYPES))
                raise ValueError(
                    f"Unknown scene_type {item!r} in recommended_scene_types; "
                    f"must be one of: {valid}"
                )
            if cleaned not in seen:
                seen.add(cleaned)
                normalized.append(cleaned)
        return normalized

    def to_summary(self) -> dict[str, Any]:
        """Return compact catalog summary dict for UI/CLI/MCP listing."""
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "default_aspect_ratio": self.default_aspect_ratio,
            "default_style_pack_id": self.default_style_pack_id,
            "default_scene_type": self.default_scene_type,
            "recommended_scene_types": list(self.recommended_scene_types),
            "default_tone_id": self.default_tone_id,
            "require_hero_approval": self.require_hero_approval,
        }


def _validate_capsule_id(capsule_id: str) -> str:
    """Strictly validate a capsule ID against traversal, path separators, and null bytes."""
    if not isinstance(capsule_id, str) or not capsule_id:
        raise ValueError(f"Invalid genre capsule id: {capsule_id!r}")
    if (
        ".." in capsule_id
        or "/" in capsule_id
        or "\\" in capsule_id
        or "\x00" in capsule_id
        or not _SAFE_CAPSULE_ID_RE.match(capsule_id)
    ):
        raise ValueError(f"Unsafe or invalid genre capsule id: {capsule_id!r}")
    return capsule_id


def resolve_capsules_dir(config_dir: Path | None = None) -> Path:
    """Resolve the genre_capsules directory from an optional config or direct directory path."""
    if config_dir is None:
        return DEFAULT_CAPSULES_DIR
    base = Path(config_dir)
    nested = base / "genre_capsules"
    if nested.is_dir():
        return nested
    if base.is_dir() and any(base.glob("*.json")):
        return base
    return nested


def load_genre_capsule(
    capsule_id: str,
    config_dir: Path | None = None,
) -> GenreCapsuleV1:
    """Load and validate a GenreCapsuleV1 by ID with strict path-traversal guards."""
    safe_id = _validate_capsule_id(capsule_id)
    capsules_dir = resolve_capsules_dir(config_dir)
    resolved_dir = capsules_dir.resolve()
    candidate = (capsules_dir / f"{safe_id}.json").resolve()
    if not candidate.is_relative_to(resolved_dir):
        raise ValueError(f"Path traversal rejected for capsule_id: {capsule_id!r}")
    if not candidate.is_file():
        known = sorted(path.stem for path in capsules_dir.glob("*.json"))
        close = difflib.get_close_matches(safe_id, known, n=1)
        suggestion = f" Did you mean {close[0]!r}?" if close else ""
        raise FileNotFoundError(
            f"Genre capsule not found: {safe_id}.{suggestion} Known capsules: {', '.join(known)}"
        )

    raw = json.loads(candidate.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Genre capsule '{safe_id}' JSON must be an object")
    capsule = GenreCapsuleV1.model_validate(raw)
    if capsule.id != safe_id:
        raise ValueError(
            f"Genre capsule id mismatch: file '{safe_id}.json' declared id {capsule.id!r}"
        )
    return capsule


def list_genre_capsules(config_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return validated summary dicts for all genre capsules sorted by ID."""
    capsules_dir = resolve_capsules_dir(config_dir)
    if not capsules_dir.is_dir():
        return []
    resolved_dir = capsules_dir.resolve()
    summaries: list[dict[str, Any]] = []
    for path in sorted(capsules_dir.glob("*.json")):
        resolved = path.resolve()
        if not resolved.is_relative_to(resolved_dir) or not resolved.is_file():
            continue
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Genre capsule '{path.name}' JSON must be an object")
        capsule = GenreCapsuleV1.model_validate(raw)
        summaries.append(capsule.to_summary())
    summaries.sort(key=lambda item: str(item["id"]))
    return summaries
