"""W3C DTCG 2025.10 ThemePackV2 loader, RenderProfileSpec, video distiller & CSS validator."""

from __future__ import annotations

import contextlib
import json
import math
import re
import shutil
import stat
import statistics
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

DEFAULT_STYLE_PACK_ID = "blueprint_puppet"

REQUIRED_CSS_VARS: tuple[str, ...] = (
    "--sc-bg",
    "--sc-bg-end",
    "--sc-surface",
    "--sc-elevated",
    "--sc-primary",
    "--sc-accent",
    "--sc-text-color",
    "--sc-text-muted",
    "--sc-active-word",
    "--sc-active-ink",
    "--sc-border",
    "--sc-radius-md",
    "--sc-font-headline",
    "--sc-font-caption",
    "--sc-motion-ease",
    "--sc-grain-opacity",
    "--sc-vignette",
)

ALLOWED_FONT_FAMILIES: frozenset[str] = frozenset(
    {
        "vazirmatn",
        "lalezar",
        "jetbrains mono",
        "ibm plex mono",
        "ibm plex sans arabic",
        "handjet",
        "montserrat",
        "inter",
        "playfair display",
        "noto sans arabic",
        "noto naskh arabic",
        "shabnam",
        "sahel",
        "estedad",
        "samim",
        "gulzar",
        "amiri",
        "marhey",
        "baloo bhaijaan 2",
        "rubik",
        "mikhak",
        "changa",
        "system-ui",
        "sans-serif",
        "serif",
        "monospace",
    }
)

_SAFE_THEME_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SAFE_FAMILY_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SAFE_TRANSITION_RE = re.compile(r"^[a-z][a-z0-9_-]{0,47}$")
_SAFE_SCENE_TYPE_RE = re.compile(r"^[a-z][a-z0-9_]{1,47}$")
_SAFE_OVERLAY_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SCDET_TIME_RE = re.compile(r"lavfi\.scd\.time:\s*([0-9]+(?:\.[0-9]+)?)")
_FFMPEG_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_FFMPEG_TIME_RE = re.compile(r"time=(\d+):(\d+):(\d+(?:\.\d+)?)")
_FORBIDDEN_CSS_RE = re.compile(
    r"[<>;{}\r\n\x00]|url\s*\(|expression\s*\(|javascript\s*:|@import|/\*|\*/",
    re.IGNORECASE,
)
_HEX_COLOR_RE = re.compile(r"^#(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")
_RGBA_COLOR_RE = re.compile(
    r"^rgba?\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})"
    r"(?:\s*,\s*(0(?:\.\d+)?|1(?:\.0+)?|\.\d+))?\s*\)$"
)
_GRADIENT_WRAPPER_RE = re.compile(
    r"^(linear-gradient|radial-gradient)\(([^()]+)\)$",
    re.IGNORECASE,
)
_GRADIENT_ANGLE_RE = re.compile(
    r"^(?:-?\d+(?:\.\d+)?(?:deg|rad|turn)|to\s+(?:top|bottom|left|right)"
    r"(?:\s+(?:top|bottom|left|right))?|circle(?:\s+at\s+(?:center|top|bottom|left|right))?)$",
    re.IGNORECASE,
)
_GRADIENT_STOP_PCT_RE = re.compile(r"^\d{1,3}(?:\.\d+)?%$")
_CUBIC_BEZIER_RE = re.compile(
    r"^cubic-bezier\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*"
    r"(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)$"
)
_STD_EASINGS: frozenset[str] = frozenset(
    {"linear", "ease", "ease-in", "ease-out", "ease-in-out"}
)
_ALIAS_RE = re.compile(r"^\{([A-Za-z0-9_.-]+)\}$")

_V1_FAMILY_DEFAULTS: dict[str, str] = {
    "blueprint_puppet": "blueprint_technical",
    "cutaway": "editorial_collage",
    "retro_desk": "analog_documentary",
}

_PACING_MAX_ANALYSIS_S: float = 180.0

_BUILTIN_FALLBACK_RAW: dict[str, Any] = {
    "schema_version": "2.0",
    "id": "blueprint_puppet",
    "name": "Blueprint Puppet Studio",
    "description": (
        "Clean technical blueprint grid with cyan callouts and 2D lip-synced narrator puppet rig"
    ),
    "family": "blueprint_technical",
    "primitives": {
        "color": {
            "blueprint_950": {
                "$value": {
                    "colorSpace": "srgb",
                    "components": [0.011765, 0.090196, 0.196078],
                    "hex": "#031732",
                },
                "$type": "color",
            },
            "blueprint_900": {
                "$value": {
                    "colorSpace": "srgb",
                    "components": [0.043137, 0.121569, 0.227451],
                    "hex": "#0B1F3A",
                },
                "$type": "color",
            },
            "blueprint_800": {
                "$value": {
                    "colorSpace": "srgb",
                    "components": [0.070588, 0.172549, 0.313725],
                    "hex": "#122C50",
                },
                "$type": "color",
            },
            "blueprint_700": {
                "$value": {
                    "colorSpace": "srgb",
                    "components": [0.12549, 0.227451, 0.368627],
                    "hex": "#203A5E",
                },
                "$type": "color",
            },
            "blueprint_600": {
                "$value": {
                    "colorSpace": "srgb",
                    "components": [0.172549, 0.27451, 0.415686],
                    "hex": "#2C466A",
                },
                "$type": "color",
            },
            "cyan_400": {
                "$value": {
                    "colorSpace": "srgb",
                    "components": [0.219608, 0.741176, 0.972549],
                    "hex": "#38BDF8",
                },
                "$type": "color",
            },
            "orange_500": {
                "$value": {
                    "colorSpace": "srgb",
                    "components": [0.976471, 0.45098, 0.086275],
                    "hex": "#F97316",
                },
                "$type": "color",
            },
            "slate_50": {
                "$value": {
                    "colorSpace": "srgb",
                    "components": [0.972549, 0.980392, 0.988235],
                    "hex": "#F8FAFC",
                },
                "$type": "color",
            },
            "slate_400": {
                "$value": {
                    "colorSpace": "srgb",
                    "components": [0.580392, 0.639216, 0.721569],
                    "hex": "#94A3B8",
                },
                "$type": "color",
            },
            "ink_950": {
                "$value": {
                    "colorSpace": "srgb",
                    "components": [0.035294, 0.05098, 0.086275],
                    "hex": "#090D16",
                },
                "$type": "color",
            },
        }
    },
    "semantic": {
        "bg": {"$value": "{primitives.color.blueprint_900}", "$type": "color"},
        "bg_end": {"$value": "{primitives.color.blueprint_950}", "$type": "color"},
        "surface": {"$value": "{primitives.color.blueprint_800}", "$type": "color"},
        "elevated": {"$value": "{primitives.color.blueprint_700}", "$type": "color"},
        "primary": {"$value": "{primitives.color.cyan_400}", "$type": "color"},
        "accent": {"$value": "{primitives.color.orange_500}", "$type": "color"},
        "text_primary": {"$value": "{primitives.color.slate_50}", "$type": "color"},
        "text_muted": {"$value": "{primitives.color.slate_400}", "$type": "color"},
        "active_word": {"$value": "{primitives.color.cyan_400}", "$type": "color"},
        "active_ink": {"$value": "{primitives.color.ink_950}", "$type": "color"},
        "border": {"$value": "{primitives.color.blueprint_600}", "$type": "color"},
        "radius_md": {"$value": {"value": 14, "unit": "px"}, "$type": "dimension"},
    },
    "canvas_effects": {
        "grain_opacity": 0.08,
        "vignette": 0.2,
    },
    "motion": {
        "default_transition": "blueprint_wipe",
        "easing": "cubic-bezier(0.16, 1, 0.3, 1)",
        "spring_stiffness": 220,
        "spring_damping": 24,
        "duration_ms": 360,
        "camera_presets": ["static", "zoom_callout", "pan_schematic", "puppet_closeup"],
    },
    "captions": {
        "font_headline": "Lalezar, Vazirmatn, sans-serif",
        "font_caption": "Vazirmatn, sans-serif",
        "style": "pill_highlight",
    },
    "render_profile": {
        "default_visual_mode": "vector_motion",
        "default_scene_type": "blueprint_puppet",
        "prop_scene_routes": {},
        "caption_mode": "dom_rtl",
        "parity_check": False,
        "character_continuity": False,
        "default_overlay_ids": ["system_rtl_captions"],
    },
}


class RenderProfileSpec(BaseModel):
    """Declarative rendering contract unifying all visual styles without hardcoded branches."""

    default_visual_mode: Literal[
        "hero_art",
        "real_photo",
        "vector_motion",
        "user_upload",
        "video_plate",
    ] = "vector_motion"
    default_scene_type: str = Field(default="kinetic_typo", min_length=2, max_length=48)
    prop_scene_routes: dict[str, list[str]] = Field(default_factory=dict)
    caption_mode: Literal["dom_rtl", "ass_rtl", "none"] = "dom_rtl"
    parity_check: bool = False
    character_continuity: bool = False
    default_overlay_ids: list[str] = Field(
        default_factory=lambda: ["system_rtl_captions"]
    )

    @field_validator("default_scene_type")
    @classmethod
    def _validate_default_scene(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not _SAFE_SCENE_TYPE_RE.match(cleaned):
            raise ValueError(f"Invalid render_profile.default_scene_type: {value!r}")
        return cleaned

    @field_validator("prop_scene_routes", mode="before")
    @classmethod
    def _normalize_prop_scene_routes(cls, value: Any) -> dict[str, list[str]]:
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise ValueError("render_profile.prop_scene_routes must be a mapping")
        normalized: dict[str, list[str]] = {}
        for raw_key, raw_val in value.items():
            key_s = str(raw_key).strip()
            if not key_s:
                continue
            if isinstance(raw_val, str):
                target_scene = raw_val.strip().lower()
                if not _SAFE_SCENE_TYPE_RE.match(target_scene):
                    raise ValueError(
                        f"Invalid target scene_type {raw_val!r} in prop_scene_routes"
                    )
                bucket = normalized.setdefault(target_scene, [])
                if key_s not in bucket:
                    bucket.append(key_s)
            elif isinstance(raw_val, (list, tuple)):
                target_scene = key_s.lower()
                if not _SAFE_SCENE_TYPE_RE.match(target_scene):
                    raise ValueError(
                        f"Invalid target scene_type {key_s!r} in prop_scene_routes"
                    )
                bucket = normalized.setdefault(target_scene, [])
                for item in raw_val:
                    prop_k = str(item).strip()
                    if prop_k and prop_k not in bucket:
                        bucket.append(prop_k)
            else:
                raise ValueError(
                    f"Invalid prop_scene_routes value for {raw_key!r}: expected list[str] or str"
                )
        return normalized

    @field_validator("default_overlay_ids")
    @classmethod
    def _validate_overlay_ids(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            oid = str(item).strip()
            if not oid or not _SAFE_OVERLAY_ID_RE.match(oid):
                raise ValueError(f"Invalid render_profile overlay id: {item!r}")
            if oid not in seen:
                seen.add(oid)
                cleaned.append(oid)
        return cleaned

    def resolve_scene_for_props(
        self,
        scene_props: Mapping[str, Any] | None,
        *,
        fallback: str | None = None,
    ) -> str:
        """Select a declarative scene_type when beat scene_props match prop_scene_routes."""
        if isinstance(scene_props, Mapping) and scene_props:
            for target_scene, prop_keys in self.prop_scene_routes.items():
                if any(prop_key in scene_props for prop_key in prop_keys):
                    return target_scene
        return fallback or self.default_scene_type

    def should_check_parity(
        self,
        *,
        visual_mode: str,
        explicit_override: bool | None = None,
    ) -> bool:
        """Return whether R24 display/TTS word parity should run for this beat."""
        if explicit_override is not None:
            return bool(explicit_override)
        return self.parity_check or visual_mode == "video_plate"

    def should_check_character_continuity(
        self,
        *,
        has_speaker_props: bool,
        explicit_override: bool | None = None,
    ) -> bool:
        """Return whether R19 character speaker continuity should run for this beat."""
        if explicit_override is not None:
            return bool(explicit_override)
        return self.character_continuity or has_speaker_props

    def merged_with(
        self,
        override: RenderProfileSpec | Mapping[str, Any] | None,
    ) -> RenderProfileSpec:
        """Return a new RenderProfileSpec merging non-empty/explicit override fields."""
        if override is None:
            return self
        base = self.model_dump()
        if isinstance(override, RenderProfileSpec):
            override_dict = override.model_dump(exclude_unset=True)
        elif isinstance(override, Mapping):
            override_dict = dict(override)
        else:
            return self
        if "prop_scene_routes" in override_dict and override_dict["prop_scene_routes"] is not None:
            parsed_routes = RenderProfileSpec._normalize_prop_scene_routes(
                override_dict["prop_scene_routes"]
            )
            merged_routes: dict[str, list[str]] = {k: list(v) for k, v in parsed_routes.items()}
            for scene_k, prop_list in self.prop_scene_routes.items():
                if scene_k not in merged_routes:
                    merged_routes[scene_k] = list(prop_list)
            override_dict = {k: v for k, v in override_dict.items() if k != "prop_scene_routes"}
        else:
            merged_routes = {k: list(v) for k, v in self.prop_scene_routes.items()}
        base.update(override_dict)
        base["prop_scene_routes"] = merged_routes
        return RenderProfileSpec.model_validate(base)


class ThemePackV2(BaseModel):
    """W3C DTCG 2025.10 ThemePackV2 model with primitives, semantic tokens, and render_profile."""

    schema_version: Literal["2.0"] = "2.0"
    id: str = Field(min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=120)
    description: str = ""
    family: str = "custom_v2"
    primitives: dict[str, Any] = Field(default_factory=dict)
    semantic: dict[str, Any] = Field(default_factory=dict)
    canvas_effects: dict[str, Any] = Field(default_factory=dict)
    motion: dict[str, Any] = Field(default_factory=dict)
    captions: dict[str, Any] = Field(default_factory=dict)
    render_profile: RenderProfileSpec = Field(default_factory=RenderProfileSpec)
    default_beat_duration_ms: int = Field(default=2500, ge=400, le=30000)
    palette: dict[str, str] = Field(default_factory=dict)
    css_vars: dict[str, str] = Field(default_factory=dict)
    source_schema_version: Literal["1.0", "2.0"] = "2.0"

    def to_dtcg_dict(self) -> dict[str, Any]:
        """Serialize as a clean W3C DTCG 2025.10 JSON document loadable by validate_theme_pack."""
        return {
            "schema_version": "2.0",
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "family": self.family,
            "primitives": _serialize_dtcg_token_tree(self.primitives, "primitives"),
            "semantic": _serialize_dtcg_token_tree(self.semantic, "semantic"),
            "canvas_effects": self.canvas_effects,
            "motion": self.motion,
            "captions": self.captions,
            "render_profile": self.render_profile.model_dump(),
            "default_beat_duration_ms": self.default_beat_duration_ms,
        }


def _resolve_style_packs_dir(config_dir: Path | None) -> Path:
    if config_dir is None:
        return Path(__file__).resolve().parents[2] / "config" / "style_packs"
    base = Path(config_dir)
    if (base / "style_packs").is_dir():
        return base / "style_packs"
    if base.name == "style_packs":
        return base
    return base / "style_packs"


def _reject_css_injection(value: str, field_name: str) -> str:
    if _FORBIDDEN_CSS_RE.search(value):
        raise ValueError(f"Unsafe CSS token rejected for '{field_name}': {value!r}")
    return value


def _normalize_hex(value: str, field_name: str) -> str:
    cleaned = _reject_css_injection(value.strip(), field_name)
    if not _HEX_COLOR_RE.match(cleaned):
        raise ValueError(f"Invalid hex color for '{field_name}': {value!r}")
    if len(cleaned) == 4:
        r, g, b = cleaned[1], cleaned[2], cleaned[3]
        return f"#{r}{r}{g}{g}{b}{b}".upper()
    return cleaned.upper()


def _validate_css_color_or_gradient(value: str, field_name: str) -> str:
    cleaned = _reject_css_injection(value.strip(), field_name)
    if _HEX_COLOR_RE.match(cleaned):
        return _normalize_hex(cleaned, field_name)

    rgba_match = _RGBA_COLOR_RE.match(cleaned)
    if rgba_match is not None:
        channels = [int(rgba_match.group(i)) for i in (1, 2, 3)]
        if any(ch < 0 or ch > 255 for ch in channels):
            raise ValueError(f"RGB channel out of range for '{field_name}': {value!r}")
        alpha_raw = rgba_match.group(4)
        if alpha_raw is None:
            return f"rgb({channels[0]}, {channels[1]}, {channels[2]})"
        alpha = float(alpha_raw)
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"Alpha out of range for '{field_name}': {value!r}")
        return f"rgba({channels[0]}, {channels[1]}, {channels[2]}, {alpha:g})"

    grad_match = _GRADIENT_WRAPPER_RE.match(cleaned)
    if grad_match is not None:
        fn_name = grad_match.group(1).lower()
        parts = [part.strip() for part in grad_match.group(2).split(",")]
        if len(parts) < 2:
            raise ValueError(f"Invalid gradient stops for '{field_name}': {value!r}")
        validated_parts: list[str] = []
        for idx, part in enumerate(parts):
            if idx == 0 and _GRADIENT_ANGLE_RE.match(part):
                validated_parts.append(part)
                continue
            stop_tokens = part.split()
            if not (1 <= len(stop_tokens) <= 2):
                raise ValueError(f"Invalid gradient stop for '{field_name}': {part!r}")
            color_tok = _normalize_hex(stop_tokens[0], f"{field_name}.stop")
            if len(stop_tokens) == 2:
                if not _GRADIENT_STOP_PCT_RE.match(stop_tokens[1]):
                    raise ValueError(f"Invalid gradient stop percent for '{field_name}': {part!r}")
                validated_parts.append(f"{color_tok} {stop_tokens[1]}")
            else:
                validated_parts.append(color_tok)
        return f"{fn_name}({', '.join(validated_parts)})"

    raise ValueError(f"Unsupported CSS color/gradient for '{field_name}': {value!r}")


def _validate_font_stack(value: str, field_name: str) -> str:
    cleaned = _reject_css_injection(value.strip(), field_name)
    if not cleaned:
        raise ValueError(f"Font stack cannot be empty for '{field_name}'")
    families: list[str] = []
    for raw_part in cleaned.split(","):
        part = raw_part.strip()
        if (part.startswith('"') and part.endswith('"')) or (
            part.startswith("'") and part.endswith("'")
        ):
            unquoted = part[1:-1].strip()
        else:
            unquoted = part
        if not unquoted or unquoted.lower() not in ALLOWED_FONT_FAMILIES:
            raise ValueError(
                f"Disallowed font family {unquoted!r} in '{field_name}'; "
                f"allowed: {sorted(ALLOWED_FONT_FAMILIES)}"
            )
        if " " in unquoted:
            families.append(f"'{unquoted}'")
        else:
            families.append(unquoted)
    return ", ".join(families)


def _validate_easing(value: str, field_name: str) -> str:
    cleaned = _reject_css_injection(value.strip(), field_name)
    if cleaned.lower() in _STD_EASINGS:
        return cleaned.lower()
    match = _CUBIC_BEZIER_RE.match(cleaned)
    if match is None:
        raise ValueError(f"Invalid CSS easing for '{field_name}': {value!r}")
    coords = [float(match.group(i)) for i in (1, 2, 3, 4)]
    if any(not math.isfinite(c) for c in coords):
        raise ValueError(f"Non-finite cubic-bezier value for '{field_name}': {value!r}")
    if not (0.0 <= coords[0] <= 1.0 and 0.0 <= coords[2] <= 1.0):
        raise ValueError(f"cubic-bezier x1/x2 must be in [0, 1] for '{field_name}': {value!r}")
    if not (-2.0 <= coords[1] <= 3.0 and -2.0 <= coords[3] <= 3.0):
        raise ValueError(f"cubic-bezier y1/y2 out of safe bounds for '{field_name}': {value!r}")
    return f"cubic-bezier({coords[0]:g}, {coords[1]:g}, {coords[2]:g}, {coords[3]:g})"


def _validate_unit_float(value: Any, field_name: str, *, lo: float = 0.0, hi: float = 1.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Expected numeric value for '{field_name}', got {value!r}")
    if isinstance(value, int) and not (lo <= value <= hi):
        raise ValueError(f"Value for '{field_name}' must be in [{lo}, {hi}], got {value!r}")
    num = float(value)
    if not math.isfinite(num) or num < lo or num > hi:
        raise ValueError(f"Value for '{field_name}' must be in [{lo}, {hi}], got {value!r}")
    return round(num, 4)


def _validate_radius_px(value: Any, field_name: str) -> int:
    if isinstance(value, Mapping):
        if "value" not in value or "unit" not in value:
            raise ValueError(
                f"DTCG dimension object for '{field_name}' must contain 'value' and 'unit', "
                f"got {dict(value)!r}"
            )
        raw_unit = value["unit"]
        if not isinstance(raw_unit, str):
            raise ValueError(
                f"Invalid DTCG dimension unit for '{field_name}': expected 'px', got {raw_unit!r}"
            )
        cleaned_unit = _reject_css_injection(raw_unit.strip(), f"{field_name}.unit")
        if cleaned_unit != "px":
            raise ValueError(
                f"Unsupported DTCG dimension unit for '{field_name}': expected 'px', "
                f"got {raw_unit!r}"
            )
        raw_num = value["value"]
        if isinstance(raw_num, bool) or not isinstance(raw_num, (int, float)):
            raise ValueError(
                f"Invalid DTCG dimension numeric value for '{field_name}': {raw_num!r}"
            )
        if isinstance(raw_num, int):
            num = raw_num
        else:
            num_f = float(raw_num)
            if not math.isfinite(num_f) or not num_f.is_integer():
                raise ValueError(
                    f"DTCG dimension value for '{field_name}' must be an integer, got {raw_num!r}"
                )
            num = int(num_f)
    elif isinstance(value, str):
        cleaned = _reject_css_injection(value.strip(), field_name)
        if cleaned.endswith("px"):
            cleaned = cleaned[:-2].strip()
        if not cleaned.isdigit():
            raise ValueError(f"Invalid radius px value for '{field_name}': {value!r}")
        num = int(cleaned)
    elif isinstance(value, int) and not isinstance(value, bool):
        num = value
    else:
        raise ValueError(f"Invalid radius value for '{field_name}': {value!r}")
    if not (0 <= num <= 64):
        raise ValueError(f"Radius for '{field_name}' must be in [0, 64], got {num}")
    return num


def _hex_to_dtcg_color(hex_color: str, field_name: str = "color") -> dict[str, Any]:
    """Convert a hex color string into a W3C DTCG 2025.10 sRGB color object."""
    norm = _normalize_hex(hex_color, field_name)
    r = int(norm[1:3], 16)
    g = int(norm[3:5], 16)
    b = int(norm[5:7], 16)
    color_obj: dict[str, Any] = {
        "colorSpace": "srgb",
        "components": [round(r / 255.0, 6), round(g / 255.0, 6), round(b / 255.0, 6)],
        "hex": f"#{r:02X}{g:02X}{b:02X}",
    }
    if len(norm) == 9:
        alpha_u8 = int(norm[7:9], 16)
        if alpha_u8 < 255:
            color_obj["alpha"] = round(alpha_u8 / 255.0, 6)
    return color_obj


def _px_to_dtcg_dimension(px_value: Any, field_name: str = "dimension") -> dict[str, Any]:
    """Convert a pixel radius value into a W3C DTCG 2025.10 dimension object."""
    num = _validate_radius_px(px_value, field_name)
    return {"value": num, "unit": "px"}


def _normalize_dtcg_color_hex(value: Any, field_name: str) -> str:
    """Normalize either a legacy hex string or a W3C DTCG 2025.10 color object to #RRGGBB[AA]."""
    if isinstance(value, str):
        return _normalize_hex(value, field_name)
    if not isinstance(value, Mapping):
        raise ValueError(f"Invalid color token for '{field_name}': {value!r}")

    raw_cs = value.get("colorSpace")
    if not isinstance(raw_cs, str) or not raw_cs.strip():
        raise ValueError(
            f"DTCG color object missing valid 'colorSpace' for '{field_name}': {dict(value)!r}"
        )
    color_space = _reject_css_injection(raw_cs.strip().lower(), f"{field_name}.colorSpace")

    raw_components = value.get("components")
    raw_hex = value.get("hex")

    comp_hex: str | None = None
    if raw_components is not None:
        if not isinstance(raw_components, (list, tuple)) or len(raw_components) != 3:
            raise ValueError(
                f"DTCG color object 'components' must be a 3-element list for '{field_name}', "
                f"got {raw_components!r}"
            )
        if color_space == "srgb":
            channels: list[int] = []
            for idx, comp in enumerate(raw_components):
                if isinstance(comp, bool) or not isinstance(comp, (int, float)):
                    raise ValueError(
                        f"Invalid sRGB component[{idx}] for '{field_name}': {comp!r}"
                    )
                if isinstance(comp, int):
                    if not (0 <= comp <= 1):
                        raise ValueError(
                            f"sRGB component[{idx}] out of [0, 1] for '{field_name}': {comp!r}"
                        )
                    comp_f = float(comp)
                else:
                    comp_f = float(comp)
                    if not math.isfinite(comp_f) or not (0.0 <= comp_f <= 1.0):
                        raise ValueError(
                            f"sRGB component[{idx}] out of [0, 1] for '{field_name}': {comp!r}"
                        )
                channels.append(max(0, min(255, int(round(comp_f * 255.0)))))
            comp_hex = _rgb_to_hex(channels[0], channels[1], channels[2])

    hex_norm: str | None = None
    if raw_hex is not None:
        if not isinstance(raw_hex, str):
            raise ValueError(f"Invalid DTCG color 'hex' for '{field_name}': {raw_hex!r}")
        hex_norm = _normalize_hex(raw_hex, f"{field_name}.hex")

    if color_space == "srgb":
        base_hex = hex_norm or comp_hex
        if base_hex is None:
            raise ValueError(
                f"DTCG sRGB color object for '{field_name}' requires 'components' or 'hex'"
            )
    else:
        if hex_norm is None:
            raise ValueError(
                f"Unsupported DTCG colorSpace {raw_cs!r} without 'hex' fallback for '{field_name}'"
            )
        base_hex = hex_norm

    raw_alpha = value.get("alpha")
    if raw_alpha is not None:
        if isinstance(raw_alpha, bool) or not isinstance(raw_alpha, (int, float)):
            raise ValueError(f"Invalid DTCG color 'alpha' for '{field_name}': {raw_alpha!r}")
        if isinstance(raw_alpha, int):
            if not (0 <= raw_alpha <= 1):
                raise ValueError(
                    f"DTCG color 'alpha' out of [0, 1] for '{field_name}': {raw_alpha!r}"
                )
            alpha_f = float(raw_alpha)
        else:
            alpha_f = float(raw_alpha)
            if not math.isfinite(alpha_f) or not (0.0 <= alpha_f <= 1.0):
                raise ValueError(
                    f"DTCG color 'alpha' out of [0, 1] for '{field_name}': {raw_alpha!r}"
                )
        if alpha_f < 1.0:
            alpha_u8 = max(0, min(255, int(round(alpha_f * 255.0))))
            return f"{base_hex[:7]}{alpha_u8:02X}"
        return base_hex[:7]
    return base_hex


def _normalize_dtcg_css_color_or_gradient(value: Any, field_name: str) -> str:
    """Normalize a DTCG color object or validated CSS color/gradient string."""
    if isinstance(value, Mapping):
        return _normalize_dtcg_color_hex(value, field_name)
    if isinstance(value, str):
        return _validate_css_color_or_gradient(value, field_name)
    raise ValueError(f"Unsupported CSS color/gradient for '{field_name}': {value!r}")


def _serialize_dtcg_dimension(
    value: Any,
    field_name: str,
    *,
    is_caption_radius: bool,
) -> dict[str, Any]:
    """Serialize a DTCG dimension token, applying the 0-64px radius cap only to `radius_md`."""
    if is_caption_radius:
        return _px_to_dtcg_dimension(value, field_name)
    if isinstance(value, Mapping):
        if "value" not in value or "unit" not in value:
            raise ValueError(
                f"DTCG dimension object for '{field_name}' must contain 'value' and 'unit', "
                f"got {dict(value)!r}"
            )
        raw_unit = value["unit"]
        if not isinstance(raw_unit, str) or not raw_unit.strip():
            raise ValueError(
                f"Invalid DTCG dimension unit for '{field_name}': got {raw_unit!r}"
            )
        cleaned_unit = _reject_css_injection(raw_unit.strip(), f"{field_name}.unit")
        raw_num = value["value"]
        if isinstance(raw_num, bool) or not isinstance(raw_num, (int, float)):
            raise ValueError(
                f"Invalid DTCG dimension numeric value for '{field_name}': {raw_num!r}"
            )
        if isinstance(raw_num, float) and not math.isfinite(raw_num):
            raise ValueError(
                f"Non-finite DTCG dimension value for '{field_name}': {raw_num!r}"
            )
        out_dim = dict(value)
        out_dim["unit"] = cleaned_unit
        return out_dim
    if isinstance(value, str):
        cleaned = _reject_css_injection(value.strip(), field_name)
        if cleaned.endswith("px"):
            num_part = cleaned[:-2].strip()
            if num_part.isdigit():
                return {"value": int(num_part), "unit": "px"}
        raise ValueError(f"Invalid dimension value for '{field_name}': {value!r}")
    if isinstance(value, int) and not isinstance(value, bool):
        return {"value": value, "unit": "px"}
    if isinstance(value, float) and math.isfinite(value):
        return {"value": value, "unit": "px"}
    raise ValueError(f"Invalid dimension value for '{field_name}': {value!r}")


def _serialize_dtcg_token_tree(node: Any, path: str = "") -> Any:
    """Serialize literal color/dimension tokens to W3C DTCG 2025.10 objects, keeping aliases."""
    if not isinstance(node, Mapping):
        return node
    if "$value" in node:
        out = dict(node)
        tok_type = out.get("$type")
        val = out["$value"]
        if isinstance(val, str) and _ALIAS_RE.match(val.strip()):
            return out
        if tok_type == "color":
            if isinstance(val, Mapping):
                _normalize_dtcg_color_hex(val, path or "color")
                preserved = dict(val)
                if isinstance(preserved.get("components"), (list, tuple)):
                    preserved["components"] = list(preserved["components"])
                out["$value"] = preserved
            elif isinstance(val, str) and _HEX_COLOR_RE.match(val.strip()):
                out["$value"] = _hex_to_dtcg_color(val, path or "color")
        elif tok_type == "dimension":
            out["$value"] = _serialize_dtcg_dimension(
                val,
                path or "dimension",
                is_caption_radius=(path == "semantic.radius_md"),
            )
        return out
    return {
        k: _serialize_dtcg_token_tree(v, f"{path}.{k}" if path else str(k))
        for k, v in node.items()
    }


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    norm = _normalize_hex(hex_color, "hex")
    return (int(norm[1:3], 16), int(norm[3:5], 16), int(norm[5:7], 16))


def _rgb_to_hex(r: int, g: int, b: int) -> str:
    return f"#{max(0, min(255, r)):02X}{max(0, min(255, g)):02X}{max(0, min(255, b)):02X}"


def _shift_hex(hex_color: str, delta: int) -> str:
    r, g, b = _hex_to_rgb(hex_color)
    return _rgb_to_hex(r + delta, g + delta, b + delta)


def _relative_luminance(hex_color: str) -> float:
    r, g, b = _hex_to_rgb(hex_color)
    return 0.2126 * (r / 255.0) + 0.7152 * (g / 255.0) + 0.0722 * (b / 255.0)


def _contrasting_ink(hex_color: str) -> str:
    return "#090D16" if _relative_luminance(hex_color) > 0.52 else "#F8FAFC"


def _lookup_dtcg_path(root: dict[str, Any], dotted: str) -> Any:
    current: Any = root
    for part in dotted.split("."):
        if not isinstance(current, dict) or part not in current:
            raise ValueError(f"Unresolved DTCG token alias: {{{dotted}}}")
        current = current[part]
    return current


def _unwrap_dtcg_value(node: Any, root: dict[str, Any], depth: int = 0) -> Any:
    if depth > 8:
        raise ValueError("Cyclic or overly deep DTCG token alias reference")
    if isinstance(node, dict) and "$value" in node:
        return _unwrap_dtcg_value(node["$value"], root, depth + 1)
    if isinstance(node, str):
        alias_match = _ALIAS_RE.match(node.strip())
        if alias_match is not None:
            target = _lookup_dtcg_path(root, alias_match.group(1))
            return _unwrap_dtcg_value(target, root, depth + 1)
    return node


def _extract_token(
    section: dict[str, Any],
    key: str,
    root: dict[str, Any],
    default: Any = None,
) -> Any:
    if key not in section:
        return default
    return _unwrap_dtcg_value(section[key], root)


def _upcast_v1_pack(raw: dict[str, Any]) -> dict[str, Any]:
    theme_id = str(raw.get("id", "")).strip()
    if not _SAFE_THEME_ID_RE.match(theme_id):
        raise ValueError(f"Invalid theme pack id: {theme_id!r}")

    name = str(raw.get("name", theme_id)).strip() or theme_id
    description = str(raw.get("description", "")).strip()
    family = str(raw.get("family") or _V1_FAMILY_DEFAULTS.get(theme_id, "classic")).strip()
    if not _SAFE_FAMILY_RE.match(family):
        raise ValueError(f"Invalid theme family: {family!r}")

    raw_pal = raw.get("palette")
    if not isinstance(raw_pal, dict):
        raise ValueError("v1.0 style pack is missing 'palette' object")

    bg = _normalize_hex(str(raw_pal.get("background", "#0B1F3A")), "palette.background")
    surface = _normalize_hex(str(raw_pal.get("surface", "#122C50")), "palette.surface")
    primary = _normalize_hex(str(raw_pal.get("primary", "#38BDF8")), "palette.primary")
    accent = _normalize_hex(str(raw_pal.get("accent", "#F97316")), "palette.accent")
    text_primary = _normalize_hex(
        str(raw_pal.get("text_primary", "#F8FAFC")), "palette.text_primary"
    )
    text_muted = _normalize_hex(str(raw_pal.get("text_muted", "#94A3B8")), "palette.text_muted")

    bg_end = _normalize_hex(
        str(raw_pal.get("background_end") or _shift_hex(bg, -8)),
        "palette.background_end",
    )
    elevated = _normalize_hex(
        str(raw_pal.get("elevated") or _shift_hex(surface, 14)),
        "palette.elevated",
    )
    active_word = _normalize_hex(
        str(raw_pal.get("active_word") or primary),
        "palette.active_word",
    )
    active_ink = _normalize_hex(
        str(raw_pal.get("active_ink") or _contrasting_ink(active_word)),
        "palette.active_ink",
    )
    border_hex = _normalize_hex(
        str(raw_pal.get("border") or _shift_hex(surface, 26)),
        "palette.border",
    )

    raw_effects_obj = raw.get("canvas_effects")
    effects: dict[str, Any] = raw_effects_obj if isinstance(raw_effects_obj, dict) else {}
    grain_opacity = _validate_unit_float(
        effects.get("paper_grain_opacity", effects.get("grain_opacity", 0.08)),
        "canvas_effects.paper_grain_opacity",
    )
    vignette = _validate_unit_float(
        effects.get("vignette_strength", effects.get("vignette", 0.22)),
        "canvas_effects.vignette_strength",
    )

    raw_motion_obj = raw.get("motion")
    raw_motion: dict[str, Any] = raw_motion_obj if isinstance(raw_motion_obj, dict) else {}
    easing = _validate_easing(
        str(raw_motion.get("easing", "cubic-bezier(0.16, 1, 0.3, 1)")),
        "motion.easing",
    )
    default_transition = str(raw_motion.get("default_transition", "cut")).strip()
    if not _SAFE_TRANSITION_RE.match(default_transition):
        raise ValueError(f"Invalid default_transition: {default_transition!r}")
    camera_presets_raw = raw_motion.get("camera_presets", ["static"])
    camera_presets = (
        [str(p).strip() for p in camera_presets_raw if isinstance(p, str) and p.strip()]
        if isinstance(camera_presets_raw, list)
        else ["static"]
    )

    font_headline = _validate_font_stack(
        str(raw.get("font_headline", "Lalezar, Vazirmatn, sans-serif")),
        "font_headline",
    )
    font_caption = _validate_font_stack(
        str(raw.get("font_caption", "Vazirmatn, sans-serif")),
        "font_caption",
    )
    radius_md = _validate_radius_px(raw.get("radius_md", 14), "radius_md")

    palette = {
        "background": bg,
        "background_end": bg_end,
        "surface": surface,
        "elevated": elevated,
        "primary": primary,
        "accent": accent,
        "text_primary": text_primary,
        "text_muted": text_muted,
        "active_word": active_word,
        "active_ink": active_ink,
        "border": border_hex,
    }
    motion = {
        "default_transition": default_transition,
        "easing": easing,
        "spring_stiffness": 220,
        "spring_damping": 24,
        "duration_ms": 360,
        "camera_presets": camera_presets,
    }
    raw_legacy_captions = raw.get("captions")
    legacy_cap_map: dict[str, Any] = (
        raw_legacy_captions if isinstance(raw_legacy_captions, dict) else {}
    )
    captions: dict[str, Any] = {
        "font_headline": font_headline,
        "font_caption": font_caption,
        "text_color": text_primary,
        "active_word": active_word,
        "active_ink": active_ink,
        "radius_md_px": radius_md,
        "style": "pill_highlight",
    }
    raw_hl_rtl_legacy = legacy_cap_map.get("font_headline_rtl") or raw.get("font_headline_rtl")
    if isinstance(raw_hl_rtl_legacy, str) and raw_hl_rtl_legacy.strip():
        captions["font_headline_rtl"] = _validate_font_stack(
            raw_hl_rtl_legacy, "captions.font_headline_rtl"
        )
    if "backplate_enabled" in legacy_cap_map:
        captions["backplate_enabled"] = bool(legacy_cap_map["backplate_enabled"])
    raw_bp_col_legacy = legacy_cap_map.get("backplate_color")
    if isinstance(raw_bp_col_legacy, str) and raw_bp_col_legacy.strip():
        bp_col_str = raw_bp_col_legacy.strip()
        _reject_css_injection(bp_col_str, "captions.backplate_color")
        captions["backplate_color"] = bp_col_str
    if "backplate_border" in legacy_cap_map and not isinstance(
        legacy_cap_map["backplate_border"], bool
    ):
        with contextlib.suppress(TypeError, ValueError):
            bp_border = int(legacy_cap_map["backplate_border"])
            captions["backplate_border"] = max(0, min(32, bp_border))
    css_vars = {
        "--sc-bg": bg,
        "--sc-bg-end": bg_end,
        "--sc-surface": surface,
        "--sc-elevated": elevated,
        "--sc-primary": primary,
        "--sc-accent": accent,
        "--sc-text-color": text_primary,
        "--sc-text-muted": text_muted,
        "--sc-active-word": active_word,
        "--sc-active-ink": active_ink,
        "--sc-border": border_hex,
        "--sc-radius-md": f"{radius_md}px",
        "--sc-font-headline": font_headline,
        "--sc-font-caption": font_caption,
        "--sc-motion-ease": easing,
        "--sc-grain-opacity": f"{grain_opacity:g}",
        "--sc-vignette": f"{vignette:g}",
    }

    raw_rp = raw.get("render_profile")
    render_profile = (
        RenderProfileSpec.model_validate(raw_rp)
        if isinstance(raw_rp, Mapping)
        else RenderProfileSpec()
    )

    return {
        "id": theme_id,
        "name": name,
        "description": description,
        "schema_version": "2.0",
        "source_schema_version": "1.0",
        "family": family,
        "palette": palette,
        "motion": motion,
        "captions": captions,
        "css_vars": css_vars,
        "render_profile": render_profile.model_dump(),
    }


def _normalize_v2_dtcg_pack(raw: dict[str, Any]) -> dict[str, Any]:
    theme_id = str(raw.get("id", "")).strip()
    if not _SAFE_THEME_ID_RE.match(theme_id):
        raise ValueError(f"Invalid theme pack id: {theme_id!r}")

    name = str(raw.get("name", theme_id)).strip() or theme_id
    description = str(raw.get("description", "")).strip()
    family = str(raw.get("family", "custom_v2")).strip()
    if not _SAFE_FAMILY_RE.match(family):
        raise ValueError(f"Invalid theme family: {family!r}")

    semantic = raw.get("semantic")
    if not isinstance(semantic, dict):
        raise ValueError("ThemePackV2 is missing 'semantic' token block")
    raw_motion_obj = raw.get("motion")
    raw_motion: dict[str, Any] = raw_motion_obj if isinstance(raw_motion_obj, dict) else {}
    raw_captions_obj = raw.get("captions")
    raw_captions: dict[str, Any] = raw_captions_obj if isinstance(raw_captions_obj, dict) else {}
    raw_effects_obj = raw.get("canvas_effects")
    raw_effects: dict[str, Any] = raw_effects_obj if isinstance(raw_effects_obj, dict) else {}

    def _sem_hex(key: str, fallback: str | None = None) -> str:
        val = _extract_token(semantic, key, raw, fallback)
        if val is None:
            raise ValueError(f"ThemePackV2 missing semantic color token '{key}'")
        return _normalize_dtcg_color_hex(val, f"semantic.{key}")

    bg = _sem_hex("bg")
    bg_end = _sem_hex("bg_end", _shift_hex(bg, -6))
    surface = _sem_hex("surface")
    elevated = _sem_hex("elevated", _shift_hex(surface, 12))
    primary = _sem_hex("primary")
    accent = _sem_hex("accent")
    text_primary = _sem_hex("text_primary")
    text_muted = _sem_hex("text_muted")
    active_word = _sem_hex("active_word", primary)
    active_ink = _sem_hex("active_ink", _contrasting_ink(active_word))

    raw_border = _extract_token(semantic, "border", raw, _shift_hex(surface, 20))
    border_css = _normalize_dtcg_css_color_or_gradient(raw_border, "semantic.border")
    if _HEX_COLOR_RE.match(border_css):
        border_hex = _normalize_hex(border_css, "semantic.border")
    else:
        raw_border_hex = _extract_token(semantic, "border_hex", raw, _shift_hex(surface, 20))
        border_hex = _normalize_dtcg_color_hex(raw_border_hex, "semantic.border_hex")

    # Optional CSS override for --sc-bg (allows validated safe gradient while keeping palette hex)
    bg_css_raw = _extract_token(semantic, "bg_css", raw, bg)
    bg_css = _normalize_dtcg_css_color_or_gradient(bg_css_raw, "semantic.bg_css")

    radius_raw = _extract_token(
        semantic,
        "radius_md",
        raw,
        _extract_token(raw_captions, "radius_md", raw, 12),
    )
    radius_md = _validate_radius_px(radius_raw, "semantic.radius_md")

    font_headline_raw = _extract_token(
        raw_captions,
        "font_headline",
        raw,
        _extract_token(semantic, "font_headline", raw, "Lalezar, Vazirmatn, sans-serif"),
    )
    font_caption_raw = _extract_token(
        raw_captions,
        "font_caption",
        raw,
        _extract_token(semantic, "font_caption", raw, "Vazirmatn, sans-serif"),
    )
    font_headline = _validate_font_stack(str(font_headline_raw), "captions.font_headline")
    font_caption = _validate_font_stack(str(font_caption_raw), "captions.font_caption")

    easing_raw = _extract_token(
        raw_motion, "easing", raw, "cubic-bezier(0.22, 1, 0.36, 1)"
    )
    easing = _validate_easing(str(easing_raw), "motion.easing")

    default_transition = str(
        _extract_token(raw_motion, "default_transition", raw, "crossfade")
    ).strip()
    if not _SAFE_TRANSITION_RE.match(default_transition):
        raise ValueError(f"Invalid default_transition: {default_transition!r}")

    stiffness = int(
        _validate_unit_float(
            _extract_token(raw_motion, "spring_stiffness", raw, 240),
            "motion.spring_stiffness",
            lo=40.0,
            hi=1000.0,
        )
    )
    damping = int(
        _validate_unit_float(
            _extract_token(raw_motion, "spring_damping", raw, 26),
            "motion.spring_damping",
            lo=5.0,
            hi=120.0,
        )
    )
    duration_ms = int(
        _validate_unit_float(
            _extract_token(raw_motion, "duration_ms", raw, 380),
            "motion.duration_ms",
            lo=80.0,
            hi=2000.0,
        )
    )
    cam_raw = _extract_token(raw_motion, "camera_presets", raw, ["static"])
    camera_presets = (
        [str(p).strip() for p in cam_raw if isinstance(p, str) and p.strip()]
        if isinstance(cam_raw, list)
        else ["static"]
    )

    grain_opacity = _validate_unit_float(
        _extract_token(
            raw_effects,
            "grain_opacity",
            raw,
            _extract_token(semantic, "grain_opacity", raw, 0.08),
        ),
        "canvas_effects.grain_opacity",
    )
    vignette = _validate_unit_float(
        _extract_token(
            raw_effects,
            "vignette",
            raw,
            _extract_token(semantic, "vignette", raw, 0.25),
        ),
        "canvas_effects.vignette",
    )

    caption_style = str(
        _extract_token(raw_captions, "style", raw, "pill_highlight")
    ).strip()
    _reject_css_injection(caption_style, "captions.style")

    palette = {
        "background": bg,
        "background_end": bg_end,
        "surface": surface,
        "elevated": elevated,
        "primary": primary,
        "accent": accent,
        "text_primary": text_primary,
        "text_muted": text_muted,
        "active_word": active_word,
        "active_ink": active_ink,
        "border": border_hex,
    }
    motion = {
        "default_transition": default_transition,
        "easing": easing,
        "spring_stiffness": stiffness,
        "spring_damping": damping,
        "duration_ms": duration_ms,
        "camera_presets": camera_presets,
    }
    captions: dict[str, Any] = {
        "font_headline": font_headline,
        "font_caption": font_caption,
        "text_color": text_primary,
        "active_word": active_word,
        "active_ink": active_ink,
        "radius_md_px": radius_md,
        "style": caption_style,
    }
    raw_hl_rtl = _extract_token(raw_captions, "font_headline_rtl", raw, None)
    if isinstance(raw_hl_rtl, str) and raw_hl_rtl.strip():
        captions["font_headline_rtl"] = _validate_font_stack(
            raw_hl_rtl, "captions.font_headline_rtl"
        )
    raw_bp_enabled = _extract_token(raw_captions, "backplate_enabled", raw, None)
    if isinstance(raw_bp_enabled, bool):
        captions["backplate_enabled"] = raw_bp_enabled
    raw_bp_color = _extract_token(raw_captions, "backplate_color", raw, None)
    if isinstance(raw_bp_color, str) and raw_bp_color.strip():
        bp_color_str = raw_bp_color.strip()
        _reject_css_injection(bp_color_str, "captions.backplate_color")
        captions["backplate_color"] = bp_color_str
    raw_bp_border = _extract_token(raw_captions, "backplate_border", raw, None)
    if raw_bp_border is not None and not isinstance(raw_bp_border, bool):
        with contextlib.suppress(TypeError, ValueError):
            captions["backplate_border"] = max(0, min(32, int(raw_bp_border)))
    css_vars = {
        "--sc-bg": bg_css,
        "--sc-bg-end": bg_end,
        "--sc-surface": surface,
        "--sc-elevated": elevated,
        "--sc-primary": primary,
        "--sc-accent": accent,
        "--sc-text-color": text_primary,
        "--sc-text-muted": text_muted,
        "--sc-active-word": active_word,
        "--sc-active-ink": active_ink,
        "--sc-border": border_css,
        "--sc-radius-md": f"{radius_md}px",
        "--sc-font-headline": font_headline,
        "--sc-font-caption": font_caption,
        "--sc-motion-ease": easing,
        "--sc-grain-opacity": f"{grain_opacity:g}",
        "--sc-vignette": f"{vignette:g}",
    }

    raw_rp = raw.get("render_profile")
    render_profile = (
        RenderProfileSpec.model_validate(raw_rp)
        if isinstance(raw_rp, Mapping)
        else RenderProfileSpec()
    )

    normalized_pack: dict[str, Any] = {
        "id": theme_id,
        "name": name,
        "description": description,
        "schema_version": "2.0",
        "source_schema_version": "2.0",
        "family": family,
        "palette": palette,
        "motion": motion,
        "captions": captions,
        "css_vars": css_vars,
        "render_profile": render_profile.model_dump(),
    }
    raw_beat_dur = _extract_token(raw, "default_beat_duration_ms", raw, None)
    if raw_beat_dur is not None:
        if isinstance(raw_beat_dur, bool) or not isinstance(raw_beat_dur, (int, float)):
            raise ValueError(
                "Invalid default_beat_duration_ms: expected integer in [400, 30000], "
                f"got {raw_beat_dur!r}"
            )
        if isinstance(raw_beat_dur, int):
            if not (400 <= raw_beat_dur <= 30000):
                raise ValueError(
                    "Value for 'default_beat_duration_ms' must be in [400.0, 30000.0], "
                    f"got {raw_beat_dur!r}"
                )
            normalized_pack["default_beat_duration_ms"] = raw_beat_dur
        else:
            beat_dur_num = float(raw_beat_dur)
            if not math.isfinite(beat_dur_num) or not (400.0 <= beat_dur_num <= 30000.0):
                raise ValueError(
                    "Value for 'default_beat_duration_ms' must be in [400.0, 30000.0], "
                    f"got {raw_beat_dur!r}"
                )
            if not beat_dur_num.is_integer():
                raise ValueError(
                    "Invalid default_beat_duration_ms: expected integer in [400, 30000], "
                    f"got {raw_beat_dur!r}"
                )
            normalized_pack["default_beat_duration_ms"] = int(beat_dur_num)
    return normalized_pack


def validate_theme_pack(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and normalize either a v1.0 style pack or a W3C DTCG v2.0 theme pack."""
    if not isinstance(raw, dict):
        raise ValueError("Theme pack JSON must be an object")
    schema_version = str(raw.get("schema_version", "1.0")).strip()
    if schema_version == "2.0":
        return _normalize_v2_dtcg_pack(raw)
    if schema_version == "1.0":
        return _upcast_v1_pack(raw)
    raise ValueError(f"Unsupported theme pack schema_version: {schema_version!r}")


def load_theme_pack(
    style_pack_id: str,
    config_dir: Path | None = None,
    *,
    fallback_default: bool = False,
) -> dict[str, Any]:
    """Load, validate, and normalize a theme pack by ID with strict path-traversal guards."""
    if not isinstance(style_pack_id, str) or not _SAFE_THEME_ID_RE.match(style_pack_id):
        raise ValueError(f"Invalid style_pack_id: {style_pack_id!r}")

    style_dir = _resolve_style_packs_dir(config_dir)
    resolved_dir = style_dir.resolve()
    candidate = (style_dir / f"{style_pack_id}.json").resolve()
    if not candidate.is_relative_to(resolved_dir):
        raise ValueError(f"Path traversal rejected for style_pack_id: {style_pack_id!r}")

    if not candidate.is_file():
        if fallback_default:
            if style_pack_id != DEFAULT_STYLE_PACK_ID:
                default_file = (style_dir / f"{DEFAULT_STYLE_PACK_ID}.json").resolve()
                if default_file.is_relative_to(resolved_dir) and default_file.is_file():
                    raw_default = json.loads(default_file.read_text(encoding="utf-8"))
                    return validate_theme_pack(raw_default)
            return validate_theme_pack(_BUILTIN_FALLBACK_RAW)
        raise FileNotFoundError(f"Style pack not found: {style_pack_id}")

    raw = json.loads(candidate.read_text(encoding="utf-8"))
    return validate_theme_pack(raw)


def resolve_theme_tokens(
    style_pack_id: str,
    config_dir: Path | None = None,
) -> dict[str, Any]:
    """Resolve normalized theme tokens safely, falling back to blueprint_puppet on unknown IDs."""
    if not isinstance(style_pack_id, str) or not _SAFE_THEME_ID_RE.match(style_pack_id):
        return load_theme_pack(
            DEFAULT_STYLE_PACK_ID,
            config_dir=config_dir,
            fallback_default=True,
        )
    return load_theme_pack(
        style_pack_id,
        config_dir=config_dir,
        fallback_default=True,
    )


def list_theme_packs(config_dir: Path | None = None) -> list[dict[str, Any]]:
    """Return all validated theme packs (v1.0 upcasted + v2.0 DTCG) sorted by ID."""
    style_dir = _resolve_style_packs_dir(config_dir)
    if not style_dir.is_dir():
        return []
    resolved_dir = style_dir.resolve()
    packs: list[dict[str, Any]] = []
    for path in sorted(style_dir.glob("*.json")):
        resolved = path.resolve()
        if not resolved.is_relative_to(resolved_dir) or not resolved.is_file():
            continue
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        packs.append(validate_theme_pack(raw))
    packs.sort(key=lambda item: str(item["id"]))
    return packs


# ---------------------------------------------------------------------------
# Zero-ML Automated Style Distillation (Pure-Stdlib CIELAB + FFmpeg scdet)
# ---------------------------------------------------------------------------

_LAB_EPSILON = 216.0 / 24389.0
_LAB_KAPPA = 24389.0 / 27.0
_D65_XN = 0.95047
_D65_YN = 1.00000
_D65_ZN = 1.08883


def _srgb_channel_to_linear(c_u8: int) -> float:
    c = max(0.0, min(1.0, c_u8 / 255.0))
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _linear_to_srgb_u8(val: float) -> int:
    clamped = max(0.0, min(1.0, val))
    srgb = (
        12.92 * clamped
        if clamped <= 0.0031308
        else 1.055 * (clamped ** (1.0 / 2.4)) - 0.055
    )
    return max(0, min(255, int(round(srgb * 255.0))))


def _rgb_to_lab(r: int, g: int, b: int) -> tuple[float, float, float]:
    """Convert 8-bit sRGB tuple to CIE L*a*b* (D65 illuminant) in pure Python."""
    rl = _srgb_channel_to_linear(r)
    gl = _srgb_channel_to_linear(g)
    bl = _srgb_channel_to_linear(b)

    x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / _D65_XN
    y = (0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl) / _D65_YN
    z = (0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl) / _D65_ZN

    def _f(t: float) -> float:
        return t ** (1.0 / 3.0) if t > _LAB_EPSILON else (_LAB_KAPPA * t + 16.0) / 116.0

    fx, fy, fz = _f(x), _f(y), _f(z)
    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return (l_star, a_star, b_star)


def _lab_to_rgb(l_star: float, a_star: float, b_star: float) -> tuple[int, int, int]:
    """Convert CIE L*a*b* (D65) back to 8-bit sRGB tuple in pure Python."""
    fy = (l_star + 16.0) / 116.0
    fx = a_star / 500.0 + fy
    fz = fy - b_star / 200.0

    def _finv(t: float) -> float:
        t3 = t * t * t
        return t3 if t3 > _LAB_EPSILON else (116.0 * t - 16.0) / _LAB_KAPPA

    x = _finv(fx) * _D65_XN
    y = _finv(fy) * _D65_YN
    z = _finv(fz) * _D65_ZN

    rl = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z
    gl = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z
    bl = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z
    return (_linear_to_srgb_u8(rl), _linear_to_srgb_u8(gl), _linear_to_srgb_u8(bl))


def _lab_to_hex(lab: tuple[float, float, float]) -> str:
    r, g, b = _lab_to_rgb(lab[0], lab[1], lab[2])
    return _rgb_to_hex(r, g, b)


def _lab_distance(p1: tuple[float, float, float], p2: tuple[float, float, float]) -> float:
    return math.sqrt(
        (p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2 + (p1[2] - p2[2]) ** 2
    )


def _wcag_contrast_ratio(hex_a: str, hex_b: str) -> float:
    def _lin_lum(hex_c: str) -> float:
        r, g, b = _hex_to_rgb(hex_c)
        return (
            0.2126 * _srgb_channel_to_linear(r)
            + 0.7152 * _srgb_channel_to_linear(g)
            + 0.0722 * _srgb_channel_to_linear(b)
        )

    l1, l2 = _lin_lum(hex_a), _lin_lum(hex_b)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def _robust_lab_median_mad(
    points: list[tuple[float, float, float]],
) -> tuple[tuple[float, float, float], float]:
    """Compute outlier-trimmed CIELAB median center and scalar MAD radius."""
    if not points:
        return (12.0, 0.0, 0.0), 0.0
    med_l = statistics.median(p[0] for p in points)
    med_a = statistics.median(p[1] for p in points)
    med_b = statistics.median(p[2] for p in points)
    center = (med_l, med_a, med_b)
    dists = [_lab_distance(p, center) for p in points]
    mad = 1.4826 * statistics.median(dists)
    if mad > 1e-6:
        cutoff = 2.5 * mad
        inliers = [p for p, d in zip(points, dists, strict=True) if d <= cutoff]
        if inliers:
            center = (
                statistics.median(p[0] for p in inliers),
                statistics.median(p[1] for p in inliers),
                statistics.median(p[2] for p in inliers),
            )
    return center, mad


def _parse_hms_seconds(h_s: str, m_s: str, s_s: str) -> float:
    return int(h_s) * 3600.0 + int(m_s) * 60.0 + float(s_s)


@dataclass(frozen=True)
class ScdetProbeResult:
    """Adaptive FFmpeg scdet cut-detection result for shot pacing & reel deconstruction."""

    cut_times_s: tuple[float, ...]
    total_duration_s: float | None
    threshold_used: float
    fallback_triggered: bool
    median_shot_ms: int
    attempts: int


def _format_scdet_threshold(threshold: float) -> str:
    if isinstance(threshold, bool):
        raise ValueError(f"Invalid scdet threshold (bool not allowed): {threshold!r}")
    value = float(threshold)
    if not math.isfinite(value) or value <= 0.0 or value > 100.0:
        raise ValueError(f"scdet threshold must be finite and in (0, 100]: {threshold!r}")
    if value.is_integer():
        return str(int(value))
    return f"{value:g}"


def _run_scdet_once(
    resolved_video: Path,
    ffmpeg_bin: str,
    threshold: float,
) -> tuple[list[float], float | None]:
    """Run a single FFmpeg scdet pass and parse cut timestamps plus total duration."""
    from persiancraft.providers.render.ffmpeg_spec import (
        HARDENED_FFMPEG_GLOBAL_ARGS,
        hardened_video_input_args,
    )

    thresh_str = _format_scdet_threshold(threshold)
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "info",
        *HARDENED_FFMPEG_GLOBAL_ARGS,
        *hardened_video_input_args(resolved_video),
        "-t",
        str(int(_PACING_MAX_ANALYSIS_S)),
        "-i",
        str(resolved_video),
        "-an",
        "-vf",
        f"scale=320:-2,scdet=t={thresh_str}:s=1",
        "-f",
        "null",
        "-",
    ]
    res = subprocess.run(  # noqa: S603
        cmd,
        capture_output=True,
        text=False,
        check=False,
        timeout=120,
    )
    raw_stderr = res.stderr
    if isinstance(raw_stderr, (bytes, bytearray)):
        stderr = raw_stderr.decode("utf-8", errors="replace")
    else:
        stderr = str(raw_stderr or "")
    if res.returncode != 0:
        err_tail = stderr.strip()[-400:]
        raise RuntimeError(
            f"FFmpeg scdet shot-pacing analysis failed (rc={res.returncode}): {err_tail}"
        )
    raw_cuts: list[float] = []
    for match in _SCDET_TIME_RE.finditer(stderr):
        t = float(match.group(1))
        if math.isfinite(t) and 0.05 < t <= _PACING_MAX_ANALYSIS_S:
            raw_cuts.append(t)
    cut_times = sorted({round(t, 4) for t in raw_cuts})

    total_dur_s: float | None = None
    dur_match = _FFMPEG_DURATION_RE.search(stderr)
    if dur_match is not None:
        cand = _parse_hms_seconds(dur_match.group(1), dur_match.group(2), dur_match.group(3))
        if math.isfinite(cand) and cand > 0.0:
            total_dur_s = cand
    if total_dur_s is None:
        time_matches = list(_FFMPEG_TIME_RE.finditer(stderr))
        if time_matches:
            last_t = time_matches[-1]
            cand = _parse_hms_seconds(last_t.group(1), last_t.group(2), last_t.group(3))
            if math.isfinite(cand) and cand > 0.0:
                total_dur_s = cand

    return cut_times, total_dur_s


def _compute_median_shot_ms(cut_times: list[float], total_dur_s: float | None) -> int:
    analysis_end_s: float | None = (
        min(total_dur_s, _PACING_MAX_ANALYSIS_S) if total_dur_s is not None else None
    )
    boundaries = [0.0, *cut_times]
    if (
        total_dur_s is not None
        and analysis_end_s is not None
        and total_dur_s <= analysis_end_s
        and analysis_end_s > boundaries[-1] + 0.1
    ):
        boundaries.append(analysis_end_s)

    shot_durations = [
        b - a for a, b in zip(boundaries, boundaries[1:], strict=False) if (b - a) >= 0.15
    ]
    if shot_durations:
        median_s = float(statistics.median(shot_durations))
        return max(600, min(10_000, int(round(median_s * 1000.0))))
    if analysis_end_s is not None:
        return max(1200, min(4000, int(round(analysis_end_s * 1000.0))))
    return 2500


def probe_adaptive_scdet_cuts(
    video_path: Path,
    ffmpeg_bin: str,
    *,
    initial_threshold: float = 14.0,
    fallback_low_thresholds: tuple[float, ...] = (9.0, 6.0),
    fallback_high_thresholds: tuple[float, ...] = (22.0, 30.0),
) -> ScdetProbeResult:
    """Measure scene cuts via FFmpeg scdet with adaptive low/high threshold fallback."""
    _format_scdet_threshold(initial_threshold)
    for t in (*fallback_low_thresholds, *fallback_high_thresholds):
        _format_scdet_threshold(t)

    raw_video = Path(video_path)
    try:
        lst = raw_video.lstat()
    except OSError as exc:
        raise FileNotFoundError(f"Reference video not found: {raw_video}") from exc
    if stat.S_ISLNK(lst.st_mode):
        raise ValueError(f"Symlink reference video is not allowed: {raw_video}")
    if not stat.S_ISREG(lst.st_mode):
        raise ValueError(f"Reference video must be a regular file: {raw_video}")
    resolved_video = raw_video.resolve()
    try:
        st = resolved_video.stat()
    except OSError as exc:
        raise FileNotFoundError(f"Reference video not found: {resolved_video}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Reference video must be a regular file: {resolved_video}")

    cut_times, total_dur_s = _run_scdet_once(resolved_video, ffmpeg_bin, initial_threshold)
    attempts = 1
    best_cuts = cut_times
    best_dur = total_dur_s
    best_threshold = float(initial_threshold)
    fallback_triggered = False

    if len(cut_times) < 2 and (total_dur_s is None or total_dur_s >= 6.0):
        for low_t in fallback_low_thresholds:
            cand_cuts, cand_dur = _run_scdet_once(resolved_video, ffmpeg_bin, low_t)
            attempts += 1
            fallback_triggered = True
            if best_dur is None and cand_dur is not None:
                best_dur = cand_dur
            if len(cand_cuts) >= 2:
                best_cuts = cand_cuts
                if cand_dur is not None:
                    best_dur = cand_dur
                best_threshold = float(low_t)
                break
            if len(cand_cuts) > len(best_cuts):
                best_cuts = cand_cuts
                if cand_dur is not None:
                    best_dur = cand_dur
                best_threshold = float(low_t)
    elif total_dur_s is not None and total_dur_s >= 4.0:
        effective_dur = min(total_dur_s, _PACING_MAX_ANALYSIS_S)
        if effective_dur > 0.0 and (len(cut_times) / effective_dur) > 2.5:
            for high_t in fallback_high_thresholds:
                cand_cuts, cand_dur = _run_scdet_once(resolved_video, ffmpeg_bin, high_t)
                attempts += 1
                fallback_triggered = True
                best_cuts = cand_cuts
                if cand_dur is not None:
                    best_dur = cand_dur
                best_threshold = float(high_t)
                cand_eff_dur = (
                    min(cand_dur, _PACING_MAX_ANALYSIS_S)
                    if cand_dur is not None
                    else effective_dur
                )
                if cand_eff_dur > 0.0 and (len(cand_cuts) / cand_eff_dur) <= 2.5:
                    break

    median_shot_ms = _compute_median_shot_ms(best_cuts, best_dur)
    return ScdetProbeResult(
        cut_times_s=tuple(best_cuts),
        total_duration_s=best_dur,
        threshold_used=best_threshold,
        fallback_triggered=fallback_triggered,
        median_shot_ms=median_shot_ms,
        attempts=attempts,
    )


def _probe_scdet_pacing_ms(video_path: Path, ffmpeg_bin: str) -> int:
    """Measure median shot duration in ms via adaptive FFmpeg scdet."""
    return probe_adaptive_scdet_cuts(video_path, ffmpeg_bin).median_shot_ms


def _sample_ui_masked_lab_pixels(
    video_path: Path,
    ffmpeg_bin: str,
    *,
    grid_size: int = 64,
    max_frames: int = 24,
) -> list[tuple[float, float, float]]:
    """Sample downscaled RGB24 frames via FFmpeg pipe and drop Reels/Shorts UI chrome margins."""
    from persiancraft.providers.render.ffmpeg_spec import (
        HARDENED_FFMPEG_GLOBAL_ARGS,
        hardened_video_input_args,
    )

    resolved_video = Path(video_path).resolve()
    frame_bytes = grid_size * grid_size * 3
    raw_bytes = b""
    for vf_expr, frame_cap in (
        (f"fps=2,scale={grid_size}:{grid_size}:flags=area", max_frames),
        (f"scale={grid_size}:{grid_size}:flags=area", 4),
    ):
        cmd = [
            ffmpeg_bin,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            *HARDENED_FFMPEG_GLOBAL_ARGS,
            *hardened_video_input_args(resolved_video),
            "-i",
            str(resolved_video),
            "-an",
            "-vf",
            vf_expr,
            "-frames:v",
            str(frame_cap),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        res = subprocess.run(  # noqa: S603
            cmd,
            capture_output=True,
            check=False,
            timeout=120,
        )
        if res.returncode != 0:
            err_tail = (res.stderr or b"").decode("utf-8", errors="replace").strip()[-400:]
            raise RuntimeError(
                f"FFmpeg RGB24 frame sampling failed (rc={res.returncode}): {err_tail}"
            )
        raw_bytes = res.stdout or b""
        if len(raw_bytes) >= frame_bytes:
            break

    n_frames = len(raw_bytes) // frame_bytes
    if n_frames <= 0:
        raise RuntimeError(f"FFmpeg produced zero video frames for {video_path}")

    # Mask Reels/Shorts/TikTok UI chrome: top 14%, bottom 28%, right 17%, left 5%.
    x0 = max(0, int(grid_size * 0.05))
    x1 = min(grid_size, int(grid_size * 0.83))
    y0 = max(0, int(grid_size * 0.14))
    y1 = min(grid_size, int(grid_size * 0.72))

    # Quantize to 6-bit RGB cache so repeated solid/gradient pixels convert once.
    rgb_cache: dict[tuple[int, int, int], tuple[float, float, float]] = {}
    samples: list[tuple[float, float, float]] = []
    mv = memoryview(raw_bytes)
    for f_idx in range(n_frames):
        f_off = f_idx * frame_bytes
        for y in range(y0, y1, 2):
            row_off = f_off + y * grid_size * 3
            for x in range(x0, x1, 2):
                p_off = row_off + x * 3
                rgb = (mv[p_off], mv[p_off + 1], mv[p_off + 2])
                lab = rgb_cache.get(rgb)
                if lab is None:
                    lab = _rgb_to_lab(rgb[0], rgb[1], rgb[2])
                    rgb_cache[rgb] = lab
                samples.append(lab)
    return samples


def _distill_palette_from_lab_samples(
    samples: list[tuple[float, float, float]],
) -> dict[str, str]:
    """Cluster UI-masked CIELAB samples via median/MAD into 5 core semantic colors."""
    if not samples:
        return {
            "bg_base": "#0F172A",
            "surface": "#1E293B",
            "text_primary": "#F8FAFC",
            "accent_primary": "#38BDF8",
            "accent_secondary": "#F59E0B",
        }
    chromas = [math.hypot(p[1], p[2]) for p in samples]
    med_c = statistics.median(chromas)
    mad_c = 1.4826 * statistics.median(abs(c - med_c) for c in chromas)

    # Background candidates: lower-chroma pixels (or all pixels if frame is uniformly colorful).
    chroma_cut = max(20.0, med_c + 1.25 * mad_c)
    canvas_pts = [p for p, c in zip(samples, chromas, strict=True) if c <= chroma_cut]
    if len(canvas_pts) < max(16, len(samples) // 5):
        canvas_pts = samples

    # Separate dominant background lightness half so bright text/overlays don't drag bg_base.
    l_bins: dict[int, list[tuple[float, float, float]]] = {}
    for p in canvas_pts:
        b_idx = min(9, max(0, int(p[0] // 10.0)))
        l_bins.setdefault(b_idx, []).append(p)
    modal_bin = max(l_bins, key=lambda idx: len(l_bins[idx]))
    bg_cluster = [
        p
        for b_idx in (modal_bin - 1, modal_bin, modal_bin + 1)
        for p in l_bins.get(b_idx, [])
    ]
    bg_lab, bg_mad = _robust_lab_median_mad(bg_cluster)
    bg_base = _lab_to_hex(bg_lab)
    is_dark = bg_lab[0] < 55.0

    # Text primary: opposite-polarity low-chroma pixels with guaranteed WCAG >= 7.0 contrast.
    light_text = "#F8FAFC"
    dark_text = "#111318"
    if is_dark:
        text_pts = [p for p, c in zip(samples, chromas, strict=True) if p[0] >= 78.0 and c <= 22.0]
        fallback_text, alt_text = light_text, dark_text
    else:
        text_pts = [p for p, c in zip(samples, chromas, strict=True) if p[0] <= 24.0 and c <= 22.0]
        fallback_text, alt_text = dark_text, light_text
    text_primary = (
        _lab_to_hex(_robust_lab_median_mad(text_pts)[0]) if len(text_pts) >= 6 else fallback_text
    )
    if _wcag_contrast_ratio(bg_base, text_primary) < 7.0:
        if _wcag_contrast_ratio(bg_base, fallback_text) >= 7.0:
            text_primary = fallback_text
        elif _wcag_contrast_ratio(bg_base, alt_text) >= 7.0:
            text_primary = alt_text
        else:
            # Mid-tone background (e.g. #808080) cannot achieve 7.0:1 with either polarity;
            # iteratively darken or lighten bg_lab until the pair genuinely satisfies >= 7.0:1.
            text_primary = fallback_text
            step = -2.0 if is_dark else 2.0
            adj_l, adj_a, adj_b = bg_lab
            for _ in range(55):
                adj_l = max(0.0, min(100.0, adj_l + step))
                cand_lab = (adj_l, adj_a, adj_b)
                cand_hex = _lab_to_hex(cand_lab)
                if _wcag_contrast_ratio(cand_hex, text_primary) >= 7.0:
                    bg_lab = cand_lab
                    bg_base = cand_hex
                    break
            if _wcag_contrast_ratio(bg_base, text_primary) < 7.0:
                bg_base = "#0F172A" if is_dark else "#F8FAFC"
                bg_lab = _rgb_to_lab(*_hex_to_rgb(bg_base))

    # Surface: secondary canvas cluster offset from bg_base, else controlled tonal step.
    surface_pts = [
        p
        for p in canvas_pts
        if max(6.0, bg_mad) <= _lab_distance(p, bg_lab) <= max(28.0, 4.0 * bg_mad)
    ]
    if len(surface_pts) >= max(8, len(canvas_pts) // 12):
        surf_lab, _ = _robust_lab_median_mad(surface_pts)
        # Keep surface visually distinct yet close to bg polarity.
        if _lab_distance(surf_lab, bg_lab) < 5.0:
            surf_lab = (
                min(98.0, bg_lab[0] + 8.0) if is_dark else max(4.0, bg_lab[0] - 6.0),
                bg_lab[1] * 0.9,
                bg_lab[2] * 0.9,
            )
    else:
        surf_lab = (
            min(98.0, bg_lab[0] + 8.0) if is_dark else max(4.0, bg_lab[0] - 6.0),
            bg_lab[1] * 0.9,
            bg_lab[2] * 0.9,
        )
    surface = _lab_to_hex(surf_lab)

    # Chromatic accent clusters via 12-sector CIELAB hue histogram + median/MAD.
    sorted_c = sorted(chromas)
    p75_c = sorted_c[int(0.75 * (len(sorted_c) - 1))]
    accent_thresh = max(18.0, min(32.0, p75_c))
    chromatic_pts = [
        p
        for p, c in zip(samples, chromas, strict=True)
        if c >= accent_thresh and _lab_distance(p, bg_lab) >= 14.0
    ]
    if not chromatic_pts:
        chromatic_pts = [
            p
            for p, c in zip(samples, chromas, strict=True)
            if c >= 12.0 and _lab_distance(p, bg_lab) >= 12.0
        ]

    def _hue_deg(p: tuple[float, float, float]) -> float:
        return math.degrees(math.atan2(p[2], p[1])) % 360.0

    def _hue_diff(h1: float, h2: float) -> float:
        d = abs(h1 - h2) % 360.0
        return min(d, 360.0 - d)

    accent_primary_lab: tuple[float, float, float]
    accent_secondary_lab: tuple[float, float, float]
    if chromatic_pts:
        hue_bins: dict[int, list[tuple[float, float, float]]] = {}
        for p in chromatic_pts:
            h_bin = int(_hue_deg(p) // 30.0) % 12
            hue_bins.setdefault(h_bin, []).append(p)
        # Weight bins by count * median chroma so vivid accents beat faint tinted grays.
        best_bin = max(
            hue_bins,
            key=lambda b: len(hue_bins[b])
            * statistics.median(math.hypot(pt[1], pt[2]) for pt in hue_bins[b]),
        )
        accent_primary_lab, _ = _robust_lab_median_mad(hue_bins[best_bin])
        p1_hue = _hue_deg(accent_primary_lab)

        secondary_candidates = [
            p
            for p in chromatic_pts
            if _hue_diff(_hue_deg(p), p1_hue) >= 40.0
            and _lab_distance(p, accent_primary_lab) >= 20.0
        ]
        if secondary_candidates:
            sec_bins: dict[int, list[tuple[float, float, float]]] = {}
            for p in secondary_candidates:
                h_bin = int(_hue_deg(p) // 30.0) % 12
                sec_bins.setdefault(h_bin, []).append(p)
            sec_best = max(
                sec_bins,
                key=lambda b: len(sec_bins[b])
                * statistics.median(math.hypot(pt[1], pt[2]) for pt in sec_bins[b]),
            )
            accent_secondary_lab, _ = _robust_lab_median_mad(sec_bins[sec_best])
        else:
            # Analogous Lab rotation (+75 deg) when reference clip has a single accent hue.
            rad = math.radians(75.0)
            ca, sa = math.cos(rad), math.sin(rad)
            accent_secondary_lab = (
                max(35.0, min(80.0, accent_primary_lab[0])),
                accent_primary_lab[1] * ca - accent_primary_lab[2] * sa,
                accent_primary_lab[1] * sa + accent_primary_lab[2] * ca,
            )
    else:
        # Monochrome video fallback: neutral high-contrast accents derived from bg lightness.
        accent_primary_lab = (72.0, 12.0, 58.0) if is_dark else (48.0, 52.0, 32.0)
        accent_secondary_lab = (68.0, -28.0, 18.0) if is_dark else (46.0, -18.0, -38.0)

    return {
        "bg_base": bg_base,
        "surface": surface,
        "text_primary": text_primary,
        "accent_primary": _lab_to_hex(accent_primary_lab),
        "accent_secondary": _lab_to_hex(accent_secondary_lab),
    }


def distill_style_pack_from_video(
    video_path: Path,
    *,
    pack_id: str,
    title: str | None = None,
    ffmpeg_bin: str | None = None,
) -> ThemePackV2:
    """Distill a W3C DTCG 2025.10 ThemePackV2 from a reference video using pure stdlib + FFmpeg.

    Zero ML/PyTorch/Pillow dependencies:
      - Shot pacing via FFmpeg `scdet=t=14:s=1` (`lavfi.scd.time` -> `default_beat_duration_ms`).
      - UI-masked CIELAB median/MAD clustering on sampled `rawvideo rgb24` frames.
    """
    clean_id = str(pack_id).strip()
    if not _SAFE_THEME_ID_RE.match(clean_id):
        raise ValueError(f"Invalid pack_id for distilled theme pack: {pack_id!r}")

    raw_video_path = Path(video_path)
    if raw_video_path.is_symlink():
        raise ValueError(f"Symlink reference video is not allowed: {raw_video_path}")
    src_path = raw_video_path.resolve()
    try:
        st = src_path.stat()
    except OSError as exc:
        raise FileNotFoundError(f"Reference video not found: {src_path}") from exc
    if not stat.S_ISREG(st.st_mode):
        raise FileNotFoundError(f"Reference video must be a regular file: {src_path}")

    resolved_ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
    if not resolved_ffmpeg:
        raise FileNotFoundError("ffmpeg executable is required for distill_style_pack_from_video")

    default_beat_duration_ms = _probe_scdet_pacing_ms(src_path, resolved_ffmpeg)
    samples = _sample_ui_masked_lab_pixels(src_path, resolved_ffmpeg)
    distilled = _distill_palette_from_lab_samples(samples)

    bg_base = distilled["bg_base"]
    surface = distilled["surface"]
    text_primary = distilled["text_primary"]
    accent_primary = distilled["accent_primary"]
    accent_secondary = distilled["accent_secondary"]

    is_dark = _relative_luminance(bg_base) < 0.5
    bg_end = _shift_hex(bg_base, -8 if is_dark else -10)
    elevated = _shift_hex(surface, 14 if is_dark else -10)
    text_muted = _shift_hex(text_primary, -72 if is_dark else 72)
    border = _shift_hex(surface, 24 if is_dark else -24)
    active_ink = _contrasting_ink(accent_primary)

    pack_title = (title or clean_id.replace("_", " ").replace("-", " ").title()).strip() or clean_id
    default_transition = "cut" if default_beat_duration_ms <= 2200 else "crossfade"
    motion_duration_ms = max(180, min(480, default_beat_duration_ms // 8))

    primitives: dict[str, Any] = {
        "color": {
            "bg_base": {"$type": "color", "$value": _hex_to_dtcg_color(bg_base, "bg_base")},
            "bg_end": {"$type": "color", "$value": _hex_to_dtcg_color(bg_end, "bg_end")},
            "surface": {"$type": "color", "$value": _hex_to_dtcg_color(surface, "surface")},
            "elevated": {"$type": "color", "$value": _hex_to_dtcg_color(elevated, "elevated")},
            "text_primary": {
                "$type": "color",
                "$value": _hex_to_dtcg_color(text_primary, "text_primary"),
            },
            "text_muted": {
                "$type": "color",
                "$value": _hex_to_dtcg_color(text_muted, "text_muted"),
            },
            "accent_primary": {
                "$type": "color",
                "$value": _hex_to_dtcg_color(accent_primary, "accent_primary"),
            },
            "accent_secondary": {
                "$type": "color",
                "$value": _hex_to_dtcg_color(accent_secondary, "accent_secondary"),
            },
            "active_ink": {
                "$type": "color",
                "$value": _hex_to_dtcg_color(active_ink, "active_ink"),
            },
            "border": {"$type": "color", "$value": _hex_to_dtcg_color(border, "border")},
        }
    }
    semantic: dict[str, Any] = {
        "bg": {"$type": "color", "$value": "{primitives.color.bg_base}"},
        "bg_end": {"$type": "color", "$value": "{primitives.color.bg_end}"},
        "surface": {"$type": "color", "$value": "{primitives.color.surface}"},
        "elevated": {"$type": "color", "$value": "{primitives.color.elevated}"},
        "primary": {"$type": "color", "$value": "{primitives.color.accent_primary}"},
        "accent": {"$type": "color", "$value": "{primitives.color.accent_secondary}"},
        "text_primary": {"$type": "color", "$value": "{primitives.color.text_primary}"},
        "text_muted": {"$type": "color", "$value": "{primitives.color.text_muted}"},
        "active_word": {"$type": "color", "$value": "{primitives.color.accent_primary}"},
        "active_ink": {"$type": "color", "$value": "{primitives.color.active_ink}"},
        "border": {"$type": "color", "$value": "{primitives.color.border}"},
        "radius_md": {
            "$type": "dimension",
            "$value": _px_to_dtcg_dimension(12, "semantic.radius_md"),
        },
    }
    canvas_effects: dict[str, Any] = {
        "grain_opacity": 0.08,
        "vignette": 0.22 if is_dark else 0.1,
    }
    motion: dict[str, Any] = {
        "default_transition": default_transition,
        "easing": "cubic-bezier(0.22, 1, 0.36, 1)",
        "spring_stiffness": 260,
        "spring_damping": 26,
        "duration_ms": motion_duration_ms,
        "camera_presets": ["static", "slow_push_105"],
    }
    captions: dict[str, Any] = {
        "font_headline": "Lalezar, Vazirmatn, sans-serif",
        "font_caption": "Vazirmatn, sans-serif",
        "style": "bold_outline" if is_dark else "pill_highlight",
    }
    render_profile = RenderProfileSpec(
        default_visual_mode="vector_motion",
        default_scene_type="kinetic_typo",
        prop_scene_routes={},
        caption_mode="dom_rtl",
        parity_check=False,
        character_continuity=False,
        default_overlay_ids=["system_rtl_captions"],
    )

    raw_doc: dict[str, Any] = {
        "schema_version": "2.0",
        "id": clean_id,
        "name": pack_title,
        "description": (
            f"Auto-distilled W3C DTCG 2025.10 style pack from {src_path.name} "
            f"(median pacing {default_beat_duration_ms}ms)"
        ),
        "family": "distilled_v2",
        "primitives": primitives,
        "semantic": semantic,
        "canvas_effects": canvas_effects,
        "motion": motion,
        "captions": captions,
        "render_profile": render_profile.model_dump(),
        "default_beat_duration_ms": default_beat_duration_ms,
    }
    normalized = validate_theme_pack(raw_doc)
    return ThemePackV2(
        schema_version="2.0",
        id=clean_id,
        name=pack_title,
        description=normalized["description"],
        family=normalized["family"],
        primitives=primitives,
        semantic=semantic,
        canvas_effects=canvas_effects,
        motion=normalized["motion"],
        captions=normalized["captions"],
        render_profile=render_profile,
        default_beat_duration_ms=default_beat_duration_ms,
        palette=normalized["palette"],
        css_vars=normalized["css_vars"],
        source_schema_version="2.0",
    )
