"""W3C DTCG ThemePackV2 loader, v1.0 style-pack upcaster, and strict CSS token validator."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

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
        "system-ui",
        "sans-serif",
        "serif",
        "monospace",
    }
)

_SAFE_THEME_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SAFE_FAMILY_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SAFE_TRANSITION_RE = re.compile(r"^[a-z][a-z0-9_-]{0,47}$")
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

_BUILTIN_FALLBACK_RAW: dict[str, Any] = {
    "schema_version": "1.0",
    "id": "blueprint_puppet",
    "name": "Blueprint Puppet Studio",
    "description": (
        "Clean technical blueprint grid with cyan callouts and 2D lip-synced narrator puppet rig"
    ),
    "palette": {
        "background": "#0B1F3A",
        "surface": "#122C50",
        "primary": "#38BDF8",
        "accent": "#F97316",
        "text_primary": "#F8FAFC",
        "text_muted": "#94A3B8",
    },
    "canvas_effects": {
        "paper_grain_opacity": 0.06,
        "vignette_strength": 0.2,
    },
    "motion": {
        "default_transition": "blueprint_wipe",
        "easing": "cubic-bezier(0.16, 1, 0.3, 1)",
        "camera_presets": ["static", "zoom_callout", "pan_schematic", "puppet_closeup"],
    },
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
    num = float(value)
    if not math.isfinite(num) or num < lo or num > hi:
        raise ValueError(f"Value for '{field_name}' must be in [{lo}, {hi}], got {value!r}")
    return round(num, 4)


def _validate_radius_px(value: Any, field_name: str) -> int:
    if isinstance(value, str):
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
    captions = {
        "font_headline": font_headline,
        "font_caption": font_caption,
        "text_color": text_primary,
        "active_word": active_word,
        "active_ink": active_ink,
        "radius_md_px": radius_md,
        "style": "pill_highlight",
    }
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
        return _normalize_hex(str(val), f"semantic.{key}")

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
    border_css = _validate_css_color_or_gradient(str(raw_border), "semantic.border")
    if _HEX_COLOR_RE.match(border_css):
        border_hex = _normalize_hex(border_css, "semantic.border")
    else:
        raw_border_hex = _extract_token(semantic, "border_hex", raw, _shift_hex(surface, 20))
        border_hex = _normalize_hex(str(raw_border_hex), "semantic.border_hex")

    # Optional CSS override for --sc-bg (allows validated safe gradient while keeping palette hex)
    bg_css_raw = _extract_token(semantic, "bg_css", raw, bg)
    bg_css = _validate_css_color_or_gradient(str(bg_css_raw), "semantic.bg_css")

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
    captions = {
        "font_headline": font_headline,
        "font_caption": font_caption,
        "text_color": text_primary,
        "active_word": active_word,
        "active_ink": active_ink,
        "radius_md_px": radius_md,
        "style": caption_style,
    }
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

    return {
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
    }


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
