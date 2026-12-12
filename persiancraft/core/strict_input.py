"""Forgiving-but-strict input boundary for model-written project specs.

Models often send near-miss input: Arabic letters instead of Persian ones, `displayText`
instead of `display_text`, a missing half-space in «می شود». This module repairs what is
safe to repair (and reports every repair) and rejects the rest with a precise
"did you mean" message. It runs only at the input boundary (VIDEO.md parser, MCP/API
spec_json), so persisted specs and the linter's R04 safety net are unchanged.
"""

from __future__ import annotations

import difflib
import re
import types
from collections.abc import Collection
from typing import Any, Union, get_args, get_origin

from pydantic import BaseModel

from persiancraft.core.persian import ZWNJ

# --------------------------------------------------------------------------------------
# Persian text repair
# --------------------------------------------------------------------------------------

_LETTER_FOLD = str.maketrans(
    {
        "\u064a": "\u06cc",  # Arabic yeh -> Persian yeh
        "\u0649": "\u06cc",  # alef maksura -> Persian yeh
        "\u0643": "\u06a9",  # Arabic kaf -> Persian keheh
        **{chr(0x0660 + d): chr(0x06F0 + d) for d in range(10)},  # ٠-٩ -> ۰-۹
    }
)
_PERSIAN_WORD = r"[\u0621-\u063a\u0641-\u064a\u067e\u0686\u0698\u06a9\u06af\u06cc\u0654]"
# «می شود» / «نمی دانم» -> half-space after the verb prefix (whole-word prefix only).
_VERB_PREFIX_RE = re.compile(rf"(?<!{_PERSIAN_WORD})(ن?می) (?={_PERSIAN_WORD}{{2}})")
# «کتاب ها» / «کتاب های» / «کتاب هایی» -> half-space before the plural suffix.
_PLURAL_SUFFIX_RE = re.compile(
    rf"(?<={_PERSIAN_WORD}{{2}}) (ها(?:ی|یی|یم|یت|یش|یمان|یتان|یشان)?)(?!{_PERSIAN_WORD})"
)


def repair_persian_text(text: str) -> tuple[str, list[str]]:
    """Fold Arabic letters/digits to Persian and add safe half-spaces; report each change kind."""
    notes: list[str] = []
    folded = text.translate(_LETTER_FOLD)
    if folded != text:
        notes.append("arabic_letters_or_digits_folded")
    zwnj_fixed = _VERB_PREFIX_RE.sub(lambda m: m.group(1) + ZWNJ, folded)
    zwnj_fixed = _PLURAL_SUFFIX_RE.sub(lambda m: ZWNJ + m.group(1), zwnj_fixed)
    if zwnj_fixed != folded:
        notes.append("zwnj_inserted")
    return zwnj_fixed, notes


# --------------------------------------------------------------------------------------
# Field-name aliases & unknown-field detection for JSON specs
# --------------------------------------------------------------------------------------

FIELD_ALIASES: dict[str, dict[str, str]] = {
    "BeatSpec": {
        "display": "display_text",
        "displayText": "display_text",
        "text": "display_text",
        "caption": "display_text",
        "tts": "tts_text",
        "ttsText": "tts_text",
        "narration": "tts_text",
        "duration_ms": "target_duration_ms",
        "duration": "target_duration_ms",
        "targetDurationMs": "target_duration_ms",
        "scene": "scene_type",
        "sceneType": "scene_type",
        "props": "scene_props",
        "sceneProps": "scene_props",
        "tone": "tone_tag",
        "transition": "transition_in",
        "hook": "is_hook",
        "isHook": "is_hook",
    },
    "ProjectMeta": {
        "aspect": "aspect_ratio",
        "aspectRatio": "aspect_ratio",
        "style_pack": "style_pack_id",
        "stylePackId": "style_pack_id",
    },
}


def _model_classes(annotation: Any) -> list[type[BaseModel]]:
    """Return BaseModel classes reachable from X, X | None, list[X], tuple[X, ...]."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return [annotation]
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType, list, tuple, set, frozenset):
        found: list[type[BaseModel]] = []
        for arg in get_args(annotation):
            found.extend(_model_classes(arg))
        return found
    return []


def _field_names(model_cls: type[BaseModel]) -> set[str]:
    names: set[str] = set()
    for name, info in model_cls.model_fields.items():
        names.add(name)
        if isinstance(info.alias, str):
            names.add(info.alias)
    return names


def suggest(key: str, candidates: Collection[str], aliases: dict[str, str]) -> str | None:
    """Return the alias target or the closest candidate name, if any."""
    if key in aliases:
        return aliases[key]
    close = difflib.get_close_matches(key, sorted(candidates), n=1, cutoff=0.6)
    return close[0] if close else None


def _normalize_value(
    sub_cls: type[BaseModel], value: Any, path: str
) -> tuple[Any, list[str], list[str]]:
    """Recursively normalize dict or nested list/tuple collections of BaseModels."""
    if isinstance(value, dict):
        return normalize_model_input(sub_cls, value, f"{path}.")
    if isinstance(value, (list, tuple)):
        fixed_items = []
        notes: list[str] = []
        errors: list[str] = []
        for idx, item in enumerate(value):
            fixed, n, e = _normalize_value(sub_cls, item, f"{path}[{idx}]")
            fixed_items.append(fixed)
            notes.extend(n)
            errors.extend(e)
        return (tuple(fixed_items) if isinstance(value, tuple) else fixed_items), notes, errors
    return value, [], []


def normalize_model_input(
    model_cls: type[BaseModel], data: Any, path: str = ""
) -> tuple[Any, list[str], list[str]]:
    """Rename known aliases and collect unknown fields (with suggestions) recursively.

    Returns (data_with_aliases_applied, notes, errors). Free-form dict fields such as
    `extensions` or `scene_props` are not inspected.
    """
    if not isinstance(data, dict):
        return data, [], []
    aliases = FIELD_ALIASES.get(model_cls.__name__, {})
    known = _field_names(model_cls)
    out: dict[str, Any] = {}
    alias_sources: dict[str, str] = {}
    notes: list[str] = []
    errors: list[str] = []
    for key, value in data.items():
        target = key
        if key not in known:
            canonical = aliases.get(key)
            if canonical is not None:
                if canonical in data or canonical in out:
                    first_key = alias_sources.get(canonical, canonical)
                    errors.append(
                        f"Conflicting field '{path}{key}' collides with '{path}{first_key}' "
                        f"(both map to '{canonical}')."
                    )
                    continue
                target = canonical
                alias_sources[canonical] = key
                notes.append(f"{path}{key} -> {canonical}")
            else:
                hint = suggest(key, known, aliases)
                tip = f" Did you mean '{hint}'?" if hint else ""
                errors.append(f"Unknown field '{path}{key}'.{tip}")
                continue
        info = model_cls.model_fields.get(target)
        sub_models = _model_classes(info.annotation) if info is not None else []
        if sub_models:
            value, n, e = _normalize_value(sub_models[0], value, f"{path}{target}")
            notes.extend(n)
            errors.extend(e)
        out[target] = value
    return out, notes, errors


def prepare_project_input(data: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Normalize a model-written ProjectSpecV1 dict; raise ValueError listing every problem.

    Applies field aliases, renumbers beat `index` to list order, and repairs Persian text
    in beats when `project_meta.lang` is "fa" (the default).
    """
    from persiancraft.core.domain import ProjectSpecV1

    fixed, notes, errors = normalize_model_input(ProjectSpecV1, data)
    if errors:
        raise ValueError(
            "Invalid project spec input: "
            + " ".join(errors)
            + " Prefer video_md; see resource persiancraft://docs/video-md."
        )
    meta = fixed.get("project_meta") if isinstance(fixed.get("project_meta"), dict) else {}
    is_persian = str(meta.get("lang", "fa")) == "fa"

    def _fix_beats(beats: Any, label: str) -> Any:
        if not isinstance(beats, list):
            return beats
        repaired = []
        for position, beat in enumerate(beats):
            if not isinstance(beat, dict):
                repaired.append(beat)
                continue
            beat = dict(beat)
            if beat.get("index") != position:
                if "index" in beat:
                    notes.append(f"{label}[{position}].index -> {position}")
                beat["index"] = position
            if is_persian:
                for field in ("display_text", "tts_text"):
                    if isinstance(beat.get(field), str):
                        beat[field], kinds = repair_persian_text(beat[field])
                        notes.extend(f"{label}[{position}].{field}: {k}" for k in kinds)
            repaired.append(beat)
        return repaired

    fixed["beats"] = _fix_beats(fixed.get("beats"), "beats")
    if isinstance(fixed.get("hook_variants"), list):
        fixed["hook_variants"] = [
            _fix_beats(variant, f"hook_variants[{i}]")
            for i, variant in enumerate(fixed["hook_variants"])
        ]
    return fixed, notes
