"""Scene content rules: real videos must never show a scene template's sample text.

Several renderer scenes ship Persian demo content (sample titles, steps, bars, compare
slots) so previews look alive without props. In a real project that demo content is wrong:
it has nothing to do with the script. Two small guards close the gap:

* :func:`fill_scene_text_defaults` gives every scene a headline taken from the beat's own
  caption when the author set none, so no sample title can appear.
* :func:`missing_scene_content` names the list-type props a scene needs (steps, bars,
  compare slots). The linter reports them, as an ERROR on live runs.
"""

from __future__ import annotations

import re
from typing import Any

from persiancraft.core.persian import strip_audio_tags

_TEXT_KEYS: tuple[str, ...] = ("title", "headline", "text")

SCENE_CONTENT_HINTS: dict[str, str] = {
    "whiteboard_stroke": 'scene_props: {"steps": [{"label": "...", "caption": "..."}]} (1-4 steps)',
    "data_kpi_chart": (
        'scene_props: {"bars": [{"label": "...", "value": 42}]} or '
        '{"chart_type": "kpi_counter", "value": 42}'
    ),
    "split_compare": (
        'scene_props: {"slot_a": {"title": "...", "points": ["..."]}, '
        '"slot_b": {"title": "...", "points": ["..."]}}'
    ),
}


def _has_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _non_empty_list(value: Any) -> bool:
    return isinstance(value, list) and len(value) > 0


_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫", "01234567890123456789.")
_KPI_RE = re.compile(r"^\s*([^\d]*?)\s*(\d+(?:\.\d+)?)\s*(.*?)\s*$")


def normalize_scene_props(scene_type: str, scene_props: dict[str, Any]) -> dict[str, Any]:
    """Map natural prop names a model may write onto the keys the renderer reads.

    * split_compare: left/right, before/after, left_title/right_title -> slot_a/slot_b
      (the VIDEO.md parser already routes these keys to split_compare).
    * data_kpi_chart: kpi_value "+۴۲٪" -> kpi_counter value 42, prefix "+", suffix "٪";
      kpi_label -> headline.
    """
    props = dict(scene_props or {})
    if scene_type == "split_compare":
        for slot, keys in (
            ("slot_a", ("left", "before", "left_title")),
            ("slot_b", ("right", "after", "right_title")),
        ):
            if isinstance(props.get(slot), dict):
                continue
            for key in keys:
                value = props.get(key)
                if isinstance(value, dict):
                    props[slot] = value
                    break
                if isinstance(value, (str, int, float)) and str(value).strip():
                    props[slot] = {"title": str(value).strip()}
                    break
    if scene_type == "data_kpi_chart":
        has_list = _non_empty_list(props.get("bars")) or _non_empty_list(props.get("series"))
        raw = props.get("kpi_value")
        if raw is not None and not has_list and props.get("value") is None:
            match = _KPI_RE.match(str(raw).translate(_DIGITS))
            if match is not None:
                props.setdefault("chart_type", "kpi_counter")
                props["value"] = float(match.group(2))
                if match.group(1) and "prefix" not in props:
                    props["prefix"] = match.group(1)
                if match.group(3) and "suffix" not in props:
                    props["suffix"] = match.group(3)
        label = props.get("kpi_label")
        if _has_text(label) and not any(_has_text(props.get(k)) for k in _TEXT_KEYS):
            props["headline"] = str(label).strip()
    return props


def fill_scene_text_defaults(
    scene_type: str, scene_props: dict[str, Any], display_text: str
) -> dict[str, Any]:
    """Return props where the scene headline (and comic caption) fall back to the beat text."""
    props = normalize_scene_props(scene_type, scene_props)
    caption, _tags = strip_audio_tags(display_text or "")
    caption = caption.strip()
    if not caption:
        return props
    if not any(_has_text(props.get(key)) for key in _TEXT_KEYS):
        props["headline"] = caption
    if scene_type == "comic_drama" and not any(
        _has_text(props.get(key)) for key in ("caption", "subtitle")
    ):
        props["caption"] = caption
    return props


def missing_scene_content(scene_type: str, scene_props: dict[str, Any]) -> str | None:
    """Describe required list content that is missing (the scene would show sample data)."""
    props = normalize_scene_props(scene_type, scene_props or {})
    if scene_type == "whiteboard_stroke" and not _non_empty_list(props.get("steps")):
        return "steps"
    if scene_type == "split_compare" and not (
        isinstance(props.get("slot_a"), dict) and isinstance(props.get("slot_b"), dict)
    ):
        return "slot_a and slot_b"
    if scene_type == "data_kpi_chart":
        mode = str(props.get("chart_type") or props.get("mode") or "bar_stagger").lower()
        if mode == "kpi_counter":
            if props.get("value") is None and props.get("target") is None:
                return "value"
        elif not (_non_empty_list(props.get("bars")) or _non_empty_list(props.get("series"))):
            return "bars"
    return None
