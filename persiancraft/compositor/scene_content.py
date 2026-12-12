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

import math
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
    "code_walkthrough": 'scene_props: {"code": "...", "language": "python"} or {"lines": ["..."]}',
}


def _has_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _non_empty_list(value: Any) -> bool:
    return isinstance(value, list) and len(value) > 0


def _is_kpi_number(value: Any) -> bool:
    if value is None or isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    if isinstance(value, str) and value.strip():
        try:
            return math.isfinite(float(value.strip()))
        except ValueError:
            return False
    return False


def _valid_compare_slot(slot: Any) -> bool:
    if not isinstance(slot, dict):
        return False
    points = slot.get("points")
    has_points = isinstance(points, list) and any(_has_text(item) for item in points)
    return _has_text(slot.get("title")) or _has_text(slot.get("label")) or has_points


def _has_substantive_steps(steps: Any) -> bool:
    if not isinstance(steps, list) or not steps:
        return False
    for step in steps:
        if _has_text(step):
            return True
        if isinstance(step, dict) and any(
            _has_text(step.get(k)) for k in ("label", "title", "caption", "text")
        ):
            return True
    return False


def _has_substantive_bars(items: Any) -> bool:
    if not isinstance(items, list) or not items:
        return False
    for item in items:
        if _is_kpi_number(item):
            return True
        if isinstance(item, dict) and (
            _has_text(item.get("label"))
            or _has_text(item.get("title"))
            or _is_kpi_number(item.get("value"))
        ):
            return True
    return False


def _has_substantive_code(props: dict[str, Any]) -> bool:
    if _has_text(props.get("code")):
        return True
    lines = props.get("lines")
    if not isinstance(lines, list) or not lines:
        return False
    return any(
        _has_text(line)
        or (isinstance(line, dict) and (_has_text(line.get("text")) or _has_text(line.get("code"))))
        for line in lines
    )


_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫", "01234567890123456789.")
_KPI_RE = re.compile(
    r"^\s*(?P<sign1>[-−+])?\s*(?P<prefix>[^\d+\-\u2212]*?)\s*(?P<sign2>[-−+])?\s*"
    r"(?P<num>(?:\d{1,3}(?:[,٬_]\d{3})+|\d+)(?:\.(?P<frac>\d+))?)"
    r"\s*(?P<suffix>.*?)\s*$"
)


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
            if _valid_compare_slot(props.get(slot)):
                continue
            for key in keys:
                value = props.get(key)
                if _valid_compare_slot(value):
                    props[slot] = value
                    break
                if (
                    isinstance(value, (str, int, float))
                    and not isinstance(value, bool)
                    and str(value).strip()
                ):
                    props[slot] = {"title": str(value).strip()}
                    break
    if scene_type == "data_kpi_chart":
        has_list = _has_substantive_bars(props.get("bars")) or _has_substantive_bars(
            props.get("series")
        )
        has_kpi_key = "kpi_value" in props
        raw = props.get("kpi_value")
        if has_kpi_key and not has_list and props.get("value") is None:
            props.setdefault("chart_type", "kpi_counter")
        if (
            raw is not None
            and not isinstance(raw, bool)
            and not has_list
            and props.get("value") is None
        ):
            raw_str = str(raw)
            ascii_str = raw_str.translate(_DIGITS)
            match = _KPI_RE.match(ascii_str)
            if match is not None:
                props.setdefault("chart_type", "kpi_counter")
                num_clean = match.group("num").replace(",", "").replace("٬", "").replace("_", "")
                val = float(num_clean)
                sign = match.group("sign2") or match.group("sign1") or ""
                if sign in ("-", "\u2212"):
                    val = -val
                props["value"] = val
                frac = match.group("frac")
                if frac:
                    props.setdefault("decimals", min(3, len(frac)))
                raw_prefix = raw_str[match.start("prefix") : match.end("prefix")].strip()
                raw_suffix = raw_str[match.start("suffix") : match.end("suffix")].strip()
                combined_prefix = f"+{raw_prefix}" if sign == "+" else raw_prefix
                if combined_prefix and "prefix" not in props:
                    props["prefix"] = combined_prefix
                if raw_suffix and "suffix" not in props:
                    props["suffix"] = raw_suffix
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
    if scene_type == "whiteboard_stroke" and not _has_substantive_steps(props.get("steps")):
        return "steps"
    if scene_type == "split_compare" and not (
        _valid_compare_slot(props.get("slot_a")) and _valid_compare_slot(props.get("slot_b"))
    ):
        return "slot_a and slot_b"
    if scene_type == "code_walkthrough" and not _has_substantive_code(props):
        return "code or lines"
    if scene_type == "data_kpi_chart":
        mode = str(props.get("chart_type") or props.get("mode") or "bar_stagger").lower()
        if mode == "kpi_counter":
            if not (_is_kpi_number(props.get("value")) or _is_kpi_number(props.get("target"))):
                return "value"
        elif not (
            _has_substantive_bars(props.get("bars"))
            or _has_substantive_bars(props.get("series"))
        ):
            return "bars"
    return None
