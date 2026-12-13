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


_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫", "01234567890123456789.")


def _parse_kpi_number(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, str) and value.strip():
        try:
            num = float(value.strip().translate(_DIGITS))
            return num if math.isfinite(num) else None
        except ValueError:
            return None
    return None


def _is_kpi_number(value: Any) -> bool:
    return _parse_kpi_number(value) is not None


def _active_kpi_operand(props: dict[str, Any]) -> Any:
    if "target" in props and props["target"] is not None:
        return props["target"]
    return props.get("value")


_COMPARE_PLACEHOLDER_VALUES: frozenset[str] = frozenset(
    {
        "...",
        "…",
        "-",
        "—",
        "todo",
        "tbd",
        "placeholder",
        "sample",
        "روش سنتی",
        "روش هوشمند",
        "گزینه اول",
        "گزینه دوم",
    }
)
_PUNCT_ONLY_RE = re.compile(r"^[\W_]+$")


def _has_substantive_compare_text(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    cleaned = value.strip()
    if not cleaned:
        return False
    if cleaned.casefold() in _COMPARE_PLACEHOLDER_VALUES:
        return False
    return _PUNCT_ONLY_RE.match(cleaned) is None


def _coerce_compare_slot_scalar(value: Any) -> dict[str, str] | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return {"title": str(value)}
    if isinstance(value, str) and _has_substantive_compare_text(value):
        return {"title": value.strip()}
    return None


def _valid_compare_slot(slot: Any) -> bool:
    if not isinstance(slot, dict):
        return False
    points = slot.get("points")
    bullets = slot.get("bullets")
    has_points = isinstance(points, list) and any(
        _has_substantive_compare_text(item) for item in points
    )
    has_bullets = isinstance(bullets, list) and any(
        _has_substantive_compare_text(item) for item in bullets
    )
    return (
        _has_substantive_compare_text(slot.get("title"))
        or _has_substantive_compare_text(slot.get("label"))
        or _has_substantive_compare_text(slot.get("description"))
        or has_points
        or has_bullets
    )


def _has_substantive_steps(steps: Any) -> bool:
    if not isinstance(steps, list) or not steps:
        return False
    for step in steps:
        if _has_text(step):
            return True
        if isinstance(step, dict) and any(
            _has_text(step.get(k)) for k in ("label", "title", "caption", "description")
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


def _normalize_bar_items(items: list[Any]) -> list[Any]:
    normalized: list[Any] = []
    changed = False
    for item in items:
        if isinstance(item, str):
            parsed = _parse_kpi_number(item)
            if parsed is not None:
                normalized.append(parsed)
                changed = True
                continue
        elif isinstance(item, dict) and isinstance(item.get("value"), str):
            parsed = _parse_kpi_number(item["value"])
            if parsed is not None:
                item_copy = dict(item)
                item_copy["value"] = parsed
                normalized.append(item_copy)
                changed = True
                continue
        normalized.append(item)
    return normalized if changed else items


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


_KPI_NUM_RE = re.compile(
    r"(?P<sign>[-+\u2212])?(?P<num>(?:\d{1,3}(?:[,٬_]\d{3})+|\d+)(?:\.(?P<frac>\d+))?(?:[eE][+-]?\d+)?)"
)


def normalize_scene_props(scene_type: str, scene_props: dict[str, Any]) -> dict[str, Any]:
    """Map natural prop names a model may write onto the keys the renderer reads.

    * split_compare: left/right, before/after, left_title/right_title -> slot_a/slot_b
      (the VIDEO.md parser already routes these keys to split_compare).
    * whiteboard_stroke: step.text -> step.caption (non-mutating copy).
    * data_kpi_chart: kpi_value "+۴۲٪" -> kpi_counter value 42, prefix "+", suffix "٪";
      kpi_label -> headline; bare numeric value/target -> kpi_counter unless mode is set.
    * non-kinetic_typo scenes: text -> headline when title/headline are missing.
    """
    props = dict(scene_props or {})
    if scene_type == "whiteboard_stroke" and isinstance(props.get("steps"), list):
        step_fields = ("label", "title", "caption", "description")
        normalized_steps: list[Any] = []
        changed = False
        for step in props["steps"]:
            if (
                isinstance(step, dict)
                and _has_text(step.get("text"))
                and not any(_has_text(step.get(k)) for k in step_fields)
            ):
                step_copy = dict(step)
                step_copy["caption"] = step["text"].strip()
                normalized_steps.append(step_copy)
                changed = True
            else:
                normalized_steps.append(step)
        if changed:
            props["steps"] = normalized_steps
    if scene_type == "split_compare":
        for slot, keys in (
            ("slot_a", ("left", "before", "left_title")),
            ("slot_b", ("right", "after", "right_title")),
        ):
            existing_slot = props.get(slot)
            if _valid_compare_slot(existing_slot):
                continue
            coerced_direct = _coerce_compare_slot_scalar(existing_slot)
            if coerced_direct is not None:
                props[slot] = coerced_direct
                continue
            for key in keys:
                value = props.get(key)
                if isinstance(value, dict) and _valid_compare_slot(value):
                    props[slot] = dict(value)
                    break
                coerced_alias = _coerce_compare_slot_scalar(value)
                if coerced_alias is not None:
                    props[slot] = coerced_alias
                    break
    if scene_type == "data_kpi_chart":
        for list_key in ("bars", "series"):
            if isinstance(props.get(list_key), list):
                props[list_key] = _normalize_bar_items(props[list_key])
        has_list = _has_substantive_bars(props.get("bars")) or _has_substantive_bars(
            props.get("series")
        )
        if (
            not has_list
            and not props.get("chart_type")
            and not props.get("mode")
            and _is_kpi_number(_active_kpi_operand(props))
        ):
            props["chart_type"] = "kpi_counter"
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
            if isinstance(raw, (int, float)):
                num_val = float(raw)
                if math.isfinite(num_val):
                    props.setdefault("chart_type", "kpi_counter")
                    props["value"] = num_val
            else:
                raw_str = str(raw).strip()
                ascii_str = raw_str.translate(_DIGITS)
                match = _KPI_NUM_RE.search(ascii_str)
                if match is not None:
                    num_clean = (
                        match.group("num").replace(",", "").replace("٬", "").replace("_", "")
                    )
                    val = float(num_clean)
                    if math.isfinite(val):
                        props.setdefault("chart_type", "kpi_counter")
                        before = raw_str[: match.start()].strip()
                        raw_suffix = raw_str[match.end() :].strip()
                        if not match.group("sign") and before[:1] in ("-", "\u2212", "+"):
                            sign = before[0]
                            raw_prefix = before[1:].strip()
                        else:
                            sign = match.group("sign") or ""
                            raw_prefix = before
                        if sign in ("-", "\u2212"):
                            val = -val
                        props["value"] = val
                        frac = match.group("frac")
                        if frac and "e" not in num_clean.lower():
                            props.setdefault("decimals", min(3, len(frac)))
                        combined_prefix = f"+{raw_prefix}" if sign == "+" else raw_prefix
                        if combined_prefix and "prefix" not in props:
                            props["prefix"] = combined_prefix
                        if raw_suffix and "suffix" not in props:
                            props["suffix"] = raw_suffix
        counter_mode = str(props.get("chart_type") or props.get("mode") or "").lower()
        if counter_mode == "kpi_counter":
            for num_key in ("target", "value"):
                if isinstance(props.get(num_key), str):
                    parsed_num = _parse_kpi_number(props[num_key])
                    if parsed_num is not None:
                        props[num_key] = parsed_num
        label = props.get("kpi_label")
        if _has_text(label) and not any(_has_text(props.get(k)) for k in _TEXT_KEYS):
            props["headline"] = str(label).strip()
    if (
        scene_type != "kinetic_typo"
        and _has_text(props.get("text"))
        and not (_has_text(props.get("title")) or _has_text(props.get("headline")))
    ):
        props["headline"] = str(props["text"]).strip()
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
        if scene_type == "kinetic_typo":
            props["_headline_from_caption"] = True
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
            if not _is_kpi_number(_active_kpi_operand(props)):
                return "value"
        elif not (
            _has_substantive_bars(props.get("bars"))
            or _has_substantive_bars(props.get("series"))
        ):
            return "bars"
    return None
