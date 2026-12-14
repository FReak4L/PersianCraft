"""18-rule deterministic PersianCraft Studio project & composition linter."""

from __future__ import annotations

import difflib
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from persiancraft.compositor.graph import CompositionGraphBuilder, resolve_effective_spec
from persiancraft.compositor.scene_content import SCENE_CONTENT_HINTS, missing_scene_content
from persiancraft.core.capsules import (
    REGISTERED_SCENE_TYPES,
    RenderProfileSpec,
    resolve_project_render_profile,
)
from persiancraft.core.cas import compute_tts_block_char_budgets
from persiancraft.core.domain import (
    AdCampaignSpec,
    BrandKitSpec,
    CompositionGraphV1,
    LinterIssue,
    OverlayLayerType,
    ProjectSpecV1,
    QAReportV1,
    SafeZonePolicy,
)
from persiancraft.core.persian import (
    estimate_persian_duration_ms,
    has_arabic_codepoints,
    has_audio_tags,
    has_mixed_bidi,
    isolate_bidi_html,
    normalize_persian,
    strip_audio_tags,
    visible_persian_len,
    wrap_rtl_caption_lines,
)
from persiancraft.core.persian_tones import (
    PERSIAN_TONE_PRESETS,
    check_tone_register_consistency,
    estimate_tone_duration_ms,
)
from persiancraft.core.themes import DEFAULT_STYLE_PACK_ID, resolve_theme_tokens

UNSUPPORTED_PERSIAN_MODELS: frozenset[str] = frozenset(
    {
        "eleven_multilingual_v2",
        "eleven_flash_v2_5",
        "eleven_turbo_v2_5",
    }
)


def _get_legacy_default_voice_ids() -> frozenset[str]:
    """Lazily import legacy voice IDs from elevenlabs_rest to avoid circular imports."""
    from persiancraft.providers.voice.elevenlabs_rest import LEGACY_DEFAULT_VOICE_IDS

    return LEGACY_DEFAULT_VOICE_IDS


def __getattr__(name: str) -> Any:
    if name == "LEGACY_DEFAULT_VOICE_IDS":
        return _get_legacy_default_voice_ids()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

LOCAL_VOICE_PROVIDERS: frozenset[str] = frozenset(
    {
        "local_piper",
        "local_espeak",
        "local_kokoro",
        "tiny_ava_v2",
        "ava_82m",
        "human_deepfilter",
        "kokoro_82m",
        "mock",
        "dry_run",
        "stub",
    }
)

_FORBIDDEN_LICENSE_RE = re.compile(
    r"(?:^|[\s\-_/])(?:nc|nd)(?:$|[\s\-_/])"
    r"|non[- ]?commercial"
    r"|no[- ]?derivatives"
    r"|all\s+rights\s+reserved",
    re.IGNORECASE,
)
_UNSUPPORTED_V3_V4_SSML_RE = re.compile(r"<\s*(?:break|phoneme)\b", re.IGNORECASE)
_IMAGE_DEPENDENT_SCENE_TYPES: frozenset[str] = frozenset(
    {
        "depth_cutout",
        "comic_drama",
        "product_showcase",
    }
)
_ASSET_REF_PROP_KEYS: tuple[str, ...] = (
    "image_asset_id",
    "media_asset_id",
    "asset_id",
    "asset_ref",
    "product_url",
    "image_url",
    "media_url",
    "cutout_url",
    "subject_url",
    "foreground_url",
    "background_url",
    "bg_url",
    "panel_image",
    "src",
)
_SHORT_MAX_SCENE_DURATION_MS: int = 12_000


def _normalize_asset_ref(raw: str) -> str:
    cleaned = raw.strip().lstrip("/")
    if cleaned.startswith("assets/"):
        cleaned = cleaned[len("assets/") :].lstrip("/")
    return cleaned


def _extract_declared_project_assets(spec: ProjectSpecV1) -> tuple[bool, set[str]]:
    """Extract declared project asset IDs from spec.extensions['assets'|'asset_bible']."""
    has_declared = False
    declared: set[str] = set()
    for ext_key in ("assets", "asset_bible"):
        if ext_key not in spec.extensions:
            continue
        has_declared = True
        raw = spec.extensions[ext_key]
        if isinstance(raw, dict):
            for k, v in raw.items():
                if isinstance(k, str) and k.strip():
                    declared.add(k.strip())
                    declared.add(_normalize_asset_ref(k))
                if isinstance(v, dict):
                    for sub_key in ("id", "asset_id", "key", "name"):
                        sub_val = v.get(sub_key)
                        if isinstance(sub_val, str) and sub_val.strip():
                            declared.add(sub_val.strip())
                            declared.add(_normalize_asset_ref(sub_val))
        elif isinstance(raw, (list, tuple, set)):
            for item in raw:
                if isinstance(item, str) and item.strip():
                    declared.add(item.strip())
                    declared.add(_normalize_asset_ref(item))
                elif isinstance(item, dict):
                    for sub_key in ("id", "asset_id", "key", "name"):
                        sub_val = item.get(sub_key)
                        if isinstance(sub_val, str) and sub_val.strip():
                            declared.add(sub_val.strip())
                            declared.add(_normalize_asset_ref(sub_val))
    return has_declared, declared


MAX_AUDIO_TAGS_PER_BEAT = 2

def _extract_project_tone_id(spec: ProjectSpecV1) -> str | None:
    """Project tone: VIDEO.md writes extensions.tone_id; older specs use tone_preset."""
    for key in ("tone_id", "tone_preset"):
        raw = spec.extensions.get(key)
        if isinstance(raw, str) and raw.strip():
            return raw.strip().lower()
    return None


def _time_windows_overlap(
    start_a: int,
    end_a: int | None,
    start_b: int,
    end_b: int | None,
    total_duration_ms: int,
) -> bool:
    eff_end_a = end_a if end_a is not None else total_duration_ms
    eff_end_b = end_b if end_b is not None else total_duration_ms
    return start_a < eff_end_b and start_b < eff_end_a


def _extract_nested_rules(cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Extract nested rule sections from {'rules': {...}} or flat section dicts."""
    maybe_rules = cfg.get("rules")
    raw_nested: dict[str, Any] = maybe_rules if isinstance(maybe_rules, dict) else cfg
    return {k: v for k, v in raw_nested.items() if isinstance(v, dict)}


def _resolve_rule_value(
    flat_cfg: dict[str, Any],
    nested: dict[str, dict[str, Any]],
    flat_key: str,
    nested_candidates: tuple[tuple[str, str], ...],
    default: Any,
) -> Any:
    """Resolve a threshold from flat keys first, then nested linter_rules.json blocks."""
    if flat_key in flat_cfg:
        return flat_cfg[flat_key]
    for section_key, field_key in nested_candidates:
        section = nested.get(section_key)
        if isinstance(section, dict) and field_key in section:
            return section[field_key]
    return default


def _sorted_beats(beats: list[Any]) -> list[Any]:
    """Return beats ordered deterministically by `beat.index`."""
    return sorted(beats, key=lambda b: b.index)


def _iter_all_beats(spec: ProjectSpecV1) -> list[tuple[str, Any]]:
    """Return (beat_label, beat) pairs for main beats and hook_variants sorted by beat.index."""
    items: list[tuple[str, Any]] = [(beat.id, beat) for beat in _sorted_beats(spec.beats)]
    for v_idx, variant in enumerate(spec.hook_variants):
        for beat in _sorted_beats(variant):
            items.append((f"hook_variant[{v_idx}].{beat.id}", beat))
    return items


class ProjectLinter:
    """Deterministic QA linter evaluating 18 linguistic, legal, pacing, and overlay rules."""

    def __init__(
        self,
        rules: dict[str, Any] | None = None,
        *,
        config_dir: Path | None = None,
    ) -> None:
        self.config_dir: Path | None = Path(config_dir) if config_dir is not None else None
        cfg = rules or {}
        nested = _extract_nested_rules(cfg)

        self.max_hook_duration_ms: int = int(
            _resolve_rule_value(
                cfg,
                nested,
                "max_hook_duration_ms",
                (
                    ("R02_HOOK_DURATION_LIMIT", "max_hook_ms"),
                    ("R01_HOOK_DURATION", "max_hook_ms"),
                    ("R01_HOOK_DURATION", "max_ms"),
                ),
                3500,
            )
        )
        self.beat_pause_warn_ms: int = int(
            _resolve_rule_value(
                cfg,
                nested,
                "beat_pause_warn_ms",
                (
                    ("R01_BEAT_DURATION_BOUNDS", "max_ms"),
                    ("R02_MAX_BEAT_PAUSE", "warn_ms"),
                    ("R02_MAX_BEAT_PAUSE", "max_ms"),
                ),
                4000,
            )
        )
        self.beat_pause_error_ms: int = int(
            _resolve_rule_value(
                cfg,
                nested,
                "beat_pause_error_ms",
                (
                    ("R01_BEAT_DURATION_BOUNDS", "hard_max_ms"),
                    ("R02_MAX_BEAT_PAUSE", "hard_max_ms"),
                    ("R02_MAX_BEAT_PAUSE", "error_ms"),
                ),
                7000,
            )
        )
        self.max_total_duration_ms: int = int(
            _resolve_rule_value(
                cfg,
                nested,
                "max_total_duration_ms",
                (
                    ("R03_TOTAL_DURATION_BAND", "max_total_duration_ms"),
                    ("R03_TOTAL_DURATION_BAND", "hard_max_ms"),
                    ("R03_TOTAL_DURATION_CAP", "max_total_duration_ms"),
                ),
                180_000,
            )
        )
        self.max_caption_lines: int = int(
            _resolve_rule_value(
                cfg,
                nested,
                "max_caption_lines",
                (
                    ("R10_CAPTION_LINE_LENGTH", "max_lines"),
                    ("R07_LINE_LENGTH_OVERFLOW", "max_lines"),
                ),
                2,
            )
        )
        self.max_caption_chars_per_line: int = int(
            _resolve_rule_value(
                cfg,
                nested,
                "max_caption_chars_per_line",
                (
                    ("R10_CAPTION_LINE_LENGTH", "max_chars_per_line_fa"),
                    ("R10_CAPTION_LINE_LENGTH", "max_chars_per_line"),
                    ("R07_LINE_LENGTH_OVERFLOW", "max_chars_per_line"),
                ),
                24,
            )
        )
        self.max_chars_per_request: int = int(
            _resolve_rule_value(
                cfg,
                nested,
                "max_chars_per_request",
                (
                    ("R14_AUDIO_BLOCK_CREDIT_GUARD", "max_total_tts_chars"),
                    ("R12_CHAR_BUDGET_CAP", "max_chars_per_request"),
                ),
                2500,
            )
        )
        self.opaque_min_opacity: float = float(
            _resolve_rule_value(
                cfg,
                nested,
                "opaque_min_opacity",
                (
                    ("R13_OVERLAY_CONCURRENCY_AND_OPACITY", "min_readable_opacity"),
                    ("R13_OVERLAY_Z_COLLISION", "opaque_min_opacity"),
                ),
                0.5,
            )
        )
        self.unsupported_persian_models: frozenset[str] = frozenset(
            str(m).strip().lower()
            for m in cfg.get("unsupported_persian_models", UNSUPPORTED_PERSIAN_MODELS)
        ) | {"eleven_flash_v2_5"}
        raw_legacy_voice_ids = cfg.get("legacy_voice_ids")
        self.legacy_voice_ids: frozenset[str] = (
            frozenset(raw_legacy_voice_ids)
            if raw_legacy_voice_ids is not None
            else _get_legacy_default_voice_ids()
        )
        self.local_voice_providers: frozenset[str] = frozenset(
            cfg.get("local_voice_providers", LOCAL_VOICE_PROVIDERS)
        )
        self.max_cps_fa: float = float(
            _resolve_rule_value(
                cfg,
                nested,
                "max_cps_fa",
                (("R17_CAPTION_READING_SPEED", "max_cps_fa"),),
                17.0,
            )
        )
        self.strict_homograph_check: bool = bool(
            _resolve_rule_value(
                cfg,
                nested,
                "strict_homograph_check",
                (("R18_TONE_REGISTER_CONSISTENCY", "strict_homograph_check"),),
                False,
            )
        )
        format_profiles = cfg.get("format_profiles")
        longform_cfg: dict[str, Any] = {}
        if isinstance(format_profiles, dict) and isinstance(format_profiles.get("longform"), dict):
            longform_cfg = format_profiles["longform"]
        elif isinstance(cfg.get("longform"), dict):
            longform_cfg = cfg["longform"]

        self.longform_max_total_duration_ms: int = int(
            longform_cfg.get("max_total_duration_ms", 1_800_000)
        )
        self.longform_max_chars_per_request: int = int(
            longform_cfg.get("max_chars_per_request", 25_000)
        )
        self.longform_max_beat_pause_ms: int = int(
            longform_cfg.get("max_beat_pause_ms", 15_000)
        )
        self.longform_beat_pause_warn_ms: int = int(
            longform_cfg.get("beat_pause_warn_ms", min(10_000, self.longform_max_beat_pause_ms))
        )
        self._g2p_adapter: Any = None

    def _effective_format_limits(self, spec: ProjectSpecV1) -> tuple[int, int, int, int]:
        """Return effective (max_duration, max_chars, beat_error_ms, beat_warn_ms) limits."""
        if spec.project_meta.format_profile == "longform":
            return (
                self.longform_max_total_duration_ms,
                self.longform_max_chars_per_request,
                self.longform_max_beat_pause_ms,
                self.longform_beat_pause_warn_ms,
            )
        return (
            self.max_total_duration_ms,
            self.max_chars_per_request,
            self.beat_pause_error_ms,
            self.beat_pause_warn_ms,
        )

    def _get_g2p_adapter(self) -> Any:
        """Lazily create and reuse a single PersianG2pTinyAdapter across beats and lint calls."""
        if self._g2p_adapter is None:
            from persiancraft.providers.persian_nlp.adapters import PersianG2pTinyAdapter

            self._g2p_adapter = PersianG2pTinyAdapter(use_onnx=False)
        return self._g2p_adapter

    def _check_hook_durations(self, spec: ProjectSpecV1, issues: list[LinterIssue]) -> None:
        """R01: First beat / hook duration <= max_hook_duration_ms."""
        ordered_main = _sorted_beats(spec.beats)
        hook_beats: list[tuple[str, Any]] = [
            (beat.id, beat)
            for beat in ([ordered_main[0]] + [b for b in ordered_main[1:] if b.is_hook])
        ]
        for v_idx, variant in enumerate(spec.hook_variants):
            if not variant:
                continue
            ordered_variant = _sorted_beats(variant)
            for beat in [ordered_variant[0]] + [b for b in ordered_variant[1:] if b.is_hook]:
                hook_beats.append((f"hook_variant[{v_idx}].{beat.id}", beat))
        for beat_label, beat in hook_beats:
            if beat.target_duration_ms > self.max_hook_duration_ms:
                issues.append(
                    LinterIssue(
                        rule_id="R01_HOOK_DURATION",
                        severity="WARN",
                        beat_id=beat_label,
                        message=(
                            f"Hook beat '{beat_label}' target_duration_ms="
                            f"{beat.target_duration_ms} exceeds recommended <= "
                            f"{self.max_hook_duration_ms}ms."
                        ),
                    )
                )

    def _check_beat_rules(
        self,
        spec: ProjectSpecV1,
        issues: list[LinterIssue],
        *,
        enforce_commercial_licenses: bool = True,
        render_profile: RenderProfileSpec | None = None,
        explicit_rp_overrides: dict[str, Any] | None = None,
    ) -> float:
        """Evaluate per-beat rules: R02, R04, R05, R06, R07, R09, R16, R17, R18, R24."""
        max_caption_cps = 0.0
        eff_profile = render_profile or RenderProfileSpec()
        overrides = explicit_rp_overrides or {}
        explicit_parity: bool | None = (
            bool(overrides["parity_check"]) if "parity_check" in overrides else None
        )
        project_tone_id = _extract_project_tone_id(spec)
        if project_tone_id and project_tone_id not in PERSIAN_TONE_PRESETS:
            close = difflib.get_close_matches(
                project_tone_id, sorted(PERSIAN_TONE_PRESETS), n=1
            )
            tip = f" Did you mean '{close[0]}'?" if close else ""
            issues.append(
                LinterIssue(
                    rule_id="R22_UNKNOWN_SCENE_OR_TONE",
                    severity="WARN",
                    message=(
                        f"Project tone_id '{project_tone_id}' is not a tone preset, "
                        f"so it has no effect.{tip}"
                    ),
                )
            )
        strict_homographs = bool(
            spec.extensions.get("strict_homograph_check", self.strict_homograph_check)
        )
        _, _, beat_pause_error_ms, beat_pause_warn_ms = self._effective_format_limits(spec)

        for beat_label, beat in _iter_all_beats(spec):
            # R02: Max beat duration / pause
            if beat.target_duration_ms > beat_pause_error_ms:
                issues.append(
                    LinterIssue(
                        rule_id="R02_MAX_BEAT_PAUSE",
                        severity="ERROR",
                        beat_id=beat_label,
                        message=(
                            f"Beat '{beat_label}' target_duration_ms={beat.target_duration_ms} "
                            f"exceeds hard limit {beat_pause_error_ms}ms."
                        ),
                    )
                )
            elif beat.target_duration_ms > beat_pause_warn_ms:
                issues.append(
                    LinterIssue(
                        rule_id="R02_MAX_BEAT_PAUSE",
                        severity="WARN",
                        beat_id=beat_label,
                        message=(
                            f"Beat '{beat_label}' target_duration_ms={beat.target_duration_ms} "
                            f"exceeds recommended {beat_pause_warn_ms}ms."
                        ),
                    )
                )

            # R04: Arabic Yeh/Kaf codepoints in Persian tracks
            if spec.project_meta.lang == "fa":
                bad_tracks: list[str] = []
                if has_arabic_codepoints(beat.display_text):
                    bad_tracks.append("display_text")
                if has_arabic_codepoints(beat.tts_text):
                    bad_tracks.append("tts_text")
                if bad_tracks:
                    issues.append(
                        LinterIssue(
                            rule_id="R04_ARABIC_CODEPOINTS",
                            severity="ERROR",
                            beat_id=beat_label,
                            message=(
                                f"Unnormalized Arabic codepoints (ي/ك) found in "
                                f"{', '.join(bad_tracks)} for beat '{beat_label}'."
                            ),
                        )
                    )

            # R05: Audio tags / IPA markers leaked into display_text
            if has_audio_tags(beat.display_text):
                issues.append(
                    LinterIssue(
                        rule_id="R05_CAPTION_AUDIO_TAGS",
                        severity="ERROR",
                        beat_id=beat_label,
                        message=(
                            f"Audio tag or IPA marker leaked into caption display_text "
                            f"for beat '{beat_label}'. Move it to tts_text."
                        ),
                    )
                )

            # R16: Spoken/display track must not become empty after tag stripping
            stripped_display, _ = strip_audio_tags(beat.display_text)
            stripped_tts, tts_spans = strip_audio_tags(beat.tts_text)
            if not stripped_display or not stripped_tts:
                issues.append(
                    LinterIssue(
                        rule_id="R16_EMPTY_AFTER_TAG_STRIP",
                        severity="ERROR",
                        beat_id=beat_label,
                        message=(
                            f"Beat '{beat_label}' has empty text after stripping audio/IPA tags."
                        ),
                    )
                )

            # R21: More than two audio tags per beat (ElevenLabs keeps at most two per block)
            audio_tag_count = sum(1 for span in tts_spans if span.get("kind") == "audio_tag")
            if audio_tag_count > MAX_AUDIO_TAGS_PER_BEAT:
                issues.append(
                    LinterIssue(
                        rule_id="R21_AUDIO_TAG_LIMIT",
                        severity="WARN",
                        beat_id=beat_label,
                        message=(
                            f"Beat '{beat_label}' has {audio_tag_count} audio tags in tts_text; "
                            f"only {MAX_AUDIO_TAGS_PER_BEAT} are used. Keep the most important "
                            "ones."
                        ),
                    )
                )

            # R24: Display/TTS spoken word parity driven by render_profile.parity_check
            # Treat Persian ZWNJ (\u200c) consistently with whitespace so ZWNJ vs space
            # differences (e.g. "می‌خواند" vs "می خواند") never cause false positives.
            if (
                eff_profile.should_check_parity(
                    visual_mode=beat.visual_mode,
                    explicit_override=explicit_parity,
                )
                and stripped_display
                and stripped_tts
            ):
                d_words = [
                    t
                    for t in re.split(r"[\s\u200c]+", stripped_display)
                    if re.sub(r"[\W_]+", "", t)
                ]
                t_words = [
                    t
                    for t in re.split(r"[\s\u200c]+", stripped_tts)
                    if re.sub(r"[\W_]+", "", t)
                ]
                if d_words or t_words:
                    parity_diff = abs(len(d_words) - len(t_words)) / max(1, len(t_words))
                    if parity_diff > 0.35:
                        issues.append(
                            LinterIssue(
                                rule_id="R24_DISPLAY_TTS_PARITY",
                                severity="WARN",
                                beat_id=beat_label,
                                message=(
                                    f"Beat '{beat_label}' display_text ({len(d_words)} words) "
                                    f"diverges from spoken tts_text ({len(t_words)} words, "
                                    f"{parity_diff:.0%}); keep display_text synchronized with "
                                    "narration and put short titles in scene_props.callout_title."
                                ),
                            )
                        )

            # R22: Unknown scene type (renderer would silently fall back) / unknown tone tag
            if beat.scene_type not in REGISTERED_SCENE_TYPES:
                close = difflib.get_close_matches(
                    beat.scene_type, sorted(REGISTERED_SCENE_TYPES), n=1
                )
                tip = f" Did you mean '{close[0]}'?" if close else ""
                issues.append(
                    LinterIssue(
                        rule_id="R22_UNKNOWN_SCENE_OR_TONE",
                        severity="WARN",
                        beat_id=beat_label,
                        message=(
                            f"Beat '{beat_label}' scene_type '{beat.scene_type}' is not a "
                            f"registered scene; the renderer falls back to a default.{tip}"
                        ),
                    )
                )
            if beat.tone_tag and beat.tone_tag.strip().lower() not in PERSIAN_TONE_PRESETS:
                close = difflib.get_close_matches(
                    beat.tone_tag.strip().lower(), sorted(PERSIAN_TONE_PRESETS), n=1
                )
                tip = f" Did you mean '{close[0]}'?" if close else ""
                issues.append(
                    LinterIssue(
                        rule_id="R22_UNKNOWN_SCENE_OR_TONE",
                        severity="WARN",
                        beat_id=beat_label,
                        message=(
                            f"Beat '{beat_label}' tone_tag '{beat.tone_tag}' is not a tone "
                            f"preset, so it has no effect.{tip}"
                        ),
                    )
                )

            # R06: Mixed Persian + Latin/digits BiDi isolation check
            if has_mixed_bidi(beat.display_text):
                isolated = isolate_bidi_html(beat.display_text)
                if '<bdi dir="ltr">' in isolated:
                    issues.append(
                        LinterIssue(
                            rule_id="R06_BIDI_UNISOLATED",
                            severity="INFO",
                            beat_id=beat_label,
                            message=(
                                f"Mixed RTL+LTR tokens detected in beat '{beat_label}'; "
                                'verified BiDi isolator wraps LTR spans in <bdi dir="ltr">.'
                            ),
                        )
                    )
                else:
                    issues.append(
                        LinterIssue(
                            rule_id="R06_BIDI_UNISOLATED",
                            severity="WARN",
                            beat_id=beat_label,
                            message=(
                                f"Mixed RTL+LTR tokens in beat '{beat_label}' failed "
                                "BiDi isolation."
                            ),
                        )
                    )

            # R07: Wrapped Persian caption line count & line length overflow
            if spec.project_meta.lang == "fa" and stripped_display:
                wrapped = wrap_rtl_caption_lines(
                    stripped_display,
                    max_chars_per_line=self.max_caption_chars_per_line,
                    max_lines=self.max_caption_lines,
                )
                max_len = max((visible_persian_len(line) for line in wrapped), default=0)
                if (
                    len(wrapped) > self.max_caption_lines
                    or max_len > self.max_caption_chars_per_line
                ):
                    issues.append(
                        LinterIssue(
                            rule_id="R07_LINE_LENGTH_OVERFLOW",
                            severity="WARN",
                            beat_id=beat_label,
                            message=(
                                f"Caption in beat '{beat_label}' wraps to {len(wrapped)} lines "
                                f"(longest line {max_len} chars; limit <= "
                                f"{self.max_caption_chars_per_line} chars, <= "
                                f"{self.max_caption_lines} lines)."
                            ),
                        )
                    )

            # R09: TASL license guard on real_photo beats
            if beat.visual_mode == "real_photo":
                self._check_beat_tasl(
                    beat_label,
                    beat.tasl_attributions,
                    issues,
                    enforce_commercial_licenses=enforce_commercial_licenses,
                )

            # Resolve active tone preset before R17 so preset.max_cps caps reading speed.
            raw_beat_tone = beat.tone_tag.strip().lower() if beat.tone_tag else None
            effective_tone = raw_beat_tone or project_tone_id
            active_preset = (
                PERSIAN_TONE_PRESETS.get(effective_tone)
                if effective_tone
                else None
            )

            # R17: Persian caption reading speed (visible characters per second)
            if spec.project_meta.lang == "fa" and stripped_display and beat.target_duration_ms > 0:
                cps = visible_persian_len(stripped_display) / (beat.target_duration_ms / 1000.0)
                if cps > max_caption_cps:
                    max_caption_cps = cps
                effective_max_cps = (
                    min(self.max_cps_fa, active_preset.max_cps)
                    if active_preset is not None
                    else self.max_cps_fa
                )
                if cps > effective_max_cps:
                    issues.append(
                        LinterIssue(
                            rule_id="R17_CAPTION_READING_SPEED",
                            severity="WARN",
                            beat_id=beat_label,
                            message=(
                                f"Beat '{beat_label}' caption reading speed {cps:.2f} CPS "
                                f"exceeds max_cps_fa={effective_max_cps:.1f}."
                            ),
                        )
                    )

            # R18: Persian tone register consistency & optional strict homograph guard
            if spec.project_meta.lang == "fa":
                if effective_tone and active_preset is not None:
                    reg = check_tone_register_consistency(beat.display_text, effective_tone)
                    if not reg["consistent"] and reg["mismatch_severity"] == "clear":
                        evidence = ", ".join(reg["evidence_tokens"])
                        issues.append(
                            LinterIssue(
                                rule_id="R18_TONE_REGISTER_CONSISTENCY",
                                severity="WARN",
                                beat_id=beat_label,
                                message=(
                                    f"Beat '{beat_label}' register mismatch for tone "
                                    f"'{effective_tone}' (expected {reg['expected_register']}, "
                                    f"evidence: {evidence})."
                                ),
                            )
                        )

                if strict_homographs and stripped_tts:
                    bare_homographs = self._get_g2p_adapter().detect_ambiguous_homographs(
                        beat.tts_text,
                        high_risk_only=True,
                    )
                    if bare_homographs:
                        tokens_str = ", ".join(item["token"] for item in bare_homographs)
                        issues.append(
                            LinterIssue(
                                rule_id="R18_TONE_REGISTER_CONSISTENCY",
                                severity="WARN",
                                beat_id=beat_label,
                                message=(
                                    f"Beat '{beat_label}' tts_text contains bare high-risk "
                                    f"homographs lacking diacritics or /IPA/: {tokens_str}."
                                ),
                            )
                        )

        return max_caption_cps

    def _check_beat_tasl(
        self,
        beat_id: str,
        attributions: list[Any],
        issues: list[LinterIssue],
        *,
        enforce_commercial_licenses: bool = True,
    ) -> None:
        severity = "ERROR" if enforce_commercial_licenses else "INFO"
        if not attributions:
            issues.append(
                LinterIssue(
                    rule_id="R09_TASL_LICENSE_GUARD",
                    severity=severity,
                    beat_id=beat_id,
                    message=(
                        f"Real-photo beat '{beat_id}' is missing mandatory TASL attribution."
                    ),
                )
            )
            return

        for attr in attributions:
            if not (
                attr.title.strip()
                and attr.author.strip()
                and attr.source_url.strip()
                and attr.license_id.strip()
            ):
                issues.append(
                    LinterIssue(
                        rule_id="R09_TASL_LICENSE_GUARD",
                        severity=severity,
                        beat_id=beat_id,
                        message=f"Real-photo beat '{beat_id}' has incomplete TASL fields.",
                    )
                )
            elif _FORBIDDEN_LICENSE_RE.search(attr.license_id):
                issues.append(
                    LinterIssue(
                        rule_id="R09_TASL_LICENSE_GUARD",
                        severity=severity,
                        beat_id=beat_id,
                        message=(
                            f"Real-photo beat '{beat_id}' uses restricted license "
                            f"'{attr.license_id}' (NC/ND/All Rights Reserved blocked)."
                        ),
                    )
                )

    def _check_graph_rules(
        self,
        spec: ProjectSpecV1,
        compiled_graph: CompositionGraphV1,
        issues: list[LinterIssue],
    ) -> None:
        """Evaluate compiled composition-graph rules: R08, R10, R13."""
        # R08: Safe-zone violation across compiled graph layers
        for layer in compiled_graph.layers:
            if not layer.safe_zone_ok:
                edges = ", ".join(layer.safe_zone_violations)
                if layer.safe_zone_policy == SafeZonePolicy.STRICT:
                    issues.append(
                        LinterIssue(
                            rule_id="R08_SAFE_ZONE_VIOLATION",
                            severity="ERROR",
                            layer_id=layer.id,
                            message=(
                                f"STRICT layer '{layer.id}' violates safe-zone edges: {edges}."
                            ),
                        )
                    )
                elif layer.safe_zone_policy == SafeZonePolicy.WARN:
                    issues.append(
                        LinterIssue(
                            rule_id="R08_SAFE_ZONE_VIOLATION",
                            severity="WARN",
                            layer_id=layer.id,
                            message=(
                                f"WARN layer '{layer.id}' violates safe-zone edges: {edges}."
                            ),
                        )
                    )

        # R10: Paid promotion disclosure mismatch
        if (
            compiled_graph.auto_paid_placement_triggered
            and not spec.disclosure.has_paid_product_placement
        ):
            issues.append(
                LinterIssue(
                    rule_id="R10_PAID_PROMOTION_DISCLOSURE",
                    severity="ERROR",
                    message=(
                        "Active ad campaign or paid overlay detected, but "
                        "disclosure.has_paid_product_placement is False."
                    ),
                )
            )

        # R13: Same z_index opaque overlay spatial + temporal collision
        opaque_layers = [
            layer
            for layer in compiled_graph.layers
            if layer.opacity >= self.opaque_min_opacity
            and layer.layer_type != OverlayLayerType.SAFE_ZONE_MASK
        ]
        for idx, layer_a in enumerate(opaque_layers):
            for layer_b in opaque_layers[idx + 1 :]:
                if layer_a.z_index != layer_b.z_index:
                    continue
                if not layer_a.rect.intersects(layer_b.rect):
                    continue
                if _time_windows_overlap(
                    layer_a.time_window.start_ms,
                    layer_a.time_window.end_ms,
                    layer_b.time_window.start_ms,
                    layer_b.time_window.end_ms,
                    compiled_graph.total_duration_ms,
                ):
                    issues.append(
                        LinterIssue(
                            rule_id="R13_OVERLAY_Z_COLLISION",
                            severity="WARN",
                            layer_id=layer_b.id,
                            message=(
                                f"Opaque layers '{layer_a.id}' and '{layer_b.id}' overlap "
                                f"in space and time at identical z_index={layer_a.z_index}."
                            ),
                        )
                    )

    def _check_scene_content(
        self, spec: ProjectSpecV1, issues: list[LinterIssue], *, live_run: bool = False
    ) -> None:
        """R23: list-type scenes without their content would render template sample data."""
        for beat_label, beat in _iter_all_beats(spec):
            missing = missing_scene_content(beat.scene_type, beat.scene_props)
            if missing is None:
                continue
            issues.append(
                LinterIssue(
                    rule_id="R23_SCENE_CONTENT_MISSING",
                    severity="ERROR" if live_run else "WARN",
                    beat_id=beat_label,
                    message=(
                        f"Beat '{beat_label}' uses scene '{beat.scene_type}' without {missing}, so "
                        "it would show the template's sample content. Add "
                        f"{SCENE_CONTENT_HINTS.get(beat.scene_type, missing)}, or use scene_type "
                        "kinetic_typo for a text-only beat."
                    ),
                )
            )

    def _check_project_and_audio_rules(
        self,
        spec: ProjectSpecV1,
        total_duration_ms: int,
        total_tts_chars: int,
        issues: list[LinterIssue],
        *,
        live_run: bool = False,
    ) -> None:
        """Evaluate project duration, disclosure, credit, and voice rules (R03/R11/R12/R14/R15)."""
        effective_max_total_duration_ms, effective_max_chars_per_request, _, _ = (
            self._effective_format_limits(spec)
        )
        profile_label = (
            "longform" if spec.project_meta.format_profile == "longform" else "Shorts"
        )

        # R03: Total duration hard cap (Shorts 3 min = 180,000ms; longform 30 min = 1,800,000ms)
        if total_duration_ms > effective_max_total_duration_ms:
            issues.append(
                LinterIssue(
                    rule_id="R03_TOTAL_DURATION_CAP",
                    severity="ERROR",
                    message=(
                        f"Total duration {total_duration_ms}ms exceeds {profile_label} hard cap "
                        f"{effective_max_total_duration_ms}ms."
                    ),
                )
            )

        # R11: YouTube synthetic media disclosure studio confirmation gate
        if (
            spec.disclosure.requires_youtube_synthetic_label()
            and not spec.disclosure.studio_disclosure_confirmed
        ):
            issues.append(
                LinterIssue(
                    rule_id="R11_SYNTHETIC_DISCLOSURE_GATE",
                    severity="ERROR" if live_run else "WARN",
                    message=(
                        "Project requires YouTube synthetic media label, but "
                        "disclosure.studio_disclosure_confirmed is False. "
                        "Set disclosure.studio_disclosure_confirmed=true after confirming "
                        "YouTube synthetic-media disclosure."
                    ),
                )
            )

        # R12: Per-block TTS character budget parity with ledger.reserve() + total budget cap
        block_char_budgets = compute_tts_block_char_budgets(spec)
        per_block_cap = self.max_chars_per_request
        for block_label, block_chars in block_char_budgets:
            if block_chars > per_block_cap:
                issues.append(
                    LinterIssue(
                        rule_id="R12_CHAR_BUDGET_CAP",
                        severity="ERROR",
                        beat_id=block_label,
                        message=(
                            f"TTS audio {block_label} billable character count {block_chars} "
                            f"exceeds per-request max_chars_per_request={per_block_cap}."
                        ),
                    )
                )

        if total_tts_chars > effective_max_chars_per_request:
            issues.append(
                LinterIssue(
                    rule_id="R12_CHAR_BUDGET_CAP",
                    severity="ERROR",
                    message=(
                        f"Total TTS character count {total_tts_chars} exceeds "
                        f"max_chars_per_request={effective_max_chars_per_request}."
                    ),
                )
            )

        # R14: Persian TTS model support guard & ElevenLabs v3/v4 SSML trap guard
        norm_model_id = spec.audio_config.model_id.strip().lower()
        if (
            spec.project_meta.lang.strip().lower() == "fa"
            and norm_model_id in self.unsupported_persian_models
        ):
            issues.append(
                LinterIssue(
                    rule_id="R14_PERSIAN_MODEL_SUPPORT",
                    severity="ERROR",
                    message=(
                        f"TTS model '{spec.audio_config.model_id}' does not support Persian (fa); "
                        "use eleven_v4, eleven_v4_turbo, or eleven_v3."
                    ),
                )
            )
        if norm_model_id.startswith(("eleven_v3", "eleven_v4")) or norm_model_id == "hybrid_v4":
            for beat_label, beat in _iter_all_beats(spec):
                if _UNSUPPORTED_V3_V4_SSML_RE.search(beat.tts_text):
                    issues.append(
                        LinterIssue(
                            rule_id="R14_PERSIAN_MODEL_SUPPORT",
                            severity="ERROR",
                            beat_id=beat_label,
                            message=(
                                f"Beat '{beat_label}' tts_text uses SSML <break>/<phoneme> tags "
                                f"unsupported by '{spec.audio_config.model_id}'; "
                                "use punctuation pauses or [audio tags] / inline /IPA/."
                            ),
                        )
                    )

        # R15: Legacy / empty cloud voice guard
        provider = spec.audio_config.voice_provider.strip().lower()
        voice_id = spec.audio_config.voice_id.strip()
        if provider not in self.local_voice_providers:
            if not voice_id:
                issues.append(
                    LinterIssue(
                        rule_id="R15_LEGACY_VOICE_EXPIRY",
                        severity="WARN",
                        message=(
                            f"Cloud voice provider '{spec.audio_config.voice_provider}' "
                            "has an empty voice_id."
                        ),
                    )
                )
            elif voice_id in self.legacy_voice_ids or voice_id.startswith("legacy_"):
                issues.append(
                    LinterIssue(
                        rule_id="R15_LEGACY_VOICE_EXPIRY",
                        severity="WARN",
                        message=(
                            f"Voice ID '{voice_id}' is a legacy default voice subject to expiry."
                        ),
                    )
                )

    def _check_continuity_and_pacing_rules(
        self,
        spec: ProjectSpecV1,
        issues: list[LinterIssue],
        *,
        render_profile: RenderProfileSpec | None = None,
        explicit_rp_overrides: dict[str, Any] | None = None,
    ) -> None:
        """Evaluate v2.1 pre-TTS continuity & pacing warnings: R19 and R20."""
        has_declared_assets, declared_assets = _extract_declared_project_assets(spec)
        eff_profile = render_profile or RenderProfileSpec()
        overrides = explicit_rp_overrides or {}
        explicit_char_cont: bool | None = (
            bool(overrides["character_continuity"])
            if "character_continuity" in overrides
            else None
        )

        # R19 (a): Image-dependent scene asset reference & asset bible continuity
        for beat_label, beat in _iter_all_beats(spec):
            if beat.scene_type not in _IMAGE_DEPENDENT_SCENE_TYPES:
                continue

            prop_sources: list[tuple[str, dict[str, Any]]] = [("scene_props", beat.scene_props)]
            raw_panels = beat.scene_props.get("panels")
            if isinstance(raw_panels, list):
                for panel_idx, panel in enumerate(raw_panels):
                    if isinstance(panel, dict):
                        prop_sources.append((f"panels[{panel_idx}]", panel))

            for source_label, mapping in prop_sources:
                for key in _ASSET_REF_PROP_KEYS:
                    if key not in mapping:
                        continue
                    raw_ref = mapping[key]
                    if not isinstance(raw_ref, str) or not raw_ref.strip():
                        issues.append(
                            LinterIssue(
                                rule_id="R19_CONTINUITY_BIBLE",
                                severity="WARN",
                                beat_id=beat_label,
                                message=(
                                    f"Scene '{beat_label}' ({beat.scene_type}) has missing/empty "
                                    f"{source_label}.{key}; bind an asset ID before TTS/render."
                                ),
                            )
                        )
                        continue

                    cleaned_ref = raw_ref.strip()
                    norm_ref = _normalize_asset_ref(cleaned_ref)
                    if (
                        has_declared_assets
                        and cleaned_ref not in declared_assets
                        and norm_ref not in declared_assets
                    ):
                        issues.append(
                            LinterIssue(
                                rule_id="R19_CONTINUITY_BIBLE",
                                severity="WARN",
                                beat_id=beat_label,
                                message=(
                                    f"Scene '{beat_label}' ({beat.scene_type}) references "
                                    f"undeclared {source_label}.{key}='{cleaned_ref}' missing "
                                    "from assets."
                                ),
                            )
                        )

            if has_declared_assets:
                for ref in beat.asset_refs:
                    cleaned_ref = ref.strip()
                    if (
                        cleaned_ref
                        and cleaned_ref not in declared_assets
                        and _normalize_asset_ref(cleaned_ref) not in declared_assets
                    ):
                        issues.append(
                            LinterIssue(
                                rule_id="R19_CONTINUITY_BIBLE",
                                severity="WARN",
                                beat_id=beat_label,
                                message=(
                                    f"Scene '{beat_label}' ({beat.scene_type}) references "
                                    f"undeclared asset_ref '{cleaned_ref}' not found in "
                                    "project assets."
                                ),
                            )
                        )

        # R19 (b): Character speaker name continuity driven by render_profile.character_continuity
        canonical_speakers: dict[str, dict[str, list[str]]] = {}
        for beat_label, beat in _iter_all_beats(spec):
            speaker_entries: list[tuple[str, Any]] = []
            for key in ("speaker", "speaker_name"):
                if key in beat.scene_props:
                    speaker_entries.append((key, beat.scene_props[key]))
            raw_panels = beat.scene_props.get("panels")
            if isinstance(raw_panels, list):
                for panel_idx, panel in enumerate(raw_panels):
                    if isinstance(panel, dict) and "speaker" in panel:
                        speaker_entries.append((f"panels[{panel_idx}].speaker", panel["speaker"]))

            if not speaker_entries and beat.speaker_id != "narrator":
                speaker_entries.append(("speaker_id", beat.speaker_id))

            if not eff_profile.should_check_character_continuity(
                has_speaker_props=bool(speaker_entries),
                explicit_override=explicit_char_cont,
            ):
                continue

            for label_path, raw_speaker in speaker_entries:
                if not isinstance(raw_speaker, str) or not raw_speaker.strip():
                    issues.append(
                        LinterIssue(
                            rule_id="R19_CONTINUITY_BIBLE",
                            severity="WARN",
                            beat_id=beat_label,
                            message=(
                                f"Scene '{beat_label}' ({beat.scene_type}) has a blank speaker "
                                f"label at {label_path}; specify a consistent character name."
                            ),
                        )
                    )
                    continue

                if raw_speaker != raw_speaker.strip():
                    issues.append(
                        LinterIssue(
                            rule_id="R19_CONTINUITY_BIBLE",
                            severity="WARN",
                            beat_id=beat_label,
                            message=(
                                f"Scene '{beat_label}' ({beat.scene_type}) has untrimmed "
                                f"whitespace in speaker label {raw_speaker!r} at {label_path}."
                            ),
                        )
                    )

                trimmed = raw_speaker.strip()
                canonical = re.sub(
                    r"[\s\u200c]+", " ", normalize_persian(trimmed)
                ).strip().casefold()
                variants = canonical_speakers.setdefault(canonical, {})
                variants.setdefault(trimmed, []).append(beat_label)

        for variants in canonical_speakers.values():
            if len(variants) <= 1:
                continue
            affected_scene_ids = sorted(
                {scene_id for scene_ids in variants.values() for scene_id in scene_ids}
            )
            spellings = ", ".join(repr(name) for name in sorted(variants))
            issues.append(
                LinterIssue(
                    rule_id="R19_CONTINUITY_BIBLE",
                    severity="WARN",
                    beat_id=affected_scene_ids[0],
                    message=(
                        f"Inconsistent character speaker spelling across scenes "
                        f"{', '.join(affected_scene_ids)}: {spellings} "
                        "(normalize Persian Kaf/Yeh, ZWNJ, and naming across scenes)."
                    ),
                )
            )

        # R20: Scene variety monotony (>=4 identical scene_type) & long 9:16 short shots (>12s)
        main_monotonous_type: str | None = None
        if len(spec.beats) >= 4:
            scene_types = {beat.scene_type for beat in spec.beats}
            if len(scene_types) == 1:
                only_type = next(iter(scene_types))
                main_monotonous_type = only_type
                issues.append(
                    LinterIssue(
                        rule_id="R20_SCENE_VARIETY_PACING",
                        severity="WARN",
                        message=(
                            f"All {len(spec.beats)} scenes use the exact same scene_type "
                            f"'{only_type}'; mix at least 2 visual scene types (e.g., "
                            "kinetic_typo, photo_kenburns, split_compare) to protect retention."
                        ),
                    )
                )

        ordered_beats = _sorted_beats(spec.beats)
        non_hook_beats = [b for b in ordered_beats if not b.is_hook]
        for v_idx, variant in enumerate(spec.hook_variants):
            if not variant:
                continue
            ordered_variant = _sorted_beats(variant)
            candidate_beats = [*ordered_variant, *non_hook_beats]
            if len(candidate_beats) >= 4:
                variant_types = {beat.scene_type for beat in candidate_beats}
                if len(variant_types) == 1:
                    only_type = next(iter(variant_types))
                    if only_type != main_monotonous_type:
                        issues.append(
                            LinterIssue(
                                rule_id="R20_SCENE_VARIETY_PACING",
                                severity="WARN",
                                beat_id=f"hook_variant[{v_idx}].{ordered_variant[0].id}",
                                message=(
                                    f"Hook variant {v_idx} produces {len(candidate_beats)} scenes "
                                    f"all using the exact same scene_type '{only_type}'; mix at "
                                    "least 2 visual scene types to protect retention."
                                ),
                            )
                        )

        if (
            spec.project_meta.aspect_ratio == "9:16"
            and spec.project_meta.format_profile == "shorts"
        ):
            for beat_label, beat in _iter_all_beats(spec):
                if beat.target_duration_ms > _SHORT_MAX_SCENE_DURATION_MS:
                    issues.append(
                        LinterIssue(
                            rule_id="R20_SCENE_VARIETY_PACING",
                            severity="WARN",
                            beat_id=beat_label,
                            message=(
                                f"Scene '{beat_label}' lasts "
                                f"{beat.target_duration_ms / 1000.0:.1f}s "
                                "(> 12.0s) without a beat/cut change in a 9:16 vertical short; "
                                "split into shorter 2-4s beats or insert a visual cut."
                            ),
                        )
                    )

    def lint(
        self,
        spec: ProjectSpecV1,
        graph: CompositionGraphV1 | None = None,
        *,
        brand_kit: BrandKitSpec | None = None,
        ad_campaign: AdCampaignSpec | None = None,
        safe_zones_path: Path | None = None,
        config_dir: Path | None = None,
        now: datetime | None = None,
        live_run: bool = False,
        enforce_commercial_licenses: bool = True,
    ) -> QAReportV1:
        """Evaluate all linter rules against ProjectSpecV1 and its CompositionGraphV1."""
        effective_spec = resolve_effective_spec(spec, brand_kit) if brand_kit is not None else spec
        compiled_graph = graph
        if compiled_graph is None:
            compiled_graph = CompositionGraphBuilder().compile(
                effective_spec,
                brand_kit=brand_kit,
                ad_campaign=ad_campaign,
                safe_zones_path=safe_zones_path,
                now=now,
            )

        issues: list[LinterIssue] = []
        total_duration_ms = effective_spec.total_target_duration_ms()
        ordered_effective_beats = _sorted_beats(effective_spec.beats)
        total_tts_chars = sum(len(beat.tts_text) for beat in ordered_effective_beats)
        effective_config_dir = Path(config_dir) if config_dir is not None else self.config_dir
        raw_theme_pack_id = (
            effective_spec.extensions.get("theme_pack")
            or effective_spec.project_meta.style_pack_id
            or DEFAULT_STYLE_PACK_ID
        )
        theme_pack_id = str(raw_theme_pack_id).strip() or DEFAULT_STYLE_PACK_ID
        try:
            theme_pack = resolve_theme_tokens(theme_pack_id, config_dir=effective_config_dir)
        except Exception:
            theme_pack = None
        render_profile, explicit_rp_overrides = resolve_project_render_profile(
            effective_spec,
            theme_pack=theme_pack,
            config_dir=effective_config_dir,
        )

        self._check_hook_durations(effective_spec, issues)
        max_caption_cps = self._check_beat_rules(
            effective_spec,
            issues,
            enforce_commercial_licenses=enforce_commercial_licenses,
            render_profile=render_profile,
            explicit_rp_overrides=explicit_rp_overrides,
        )
        self._check_graph_rules(effective_spec, compiled_graph, issues)
        self._check_project_and_audio_rules(
            effective_spec, total_duration_ms, total_tts_chars, issues, live_run=live_run
        )
        self._check_continuity_and_pacing_rules(
            effective_spec,
            issues,
            render_profile=render_profile,
            explicit_rp_overrides=explicit_rp_overrides,
        )
        self._check_scene_content(effective_spec, issues, live_run=live_run)

        error_count = sum(1 for issue in issues if issue.severity == "ERROR")
        warn_count = sum(1 for issue in issues if issue.severity == "WARN")
        info_count = sum(1 for issue in issues if issue.severity == "INFO")

        project_tone_id = _extract_project_tone_id(effective_spec)
        combined_spoken = "\n".join(
            (beat.tts_text if beat.tts_text.strip() else beat.display_text)
            for beat in effective_spec.beats
        )
        estimated_duration_ms = (
            estimate_tone_duration_ms(combined_spoken, tone_id=project_tone_id)
            if project_tone_id and project_tone_id in PERSIAN_TONE_PRESETS
            else estimate_persian_duration_ms(combined_spoken)
        )
        metrics: dict[str, Any] = {
            "total_duration_ms": total_duration_ms,
            "beat_count": len(effective_spec.beats),
            "total_tts_chars": total_tts_chars,
            "total_display_chars": sum(len(beat.display_text) for beat in effective_spec.beats),
            "estimated_persian_duration_ms": estimated_duration_ms,
            "max_caption_cps": round(max_caption_cps, 2),
            "layer_count": len(compiled_graph.layers),
            "auto_paid_placement_triggered": compiled_graph.auto_paid_placement_triggered,
            "info_count": info_count,
            "rules_evaluated": 18,
        }

        return QAReportV1(
            project_id=effective_spec.project_meta.id,
            passed=error_count == 0,
            error_count=error_count,
            warn_count=warn_count,
            issues=issues,
            metrics=metrics,
        )
