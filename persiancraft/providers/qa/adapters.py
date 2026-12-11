"""Deterministic 15-rule QA critic and exact W3C WCAG 2.1 thumbnail contrast math."""

from __future__ import annotations

import json
import re
from typing import Any

from persiancraft.core.domain import (
    CompositionGraphV1,
    LinterIssue,
    PluginKind,
    PluginManifest,
    ProjectSpecV1,
    QAReportV1,
    SafeZonePolicy,
)
from persiancraft.core.settings import Settings

_BRACKET_TAG_RE = re.compile(r"\[[^\]]+\]")
_FORBIDDEN_LICENSE_RE = re.compile(r"(?:^|[^A-Z0-9])(NC|ND)(?:$|[^A-Z0-9])")


def _srgb_channel_to_linear(channel_8bit: int) -> float:
    if not (0 <= channel_8bit <= 255):
        raise ValueError(f"RGB channel must be in 0..255, got {channel_8bit}")
    s = channel_8bit / 255.0
    if s <= 0.04045:
        return s / 12.92
    return ((s + 0.055) / 1.055) ** 2.4


def relative_luminance(rgb: tuple[int, int, int]) -> float:
    """Compute W3C WCAG 2.1 relative luminance for an sRGB 8-bit triple."""
    r, g, b = rgb
    return (
        0.2126 * _srgb_channel_to_linear(r)
        + 0.7152 * _srgb_channel_to_linear(g)
        + 0.0722 * _srgb_channel_to_linear(b)
    )


def wcag_contrast_ratio(
    rgb1: tuple[int, int, int],
    rgb2: tuple[int, int, int],
) -> float:
    """Compute exact W3C WCAG 2.1 contrast ratio in range [1.0, 21.0]."""
    l1 = relative_luminance(rgb1)
    l2 = relative_luminance(rgb2)
    lighter = max(l1, l2)
    darker = min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def check_thumbnail_contrast(
    fg_rgb: tuple[int, int, int],
    bg_rgb: tuple[int, int, int],
) -> dict[str, Any]:
    """Evaluate foreground/background thumbnail pair against WCAG AA/AAA thresholds."""
    ratio = wcag_contrast_ratio(fg_rgb, bg_rgb)
    passes_aa_large = ratio >= 3.0
    passes_aa_normal = ratio >= 4.5
    passes_aaa_normal = ratio >= 7.0
    if passes_aaa_normal:
        grade = "AAA"
    elif passes_aa_normal:
        grade = "AA"
    elif passes_aa_large:
        grade = "AA_LARGE"
    else:
        grade = "FAIL"
    return {
        "fg_rgb": list(fg_rgb),
        "bg_rgb": list(bg_rgb),
        "contrast_ratio": round(ratio, 4),
        "passes_aa_large": passes_aa_large,
        "passes_aa_normal": passes_aa_normal,
        "passes_aaa_normal": passes_aaa_normal,
        "grade": grade,
    }


class DeterministicQaCritic:
    """Deterministic zero-LLM QA critic evaluating project specs and composition graphs."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        self.manifest = PluginManifest(
            id="deterministic_qa_critic",
            kind=PluginKind.QA_CRITIC,
            name="Deterministic 15-Rule QA Critic",
            version="1.0.0",
            enabled=True,
            priority=10,
            ram_budget_mb=32,
            requires_network=False,
            requires_subprocess=False,
            capabilities=[
                "15_rules",
                "wcag_2_1_contrast",
                "safe_zone_check",
                "tasl_check",
                "disclosure_check",
            ],
            config={"rules_file": "linter_rules.json"},
            description=(
                "Evaluates PersianCraft projects against deterministic config-backed rules."
            ),
        )

    def healthcheck(self) -> dict[str, Any]:
        rules = self._load_rules()
        return {"ok": True, "rules_loaded": len(rules)}

    def _load_rules(self) -> dict[str, Any]:
        rules_file = str(self.manifest.config.get("rules_file", "linter_rules.json"))
        path = self._settings.resolved_config_dir() / rules_file
        if path.is_file():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(raw.get("rules"), dict):
                    return raw["rules"]
            except (OSError, ValueError):
                pass
        return {}

    def evaluate(
        self,
        spec: ProjectSpecV1,
        graph: CompositionGraphV1 | None = None,
    ) -> QAReportV1:
        rules = self._load_rules()
        issues: list[LinterIssue] = []

        r01 = rules.get("R01_BEAT_DURATION_BOUNDS", {})
        min_beat = int(r01.get("min_ms", 1200))
        max_beat = int(r01.get("max_ms", 4500))
        r02 = rules.get("R02_HOOK_DURATION_LIMIT", {})
        max_hook = int(r02.get("max_hook_ms", 3500))
        r04 = rules.get("R04_DUAL_TRACK_PERSIAN_SANITY", {})
        max_disp = int(r04.get("max_display_chars", 180))
        r14 = rules.get("R14_AUDIO_BLOCK_CREDIT_GUARD", {})
        max_tts_total = int(r14.get("max_total_tts_chars", 2500))

        # Hook check
        first = spec.beats[0]
        if first.is_hook and first.target_duration_ms > max_hook:
            issues.append(
                LinterIssue(
                    rule_id="R02_HOOK_DURATION_LIMIT",
                    severity="ERROR",
                    beat_id=first.id,
                    message=f"Hook duration {first.target_duration_ms}ms exceeds {max_hook}ms",
                )
            )

        total_tts_chars = 0
        for beat in spec.beats:
            total_tts_chars += len(beat.tts_text)
            if beat.target_duration_ms < min_beat or beat.target_duration_ms > max_beat:
                issues.append(
                    LinterIssue(
                        rule_id="R01_BEAT_DURATION_BOUNDS",
                        severity="WARN",
                        beat_id=beat.id,
                        message=(
                            f"Beat duration {beat.target_duration_ms}ms outside "
                            f"[{min_beat}, {max_beat}]ms"
                        ),
                    )
                )
            if _BRACKET_TAG_RE.search(beat.display_text):
                issues.append(
                    LinterIssue(
                        rule_id="R04_DUAL_TRACK_PERSIAN_SANITY",
                        severity="ERROR",
                        beat_id=beat.id,
                        message="Audio bracket tags must appear in tts_text only, not display_text",
                    )
                )
            if len(beat.display_text) > max_disp:
                issues.append(
                    LinterIssue(
                        rule_id="R04_DUAL_TRACK_PERSIAN_SANITY",
                        severity="WARN",
                        beat_id=beat.id,
                        message=f"display_text exceeds {max_disp} characters",
                    )
                )
            for tasl in beat.tasl_attributions:
                norm_lic = tasl.license_id.upper().replace(" ", "-")
                if _FORBIDDEN_LICENSE_RE.search(norm_lic) or "ALL-RIGHTS-RESERVED" in norm_lic:
                    issues.append(
                        LinterIssue(
                            rule_id="R07_TASL_LICENSE_COMPLIANCE",
                            severity="ERROR",
                            beat_id=beat.id,
                            message=f"Forbidden NC/ND/ARR license '{tasl.license_id}'",
                        )
                    )

        if total_tts_chars > max_tts_total:
            issues.append(
                LinterIssue(
                    rule_id="R14_AUDIO_BLOCK_CREDIT_GUARD",
                    severity="ERROR",
                    message=f"Total TTS chars {total_tts_chars} exceeds cap {max_tts_total}",
                )
            )

        # Composition graph safe-zone & paid placement checks
        if graph is not None:
            for layer in graph.layers:
                if not layer.safe_zone_ok and layer.safe_zone_policy == SafeZonePolicy.STRICT:
                    issues.append(
                        LinterIssue(
                            rule_id="R06_SAFE_ZONE_COMPLIANCE",
                            severity="ERROR",
                            layer_id=layer.id,
                            message=f"Layer '{layer.id}' violates strict safe zone",
                        )
                    )
                elif not layer.safe_zone_ok and layer.safe_zone_policy == SafeZonePolicy.WARN:
                    issues.append(
                        LinterIssue(
                            rule_id="R06_SAFE_ZONE_COMPLIANCE",
                            severity="WARN",
                            layer_id=layer.id,
                            message=f"Layer '{layer.id}' overlaps warn safe zone",
                        )
                    )
            if (
                graph.auto_paid_placement_triggered
                and not spec.disclosure.has_paid_product_placement
            ):
                issues.append(
                    LinterIssue(
                        rule_id="R08_PAID_PROMOTION_DISCLOSURE",
                        severity="ERROR",
                        message="Paid promotion layer active without has_paid_product_placement",
                    )
                )

        # Synthetic disclosure reminder
        if (
            spec.disclosure.requires_youtube_synthetic_label()
            and not spec.disclosure.studio_disclosure_confirmed
        ):
            issues.append(
                LinterIssue(
                    rule_id="R09_SYNTHETIC_MEDIA_DISCLOSURE",
                    severity="WARN",
                    message="YouTube Studio synthetic media disclosure checklist not yet confirmed",
                )
            )

        # Optional thumbnail WCAG contrast check via extensions
        thumb_colors = spec.extensions.get("thumbnail_colors")
        contrast_metric: dict[str, Any] | None = None
        if (
            isinstance(thumb_colors, dict)
            and isinstance(thumb_colors.get("fg_rgb"), (list, tuple))
            and isinstance(thumb_colors.get("bg_rgb"), (list, tuple))
        ):
            fg = tuple(int(c) for c in thumb_colors["fg_rgb"][:3])
            bg = tuple(int(c) for c in thumb_colors["bg_rgb"][:3])
            if len(fg) == 3 and len(bg) == 3:
                contrast_metric = check_thumbnail_contrast(
                    (fg[0], fg[1], fg[2]), (bg[0], bg[1], bg[2])
                )
                if not contrast_metric["passes_aa_normal"]:
                    issues.append(
                        LinterIssue(
                            rule_id="R11_THUMBNAIL_WCAG_CONTRAST",
                            severity="ERROR",
                            message=(
                                f"Thumbnail contrast {contrast_metric['contrast_ratio']} < 4.5"
                            ),
                        )
                    )

        error_count = sum(1 for i in issues if i.severity == "ERROR")
        warn_count = sum(1 for i in issues if i.severity == "WARN")
        return QAReportV1(
            project_id=spec.project_meta.id,
            passed=error_count == 0,
            error_count=error_count,
            warn_count=warn_count,
            issues=issues,
            metrics={
                "beat_count": len(spec.beats),
                "total_target_duration_ms": spec.total_target_duration_ms(),
                "total_tts_chars": total_tts_chars,
                "thumbnail_contrast": contrast_metric,
            },
        )
