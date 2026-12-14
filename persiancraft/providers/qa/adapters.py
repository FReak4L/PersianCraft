"""Deterministic 16-rule QA critic (delegated to ProjectLinter) and W3C WCAG 2.1 contrast math."""

from __future__ import annotations

import json
from typing import Any

from persiancraft.compositor.linter import ProjectLinter
from persiancraft.core.domain import (
    CompositionGraphV1,
    LinterIssue,
    PluginKind,
    PluginManifest,
    ProjectSpecV1,
    QAReportV1,
)
from persiancraft.core.settings import Settings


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
    """Deterministic zero-LLM QA critic delegating directly to the 16-rule ProjectLinter."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        self.manifest = PluginManifest(
            id="deterministic_qa_critic",
            kind=PluginKind.QA_CRITIC,
            name="Deterministic 16-Rule QA Critic",
            version="1.0.0",
            enabled=True,
            priority=10,
            ram_budget_mb=32,
            requires_network=False,
            requires_subprocess=False,
            capabilities=[
                "16_rules",
                "wcag_2_1_contrast",
                "safe_zone_check",
                "tasl_check",
                "disclosure_check",
            ],
            config={"rules_file": "linter_rules.json"},
            description=(
                "Delegates directly to ProjectLinter for a single unified 16-rule QA authority."
            ),
        )

    def healthcheck(self) -> dict[str, Any]:
        raw = self._load_rules()
        raw_rules = raw.get("rules")
        nested: dict[str, Any] = raw_rules if isinstance(raw_rules, dict) else raw
        return {"ok": True, "rules_loaded": len(nested)}

    def _load_rules(self) -> dict[str, Any]:
        rules_file = str(self.manifest.config.get("rules_file", "linter_rules.json"))
        config_dir = self._settings.resolved_config_dir().resolve()
        resolved = (config_dir / rules_file).resolve()
        if not resolved.is_relative_to(config_dir):
            raise ValueError(f"rules_file escapes config directory: '{rules_file}'")
        if resolved.is_file():
            try:
                raw = json.loads(resolved.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    return raw
            except (OSError, ValueError):
                pass
        return {}

    def evaluate(
        self,
        spec: ProjectSpecV1,
        graph: CompositionGraphV1 | None = None,
    ) -> QAReportV1:
        """Delegate 16 core rules directly to ProjectLinter, plus optional WCAG thumbnail check."""
        raw_rules = self._load_rules()
        config_dir = self._settings.resolved_config_dir()
        report = ProjectLinter(rules=raw_rules, config_dir=config_dir).lint(
            spec,
            graph=graph,
            config_dir=config_dir,
        )

        thumb_colors = spec.extensions.get("thumbnail_colors")
        if not (
            isinstance(thumb_colors, dict)
            and isinstance(thumb_colors.get("fg_rgb"), (list, tuple))
            and isinstance(thumb_colors.get("bg_rgb"), (list, tuple))
        ):
            return report

        fg = tuple(int(c) for c in thumb_colors["fg_rgb"][:3])
        bg = tuple(int(c) for c in thumb_colors["bg_rgb"][:3])
        if len(fg) != 3 or len(bg) != 3:
            return report

        nested = raw_rules.get("rules") if isinstance(raw_rules.get("rules"), dict) else raw_rules
        r11 = nested.get("R11_THUMBNAIL_WCAG_CONTRAST", {}) if isinstance(nested, dict) else {}
        min_ratio = float(r11.get("min_ratio_normal", 4.5)) if isinstance(r11, dict) else 4.5

        contrast_metric = check_thumbnail_contrast((fg[0], fg[1], fg[2]), (bg[0], bg[1], bg[2]))
        issues = list(report.issues)
        if contrast_metric["contrast_ratio"] < min_ratio:
            issues.append(
                LinterIssue(
                    rule_id="R11_THUMBNAIL_WCAG_CONTRAST",
                    severity="ERROR",
                    message=(
                        f"Thumbnail contrast {contrast_metric['contrast_ratio']} < {min_ratio:g}"
                    ),
                )
            )

        error_count = sum(1 for item in issues if item.severity == "ERROR")
        warn_count = sum(1 for item in issues if item.severity == "WARN")
        metrics = dict(report.metrics)
        metrics["thumbnail_contrast"] = contrast_metric
        return QAReportV1(
            project_id=report.project_id,
            passed=error_count == 0,
            error_count=error_count,
            warn_count=warn_count,
            issues=issues,
            metrics=metrics,
        )
