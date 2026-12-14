"""Multi-platform publish sheets for Shorts, Reels, TikTok, Aparat, and Telegram."""

from __future__ import annotations

from typing import Any

from persiancraft.core.domain import (
    EU_AI_ACT_ART50_ENFORCEABLE_DATE,
    CompositionGraphV1,
    PluginKind,
    PluginManifest,
    ProjectSpecV1,
    VoiceProvenance,
)
from persiancraft.core.plugins import PluginRegistry

_YT_TITLE_MAX = 100
_YT_DESC_MAX = 5000
_REELS_CAPTION_MAX = 2200
_TIKTOK_CAPTION_MAX = 2200
_APARAT_TITLE_MAX = 100
_APARAT_DESC_MAX = 3000
_APARAT_MAX_TAGS = 10
_TELEGRAM_CAPTION_MAX = 1024
_YOUTUBE_STUDIO_UPLOAD_DEEP_LINK = "https://studio.youtube.com/channel/UC/videos/upload?d=ud"

_ZWNJ = "\u200c"
_PUBLISH_SHEET_CAPABILITIES: frozenset[str] = frozenset({"publish_sheet", "youtube_shorts"})


def resolve_publish_sheet_exporter(registry: PluginRegistry) -> Any | None:
    """Return the first enabled EXPORT plugin supporting social publish sheets, or None.

    Walks ``registry.resolve_chain(PluginKind.EXPORT)`` and requires ``publish_sheet`` or
    ``youtube_shorts`` capability plus ``build_export_manifest``.
    """
    for plugin in registry.resolve_chain(PluginKind.EXPORT):
        capabilities = getattr(plugin.manifest, "capabilities", ())
        if any(cap in _PUBLISH_SHEET_CAPABILITIES for cap in capabilities) and callable(
            getattr(plugin, "build_export_manifest", None)
        ):
            return plugin
    return None


def _truncate_persian_caption(
    text: str,
    max_chars: int = _TELEGRAM_CAPTION_MAX,
) -> tuple[str, bool]:
    """Truncate text to <= max_chars at a word boundary without splitting Persian ZWNJ words."""
    if max_chars < 1:
        raise ValueError("max_chars must be >= 1")
    if len(text) <= max_chars:
        return text, False
    if max_chars == 1:
        return "…", True

    limit = max_chars - 1
    prefix = text[:limit]

    if text[limit].isspace():
        candidate = prefix.rstrip().rstrip(_ZWNJ)
        if candidate:
            return f"{candidate}…", True

    last_ws = -1
    for idx in range(len(prefix) - 1, -1, -1):
        if prefix[idx].isspace():
            last_ws = idx
            break

    if last_ws > 0:
        candidate = prefix[:last_ws].rstrip().rstrip(_ZWNJ)
        if candidate:
            return f"{candidate}…", True

    # No whitespace boundary available; avoid splitting directly across a ZWNJ join.
    cut = limit
    if cut > 0 and (text[cut] == _ZWNJ or prefix[cut - 1] == _ZWNJ):
        zwnj_idx = prefix.rfind(_ZWNJ)
        if zwnj_idx > 0:
            cut = zwnj_idx
    hard = prefix[:cut].rstrip().rstrip(_ZWNJ)
    if not hard:
        hard = prefix[:limit]
    return f"{hard}…", True


class MultiPlatformExportProvider:
    """Generates compliant export manifests for Shorts, Reels, TikTok, Aparat, and Telegram."""

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="multi_platform_export",
            kind=PluginKind.EXPORT,
            name="Multi-Platform Shorts/Reels/TikTok/Aparat/Telegram Export Provider",
            version="1.1.0",
            enabled=True,
            priority=10,
            ram_budget_mb=32,
            requires_network=False,
            requires_subprocess=False,
            capabilities=[
                "publish_sheet",
                "youtube_shorts",
                "instagram_reels",
                "tiktok",
                "aparat",
                "telegram_channel",
                "paid_product_placement",
                "synthetic_disclosure_checklist",
            ],
            config={"youtube_default_privacy": "private"},
            description=(
                "Builds upload-safe private YT Shorts, Reels, TikTok, Aparat, and "
                "Telegram Channel publish sheets."
            ),
        )

    def healthcheck(self) -> dict[str, Any]:
        return {
            "ok": True,
            "platforms": [
                "youtube_shorts",
                "instagram_reels",
                "tiktok",
                "aparat",
                "telegram_channel",
            ],
            "youtube_default_privacy": "private",
        }

    def build_export_manifest(
        self,
        spec: ProjectSpecV1,
        graph: CompositionGraphV1,
    ) -> dict[str, Any]:
        paid_placement = bool(
            spec.disclosure.has_paid_product_placement or graph.auto_paid_placement_triggered
        )
        requires_synthetic = spec.disclosure.requires_youtube_synthetic_label()

        title = spec.project_meta.title.strip()
        summary_lines = [b.display_text.strip() for b in spec.beats[:3] if b.display_text.strip()]
        base_description = "\n".join(summary_lines) or title

        yt_checklist: list[str] = [
            "Upload video as privacyStatus='private' and verify audio/caption sync.",
        ]
        if paid_placement:
            yt_checklist.append(
                "Verify 'Paid promotion' / hasPaidProductPlacement flag is enabled in YT Studio."
            )
        if requires_synthetic:
            yt_checklist.append(
                "MANDATORY: Open YouTube Studio and enable 'Altered or synthetic content' "
                "disclosure before switching visibility from private to public."
            )

        yt_title_valid = 0 < len(title) <= _YT_TITLE_MAX
        yt_desc_valid = len(base_description) <= _YT_DESC_MAX
        reels_caption = f"{title}\n\n{base_description}"
        reels_valid = len(reels_caption) <= _REELS_CAPTION_MAX
        tiktok_caption = f"{title} — {summary_lines[0]}" if summary_lines else title
        tiktok_valid = len(tiktok_caption) <= _TIKTOK_CAPTION_MAX

        aparat_title_valid = 0 < len(title) <= _APARAT_TITLE_MAX
        aparat_desc_valid = len(base_description) <= _APARAT_DESC_MAX

        raw_tg_caption = (
            f"{title}\n\n{base_description}"
            if base_description and base_description != title
            else title
        )
        tg_caption, tg_truncated = _truncate_persian_caption(
            raw_tg_caption,
            max_chars=_TELEGRAM_CAPTION_MAX,
        )
        telegram_caption_valid = 0 < len(tg_caption) <= _TELEGRAM_CAPTION_MAX

        youtube_shorts: dict[str, Any] = {
            "privacyStatus": "private",
            "hasPaidProductPlacement": paid_placement,
            "title": title,
            "title_char_count": len(title),
            "title_max_chars": _YT_TITLE_MAX,
            "title_valid": yt_title_valid,
            "description": base_description,
            "description_char_count": len(base_description),
            "description_max_chars": _YT_DESC_MAX,
            "description_valid": yt_desc_valid,
            "requires_synthetic_disclosure": requires_synthetic,
            "studio_disclosure_confirmed": spec.disclosure.studio_disclosure_confirmed,
            "studio_deep_link": _YOUTUBE_STUDIO_UPLOAD_DEEP_LINK if requires_synthetic else None,
            "publish_checklist": yt_checklist,
            "api_v3_status_patch": {
                "privacyStatus": "private",
                "containsSyntheticMedia": requires_synthetic,
            },
            "api_v3_status_update_strategy": "read_modify_write",
            "api_v3_preserved_status_fields": [
                "privacyStatus",
                "embeddable",
                "publicStatsViewable",
                "license",
            ],
            "api_v3_paid_placement_details": {
                "hasPaidProductPlacement": paid_placement,
            },
            "contains_synthetic_media_write_only": True,
            "persist_disclosure_in_sqlite_required": True,
            "youtube_synthetic_media_submitted": (
                spec.disclosure.youtube_synthetic_media_submitted
            ),
        }

        c2pa_actions = spec.disclosure.build_c2pa_actions_assertion()
        primary_action = c2pa_actions["data"]["actions"][0]
        c2pa_policy: dict[str, Any] = {
            "inject_c2pa": bool(spec.disclosure.c2pa_explicit_opt_in),
            "exempt_from_mandatory_c2pa": not requires_synthetic,
            "spec_version": spec.disclosure.c2pa_spec_version,
            "actions_assertion": c2pa_actions,
            "digital_source_type": primary_action.get("digitalSourceType"),
            "irreversible_studio_warning": (
                "WARNING: Embedding C2PA metadata triggers an irreversible synthetic-media "
                "label in YouTube Studio even for exempt creator-clone or animation videos. "
                "Leave c2pa_explicit_opt_in=False unless explicitly opting in."
            ),
        }

        eu_enabled = bool(spec.disclosure.eu_ai_act_art50_enabled)
        eu_requires_marker = bool(
            eu_enabled
            and (
                requires_synthetic
                or spec.disclosure.voice_provenance == VoiceProvenance.OWN_CLONE
            )
        )
        eu_checklist: list[str] = []
        if eu_enabled:
            eu_checklist.append(
                f"EU AI Act Art. 50 (enforceable {EU_AI_ACT_ART50_ENFORCEABLE_DATE}): "
                "disclose AI-generated or manipulated audio/visual content clearly prior "
                "to EU publication."
            )
            if spec.disclosure.preserve_audio_provenance_watermark:
                eu_checklist.append(
                    "Preserve machine-readable audio provenance watermark without stripping."
                )
            if eu_requires_marker:
                eu_checklist.append(
                    "Attach visible or audible AI disclosure marker for synthetic/cloned voice."
                )

        eu_ai_act_art50: dict[str, Any] = {
            "enabled": eu_enabled,
            "enforceable_since": EU_AI_ACT_ART50_ENFORCEABLE_DATE,
            "requires_disclosure_marker": eu_requires_marker,
            "preserve_audio_provenance_watermark": bool(
                spec.disclosure.preserve_audio_provenance_watermark
            ),
            "compliance_checklist": eu_checklist,
        }

        instagram_reels: dict[str, Any] = {
            "caption": reels_caption,
            "caption_char_count": len(reels_caption),
            "caption_max_chars": _REELS_CAPTION_MAX,
            "caption_valid": reels_valid,
            "paid_partnership_label": paid_placement,
            "ai_info_label_required": requires_synthetic,
            "safe_zone_profile": "instagram_reels",
        }

        tiktok: dict[str, Any] = {
            "caption": tiktok_caption,
            "caption_char_count": len(tiktok_caption),
            "caption_max_chars": _TIKTOK_CAPTION_MAX,
            "caption_valid": tiktok_valid,
            "branded_content_toggle": paid_placement,
            "aigc_disclosure_toggle": requires_synthetic,
            "safe_zone_profile": "tiktok",
        }

        aspect_ratio = spec.project_meta.aspect_ratio
        aparat: dict[str, Any] = {
            "title": title,
            "title_char_count": len(title),
            "title_max_chars": _APARAT_TITLE_MAX,
            "title_valid": aparat_title_valid,
            "description": base_description,
            "description_char_count": len(base_description),
            "description_max_chars": _APARAT_DESC_MAX,
            "description_valid": aparat_desc_valid,
            "max_tags": _APARAT_MAX_TAGS,
            "aspect_ratio": aspect_ratio,
            "safe_zone_profile": (
                "aparat_16x9" if aspect_ratio == "16:9" else graph.safe_zone_profile
            ),
            "category_hint": str(spec.extensions.get("genre_capsule_id") or "education"),
            "paid_promotion_notice": paid_placement,
            "synthetic_disclosure_notice": requires_synthetic,
            "recommended_resolution": f"{spec.project_meta.width}x{spec.project_meta.height}",
            "fps": spec.project_meta.fps,
        }

        telegram_channel: dict[str, Any] = {
            "caption": tg_caption,
            "raw_caption_char_count": len(raw_tg_caption),
            "caption_char_count": len(tg_caption),
            "caption_max_chars": _TELEGRAM_CAPTION_MAX,
            "caption_truncated": tg_truncated,
            "caption_valid": telegram_caption_valid,
            "raw_caption_within_limit": len(raw_tg_caption) <= _TELEGRAM_CAPTION_MAX,
            "aspect_ratio": aspect_ratio,
            "safe_zone_profile": (
                "square_1x1" if aspect_ratio == "1:1" else graph.safe_zone_profile
            ),
            "parse_mode": "HTML",
            "paid_promotion_notice": paid_placement,
            "synthetic_disclosure_notice": requires_synthetic,
        }

        all_char_limits_valid = (
            yt_title_valid and yt_desc_valid and reels_valid and tiktok_valid
        )
        all_extended_limits_valid = (
            all_char_limits_valid
            and aparat_title_valid
            and aparat_desc_valid
            and telegram_caption_valid
        )

        return {
            "schema_version": "1.0",
            "project_id": spec.project_meta.id,
            "provider_id": self.manifest.id,
            "safe_zone_profile": graph.safe_zone_profile,
            "clean_plate_export": spec.project_meta.clean_plate_export,
            "all_char_limits_valid": all_char_limits_valid,
            "all_extended_limits_valid": all_extended_limits_valid,
            "youtube_shorts": youtube_shorts,
            "instagram_reels": instagram_reels,
            "tiktok": tiktok,
            "aparat": aparat,
            "telegram_channel": telegram_channel,
            "c2pa_policy": c2pa_policy,
            "eu_ai_act_art50": eu_ai_act_art50,
        }
