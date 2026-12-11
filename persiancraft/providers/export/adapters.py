"""Multi-platform export manifest generator for YouTube Shorts, Instagram Reels, and TikTok."""

from __future__ import annotations

from typing import Any

from persiancraft.core.domain import (
    CompositionGraphV1,
    PluginKind,
    PluginManifest,
    ProjectSpecV1,
    VoiceProvenance,
)

_YT_TITLE_MAX = 100
_YT_DESC_MAX = 5000
_REELS_CAPTION_MAX = 2200
_TIKTOK_CAPTION_MAX = 2200
_YOUTUBE_STUDIO_UPLOAD_DEEP_LINK = "https://studio.youtube.com/channel/UC/videos/upload?d=ud"


class MultiPlatformExportProvider:
    """Generates compliant export manifests for YouTube Shorts, Instagram Reels, and TikTok."""

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="multi_platform_export",
            kind=PluginKind.EXPORT,
            name="Multi-Platform Shorts/Reels/TikTok Export Provider",
            version="1.0.0",
            enabled=True,
            priority=10,
            ram_budget_mb=32,
            requires_network=False,
            requires_subprocess=False,
            capabilities=[
                "youtube_shorts",
                "instagram_reels",
                "tiktok",
                "paid_product_placement",
                "synthetic_disclosure_checklist",
            ],
            config={"youtube_default_privacy": "private"},
            description="Builds upload-safe private YT Shorts, Reels, and TikTok publish sheets.",
        )

    def healthcheck(self) -> dict[str, Any]:
        return {
            "ok": True,
            "platforms": ["youtube_shorts", "instagram_reels", "tiktok"],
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
            "api_v3_paid_placement_details": {
                "hasPaidProductPlacement": paid_placement,
            },
            "contains_synthetic_media_write_only": True,
            "persist_disclosure_in_sqlite_required": True,
            "youtube_synthetic_media_submitted": (
                spec.disclosure.youtube_synthetic_media_submitted
            ),
        }

        c2pa_policy: dict[str, Any] = {
            "inject_c2pa": bool(spec.disclosure.c2pa_explicit_opt_in),
            "exempt_from_mandatory_c2pa": not requires_synthetic,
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
                "EU AI Act Art. 50 (enforceable 2026-08-02): disclose AI-generated or "
                "manipulated audio/visual content clearly prior to EU publication."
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
            "enforceable_since": "2026-08-02",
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

        return {
            "schema_version": "1.0",
            "project_id": spec.project_meta.id,
            "provider_id": self.manifest.id,
            "safe_zone_profile": graph.safe_zone_profile,
            "clean_plate_export": spec.project_meta.clean_plate_export,
            "all_char_limits_valid": (
                yt_title_valid and yt_desc_valid and reels_valid and tiktok_valid
            ),
            "youtube_shorts": youtube_shorts,
            "instagram_reels": instagram_reels,
            "tiktok": tiktok,
            "c2pa_policy": c2pa_policy,
            "eu_ai_act_art50": eu_ai_act_art50,
        }
