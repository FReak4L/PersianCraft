"""Tests for PersianCraft multi-platform export (YouTube, Reels, TikTok, Aparat, Telegram)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Literal

import pytest
from fastapi.testclient import TestClient

from persiancraft.api.app import create_app
from persiancraft.core.container import build_container
from persiancraft.core.domain import (
    BeatSpec,
    CompositionGraphV1,
    DisclosureProfile,
    PluginKind,
    ProjectMeta,
    ProjectSpecV1,
    RectPx,
    ResolvedOverlayLayer,
    VoiceProvenance,
)
from persiancraft.core.plugins import ExportPublishProvider, PluginNotFoundError
from persiancraft.core.security import hash_password
from persiancraft.core.settings import Settings
from persiancraft.mcp_server import PersianCraftMcpToolset
from persiancraft.pipeline.runner import (
    ModularPipelineRunner,
    PipelineExecutionError,
    PipelineRunOptions,
)
from persiancraft.providers.export import MultiPlatformExportProvider
from persiancraft.providers.export.adapters import (
    _truncate_persian_caption,
    resolve_publish_sheet_exporter,
)


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        runtime_profile="6gb_studio",
        auth_disabled_in_tests=True,
        admin_username="admin",
        admin_password_hash=hash_password("TestPass!2026"),
        session_secret="test-session-secret-0123456789abcdef",
        min_free_disk_gib=0.01,
        min_free_ram_mib=1,
    )


def _make_spec_and_graph(
    *,
    project_id: str = "proj_w3a_demo",
    title: str = "آموزش سریع تدوین فارسی با پرشین‌کرفت",
    aspect_ratio: Literal["9:16", "16:9", "1:1", "4:5"] = "9:16",
    fps: Literal[30, 60] = 60,
    safe_zone_profile: str = "universal",
    beats: list[BeatSpec] | None = None,
    paid: bool = False,
    voice_provenance: VoiceProvenance = VoiceProvenance.OWN_CLONE,
    genre_capsule_id: str | None = None,
    layers: list[ResolvedOverlayLayer] | None = None,
) -> tuple[ProjectSpecV1, CompositionGraphV1]:
    beat_list = beats or [
        BeatSpec(
            id="b1",
            index=0,
            is_hook=True,
            display_text="این ترفند تدوین رو کاملاً عوض می‌کنه!",
            tts_text="این ترفند تدوین رو کاملاً عوض می‌کنه!",
            target_duration_ms=2200,
            scene_type="blueprint_puppet",
            asset_refs=["scenes/hook_card.png"],
        ),
        BeatSpec(
            id="b2",
            index=1,
            display_text="فقط سه مرحله ساده داره و برمی‌گردم با نتیجه.",
            tts_text="فقط سه مرحله ساده داره و برمی‌گردم با نتیجه.",
            target_duration_ms=2500,
            scene_type="data_kpi_chart",
            transition_in="crossfade",
            transition_ms=400,
            asset_refs=[],
        ),
        BeatSpec(
            id="b3",
            index=2,
            display_text="برای ذخیره در داوینچی ریزالو کلیک کن.",
            tts_text="برای ذخیره در داوینچی ریزالو کلیک کن.",
            target_duration_ms=1800,
            scene_type="split_compare",
            transition_in="slide_rtl",
            transition_ms=300,
            asset_refs=["assets/outro_plate.mp4"],
        ),
    ]
    extensions = {"genre_capsule_id": genre_capsule_id} if genre_capsule_id else {}
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(
            id=project_id,
            title=title,
            lang="fa",
            aspect_ratio=aspect_ratio,
            fps=fps,
        ),
        beats=beat_list,
        disclosure=DisclosureProfile(
            voice_provenance=voice_provenance,
            has_paid_product_placement=paid,
        ),
        extensions=extensions,
    )
    graph = CompositionGraphV1(
        project_id=spec.project_meta.id,
        aspect_ratio=spec.project_meta.aspect_ratio,
        width=spec.project_meta.width,
        height=spec.project_meta.height,
        fps=spec.project_meta.fps,
        total_duration_ms=spec.total_target_duration_ms(),
        safe_zone_profile=safe_zone_profile,
        safe_area=RectPx(x=60, y=200, width=840, height=1120),
        layers=layers or [],
        auto_paid_placement_triggered=paid,
    )
    return spec, graph


def test_multi_platform_aparat_16x9_and_9x16_and_capabilities() -> None:
    provider = MultiPlatformExportProvider()
    assert isinstance(provider, ExportPublishProvider)
    assert "publish_sheet" in provider.manifest.capabilities
    assert "aparat" in provider.manifest.capabilities
    assert "telegram_channel" in provider.manifest.capabilities
    health = provider.healthcheck()
    assert health["ok"] is True
    assert "aparat" in health["platforms"]
    assert "telegram_channel" in health["platforms"]

    # Aparat 16:9 uses aparat_16x9 safe zone and 1920x1080
    spec_16x9, graph_16x9 = _make_spec_and_graph(
        aspect_ratio="16:9",
        fps=30,
        safe_zone_profile="youtube_16x9",
        paid=True,
        voice_provenance=VoiceProvenance.STOCK_AI,
        genre_capsule_id="tech_explainer",
    )
    manifest_16x9 = provider.build_export_manifest(spec_16x9, graph_16x9)
    aparat_16x9 = manifest_16x9["aparat"]
    assert aparat_16x9["aspect_ratio"] == "16:9"
    assert aparat_16x9["safe_zone_profile"] == "aparat_16x9"
    assert aparat_16x9["title_max_chars"] == 100
    assert aparat_16x9["description_max_chars"] == 3000
    assert aparat_16x9["title_valid"] is True
    assert aparat_16x9["description_valid"] is True
    assert aparat_16x9["category_hint"] == "tech_explainer"
    assert aparat_16x9["paid_promotion_notice"] is True
    assert aparat_16x9["synthetic_disclosure_notice"] is True
    assert aparat_16x9["recommended_resolution"] == "1920x1080"
    assert aparat_16x9["fps"] == 30
    assert manifest_16x9["all_char_limits_valid"] is True
    assert manifest_16x9["all_extended_limits_valid"] is True

    # Aparat 9:16 falls back to graph.safe_zone_profile and default education category
    spec_9x16, graph_9x16 = _make_spec_and_graph(
        aspect_ratio="9:16",
        safe_zone_profile="triple_safe",
    )
    manifest_9x16 = provider.build_export_manifest(spec_9x16, graph_9x16)
    aparat_9x16 = manifest_9x16["aparat"]
    assert aparat_9x16["aspect_ratio"] == "9:16"
    assert aparat_9x16["safe_zone_profile"] == "triple_safe"
    assert aparat_9x16["category_hint"] == "education"
    assert aparat_9x16["recommended_resolution"] == "1080x1920"


def test_telegram_channel_1024_cap_zwnj_safe_truncation_and_compat() -> None:
    provider = MultiPlatformExportProvider()

    # Check ZWNJ-preserving truncation across every single boundary alignment around 'برمی‌گردم'
    zwnj_word = "برمی\u200cگردم"
    for pad_len in range(1008, 1026):
        filler = ("ا" * (pad_len - 1)) + " "
        raw = f"{filler}{zwnj_word} ادامه متن طولانی فارسی برای تست"
        truncated, was_truncated = _truncate_persian_caption(raw, max_chars=1024)
        assert was_truncated is True
        assert len(truncated) <= 1024
        assert truncated.endswith("…")
        assert not truncated[:-1].endswith("\u200c")
        # Word 'برمی‌گردم' must either appear intact or be completely omitted before ellipsis
        if "برمی" in truncated:
            assert zwnj_word in truncated, (
                f"ZWNJ word split at pad_len={pad_len}: {truncated[-20:]!r}"
            )

    # Full manifest with >1024-char Persian description (within YouTube/Reels/TikTok limits)
    long_beat_text = ("این جمله تستی برای بررسی برمی\u200cگردم و نیم\u200cفاصله است. " * 11).strip()
    assert len(long_beat_text) <= 600
    beats = [
        BeatSpec(id="b1", index=0, is_hook=True, display_text=long_beat_text, tts_text="تست یک"),
        BeatSpec(id="b2", index=1, display_text=long_beat_text, tts_text="تست دو"),
        BeatSpec(id="b3", index=2, display_text=long_beat_text, tts_text="تست سه"),
    ]
    spec, graph = _make_spec_and_graph(
        aspect_ratio="1:1",
        safe_zone_profile="universal",
        beats=beats,
    )
    manifest = provider.build_export_manifest(spec, graph)
    tg = manifest["telegram_channel"]
    assert tg["safe_zone_profile"] == "square_1x1"
    assert tg["parse_mode"] == "HTML"
    assert tg["caption_max_chars"] == 1024
    assert tg["raw_caption_char_count"] > 1024
    assert tg["raw_caption_within_limit"] is False
    assert tg["caption_truncated"] is True
    assert tg["caption_char_count"] <= 1024
    assert tg["caption_valid"] is True
    assert not tg["caption"][:-1].endswith("\u200c")

    # Backward compatibility: all_char_limits_valid checks YT/Reels/TikTok only
    assert manifest["all_char_limits_valid"] is True
    assert manifest["all_extended_limits_valid"] is True

    # Over-100-char title invalidates YT & Aparat titles cleanly
    long_title = "عنوان بسیار طولانی " * 7  # > 100 chars, <= 160 chars
    spec_lt, graph_lt = _make_spec_and_graph(title=long_title[:120])
    manifest_lt = provider.build_export_manifest(spec_lt, graph_lt)
    assert manifest_lt["aparat"]["title_valid"] is False
    assert manifest_lt["all_char_limits_valid"] is False
    assert manifest_lt["all_extended_limits_valid"] is False


def test_export_registry_and_publish_sheet_disabling_propagates_cleanly(
    tmp_path: Path,
) -> None:
    """MultiPlatformExportProvider is sole built-in EXPORT plugin; disabling fails closed."""
    settings = _make_settings(tmp_path)
    spec, _ = _make_spec_and_graph(
        project_id="proj_export_cap_filter_01",
        fps=60,
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                display_text="شروع سریع ویدیو",
                tts_text="شروع سریع ویدیو",
                target_duration_ms=2000,
                asset_refs=[],
            ),
            BeatSpec(
                id="b2",
                index=1,
                display_text="ادامه ویدیو",
                tts_text="ادامه ویدیو",
                target_duration_ms=2000,
                asset_refs=[],
            ),
        ],
    )

    # 1) HTTP /api/v1/projects/{id}/export-plan returns HTTP 400 when exporter disabled
    app = create_app(settings)
    with TestClient(app) as client:
        app_container = app.state.container
        chain = app_container.registry.resolve_chain(PluginKind.EXPORT)
        assert [p.manifest.id for p in chain] == ["multi_platform_export"]
        with pytest.raises(PluginNotFoundError):
            app_container.registry.get("opentimeline_export")

        selected_before = resolve_publish_sheet_exporter(app_container.registry)
        assert selected_before is not None
        assert selected_before.manifest.id == "multi_platform_export"

        app_container.db.upsert_project(
            project_id=spec.project_meta.id,
            title=spec.project_meta.title,
            status=spec.project_meta.status.value,
            spec_json=spec.model_dump_json(),
            brand_kit_id=spec.project_meta.brand_kit_id,
            ad_campaign_id=spec.project_meta.ad_campaign_id,
        )

        # Enabled export-plan succeeds with Aparat + Telegram sheets
        ok_resp = client.post(f"/api/v1/projects/{spec.project_meta.id}/export-plan")
        assert ok_resp.status_code == 200
        assert "aparat" in ok_resp.json()["export_manifest"]
        assert "telegram_channel" in ok_resp.json()["export_manifest"]

        # Disable multi_platform_export -> HTTP 400
        app_container.registry.configure("multi_platform_export", enabled=False)
        assert resolve_publish_sheet_exporter(app_container.registry) is None

        resp = client.post(f"/api/v1/projects/{spec.project_meta.id}/export-plan")
        assert resp.status_code == 400
        assert "No publish-sheet export provider is enabled" in resp.json()["detail"]

    # 2) MCP export_nle_and_platforms and PipelineRunner with fresh container
    container = build_container(settings)
    try:
        toolset = PersianCraftMcpToolset(container)
        mcp_ok = asyncio.run(toolset.export_nle_and_platforms(spec.project_meta.id))
        assert mcp_ok["ok"] is True
        assert mcp_ok["export_provider"] == "multi_platform_export"
        assert "aparat" in mcp_ok["platform_manifest"]
        assert "telegram_channel" in mcp_ok["platform_manifest"]

        container.registry.configure("multi_platform_export", enabled=False)
        assert resolve_publish_sheet_exporter(container.registry) is None

        mcp_res = asyncio.run(toolset.export_nle_and_platforms(spec.project_meta.id))
        assert mcp_res["ok"] is False
        assert mcp_res["error"]["code"] == "export_provider_unavailable"
        assert mcp_res["error"]["status_code"] == 400

        runner = ModularPipelineRunner(container)
        with pytest.raises(PipelineExecutionError) as exc_info:
            asyncio.run(runner.run(spec.project_meta.id, PipelineRunOptions(dry_run=True)))
        assert exc_info.value.code == "export_provider_unavailable"
        assert exc_info.value.status_code == 400
    finally:
        asyncio.run(container.aclose())
