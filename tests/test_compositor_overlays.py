"""Tests for composable overlay graph builder, safe-zone geometry, and modular merging."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from persiancraft.compositor import (
    DEFAULT_SAFE_ZONES,
    CompositionGraphBuilder,
    check_safe_zone,
    load_safe_zones,
    resolve_effective_spec,
    resolve_layer_rect,
)
from persiancraft.core.domain import (
    AdCampaignSpec,
    AnchorPosition,
    AudioConfigSpec,
    BeatSpec,
    BrandKitSpec,
    DisclosureProfile,
    OverlayLayerSpec,
    OverlayLayerType,
    ProjectMeta,
    ProjectSpecV1,
    RectPx,
    SafeZonePolicy,
    TimeWindowMs,
    VoiceProvenance,
)


def _make_project(
    *,
    profile: str = "universal",
    custom_overlays: list[OverlayLayerSpec] | None = None,
    beats: list[BeatSpec] | None = None,
) -> ProjectSpecV1:
    return ProjectSpecV1(
        project_meta=ProjectMeta(
            id="proj_overlay_1",
            title="پروژه لایه‌ها",
            lang="fa",
            safe_zone_profile=profile,  # type: ignore[arg-type]
        ),
        beats=beats
        or [
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                display_text="شروع ویدیو",
                tts_text="شروع ویدیو",
                target_duration_ms=2500,
            ),
            BeatSpec(
                id="b2",
                index=1,
                display_text="بخش میانی",
                tts_text="بخش میانی",
                target_duration_ms=3000,
            ),
            BeatSpec(
                id="b3",
                index=2,
                display_text="پایان ویدیو",
                tts_text="پایان ویدیو",
                target_duration_ms=2500,
            ),
        ],
        custom_overlays=custom_overlays or [],
    )


def test_default_safe_zones_universal_is_exact_intersection() -> None:
    yt = DEFAULT_SAFE_ZONES["youtube_shorts"]
    ig = DEFAULT_SAFE_ZONES["instagram_reels"]
    tt = DEFAULT_SAFE_ZONES["tiktok"]
    uni = DEFAULT_SAFE_ZONES["universal"]

    assert uni.x == max(yt.x, ig.x, tt.x) == 60
    assert uni.y == max(yt.y, ig.y, tt.y) == 250
    assert uni.x2 == min(yt.x2, ig.x2, tt.x2) == 900
    assert uni.y2 == min(yt.y2, ig.y2, tt.y2) == 1370
    assert uni.width == 840
    assert uni.height == 1120

    # Must match config/safe_zones.json verbatim across all 4 profiles.
    cfg_path = Path(__file__).resolve().parents[1] / "config" / "safe_zones.json"
    from_file = load_safe_zones(cfg_path)
    for prof_name in ("youtube_shorts", "instagram_reels", "tiktok", "universal"):
        assert DEFAULT_SAFE_ZONES[prof_name] == from_file[prof_name]


def test_load_safe_zones_fallback_and_json_override(tmp_path: Path) -> None:
    fallback = load_safe_zones(tmp_path / "missing.json")
    assert fallback["universal"] == DEFAULT_SAFE_ZONES["universal"]

    cfg_file = tmp_path / "safe_zones.json"
    cfg_file.write_text(
        json.dumps(
            {
                "universal": {"x": 80, "y": 240, "width": 800, "height": 1260},
                "custom_tv": {"x": 100, "y": 100, "width": 880, "height": 1720},
            }
        ),
        encoding="utf-8",
    )
    loaded = load_safe_zones(cfg_file)
    assert loaded["universal"] == RectPx(x=80, y=240, width=800, height=1260)
    assert loaded["custom_tv"] == RectPx(x=100, y=100, width=880, height=1720)
    assert loaded["tiktok"] == DEFAULT_SAFE_ZONES["tiktok"]

    # Also supports nested `profiles.<name>.safe_area` schema used by config/safe_zones.json
    nested_file = tmp_path / "nested_safe_zones.json"
    nested_file.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "profiles": {
                    "universal": {
                        "safe_area": {"x": 60, "y": 250, "width": 840, "height": 1120}
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    loaded_nested = load_safe_zones(nested_file)
    assert loaded_nested["universal"] == RectPx(x=60, y=250, width=840, height=1120)


def test_resolve_layer_rect_all_anchors_and_defaults() -> None:
    wm = OverlayLayerSpec(
        id="wm",
        layer_type=OverlayLayerType.WATERMARK,
        anchor=AnchorPosition.TOP_LEFT,
        margin_x=70,
        margin_y=240,
    )
    assert resolve_layer_rect(wm) == RectPx(x=70, y=240, width=160, height=64)

    qr = OverlayLayerSpec(
        id="qr",
        layer_type=OverlayLayerType.QR_PROMO,
        anchor=AnchorPosition.BOTTOM_RIGHT,
        margin_x=200,
        margin_y=420,
    )
    assert resolve_layer_rect(qr) == RectPx(
        x=1080 - 220 - 200, y=1920 - 260 - 420, width=220, height=260
    )

    mid = OverlayLayerSpec(
        id="mid",
        layer_type=OverlayLayerType.MIDROLL_AD,
        anchor=AnchorPosition.CENTER,
    )
    assert resolve_layer_rect(mid) == RectPx(x=90, y=700, width=900, height=520)

    full = OverlayLayerSpec(
        id="mask",
        layer_type=OverlayLayerType.SAFE_ZONE_MASK,
        anchor=AnchorPosition.FULL_CANVAS,
        safe_zone_policy=SafeZonePolicy.EXEMPT,
    )
    assert resolve_layer_rect(full) == RectPx(x=0, y=0, width=1080, height=1920)


def test_check_safe_zone_edges_and_exempt_policy() -> None:
    safe = DEFAULT_SAFE_ZONES["universal"]

    inside = RectPx(x=100, y=300, width=400, height=200)
    assert check_safe_zone(inside, safe, SafeZonePolicy.STRICT) == (True, [])

    out_all = RectPx(x=0, y=0, width=1080, height=1920)
    ok_strict, edges = check_safe_zone(out_all, safe, SafeZonePolicy.STRICT)
    assert ok_strict is False
    assert set(edges) == {"top", "bottom", "left", "right"}

    ok_exempt, edges_exempt = check_safe_zone(out_all, safe, SafeZonePolicy.EXEMPT)
    assert ok_exempt is True
    assert edges_exempt == []


def test_compile_merges_five_sources_overrides_and_clamps_beat_windows() -> None:
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    brand_kit = BrandKitSpec(
        id="bk_main",
        name="کانال اصلی",
        watermark_layer=OverlayLayerSpec(
            id="brand_wm",
            layer_type=OverlayLayerType.WATERMARK,
            z_index=40,
            anchor=AnchorPosition.TOP_LEFT,
            margin_x=70,
            margin_y=260,
        ),
        default_overlays=[
            OverlayLayerSpec(
                id="shared_badge",
                layer_type=OverlayLayerType.LOWER_THIRD,
                z_index=50,
                rect=RectPx(x=80, y=400, width=400, height=100),
            ),
            OverlayLayerSpec(
                id="disabled_kit_layer",
                layer_type=OverlayLayerType.PROGRESS_BAR,
                enabled=False,
            ),
        ],
    )

    ad_campaign = AdCampaignSpec(
        id="camp_summer",
        name="Summer Sponsor",
        sponsor_name="TechCo",
        placement="lower_third",
        starts_at=now - timedelta(days=1),
        ends_at=now + timedelta(days=1),
        cta_text="لینک در بایو",
        promo_code="SHORT20",
        qr_target_url="https://example.com/promo",
        audio_duck_db=-8.0,
        sets_paid_product_placement=True,
    )

    # Beat 2 is [2500, 5500]; beat overlay requests relative [500, 9999] -> clamped [3000, 5500]
    beat_ov = OverlayLayerSpec(
        id="b2_callout",
        layer_type=OverlayLayerType.QR_PROMO,
        z_index=65,
        rect=RectPx(x=660, y=300, width=220, height=260),
        time_window=TimeWindowMs(start_ms=500, end_ms=9999),
        audio_duck_db=-10.0,
    )
    beats = [
        BeatSpec(
            id="b1",
            index=0,
            is_hook=True,
            display_text="شروع",
            tts_text="شروع",
            target_duration_ms=2500,
        ),
        BeatSpec(
            id="b2",
            index=1,
            display_text="میانه",
            tts_text="میانه",
            target_duration_ms=3000,
            beat_overlays=[beat_ov],
        ),
        BeatSpec(
            id="b3",
            index=2,
            display_text="پایان",
            tts_text="پایان",
            target_duration_ms=2500,
        ),
    ]

    # Project overrides BrandKit's `shared_badge` with same ID
    project_override = OverlayLayerSpec(
        id="shared_badge",
        layer_type=OverlayLayerType.LOWER_THIRD,
        z_index=55,
        rect=RectPx(x=80, y=500, width=600, height=110),
        props={"override": True},
    )

    spec = _make_project(beats=beats, custom_overlays=[project_override])
    graph = CompositionGraphBuilder().compile(
        spec,
        brand_kit=brand_kit,
        ad_campaign=ad_campaign,
        now=now,
    )

    assert graph.total_duration_ms == 8000
    assert graph.auto_paid_placement_triggered is True

    by_id = {ly.id: ly for ly in graph.layers}
    assert "disabled_kit_layer" not in by_id
    assert by_id["brand_wm"].source == "brand_kit"
    assert by_id["brand_wm"].safe_zone_ok is True

    # Project override replaced BrandKit layer cleanly
    assert by_id["shared_badge"].source == "project"
    assert by_id["shared_badge"].z_index == 55
    assert by_id["shared_badge"].props["override"] is True

    # Synthesized AdCampaign layer
    ad_id = "ad_camp_summer_lower_third"
    assert ad_id in by_id
    assert by_id[ad_id].source == "ad_campaign"
    assert by_id[ad_id].safe_zone_ok is True
    assert by_id[ad_id].props["promo_code"] == "SHORT20"
    assert by_id[ad_id].props["qr_target_url"] == "https://example.com/promo"

    # Beat overlay offset and clamped to [3000, 5500]
    assert by_id["b2_callout"].source == "beat"
    assert by_id["b2_callout"].time_window == TimeWindowMs(start_ms=3000, end_ms=5500)
    assert by_id["b2_callout"].props["beat_id"] == "b2"

    # System RTL captions auto-added
    assert "system_rtl_captions" in by_id
    assert by_id["system_rtl_captions"].source == "system"
    assert by_id["system_rtl_captions"].safe_zone_ok is True

    # Deterministic sort by (z_index, start_ms, id)
    sort_keys = [(ly.z_index, ly.time_window.start_ms, ly.id) for ly in graph.layers]
    assert sort_keys == sorted(sort_keys)

    # Audio duck windows aggregated from both ad_campaign and beat overlay
    duck_sources = {w["source_id"]: w["duck_db"] for w in graph.audio_duck_windows}
    assert duck_sources[ad_id] == -8.0
    assert duck_sources["b2_callout"] == -10.0


def test_inactive_ad_campaign_ignored_and_custom_captions_skip_system() -> None:
    now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    expired_campaign = AdCampaignSpec(
        id="camp_old",
        name="Expired",
        sponsor_name="OldCo",
        placement="midroll",
        starts_at=now - timedelta(days=10),
        ends_at=now - timedelta(days=2),
        sets_paid_product_placement=True,
    )
    custom_caps = OverlayLayerSpec(
        id="my_custom_captions",
        layer_type=OverlayLayerType.RTL_CAPTIONS,
        z_index=95,
        rect=RectPx(x=60, y=1280, width=840, height=220),
    )
    spec = _make_project(custom_overlays=[custom_caps])
    graph = CompositionGraphBuilder().compile(spec, ad_campaign=expired_campaign, now=now)

    ids = {ly.id for ly in graph.layers}
    assert "my_custom_captions" in ids
    assert "system_rtl_captions" not in ids
    assert not any(ly.source == "ad_campaign" for ly in graph.layers)
    assert graph.auto_paid_placement_triggered is False
    assert graph.audio_duck_windows == []


def test_all_synthesized_campaign_placements_respect_safe_zone() -> None:
    spec = _make_project()
    builder = CompositionGraphBuilder()
    for placement in ("preroll", "midroll", "lower_third", "endcard", "persistent_badge"):
        campaign = AdCampaignSpec(
            id=f"c_{placement}",
            name=f"Camp {placement}",
            sponsor_name="BrandX",
            placement=placement,  # type: ignore[arg-type]
            cta_text="خرید فوری",
            audio_duck_db=-6.0,
        )
        graph = builder.compile(spec, ad_campaign=campaign)
        ad_layers = [ly for ly in graph.layers if ly.source == "ad_campaign"]
        assert len(ad_layers) == 1
        assert ad_layers[0].safe_zone_ok is True, f"{placement} violated safe zone"
        assert graph.auto_paid_placement_triggered is True
        assert len(graph.audio_duck_windows) == 1


def test_project_overlay_can_disable_brand_kit_layer_and_explicit_campaign_layers() -> None:
    brand_kit = BrandKitSpec(
        id="bk_disable",
        name="کانال",
        watermark_layer=OverlayLayerSpec(
            id="brand_wm",
            layer_type=OverlayLayerType.WATERMARK,
            anchor=AnchorPosition.TOP_LEFT,
            margin_x=70,
            margin_y=240,
        ),
    )
    explicit_ad = AdCampaignSpec(
        id="camp_exp",
        name="Explicit Ad",
        sponsor_name="SponsorZ",
        audio_duck_db=-9.0,
        sets_paid_product_placement=True,
        layers=[
            OverlayLayerSpec(
                id="custom_sponsor_card",
                layer_type=OverlayLayerType.SPONSOR_BANNER,
                z_index=75,
                rect=RectPx(x=70, y=300, width=800, height=120),
                time_window=TimeWindowMs(start_ms=1000, end_ms=4000),
            )
        ],
    )
    disable_wm = OverlayLayerSpec(
        id="brand_wm",
        layer_type=OverlayLayerType.WATERMARK,
        enabled=False,
    )
    spec = _make_project(custom_overlays=[disable_wm])
    graph = CompositionGraphBuilder().compile(
        spec,
        brand_kit=brand_kit,
        ad_campaign=explicit_ad,
    )

    by_id = {ly.id: ly for ly in graph.layers}
    assert "brand_wm" not in by_id
    assert "custom_sponsor_card" in by_id
    assert by_id["custom_sponsor_card"].is_paid_promotion is True
    assert by_id["custom_sponsor_card"].audio_duck_db == -9.0
    assert graph.auto_paid_placement_triggered is True
    assert graph.audio_duck_windows == [
        {
            "source_id": "custom_sponsor_card",
            "source": "ad_campaign",
            "start_ms": 1000,
            "end_ms": 4000,
            "duck_db": -9.0,
        }
    ]


def test_beat_relative_overlay_window_always_offsets_even_when_start_ge_beat_start() -> None:
    # Beat 1 is [0, 2000], Beat 2 is [2000, 5000] (3000ms long).
    # Beat-relative overlay [2500, 3000] has start_ms >= beat_start_ms (2000);
    # it MUST offset to [4500, 5000], NOT stay unshifted at [2500, 3000]!
    late_callout = OverlayLayerSpec(
        id="b2_late_callout",
        layer_type=OverlayLayerType.QR_PROMO,
        rect=RectPx(x=640, y=300, width=220, height=260),
        time_window=TimeWindowMs(start_ms=2500, end_ms=3000),
    )
    open_end_callout = OverlayLayerSpec(
        id="b2_open_end",
        layer_type=OverlayLayerType.LOWER_THIRD,
        rect=RectPx(x=80, y=600, width=500, height=120),
        time_window=TimeWindowMs(start_ms=2200, end_ms=None),
    )
    beats = [
        BeatSpec(
            id="b1",
            index=0,
            is_hook=True,
            display_text="شروع",
            tts_text="شروع",
            target_duration_ms=2000,
        ),
        BeatSpec(
            id="b2",
            index=1,
            display_text="ادامه",
            tts_text="ادامه",
            target_duration_ms=3000,
            beat_overlays=[late_callout, open_end_callout],
        ),
    ]
    graph = CompositionGraphBuilder().compile(_make_project(beats=beats))
    by_id = {ly.id: ly for ly in graph.layers}
    assert by_id["b2_late_callout"].time_window == TimeWindowMs(start_ms=4500, end_ms=5000)
    assert by_id["b2_open_end"].time_window == TimeWindowMs(start_ms=4200, end_ms=5000)


def test_resolve_effective_spec_inherits_brand_kit_without_mutation() -> None:
    brand_kit = BrandKitSpec(
        id="bk_voice",
        name="کانال تخصصی",
        default_voice_provider="ava_82m",
        default_voice_id="clone_voice_99",
        default_model_id="eleven_v4",
        voice_provenance=VoiceProvenance.STOCK_AI,
    )

    # Project using defaults inherits all four fields from BrandKit without mutating original.
    base_spec = _make_project()
    effective = resolve_effective_spec(base_spec, brand_kit)
    assert effective is not base_spec
    assert effective.audio_config.voice_id == "clone_voice_99"
    assert effective.audio_config.voice_provider == "ava_82m"
    assert effective.audio_config.model_id == "eleven_v4"
    assert effective.disclosure.voice_provenance == VoiceProvenance.STOCK_AI
    # Original remains untouched
    assert base_spec.audio_config.voice_id == ""
    assert base_spec.audio_config.voice_provider == "elevenlabs_rest"
    assert base_spec.audio_config.model_id == "eleven_v4_turbo"
    assert base_spec.disclosure.voice_provenance == VoiceProvenance.OWN_CLONE

    # Explicit project overrides are preserved over BrandKit defaults.
    custom_spec = base_spec.model_copy(
        update={
            "audio_config": AudioConfigSpec(
                voice_provider="tiny_ava_v2",
                voice_id="proj_explicit_voice",
                model_id="eleven_v3",
            ),
            "disclosure": DisclosureProfile(voice_provenance=VoiceProvenance.HUMAN_RAW),
        }
    )
    effective_custom = resolve_effective_spec(custom_spec, brand_kit)
    assert effective_custom.audio_config.voice_provider == "tiny_ava_v2"
    assert effective_custom.audio_config.voice_id == "proj_explicit_voice"
    assert effective_custom.audio_config.model_id == "eleven_v3"
    assert effective_custom.disclosure.voice_provenance == VoiceProvenance.HUMAN_RAW

    # brand_kit=None returns a deep copy safely.
    copy_none = resolve_effective_spec(base_spec, None)
    assert copy_none == base_spec
    assert copy_none is not base_spec
