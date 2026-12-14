"""Tests for 9-contract PluginRegistry, hot-swappable config plane, providers, and HookBus."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from persiancraft.core.domain import (
    BeatSpec,
    CompositionGraphV1,
    DisclosureProfile,
    OverlayLayerSpec,
    OverlayLayerType,
    PluginKind,
    PluginManifest,
    ProjectMeta,
    ProjectSpecV1,
    RectPx,
    VoiceProvenance,
)
from persiancraft.core.hooks import HookBus, HookEvent
from persiancraft.core.plugins import (
    AlignerProvider,
    AudioMasterProvider,
    DirectorProvider,
    ExportPublishProvider,
    MediaProvider,
    OverlayProvider,
    PluginNotFoundError,
    PluginRegistry,
    QACriticProvider,
    RenderBackend,
    VoiceProvider,
)
from persiancraft.core.settings import Settings
from persiancraft.providers.builtin import register_builtin_plugins
from persiancraft.providers.media.adapters import RealPhotoTaslProvider
from persiancraft.providers.overlays.builtin_layers import (
    BuiltinOverlayProvider,
    SponsorAdOverlayProvider,
)
from persiancraft.providers.voice.local_fallbacks import TinyAvaPreviewProvider


def _make_sample_spec(
    *,
    voice_provenance: VoiceProvenance = VoiceProvenance.OWN_CLONE,
    paid: bool = False,
) -> ProjectSpecV1:
    return ProjectSpecV1(
        project_meta=ProjectMeta(
            id="proj-demo-1",
            title="چطور ویدیوی کوتاه بسازیم؟",
            lang="fa",
            fps=60,
        ),
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                display_text="این ترفند ویدیوت رو عوض می‌کنه!",
                tts_text="[excited] این ترفند ویدیوت رو عوض می‌کنه!",
                target_duration_ms=2200,
            ),
            BeatSpec(
                id="b2",
                index=1,
                display_text="فقط سه مرحله ساده داره.",
                tts_text="فقط سه مرحله ساده داره.",
                target_duration_ms=2400,
            ),
        ],
        disclosure=DisclosureProfile(
            voice_provenance=voice_provenance,
            has_paid_product_placement=paid,
        ),
    )


def test_all_nine_plugin_kinds_registered_and_protocol_compliant() -> None:
    settings = Settings()
    registry = register_builtin_plugins(PluginRegistry(), settings)

    protocol_map: dict[PluginKind, type[Any]] = {
        PluginKind.DIRECTOR: DirectorProvider,
        PluginKind.VOICE: VoiceProvider,
        PluginKind.ALIGNER: AlignerProvider,
        PluginKind.MEDIA: MediaProvider,
        PluginKind.OVERLAY: OverlayProvider,
        PluginKind.AUDIO_MASTER: AudioMasterProvider,
        PluginKind.RENDER: RenderBackend,
        PluginKind.QA_CRITIC: QACriticProvider,
        PluginKind.EXPORT: ExportPublishProvider,
    }

    for kind, proto in protocol_map.items():
        manifests = registry.list_manifests(kind=kind)
        assert len(manifests) >= 1, f"Expected at least one plugin for {kind}"
        resolved = registry.resolve(kind)
        assert isinstance(resolved, proto), f"{resolved.manifest.id} does not implement {proto}"

    # Deleted dead voice stubs are absent; unlocked mms_q8_onnx aligner is enabled
    for pruned_id in ("elevenlabs_mcp", "ava_82m", "kokoro_82m"):
        with pytest.raises(PluginNotFoundError):
            registry.get(pruned_id)
    mms_plugin = registry.get("mms_q8_onnx")
    assert mms_plugin.manifest.enabled is True

    # Healthcheck succeeds for all registered plugins
    health = registry.healthcheck_all()
    assert len(health) == len(registry.list_manifests())
    assert health["elevenlabs_rest"]["ok"] is True
    assert health["mms_q8_onnx"]["ok"] is True
    assert health["mms_q8_onnx"]["worker_available"] is True


def test_hot_enable_disable_and_priority_swap() -> None:
    settings = Settings()
    registry = register_builtin_plugins(PluginRegistry(), settings)

    # Default highest-priority enabled voice is elevenlabs_rest (10)
    assert registry.resolve(PluginKind.VOICE).manifest.id == "elevenlabs_rest"

    # Hot-disable elevenlabs_rest -> falls back to human_deepfilter (30), skipping gemini (25)
    registry.configure("elevenlabs_rest", enabled=False)
    assert registry.resolve(PluginKind.VOICE).manifest.id == "human_deepfilter"

    # Hot-swap priority of tiny_ava_v2 from 50 -> 5
    registry.configure("tiny_ava_v2", priority=5)
    assert registry.resolve(PluginKind.VOICE).manifest.id == "tiny_ava_v2"

    # Re-enable elevenlabs_rest and restore top priority
    registry.configure("elevenlabs_rest", enabled=True, priority=1)
    assert registry.resolve(PluginKind.VOICE).manifest.id == "elevenlabs_rest"


def test_plugin_registry_strict_resolve_blocks_silent_escalation_and_is_thread_safe() -> None:
    settings = Settings()
    registry = register_builtin_plugins(PluginRegistry(), settings)

    # Disable local preview voice; requesting it explicitly MUST NOT escalate to paid cloud!
    registry.configure("tiny_ava_v2", enabled=False)
    with pytest.raises(PluginNotFoundError, match="disabled"):
        registry.resolve(PluginKind.VOICE, preferred_id="tiny_ava_v2")

    # Missing preferred_id with strict=True raises PluginNotFoundError
    with pytest.raises(PluginNotFoundError, match="not found"):
        registry.resolve(PluginKind.VOICE, preferred_id="nonexistent_voice")

    # Explicit opt-in strict=False falls back to top-priority enabled voice
    fallback = registry.resolve(PluginKind.VOICE, preferred_id="tiny_ava_v2", strict=False)
    assert fallback.manifest.id == "elevenlabs_rest"

    # Concurrent read/write operations remain thread-safe under RLock
    def _worker(idx: int) -> str:
        registry.configure("human_deepfilter", priority=20 + (idx % 5))
        _ = registry.list_manifests(kind=PluginKind.VOICE, enabled_only=True)
        return registry.resolve(PluginKind.VOICE).manifest.id

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(32)))
    assert len(results) == 32
    assert all(r == "elevenlabs_rest" for r in results)


def test_runtime_custom_plugin_registration_and_eviction() -> None:
    class CustomDummyVoice:
        def __init__(self) -> None:
            self.manifest = PluginManifest(
                id="custom_edge_voice",
                kind=PluginKind.VOICE,
                name="Custom Runtime Voice",
                priority=1,
                ram_budget_mb=32,
                capabilities=["fa"],
            )

        def healthcheck(self) -> dict[str, Any]:
            return {"ok": True}

        def estimate_credits(self, text: str, model_id: str, promo_mult: float = 1.0) -> int:
            _ = (text, model_id, promo_mult)
            return 0

    settings = Settings()
    registry = register_builtin_plugins(PluginRegistry(), settings)

    custom = CustomDummyVoice()
    registry.register(custom)
    assert registry.resolve(PluginKind.VOICE).manifest.id == "custom_edge_voice"

    registry.unregister("custom_edge_voice")
    assert registry.resolve(PluginKind.VOICE).manifest.id == "elevenlabs_rest"

    # ResourceGovernor eviction contract on TinyAvaPreviewProvider
    tiny = registry.get("tiny_ava_v2")
    assert isinstance(tiny, TinyAvaPreviewProvider)
    tiny.load()
    assert tiny.is_loaded is True
    evicted = tiny.evict()
    assert evicted["evicted"] is True
    assert evicted["freed_budget_mb"] == 220
    assert tiny.is_loaded is False
    assert tiny.estimate_credits("سلام دنیا", "tiny_ava_v2") == 0


def test_config_plane_files_exist_and_validate() -> None:
    cfg_dir = Settings().resolved_config_dir()
    expected_files = [
        "runtime_profiles.json",
        "plugins.json",
        "overlay_presets.json",
        "safe_zones.json",
        "linter_rules.json",
        "style_packs/cutaway.json",
        "style_packs/retro_desk.json",
        "style_packs/blueprint_puppet.json",
    ]
    for rel in expected_files:
        path = cfg_dir / rel
        assert path.is_file(), f"Missing config file: {rel}"
        parsed = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict)

    # Dead config files stay pruned
    assert not (cfg_dir / "voice_router.json").exists()
    assert not (cfg_dir / "typography_packs").exists()

    # Check active keys and absence of unread legacy keys in runtime_profiles.json
    profiles = json.loads((cfg_dir / "runtime_profiles.json").read_text(encoding="utf-8"))
    for pname in ("4gb_safe", "6gb_studio"):
        prof = profiles["profiles"][pname]
        for key in (
            "description",
            "birefnet_min_free_ram_gib",
            "x264_threads",
            "x264_rc_lookahead",
        ):
            assert key in prof
        for dead_key in ("memory_max_gb", "matting_default", "warm_preview_idle_sec"):
            assert dead_key not in prof

    # Verify plugins.json carries live voice defaults and synced markdown_video_director entry
    plugins_cfg = json.loads((cfg_dir / "plugins.json").read_text(encoding="utf-8"))["plugins"]
    assert plugins_cfg["elevenlabs_rest"]["config"]["default_model_fa"] == "eleven_v4_turbo"
    assert plugins_cfg["elevenlabs_rest"]["config"]["premium_model_fa"] == "eleven_v4"

    md_cfg = plugins_cfg["markdown_video_director"]
    assert md_cfg["enabled"] is True
    assert md_cfg["priority"] == 30
    from persiancraft.providers.director.adapters import MarkdownVideoDirector

    raw_md_manifest = MarkdownVideoDirector().manifest
    assert md_cfg["config"] == raw_md_manifest.config
    assert md_cfg["priority"] == raw_md_manifest.priority
    registry = register_builtin_plugins(PluginRegistry(), Settings())
    assert len(PluginKind) == 9
    md_manifest = registry.get("markdown_video_director").manifest
    assert md_manifest.kind == PluginKind.DIRECTOR
    assert md_manifest.enabled is True
    assert md_manifest.priority == 30
    assert md_cfg["config"] == md_manifest.config

    presets = json.loads((cfg_dir / "overlay_presets.json").read_text(encoding="utf-8"))["presets"]
    for preset_id in (
        "channel_watermark_tl",
        "channel_watermark_tr",
        "sponsor_lower_third",
        "midroll_ad_card",
        "qr_promo_corner",
        "subscribe_endcard",
        "top_progress_bar",
    ):
        assert preset_id in presets
        OverlayLayerSpec.model_validate(presets[preset_id])

    safe_zones = json.loads((cfg_dir / "safe_zones.json").read_text(encoding="utf-8"))["profiles"]
    for prof_name in ("youtube_shorts", "instagram_reels", "tiktok", "universal", "triple_safe"):
        RectPx.model_validate(safe_zones[prof_name]["safe_area"])

    linter_rules = json.loads((cfg_dir / "linter_rules.json").read_text(encoding="utf-8"))["rules"]
    assert len(linter_rules) == 17
    assert "R17_CAPTION_READING_SPEED" in linter_rules
    assert "R18_TONE_REGISTER_CONSISTENCY" in linter_rules


def test_tasl_overlay_and_export_providers() -> None:
    # RealPhotoTaslProvider gates strictly on technical path/extension safety (unrestricted)
    tasl_provider = RealPhotoTaslProvider()
    ok_res = tasl_provider.validate_asset(
        "photos/desk.jpg",
        {
            "title": "Creator Desk",
            "author": "Jane Doe",
            "source_url": "https://example.com/desk",
            "license_id": "CC-BY-4.0",
        },
    )
    assert ok_res["valid"] is True

    nc_res = tasl_provider.validate_asset(
        "photos/nc_photo.jpg",
        {
            "title": "NC Photo",
            "author": "John Doe",
            "source_url": "https://example.com/nc",
            "license_id": "CC-BY-NC-4.0",
        },
    )
    assert nc_res["valid"] is True

    nd_res = tasl_provider.validate_asset(
        "photos/nd_photo.jpg",
        {
            "title": "ND Photo",
            "author": "John Doe",
            "source_url": "https://example.com/nd",
            "license_id": "CC-BY-ND-4.0",
        },
    )
    assert nd_res["valid"] is True

    # Technical safety still blocks path traversal & disallowed extensions
    assert tasl_provider.validate_asset("../escape.jpg", {})["valid"] is False
    assert tasl_provider.validate_asset("photos/payload.exe", {})["valid"] is False

    # #35: Null / non-string TASL attribution fields must NOT report tasl_complete=True or "None"
    null_tasl_res = tasl_provider.validate_asset(
        "photos/null_attr.jpg",
        {
            "tasl": {
                "title": None,
                "author": None,
                "source_url": None,
                "license_id": None,
            }
        },
    )
    assert null_tasl_res["valid"] is True
    assert null_tasl_res["tasl_complete"] is False
    assert null_tasl_res["license_id"] == ""

    # Explicit strict_commercial_licenses=True opt-in enforces complete non-NC/ND attribution
    tasl_provider.manifest.config["strict_commercial_licenses"] = True
    assert tasl_provider.healthcheck()["blocks_nc_nd"] is True
    strict_nc = tasl_provider.validate_asset(
        "photos/nc_photo.jpg",
        {
            "title": "NC Photo",
            "author": "John Doe",
            "source_url": "https://example.com/nc",
            "license_id": "CC-BY-NC-4.0",
        },
    )
    assert strict_nc["valid"] is False
    assert any("restricted_license" in err for err in strict_nc["errors"])
    strict_null = tasl_provider.validate_asset(
        "photos/null_attr.jpg",
        {"tasl": {"title": None, "author": None, "source_url": None, "license_id": None}},
    )
    assert strict_null["valid"] is False
    assert "incomplete_tasl_attribution" in strict_null["errors"]
    for arr_label in ("All Rights Reserved", "All-Rights-Reserved"):
        strict_arr = tasl_provider.validate_asset(
            "photos/arr.jpg",
            {
                "title": "ARR Photo",
                "author": "Jane Doe",
                "source_url": "https://example.com/arr",
                "license_id": arr_label,
            },
        )
        assert strict_arr["valid"] is False
        assert any("restricted_license" in err for err in strict_arr["errors"])
    tasl_provider.manifest.config["strict_commercial_licenses"] = False
    for arr_label in ("All Rights Reserved", "All-Rights-Reserved"):
        unrestricted_arr = tasl_provider.validate_asset(
            "photos/arr.jpg",
            {
                "title": "ARR Photo",
                "author": "Jane Doe",
                "source_url": "https://example.com/arr",
                "license_id": arr_label,
            },
        )
        assert unrestricted_arr["valid"] is True

    # Overlay providers cover all 11 OverlayLayerTypes and escape XSS vectors
    builtin_ov = BuiltinOverlayProvider()
    sponsor_ov = SponsorAdOverlayProvider()
    assert set(builtin_ov.supported_layer_types()) == {t.value for t in OverlayLayerType}

    for lt in OverlayLayerType:
        layer = OverlayLayerSpec(
            id=f"layer-{lt.value}",
            layer_type=lt,
            rect=RectPx(x=100, y=300, width=400, height=120),
            is_paid_promotion=(lt == OverlayLayerType.SPONSOR_BANNER),
            props={"html": "<script>alert(1)</script><b>hi</b>", "sponsor_name": "Acme<Co>"},
        )
        desc = (
            sponsor_ov.build_render_descriptor(layer)
            if lt.value in sponsor_ov.supported_layer_types()
            else builtin_ov.build_render_descriptor(layer)
        )
        assert desc["sandbox"] is True
        assert desc["safe_zone_ok"] is True
        assert "<script>" not in desc["html"]

    # Export manifest with synthetic disclosure & paid placement
    registry = register_builtin_plugins(PluginRegistry(), Settings())
    exporter = registry.resolve(PluginKind.EXPORT)
    assert isinstance(exporter, ExportPublishProvider)

    spec = _make_sample_spec(voice_provenance=VoiceProvenance.STOCK_AI, paid=True)
    graph = CompositionGraphV1(
        project_id=spec.project_meta.id,
        total_duration_ms=4600,
        safe_zone_profile="universal",
        safe_area=RectPx(x=60, y=250, width=840, height=1120),
        auto_paid_placement_triggered=True,
    )
    manifest = exporter.build_export_manifest(spec, graph)
    assert manifest["youtube_shorts"]["privacyStatus"] == "private"
    assert manifest["youtube_shorts"]["hasPaidProductPlacement"] is True
    assert manifest["youtube_shorts"]["requires_synthetic_disclosure"] is True
    assert manifest["youtube_shorts"]["studio_deep_link"] is not None
    assert manifest["instagram_reels"]["caption_valid"] is True
    assert manifest["tiktok"]["caption_valid"] is True


@pytest.mark.asyncio
async def test_hook_bus_priority_modification_and_error_isolation() -> None:
    bus = HookBus()
    call_order: list[str] = []

    def handler_late(payload: dict[str, Any]) -> dict[str, Any]:
        call_order.append("late")
        return {**payload, "steps": [*payload.get("steps", []), "late"]}

    async def handler_early(payload: dict[str, Any]) -> dict[str, Any]:
        call_order.append("early")
        return {**payload, "steps": [*payload.get("steps", []), "early"]}

    def handler_broken_non_critical(payload: dict[str, Any]) -> dict[str, Any]:
        _ = payload
        call_order.append("broken")
        raise RuntimeError("non-critical boom")

    bus.subscribe(HookEvent.BEFORE_RENDER, "late", handler_late, priority=50)
    bus.subscribe(HookEvent.BEFORE_RENDER, "early", handler_early, priority=10)
    bus.subscribe(
        HookEvent.BEFORE_RENDER,
        "broken",
        handler_broken_non_critical,
        priority=25,
        critical=False,
    )

    out, errors = await bus.emit(HookEvent.BEFORE_RENDER, {"project_id": "p1"})
    assert call_order == ["early", "broken", "late"]
    assert out["steps"] == ["early", "late"]
    assert len(errors) == 1
    assert errors[0]["subscriber_id"] == "broken"
    assert errors[0]["error_type"] == "RuntimeError"

    # Critical handler must propagate exceptions
    def handler_critical_fail(payload: dict[str, Any]) -> dict[str, Any]:
        _ = payload
        raise ValueError("critical gate failed")

    bus.subscribe(
        HookEvent.BEFORE_TTS_SPEND,
        "budget_gate",
        handler_critical_fail,
        priority=1,
        critical=True,
    )
    with pytest.raises(ValueError, match="critical gate failed"):
        await bus.emit(HookEvent.BEFORE_TTS_SPEND, {"credits": 100})


@pytest.mark.asyncio
async def test_hook_bus_deepcopy_isolates_failing_non_critical_mutations() -> None:
    bus = HookBus()

    def mutating_and_failing_handler(payload: dict[str, Any]) -> dict[str, Any]:
        payload["items"].append("corrupted_item")
        payload["nested"]["flag"] = "poisoned"
        raise RuntimeError("boom after partial mutation")

    def observer_handler(payload: dict[str, Any]) -> dict[str, Any]:
        return {
            **payload,
            "items": [*payload["items"], "clean_item"],
        }

    bus.subscribe(
        HookEvent.BEFORE_COMPOSE_LAYERS,
        "poisoner",
        mutating_and_failing_handler,
        priority=10,
        critical=False,
    )
    bus.subscribe(
        HookEvent.BEFORE_COMPOSE_LAYERS,
        "observer",
        observer_handler,
        priority=20,
        critical=False,
    )

    initial_payload = {"items": ["orig"], "nested": {"flag": "ok"}}
    out, errors = await bus.emit(HookEvent.BEFORE_COMPOSE_LAYERS, initial_payload)

    assert len(errors) == 1
    assert errors[0]["subscriber_id"] == "poisoner"
    assert out["items"] == ["orig", "clean_item"]
    assert out["nested"]["flag"] == "ok"
    # Caller's original dict is also untouched
    assert initial_payload == {"items": ["orig"], "nested": {"flag": "ok"}}
