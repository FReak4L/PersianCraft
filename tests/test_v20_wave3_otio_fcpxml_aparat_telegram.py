"""Tests for PersianCraft v2.0 Wave 3A: OTIO v0.16, FCPXML 1.10, Aparat, and Telegram export."""

from __future__ import annotations

import asyncio
import json
import re
from fractions import Fraction
from pathlib import Path
from typing import Literal

import pytest
from defusedxml import ElementTree as DefusedET
from fastapi.testclient import TestClient

from persiancraft.api.app import create_app
from persiancraft.core.container import build_container
from persiancraft.core.domain import (
    BeatSpec,
    CompositionGraphV1,
    DisclosureProfile,
    OverlayLayerType,
    PluginKind,
    ProjectMeta,
    ProjectSpecV1,
    RectPx,
    ResolvedOverlayLayer,
    SafeZonePolicy,
    TimeWindowMs,
    VoiceProvenance,
)
from persiancraft.core.plugins import ExportPublishProvider
from persiancraft.core.security import hash_password
from persiancraft.core.settings import Settings
from persiancraft.mcp_server import PersianCraftMcpToolset
from persiancraft.pipeline.runner import (
    ModularPipelineRunner,
    PipelineExecutionError,
    PipelineRunOptions,
)
from persiancraft.providers.export import (
    MultiPlatformExportProvider,
    OpenTimelineExportProvider,
)
from persiancraft.providers.export.adapters import (
    _ms_to_frames,
    _sanitize_asset_ref,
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


def _parse_fcpxml_safe(fcpxml_text: str):
    assert fcpxml_text.startswith('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n')
    stripped = fcpxml_text.replace("<!DOCTYPE fcpxml>\n", "", 1)
    return DefusedET.fromstring(stripped)


def _parse_rational_seconds(value: str) -> Fraction:
    match = re.fullmatch(r"(\d+)(?:/(\d+))?s", value)
    assert match is not None, f"Invalid FCPXML rational time: {value!r}"
    num = int(match.group(1))
    den = int(match.group(2)) if match.group(2) is not None else 1
    return Fraction(num, den)


def test_multi_platform_aparat_16x9_and_9x16_and_capabilities() -> None:
    provider = MultiPlatformExportProvider()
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


@pytest.mark.parametrize("fps", [30, 60])
def test_otio_v016_schema_exact_rational_frames_transitions_and_persian_rtl(
    fps: Literal[30, 60],
) -> None:
    exporter = OpenTimelineExportProvider()
    assert isinstance(exporter, ExportPublishProvider)
    health = exporter.healthcheck()
    assert health == {
        "ok": True,
        "formats": ["otio", "fcpxml"],
        "otio_schema": "Timeline.1",
        "fcpxml_version": "1.10",
        "zero_cpp_deps": True,
    }

    ad_layer = ResolvedOverlayLayer(
        id="sponsor_card",
        layer_type=OverlayLayerType.SPONSOR_BANNER,
        source="ad_campaign",
        plugin_id="sponsor_ad_overlay",
        z_index=80,
        rect=RectPx(x=80, y=300, width=400, height=120),
        opacity=0.95,
        time_window=TimeWindowMs(start_ms=1000, end_ms=3500),
        safe_zone_policy=SafeZonePolicy.STRICT,
        safe_zone_ok=True,
        is_paid_promotion=True,
    )
    spec, graph = _make_spec_and_graph(fps=fps, layers=[ad_layer])

    otio_str = exporter.dump_otio_json(
        spec,
        graph,
        audio_asset_ref="audio/narration_master.wav",
    )
    # Persian RTL & ZWNJ preserved unescaped in JSON
    assert "پرشین\u200cکرفت" in otio_str
    assert "برمی\u200cگردم" in otio_str

    otio = json.loads(otio_str)
    assert otio["OTIO_SCHEMA"] == "Timeline.1"
    assert otio["global_start_time"] == {
        "OTIO_SCHEMA": "RationalTime.1",
        "rate": float(fps),
        "value": 0.0,
    }
    assert otio["tracks"]["OTIO_SCHEMA"] == "Stack.1"
    tracks = otio["tracks"]["children"]
    assert len(tracks) == 2

    video_track, audio_track = tracks
    assert video_track["OTIO_SCHEMA"] == "Track.1"
    assert video_track["kind"] == "Video"
    assert audio_track["OTIO_SCHEMA"] == "Track.1"
    assert audio_track["kind"] == "Audio"

    clips = [c for c in video_track["children"] if c["OTIO_SCHEMA"] == "Clip.2"]
    transitions = [c for c in video_track["children"] if c["OTIO_SCHEMA"] == "Transition.1"]
    assert len(clips) == 3
    assert len(transitions) == 2

    # Exact integer frame summation invariant
    expected_frames = [_ms_to_frames(b.target_duration_ms, fps, min_frames=1) for b in spec.beats]
    expected_total = sum(expected_frames)
    clip_durations = [int(c["source_range"]["duration"]["value"]) for c in clips]
    assert clip_durations == expected_frames
    assert sum(clip_durations) == expected_total
    assert otio["metadata"]["persiancraft"]["total_frames"] == expected_total

    # Audio master clip spans exact total_frames and uses OTIO v0.16 Clip.2 media_references
    assert len(audio_track["children"]) == 1
    audio_clip = audio_track["children"][0]
    assert audio_clip["OTIO_SCHEMA"] == "Clip.2"
    assert int(audio_clip["source_range"]["duration"]["value"]) == expected_total
    assert "media_reference" not in audio_clip
    assert audio_clip["active_media_reference_key"] == "DEFAULT_MEDIA"
    assert set(audio_clip["media_references"].keys()) == {"DEFAULT_MEDIA"}
    assert audio_clip["media_references"]["DEFAULT_MEDIA"]["OTIO_SCHEMA"] == "ExternalReference.1"
    assert (
        audio_clip["media_references"]["DEFAULT_MEDIA"]["target_url"]
        == "assets/audio/narration_master.wav"
    )
    assert len(audio_track["markers"]) == 1
    assert audio_track["markers"][0]["OTIO_SCHEMA"] == "Marker.2"
    assert audio_track["markers"][0]["color"] == "ORANGE"

    # Every video Clip.2 uses Clip.2 media_references + active_media_reference_key (no legacy key)
    for clip in clips:
        assert "media_reference" not in clip
        assert clip["active_media_reference_key"] == "DEFAULT_MEDIA"
        assert set(clip["media_references"].keys()) == {"DEFAULT_MEDIA"}

    # Media refs: b1 has ExternalReference.1, b2 procedural has MissingReference.1, b3 keeps assets/
    assert clips[0]["media_references"]["DEFAULT_MEDIA"]["OTIO_SCHEMA"] == "ExternalReference.1"
    assert (
        clips[0]["media_references"]["DEFAULT_MEDIA"]["target_url"]
        == "assets/scenes/hook_card.png"
    )
    assert clips[1]["media_references"]["DEFAULT_MEDIA"]["OTIO_SCHEMA"] == "MissingReference.1"
    assert clips[2]["media_references"]["DEFAULT_MEDIA"]["target_url"] == "assets/outro_plate.mp4"

    # Hook beat has [hook] Marker.2 + caption Marker.2
    hook_markers = clips[0]["markers"]
    assert any(m["OTIO_SCHEMA"] == "Marker.2" and m["name"] == "[hook]" for m in hook_markers)
    assert any(
        m["OTIO_SCHEMA"] == "Marker.2" and "عوض می\u200cکنه" in m["name"] for m in hook_markers
    )


def test_otio_transition_offsets_clamped_on_short_beats() -> None:
    exporter = OpenTimelineExportProvider()
    beats = [
        BeatSpec(
            id="short1",
            index=0,
            is_hook=True,
            display_text="شروع سریع",
            tts_text="شروع سریع",
            target_duration_ms=400,  # 24 frames @ 60fps
        ),
        BeatSpec(
            id="short2",
            index=1,
            display_text="ادامه سریع",
            tts_text="ادامه سریع",
            target_duration_ms=400,  # 24 frames @ 60fps
            transition_in="crossfade",
            transition_ms=1200,  # 72 frames requested >> 24 frames!
        ),
    ]
    spec, graph = _make_spec_and_graph(fps=60, beats=beats)
    otio = exporter.build_otio_dict(spec, graph)
    video_children = otio["tracks"]["children"][0]["children"]
    transitions = [c for c in video_children if c["OTIO_SCHEMA"] == "Transition.1"]
    assert len(transitions) == 1
    trans = transitions[0]
    assert trans["transition_type"] == "SMPTE_Dissolve"
    # Half of 24 frames = 12 frames max on each side
    assert trans["in_offset"]["value"] <= 12.0
    assert trans["out_offset"]["value"] <= 12.0
    assert trans["in_offset"]["value"] == 12.0
    assert trans["out_offset"]["value"] == 12.0


@pytest.mark.parametrize("fps", [30, 60])
def test_fcpxml_1_10_valid_xml_rational_timing_and_injection_safety(
    fps: Literal[30, 60],
) -> None:
    exporter = OpenTimelineExportProvider()
    evil_text = 'تست <script>alert("xss")</script> & \'quote\' \x00\x07 برمی\u200cگردم'
    beats = [
        BeatSpec(
            id="b1",
            index=0,
            is_hook=True,
            display_text=evil_text,
            tts_text="تست امنیتی",
            target_duration_ms=2000,
            asset_refs=["clips/intro.mp4"],
        ),
        BeatSpec(
            id="b2",
            index=1,
            display_text="صحنه دوم <tag>&\"'",
            tts_text="صحنه دوم",
            target_duration_ms=1500,
            asset_refs=[],
        ),
    ]
    spec, graph = _make_spec_and_graph(
        title='پروژه <evil>&"\'\x00 تست',
        fps=fps,
        aspect_ratio="16:9",
        beats=beats,
    )

    fcpxml_str = exporter.build_fcpxml_str(
        spec,
        graph,
        audio_asset_ref="audio/master.flac",
    )
    assert "\x00" not in fcpxml_str
    assert "\x07" not in fcpxml_str

    root = _parse_fcpxml_safe(fcpxml_str)
    assert root.tag == "fcpxml"
    assert root.attrib["version"] == "1.10"

    # Zero injected <script> elements anywhere in parsed tree
    assert root.findall(".//script") == []

    fmt = root.find("./resources/format[@id='r1']")
    assert fmt is not None
    assert fmt.attrib["frameDuration"] == f"1/{fps}s"
    assert fmt.attrib["width"] == "1920"
    assert fmt.attrib["height"] == "1080"
    assert fmt.attrib["colorSpace"] == "1-1-1 (Rec. 709)"

    # Sequence duration matches exact sum of spine beat durations
    seq = root.find("./library/event/project/sequence")
    assert seq is not None
    spine = seq.find("./spine")
    assert spine is not None
    spine_items = list(spine)
    assert len(spine_items) == 2
    assert spine_items[0].tag == "asset-clip"
    assert spine_items[1].tag == "gap"

    running_offset = Fraction(0, 1)
    for item in spine_items:
        item_offset = _parse_rational_seconds(item.attrib["offset"])
        item_dur = _parse_rational_seconds(item.attrib["duration"])
        assert item_offset == running_offset
        assert item.attrib["duration"].endswith(f"/{fps}s")
        running_offset += item_dur
    assert _parse_rational_seconds(seq.attrib["duration"]) == running_offset

    # Marker preserves sanitized Persian text & escaped special chars without NUL/BEL
    markers = spine_items[0].findall("./marker")
    caption_vals = [m.attrib["value"] for m in markers]
    assert "[hook]" in caption_vals
    assert any(
        '<script>alert("xss")</script>' in val and "برمی\u200cگردم" in val and "\x00" not in val
        for val in caption_vals
    )

    # Attached master narration audio clip on lane="-1"
    audio_clips = root.findall(".//asset-clip[@lane='-1']")
    assert len(audio_clips) == 1
    assert _parse_rational_seconds(audio_clips[0].attrib["duration"]) == running_offset


def test_unsafe_asset_refs_and_prefix_rejected_cleanly() -> None:
    exporter = OpenTimelineExportProvider()
    unsafe_refs = [
        "../../etc/passwd",
        "file:///etc/passwd",
        "/etc/shadow",
        "clips\\..\\secret.mp4",
        "clips/bad\x00name.png",
        "https://evil.example/a.mp4",
        "clips/%2e%2e/secret.png",
        ".env",
    ]
    for bad in unsafe_refs:
        assert _sanitize_asset_ref(bad) is None

    assert _sanitize_asset_ref("scenes/hero.png") == "assets/scenes/hero.png"
    assert _sanitize_asset_ref("assets/hero.png") == "assets/hero.png"
    assert _sanitize_asset_ref("hero.png", media_dir_prefix="media/p1") == "media/p1/hero.png"

    with pytest.raises(ValueError, match="media_dir_prefix"):
        _sanitize_asset_ref("hero.png", media_dir_prefix="../../etc")
    with pytest.raises(ValueError, match="media_dir_prefix"):
        _sanitize_asset_ref("hero.png", media_dir_prefix="file:///tmp")
    with pytest.raises(ValueError, match="fps"):
        _ms_to_frames(1000, 0)

    beats = [
        BeatSpec(
            id="b_traversal",
            index=0,
            is_hook=True,
            display_text="تست مسیر ناامن",
            tts_text="تست مسیر ناامن",
            asset_refs=["../../etc/passwd"],
        ),
        BeatSpec(
            id="b_file_uri",
            index=1,
            display_text="تست فایل یوآرآی",
            tts_text="تست فایل یوآرآی",
            asset_refs=["file:///etc/passwd"],
        ),
    ]
    spec, graph = _make_spec_and_graph(beats=beats)
    otio_json = exporter.dump_otio_json(spec, graph, audio_asset_ref="file:///etc/passwd")
    fcpxml_str = exporter.build_fcpxml_str(spec, graph, audio_asset_ref="../../etc/passwd")

    assert "etc/passwd" not in otio_json
    assert "file://" not in otio_json
    assert "etc/passwd" not in fcpxml_str
    assert "file://" not in fcpxml_str

    otio = json.loads(otio_json)
    video_clips = [
        c for c in otio["tracks"]["children"][0]["children"] if c["OTIO_SCHEMA"] == "Clip.2"
    ]
    assert all(
        "media_reference" not in c
        and c["active_media_reference_key"] == "DEFAULT_MEDIA"
        and c["media_references"]["DEFAULT_MEDIA"]["OTIO_SCHEMA"] == "MissingReference.1"
        for c in video_clips
    )
    narration_clip = otio["tracks"]["children"][1]["children"][0]
    assert "media_reference" not in narration_clip
    assert narration_clip["active_media_reference_key"] == "DEFAULT_MEDIA"
    assert (
        narration_clip["media_references"]["DEFAULT_MEDIA"]["OTIO_SCHEMA"]
        == "MissingReference.1"
    )

    root = _parse_fcpxml_safe(fcpxml_str)
    spine = root.find("./library/event/project/sequence/spine")
    assert spine is not None
    assert all(child.tag == "gap" for child in spine)
    assert root.findall("./resources/asset") == []


def test_atomic_write_exports_and_container_registration(tmp_path: Path) -> None:
    container = build_container(_make_settings(tmp_path))

    # multi_platform_export stays primary (priority 10), opentimeline_export is secondary (20)
    primary = container.registry.resolve(PluginKind.EXPORT)
    assert primary.manifest.id == "multi_platform_export"

    chain = container.registry.resolve_chain(PluginKind.EXPORT)
    assert [p.manifest.id for p in chain] == ["multi_platform_export", "opentimeline_export"]

    otio_plugin = container.registry.get("opentimeline_export")
    assert isinstance(otio_plugin, OpenTimelineExportProvider)
    assert isinstance(otio_plugin, ExportPublishProvider)

    spec, graph = _make_spec_and_graph(project_id="proj_atomic_export_01", fps=60)
    manifest = otio_plugin.build_export_manifest(
        spec,
        graph,
        audio_asset_ref="audio/voice.wav",
    )
    assert manifest["formats"] == ["otio", "fcpxml"]
    assert manifest["clip_count"] == 3
    assert manifest["fps"] == 60
    assert manifest["total_frames"] == sum(
        _ms_to_frames(b.target_duration_ms, 60, min_frames=1) for b in spec.beats
    )

    out_dir = tmp_path / "agency_exports"
    written = otio_plugin.write_exports(
        spec,
        graph,
        out_dir,
        audio_asset_ref="audio/voice.wav",
    )
    otio_path = Path(written["otio_path"])
    fcpxml_path = Path(written["fcpxml_path"])
    assert otio_path == out_dir.resolve() / "proj_atomic_export_01.otio"
    assert fcpxml_path == out_dir.resolve() / "proj_atomic_export_01.fcpxml"
    assert otio_path.is_file()
    assert fcpxml_path.is_file()
    assert written["otio_bytes"] == len(otio_path.read_bytes())
    assert written["fcpxml_bytes"] == len(fcpxml_path.read_bytes())

    # No lingering temporary files left behind
    assert sorted(p.name for p in out_dir.iterdir()) == [
        "proj_atomic_export_01.fcpxml",
        "proj_atomic_export_01.otio",
    ]

    # Files on disk parse cleanly
    parsed_otio = json.loads(otio_path.read_text(encoding="utf-8"))
    assert parsed_otio["OTIO_SCHEMA"] == "Timeline.1"
    parsed_fcpxml = _parse_fcpxml_safe(fcpxml_path.read_text(encoding="utf-8"))
    assert parsed_fcpxml.attrib["version"] == "1.10"

    # Unsafe project_id (e.g. via model_construct) is rejected by write_exports
    unsafe_meta = spec.project_meta.model_copy(update={"id": "../escape"})
    unsafe_spec = spec.model_copy(update={"project_meta": unsafe_meta})
    with pytest.raises(ValueError, match="Unsafe project_id"):
        otio_plugin.write_exports(unsafe_spec, graph, out_dir)


def test_publish_sheet_capability_filtering_never_falls_back_to_opentimeline(
    tmp_path: Path,
) -> None:
    """Finding #3: disabling multi_platform_export never falls back to opentimeline_export."""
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

    # 1) HTTP /api/v1/projects/{id}/export-plan returns HTTP 400 (never OTIO fallback)
    app = create_app(settings)
    with TestClient(app) as client:
        app_container = app.state.container
        otio_plugin = app_container.registry.get("opentimeline_export")
        assert "publish_sheet" not in otio_plugin.manifest.capabilities
        assert "youtube_shorts" not in otio_plugin.manifest.capabilities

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

        # Disable multi_platform_export while opentimeline_export stays enabled
        app_container.registry.configure("multi_platform_export", enabled=False)

        assert resolve_publish_sheet_exporter(app_container.registry) is None
        # Direct lookup of opentimeline_export continues to work cleanly
        assert app_container.registry.get("opentimeline_export").manifest.enabled is True

        resp = client.post(f"/api/v1/projects/{spec.project_meta.id}/export-plan")
        assert resp.status_code == 400
        assert "No publish-sheet export provider is enabled" in resp.json()["detail"]

    # 2) MCP export_nle_and_platforms and PipelineRunner with fresh container
    container = build_container(settings)
    container.registry.configure("multi_platform_export", enabled=False)
    assert resolve_publish_sheet_exporter(container.registry) is None
    assert container.registry.get("opentimeline_export").manifest.enabled is True

    toolset = PersianCraftMcpToolset(container)
    mcp_res = asyncio.run(toolset.export_nle_and_platforms(spec.project_meta.id))
    assert mcp_res["ok"] is False
    assert mcp_res["error"]["code"] == "export_provider_unavailable"
    assert mcp_res["error"]["status_code"] == 400

    # 3) Pipeline runner refuses to substitute opentimeline_export into publish-sheet metadata
    runner = ModularPipelineRunner(container)
    with pytest.raises(PipelineExecutionError) as exc_info:
        asyncio.run(runner.run(spec.project_meta.id, PipelineRunOptions(dry_run=True)))
    assert exc_info.value.code == "export_provider_unavailable"
    assert exc_info.value.status_code == 400


def test_fcpxml_1_10_media_rep_child_and_no_asset_src_attribute() -> None:
    """Finding #5: FCPXML 1.10 <asset> omits src attr and uses child <media-rep>."""
    exporter = OpenTimelineExportProvider()
    spec, graph = _make_spec_and_graph(fps=60)
    fcpxml_str = exporter.build_fcpxml_str(
        spec,
        graph,
        audio_asset_ref="audio/narration_master.wav",
    )
    root = _parse_fcpxml_safe(fcpxml_str)
    assets = root.findall("./resources/asset")
    assert len(assets) == 3  # 2 video assets (b1, b3) + 1 narration audio asset

    seen_srcs: set[str] = set()
    for asset in assets:
        assert "src" not in asset.attrib, f"<asset> must not carry src attr: {asset.attrib}"
        media_reps = asset.findall("./media-rep")
        assert len(media_reps) == 1
        rep = media_reps[0]
        assert rep.attrib["kind"] == "original-media"
        seen_srcs.add(rep.attrib["src"])

    assert seen_srcs == {
        "assets/scenes/hook_card.png",
        "assets/outro_plate.mp4",
        "assets/audio/narration_master.wav",
    }


def test_fcpxml_1_10_preserves_supported_transitions_and_reports_downgrades() -> None:
    """Finding #6: supported transitions emit FCPXML effects; unsupported ones downgrade."""
    exporter = OpenTimelineExportProvider()
    beats = [
        BeatSpec(
            id="b0",
            index=0,
            is_hook=True,
            display_text="شروع ویدیو",
            tts_text="شروع ویدیو",
            target_duration_ms=2000,
            asset_refs=["clips/b0.mp4"],
        ),
        BeatSpec(
            id="b1_crossfade",
            index=1,
            display_text="انتقال دیزالو",
            tts_text="انتقال دیزالو",
            target_duration_ms=2000,
            transition_in="crossfade",
            transition_ms=400,
            asset_refs=["clips/b1.mp4"],
        ),
        BeatSpec(
            id="b2_wipe",
            index=2,
            display_text="انتقال وایپ",
            tts_text="انتقال وایپ",
            target_duration_ms=2000,
            transition_in="wipe",
            transition_ms=300,
            asset_refs=[],
        ),
        BeatSpec(
            id="b3_slide",
            index=3,
            display_text="انتقال اسلاید",
            tts_text="انتقال اسلاید",
            target_duration_ms=2000,
            transition_in="slide_rtl",
            transition_ms=300,
            asset_refs=["clips/b3.mp4"],
        ),
        BeatSpec(
            id="b4_crossfade_dup",
            index=4,
            display_text="دیزالو دوم",
            tts_text="دیزالو دوم",
            target_duration_ms=2000,
            transition_in="crossfade",
            transition_ms=300,
            asset_refs=["clips/b4.mp4"],
        ),
        BeatSpec(
            id="b5_zoom_downgrade",
            index=5,
            display_text="انتقال زوم بدون پشتیبانی",
            tts_text="انتقال زوم بدون پشتیبانی",
            target_duration_ms=2000,
            transition_in="zoom_through",
            transition_ms=350,
            asset_refs=["clips/b5.mp4"],
        ),
        BeatSpec(
            id="b6_zero_frame_downgrade",
            index=6,
            display_text="انتقال کوتاه‌تر از یک فریم",
            tts_text="انتقال کوتاه‌تر از یک فریم",
            target_duration_ms=2000,
            transition_in="crossfade",
            transition_ms=10,  # 10ms @ 30fps -> 0 frames
            asset_refs=["clips/b6.mp4"],
        ),
    ]
    spec, graph = _make_spec_and_graph(fps=30, beats=beats)

    manifest = exporter.build_export_manifest(spec, graph)
    downgraded = manifest["fcpxml_downgraded_transitions"]
    assert len(downgraded) == 2
    assert downgraded[0]["beat_id"] == "b5_zoom_downgrade"
    assert downgraded[0]["requested_transition"] == "zoom_through"
    assert downgraded[0]["fallback"] == "cut"
    assert downgraded[0]["reason"] == "unsupported_fcpxml_transition"

    assert downgraded[1]["beat_id"] == "b6_zero_frame_downgrade"
    assert downgraded[1]["requested_transition"] == "crossfade"
    assert downgraded[1]["fallback"] == "cut"
    assert downgraded[1]["reason"] == "transition_duration_under_one_frame"

    root = _parse_fcpxml_safe(manifest["fcpxml_xml"])
    effects = root.findall("./resources/effect")
    effect_ids = [e.attrib["id"] for e in effects]
    # Duplicate crossfade must emit r_fx_crossfade only once in <resources>
    assert effect_ids == ["r_fx_crossfade", "r_fx_wipe", "r_fx_slide"]
    effect_by_id = {e.attrib["id"]: e for e in effects}
    assert effect_by_id["r_fx_crossfade"].attrib["name"] == "Cross Dissolve"
    assert effect_by_id["r_fx_wipe"].attrib["name"] == "Wipe"
    assert effect_by_id["r_fx_slide"].attrib["name"] == "Slide"

    spine = root.find("./library/event/project/sequence/spine")
    assert spine is not None
    children = list(spine)
    # 7 beats + 4 supported transitions (b1, b2, b3, b4) = 11 elements in <spine>
    assert len(children) == 11
    spine_tags = [c.tag for c in children]
    assert spine_tags == [
        "asset-clip",  # b0
        "transition",  # crossfade before b1
        "asset-clip",  # b1
        "transition",  # wipe before b2
        "gap",  # b2
        "transition",  # slide_rtl before b3
        "asset-clip",  # b3
        "transition",  # crossfade before b4
        "asset-clip",  # b4
        "asset-clip",  # b5 (downgraded zoom_through -> no <transition>)
        "asset-clip",  # b6 (downgraded 0-frame crossfade -> no <transition>)
    ]

    transitions = [c for c in children if c.tag == "transition"]
    assert [t.attrib["name"] for t in transitions] == [
        "Cross Dissolve",
        "Wipe",
        "Slide",
        "Cross Dissolve",
    ]
    filter_refs = [t.find("./filter-video") for t in transitions]
    assert all(fv is not None for fv in filter_refs)
    assert [fv.attrib["ref"] for fv in filter_refs if fv is not None] == [
        "r_fx_crossfade",
        "r_fx_wipe",
        "r_fx_slide",
        "r_fx_crossfade",
    ]

    # Downgraded beats carry explicit <note> and <marker> annotations
    b5_elem = children[9]
    b5_note = b5_elem.find("./note")
    assert b5_note is not None and b5_note.text is not None
    assert (
        "transition_downgraded: zoom_through -> cut (unsupported_fcpxml_transition)"
        in b5_note.text
    )
    b5_markers = [m.attrib["value"] for m in b5_elem.findall("./marker")]
    assert any("transition_downgraded: zoom_through -> cut" in val for val in b5_markers)

    b6_elem = children[10]
    b6_note = b6_elem.find("./note")
    assert b6_note is not None and b6_note.text is not None
    assert (
        "transition_downgraded: crossfade -> cut (transition_duration_under_one_frame)"
        in b6_note.text
    )
    b6_markers = [m.attrib["value"] for m in b6_elem.findall("./marker")]
    assert any("transition_downgraded: crossfade -> cut" in val for val in b6_markers)


@pytest.mark.parametrize(
    ("first_beat_assets", "expected_root_tag"),
    [
        (["scenes/hook_intro.mp4"], "asset-clip"),
        ([], "gap"),
    ],
)
def test_fcpxml_1_10_dtd_child_order_note_connected_audio_then_markers(
    first_beat_assets: list[str],
    expected_root_tag: str,
) -> None:
    """Finding #7: beat 0 DTD order is <note> -> <asset-clip lane='-1'> -> <marker>*."""
    exporter = OpenTimelineExportProvider()
    beats = [
        BeatSpec(
            id="b0_hook",
            index=0,
            is_hook=True,
            display_text="هوک فارسی با نیم\u200cفاصله",
            tts_text="هوک فارسی",
            target_duration_ms=2000,
            asset_refs=first_beat_assets,
        ),
        BeatSpec(
            id="b1_body",
            index=1,
            display_text="ادامه داستان",
            tts_text="ادامه داستان",
            target_duration_ms=1500,
            asset_refs=[],
        ),
    ]
    spec, graph = _make_spec_and_graph(fps=60, beats=beats)
    fcpxml_str = exporter.build_fcpxml_str(
        spec,
        graph,
        audio_asset_ref="audio/narration_master.wav",
    )
    root = _parse_fcpxml_safe(fcpxml_str)
    spine = root.find("./library/event/project/sequence/spine")
    assert spine is not None
    beat0 = list(spine)[0]
    assert beat0.tag == expected_root_tag

    child_tags = [child.tag for child in list(beat0)]
    assert child_tags == ["note", "asset-clip", "marker", "marker"]
    assert list(beat0)[1].attrib["lane"] == "-1"
    assert list(beat0)[2].attrib["value"] == "[hook]"
    assert list(beat0)[3].attrib["value"] == "هوک فارسی با نیم\u200cفاصله"
