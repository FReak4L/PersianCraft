"""PersianCraft v2.0 Wave 1 Track A tests: multi-aspect, safe zones, themes, linter, matting."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from persiancraft.compositor.graph import (
    DEFAULT_SAFE_ZONES,
    CompositionGraphBuilder,
    check_safe_zone,
    load_safe_zones,
    resolve_layer_rect,
)
from persiancraft.compositor.linter import ProjectLinter
from persiancraft.core.domain import (
    ASPECT_RATIO_DIMENSIONS,
    AnchorPosition,
    AspectRatio,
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
    SafeZoneProfileName,
    VoiceProvenance,
)
from persiancraft.core.themes import (
    REQUIRED_CSS_VARS,
    RenderProfileSpec,
    ThemePackV2,
    distill_style_pack_from_video,
    list_theme_packs,
    load_theme_pack,
    resolve_theme_tokens,
    validate_theme_pack,
)
from persiancraft.providers.media.matting import CommercialMattingProvider
from persiancraft.providers.overlays.builtin_layers import (
    BuiltinOverlayProvider,
    SponsorAdOverlayProvider,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"

EXPECTED_9_THEMES = [
    "blueprint_puppet",
    "cutaway",
    "cutaway_studio",
    "editorial_noir_gold",
    "fintech_terminal",
    "manhwa_ink_comic",
    "retro_desk",
    "swiss_minimal_paper",
    "terminal_obsidian",
]


def _make_clean_beat(
    beat_id: str,
    index: int,
    *,
    is_hook: bool = False,
    text: str = "تست فارسی کوتاه و روان",
    duration_ms: int = 2500,
) -> BeatSpec:
    return BeatSpec(
        id=beat_id,
        index=index,
        is_hook=is_hook,
        display_text=text,
        tts_text=text,
        target_duration_ms=duration_ms,
    )


# ---------------------------------------------------------------------------
# 1. Multi-Aspect Domain, RectPx, Safe Zones, Graph Builder & Builtin Layers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("aspect_ratio", "expected_w", "expected_h", "safe_profile", "expected_safe"),
    [
        ("9:16", 1080, 1920, "universal", RectPx(x=60, y=250, width=840, height=1120)),
        ("16:9", 1920, 1080, "youtube_16x9", RectPx(x=96, y=64, width=1728, height=860)),
        ("16:9", 1920, 1080, "aparat_16x9", RectPx(x=96, y=72, width=1728, height=848)),
        ("4:5", 1080, 1350, "instagram_feed_4x5", RectPx(x=54, y=90, width=972, height=1110)),
        ("1:1", 1080, 1080, "square_1x1", RectPx(x=54, y=72, width=972, height=880)),
    ],
)
def test_multiaspect_project_graph_safe_zones_and_svg_viewbox(
    aspect_ratio: AspectRatio,
    expected_w: int,
    expected_h: int,
    safe_profile: SafeZoneProfileName,
    expected_safe: RectPx,
) -> None:
    assert ASPECT_RATIO_DIMENSIONS[aspect_ratio] == (expected_w, expected_h)

    meta = ProjectMeta(
        id=f"proj_{safe_profile}",
        title="تست چندابعادی",
        aspect_ratio=aspect_ratio,
        safe_zone_profile=safe_profile,
    )
    assert meta.width == expected_w
    assert meta.height == expected_h
    assert meta.format_profile == "shorts"

    brand_kit = BrandKitSpec(
        id=f"bk_{safe_profile}",
        name="برند تست",
        safe_zone_profile=safe_profile,
    )
    assert brand_kit.safe_zone_profile == safe_profile

    progress_layer = OverlayLayerSpec(
        id="top_progress",
        layer_type=OverlayLayerType.PROGRESS_BAR,
        anchor=AnchorPosition.TOP_LEFT,
        margin_x=0,
        margin_y=0,
        safe_zone_policy=SafeZonePolicy.EXEMPT,
    )
    mask_layer = OverlayLayerSpec(
        id="debug_mask",
        layer_type=OverlayLayerType.SAFE_ZONE_MASK,
        anchor=AnchorPosition.TOP_LEFT,
        margin_x=0,
        margin_y=0,
        safe_zone_policy=SafeZonePolicy.EXEMPT,
    )
    spec = ProjectSpecV1(
        project_meta=meta,
        beats=[_make_clean_beat("b0", 0, is_hook=True)],
        custom_overlays=[progress_layer, mask_layer],
    )

    zones_from_disk = load_safe_zones(CONFIG_DIR / "safe_zones.json")
    assert zones_from_disk[safe_profile] == expected_safe
    assert DEFAULT_SAFE_ZONES[safe_profile] == expected_safe

    graph = CompositionGraphBuilder().compile(
        spec,
        brand_kit=brand_kit,
        safe_zones_path=CONFIG_DIR / "safe_zones.json",
    )
    assert graph.aspect_ratio == aspect_ratio
    assert graph.width == expected_w
    assert graph.height == expected_h
    assert graph.safe_area == expected_safe

    layers_by_id = {ly.id: ly for ly in graph.layers}
    assert layers_by_id["top_progress"].rect == RectPx(x=0, y=0, width=expected_w, height=10)
    assert layers_by_id["debug_mask"].rect == RectPx(x=0, y=0, width=expected_w, height=expected_h)
    assert layers_by_id["top_progress"].safe_zone_ok is True
    assert layers_by_id["debug_mask"].safe_zone_ok is True

    # System RTL captions must fit inside the per-aspect safe area
    captions = layers_by_id["system_rtl_captions"]
    assert captions.safe_zone_ok is True
    assert captions.rect.x >= expected_safe.x
    assert captions.rect.x2 <= expected_safe.x2
    assert captions.rect.y >= expected_safe.y
    assert captions.rect.y2 <= expected_safe.y2

    # BuiltinOverlayProvider SVG viewBox scales cleanly for every aspect ratio
    provider = BuiltinOverlayProvider()
    prog_desc = provider.build_render_descriptor(
        progress_layer, canvas_width=expected_w, canvas_height=expected_h
    )
    assert f'viewBox="0 0 {expected_w} 10"' in prog_desc["html"]

    mask_desc = provider.build_render_descriptor(
        mask_layer,
        canvas_width=expected_w,
        canvas_height=expected_h,
        safe_area=expected_safe,
    )
    assert f'viewBox="0 0 {expected_w} {expected_h}"' in mask_desc["html"]
    assert f'width="{expected_safe.width}" height="{expected_safe.height}"' in mask_desc["html"]


def test_project_meta_explicit_dimensions_preserved_and_defaults_backward_compatible() -> None:
    default_meta = ProjectMeta(id="proj_v1", title="کلاسیک")
    assert default_meta.aspect_ratio == "9:16"
    assert default_meta.format_profile == "shorts"
    assert (default_meta.width, default_meta.height) == (1080, 1920)

    custom_hd = ProjectMeta(
        id="proj_720p",
        title="ویدیوی ۷۲۰",
        aspect_ratio="16:9",
        width=1280,
        height=720,
    )
    assert (custom_hd.width, custom_hd.height) == (1280, 720)

    rect_4k = RectPx(x=100, y=100, width=3740, height=2060)
    assert rect_4k.x2 == 3840
    assert rect_4k.y2 == 2160
    with pytest.raises(ValidationError):
        RectPx(x=0, y=0, width=3841, height=100)


def test_graph_validates_layer_rects_against_dynamic_canvas_bounds() -> None:
    # Explicit 1920-wide rect placed on a 1080x1080 square canvas must fail canvas bounds check
    oversized = OverlayLayerSpec(
        id="wide_card",
        layer_type=OverlayLayerType.LOWER_THIRD,
        rect=RectPx(x=100, y=100, width=1400, height=120),
        safe_zone_policy=SafeZonePolicy.STRICT,
    )
    oversized_exempt = OverlayLayerSpec(
        id="wide_mask",
        layer_type=OverlayLayerType.SAFE_ZONE_MASK,
        rect=RectPx(x=0, y=0, width=1920, height=1080),
        safe_zone_policy=SafeZonePolicy.EXEMPT,
    )
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(
            id="proj_sq",
            title="مربعی",
            aspect_ratio="1:1",
            safe_zone_profile="square_1x1",
        ),
        beats=[_make_clean_beat("b0", 0, is_hook=True)],
        custom_overlays=[oversized, oversized_exempt],
    )
    graph = CompositionGraphBuilder().compile(spec)
    by_id = {ly.id: ly for ly in graph.layers}
    assert by_id["wide_card"].safe_zone_ok is False
    assert "right" in by_id["wide_card"].safe_zone_violations
    assert by_id["wide_mask"].safe_zone_ok is False
    assert "canvas_right" in by_id["wide_mask"].safe_zone_violations

    # Dynamic resolve_layer_rect scales PROGRESS_BAR & SAFE_ZONE_MASK to 1920x1080
    pb = OverlayLayerSpec(id="pb", layer_type=OverlayLayerType.PROGRESS_BAR)
    assert resolve_layer_rect(pb, canvas_w=1920, canvas_h=1080).width == 1920
    ok_sq, viol_sq = check_safe_zone(
        RectPx(x=100, y=100, width=400, height=200),
        DEFAULT_SAFE_ZONES["square_1x1"],
        SafeZonePolicy.STRICT,
        canvas_w=1080,
        canvas_h=1080,
    )
    assert ok_sq is True
    assert viol_sq == []

    # Default signatures on BuiltinOverlayProvider & SponsorAdOverlayProvider remain intact
    default_pb_desc = BuiltinOverlayProvider().build_render_descriptor(pb)
    assert 'viewBox="0 0 1080 10"' in default_pb_desc["html"]
    sponsor_layer = OverlayLayerSpec(
        id="sp1",
        layer_type=OverlayLayerType.SPONSOR_BANNER,
        rect=RectPx(x=120, y=120, width=800, height=120),
    )
    sp_desc = SponsorAdOverlayProvider().build_render_descriptor(
        sponsor_layer, canvas_width=1920, canvas_height=1080
    )
    assert sp_desc["safe_zone_ok"] is True


# ---------------------------------------------------------------------------
# 2. BeatSpec Backward Compatibility & Polymorphic v2.0 Scene Fields
# ---------------------------------------------------------------------------


def test_beat_spec_backward_compat_and_polymorphic_scene_fields() -> None:
    legacy_beat = BeatSpec(
        id="b_legacy",
        index=0,
        display_text="سلام دنیا",
        tts_text="سلام دنیا",
    )
    assert legacy_beat.scene_type == "blueprint_puppet"
    assert legacy_beat.scene_props == {}
    assert legacy_beat.transition_in == "cut"
    assert legacy_beat.transition_ms == 0

    v2_beat = BeatSpec(
        id="b_chart",
        index=1,
        display_text="رشد بازار در سال جدید",
        tts_text="رشد بازار در سال جدید",
        scene_type="chart_bar_kpi",
        scene_props={"series": [10, 25, 42], "currency": "USD"},
        transition_in="slide_rtl",
        transition_ms=450,
    )
    assert v2_beat.scene_type == "chart_bar_kpi"
    assert v2_beat.scene_props["currency"] == "USD"
    assert v2_beat.transition_in == "slide_rtl"
    assert v2_beat.transition_ms == 450

    # Invalid scene_type (uppercase, traversal, spaces) and out-of-range transition_ms rejected
    for bad_scene in ("BadCamel", "../evil", "a", "has space", "9starts_digit"):
        with pytest.raises(ValidationError):
            BeatSpec(
                id="b_bad",
                index=0,
                display_text="تست",
                tts_text="تست",
                scene_type=bad_scene,
            )
    with pytest.raises(ValidationError):
        BeatSpec(
            id="b_bad_tr",
            index=0,
            display_text="تست",
            tts_text="تست",
            transition_ms=1500,
        )


# ---------------------------------------------------------------------------
# 3. ThemePackV2 Upcaster, 8 Starter Themes, CSS Injection & Traversal Guards
# ---------------------------------------------------------------------------


def test_list_and_load_all_9_starter_theme_packs() -> None:
    packs = list_theme_packs(CONFIG_DIR)
    ids = [p["id"] for p in packs]
    assert ids == EXPECTED_9_THEMES
    assert len(packs) == 9

    for pack in packs:
        assert pack["schema_version"] == "2.0"
        assert pack["name"]
        assert pack["family"]
        assert isinstance(pack["palette"], dict)
        assert isinstance(pack["motion"], dict)
        assert isinstance(pack["captions"], dict)
        css_vars = pack["css_vars"]
        for required_var in REQUIRED_CSS_VARS:
            assert required_var in css_vars, f"{pack['id']} missing {required_var}"
            assert css_vars[required_var]

        # Every palette entry must be a normalized hex color
        for color_key, color_val in pack["palette"].items():
            assert color_val.startswith("#"), f"{pack['id']}.{color_key}={color_val!r}"
            assert len(color_val) in (7, 9)

        # Direct load_theme_pack matches list_theme_packs output
        direct = load_theme_pack(pack["id"], CONFIG_DIR)
        assert direct == pack

    # All 9 starter style packs are now native W3C DTCG 2025.10 schema_version 2.0
    v1_ids = {p["id"] for p in packs if p["source_schema_version"] == "1.0"}
    v2_ids = {p["id"] for p in packs if p["source_schema_version"] == "2.0"}
    assert v1_ids == set()
    assert v2_ids == set(EXPECTED_9_THEMES)
    for pack in packs:
        assert isinstance(pack.get("render_profile"), dict)
        rp = RenderProfileSpec.model_validate(pack["render_profile"])
        assert rp.default_scene_type

    # Legacy user-uploaded v1.0 style-pack JSON still upcasts cleanly to schema_version 2.0
    legacy_v1_raw = {
        "schema_version": "1.0",
        "id": "legacy_user_upload",
        "name": "Legacy User Upload",
        "palette": {
            "background": "#101828",
            "surface": "#1D2939",
            "primary": "#38BDF8",
            "accent": "#F97316",
            "text_primary": "#F8FAFC",
            "text_muted": "#94A3B8",
        },
    }
    upcasted = validate_theme_pack(legacy_v1_raw)
    assert upcasted["schema_version"] == "2.0"
    assert upcasted["source_schema_version"] == "1.0"
    assert isinstance(upcasted["render_profile"], dict)
    for required_var in REQUIRED_CSS_VARS:
        assert required_var in upcasted["css_vars"]

    # Unknown valid slug: load_theme_pack raises FileNotFoundError; resolve_theme_tokens falls back
    with pytest.raises(FileNotFoundError):
        load_theme_pack("unknown_theme_xyz", CONFIG_DIR)
    fallback_loaded = load_theme_pack("unknown_theme_xyz", CONFIG_DIR, fallback_default=True)
    assert fallback_loaded["id"] == "blueprint_puppet"
    resolved_fallback = resolve_theme_tokens("unknown_theme_xyz", CONFIG_DIR)
    assert resolved_fallback["id"] == "blueprint_puppet"


@pytest.mark.parametrize(
    "bad_id",
    [
        "../safe_zones",
        "../../etc/passwd",
        "/etc/passwd",
        "blueprint_puppet.json",
        "sub/theme",
        "theme;rm",
        "",
        "UPPERCASE",
    ],
)
def test_theme_loader_rejects_path_traversal_and_invalid_ids(bad_id: str) -> None:
    with pytest.raises(ValueError):
        load_theme_pack(bad_id, CONFIG_DIR)


@pytest.mark.parametrize(
    ("field_path", "malicious_value"),
    [
        (("semantic", "bg"), "#000000; background: url(https://evil.test/x.png)"),
        (("semantic", "border"), "url(javascript:alert(1))"),
        (("semantic", "bg_css"), "expression(alert(1))"),
        (("semantic", "primary"), "#123456}<script>alert(1)</script>{"),
        (("captions", "font_headline"), "Vazirmatn, EvilFont; @import url(x)"),
        (("captions", "font_caption"), "Comic Sans MS"),
        (("motion", "easing"), "cubic-bezier(0.1, 0.2, 0.3, 0.4); color: red"),
        (("motion", "easing"), "cubic-bezier(1.5, 0, 0.5, 1)"),
    ],
)
def test_theme_validator_rejects_css_injection(
    field_path: tuple[str, str],
    malicious_value: str,
) -> None:
    base_v2 = json.loads(
        (CONFIG_DIR / "style_packs" / "editorial_noir_gold.json").read_text(encoding="utf-8")
    )
    section, key = field_path
    base_v2[section][key] = {"$value": malicious_value}
    with pytest.raises(ValueError):
        validate_theme_pack(base_v2)


# ---------------------------------------------------------------------------
# 4. Format-Aware Linter (Shorts Strict vs Longform Relaxed)
# ---------------------------------------------------------------------------


def test_format_aware_linter_shorts_strict_vs_longform_caps() -> None:
    rules_cfg = json.loads((CONFIG_DIR / "linter_rules.json").read_text(encoding="utf-8"))
    assert rules_cfg["format_profiles"]["longform"] == {
        "max_total_duration_ms": 1_800_000,
        "max_chars_per_request": 25_000,
        "max_beat_pause_ms": 15_000,
    }
    linter = ProjectLinter(rules=rules_cfg)
    default_linter = ProjectLinter()

    # Build a 10-minute (600,000ms), ~8,000-char project using 60 beats x 10,000ms (~134 chars each)
    long_sentence = (
        "در این بخش به صورت دقیق بررسی می‌کنیم که ساختار سیستم چگونه کار می‌کند "
        "و چرا انتخاب معماری درست اهمیت بسیار زیادی دارد"
    )
    beats_10min = [
        _make_clean_beat(
            f"b{i}",
            i,
            is_hook=(i == 0),
            text=long_sentence if i > 0 else "مقدمه کوتاه و جذاب",
            duration_ms=2500 if i == 0 else 10_000,
        )
        for i in range(61)
    ]
    total_dur = sum(b.target_duration_ms for b in beats_10min)
    total_chars = sum(len(b.tts_text) for b in beats_10min)
    assert total_dur == 602_500
    assert total_chars > 6500

    audio_ok = AudioConfigSpec(
        voice_provider="elevenlabs_rest",
        voice_id="custom_fa_clone_01",
        model_id="eleven_v4_turbo",
    )
    disclosure_ok = DisclosureProfile(
        voice_provenance=VoiceProvenance.OWN_CLONE,
        studio_disclosure_confirmed=True,
    )

    # Shorts (default format_profile): MUST fail R03 (duration) and R12 (char budget)
    shorts_spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="proj_shorts_too_long", title="شورت خیلی طولانی", lang="fa"),
        beats=beats_10min,
        audio_config=audio_ok,
        disclosure=disclosure_ok,
    )
    shorts_report = linter.lint(shorts_spec)
    shorts_errors = {i.rule_id for i in shorts_report.issues if i.severity == "ERROR"}
    assert "R03_TOTAL_DURATION_CAP" in shorts_errors
    assert "R12_CHAR_BUDGET_CAP" in shorts_errors
    assert shorts_report.passed is False

    # Default ProjectLinter() also enforces Shorts 7000ms R02 hard cap on 10,000ms beats
    shorts_default_report = default_linter.lint(shorts_spec)
    shorts_default_errors = {
        i.rule_id for i in shorts_default_report.issues if i.severity == "ERROR"
    }
    assert {"R02_MAX_BEAT_PAUSE", "R03_TOTAL_DURATION_CAP", "R12_CHAR_BUDGET_CAP"} <= (
        shorts_default_errors
    )

    # Longform: 10-minute / >6500-char / 10s-beat project MUST pass with zero R02/R03/R12 errors
    longform_spec = ProjectSpecV1(
        project_meta=ProjectMeta(
            id="proj_longform_ok",
            title="ویدیوی بلند آموزشی",
            lang="fa",
            aspect_ratio="16:9",
            format_profile="longform",
            safe_zone_profile="youtube_16x9",
        ),
        beats=beats_10min,
        audio_config=audio_ok,
        disclosure=disclosure_ok,
    )
    for active_linter in (linter, default_linter):
        lf_report = active_linter.lint(longform_spec)
        lf_errors = {i.rule_id for i in lf_report.issues if i.severity == "ERROR"}
        assert "R02_MAX_BEAT_PAUSE" not in lf_errors
        assert "R03_TOTAL_DURATION_CAP" not in lf_errors
        assert "R12_CHAR_BUDGET_CAP" not in lf_errors
        assert lf_report.passed is True

    # Longform hard limits STILL trigger when exceeded (>15s beat, >30m total, >25k chars)
    over_longform_beats = [
        _make_clean_beat(
            f"ob{i}",
            i,
            is_hook=(i == 0),
            text=("توضیح تخصصی " * 25).strip(),
            duration_ms=2500 if i == 0 else 16_000,
        )
        for i in range(115)
    ]
    over_longform_spec = ProjectSpecV1(
        project_meta=ProjectMeta(
            id="proj_longform_over",
            title="ویدیوی بیش از حد بلند",
            lang="fa",
            aspect_ratio="16:9",
            format_profile="longform",
            safe_zone_profile="youtube_16x9",
        ),
        beats=over_longform_beats,
        audio_config=audio_ok,
        disclosure=disclosure_ok,
    )
    over_report = linter.lint(over_longform_spec)
    over_errors = {i.rule_id for i in over_report.issues if i.severity == "ERROR"}
    assert {"R02_MAX_BEAT_PAUSE", "R03_TOTAL_DURATION_CAP", "R12_CHAR_BUDGET_CAP"} <= over_errors
    assert over_report.passed is False


# ---------------------------------------------------------------------------
# 5. runtime_profiles.json & commercial_matting Default Alignment
# ---------------------------------------------------------------------------


def test_runtime_profiles_matting_defaults_pass_commercial_matting_validation() -> None:
    profiles_data = json.loads(
        (CONFIG_DIR / "runtime_profiles.json").read_text(encoding="utf-8")
    )
    profiles = profiles_data["profiles"]
    assert set(profiles) == {"4gb_safe", "6gb_studio"}
    for prof_cfg in profiles.values():
        assert set(prof_cfg) == {
            "description",
            "birefnet_min_free_ram_gib",
            "x264_threads",
            "x264_rc_lookahead",
        }

    plugins_cfg = json.loads((CONFIG_DIR / "plugins.json").read_text(encoding="utf-8"))["plugins"]
    matting_cfg = plugins_cfg["commercial_matting"]["config"]
    expected_models = {
        "4gb_safe": matting_cfg["default_4gb_model"],
        "6gb_studio": matting_cfg["default_6gb_model"],
    }
    assert expected_models == {
        "4gb_safe": "modnet",
        "6gb_studio": "birefnet-general-lite",
    }

    matting = CommercialMattingProvider()
    ram_by_profile = {"4gb_safe": 2.0, "6gb_studio": 3.0}
    for profile_name, expected_model in expected_models.items():
        ram_gib = ram_by_profile[profile_name]
        selected = matting.select_model(
            runtime_profile=profile_name, available_ram_gib=ram_gib
        )
        assert selected["model_id"] == expected_model
        assert selected["onnx_cpu_mem_arena"] is False
        asset_check = matting.validate_asset(
            "assets/subject.png",
            {
                "runtime_profile": profile_name,
                "model": expected_model,
                "available_ram_gib": ram_gib,
            },
        )
        assert asset_check["valid"] is True


# ---------------------------------------------------------------------------
# 6. Wave 5: Zero-ML Automated Style Distillation & Declarative render_profile Linter
# ---------------------------------------------------------------------------


def test_distill_style_pack_from_synthetic_color_coded_mp4(tmp_path: Path) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        pytest.skip("ffmpeg binary not installed")

    # Build a tiny 3-shot synthetic 9:16 MP4 (cuts at 1.2s and 2.4s -> median shot ~1200ms)
    # with bright neon magenta UI chrome in top/bottom/right margins and dark navy center +
    # amber/emerald accent blocks inside the safe center zone.
    synth_mp4 = tmp_path / "synthetic_ref.mp4"
    filter_complex = (
        "color=c=#0D1B2A:s=180x320:r=15:d=1.2,"
        "drawbox=x=0:y=0:w=180:h=42:color=#FF00FF:t=fill,"
        "drawbox=x=0:y=232:w=180:h=88:color=#FF00FF:t=fill,"
        "drawbox=x=152:y=0:w=28:h=320:color=#FF00FF:t=fill,"
        "drawbox=x=24:y=90:w=56:h=48:color=#F59E0B:t=fill,"
        "drawbox=x=86:y=146:w=44:h=42:color=#10B981:t=fill[s0];"
        "color=c=#E2E8F0:s=180x320:r=15:d=1.2,"
        "drawbox=x=0:y=0:w=180:h=42:color=#FF00FF:t=fill,"
        "drawbox=x=0:y=232:w=180:h=88:color=#FF00FF:t=fill,"
        "drawbox=x=152:y=0:w=28:h=320:color=#FF00FF:t=fill,"
        "drawbox=x=26:y=100:w=52:h=46:color=#F59E0B:t=fill[s1];"
        "color=c=#0D1B2A:s=180x320:r=15:d=1.2,"
        "drawbox=x=0:y=0:w=180:h=42:color=#FF00FF:t=fill,"
        "drawbox=x=0:y=232:w=180:h=88:color=#FF00FF:t=fill,"
        "drawbox=x=152:y=0:w=28:h=320:color=#FF00FF:t=fill,"
        "drawbox=x=30:y=110:w=54:h=44:color=#10B981:t=fill[s2];"
        "[s0][s1][s2]concat=n=3:v=1:a=0,format=yuv420p[v]"
    )
    subprocess.run(  # noqa: S603
        [
            ffmpeg_bin,
            "-y",
            "-nostdin",
            "-filter_complex",
            filter_complex,
            "-map",
            "[v]",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(synth_mp4),
        ],
        check=True,
        capture_output=True,
        timeout=30,
    )

    pack = distill_style_pack_from_video(
        synth_mp4,
        pack_id="distilled_demo_v2",
        title="Distilled Synthetic Demo",
        ffmpeg_bin=ffmpeg_bin,
    )
    assert isinstance(pack, ThemePackV2)
    assert pack.schema_version == "2.0"
    assert pack.id == "distilled_demo_v2"
    assert pack.name == "Distilled Synthetic Demo"
    assert 900 <= pack.default_beat_duration_ms <= 1600

    # Verify W3C DTCG 2025.10 primitives/semantic structure and all 17 CSS vars
    for key in ("bg_base", "surface", "text_primary", "accent_primary", "accent_secondary"):
        tok = pack.primitives["color"][key]
        assert tok["$type"] == "color"
        val = tok["$value"]
        assert isinstance(val, dict)
        assert val["colorSpace"] == "srgb"
        assert isinstance(val["components"], list) and len(val["components"]) == 3
        assert all(isinstance(c, (int, float)) and 0.0 <= c <= 1.0 for c in val["components"])
        assert isinstance(val["hex"], str) and val["hex"].startswith("#") and len(val["hex"]) == 7
    assert pack.semantic["bg"] == {"$type": "color", "$value": "{primitives.color.bg_base}"}
    assert pack.semantic["radius_md"] == {
        "$type": "dimension",
        "$value": {"value": 12, "unit": "px"},
    }
    for required_var in REQUIRED_CSS_VARS:
        assert required_var in pack.css_vars

    # UI magenta chrome (#FF00FF) MUST be masked out so bg_base stays dark navy (not magenta!)
    bg_hex = pack.palette["background"]
    bg_r, _bg_g, bg_b = int(bg_hex[1:3], 16), int(bg_hex[3:5], 16), int(bg_hex[5:7], 16)
    assert bg_r < 80 and bg_b > bg_r, f"Expected dark navy bg_base, got {bg_hex}"
    assert pack.palette["primary"] != "#FF00FF"

    # Round-trip through validate_theme_pack() and load_theme_pack() preserving pacing ms
    dtcg_dict = pack.to_dtcg_dict()
    revalidated = validate_theme_pack(dtcg_dict)
    assert revalidated["schema_version"] == "2.0"
    assert revalidated["source_schema_version"] == "2.0"
    assert revalidated["id"] == "distilled_demo_v2"
    assert revalidated["default_beat_duration_ms"] == pack.default_beat_duration_ms

    custom_cfg = tmp_path / "cfg"
    (custom_cfg / "style_packs").mkdir(parents=True)
    (custom_cfg / "style_packs" / "distilled_demo_v2.json").write_text(
        json.dumps(dtcg_dict), encoding="utf-8"
    )
    reloaded = load_theme_pack("distilled_demo_v2", config_dir=custom_cfg)
    assert reloaded["default_beat_duration_ms"] == pack.default_beat_duration_ms

    bad_beat_dur = dict(dtcg_dict, default_beat_duration_ms=50)
    with pytest.raises(ValueError, match="default_beat_duration_ms"):
        validate_theme_pack(bad_beat_dur)


def test_wave5_r5b_m5_video_distiller_hardened_ffmpeg_args_and_empty_samples(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify M5: hardened_video_input_args, -an/-t/scale=320:-2,scdet, symlink guard, empty lab."""
    from persiancraft.core import themes as themes_mod

    # 1. Empty Lab sample list returns safe dark neutral 5-color palette (no StatisticsError)
    empty_pal = themes_mod._distill_palette_from_lab_samples([])
    assert set(empty_pal.keys()) == {
        "bg_base",
        "surface",
        "text_primary",
        "accent_primary",
        "accent_secondary",
    }
    for hex_val in empty_pal.values():
        assert isinstance(hex_val, str) and hex_val.startswith("#") and len(hex_val) == 7

    # 2. Build a minimal MP4 magic-header file (even with ':' in filename) and capture FFmpeg cmds
    colon_mp4 = tmp_path / "clip:demo.mp4"
    colon_mp4.write_bytes(b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isommp41" + b"\x00" * 64)

    # Symlink to video must be rejected
    sym_mp4 = tmp_path / "symlink_ref.mp4"
    sym_mp4.symlink_to(colon_mp4)
    with pytest.raises(ValueError, match="Symlink"):
        distill_style_pack_from_video(sym_mp4, pack_id="sym_pack", ffmpeg_bin="/usr/bin/ffmpeg")

    seen_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[object]:
        seen_cmds.append(list(cmd))
        if "-vf" in cmd and "scdet=" in cmd[cmd.index("-vf") + 1]:
            return subprocess.CompletedProcess(
                args=cmd,
                returncode=0,
                stdout="",
                stderr="Duration: 00:00:03.60\nlavfi.scd.time: 1.2\nlavfi.scd.time: 2.4\n",
            )
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=bytes([16, 24, 48] * (64 * 64)),
            stderr=b"",
        )

    monkeypatch.setattr(themes_mod.subprocess, "run", _fake_run)
    monkeypatch.chdir(tmp_path)
    pack = distill_style_pack_from_video(
        Path("clip:demo.mp4"),
        pack_id="hardened_colon_pack",
        ffmpeg_bin="/usr/bin/ffmpeg",
    )
    assert pack.id == "hardened_colon_pack"
    assert len(seen_cmds) == 2

    scdet_cmd, sample_cmd = seen_cmds
    resolved_abs = str(colon_mp4.resolve())
    for cmd in (scdet_cmd, sample_cmd):
        assert "-probesize" in cmd
        assert "-analyzeduration" in cmd
        assert "-enable_drefs" in cmd and cmd[cmd.index("-enable_drefs") + 1] == "0"
        assert "-f" in cmd and cmd[cmd.index("-f") + 1] == "mov,mp4,m4a,3gp,3g2,mj2"
        assert cmd[cmd.index("-i") + 1] == resolved_abs
        assert "-an" in cmd

    assert "-t" in scdet_cmd and scdet_cmd[scdet_cmd.index("-t") + 1] == "180"
    assert scdet_cmd.index("-t") < scdet_cmd.index("-i")
    assert scdet_cmd[scdet_cmd.index("-vf") + 1] == "scale=320:-2,scdet=t=14:s=1"


def test_declarative_render_profile_drives_r24_and_r19_without_hardcoded_branches() -> None:
    linter = ProjectLinter()

    # 1. R24 runs on non-video_plate beats when render_profile.parity_check=True
    spec_parity_on = ProjectSpecV1(
        project_meta=ProjectMeta(id="rp_parity_on", title="تست همگامی"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                visual_mode="vector_motion",
                display_text="تیتر کوتاه",
                tts_text="این یک جمله طولانی‌تر است که با تیتر کوتاه اختلاف تعداد کلمه دارد",
            )
        ],
        extensions={"render_profile": {"parity_check": True}},
    )
    rep_on = linter.lint(spec_parity_on)
    assert any(
        i.rule_id == "R24_DISPLAY_TTS_PARITY" and i.severity == "WARN" for i in rep_on.issues
    )

    # 2. R24 is declaratively disabled even on video_plate beats when parity_check=False
    spec_parity_off = ProjectSpecV1(
        project_meta=ProjectMeta(id="rp_parity_off", title="تست خاموش"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                visual_mode="video_plate",
                display_text="تیتر کوتاه",
                tts_text="این یک جمله طولانی‌تر است که با تیتر کوتاه اختلاف تعداد کلمه دارد",
            )
        ],
        extensions={"render_profile": {"parity_check": False}},
    )
    rep_off = linter.lint(spec_parity_off)
    assert not any(i.rule_id == "R24_DISPLAY_TTS_PARITY" for i in rep_off.issues)

    # 3. R19 character continuity runs on non-comic_drama scenes when character_continuity=True
    spec_char_on = ProjectSpecV1(
        project_meta=ProjectMeta(id="rp_char_on", title="تست شخصیت"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                scene_type="photo_kenburns",
                speaker_id="علی\u200cرضا",
                display_text="صحنه اول",
                tts_text="صحنه اول",
            ),
            BeatSpec(
                id="b1",
                index=1,
                scene_type="kinetic_typo",
                speaker_id="علی رضا",
                display_text="صحنه دوم",
                tts_text="صحنه دوم",
            ),
        ],
        extensions={"render_profile": {"character_continuity": True}},
    )
    rep_char = linter.lint(spec_char_on)
    assert any(
        i.rule_id == "R19_CONTINUITY_BIBLE" and i.severity == "WARN" for i in rep_char.issues
    )

    # 4. R19 character continuity is suppressed when character_continuity=False explicitly
    spec_char_off = spec_char_on.model_copy(
        update={"extensions": {"render_profile": {"character_continuity": False}}}
    )
    rep_char_off = linter.lint(spec_char_off)
    assert not any(i.rule_id == "R19_CONTINUITY_BIBLE" for i in rep_char_off.issues)


def test_dtcg_2025_10_conformance_and_legacy_compat() -> None:
    """PR #48 Round 1 #3: W3C DTCG 2025.10 color/dimension serialization, loading, & validation."""
    # 1. All 9 starter style_packs/*.json emit genuine DTCG 2025.10 color & dimension objects
    for pack_id in EXPECTED_9_THEMES:
        raw = json.loads(
            (CONFIG_DIR / "style_packs" / f"{pack_id}.json").read_text(encoding="utf-8")
        )
        for cname, ctok in raw["primitives"]["color"].items():
            assert ctok["$type"] == "color"
            cval = ctok["$value"]
            assert isinstance(cval, dict), f"{pack_id}.{cname} must be DTCG 2025.10 color object"
            assert cval["colorSpace"] == "srgb"
            assert len(cval["components"]) == 3
            assert cval["hex"].startswith("#")
        rad = raw["semantic"]["radius_md"]
        assert rad["$type"] == "dimension"
        assert isinstance(rad["$value"], dict) and rad["$value"]["unit"] == "px"

    # 2. Loader accepts DTCG color objects WITHOUT hex (components only), WITH alpha, AND legacy hex
    base = json.loads(
        (CONFIG_DIR / "style_packs" / "editorial_noir_gold.json").read_text(encoding="utf-8")
    )
    base["id"] = "dtcg_components_only"
    base["primitives"]["color"]["noir_950"] = {
        "$type": "color",
        "$value": {"colorSpace": "srgb", "components": [0.0, 0.5, 1.0]},
    }
    base["semantic"]["border"] = {
        "$type": "color",
        "$value": {"colorSpace": "srgb", "components": [1.0, 0.0, 0.0], "alpha": 0.5},
    }
    base["semantic"]["radius_md"] = {
        "$type": "dimension",
        "$value": {"value": 16, "unit": "px"},
    }
    validated = validate_theme_pack(base)
    assert validated["palette"]["background"] == "#0080FF"
    assert validated["palette"]["border"] == "#FF000080"
    assert validated["captions"]["radius_md_px"] == 16
    assert validated["css_vars"]["--sc-radius-md"] == "16px"

    # Legacy hex string + bare int remain backward-compatible
    legacy_v2 = json.loads(json.dumps(base))
    legacy_v2["id"] = "legacy_v2_compat"
    legacy_v2["primitives"]["color"]["noir_950"] = {"$type": "color", "$value": "#0A0B12"}
    legacy_v2["semantic"]["border"] = {"$type": "color", "$value": "#3D3429"}
    legacy_v2["semantic"]["radius_md"] = {"$type": "dimension", "$value": 10}
    legacy_validated = validate_theme_pack(legacy_v2)
    assert legacy_validated["palette"]["background"] == "#0A0B12"
    assert legacy_validated["captions"]["radius_md_px"] == 10

    # to_dtcg_dict() canonicalizes legacy hex/int tokens to DTCG 2025.10 objects, keeping aliases
    pack_obj = ThemePackV2(
        id="manual_legacy_tokens",
        name="Manual Legacy",
        primitives={"color": {"bg": {"$type": "color", "$value": "#0A0B12"}}},
        semantic={
            "bg": {"$type": "color", "$value": "{primitives.color.bg}"},
            "border": {"$type": "color", "$value": "#3D3429"},
            "radius_md": {"$type": "dimension", "$value": 14},
        },
    )
    exported = pack_obj.to_dtcg_dict()
    assert exported["primitives"]["color"]["bg"]["$value"] == {
        "colorSpace": "srgb",
        "components": [0.039216, 0.043137, 0.070588],
        "hex": "#0A0B12",
    }
    assert exported["semantic"]["bg"]["$value"] == "{primitives.color.bg}"
    assert exported["semantic"]["border"]["$value"]["hex"] == "#3D3429"
    assert exported["semantic"]["radius_md"]["$value"] == {"value": 14, "unit": "px"}

    # Reject invalid DTCG color & dimension objects
    for bad_color in (
        {"components": [0.1, 0.2, 0.3]},  # missing colorSpace
        {"colorSpace": "srgb", "components": [1.5, 0.0, 0.0]},  # out of range
        {"colorSpace": "srgb", "components": [True, 0.0, 0.0]},  # bool
        {"colorSpace": "srgb", "components": [0.0, 0.0, 0.0], "alpha": 1.2},  # bad alpha
        {"colorSpace": "oklch", "components": [0.5, 0.1, 0.2]},  # unsupported space without hex
    ):
        bad_doc = json.loads(json.dumps(base))
        bad_doc["primitives"]["color"]["noir_950"] = {"$type": "color", "$value": bad_color}
        with pytest.raises(ValueError):
            validate_theme_pack(bad_doc)

    for bad_dim in (
        {"value": 14, "unit": "em"},
        {"value": "14", "unit": "px"},
        {"value": 14.5, "unit": "px"},
        {"value": True, "unit": "px"},
        {"value": 14},
    ):
        bad_doc = json.loads(json.dumps(base))
        bad_doc["semantic"]["radius_md"] = {"$type": "dimension", "$value": bad_dim}
        with pytest.raises(ValueError):
            validate_theme_pack(bad_doc)


def test_themes_minor_regressions_merged_with_beat_dur_pacing_and_wcag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PR #48 Round 1 #5: merged_with, beat_dur integrality, 180s pacing cutoff, mid-gray WCAG."""
    from persiancraft.core import themes as themes_mod

    # 5a. Empty typed RenderProfileSpec() preserves inherited fields; explicit False overrides
    inherited = RenderProfileSpec(
        default_visual_mode="video_plate",
        default_scene_type="photo_kenburns",
        caption_mode="ass_rtl",
        parity_check=True,
        character_continuity=True,
    )
    kept = inherited.merged_with(RenderProfileSpec())
    assert kept == inherited
    toggled = inherited.merged_with(RenderProfileSpec(parity_check=False))
    assert toggled.parity_check is False
    assert toggled.caption_mode == "ass_rtl"
    assert toggled.character_continuity is True

    # 5b. default_beat_duration_ms checks integrality BEFORE rounding
    base = json.loads(
        (CONFIG_DIR / "style_packs" / "editorial_noir_gold.json").read_text(encoding="utf-8")
    )
    assert validate_theme_pack(dict(base, default_beat_duration_ms=1200))[
        "default_beat_duration_ms"
    ] == 1200
    assert validate_theme_pack(dict(base, default_beat_duration_ms=1200.0))[
        "default_beat_duration_ms"
    ] == 1200
    for bad_dur in (1200.00001, 1200.5, True, "1200"):
        with pytest.raises(ValueError, match="default_beat_duration_ms"):
            validate_theme_pack(dict(base, default_beat_duration_ms=bad_dur))

    # 5d. Long truncated video (> 180s) MUST NOT count unobserved tail as a measured shot
    dummy_mp4 = tmp_path / "long_clip.mp4"
    dummy_mp4.write_bytes(b"\x00\x00\x00\x18ftypisom\x00\x00\x02\x00isommp41" + b"\x00" * 32)
    monkeypatch.setattr(
        themes_mod.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout="",
            stderr="Duration: 00:10:00.00\nlavfi.scd.time: 2.0\nlavfi.scd.time: 4.0\n",
        ),
    )
    assert themes_mod._probe_scdet_pacing_ms(dummy_mp4, "/usr/bin/ffmpeg") == 2000

    # Short non-truncated video (<= 180s) retains total_dur_s as final shot boundary
    # Single cut at 2s in a 9s clip -> intervals [2s, 7s] -> median 4.5s (4500ms);
    # dropping the final interval would yield 2000ms instead.
    monkeypatch.setattr(
        themes_mod.subprocess,
        "run",
        lambda cmd, **_kw: subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout="",
            stderr="Duration: 00:00:09.00\nlavfi.scd.time: 2.0\n",
        ),
    )
    assert themes_mod._probe_scdet_pacing_ms(dummy_mp4, "/usr/bin/ffmpeg") == 4500

    # 5e. Mid-gray (#808080, #909090) guarantees WCAG >= 7.0:1 while dark/light stay intact
    for rgb in ((128, 128, 128), (144, 144, 144)):
        gray_samples = [themes_mod._rgb_to_lab(*rgb)] * 64
        pal = themes_mod._distill_palette_from_lab_samples(gray_samples)
        assert themes_mod._wcag_contrast_ratio(pal["bg_base"], pal["text_primary"]) >= 7.0

    dark_samples = [themes_mod._rgb_to_lab(15, 23, 42)] * 64
    dark_pal = themes_mod._distill_palette_from_lab_samples(dark_samples)
    assert dark_pal["bg_base"] == "#0F172A"
    assert themes_mod._wcag_contrast_ratio(dark_pal["bg_base"], dark_pal["text_primary"]) >= 7.0


def test_pr48_r2_dtcg_overflow_guard_p3_color_and_generic_dimension_export() -> None:
    """PR #48 Round 2: huge int -> ValueError, preserve display-p3 & 80px spacing in export."""
    base = json.loads(
        (CONFIG_DIR / "style_packs" / "editorial_noir_gold.json").read_text(encoding="utf-8")
    )
    huge_int = 10**309

    # 1. Huge ints in structured radius, sRGB component, alpha, unit float & beat_dur raise
    #    ValueError (never OverflowError).
    bad_radius_doc = json.loads(json.dumps(base))
    bad_radius_doc["semantic"]["radius_md"] = {
        "$type": "dimension",
        "$value": {"value": huge_int, "unit": "px"},
    }
    with pytest.raises(ValueError, match="Radius"):
        validate_theme_pack(bad_radius_doc)

    bad_srgb_doc = json.loads(json.dumps(base))
    bad_srgb_doc["primitives"]["color"]["noir_950"] = {
        "$type": "color",
        "$value": {"colorSpace": "srgb", "components": [huge_int, 0.0, 0.0]},
    }
    with pytest.raises(ValueError, match="sRGB component"):
        validate_theme_pack(bad_srgb_doc)

    bad_alpha_doc = json.loads(json.dumps(base))
    bad_alpha_doc["semantic"]["border"] = {
        "$type": "color",
        "$value": {"colorSpace": "srgb", "components": [0.5, 0.5, 0.5], "alpha": huge_int},
    }
    with pytest.raises(ValueError, match="alpha"):
        validate_theme_pack(bad_alpha_doc)

    bad_grain_doc = json.loads(json.dumps(base))
    bad_grain_doc["canvas_effects"] = {"grain_opacity": huge_int, "vignette": 0.2}
    with pytest.raises(ValueError, match="grain_opacity"):
        validate_theme_pack(bad_grain_doc)

    bad_dur_doc = json.loads(json.dumps(base))
    bad_dur_doc["default_beat_duration_ms"] = huge_int
    with pytest.raises(ValueError, match="default_beat_duration_ms"):
        validate_theme_pack(bad_dur_doc)

    # 2. to_dtcg_dict() preserves authored display-p3 color object & 80px spacing primitive,
    #    while still converting legacy hex strings and enforcing 0-64px cap on semantic.radius_md.
    p3_color = {
        "colorSpace": "display-p3",
        "components": [0.91, 0.22, 0.14],
        "hex": "#E63824",
        "alpha": 0.85,
    }
    pack_obj = ThemePackV2(
        id="p3_and_spacing_pack",
        name="P3 & Spacing Pack",
        primitives={
            "color": {
                "brand_p3": {"$type": "color", "$value": p3_color},
                "legacy_bg": {"$type": "color", "$value": "#0A0B12"},
            },
            "spacing": {
                "hero_gap": {"$type": "dimension", "$value": {"value": 80, "unit": "px"}},
                "section_pad": {"$type": "dimension", "$value": {"value": 2.5, "unit": "rem"}},
            },
        },
        semantic={
            "bg": {"$type": "color", "$value": "{primitives.color.legacy_bg}"},
            "surface": {"$type": "color", "$value": "#121622"},
            "primary": {"$type": "color", "$value": "{primitives.color.brand_p3}"},
            "accent": {"$type": "color", "$value": p3_color},
            "text_primary": {"$type": "color", "$value": "#F8FAFC"},
            "text_muted": {"$type": "color", "$value": "#94A3B8"},
            "radius_md": {"$type": "dimension", "$value": {"value": 16, "unit": "px"}},
        },
    )
    exported = pack_obj.to_dtcg_dict()
    assert exported["primitives"]["color"]["brand_p3"]["$value"] == p3_color
    assert exported["semantic"]["accent"]["$value"] == p3_color
    assert exported["primitives"]["color"]["legacy_bg"]["$value"]["colorSpace"] == "srgb"
    assert exported["primitives"]["color"]["legacy_bg"]["$value"]["hex"] == "#0A0B12"
    assert exported["primitives"]["spacing"]["hero_gap"]["$value"] == {"value": 80, "unit": "px"}
    assert exported["primitives"]["spacing"]["section_pad"]["$value"] == {
        "value": 2.5,
        "unit": "rem",
    }
    assert exported["semantic"]["radius_md"]["$value"] == {"value": 16, "unit": "px"}

    # Exported DTCG document validates cleanly via validate_theme_pack
    reloaded = validate_theme_pack(exported)
    assert reloaded["palette"]["primary"] == "#E63824D9"
    assert reloaded["captions"]["radius_md_px"] == 16

    # Caption radius (semantic.radius_md) STILL rejects values > 64px in to_dtcg_dict()
    oversized_radius_pack = ThemePackV2(
        id="oversized_radius_pack",
        name="Oversized Radius",
        semantic={
            "radius_md": {"$type": "dimension", "$value": {"value": 80, "unit": "px"}},
        },
    )
    with pytest.raises(ValueError, match="Radius"):
        oversized_radius_pack.to_dtcg_dict()


def test_linter_custom_config_dir_string_false_override_and_speaker_id_r19(
    tmp_path: Path,
) -> None:
    """PR #48 Round 1 #2 & #7: config_dir threading, coerced string overrides, speaker_id R19."""
    from persiancraft.core.capsules import resolve_project_render_profile
    from persiancraft.core.container import build_container
    from persiancraft.core.settings import Settings
    from persiancraft.providers.qa.adapters import DeterministicQaCritic

    # 1. Custom capsule with parity_check=True under custom config_dir activates R24 everywhere
    custom_cfg = tmp_path / "custom_cfg"
    (custom_cfg / "genre_capsules").mkdir(parents=True)
    (custom_cfg / "genre_capsules" / "strict_parity_cap.json").write_text(
        json.dumps(
            {
                "id": "strict_parity_cap",
                "name": "Strict Parity Capsule",
                "description": "Custom capsule enabling R24 parity check.",
                "default_style_pack_id": "blueprint_puppet",
                "default_tone_id": "conversational_tehrani",
                "default_scene_type": "kinetic_typo",
                "recommended_scene_types": ["kinetic_typo"],
                "render_profile": {
                    "default_visual_mode": "vector_motion",
                    "default_scene_type": "kinetic_typo",
                    "parity_check": True,
                },
            }
        ),
        encoding="utf-8",
    )
    parity_spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="custom_cfg_r24", title="تست پیکربندی"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                visual_mode="vector_motion",
                display_text="تیتر کوتاه",
                tts_text="این یک جمله بسیار طولانی است که با تیتر کوتاه اختلاف تعداد کلمه دارد",
            )
        ],
        extensions={"genre_capsule_id": "strict_parity_cap"},
    )
    assert any(
        i.rule_id == "R24_DISPLAY_TTS_PARITY"
        for i in ProjectLinter(config_dir=custom_cfg).lint(parity_spec).issues
    )
    assert any(
        i.rule_id == "R24_DISPLAY_TTS_PARITY"
        for i in ProjectLinter().lint(parity_spec, config_dir=custom_cfg).issues
    )
    cfg = Settings(
        _env_file=None,  # type: ignore[call-arg]
        env="test",
        config_dir=custom_cfg,
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        auth_disabled_in_tests=True,
    )
    container = build_container(cfg)
    try:
        assert any(
            i.rule_id == "R24_DISPLAY_TTS_PARITY"
            for i in container.linter.lint(parity_spec).issues
        )
    finally:
        container.close_sync()
    assert any(
        i.rule_id == "R24_DISPLAY_TTS_PARITY"
        for i in DeterministicQaCritic(cfg).evaluate(parity_spec).issues
    )

    # extensions["theme_pack"] overrides style_pack_id matching runner.py theme selection
    theme_ext_spec = parity_spec.model_copy(update={"extensions": {"theme_pack": "cutaway"}})
    assert any(
        i.rule_id == "R24_DISPLAY_TTS_PARITY"
        for i in ProjectLinter(config_dir=CONFIG_DIR).lint(theme_ext_spec).issues
    )

    # 2. extensions.render_profile string "false" coerces to False (not bool("false") == True)
    str_false_spec = parity_spec.model_copy(
        update={
            "extensions": {
                "genre_capsule_id": "strict_parity_cap",
                "render_profile": {"parity_check": "false", "unknown_flag": "ignored"},
            }
        }
    )
    prof, explicit = resolve_project_render_profile(str_false_spec, config_dir=custom_cfg)
    assert prof.parity_check is False
    assert explicit == {"parity_check": False}
    assert not any(
        i.rule_id == "R24_DISPLAY_TTS_PARITY"
        for i in ProjectLinter(config_dir=custom_cfg).lint(str_false_spec).issues
    )

    # 3. Non-narrator speaker_id mismatch triggers R19 even without character_continuity=True
    speaker_only_spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="speaker_only_r19", title="تست گوینده"),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                scene_type="comic_drama",
                speaker_id="Ali",
                display_text="سلام",
                tts_text="سلام",
            ),
            BeatSpec(
                id="b1",
                index=1,
                scene_type="comic_drama",
                speaker_id="ali",
                display_text="خداحافظ",
                tts_text="خداحافظ",
            ),
        ],
    )
    assert any(
        i.rule_id == "R19_CONTINUITY_BIBLE" for i in ProjectLinter().lint(speaker_only_spec).issues
    )
    suppressed_spec = speaker_only_spec.model_copy(
        update={"extensions": {"render_profile": {"character_continuity": "false"}}}
    )
    assert not any(
        i.rule_id == "R19_CONTINUITY_BIBLE" for i in ProjectLinter().lint(suppressed_spec).issues
    )


def test_pr48_r3_render_profile_merged_with_override_prop_scene_routes_precedence() -> None:
    """PR #48 R3 (#8): Higher-priority override prop_scene_routes win before inherited routes."""
    inherited = RenderProfileSpec(
        prop_scene_routes={
            "split_compare": ["left", "right"],
            "bar_chart": ["bars"],
        }
    )
    merged = inherited.merged_with(
        RenderProfileSpec(prop_scene_routes={"kinetic_typo": ["left"]})
    )
    assert list(merged.prop_scene_routes.keys()) == [
        "kinetic_typo",
        "split_compare",
        "bar_chart",
    ]
    # Overlapping prop "left" resolves to higher-priority override ("kinetic_typo")
    assert merged.resolve_scene_for_props({"left": "الف", "right": "ب"}) == "kinetic_typo"
    # Non-overridden prop still falls back cleanly to inherited routes
    assert merged.resolve_scene_for_props({"right": "ب"}) == "split_compare"
    assert merged.resolve_scene_for_props({"bars": [{"label": "A", "value": 10}]}) == "bar_chart"
    # Empty dict override preserves inherited routes cleanly
    kept = inherited.merged_with({"prop_scene_routes": {}})
    assert list(kept.prop_scene_routes.keys()) == ["split_compare", "bar_chart"]
