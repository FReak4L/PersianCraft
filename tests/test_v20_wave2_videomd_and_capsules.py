"""PersianCraft v2.0 Wave 2A tests: Genre Capsules & MarkdownVideoDirector (VIDEO.md)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from persiancraft.compositor.graph import load_safe_zones
from persiancraft.core.capsules import (
    DEFAULT_CAPSULES_DIR,
    REGISTERED_SCENE_TYPES,
    GenreCapsuleV1,
    list_genre_capsules,
    load_genre_capsule,
    resolve_capsules_dir,
)
from persiancraft.core.container import build_container
from persiancraft.core.domain import (
    ASPECT_RATIO_DIMENSIONS,
    AnchorPosition,
    AudioConfigSpec,
    BeatSpec,
    DisclosureProfile,
    JobStage,
    OverlayLayerSpec,
    OverlayLayerType,
    PluginKind,
    ProjectMeta,
    ProjectSpecV1,
    RectPx,
    SafeZonePolicy,
    SfxCue,
    TaslAttribution,
    TimeWindowMs,
    VoiceProvenance,
)
from persiancraft.core.persian_tones import PERSIAN_TONE_PRESETS
from persiancraft.core.plugins import DirectorProvider
from persiancraft.core.settings import Settings
from persiancraft.core.themes import load_theme_pack
from persiancraft.providers.director import MarkdownVideoDirector
from persiancraft.providers.director.adapters import MAX_VIDEO_MD_BEATS, MAX_VIDEO_MD_BYTES

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"

EXPECTED_6_CAPSULES = [
    "comic_story",
    "cutaway_explainer",
    "editorial_news",
    "finance_data",
    "persian_explainer",
    "product_showcase",
]


# ---------------------------------------------------------------------------
# 1. Genre Capsules Catalog, Validation & Path-Traversal Security
# ---------------------------------------------------------------------------


def test_all_six_curated_genre_capsules_validate_against_real_configs() -> None:
    summaries = list_genre_capsules(CONFIG_DIR)
    ids = [item["id"] for item in summaries]
    assert ids == EXPECTED_6_CAPSULES
    assert len(summaries) == 6

    safe_zones = load_safe_zones(CONFIG_DIR / "safe_zones.json")
    raw_safe_zones = json.loads((CONFIG_DIR / "safe_zones.json").read_text(encoding="utf-8"))

    for summary in summaries:
        for required_key in (
            "id",
            "name",
            "description",
            "default_aspect_ratio",
            "default_style_pack_id",
            "default_scene_type",
            "recommended_scene_types",
            "default_tone_id",
            "require_hero_approval",
        ):
            assert required_key in summary

        capsule = load_genre_capsule(summary["id"], CONFIG_DIR)
        assert isinstance(capsule, GenreCapsuleV1)
        assert capsule.require_hero_approval is True

        # Every capsule must reference a REAL style pack on disk
        theme = load_theme_pack(capsule.default_style_pack_id, CONFIG_DIR)
        assert theme["id"] == capsule.default_style_pack_id

        # Scene types must all be registered in renderer/scenes/registry.mjs
        assert capsule.default_scene_type in REGISTERED_SCENE_TYPES
        assert set(capsule.recommended_scene_types) <= REGISTERED_SCENE_TYPES
        assert capsule.default_scene_type in capsule.recommended_scene_types

        # Tone preset must exist in PERSIAN_TONE_PRESETS
        assert capsule.default_tone_id is not None
        assert capsule.default_tone_id in PERSIAN_TONE_PRESETS

        # Safe zone profile must match canvas dimensions for the capsule's aspect ratio
        assert capsule.default_safe_zone_profile in safe_zones
        expected_w, expected_h = ASPECT_RATIO_DIMENSIONS[capsule.default_aspect_ratio]
        profile_cfg = raw_safe_zones["profiles"][capsule.default_safe_zone_profile]
        canvas_cfg = profile_cfg.get("canvas", raw_safe_zones["canvas"])
        assert (canvas_cfg["width"], canvas_cfg["height"]) == (expected_w, expected_h)

    # Check curated specifics
    assert load_genre_capsule("persian_explainer").default_scene_type == "whiteboard_stroke"
    assert load_genre_capsule("finance_data").default_aspect_ratio == "16:9"
    assert load_genre_capsule("finance_data").default_format_profile == "longform"
    assert load_genre_capsule("editorial_news").default_style_pack_id == "editorial_noir_gold"
    assert load_genre_capsule("comic_story").default_style_pack_id == "manhwa_ink_comic"
    assert load_genre_capsule("product_showcase").default_aspect_ratio == "4:5"
    assert load_genre_capsule("product_showcase").default_safe_zone_profile == "instagram_feed_4x5"


@pytest.mark.parametrize(
    "unsafe_id",
    [
        "../etc/passwd",
        "../../config/plugins",
        "a/b",
        r"..\secret",
        "bad\x00id",
        "",
        "UPPERCASE",
        ".hidden",
        "persian_explainer.json",
    ],
)
def test_load_genre_capsule_rejects_path_traversal_and_unsafe_ids(unsafe_id: str) -> None:
    with pytest.raises(ValueError):
        load_genre_capsule(unsafe_id, CONFIG_DIR)


def test_load_genre_capsule_missing_and_resolve_dir_helpers(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_genre_capsule("nonexistent_capsule_xyz", CONFIG_DIR)

    assert resolve_capsules_dir(None) == DEFAULT_CAPSULES_DIR
    assert resolve_capsules_dir(CONFIG_DIR) == CONFIG_DIR / "genre_capsules"

    # Direct directory containing capsule JSONs
    custom_dir = tmp_path / "my_caps"
    custom_dir.mkdir()
    sample_capsule = {
        "id": "custom_demo",
        "name": "Custom Demo",
        "description": "Direct directory capsule test.",
        "default_style_pack_id": "blueprint_puppet",
        "default_tone_id": "conversational_tehrani",
        "default_scene_type": "kinetic_typo",
        "recommended_scene_types": ["kinetic_typo", "whiteboard_stroke"],
    }
    (custom_dir / "custom_demo.json").write_text(
        json.dumps(sample_capsule), encoding="utf-8"
    )
    assert resolve_capsules_dir(custom_dir) == custom_dir
    loaded = load_genre_capsule("custom_demo", custom_dir)
    assert loaded.id == "custom_demo"
    assert [c["id"] for c in list_genre_capsules(custom_dir)] == ["custom_demo"]

    # Model rejects invalid scene_type and unknown tone_id
    with pytest.raises(ValidationError):
        GenreCapsuleV1(
            id="bad_scene",
            name="Bad",
            description="Invalid scene test.",
            default_style_pack_id="blueprint_puppet",
            default_scene_type="unknown_scene",
            recommended_scene_types=["kinetic_typo"],
        )
    with pytest.raises(ValidationError):
        GenreCapsuleV1(
            id="bad_tone",
            name="Bad Tone",
            description="Invalid tone test.",
            default_style_pack_id="blueprint_puppet",
            default_tone_id="nonexistent_tone",
            default_scene_type="kinetic_typo",
            recommended_scene_types=["kinetic_typo"],
        )


# ---------------------------------------------------------------------------
# 2. MarkdownVideoDirector: Lossless Persian RTL Round-Trip & Shorthand
# ---------------------------------------------------------------------------


def test_video_md_lossless_roundtrip_persian_rtl_zwnj_kasra_and_props() -> None:
    director = MarkdownVideoDirector()
    zwnj = "\u200c"
    kasra = "\u0650"

    source_md = (
        "---\n"
        "id: demo_fintech_01\n"
        f"title: تحلیل{kasra} تورم می{zwnj}لیاردی ۱۴۰۵\n"
        "lang: fa\n"
        "capsule: finance_data\n"
        "aspect_ratio: 16:9\n"
        "style_pack_id: fintech_terminal\n"
        "format_profile: longform\n"
        "safe_zone_profile: youtube_16x9\n"
        "tone_id: newsreader_doc\n"
        "fps: 30\n"
        "require_hero_approval: true\n"
        'extensions: {"series": "macro_weekly", "episode": 7}\n'
        "---\n\n"
        "## Beat b1 [hook]\n"
        "- scene_type: data_kpi_chart\n"
        "- duration_ms: 2800\n"
        "- visual_mode: vector_motion\n"
        "- transition_in: slide_rtl\n"
        "- transition_ms: 260\n"
        "- tone_tag: calm_authoritative\n"
        '- scene_props: {"kpi_label": "رشد سالانه", "kpi_value": "+۴۲٪", "series": [12, 27, 42]}\n'
        f"- display: رشد{kasra} ۴۲ درصدی در سه{zwnj}ماهه اول!\n"
        f"- tts: [calm authoritative broadcast] رشد{kasra} چهل و دو درصدی در سه{zwnj}ماهه اول!\n\n"
        "## Beat b2\n"
        "- scene_type: split_compare\n"
        "- duration_ms: 3400\n"
        "- visual_mode: real_photo\n"
        "- transition_in: crossfade\n"
        "- transition_ms: 300\n"
        '- scene_props: {"left": "۱۴۰۴", "right": "۱۴۰۵"}\n'
        f"- display: مقایسه{zwnj}ی شاخص{kasra} تورم نسبت به پارسال.\n"
        f"- tts: مقایسه{zwnj}ی شاخص{kasra} تورم نسبت به سال گذشته.\n"
    )

    spec1 = director.parse_video_md(source_md, config_dir=CONFIG_DIR)
    assert spec1.project_meta.id == "demo_fintech_01"
    assert spec1.project_meta.aspect_ratio == "16:9"
    assert (spec1.project_meta.width, spec1.project_meta.height) == (1920, 1080)
    assert spec1.project_meta.format_profile == "longform"
    assert spec1.project_meta.safe_zone_profile == "youtube_16x9"
    assert spec1.project_meta.fps == 30
    assert spec1.extensions["genre_capsule_id"] == "finance_data"
    assert spec1.extensions["require_hero_approval"] is True
    assert spec1.extensions["tone_id"] == "newsreader_doc"
    assert spec1.extensions["series"] == "macro_weekly"
    assert spec1.extensions["episode"] == 7

    assert len(spec1.beats) == 2
    b1, b2 = spec1.beats
    assert b1.id == "b1"
    assert b1.is_hook is True
    assert b1.scene_type == "data_kpi_chart"
    assert b1.transition_in == "slide_rtl"
    assert b1.transition_ms == 260
    assert b1.tone_tag == "calm_authoritative"
    assert b1.scene_props == {
        "kpi_label": "رشد سالانه",
        "kpi_value": "+۴۲٪",
        "series": [12, 27, 42],
    }
    assert zwnj in b1.display_text and kasra in b1.display_text
    assert zwnj in b1.tts_text and kasra in b1.tts_text
    assert b1.tts_text.startswith("[calm authoritative broadcast]")
    assert b1.display_text != b1.tts_text
    assert b2.is_hook is False
    assert b2.visual_mode == "real_photo"

    dumped1 = director.dump_video_md(spec1)
    spec2 = director.parse_video_md(dumped1, config_dir=CONFIG_DIR)
    dumped2 = director.dump_video_md(spec2)

    assert spec2.model_dump() == spec1.model_dump()
    assert dumped1 == dumped2


def test_video_md_ergonomic_shorthand_and_capsule_default_precedence() -> None:
    director = MarkdownVideoDirector()

    # Plain prose beats, omitted tts, omitted beat IDs, omitted project id, capsule defaults applied
    shorthand_md = (
        "---\n"
        "title: بررسی محصول جدید\n"
        "capsule: product_showcase\n"
        "---\n\n"
        "## Beat [hook]\n"
        "این طراحی مینیمال واقعا فرق داره!\n\n"
        "## Beat\n"
        "- scene_type: photo_kenburns\n"
        "- duration_ms: 3100\n"
        "کیفیت ساخت بالا با وزن خیلی کم.\n"
    )

    spec = director.parse_video_md(shorthand_md, config_dir=CONFIG_DIR)
    assert spec.project_meta.id == "video_md_project"
    assert spec.project_meta.style_pack_id == "swiss_minimal_paper"
    assert spec.project_meta.aspect_ratio == "4:5"
    assert (spec.project_meta.width, spec.project_meta.height) == (1080, 1350)
    assert spec.project_meta.safe_zone_profile == "instagram_feed_4x5"
    assert spec.extensions["genre_capsule_id"] == "product_showcase"
    assert spec.extensions["require_hero_approval"] is True
    assert spec.extensions["tone_id"] == "conversational_tehrani"

    assert [b.id for b in spec.beats] == ["b1", "b2"]
    assert spec.beats[0].is_hook is True
    assert spec.beats[0].scene_type == "product_showcase"  # capsule default
    assert spec.beats[0].target_duration_ms == 2600  # capsule default
    assert spec.beats[0].transition_in == "wipe"  # capsule default
    assert spec.beats[0].transition_ms == 240  # capsule default
    assert spec.beats[0].display_text == "این طراحی مینیمال واقعا فرق داره!"
    assert spec.beats[0].tts_text == spec.beats[0].display_text

    # Explicit beat overrides win over capsule defaults
    assert spec.beats[1].is_hook is False
    assert spec.beats[1].scene_type == "photo_kenburns"
    assert spec.beats[1].target_duration_ms == 3100

    # Explicit frontmatter overrides win over capsule defaults + project_id kwarg works
    override_md = (
        "---\n"
        "title: Launch Teaser\n"
        "capsule: finance_data\n"
        "aspect_ratio: 1:1\n"
        "safe_zone_profile: square_1x1\n"
        "style_pack_id: terminal_obsidian\n"
        "require_hero_approval: false\n"
        "---\n\n"
        "## Beat intro [hook]\n"
        "Quick square market recap.\n"
    )
    override_spec = director.parse_video_md(
        override_md,
        project_id="explicit_proj_99",
        config_dir=CONFIG_DIR,
    )
    assert override_spec.project_meta.id == "explicit_proj_99"
    assert override_spec.project_meta.aspect_ratio == "1:1"
    assert override_spec.project_meta.safe_zone_profile == "square_1x1"
    assert override_spec.project_meta.style_pack_id == "terminal_obsidian"
    assert override_spec.extensions["genre_capsule_id"] == "finance_data"
    assert override_spec.extensions["require_hero_approval"] is False

    # ASCII title auto-slugifies when id & project_id are both omitted
    slug_spec = director.parse_video_md(override_md, config_dir=CONFIG_DIR)
    assert slug_spec.project_meta.id == "launch_teaser"


# ---------------------------------------------------------------------------
# 3. Security, Injection & Validation Edge Cases
# ---------------------------------------------------------------------------


def test_video_md_security_and_validation_edges() -> None:
    director = MarkdownVideoDirector()

    # 1. Oversized VIDEO.md (>256KB) rejected
    oversized = "## Beat b1\n" + ("a" * (MAX_VIDEO_MD_BYTES + 16))
    with pytest.raises(ValueError, match="MAX_VIDEO_MD_BYTES"):
        director.parse_video_md(oversized)

    # 2. UTS #55 line-break spoofing & BiDi override rejected
    for bad_cp in ("\u2028", "\u2029", "\u0085", "\u202e"):
        spoofed = f"## Beat b1\n- display: سلام{bad_cp}دنیا\n"
        with pytest.raises(ValueError, match="UTS #55"):
            director.parse_video_md(spoofed)

    # 3. Malformed scene_props JSON or non-object JSON rejected
    bad_json_md = "## Beat b1\n- scene_props: {not valid json}\n- display: تست\n"
    with pytest.raises(ValueError, match="scene_props"):
        director.parse_video_md(bad_json_md)

    list_props_md = '## Beat b1\n- scene_props: ["not", "an", "object"]\n- display: تست\n'
    with pytest.raises(ValueError, match="JSON object"):
        director.parse_video_md(list_props_md)

    # 4. Empty or no-beat markdown rejected
    with pytest.raises(ValueError, match="at least one"):
        director.parse_video_md("---\ntitle: خالی\n---\n\nبدون بیت.\n")

    # 5. Unterminated frontmatter rejected
    with pytest.raises(ValueError, match="Unterminated frontmatter"):
        director.parse_video_md("---\ntitle: broken\n## Beat b1\nتست\n")

    # 6. Duplicate beat IDs rejected
    dup_md = "## Beat b1\n- display: اول\n\n## Beat b1\n- display: دوم\n"
    with pytest.raises(ValueError, match="Duplicate beat IDs"):
        director.parse_video_md(dup_md)

    # 7. Beat count > MAX_VIDEO_MD_BEATS rejected
    too_many = "\n\n".join(
        f"## Beat b{i}\n- display: beat {i}" for i in range(MAX_VIDEO_MD_BEATS + 1)
    )
    with pytest.raises(ValueError, match="MAX_VIDEO_MD_BEATS"):
        director.parse_video_md(too_many)

    # 8. CRLF / newline injection in title & display_text safely escaped on dump & round-trip
    tricky_spec = ProjectSpecV1(
        project_meta=ProjectMeta(
            id="inject_guard_01",
            title="Line1\nstyle_pack_id: evil_pack\r\n---\n## Beat injected",
            lang="fa",
        ),
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                display_text="متن اول\n## Beat fake_beat\n- scene_type: kinetic_typo",
                tts_text="متن اول",
            )
        ],
    )
    dumped = director.dump_video_md(tricky_spec)
    assert "\r" not in dumped
    assert sum(1 for ln in dumped.splitlines() if ln.startswith("## Beat ")) == 1
    assert sum(1 for ln in dumped.splitlines() if ln.startswith("style_pack_id:")) == 1
    reparsed = director.parse_video_md(dumped, config_dir=CONFIG_DIR)
    assert len(reparsed.beats) == 1
    assert reparsed.project_meta.style_pack_id == "blueprint_puppet"
    assert reparsed.project_meta.title == tricky_spec.project_meta.title
    assert reparsed.beats[0].display_text == tricky_spec.beats[0].display_text


# ---------------------------------------------------------------------------
# 4. Container & PluginRegistry Registration + Handoff Contract
# ---------------------------------------------------------------------------


def test_markdown_video_director_registered_in_container_and_handoff(tmp_path: Path) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    container = build_container(settings)

    director_manifests = container.registry.list_manifests(kind=PluginKind.DIRECTOR)
    director_ids = [m.id for m in director_manifests]
    assert "markdown_video_director" in director_ids

    plugin = container.registry.resolve(
        PluginKind.DIRECTOR,
        preferred_id="markdown_video_director",
    )
    assert isinstance(plugin, MarkdownVideoDirector)
    assert isinstance(plugin, DirectorProvider)
    assert plugin.healthcheck()["ok"] is True

    spec = plugin.parse_video_md(
        "---\n"
        "id: handoff_demo\n"
        "title: دمو هندآف\n"
        "capsule: persian_explainer\n"
        "---\n\n"
        "## Beat b1 [hook]\n"
        "نکته طلایی ویدیوی امروز!\n",
        config_dir=CONFIG_DIR,
    )
    handoff = plugin.prepare_handoff(spec)
    assert handoff["mode"] == "markdown_video_director"
    assert handoff["provider_id"] == "markdown_video_director"
    assert handoff["project_id"] == "handoff_demo"
    assert handoff["title"] == "دمو هندآف"
    assert handoff["beat_count"] == 1
    assert isinstance(handoff["video_md"], str)

    reparsed = plugin.parse_video_md(handoff["video_md"], config_dir=CONFIG_DIR)
    assert reparsed.model_dump() == spec.model_dump()


# ---------------------------------------------------------------------------
# 5. Regressions: Director Priority Fallback, BeatSpec IDs & Full Round-Trip
# ---------------------------------------------------------------------------


def test_director_priority_keeps_manual_editor_ahead_of_markdown_director(
    tmp_path: Path,
) -> None:
    settings = Settings(data_dir=tmp_path / "data")
    container = build_container(settings)
    registry = container.registry

    # Default chain preserves interactive_handoff -> manual_editor -> markdown_video_director
    default_chain_ids = [p.manifest.id for p in registry.resolve_chain(PluginKind.DIRECTOR)]
    assert default_chain_ids == [
        "interactive_handoff",
        "manual_editor",
        "markdown_video_director",
    ]

    # When interactive_handoff is disabled, manual_editor stays ahead of markdown_video_director
    registry.configure("interactive_handoff", enabled=False)
    fallback_chain_ids = [p.manifest.id for p in registry.resolve_chain(PluginKind.DIRECTOR)]
    assert fallback_chain_ids == ["manual_editor", "markdown_video_director"]
    assert registry.resolve(PluginKind.DIRECTOR).manifest.id == "manual_editor"


def test_video_md_accepts_and_roundtrips_all_valid_beatspec_ids() -> None:
    director = MarkdownVideoDirector()
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(
            id="beat_ids_regression_01",
            title="BeatSpec Safe ID Regression",
            lang="en",
        ),
        beats=[
            BeatSpec(
                id="a_b",
                index=0,
                is_hook=True,
                display_text="Hook with underscored beat ID.",
                tts_text="Hook with underscored beat ID.",
            ),
            BeatSpec(
                id="scene_1-intro",
                index=1,
                display_text="Second beat with hyphens and underscores.",
                tts_text="Second beat with hyphens and underscores.",
            ),
            BeatSpec(
                id="beat_1",
                index=2,
                display_text="Third beat with numeric suffix.",
                tts_text="Third beat with numeric suffix.",
            ),
            BeatSpec(
                id="beat",
                index=3,
                display_text="Fourth beat literally named beat.",
                tts_text="Fourth beat literally named beat.",
            ),
        ],
    )

    dumped = director.dump_video_md(spec)
    reparsed = director.parse_video_md(dumped, config_dir=CONFIG_DIR)
    assert [b.id for b in reparsed.beats] == ["a_b", "scene_1-intro", "beat_1", "beat"]
    assert reparsed.model_dump() == spec.model_dump()

    # Unsafe control characters / newlines / brackets / traversal / punctuation rejected by BeatSpec
    for unsafe_id in (
        "bad\nid",
        "bad\rid",
        "bad\x00id",
        "bad\x1bid",
        "bad[hook]",
        " padded ",
        "../escape",
        "a.b",
        "beat:1",
    ):
        with pytest.raises(ValidationError):
            BeatSpec(
                id=unsafe_id,
                index=0,
                display_text="Text",
                tts_text="Text",
            )
        # Even if BeatSpec validation is bypassed via model_construct, dump_video_md rejects unsafe
        if unsafe_id in ("bad\nid", "bad\rid", "bad\x00id", "bad\x1bid", "bad[hook]", " padded "):
            bad_spec = ProjectSpecV1.model_construct(
                project_meta=ProjectMeta(id="bad_beat_id_test", title="Bad ID"),
                beats=[
                    BeatSpec.model_construct(
                        id=unsafe_id,
                        index=0,
                        display_text="Text",
                        tts_text="Text",
                    )
                ],
            )
            with pytest.raises(ValueError):
                director.dump_video_md(bad_spec)

    with pytest.raises(ValueError, match="Bracket"):
        director.parse_video_md("## Beat bad[1]\n- display: hello\n")


def test_video_md_lossless_full_canonical_project_spec_roundtrip() -> None:
    director = MarkdownVideoDirector()

    custom_overlay = OverlayLayerSpec(
        id="sponsor_banner_01",
        layer_type=OverlayLayerType.SPONSOR_BANNER,
        plugin_id="sponsor_ad_overlay",
        enabled=True,
        z_index=80,
        anchor=AnchorPosition.BOTTOM_CENTER,
        rect=RectPx(x=60, y=900, width=600, height=140),
        margin_x=40,
        margin_y=120,
        opacity=0.95,
        time_window=TimeWindowMs(start_ms=500, end_ms=4200),
        safe_zone_policy=SafeZonePolicy.STRICT,
        animation_preset="slide_up",
        is_paid_promotion=True,
        audio_duck_db=-8.0,
        asset_ref="assets/sponsor_badge.png",
        props={"sponsor_name": "پارس‌تک", "cta": "کد تخفیف ۲۰٪"},
    )
    beat_overlay = OverlayLayerSpec(
        id="beat_qr_01",
        layer_type=OverlayLayerType.QR_PROMO,
        anchor=AnchorPosition.TOP_RIGHT,
        rect=RectPx(x=520, y=180, width=160, height=160),
        time_window=TimeWindowMs(start_ms=200, end_ms=2400),
        props={"url": "https://example.com/promo"},
    )
    tasl = TaslAttribution(
        title="Tehran Skyline at Dusk",
        author="Sara Rahimi",
        source_url="https://example.com/photos/tehran",
        license_id="CC-BY-4.0",
    )
    sfx_hit = SfxCue(sfx_id="whoosh_soft", offset_ms=150, gain_db=-9.5)
    sfx_pop = SfxCue(sfx_id="ui_pop", offset_ms=1200, gain_db=-4.0)

    rich_spec = ProjectSpecV1(
        project_meta=ProjectMeta(
            id="canonical_full_rt_01",
            title="آزمون کامل تمام فیلدهای پروژه",
            lang="fa",
            brand_kit_id="kit_persian_pro",
            ad_campaign_id="camp_spring_1405",
            style_pack_id="fintech_terminal",
            typography_pack_id="fa_pixel_handjet",
            safe_zone_profile="instagram_reels",
            aspect_ratio="9:16",
            format_profile="shorts",
            duration_band="deep_explainer",
            fps=30,
            width=720,
            height=1280,
            clean_plate_export=True,
            status=JobStage.SCRIPT_LOCKED,
        ),
        beats=[
            BeatSpec(
                id="scene_1_intro",
                index=0,
                is_hook=True,
                display_text="چرا این تغییر همه‌چیز را عوض می‌کند؟",
                tts_text="[excited] چرا این تغییر همه‌چیز را عوض می‌کند؟",
                speaker_id="host_main",
                voice_id_override="voice_fa_host_99",
                tone_tag="excited_hook",
                visual_mode="real_photo",
                target_duration_ms=2700,
                asset_refs=["assets/tehran_dusk.jpg", "assets/chart_overlay.svg"],
                tasl_attributions=[tasl],
                camera_preset="slow_zoom_in",
                sfx_cues=[sfx_hit, sfx_pop],
                puppet_state={"pose": "pointing", "expression": "surprised", "blink": True},
                beat_overlays=[beat_overlay],
                scene_type="photo_kenburns",
                scene_props={"caption_position": "bottom", "vignette": 0.35},
                transition_in="slide_rtl",
                transition_ms=250,
            ),
            BeatSpec(
                id="a_b",
                index=1,
                is_hook=False,
                display_text="اینجا جزئیات دقیق را ببینید.",
                tts_text="اینجا جزئیات دقیق را ببینید.",
                speaker_id="cohost_analyst",
                voice_id_override="voice_fa_analyst_02",
                visual_mode="vector_motion",
                target_duration_ms=3100,
                camera_preset="pan_left",
                scene_type="data_kpi_chart",
                scene_props={"kpi_value": "+۸۷٪"},
                transition_in="crossfade",
                transition_ms=300,
            ),
        ],
        hook_variants=[
            [
                BeatSpec(
                    id="alt_hook_1",
                    index=0,
                    is_hook=True,
                    display_text="نسخه دوم قلاب: فقط ۳ ثانیه وقت بده!",
                    tts_text="نسخه دوم قلاب: فقط سه ثانیه وقت بده!",
                    sfx_cues=[sfx_hit],
                    scene_type="kinetic_typo",
                )
            ],
            [
                BeatSpec(
                    id="alt_hook_2",
                    index=0,
                    is_hook=True,
                    display_text="نسخه سوم قلاب با داده واقعی!",
                    tts_text="نسخه سوم قلاب با داده واقعی!",
                    scene_type="data_kpi_chart",
                )
            ],
        ],
        audio_config=AudioConfigSpec(
            voice_provider="elevenlabs_rest",
            voice_id="voice_fa_01",
            model_id="eleven_v3",
            stability=0.62,
            similarity_boost=0.84,
            clone_strength=0.25,
            post_atempo=1.08,
            dialogue_mode=True,
            stereo_pan=-0.15,
            environment_id="podcast_booth",
            bgm_id="lofi_persian_03",
            duck_db=-24.0,
            target_lufs=-15.5,
            pronunciation_dict_version="v2",
            seed=None,
        ),
        custom_overlays=[custom_overlay],
        disclosure=DisclosureProfile(
            voice_provenance=VoiceProvenance.STOCK_AI,
            realistic_synthetic_visuals=True,
            has_paid_product_placement=True,
            studio_disclosure_confirmed=True,
            c2pa_explicit_opt_in=True,
            eu_ai_act_art50_enabled=True,
            preserve_audio_provenance_watermark=True,
            youtube_synthetic_media_submitted=True,
        ),
        extensions={
            "require_hero_approval": True,
            "hero_approved": True,
            "tone_id": "newsreader_doc",
            "series_code": "ep_42",
            "tags": ["fintech", "persian"],
        },
    )

    dumped = director.dump_video_md(rich_spec)
    reparsed = director.parse_video_md(dumped, config_dir=CONFIG_DIR)

    assert reparsed.model_dump() == rich_spec.model_dump()
    assert director.dump_video_md(reparsed) == dumped

    # Explicit checks on critical preserved fields
    assert reparsed.audio_config.voice_id == "voice_fa_01"
    assert reparsed.audio_config.model_id == "eleven_v3"
    assert reparsed.audio_config.seed is None
    assert reparsed.disclosure.voice_provenance == VoiceProvenance.STOCK_AI
    assert reparsed.disclosure.has_paid_product_placement is True
    assert reparsed.disclosure.eu_ai_act_art50_enabled is True
    assert len(reparsed.custom_overlays) == 1
    assert len(reparsed.hook_variants) == 2
    assert (reparsed.project_meta.width, reparsed.project_meta.height) == (720, 1280)
    assert reparsed.project_meta.status == JobStage.SCRIPT_LOCKED
    assert reparsed.extensions["hero_approved"] is True
    assert reparsed.extensions["series_code"] == "ep_42"
    assert reparsed.beats[0].tasl_attributions == [tasl]
    assert reparsed.beats[0].sfx_cues == [sfx_hit, sfx_pop]
    assert reparsed.beats[0].beat_overlays == [beat_overlay]

    # Shorthand VIDEO.md omitting optional fields still parses cleanly with defaults,
    # and dumping a default spec omits default optional lines to keep Markdown clean.
    shorthand = (
        "---\n"
        "id: minimal_shorthand_01\n"
        "title: ویدیو ساده\n"
        "---\n\n"
        "## Beat [hook]\n"
        "سلام دنیا!\n"
    )
    minimal_spec = director.parse_video_md(shorthand, config_dir=CONFIG_DIR)
    assert minimal_spec.audio_config == AudioConfigSpec()
    assert minimal_spec.disclosure == DisclosureProfile()
    assert minimal_spec.custom_overlays == []
    assert minimal_spec.hook_variants == []
    assert minimal_spec.beats[0].tasl_attributions == []
    assert minimal_spec.beats[0].sfx_cues == []
    assert minimal_spec.beats[0].beat_overlays == []

    minimal_dumped = director.dump_video_md(minimal_spec)
    for omitted_key in (
        "audio_config:",
        "disclosure:",
        "custom_overlays:",
        "hook_variants:",
        "brand_kit_id:",
        "ad_campaign_id:",
        "status:",
        "width:",
        "height:",
        "- tasl_attributions:",
        "- sfx_cues:",
        "- beat_overlays:",
        "- speaker_id:",
        "- voice_id_override:",
        "- camera_preset:",
    ):
        assert omitted_key not in minimal_dumped

    # Control chars / NUL bytes inside structured fields are rejected on dump
    bad_audio_spec = minimal_spec.model_copy(
        update={"audio_config": AudioConfigSpec(voice_id="bad\x00voice")}
    )
    with pytest.raises(ValueError, match="Null byte"):
        director.dump_video_md(bad_audio_spec)


def test_product_showcase_capsule_preserves_split_compare_for_comparison_props() -> None:
    """PR #22 CR #1: omitted scene_type with comparison props retains split_compare."""
    director = MarkdownVideoDirector()
    md = (
        "---\n"
        "id: prod_compare_compat\n"
        "title: مقایسه نسخه پایه و حرفه‌ای\n"
        "lang: fa\n"
        "capsule: product_showcase\n"
        "---\n\n"
        "## Beat b1 [hook]\n"
        '- scene_props: {"slot_a": {"title": "Basic"}, "slot_b": {"title": "Pro"}}\n'
        "- display: مقایسه نسخه پایه و حرفه‌ای\n\n"
        "## Beat b2\n"
        '- scene_props: {"headline": "ساعت هوشمند", "price": "۹۹ دلار"}\n'
        "- display: معرفی محصول جدید\n\n"
        "## Beat b3\n"
        "- scene_type: product_showcase\n"
        '- scene_props: {"slot_a": {"title": "Basic"}, "slot_b": {"title": "Pro"}}\n'
        "- display: انتخاب صریح صحنه\n"
    )
    spec = director.parse_video_md(md)
    assert spec.beats[0].scene_type == "split_compare"
    assert spec.beats[1].scene_type == "product_showcase"
    assert spec.beats[2].scene_type == "product_showcase"


def test_custom_capsule_declarative_prop_scene_routes_without_hardcoded_id(tmp_path: Path) -> None:
    """Wave 5: ANY capsule routes props -> scene_type via render_profile.prop_scene_routes."""
    custom_dir = tmp_path / "capsules"
    custom_dir.mkdir()
    custom_capsule = {
        "id": "custom_hybrid_explainer",
        "name": "Custom Hybrid Explainer",
        "description": "Custom capsule verifying declarative prop_scene_routes.",
        "default_style_pack_id": "blueprint_puppet",
        "default_tone_id": "conversational_tehrani",
        "default_scene_type": "kinetic_typo",
        "recommended_scene_types": ["kinetic_typo", "split_compare", "data_kpi_chart"],
        "render_profile": {
            "default_visual_mode": "vector_motion",
            "default_scene_type": "kinetic_typo",
            "prop_scene_routes": {
                "data_kpi_chart": ["kpi_value", "series"],
                "split_compare": ["before", "after"],
            },
            "caption_mode": "dom_rtl",
            "parity_check": False,
            "character_continuity": False,
            "default_overlay_ids": ["system_rtl_captions"],
        },
    }
    (custom_dir / "custom_hybrid_explainer.json").write_text(
        json.dumps(custom_capsule), encoding="utf-8"
    )
    director = MarkdownVideoDirector()
    md = (
        "---\n"
        "id: custom_prop_routes_demo\n"
        "title: تست مسیر‌یابی اعلانی\n"
        "capsule: custom_hybrid_explainer\n"
        "---\n\n"
        "## Beat b1 [hook]\n"
        '- scene_props: {"kpi_value": "+۴۲٪", "series": [10, 20, 42]}\n'
        "- display: رشد سریع شاخص\n\n"
        "## Beat b2\n"
        '- scene_props: {"before": "قدیم", "after": "جدید"}\n'
        "- display: مقایسه قبل و بعد\n\n"
        "## Beat b3\n"
        "- display: جمع‌بندی ساده\n"
    )
    spec = director.parse_video_md(md, config_dir=custom_dir)
    assert [b.scene_type for b in spec.beats] == [
        "data_kpi_chart",
        "split_compare",
        "kinetic_typo",
    ]


def test_wave5_r5b_m4_no_capsule_derives_scene_type_from_active_theme_pack() -> None:
    """Verify m4: capsule=None derives default scene_type from active theme render_profile."""
    director = MarkdownVideoDirector()

    # 1. Default style_pack_id ('blueprint_puppet') keeps 'blueprint_puppet' via theme profile
    md_default = (
        "---\n"
        "id: no_capsule_default\n"
        "title: تست پیش‌فرض\n"
        "lang: fa\n"
        "---\n\n"
        "## Beat b1 [hook]\n"
        "- display: تیتر اول\n"
    )
    spec_default = director.parse_video_md(md_default)
    assert spec_default.project_meta.style_pack_id == "blueprint_puppet"
    assert spec_default.beats[0].scene_type == "blueprint_puppet"

    # 2. retro_desk theme pack (no capsule) derives 'photo_kenburns'
    md_retro = (
        "---\n"
        "id: no_capsule_retro\n"
        "title: تست رترو\n"
        "lang: fa\n"
        "style_pack_id: retro_desk\n"
        "---\n\n"
        "## Beat b1 [hook]\n"
        "- display: عکس تاریخی\n"
    )
    spec_retro = director.parse_video_md(md_retro)
    assert spec_retro.beats[0].scene_type == "photo_kenburns"

    # 3. cutaway theme pack (no capsule) derives 'kinetic_typo'
    md_cutaway = (
        "---\n"
        "id: no_capsule_cutaway\n"
        "title: تست کات‌اوی\n"
        "lang: fa\n"
        "style_pack_id: cutaway\n"
        "---\n\n"
        "## Beat b1 [hook]\n"
        "- display: تیتر سریع\n"
    )
    spec_cutaway = director.parse_video_md(md_cutaway)
    assert spec_cutaway.beats[0].scene_type == "kinetic_typo"

    # 4. Direct _build_beat_spec without capsule or theme_render_profile falls back to kinetic_typo
    raw_beat = {
        "id": "b1",
        "is_hook": True,
        "fields": {"display": "fallback check"},
        "prose": [],
    }
    direct_beat = MarkdownVideoDirector._build_beat_spec(raw_beat, idx=0, capsule=None)
    assert direct_beat.scene_type == "kinetic_typo"


def test_pr48_r1_cutaway_explainer_plate_fallback_and_profile_scene_visual_defaults(
    tmp_path: Path,
) -> None:
    """PR #48 Round 1 #1 & #11: cutaway_explainer fallback, theme visual_mode, rp default_scene."""
    director = MarkdownVideoDirector()

    # 1. cutaway_explainer capsule defaults to vector_motion so plate-less steam-valve beats render
    cap = load_genre_capsule("cutaway_explainer", CONFIG_DIR)
    assert cap.render_profile.default_visual_mode == "vector_motion"

    steam_valve_md = (
        "---\n"
        "id: steam_valve_cutaway\n"
        "title: سوپاپ بخار چطور کار می‌کند؟\n"
        "capsule: cutaway_explainer\n"
        "aspect_ratio: 9:16\n"
        "---\n"
        "## Beat b1 [hook]\n"
        "- display: این فقط یک قطعه فلزی ساده نیست\n"
        "- tts: خیلی‌ها فکر می‌کنند این فقط یک قطعه فلزی ساده است.\n\n"
        "## Beat b2\n"
        '- scene_props: {"video_plate_url": "plates/valve.mp4"}\n'
        "- display: فشار دیگ به ۲۵۰ بار می‌رسد\n\n"
        "## Beat b3\n"
        "- visual_mode: video_plate\n"
        "- display: درخواست صریح پلیت بدون منبع حفظ می‌شود\n"
    )
    valve_spec = director.parse_video_md(steam_valve_md, config_dir=CONFIG_DIR)
    assert valve_spec.beats[0].visual_mode == "vector_motion"
    assert valve_spec.beats[1].visual_mode == "video_plate"
    # Explicit visual_mode: video_plate without a plate source MUST stay video_plate for preflight!
    assert valve_spec.beats[2].visual_mode == "video_plate"

    # 2. No capsule + cutaway theme (default_visual_mode='video_plate'):
    #    falls back to vector_motion without plate source, selects video_plate when source exists
    md_cutaway_theme = (
        "---\n"
        "id: cutaway_theme_visual_modes\n"
        "title: تست تم کات‌اوی\n"
        "style_pack_id: cutaway\n"
        'extensions: {"shot_manifest": {"shots": [{"id": "b3", "duration_s": 2.5}]}}\n'
        "---\n"
        "## Beat b1 [hook]\n"
        "- display: بدون پلیت\n\n"
        "## Beat b2\n"
        '- asset_refs: ["plates/shot_02.mp4"]\n'
        "- display: با ارجاع فایل\n\n"
        "## Beat b3\n"
        "- display: با مانیفست تولید ویدیو\n"
    )
    cutaway_spec = director.parse_video_md(md_cutaway_theme, config_dir=CONFIG_DIR)
    assert [b.visual_mode for b in cutaway_spec.beats] == [
        "vector_motion",
        "video_plate",
        "video_plate",
    ]

    # 3. No capsule + custom theme with default_visual_mode='real_photo' honors theme visual_mode
    custom_cfg = tmp_path / "cfg_custom_theme"
    (custom_cfg / "style_packs").mkdir(parents=True)
    (custom_cfg / "genre_capsules").mkdir(parents=True)
    base_theme = json.loads(
        (CONFIG_DIR / "style_packs" / "retro_desk.json").read_text(encoding="utf-8")
    )
    base_theme["id"] = "photo_first_theme"
    base_theme["render_profile"]["default_visual_mode"] = "real_photo"
    (custom_cfg / "style_packs" / "photo_first_theme.json").write_text(
        json.dumps(base_theme), encoding="utf-8"
    )
    md_photo_theme = (
        "---\n"
        "id: photo_theme_mode\n"
        "title: تست عکس\n"
        "style_pack_id: photo_first_theme\n"
        "---\n"
        "## Beat b1 [hook]\n"
        "- display: عکس واقعی\n"
    )
    photo_spec = director.parse_video_md(md_photo_theme, config_dir=custom_cfg)
    assert photo_spec.beats[0].visual_mode == "real_photo"

    # 4. Explicit capsule.render_profile.default_scene_type overrides legacy default_scene_type
    cap_override = {
        "id": "rp_scene_override_cap",
        "name": "RP Scene Override",
        "description": "Capsule testing render_profile.default_scene_type precedence.",
        "default_style_pack_id": "blueprint_puppet",
        "default_tone_id": "conversational_tehrani",
        "default_scene_type": "whiteboard_stroke",
        "recommended_scene_types": ["whiteboard_stroke", "data_kpi_chart"],
        "render_profile": {
            "default_visual_mode": "vector_motion",
            "default_scene_type": "data_kpi_chart",
        },
    }
    (custom_cfg / "genre_capsules" / "rp_scene_override_cap.json").write_text(
        json.dumps(cap_override), encoding="utf-8"
    )
    cap_legacy_fb = {
        "id": "rp_scene_legacy_fb_cap",
        "name": "RP Scene Legacy Fallback",
        "description": "Capsule omitting render_profile.default_scene_type.",
        "default_style_pack_id": "blueprint_puppet",
        "default_tone_id": "conversational_tehrani",
        "default_scene_type": "whiteboard_stroke",
        "recommended_scene_types": ["whiteboard_stroke", "kinetic_typo"],
        "render_profile": {
            "parity_check": True,
        },
    }
    (custom_cfg / "genre_capsules" / "rp_scene_legacy_fb_cap.json").write_text(
        json.dumps(cap_legacy_fb), encoding="utf-8"
    )
    spec_rp_win = director.parse_video_md(
        "---\nid: rp_win\ntitle: تست\ncapsule: rp_scene_override_cap\n---\n"
        "## Beat b1\n- display: تست\n",
        config_dir=custom_cfg,
    )
    assert spec_rp_win.beats[0].scene_type == "data_kpi_chart"

    spec_legacy_win = director.parse_video_md(
        "---\nid: leg_win\ntitle: تست\ncapsule: rp_scene_legacy_fb_cap\n---\n"
        "## Beat b1\n- display: تست\n",
        config_dir=custom_cfg,
    )
    assert spec_legacy_win.beats[0].scene_type == "whiteboard_stroke"


def test_pr48_r2_videomd_honors_project_extensions_render_profile_overrides() -> None:
    """PR #48 Round 2: _build_beat_spec uses full theme -> capsule -> extensions.render_profile."""
    director = MarkdownVideoDirector()

    # 1. cutaway style pack (default_visual_mode='video_plate') overridden by project
    #    extensions.render_profile.default_visual_mode='vector_motion' + default_scene_type
    #    keeps asset_refs plate beats on 'vector_motion' while honoring explicit beat overrides.
    md_cutaway_override = (
        "---\n"
        "id: cutaway_ext_rp_override\n"
        "title: تست بازنویسی پروفایل رندر پروژه\n"
        "style_pack_id: cutaway\n"
        'extensions: {"render_profile": {"default_visual_mode": "vector_motion", '
        '"default_scene_type": "data_kpi_chart", '
        '"prop_scene_routes": {"split_compare": ["left", "right"]}}}\n'
        "---\n"
        "## Beat b1 [hook]\n"
        '- asset_refs: ["plates/shot_01.mp4"]\n'
        "- display: پلیت در asset_refs اما پیش‌فرض پروژه vector_motion است\n\n"
        "## Beat b2\n"
        '- scene_props: {"left": "قدیم", "right": "جدید"}\n'
        "- display: مسیر‌یابی از prop_scene_routes پروژه\n\n"
        "## Beat b3\n"
        "- visual_mode: video_plate\n"
        "- scene_type: photo_kenburns\n"
        "- display: مقادیر صریح بیت همیشه بر پروفایل غلبه دارند\n"
    )
    spec_override = director.parse_video_md(md_cutaway_override, config_dir=CONFIG_DIR)
    assert spec_override.beats[0].visual_mode == "vector_motion"
    assert spec_override.beats[0].scene_type == "data_kpi_chart"
    assert spec_override.beats[1].visual_mode == "vector_motion"
    assert spec_override.beats[1].scene_type == "split_compare"
    assert spec_override.beats[2].visual_mode == "video_plate"
    assert spec_override.beats[2].scene_type == "photo_kenburns"

    # 2. Capsule + extensions.render_profile.default_visual_mode='video_plate':
    #    overrides capsule defaults AND keeps plate-source guard for plate-less beats.
    md_cap_override = (
        "---\n"
        "id: cap_ext_rp_override\n"
        "title: تست بازنویسی کپسول با پروفایل پروژه\n"
        "capsule: persian_explainer\n"
        'extensions: {"render_profile": {"default_visual_mode": "video_plate", '
        '"default_scene_type": "data_kpi_chart"}}\n'
        "---\n"
        "## Beat b1 [hook]\n"
        "- display: بدون منبع پلیت باید به vector_motion برگردد\n\n"
        "## Beat b2\n"
        '- asset_refs: ["plates/shot_02.mp4"]\n'
        "- display: با منبع پلیت باید video_plate شود\n\n"
        "## Beat b3\n"
        "- visual_mode: vector_motion\n"
        '- asset_refs: ["plates/shot_03.mp4"]\n'
        "- display: حالت صریح بیت حفظ می‌شود\n"
    )
    spec_cap = director.parse_video_md(md_cap_override, config_dir=CONFIG_DIR)
    assert [b.visual_mode for b in spec_cap.beats] == [
        "vector_motion",
        "video_plate",
        "vector_motion",
    ]
    assert [b.scene_type for b in spec_cap.beats] == [
        "data_kpi_chart",
        "data_kpi_chart",
        "data_kpi_chart",
    ]




