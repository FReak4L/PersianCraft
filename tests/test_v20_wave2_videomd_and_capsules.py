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
    BeatSpec,
    PluginKind,
    ProjectMeta,
    ProjectSpecV1,
)
from persiancraft.core.persian_tones import PERSIAN_TONE_PRESETS
from persiancraft.core.plugins import DirectorProvider
from persiancraft.core.settings import Settings
from persiancraft.core.themes import load_theme_pack
from persiancraft.providers.director import MarkdownVideoDirector
from persiancraft.providers.director.adapters import MAX_VIDEO_MD_BEATS, MAX_VIDEO_MD_BYTES

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"

EXPECTED_5_CAPSULES = [
    "comic_story",
    "editorial_news",
    "finance_data",
    "persian_explainer",
    "product_showcase",
]


# ---------------------------------------------------------------------------
# 1. Genre Capsules Catalog, Validation & Path-Traversal Security
# ---------------------------------------------------------------------------


def test_all_five_curated_genre_capsules_validate_against_real_configs() -> None:
    summaries = list_genre_capsules(CONFIG_DIR)
    ids = [item["id"] for item in summaries]
    assert ids == EXPECTED_5_CAPSULES
    assert len(summaries) == 5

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
    assert spec.beats[0].scene_type == "split_compare"  # capsule default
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
