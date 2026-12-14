"""Offline zero-spend tests for v7.2 Phase 2: Persian NLP, Captions, Local TTS/SFX & QA."""

from __future__ import annotations

import json
import struct
import subprocess
import wave
from pathlib import Path
from typing import Any

import pytest

from persiancraft.core.container import build_container
from persiancraft.core.domain import (
    AudioBlockSpec,
    AudioConfigSpec,
    BeatSpec,
    CharacterSheetSpec,
    CompositionGraphV1,
    ProjectMeta,
    ProjectSpecV1,
    RectPx,
    WordTimelineV1,
)
from persiancraft.core.persian import ZWNJ, normalize_persian
from persiancraft.core.plugins import PluginRegistry
from persiancraft.core.security import SecurityViolationError
from persiancraft.core.settings import Settings
from persiancraft.core.themes import load_theme_pack
from persiancraft.mcp_server import TOOL_NAMES, PersianCraftMcpToolset
from persiancraft.pipeline import media_qa
from persiancraft.pipeline.media_qa import (
    MediaExpectations,
    evaluate_caption_hud_layout,
    run_media_qa,
)
from persiancraft.pipeline.runner import ModularPipelineRunner
from persiancraft.providers.audio import master as master_mod
from persiancraft.providers.audio.sfx_vault import SfxVault, sanitize_fts5_query
from persiancraft.providers.builtin import register_builtin_plugins
from persiancraft.providers.media.adapters import VectorMotionProvider
from persiancraft.providers.persian_nlp.adapters import (
    PersianG2pTinyAdapter,
    ShekarNormalizerAdapter,
)
from persiancraft.providers.render.ass_captions import build_ass_subtitles
from persiancraft.providers.render.cdp_ffmpeg import (
    STATIC_IMAGE_INPUT_ARGS,
    VideoPlateRenderError,
    build_static_icon_overlay_filter,
)
from persiancraft.providers.video_gen.cas import (
    compute_character_reference_digests,
    compute_video_cas_key,
)
from persiancraft.providers.video_gen.plate_bridge import _build_shot_request
from persiancraft.providers.voice.local_fallbacks import PiperFarsiProvider

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        data_dir=tmp_path / "data",
        config_dir=CONFIG_DIR,
        assets_dir=tmp_path / "assets",
        outputs_dir=tmp_path / "outputs",
        backups_dir=tmp_path / "backups",
        runtime_profile="4gb_safe",
    )


def _make_9x16_graph() -> CompositionGraphV1:
    return CompositionGraphV1(
        project_id="p2_test",
        aspect_ratio="9:16",
        width=1080,
        height=1920,
        fps=60,
        total_duration_ms=4000,
        safe_zone_profile="triple_safe",
        safe_area=RectPx(x=50, y=380, width=840, height=1040),
    )


def _write_test_wav(path: Path, *, sample_rate: int = 24000, duration_s: float = 0.25) -> Path:
    n_samples = max(1, int(sample_rate * duration_s))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{n_samples}h", *([500] * n_samples)))
    return path


class _FakeOrtSessionOptions:
    def __init__(self) -> None:
        self.enable_cpu_mem_arena = True
        self.enable_mem_pattern = True
        self.intra_op_num_threads = 4
        self.inter_op_num_threads = 4


class _FakeOrtInput:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeEzafeSession:
    def __init__(self, scores: list[list[float]]) -> None:
        self._scores = scores
        self.calls: list[dict[str, Any]] = []

    def get_inputs(self) -> list[_FakeOrtInput]:
        return [_FakeOrtInput("input_ids"), _FakeOrtInput("attention_mask")]

    def run(self, _out: Any, feed: dict[str, Any]) -> list[Any]:
        self.calls.append(feed)
        return [[self._scores]]


class _FakePiperSession:
    def __init__(self, sample_count: int = 22050) -> None:
        self._sample_count = sample_count
        self.calls: list[dict[str, Any]] = []

    def run(self, _out: Any, feed: dict[str, Any]) -> list[Any]:
        self.calls.append(feed)
        return [[[0.15] * self._sample_count]]


# ---------------------------------------------------------------------------
# 1. Persian NLP Accuracy: 4 look-alikes, closed-class ZWNJ, opt-in ONNX Ezafe
# ---------------------------------------------------------------------------


def test_four_missing_kurdish_urdu_lookalike_folds() -> None:
    sample = "خان\u06d5 \u06c2وا \u06c3نر بار\u06d3"
    folded = normalize_persian(sample)
    assert "\u06d5" not in folded
    assert "\u06c2" not in folded
    assert "\u06c3" not in folded
    assert "\u06d3" not in folded
    assert "خانه" in folded
    assert "ه\u0654وا" in folded
    assert "هنر" in folded
    assert "باری" in folded

    adapter = ShekarNormalizerAdapter(use_shekar=False)
    assert adapter.normalize("خان\u06d5 بار\u06d3") == "خانه باری"


def test_closed_class_zwnj_insertion_and_guards() -> None:
    adapter = ShekarNormalizerAdapter(use_shekar=False)

    assert adapter.normalize("می روم و نمی خواهم") == f"می{ZWNJ}روم و نمی{ZWNJ}خواهم"
    assert adapter.normalize("کتاب ها و کتاب های") == f"کتاب{ZWNJ}ها و کتاب{ZWNJ}های"
    assert adapter.normalize("بزرگ تر و بزرگ ترین") == f"بزرگ{ZWNJ}تر و بزرگ{ZWNJ}ترین"

    # Guard 1: _MI_NOUNS prevents mangling poetic/noun 'می ناب' / 'می خوار'
    assert adapter.normalize("می ناب و می خوار") == "می ناب و می خوار"

    # Guard 2: NON_JOINING stems never gain spurious ZWNJ after non-joining final letter
    assert adapter.normalize("کار ها زیبا تر") == "کار ها زیبا تر"

    # Guard 3: _PROTECTED_COLLOQUIAL_TOKENS stay intact while stashed
    colloquial = "برمی\u200cگردم خونه\u200cمون و می رم"
    norm = adapter.normalize(colloquial)
    assert "برمی\u200cگردم" in norm
    assert "خونه\u200cمون" in norm
    assert f"می{ZWNJ}رم" in norm


def test_ezafe_onnx_opt_in_lazy_and_fallback(tmp_path: Path) -> None:
    # Default adapter never loads an Ezafe ONNX session (0 RAM overhead)
    default_g2p = PersianG2pTinyAdapter(use_onnx=False)
    assert default_g2p._ezafe_session is None
    rules_only = default_g2p.predict_ezafe_candidates("کتاب جدید")
    assert rules_only and rules_only[0]["backend"] == "pure_python"

    # Opt-in ONNX Ezafe session loads lazily with arena disabled and 1-thread cap
    model_file = tmp_path / "ezafe_model.onnx"
    model_file.write_bytes(b"fake-onnx")
    fake_session = _FakeEzafeSession([[-2.0, 3.0], [2.5, -2.5]])
    captured_opts: list[_FakeOrtSessionOptions] = []

    class _FakeOrtModule:
        SessionOptions = _FakeOrtSessionOptions

        @staticmethod
        def InferenceSession(
            path: str, *, sess_options: Any, providers: list[str]
        ) -> _FakeEzafeSession:
            assert Path(path) == model_file
            assert providers == ["CPUExecutionProvider"]
            captured_opts.append(sess_options)
            return fake_session

    opt_in = PersianG2pTinyAdapter(
        ezafe_onnx_path=model_file,
        use_onnx=True,
        ort_module=_FakeOrtModule,
    )
    # Lazy: session not loaded until predict_ezafe_candidates is called
    assert opt_in._ezafe_session is None
    onnx_preds = opt_in.predict_ezafe_candidates("سیاره سرخ")
    assert opt_in._ezafe_session is fake_session
    assert len(captured_opts) == 1
    assert captured_opts[0].enable_cpu_mem_arena is False
    assert captured_opts[0].enable_mem_pattern is False
    assert captured_opts[0].intra_op_num_threads == 1
    assert captured_opts[0].inter_op_num_threads == 1
    assert len(onnx_preds) == 1
    assert onnx_preds[0]["backend"] == "onnx_ezafe"
    assert onnx_preds[0]["token"] == "سیاره"
    assert onnx_preds[0]["suggested_form"] == "سیاره\u0654"

    # Missing model path falls back cleanly to deterministic pure_python rules
    missing_g2p = PersianG2pTinyAdapter(
        ezafe_onnx_path=tmp_path / "missing.onnx",
        use_onnx=True,
        ort_module=_FakeOrtModule,
    )
    fallback_preds = missing_g2p.predict_ezafe_candidates("کتاب جدید")
    assert fallback_preds and fallback_preds[0]["backend"] == "pure_python"


# ---------------------------------------------------------------------------
# 2. Persian Captions, Typography & Zero-Chrome Vector Icons
# ---------------------------------------------------------------------------


def test_ass_rtl_never_emits_midline_override_tags_even_with_highlight_active_word() -> None:
    graph = _make_9x16_graph()
    tl = WordTimelineV1(
        source_aligner="test",
        total_duration_ms=1200,
        words=[
            {"word": "سرعت", "display_word": "سرعت", "start_ms": 0, "end_ms": 400, "beat_id": "b1"},
            {"word": "نور", "display_word": "نور", "start_ms": 400, "end_ms": 800, "beat_id": "b1"},
            {
                "word": "زیاد",
                "display_word": "زیاد",
                "start_ms": 800,
                "end_ms": 1200,
                "beat_id": "b1",
            },
        ],
    )
    ass_text = build_ass_subtitles(tl, graph, highlight_active_word=True)
    default_dialogues = [line for line in ass_text.splitlines() if line.startswith("Dialogue: 1,")]
    assert len(default_dialogues) == 1
    payload = default_dialogues[0].rsplit(",,", 1)[1]
    assert payload.startswith("\u202b")
    assert payload.endswith("\u202c")
    assert "{" not in payload and "}" not in payload
    assert "\\c" not in payload


def test_ass_script_aware_callout_rtl_and_configurable_backplate() -> None:
    graph = _make_9x16_graph()
    terminal_pack = load_theme_pack("terminal_obsidian", CONFIG_DIR)
    tl = WordTimelineV1(
        source_aligner="test",
        total_duration_ms=2000,
        words=[
            {
                "word": "آزمایش",
                "display_word": "آزمایش",
                "start_ms": 0,
                "end_ms": 1000,
                "beat_id": "b1",
            },
            {
                "word": "سیستم",
                "display_word": "سیستم",
                "start_ms": 1000,
                "end_ms": 2000,
                "beat_id": "b2",
            },
        ],
    )
    beats = [
        {
            "id": "b1",
            "start_ms": 0,
            "end_ms": 1000,
            "scene_props": {"callout_title": "موتور جت"},
        },
        {
            "id": "b2",
            "start_ms": 1000,
            "end_ms": 2000,
            "scene_props": {"callout_title": "CPU Telemetry"},
        },
    ]
    ass_text = build_ass_subtitles(tl, graph, theme_pack=terminal_pack, beats=beats)
    assert "Style: Callout,JetBrains Mono," in ass_text
    assert "Style: CalloutRTL,Vazirmatn," in ass_text
    assert ",CalloutRTL,,0,0,0,,\u202bموتور جت\u202c" in ass_text
    assert ",Callout,,0,0,0,,\u202a\u200eCPU Telemetry\u200e\u202c" in ass_text

    # Theme-configurable BackPlate & font_headline_rtl preserved through theme normalizer
    assert terminal_pack["captions"].get("font_headline_rtl") == "Vazirmatn"
    from persiancraft.core.themes import validate_theme_pack

    norm_no_bp = validate_theme_pack(
        {
            "id": "custom_no_bp",
            "name": "Custom No BP",
            "palette": {
                "background": "#0A0A0F",
                "surface": "#12121A",
                "primary": "#00D4FF",
                "accent": "#FFCC00",
                "text_primary": "#FFFFFF",
                "text_muted": "#A0A8B8",
                "active_word": "#FFCC00",
                "active_ink": "#0A0A0F",
            },
            "captions": {
                "font_caption": "Vazirmatn",
                "font_headline_rtl": "Lalezar",
                "backplate_enabled": False,
                "backplate_color": "&H99112233",
                "backplate_border": 18,
            },
        }
    )
    assert norm_no_bp["captions"]["font_headline_rtl"] == "Lalezar"
    assert norm_no_bp["captions"]["backplate_enabled"] is False
    assert norm_no_bp["captions"]["backplate_color"] == "&H99112233"
    assert norm_no_bp["captions"]["backplate_border"] == 18

    no_bp_pack = {
        "captions": {"font_caption": "Vazirmatn", "backplate_enabled": False},
    }
    ass_no_bp = build_ass_subtitles(tl, graph, theme_pack=no_bp_pack)
    assert "Style: BackPlate," not in ass_no_bp
    assert not any(line.startswith("Dialogue: 0,") for line in ass_no_bp.splitlines())

    custom_bp_pack = {
        "captions": {
            "font_caption": "Vazirmatn",
            "backplate_enabled": True,
            "backplate_color": "&H99112233",
            "backplate_border": 18,
        },
    }
    ass_custom_bp = build_ass_subtitles(tl, graph, theme_pack=custom_bp_pack)
    bp_style = next(
        line for line in ass_custom_bp.splitlines() if line.startswith("Style: BackPlate,")
    )
    assert "&H99112233,&H99112233" in bp_style
    assert ",3,18,0,2," in bp_style


def test_local_iconify_svg_rasterizer_and_zero_chrome_overlay_filter(tmp_path: Path) -> None:
    provider = VectorMotionProvider()
    assert provider.manifest.ram_budget_mb <= 50

    icons_dir = tmp_path / "iconify"
    icons_dir.mkdir()
    (icons_dir / "mdi.json").write_text(
        json.dumps(
            {
                "prefix": "mdi",
                "width": 24,
                "height": 24,
                "icons": {
                    "rocket-launch": {
                        "body": '<path fill="currentColor" d="M2 2 L22 12 L2 22 Z"/>',
                    },
                    "evil-xss": {
                        "body": "<script>alert(1)</script><path d='M0 0'/>",
                    },
                },
                "aliases": {
                    "rocket-alias": {
                        "parent": "rocket-launch",
                        "hFlip": True,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    svg_bytes = provider.resolve_iconify_svg(
        "mdi:rocket-launch",
        collections_dir=icons_dir,
        size_px=96,
        color="#FFCC00",
    )
    assert b"#FFCC00" in svg_bytes
    assert b'viewBox="0 0 24 24"' in svg_bytes
    alias_svg = provider.resolve_iconify_svg("mdi:rocket-alias", collections_dir=icons_dir)
    assert b"scale(-1 1)" in alias_svg

    # Path traversal / invalid IDs and unsafe SVG payloads are rejected fail-closed
    with pytest.raises(SecurityViolationError):
        provider.resolve_iconify_svg("../etc:passwd", collections_dir=icons_dir)
    with pytest.raises(SecurityViolationError):
        provider.resolve_iconify_svg("mdi:evil-xss", collections_dir=icons_dir)
    with pytest.raises(SecurityViolationError):
        provider.rasterize_svg_to_png(
            b"<svg><script>alert(1)</script></svg>",
            tmp_path / "bad.png",
            resvg_bin="/usr/bin/resvg",
        )

    # Mocked resvg CLI verifies argv structure, PNG header check, and atomic write
    recorded_cmds: list[list[str]] = []

    def _fake_resvg(
        cmd: list[str], *, check: bool, capture_output: bool, timeout: int
    ) -> subprocess.CompletedProcess[bytes]:
        assert check is False and capture_output is True and timeout == 15
        recorded_cmds.append(list(cmd))
        Path(cmd[-1]).write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
        return subprocess.CompletedProcess(cmd, 0, stdout=b"", stderr=b"")

    out_png = provider.rasterize_svg_to_png(
        svg_bytes,
        tmp_path / "out" / "rocket.png",
        width=96,
        height=96,
        resvg_bin="/usr/bin/resvg",
        runner=_fake_resvg,
    )
    assert out_png.is_file()
    assert out_png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert recorded_cmds[0][:5] == ["/usr/bin/resvg", "--width", "96", "--height", "96"]

    # Zero-Chrome FFmpeg overlay filter chain
    in_args, fchain, out_label = build_static_icon_overlay_filter(
        [{"png_path": str(out_png), "x": 80, "y": 420, "start_s": 0.5, "end_s": 2.25}],
        base_label="vbase",
        first_input_index=2,
    )
    assert in_args == [*STATIC_IMAGE_INPUT_ARGS, "-i", str(out_png)]
    assert fchain == "[vbase][2:v]overlay=x=80:y=420:enable='between(t,0.500,2.250)'[icv0]"
    assert out_label == "icv0"

    with pytest.raises(VideoPlateRenderError):
        build_static_icon_overlay_filter(
            [{"png_path": str(tmp_path / "icon.svg"), "x": 0, "y": 0, "start_s": 0.0, "end_s": 1.0}]
        )


# ---------------------------------------------------------------------------
# 3. PiperFarsiProvider, Offline SQLite FTS5 SFX, rework_beat, CharacterSheetSpec
# ---------------------------------------------------------------------------


def test_piper_farsi_provider_opt_in_evictable_and_onnx_synthesis(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    registry = register_builtin_plugins(PluginRegistry(), settings)
    piper = registry.get("piper_farsi")
    assert isinstance(piper, PiperFarsiProvider)
    assert piper.manifest.enabled is False
    assert piper.manifest.ram_budget_mb <= 250
    assert piper.estimate_credits("سلام دنیا", "piper_farsi") == 0

    block = AudioBlockSpec(
        block_index=0,
        is_hook_block=True,
        beat_ids=["b1"],
        combined_tts_text="سلام دنیای مهندسی",
        voice_id="fa_IR-amir-medium",
        model_id="piper_farsi",
    )

    # Fail-closed without model in live mode; timing-only preview works in dry_run mode
    with pytest.raises(RuntimeError, match="unavailable"):
        piper.synthesize(block, dry_run=False)
    dry_res = piper.synthesize(block, dry_run=True)
    assert dry_res["audio_bytes"] is None
    assert dry_res["credits_spent"] == 0
    assert dry_res["mode"] == "offline_fallback"
    assert len(dry_res["word_timeline"].words) == 3

    # Mocked ONNX model + upstream Piper espeak config JSON
    onnx_file = tmp_path / "fa_IR-amir-medium.onnx"
    onnx_file.write_bytes(b"fake-piper-onnx")
    Path(f"{onnx_file}.json").write_text(
        json.dumps(
            {
                "phoneme_type": "espeak",
                "espeak": {"voice": "fa"},
                "audio": {"sample_rate": 22050},
                "inference": {"noise_scale": 0.667, "length_scale": 1.0, "noise_w": 0.8},
                "phoneme_id_map": {
                    "^": [1],
                    "$": [2],
                    "_": [0],
                    " ": [3],
                    "s": [10],
                    "a": [11],
                    "l": [12],
                    "m": [13],
                },
            }
        ),
        encoding="utf-8",
    )
    fake_session = _FakePiperSession(sample_count=22050)
    captured_opts: list[_FakeOrtSessionOptions] = []

    class _FakeOrtModule:
        SessionOptions = _FakeOrtSessionOptions

        @staticmethod
        def InferenceSession(
            path: str, *, sess_options: Any, providers: list[str]
        ) -> _FakePiperSession:
            assert Path(path) == onnx_file
            assert providers == ["CPUExecutionProvider"]
            captured_opts.append(sess_options)
            return fake_session

    container = build_container(settings)
    try:
        reg_piper = container.registry.get("piper_farsi")
        assert isinstance(reg_piper, PiperFarsiProvider)
        assert ModularPipelineRunner._is_zero_credit_local_voice(reg_piper) is True
        res = reg_piper.synthesize(
            block,
            model_path=onnx_file,
            ort_module=_FakeOrtModule,
            phonemizer=lambda _txt, _voice: "salam",
        )
        assert res["mode"] == "onnx"
        assert res["credits_spent"] == 0
        assert res["sample_rate_hz"] == 22050
        assert res["audio_bytes"][:4] == b"RIFF"
        assert res["rtf_within_budget"] is True
        assert reg_piper.is_loaded is True
        assert captured_opts[0].enable_cpu_mem_arena is False
        assert captured_opts[0].intra_op_num_threads == 1

        # Atomic config validation: bad replacement config leaves active 22050 Hz state intact
        bad_onnx = tmp_path / "bad_model.onnx"
        bad_onnx.write_bytes(b"fake-bad")
        Path(f"{bad_onnx}.json").write_text(
            json.dumps(
                {
                    "audio": {"sample_rate": 16000},
                    "inference": {"noise_scale": "not-a-float"},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            reg_piper.load(bad_onnx, ort_module=_FakeOrtModule)
        assert reg_piper._sample_rate_hz == 22050
        assert reg_piper._model_path == onnx_file

        # ResourceGovernor warm-cache eviction frees piper_farsi cleanly
        evicted = container.governor.evict_warm_caches()
        assert "piper_farsi" in evicted
        assert reg_piper.is_loaded is False
        assert reg_piper.session is None
    finally:
        container.close_sync()


def test_sfx_vault_fts5_exact_wins_sanitized_no_repetition_and_missing_noop(
    tmp_path: Path,
) -> None:
    vault = SfxVault(tmp_path / "vault")
    sfx_dir = vault.root / "sfx"
    sfx_dir.mkdir(parents=True)
    exact_wav = _write_test_wav(sfx_dir / "whoosh_exact.wav")
    whoosh_a = _write_test_wav(sfx_dir / "whoosh_fast.wav")
    whoosh_b = _write_test_wav(sfx_dir / "whoosh_deep.wav")

    # Clean no-op when sfx_index.sqlite is absent
    assert vault.search_fts5("whoosh cinematic") == []
    assert vault.resolve_or_match("whoosh cinematic") is None
    assert vault.resolve_or_match("whoosh_exact") == exact_wav

    # Build offline FTS5 index
    idx_path = vault.build_fts5_index(
        [
            {
                "asset_id": "whoosh_fast",
                "kind": "sfx",
                "tags": ["whoosh", "transition", "fast", "air"],
                "description": "Fast crisp cinematic air whoosh transition",
                "license": "CC0-1.0",
            },
            {
                "asset_id": "whoosh_deep",
                "kind": "sfx",
                "tags": ["whoosh", "transition", "sub", "cinematic"],
                "description": "Deep sub bass whoosh transition",
                "license": "CC0-1.0",
            },
        ]
    )
    assert idx_path.is_file()

    # Exact filename match ALWAYS wins over FTS5
    assert vault.resolve_or_match("whoosh_exact") == exact_wav

    # FTS5 operator injection attempts are safely stripped: OR 1=1 cannot dump rows
    assert sanitize_fts5_query('whoosh OR 1=1 NOT "bad" NEAR/2 title:foo*') == (
        '"whoosh" "1" "bad" "2" "title" "foo"'
    )
    assert vault.search_fts5("nonexistent_xyz OR 1=1") == []
    safe_hits = vault.search_fts5('whoosh OR (transition*) NEAR "cinematic"')
    assert len(safe_hits) >= 1

    # Avoid per-Short repetition via exclude_ids
    first_match = vault.resolve_or_match("whoosh transition")
    assert first_match in {whoosh_a, whoosh_b}
    first_id = first_match.stem
    second_match = vault.resolve_or_match("whoosh transition", exclude_ids={first_id})
    assert second_match in {whoosh_a, whoosh_b}
    assert second_match != first_match

    # Unicode diacritics (e.g. café) and streaming past >20 dangling index rows
    cafe_wav = _write_test_wav(sfx_dir / "cafe_ambience.wav")
    many_entries = [
        {
            "asset_id": f"missing_asset_{i}",
            "kind": "sfx",
            "tags": ["café", "ambience"],
            "description": "Missing file entry",
        }
        for i in range(25)
    ]
    many_entries.append(
        {
            "asset_id": "cafe_ambience",
            "kind": "sfx",
            "tags": ["café", "ambience"],
            "description": "Warm café room tone",
        }
    )
    vault.build_fts5_index(many_entries)
    assert vault.resolve_or_match("café ambience") == cafe_wav


@pytest.mark.asyncio
async def test_rework_beat_mcp_tool_preserves_untouched_audio_cas_keys(tmp_path: Path) -> None:
    assert "rework_beat" in TOOL_NAMES
    container = build_container(_make_settings(tmp_path))
    try:
        toolset = PersianCraftMcpToolset(container)
        spec = ProjectSpecV1(
            project_meta=ProjectMeta(id="rework_proj", title="آزمایش بازنویسی"),
            audio_config=AudioConfigSpec(voice_id="v_test_01"),
            beats=[
                BeatSpec(
                    id="b1",
                    index=0,
                    is_hook=True,
                    display_text="قلاب اول ویدیو",
                    tts_text="قلاب اول ویدیو",
                ),
                BeatSpec(
                    id="b2",
                    index=1,
                    display_text="توضیح بخش اول",
                    tts_text="توضیح بخش اول",
                ),
                BeatSpec(
                    id="b3",
                    index=2,
                    display_text="توضیح بخش دوم",
                    tts_text="توضیح بخش دوم",
                ),
                BeatSpec(
                    id="b4",
                    index=3,
                    display_text="جمع‌بندی پایانی",
                    tts_text="جمع‌بندی پایانی",
                ),
            ],
            extensions={"hero_approved": True, "hero_approved_at": "2026-12-14T00:00:00Z"},
        )
        # Use raw minimal dict so untouched beats explicitly omit scene_type
        created = await toolset.project_create_or_update(
            spec_json=spec.model_dump(mode="json", exclude_unset=True)
        )
        assert created["ok"] is True

        # Surgically rework ONLY hook beat b1 -> body block CAS keys stay 100% preserved
        res = await toolset.rework_beat(
            "rework_proj",
            "b1",
            display_text="قلاب جدید و سریع",
            tts_text="قلاب جدید و سریع",
            scene_props={"callout_title": "نکته کلیدی"},
        )
        assert res["ok"] is True
        assert res["beat_id"] == "b1"
        assert res["hero_approved"] is False
        assert res["affected_block_indices"] == [0]
        assert len(res["invalidated_block_cache_keys"]) == 1
        assert len(res["preserved_block_cache_keys"]) >= 1
        assert res["updated_beat"]["display_text"] == "قلاب جدید و سریع"
        assert res["updated_beat"]["scene_props"]["callout_title"] == "نکته کلیدی"

        # Verify untouched beat preserves omitted fields (scene_type not materialized)
        raw_saved = json.loads(str(container.db.get_project("rework_proj")["spec_json"]))
        assert "scene_type" not in raw_saved["beats"][1]

        # Unknown beat returns 404 beat_not_found
        missing = await toolset.rework_beat("rework_proj", "no_such_beat", display_text="تست")
        assert missing["ok"] is False
        assert missing["error"]["code"] == "beat_not_found"
        assert missing["error"]["status_code"] == 404

        # Stale expected_updated_at returns 409 project_revision_conflict
        conflict = await toolset.rework_beat(
            "rework_proj",
            "b2",
            display_text="متن جدید",
            expected_updated_at="2000-01-01T00:00:00+00:00",
        )
        assert conflict["ok"] is False
        assert conflict["error"]["code"] == "project_revision_conflict"
        assert conflict["error"]["status_code"] == 409
    finally:
        container.close_sync()


def test_character_sheet_spec_at_mention_and_byte_hashed_cas_invalidation(tmp_path: Path) -> None:
    ref_dir = tmp_path / "refs"
    ref_dir.mkdir()
    ref_img = ref_dir / "ali_front.png"
    ref_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"version-one-pixels")

    sheet = CharacterSheetSpec(
        id="hero_ali",
        name="Ali",
        description="Iranian mechanical engineer in his 30s",
        reference_images=["refs/ali_front.png"],
        wardrobe="matte charcoal lab coat",
        style_tokens=["cinematic rim lighting", "35mm lens"],
        negative_prompt="blurry face",
    )
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="char_proj", title="شخصیت مشترک"),
        beats=[BeatSpec(id="b1", index=0, display_text="سلام", tts_text="سلام")],
        character_sheets={"hero_ali": sheet},
    )
    assert spec.character_sheets["hero_ali"].name == "Ali"

    shot1 = {
        "id": "shot_1",
        "duration_s": 5.0,
        "mode": "i2v",
        "prompt": "Medium close-up of @hero_ali inspecting a turbine blade",
    }
    shot2 = {
        "id": "shot_2",
        "duration_s": 5.0,
        "mode": "i2v",
        "prompt": "Wide shot of @hero_ali walking through the workshop",
    }
    req1 = _build_shot_request(
        shot1,
        width=1080,
        height=1920,
        fps=60,
        base_dir=tmp_path,
        character_sheets={"hero_ali": sheet},
    )
    req2 = _build_shot_request(
        shot2,
        width=1080,
        height=1920,
        fps=60,
        base_dir=tmp_path,
        character_sheets={"hero_ali": sheet},
    )
    assert "@hero_ali" not in req1.prompt
    assert "Ali (Iranian mechanical engineer" in req1.prompt
    assert "matte charcoal lab coat" in req2.prompt
    assert req1.negative_prompt == "blurry face"
    assert req1.conditioning[0].role == "reference_image"
    assert req1.conditioning[0].ref == str(ref_img.resolve())
    assert req2.conditioning[0].ref == str(ref_img.resolve())

    # Byte-hashed character reference in Video CAS key invalidates on 1-byte file mutation
    key_v1, _ = compute_video_cas_key(
        provider="fal",
        model_id="kling-2.1",
        req=req1,
        allow_local_conditioning_files=True,
    )
    digests_v1 = compute_character_reference_digests({"hero_ali": sheet}, base_dir=tmp_path)
    ref_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"version-TWO-pixels")
    key_v2, _ = compute_video_cas_key(
        provider="fal",
        model_id="kling-2.1",
        req=req1,
        allow_local_conditioning_files=True,
    )
    digests_v2 = compute_character_reference_digests({"hero_ali": sheet}, base_dir=tmp_path)
    assert key_v1 != key_v2
    assert digests_v1 != digests_v2

    # Trailing-hyphen ID boundary: @hero- must NOT falsely match sheet 'hero'
    hyphen_sheets = {
        "hero": CharacterSheetSpec(id="hero", name="BaseHero", description="base"),
        "hero-": CharacterSheetSpec(id="hero-", name="HyphenHero", description="hyphenated"),
    }
    req_hyphen = _build_shot_request(
        {"id": "s_hyph", "duration_s": 5.0, "prompt": "@hero- standing"},
        width=1080,
        height=1920,
        fps=60,
        base_dir=tmp_path,
        character_sheets=hyphen_sheets,
    )
    assert "HyphenHero" in req_hyphen.prompt
    assert "BaseHero" not in req_hyphen.prompt

    # Local character reference is inlined as data URI for paid_cloud dispatch without mutating ref
    from persiancraft.providers.video_gen.models import VideoProviderConfig
    from persiancraft.providers.video_gen.providers.fal import FalVideoProvider

    fal_cfg = VideoProviderConfig(
        id="fal",
        name="Fal",
        adapter_module="persiancraft.providers.video_gen.providers.fal",
        adapter_class="FalVideoProvider",
        billing_mode="paid_cloud",
        base_url="https://queue.fal.run",
        default_model="fal-ai/kling-video/v2.1/standard/image-to-video",
    )
    fal_adapter = FalVideoProvider(fal_cfg, _make_settings(tmp_path))
    prepared_req = fal_adapter._prepare_local_image_conditioning(req1)
    refs_for_payload = fal_adapter._extract_conditioning_refs(prepared_req)
    assert refs_for_payload["image"].startswith("data:image/png;base64,")
    assert prepared_req.conditioning[0].ref == str(ref_img.resolve())

    # Relative and absolute paths escaping base_dir are both rejected fail-closed
    for bad_ref in ("../../etc/passwd", "/etc/passwd"):
        bad_sheet = CharacterSheetSpec(
            id="evil",
            name="Evil",
            description="Bad path",
            reference_images=[bad_ref],
        )
        with pytest.raises(SecurityViolationError):
            _build_shot_request(
                {"id": "s_bad", "duration_s": 5.0, "prompt": "@evil standing"},
                width=1080,
                height=1920,
                fps=60,
                base_dir=tmp_path,
                character_sheets={"evil": bad_sheet},
            )


# ---------------------------------------------------------------------------
# 4. Pre-Alignment Smart Pacing & Media QA Gates
# ---------------------------------------------------------------------------


def test_pre_align_silence_tightening_syncs_timeline_and_master_py_stays_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Permanent deletion invariant: master.py must NEVER re-introduce build_smart_pacing_filter
    assert not hasattr(master_mod, "build_smart_pacing_filter")

    container = build_container(_make_settings(tmp_path))
    try:
        runner = ModularPipelineRunner(container)
        orig_wav = _write_test_wav(tmp_path / "cas" / "block_0.wav")
        artifacts = [
            {
                "block_index": 0,
                "beat_ids": ["b1"],
                "audio_path": str(orig_wav),
                "alignment": {"characters": ["س"], "character_start_times_seconds": [0.0]},
            }
        ]

        # Opt-in disabled by default: untouched, 0 subprocess calls
        spec_off = ProjectSpecV1(
            project_meta=ProjectMeta(id="pace_off", title="آزمایش"),
            beats=[BeatSpec(id="b1", index=0, display_text="سلام", tts_text="سلام")],
        )
        untouched = runner._tighten_block_audio_silence(spec_off, artifacts, tmp_path / "render")
        assert untouched is artifacts

        # Opt-in enabled: invokes FFmpeg silenceremove into render_dir and clears stale alignment
        captured_cmds: list[list[str]] = []

        def _fake_run(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
            captured_cmds.append(list(cmd))
            _write_test_wav(Path(cmd[-1]), duration_s=0.15)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        monkeypatch.setattr(subprocess, "run", _fake_run)
        spec_on = ProjectSpecV1(
            project_meta=ProjectMeta(id="pace_on", title="آزمایش"),
            beats=[BeatSpec(id="b1", index=0, display_text="سلام", tts_text="سلام")],
            extensions={"pre_align_smart_pacing": {"max_pause_s": 0.3, "threshold_db": -38.0}},
        )
        tightened = runner._tighten_block_audio_silence(
            spec_on,
            artifacts,
            tmp_path / "render",
            ffmpeg_bin="/usr/bin/ffmpeg",
        )
        assert len(captured_cmds) == 1
        cmd = captured_cmds[0]
        assert "-threads" in cmd and cmd[cmd.index("-threads") + 1] == "2"
        af_val = cmd[cmd.index("-af") + 1]
        assert af_val == "silenceremove=stop_periods=-1:stop_duration=0.3:stop_threshold=-38dB"
        assert Path(tightened[0]["audio_path"]).name == "block_0.tightened.wav"
        assert tightened[0]["alignment"] is None
        assert tightened[0]["pre_align_tightened"] is True
        # Original CAS file was not mutated in place
        assert orig_wav.is_file()

        # Without waveform aligner, existing provider alignment is preserved instead of discarded
        preserved = runner._tighten_block_audio_silence(
            spec_on,
            artifacts,
            tmp_path / "render",
            ffmpeg_bin="/usr/bin/ffmpeg",
            has_waveform_aligner=False,
        )
        assert preserved[0]["audio_path"] == str(orig_wav)
        assert preserved[0]["alignment"] is not None

        # TimeoutExpired is caught cleanly and retains original artifact
        def _timeout_run(cmd: list[str], **_kwargs: Any) -> Any:
            raise subprocess.TimeoutExpired(cmd=cmd, timeout=60)

        monkeypatch.setattr(subprocess, "run", _timeout_run)
        after_timeout = runner._tighten_block_audio_silence(
            spec_on,
            artifacts,
            tmp_path / "render",
            ffmpeg_bin="/usr/bin/ffmpeg",
            has_waveform_aligner=True,
        )
        assert after_timeout[0]["audio_path"] == str(orig_wav)
    finally:
        container.close_sync()


def test_media_qa_caption_eof_overrun_and_caption_hud_bbox_gates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dummy_mp4 = tmp_path / "render.mp4"
    dummy_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64)

    monkeypatch.setattr(
        media_qa,
        "probe_media",
        lambda *_a, **_kw: {
            "width": 1080,
            "height": 1920,
            "fps": 60.0,
            "vcodec": "h264",
            "pix_fmt": "yuv420p",
            "color_space": "bt709",
            "color_primaries": "bt709",
            "color_transfer": "bt709",
            "duration_s": 5.0,
            "video_duration_s": 5.0,
            "has_audio": False,
        },
    )
    monkeypatch.setattr(
        media_qa,
        "measure_video",
        lambda *_a, **_kw: {"black_longest_s": 0.0, "black_ratio": 0.0, "freeze_longest_s": 0.0},
    )

    safe_zone = {"x": 50, "y": 380, "width": 840, "height": 1040}
    cap_ok = [
        {"id": "c1", "x": 100, "y": 1150, "width": 700, "height": 180, "start_s": 0.0, "end_s": 4.9}
    ]
    hud_disjoint = [
        {"id": "h1", "x": 100, "y": 420, "width": 400, "height": 140, "start_s": 0.0, "end_s": 4.9}
    ]

    # Pass case: caption_end_s <= video_dur + 0.15, inside safe zone, disjoint from HUD
    pass_receipt = run_media_qa(
        dummy_mp4,
        MediaExpectations(
            width=1080,
            height=1920,
            fps=60.0,
            duration_s=5.0,
            target_lufs=None,
            require_audio=False,
            caption_end_s=5.10,
            caption_bboxes=cap_ok,
            hud_bboxes=hud_disjoint,
            safe_zone_rect=safe_zone,
        ),
        ffmpeg_bin="/usr/bin/ffmpeg",
        ffprobe_bin="/usr/bin/ffprobe",
    )
    assert pass_receipt["verdict"] == "PASS"
    passed_ids = {c["id"]: c["pass"] for c in pass_receipt["checks"]}
    assert passed_ids["caption_eof_overrun"] is True
    assert passed_ids["caption_hud_safe_zone"] is True
    assert passed_ids["caption_hud_bbox_overlap"] is True

    # Fail case: caption EOF overrun + safe-zone exit + overlapping HUD bbox
    cap_bad = [
        {
            "id": "c_out",
            "x": 10,
            "y": 1150,
            "width": 700,
            "height": 180,
            "start_s": 1.0,
            "end_s": 5.5,
        }
    ]
    hud_overlap = [
        {
            "id": "h_hit",
            "x": 200,
            "y": 1200,
            "width": 300,
            "height": 120,
            "start_s": 2.0,
            "end_s": 4.0,
        }
    ]
    fail_receipt = run_media_qa(
        dummy_mp4,
        MediaExpectations(
            width=1080,
            height=1920,
            fps=60.0,
            duration_s=5.0,
            target_lufs=None,
            require_audio=False,
            caption_end_s=5.40,
            caption_bboxes=cap_bad,
            hud_bboxes=hud_overlap,
            safe_zone_rect=safe_zone,
        ),
        ffmpeg_bin="/usr/bin/ffmpeg",
        ffprobe_bin="/usr/bin/ffprobe",
    )
    assert fail_receipt["verdict"] == "FAIL"
    assert "caption_eof_overrun" in fail_receipt["failed_ids"]
    assert "caption_hud_safe_zone" in fail_receipt["failed_ids"]
    assert "caption_hud_bbox_overlap" in fail_receipt["failed_ids"]

    # Non-overlapping time windows do NOT false-positive as BBox overlap
    layout = evaluate_caption_hud_layout(
        [
            {
                "id": "c_t1",
                "x": 100,
                "y": 500,
                "width": 300,
                "height": 100,
                "start_s": 0.0,
                "end_s": 2.0,
            }
        ],
        [
            {
                "id": "h_t2",
                "x": 100,
                "y": 500,
                "width": 300,
                "height": 100,
                "start_s": 2.0,
                "end_s": 4.0,
            }
        ],
        safe_zone_rect=safe_zone,
    )
    assert layout["safe_zone_ok"] is True
    assert layout["overlap_ok"] is True

    # NaN / inverted time windows fall back conservatively to overlapping (never bypassed)
    nan_layout = evaluate_caption_hud_layout(
        [
            {
                "id": "c_nan",
                "x": 100,
                "y": 500,
                "width": 300,
                "height": 100,
                "start_s": "nan",
                "end_s": 2.0,
            }
        ],
        [
            {
                "id": "h_ok",
                "x": 100,
                "y": 500,
                "width": 300,
                "height": 100,
                "start_s": 0.0,
                "end_s": 4.0,
            }
        ],
        safe_zone_rect=safe_zone,
    )
    assert nan_layout["overlap_ok"] is False
