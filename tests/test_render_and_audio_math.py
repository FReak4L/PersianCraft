"""Tests for FFmpeg render/audio mastering, ElevenLabs payloads, alignment, and WCAG math."""

from __future__ import annotations

from pathlib import Path

import pytest

from persiancraft.core.domain import (
    AudioConfigSpec,
    BeatSpec,
    CompositionGraphV1,
    OverlayLayerSpec,
    OverlayLayerType,
    ProjectMeta,
    ProjectSpecV1,
    RectPx,
    TimeWindowMs,
)
from persiancraft.providers.audio.master import FfmpegTwoPassAudioMaster
from persiancraft.providers.qa.adapters import check_thumbnail_contrast, wcag_contrast_ratio
from persiancraft.providers.render.cdp_ffmpeg import Chrome158CdpFfmpegBackend
from persiancraft.providers.voice.elevenlabs_rest import ElevenLabsRestVoiceProvider


def _make_graph(*, fps: int = 60) -> CompositionGraphV1:
    return CompositionGraphV1(
        project_id="render-test",
        width=1080,
        height=1920,
        fps=fps,
        total_duration_ms=15000,
        safe_zone_profile="universal",
        safe_area=RectPx(x=60, y=250, width=840, height=1120),
    )


def test_ffmpeg_render_args_60fps_and_30fps_and_no_editlist_zero() -> None:
    backend = Chrome158CdpFfmpegBackend()
    audio = Path("master.wav")
    output = Path("out.mp4")

    # 60fps on 6gb_studio
    args_60 = backend.build_ffmpeg_args(_make_graph(fps=60), audio, output, profile="6gb_studio")
    assert "-use_editlist" not in args_60
    assert "-use_editlist 0" not in " ".join(args_60)
    assert "-ar" in args_60
    assert args_60[args_60.index("-ar") + 1] == "48000"
    assert "-af" in args_60
    assert args_60[args_60.index("-af") + 1] == "aresample=async=1:first_pts=0"
    assert "-c:v" in args_60 and args_60[args_60.index("-c:v") + 1] == "libx264"
    assert "-pix_fmt" in args_60 and args_60[args_60.index("-pix_fmt") + 1] == "yuv420p"
    assert "-colorspace" in args_60 and args_60[args_60.index("-colorspace") + 1] == "bt709"
    assert "-maxrate" in args_60 and args_60[args_60.index("-maxrate") + 1] == "8M"
    assert "-bufsize" in args_60 and args_60[args_60.index("-bufsize") + 1] == "8M"
    assert "-c:a" in args_60 and args_60[args_60.index("-c:a") + 1] == "aac"
    assert "-b:a" in args_60 and args_60[args_60.index("-b:a") + 1] == "192k"
    assert "-movflags" in args_60 and args_60[args_60.index("-movflags") + 1] == "+faststart"

    x264_60 = args_60[args_60.index("-x264-params") + 1]
    assert x264_60 == (
        "threads=3:lookahead_threads=1:rc-lookahead=30:"
        "keyint=30:min-keyint=30:scenecut=0:ref=3:bframes=2:open-gop=0"
    )

    # 30fps on 4gb_safe
    args_30 = backend.build_ffmpeg_args(_make_graph(fps=30), audio, output, profile="4gb_safe")
    assert "-use_editlist" not in args_30
    x264_30 = args_30[args_30.index("-x264-params") + 1]
    assert "threads=2:" in x264_30
    assert "rc-lookahead=20:" in x264_30
    assert "keyint=15:min-keyint=15:" in x264_30
    assert "open-gop=0" in x264_30


def test_chrome_sandbox_flags_and_hook_ab_splice_args() -> None:
    backend = Chrome158CdpFfmpegBackend()
    flags = backend.build_chrome_sandbox_flags(render_port=9123)
    assert "--enable-begin-frame-control" in flags
    assert "--disable-dev-shm-usage" in flags
    assert "--renderer-process-limit=1" in flags
    assert "--proxy-server=http://127.0.0.1:0" in flags
    assert "--proxy-bypass-list=127.0.0.1:9123" in flags

    splice = backend.build_hook_ab_splice_args(
        Path("hook_b.mp4"), Path("body.mp4"), Path("variant_b.mp4")
    )
    assert "-f" in splice and splice[splice.index("-f") + 1] == "concat"
    assert "-c" in splice and splice[splice.index("-c") + 1] == "copy"
    assert "-movflags" in splice and splice[splice.index("-movflags") + 1] == "+faststart"
    assert "-use_editlist" not in splice


def test_audio_master_filtergraph_with_bgm_and_ad_ducking() -> None:
    master = FfmpegTwoPassAudioMaster()
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="aud-1", title="Audio Test", lang="fa"),
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                display_text="سلام",
                tts_text="سلام",
            )
        ],
        audio_config=AudioConfigSpec(bgm_id="lofi_beat", target_lufs=-14.0),
        custom_overlays=[
            OverlayLayerSpec(
                id="ad-1",
                layer_type=OverlayLayerType.SPONSOR_BANNER,
                time_window=TimeWindowMs(start_ms=4000, end_ms=9000),
                audio_duck_db=-6.0,
                is_paid_promotion=True,
            )
        ],
    )
    filters = master.build_master_filtergraph(spec)
    joined = ",".join(filters)
    assert "highpass=f=80" in filters
    assert any(f.startswith("equalizer=") for f in filters)
    assert any(f.startswith("acompressor=") for f in filters)
    assert any(f.startswith("sidechaincompress=") for f in filters)
    assert "between(t,4.000,9.000)" in joined
    assert "loudnorm=I=-14:TP=-1.0:LRA=7" in filters
    assert "aresample=48000" in filters

    ff_args = master.build_master_ffmpeg_args(Path("v.wav"), Path("m.m4a"), spec)
    assert "-ar" in ff_args and ff_args[ff_args.index("-ar") + 1] == "48000"


def test_elevenlabs_format_selection_and_model_payload_rules() -> None:
    provider = ElevenLabsRestVoiceProvider()

    # Format selection: mono pcm_24000 vs stereo/reverb opus_48000_128
    assert provider.select_output_format(False, 0.0, None) == "pcm_24000"
    assert provider.select_output_format(True, 0.0, None) == "pcm_24000"
    assert provider.select_output_format(False, 0.35, None) == "opus_48000_128"
    assert provider.select_output_format(False, -0.5, None) == "opus_48000_128"
    assert provider.select_output_format(False, 0.0, "studio_room") == "opus_48000_128"

    # eleven_v4 / eleven_v4_turbo: NO speed/style sliders, stitching allowed
    cfg_v4 = AudioConfigSpec(model_id="eleven_v4_turbo", stability=0.45, similarity_boost=0.8)
    payload_v4 = provider.build_tts_payload(
        "سلام دنیا",
        cfg_v4,
        previous_request_ids=["req-1", "req-2"],
        pronunciation_dictionary_locators=[
            {"pronunciation_dictionary_id": "d1", "version_id": "1"}
        ],
    )
    assert "speed" not in payload_v4["voice_settings"]
    assert "style" not in payload_v4["voice_settings"]
    assert payload_v4["previous_request_ids"] == ["req-1", "req-2"]
    assert len(payload_v4["pronunciation_dictionary_locators"]) == 1

    # eleven_v3: discrete 0.0/0.5/1.0 stability clamping, NEVER attaches previous_request_ids
    for raw_stab, expected_stab in [(0.1, 0.0), (0.45, 0.5), (0.9, 1.0)]:
        cfg_v3 = AudioConfigSpec(model_id="eleven_v3", stability=raw_stab)
        payload_v3 = provider.build_tts_payload(
            "تست", cfg_v3, previous_request_ids=["req-should-drop"]
        )
        assert payload_v3["voice_settings"]["stability"] == expected_stab
        assert "previous_request_ids" not in payload_v3

    # Dialogue & SFX v3 payloads
    dialogue = provider.build_dialogue_payload([{"text": "سلام", "voice_id": "v1"}])
    assert dialogue["model_id"] == "eleven_v4"
    assert dialogue["language_code"] == "fa"

    sfx = provider.build_sfx_payload("subtle whoosh transition", duration_seconds=1.2)
    assert sfx["model_id"] == "eleven_text_to_sound_v3"
    assert sfx["duration_seconds"] == pytest.approx(1.2)


def test_alignment_bracket_stripping_and_sanity_check() -> None:
    provider = ElevenLabsRestVoiceProvider()
    raw_text = "سلام [excited] دنیا"
    chars = list(raw_text)
    starts = [i * 0.1 for i in range(len(chars))]
    ends = [(i + 1) * 0.1 for i in range(len(chars))]

    words = provider.parse_character_alignment_to_words(
        {
            "characters": chars,
            "character_start_times_seconds": starts,
            "character_end_times_seconds": ends,
        },
        strip_brackets=True,
    )
    assert [w["word"] for w in words] == ["سلام", "دنیا"]
    assert words[0]["start_ms"] == 0
    assert words[0]["end_ms"] == 400
    assert words[1]["start_ms"] == 1500
    assert words[1]["end_ms"] == 1900

    # Valid within 8% tolerance (1900 vs 2000 = 5% drift)
    assert provider.sanity_check_alignment(words, audio_duration_ms=2000, tolerance=0.08) is True

    # Fails when duration drifts beyond tolerance (1900 vs 2500 = 24% drift)
    assert provider.sanity_check_alignment(words, audio_duration_ms=2500, tolerance=0.08) is False

    # Fails on non-monotonic / overlapping words
    bad_order = [
        {"word": "اول", "start_ms": 500, "end_ms": 900},
        {"word": "دوم", "start_ms": 400, "end_ms": 1000},
    ]
    assert provider.sanity_check_alignment(bad_order, audio_duration_ms=1000) is False


def test_wcag_contrast_ratio_math() -> None:
    assert wcag_contrast_ratio((255, 255, 255), (0, 0, 0)) == pytest.approx(21.0, rel=1e-6)
    assert wcag_contrast_ratio((0, 0, 0), (255, 255, 255)) == pytest.approx(21.0, rel=1e-6)
    assert wcag_contrast_ratio((128, 128, 128), (128, 128, 128)) == pytest.approx(1.0, rel=1e-6)

    # Blueprint background #0B1F3A (11, 31, 58) with chalk #F8FAFC (248, 250, 252) -> high AAA
    blueprint_check = check_thumbnail_contrast((248, 250, 252), (11, 31, 58))
    assert blueprint_check["passes_aa_normal"] is True
    assert blueprint_check["passes_aaa_normal"] is True
    assert blueprint_check["grade"] == "AAA"
    assert blueprint_check["contrast_ratio"] > 15.0

    # Low contrast grey on white -> FAIL
    low_check = check_thumbnail_contrast((180, 180, 180), (255, 255, 255))
    assert low_check["passes_aa_normal"] is False
    assert low_check["passes_aa_large"] is False
    assert low_check["grade"] == "FAIL"
