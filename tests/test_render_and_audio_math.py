"""Tests for FFmpeg render/audio mastering, ElevenLabs payloads, alignment, and WCAG math."""

from __future__ import annotations

import base64
import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest

from persiancraft.core.domain import (
    AudioBlockSpec,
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
from persiancraft.core.ledger import ELEVENLABS_MODEL_RATES, estimate_tts_credits
from persiancraft.core.persian import ZWNJ
from persiancraft.core.settings import Settings
from persiancraft.providers.aligner.adapters import ElevenLabsNativeAligner, MmsOnnxQ8Aligner
from persiancraft.providers.audio.master import FfmpegTwoPassAudioMaster
from persiancraft.providers.media.adapters import (
    HeroArtMediaProvider,
    RealPhotoTaslProvider,
    UserUploadMediaProvider,
    VectorMotionProvider,
    _has_unsafe_path,
)
from persiancraft.providers.qa.adapters import check_thumbnail_contrast, wcag_contrast_ratio
from persiancraft.providers.render.cdp_ffmpeg import Chrome158CdpFfmpegBackend
from persiancraft.providers.render.ffmpeg_spec import build_chrome_sandbox_flags
from persiancraft.providers.voice.elevenlabs_rest import (
    ELEVENLABS_MODEL_RATES as VOICE_MODEL_RATES,
)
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
    assert "rawvideo" not in args_60
    assert "-f" in args_60 and args_60[args_60.index("-f") + 1] == "image2pipe"
    assert "-vcodec" in args_60 and args_60[args_60.index("-vcodec") + 1] == "mjpeg"
    assert "-vf" in args_60 and args_60[args_60.index("-vf") + 1] == (
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
        "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    )
    assert "-preset" in args_60 and args_60[args_60.index("-preset") + 1] == "faster"
    assert "-crf" in args_60 and args_60[args_60.index("-crf") + 1] == "20"
    assert "-color_range" in args_60 and args_60[args_60.index("-color_range") + 1] == "tv"
    assert "-ar" in args_60
    assert args_60[args_60.index("-ar") + 1] == "48000"
    assert "-ac" in args_60 and args_60[args_60.index("-ac") + 1] == "2"
    assert "-af" in args_60
    assert args_60[args_60.index("-af") + 1] == "aresample=async=1:first_pts=0,apad"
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

    # Opt-in PNG frame format and explicit cross-size Lanczos scaling
    args_png = backend.build_ffmpeg_args(
        _make_graph(fps=60),
        audio,
        output,
        profile="6gb_studio",
        frame_format="png",
        source_width=720,
        source_height=1280,
    )
    assert "-vcodec" in args_png and args_png[args_png.index("-vcodec") + 1] == "png"
    assert "-vf" in args_png and args_png[args_png.index("-vf") + 1] == (
        "scale=1080:1920:flags=lanczos:out_color_matrix=bt709:out_range=tv,format=yuv420p,"
        "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709"
    )

    # 30fps on 4gb_safe
    args_30 = backend.build_ffmpeg_args(_make_graph(fps=30), audio, output, profile="4gb_safe")
    assert "-use_editlist" not in args_30
    assert "-vcodec" in args_30 and args_30[args_30.index("-vcodec") + 1] == "mjpeg"
    assert "-preset" in args_30 and args_30[args_30.index("-preset") + 1] == "veryfast"
    assert "-crf" in args_30 and args_30[args_30.index("-crf") + 1] == "20"
    x264_30 = args_30[args_30.index("-x264-params") + 1]
    assert "threads=2:" in x264_30
    assert "rc-lookahead=20:" in x264_30
    assert "keyint=15:min-keyint=15:" in x264_30
    assert "open-gop=0" in x264_30


def test_chrome_sandbox_flags_and_hook_ab_splice_args() -> None:
    backend = Chrome158CdpFfmpegBackend()
    flags = build_chrome_sandbox_flags(render_port=9123)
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
    # Without BGM: linear -af WITHOUT sidechaincompress
    linear_filters = master.build_master_filtergraph(spec, has_bgm=False)
    linear_joined = ",".join(linear_filters)
    assert "highpass=f=80" in linear_filters
    assert any(f.startswith("equalizer=") for f in linear_filters)
    assert any(f.startswith("acompressor=") for f in linear_filters)
    assert not any("sidechaincompress" in f for f in linear_filters)
    assert "between(t,4.000,9.000)" in linear_joined
    assert "loudnorm=I=-14:TP=-1.5:LRA=7" in linear_filters
    assert "aresample=48000" in linear_filters

    ff_no_bgm = master.build_master_ffmpeg_args(Path("v.wav"), Path("m.m4a"), spec)
    assert "-af" in ff_no_bgm
    assert "-filter_complex" not in ff_no_bgm
    assert "sidechaincompress" not in " ".join(ff_no_bgm)
    assert "-ar" in ff_no_bgm and ff_no_bgm[ff_no_bgm.index("-ar") + 1] == "48000"
    assert "-ac" in ff_no_bgm and ff_no_bgm[ff_no_bgm.index("-ac") + 1] == "2"

    # With BGM: -filter_complex with explicit pads and -map [out]
    bgm_segments = master.build_master_filtergraph(spec, has_bgm=True)
    bgm_joined = ";".join(bgm_segments)
    assert "[0:a]" in bgm_joined
    assert "asplit=2[v_sc][v_mix]" in bgm_joined
    assert (
        "[1:a]aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[bgm_in];"
        "[bgm_in][v_sc]sidechaincompress="
    ) in bgm_joined
    assert "[v_mix][bgm]amix=inputs=2:duration=first" in bgm_joined
    assert "between(t,4.000,9.000)" in bgm_joined
    assert "loudnorm=I=-14:TP=-1.5:LRA=7" in bgm_joined
    assert "aresample=48000" in bgm_joined
    assert "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo[out]" in bgm_joined
    assert "sample_fmts=s32" not in bgm_joined
    # Duplicate BGM stem_norm after equalizer removed (only pre-sidechain [bgm_in] normalizes BGM)
    assert "equalizer=f=3000:t=q:w=1.0:g=-3.0,volume=-14dB[bgm]" in bgm_joined

    ff_with_bgm = master.build_master_ffmpeg_args(
        Path("v.wav"), Path("m.m4a"), spec, bgm_path=Path("bgm.wav")
    )
    assert "-filter_complex" in ff_with_bgm
    assert "-af" not in ff_with_bgm
    assert "-map" in ff_with_bgm and ff_with_bgm[ff_with_bgm.index("-map") + 1] == "[out]"


def test_audio_master_live_ffmpeg_filter_complex_with_bgm_exits_zero(tmp_path: Path) -> None:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        pytest.skip("ffmpeg not installed")

    voice_wav = tmp_path / "voice.wav"
    bgm_wav = tmp_path / "bgm.wav"
    out_bgm = tmp_path / "master_bgm.m4a"
    out_solo = tmp_path / "master_solo.m4a"

    # Generate 0.5s stereo 48kHz anullsrc voice + BGM WAV files.
    for target in (voice_wav, bgm_wav):
        gen = subprocess.run(  # noqa: S603
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-t",
                "0.5",
                "-i",
                "anullsrc=channel_layout=stereo:sample_rate=48000",
                str(target),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert gen.returncode == 0, gen.stderr

    master = FfmpegTwoPassAudioMaster()
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="live-aud", title="Live Master Test", lang="fa"),
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                display_text="تست",
                tts_text="تست",
            )
        ],
        audio_config=AudioConfigSpec(bgm_id="lofi_beat", duck_db=-20.0, target_lufs=-14.0),
        custom_overlays=[
            OverlayLayerSpec(
                id="ad-live",
                layer_type=OverlayLayerType.SPONSOR_BANNER,
                time_window=TimeWindowMs(start_ms=100, end_ms=400),
                audio_duck_db=-6.0,
                is_paid_promotion=True,
            )
        ],
    )

    # 1. Live execution with BGM (-filter_complex + sidechaincompress + amix + loudnorm)
    args_bgm = master.build_master_ffmpeg_args(voice_wav, out_bgm, spec, bgm_path=bgm_wav)
    assert args_bgm[0] == "ffmpeg"
    res_bgm = subprocess.run(  # noqa: S603
        [ffmpeg_bin, *args_bgm[1:]], capture_output=True, text=True, check=False
    )
    assert res_bgm.returncode == 0, f"FFmpeg BGM master failed: {res_bgm.stderr}"
    assert out_bgm.is_file() and out_bgm.stat().st_size > 0

    # 2. Live execution without BGM (linear -af without sidechaincompress)
    args_solo = master.build_master_ffmpeg_args(voice_wav, out_solo, spec)
    assert args_solo[0] == "ffmpeg"
    res_solo = subprocess.run(  # noqa: S603
        [ffmpeg_bin, *args_solo[1:]], capture_output=True, text=True, check=False
    )
    assert res_solo.returncode == 0, f"FFmpeg solo master failed: {res_solo.stderr}"
    assert out_solo.is_file() and out_solo.stat().st_size > 0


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

    # SFX v3 payload
    sfx = provider.build_sfx_payload("subtle whoosh transition", duration_seconds=1.2)
    assert sfx["model_id"] == "eleven_text_to_sound_v3"
    assert sfx["duration_seconds"] == pytest.approx(1.2)


def test_alignment_bracket_stripping_and_drift_guard() -> None:
    aligner = ElevenLabsNativeAligner()
    raw_text = "سلام [excited] دنیا"
    chars = list(raw_text)
    starts = [i * 0.1 for i in range(len(chars))]
    ends = [(i + 1) * 0.1 for i in range(len(chars))]

    words = aligner.parse_character_alignment_to_words(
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
    tl_ok = aligner.align(
        Path("clip.wav"),
        "سلام دنیا",
        raw_alignment={
            "characters": chars,
            "character_start_times_seconds": starts,
            "character_end_times_seconds": ends,
            "audio_duration_ms": 2000,
        },
    )
    assert tl_ok.source_aligner == "elevenlabs_native_ts"

    # Triggers drift fallback when duration drifts beyond tolerance (1900 vs 2500 = 24% drift)
    tl_drift = aligner.align(
        Path("clip.wav"),
        "سلام دنیا",
        raw_alignment={
            "characters": chars,
            "character_start_times_seconds": starts,
            "character_end_times_seconds": ends,
            "audio_duration_ms": 2500,
        },
    )
    assert tl_drift.source_aligner == "elevenlabs_native_ts:drift_fallback"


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


def test_media_adapters_reject_uri_schemes_backslashes_nul_and_empty() -> None:
    unsafe_samples = [
        "",
        "   ",
        "/etc/passwd",
        "../secret.png",
        "photos/../../secret.png",
        "photos\\evil.png",
        "photos/null\x00.png",
        "file:///etc/passwd",
        "file:/etc/passwd",
        "FILE:local.png",
        "http://evil.example/x.png",
        "https://evil.example/x.png",
        "data:image/png;base64,AAAA",
    ]
    for sample in unsafe_samples:
        assert _has_unsafe_path(sample) is True, f"Failed to reject unsafe ref: {sample!r}"

    assert _has_unsafe_path("photos/safe_image.png") is False
    assert _has_unsafe_path("vault/brand/logo.svg") is False

    hero = HeroArtMediaProvider()
    assert hero.validate_asset("file:///etc/passwd.png", {})["valid"] is False
    assert hero.validate_asset("dir\\pic.png", {})["valid"] is False
    assert hero.validate_asset("hero/pic.png", {})["valid"] is True

    tasl = RealPhotoTaslProvider()
    meta = {
        "title": "Sky",
        "author": "A",
        "source_url": "https://example.com",
        "license_id": "CC0-1.0",
    }
    assert tasl.validate_asset("file:///tmp/photo.jpg", meta)["valid"] is False
    assert tasl.validate_asset("photos\\photo.jpg", meta)["valid"] is False
    assert tasl.validate_asset("photos/photo.jpg", meta)["valid"] is True

    assert VectorMotionProvider().validate_asset("http://evil.com/a.svg", {})["valid"] is False
    assert UserUploadMediaProvider().validate_asset("a\x00b.mp4", {})["valid"] is False


def test_elevenlabs_ledger_rates_url_encoding_and_ipa_stripping() -> None:
    provider = ElevenLabsRestVoiceProvider()

    # Single source of truth with core.ledger
    assert VOICE_MODEL_RATES is ELEVENLABS_MODEL_RATES
    for model_id in ("eleven_v4", "eleven_v4_turbo", "eleven_v3", "eleven_v3_conversational"):
        assert provider.estimate_credits("سلام دنیا تست", model_id) == estimate_tts_credits(
            "سلام دنیا تست", model_id
        )

    # URL-encodes voice_id safely (blocks path traversal / query injection)
    url = provider.build_tts_url("../evil/id?x=1#frag", with_timestamps=True)
    assert "..%2Fevil%2Fid%3Fx%3D1%23frag/with-timestamps?output_format=pcm_24000" in url
    assert "/../" not in url

    # Strips inline /IPA/ markers alongside [audio tags] while keeping dates & URLs
    raw_text = "سلام [excited] /pɛrʒən/ در 2026/05/12 دنیا"
    chars = list(raw_text)
    starts = [i * 0.05 for i in range(len(chars))]
    ends = [(i + 1) * 0.05 for i in range(len(chars))]
    words = provider.parse_character_alignment_to_words(
        {
            "characters": chars,
            "character_start_times_seconds": starts,
            "character_end_times_seconds": ends,
        },
        strip_brackets=True,
    )
    assert [w["word"] for w in words] == ["سلام", "در", "2026/05/12", "دنیا"]


@pytest.mark.asyncio
async def test_elevenlabs_synthesize_validation_and_rest_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    provider = ElevenLabsRestVoiceProvider()
    block = AudioBlockSpec(
        block_index=0,
        is_hook_block=True,
        beat_ids=["b1"],
        combined_tts_text="سلام دنیا",
        voice_id="voice/with?chars",
        model_id="eleven_v4_turbo",
    )
    cfg = AudioConfigSpec(voice_id="voice/with?chars", model_id="eleven_v4_turbo")

    # Missing API key raises clear ValueError
    monkeypatch.setattr(Settings, "get_elevenlabs_api_key", lambda self: None)
    with pytest.raises(ValueError, match="API key"):
        await provider.synthesize(block, audio_config=cfg, lang="fa")

    # Mocked httpx.AsyncClient verifies URL-encoded endpoint, headers, and return dict
    captured: dict[str, Any] = {}
    fake_audio = b"RIFF_FAKE_PCM_BYTES"
    fake_alignment = {
        "characters": list("سلام"),
        "character_start_times_seconds": [0.0, 0.1, 0.2, 0.3],
        "character_end_times_seconds": [0.1, 0.2, 0.3, 0.4],
    }

    class _FakeResponse:
        status_code = 200
        headers = {"character-cost": "5", "request-id": "req_abc_123"}

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "audio_base64": base64.b64encode(fake_audio).decode("ascii"),
                "alignment": fake_alignment,
            }

    class _FakeAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            _ = (args, kwargs)

        async def __aenter__(self) -> _FakeAsyncClient:
            return self

        async def __aexit__(self, *args: Any) -> None:
            _ = args

        async def post(
            self,
            url: str,
            *,
            json: dict[str, Any],
            headers: dict[str, str],
            follow_redirects: bool = True,
        ) -> _FakeResponse:
            captured["url"] = url
            captured["json"] = json
            captured["headers"] = headers
            captured["follow_redirects"] = follow_redirects
            return _FakeResponse()

    monkeypatch.setattr(httpx, "AsyncClient", _FakeAsyncClient)
    result = await provider.synthesize(
        block, audio_config=cfg, lang="fa", api_key="sk_test_fake_key"
    )
    assert captured["follow_redirects"] is False
    assert "voice%2Fwith%3Fchars/with-timestamps?output_format=pcm_24000" in captured["url"]
    assert captured["headers"]["xi-api-key"] == "sk_test_fake_key"
    assert captured["json"]["language_code"] == "fa"
    assert result["audio_bytes"] == fake_audio
    assert result["alignment"] == fake_alignment
    assert result["output_format"] == "pcm_24000"
    assert result["credits_spent"] == 5
    assert result["request_id"] == "req_abc_123"


def test_elevenlabs_native_aligner_uses_token_crosswalk_and_mms_healthcheck() -> None:
    aligner = ElevenLabsNativeAligner()
    display_text = "فشنگ 9mm خیلی سریع است"
    tts_raw = f"[excited] فَشَنگ نُه میلی{ZWNJ}متری خیلی سریع است"
    chars = list(tts_raw)
    raw_alignment = {
        "characters": chars,
        "character_start_times_seconds": [i * 0.05 for i in range(len(chars))],
        "character_end_times_seconds": [(i + 1) * 0.05 for i in range(len(chars))],
    }

    timeline = aligner.align(Path("audio.wav"), display_text, raw_alignment=raw_alignment)
    assert [w.word for w in timeline.words] == [
        "فَشَنگ",
        f"نُه میلی{ZWNJ}متری",
        "خیلی",
        "سریع",
        "است",
    ]
    # Expanded number "9mm" merges both TTS sub-words into one display WordTiming without dupes!
    assert [w.display_word for w in timeline.words] == [
        "فشنگ",
        "9mm",
        "خیلی",
        "سریع",
        "است",
    ]
    assert any(
        entry.get("display_token") == "9mm" and entry.get("match_type") == "expanded"
        for entry in timeline.token_crosswalk
    )

    # MmsOnnxQ8Aligner reports unlocked worker_available=True with isolated subprocess worker
    mms_health = MmsOnnxQ8Aligner().healthcheck()
    assert mms_health["worker_available"] is True
    assert mms_health["requires_subprocess"] is True


def test_wave2_user_upload_provider_validates_raw_bytes_and_rejects_spoofed_or_xss() -> None:
    provider = UserUploadMediaProvider()
    valid_png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    valid_jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00" + b"\x00" * 16

    # Valid PNG via raw_bytes
    res_png = provider.validate_asset("uploads/logo.png", {"raw_bytes": valid_png})
    assert res_png["valid"] is True
    assert res_png["errors"] == []
    assert res_png["detected_mime"] == "image/png"

    # Valid JPEG via file_bytes with .jpeg extension
    res_jpg = provider.validate_asset("uploads/photo.jpeg", {"file_bytes": valid_jpeg})
    assert res_jpg["valid"] is True
    assert res_jpg["detected_mime"] == "image/jpeg"

    # Spoofed PNG magic rejected
    res_spoof = provider.validate_asset("fake.png", {"raw_bytes": b"<html>not a png</html>"})
    assert res_spoof["valid"] is False
    assert any(err.startswith("invalid_upload_bytes:") for err in res_spoof["errors"])

    # JPEG bytes disguised as .png rejected
    res_mismatch = provider.validate_asset("spoof.png", {"raw_bytes": valid_jpeg})
    assert res_mismatch["valid"] is False
    assert any(err.startswith("invalid_upload_bytes:") for err in res_mismatch["errors"])

    # XSS SVG & inline CSS SVG rejected
    xss_svg = b'<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'
    res_xss = provider.validate_asset("icon.svg", {"raw_bytes": xss_svg})
    assert res_xss["valid"] is False
    assert any(err.startswith("invalid_upload_bytes:") for err in res_xss["errors"])

    css_svg = (
        b'<svg xmlns="http://www.w3.org/2000/svg">'
        b'<rect style="background:url(https://evil.com/p)"/></svg>'
    )
    res_css = provider.validate_asset("icon.svg", {"raw_bytes": css_svg})
    assert res_css["valid"] is False
    assert any(err.startswith("invalid_upload_bytes:") for err in res_css["errors"])

    # HeroArt & VectorMotion preserve metadata contract via unified validator
    hero_ok = HeroArtMediaProvider().validate_asset("hero/card.png", {"role": "hero"})
    assert hero_ok["valid"] is True and hero_ok["metadata"] == {"role": "hero"}
    vec_ok = VectorMotionProvider().validate_asset("motion/anim.json", {"fps": 30})
    assert vec_ok["valid"] is True and vec_ok["metadata"] == {"fps": 30}
