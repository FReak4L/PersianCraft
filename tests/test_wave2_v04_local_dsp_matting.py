"""Phase 3 (v0.4) tests: local audio/vision commercial stack, Pro DSP, matting, taste profiler."""

from __future__ import annotations

import base64
import json
import math
import shutil
import struct
import subprocess
import types
from pathlib import Path
from typing import Any

import pytest

from persiancraft.core.domain import (
    AudioConfigSpec,
    BeatSpec,
    PluginKind,
    ProjectMeta,
    ProjectSpecV1,
)
from persiancraft.core.persian import ZWNJ
from persiancraft.core.plugins import MediaProvider, PluginRegistry
from persiancraft.core.settings import Settings
from persiancraft.providers.aligner import (
    FasterWhisperStableTsAligner,
    MmsOnnxQ8Aligner,
)
from persiancraft.providers.audio import (
    FfmpegTwoPassAudioMaster,
    parse_loudnorm_pass1_json,
)
from persiancraft.providers.builtin import register_builtin_plugins
from persiancraft.providers.media import (
    ALLOWED_MATTING_MODELS,
    BLOCKED_MATTING_MODELS,
    CommercialMattingProvider,
)
from persiancraft.providers.voice import (
    Ava82mFallbackProvider,
    GeminiFlashTtsProvider,
    HumanDeepFilterProvider,
    SileroVadSegmenter,
    TinyAvaPreviewProvider,
    create_onnx_session_options,
    trim_silence_edges_binary_search,
)
from persiancraft.tools.taste_profiler import (
    analyze_cut_rhythm,
    compute_palette_median_mad,
    compute_temporal_variance_mask,
    extract_style_pack,
    srgb_to_cielab,
)


def _make_fake_ort_module() -> Any:
    class _FakeSessionOptions:
        def __init__(self) -> None:
            self.enable_cpu_mem_arena = True
            self.intra_op_num_threads = 8
            self.inter_op_num_threads = 8

    class _FakeInferenceSession:
        def __init__(
            self,
            model_path: str,
            *,
            sess_options: Any = None,
            providers: list[str] | None = None,
        ) -> None:
            self.model_path = model_path
            self.sess_options = sess_options
            self.providers = providers

    return types.SimpleNamespace(
        SessionOptions=_FakeSessionOptions,
        InferenceSession=_FakeInferenceSession,
    )


def _make_pcm16_segments(
    sample_rate: int,
    segments: list[tuple[int, float]],
) -> bytes:
    """Build PCM16 little-endian bytes from (duration_ms, sine_amplitude) chunks."""
    samples: list[int] = []
    phase = 0
    for duration_ms, amp in segments:
        count = round(sample_rate * duration_ms / 1000.0)
        for _ in range(count):
            val = amp * math.sin(2.0 * math.pi * 440.0 * phase / sample_rate)
            clamped = max(-32768, min(32767, round(val * 32767.0)))
            samples.append(clamped)
            phase += 1
    return struct.pack(f"<{len(samples)}h", *samples)


def _make_audio_spec(*, post_atempo: float = 1.05, target_lufs: float = -14.0) -> ProjectSpecV1:
    return ProjectSpecV1(
        project_meta=ProjectMeta(id="v04-aud", title="v0.4 Audio Spec", lang="fa"),
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                display_text="سلام دنیا",
                tts_text="سلام دنیا",
            )
        ],
        audio_config=AudioConfigSpec(post_atempo=post_atempo, target_lufs=target_lufs),
    )


def test_create_onnx_session_options_enforces_no_arena_and_single_thread() -> None:
    fake_ort = _make_fake_ort_module()
    opts = create_onnx_session_options(ort_module=fake_ort)
    assert opts.enable_cpu_mem_arena is False
    assert opts.intra_op_num_threads == 1
    assert opts.inter_op_num_threads == 1

    # Dict fallback when module has no SessionOptions
    fallback = create_onnx_session_options(ort_module=types.SimpleNamespace())
    assert fallback == {
        "enable_cpu_mem_arena": False,
        "intra_op_num_threads": 1,
        "inter_op_num_threads": 1,
    }


def test_tiny_ava_manifest_durations_timeline_and_session_lifecycle(tmp_path: Path) -> None:
    provider = TinyAvaPreviewProvider()
    cfg = provider.manifest.config
    assert cfg["license"] == "CC-BY-4.0"
    assert cfg["commercial_safe"] is True
    assert cfg["frame_ms"] == pytest.approx(10.67)
    assert cfg["onnx_cpu_mem_arena"] is False
    assert cfg["warm_idle_evict"] is True

    # Duration frame conversion to strictly monotonic non-overlapping WordTimelineV1
    timeline = provider.durations_to_word_timeline(
        ["سلام", "دنیا", "تست"],
        [10, 0, 25],
        frame_ms=10.67,
    )
    assert timeline.source_aligner == "tiny_ava_v2_durations"
    assert len(timeline.words) == 3
    for idx, word in enumerate(timeline.words):
        assert word.end_ms >= word.start_ms
        if idx > 0:
            assert word.start_ms >= timeline.words[idx - 1].end_ms
    assert timeline.total_duration_ms == timeline.words[-1].end_ms
    assert timeline.words[0].start_ms == 0
    assert timeline.words[0].end_ms == 107

    # Error validation branches
    with pytest.raises(ValueError, match="must match"):
        provider.durations_to_word_timeline(["سلام"], [10, 20])
    with pytest.raises(ValueError, match="frame_ms"):
        provider.durations_to_word_timeline(["سلام"], [10], frame_ms=0.0)
    with pytest.raises(ValueError, match=">= 0"):
        provider.durations_to_word_timeline(["سلام"], [-1])
    with pytest.raises(ValueError, match=">= 0"):
        provider.durations_to_word_timeline(["سلام"], [float("nan")])

    # Session creation with enable_cpu_mem_arena=False and clean eviction
    fake_model = tmp_path / "tiny_ava_v2.onnx"
    fake_model.write_bytes(b"FAKE_ONNX")
    fake_ort = _make_fake_ort_module()
    load_res = provider.load(model_path=fake_model, ort_module=fake_ort)
    assert load_res["loaded"] is True
    assert load_res["session_active"] is True
    assert provider.session is not None
    assert provider.session.sess_options.enable_cpu_mem_arena is False

    evict_res = provider.evict()
    assert evict_res["evicted"] is True
    assert evict_res["was_loaded"] is True
    assert evict_res["freed_budget_mb"] == 220
    assert provider.is_loaded is False
    assert provider.session is None


def test_deepfilter_cmd_binary_search_trim_and_silero_vad(tmp_path: Path) -> None:
    deep = HumanDeepFilterProvider()
    cmd_default = deep.build_deepfilter_cmd(tmp_path / "in.wav", tmp_path / "out")
    assert cmd_default == [
        "deep-filter",
        "-D",
        "-a",
        "18",
        "-o",
        str(tmp_path / "out"),
        str(tmp_path / "in.wav"),
    ]
    cmd_nodelay = deep.build_deepfilter_cmd(
        tmp_path / "in.wav",
        tmp_path / "out",
        attenuation_limit_db=12.5,
        compensate_delay=False,
    )
    assert "-D" not in cmd_nodelay
    assert cmd_nodelay[cmd_nodelay.index("-a") + 1] == "12.5"

    with pytest.raises(ValueError, match="attenuation_limit_db"):
        deep.build_deepfilter_cmd(tmp_path / "in.wav", tmp_path, attenuation_limit_db=-5.0)

    # Binary search silence trimmer: speech after early silent pocket + internal silent gap
    sr = 16000
    pcm = _make_pcm16_segments(
        sr,
        [
            (200, 0.0),   # 0..200ms leading silence
            (100, 0.4),   # 200..300ms speech burst 1
            (180, 0.0),   # 300..480ms internal silent pocket
            (120, 0.5),   # 480..600ms speech burst 2
            (200, 0.0),   # 600..800ms trailing silence
        ],
    )
    start_s, end_s = trim_silence_edges_binary_search(
        pcm, sample_rate=sr, threshold_rms=0.05, frame_ms=10, pad_ms=20
    )
    # Leading edge: 200ms - 20ms pad = 180ms = 2880 samples; Trailing: 600ms + 20ms = 620ms = 9920
    assert start_s == round(0.180 * sr)
    assert end_s == round(0.620 * sr)

    # Float list input, all-silence, empty, and odd PCM16 bytes error
    float_samples = [0.0] * 1600 + [0.3] * 1600 + [0.0] * 1600
    fs_start, fs_end = trim_silence_edges_binary_search(
        float_samples, sample_rate=sr, threshold_rms=0.05, frame_ms=10, pad_ms=10
    )
    assert fs_start == 1440
    assert fs_end == 3360
    assert trim_silence_edges_binary_search([0.0] * 1600, sample_rate=sr) == (0, 0)
    assert trim_silence_edges_binary_search(b"", sample_rate=sr) == (0, 0)
    with pytest.raises(ValueError, match="even"):
        trim_silence_edges_binary_search(b"\x00\x01\x02", sample_rate=sr)

    # SileroVadSegmenter: enforces enable_cpu_mem_arena=False and detects non-overlapping spans
    fake_ort = _make_fake_ort_module()
    fake_vad = tmp_path / "silero_vad.onnx"
    fake_vad.write_bytes(b"FAKE_VAD")
    vad = SileroVadSegmenter(model_path=fake_vad, ort_module=fake_ort)
    assert vad.license == "MIT"
    assert vad.commercial_safe is True
    assert vad.session_options.enable_cpu_mem_arena is False
    assert vad.session is not None

    segs = vad.detect_speech_segments(
        pcm,
        sample_rate=sr,
        frame_ms=30,
        threshold_rms=0.05,
        min_speech_ms=90,
        min_silence_ms=150,
    )
    assert len(segs) == 2
    assert segs[0]["start_ms"] < segs[0]["end_ms"] <= segs[1]["start_ms"] < segs[1]["end_ms"]

    # Larger min_silence_ms merges the two segments across the 180ms gap
    merged = vad.detect_speech_segments(
        pcm,
        sample_rate=sr,
        frame_ms=30,
        threshold_rms=0.05,
        min_speech_ms=90,
        min_silence_ms=300,
    )
    assert len(merged) == 1
    assert vad.detect_speech_segments(b"", sample_rate=sr) == []
    vad.close()
    assert vad.session is None


def test_ava82m_isolated_venv_cmd_and_env(tmp_path: Path) -> None:
    provider = Ava82mFallbackProvider()
    assert provider.manifest.config["license"] == "Apache-2.0"
    assert provider.manifest.config["commercial_safe"] is True
    assert provider.manifest.config["isolated_venv"] is True
    assert provider.manifest.config["ava_tts_version"] == "0.2.0"

    venv_py = tmp_path / "ava-venv" / "bin" / "python"
    out_wav = tmp_path / "ava_out.wav"
    cmd = provider.build_isolated_subprocess_cmd(venv_py, "سلام دنیا", out_wav, speaker="narrator")
    assert cmd == [
        str(venv_py),
        "-m",
        "persiancraft.workers.ava82m_tts",
        "--text",
        "سلام دنیا",
        "--speaker",
        "narrator",
        "--output",
        str(out_wav),
    ]
    with pytest.raises(ValueError, match="non-empty"):
        provider.build_isolated_subprocess_cmd(venv_py, "   ", out_wav)

    env = provider.build_isolated_env()
    assert env["PERSIANCRAFT_ONNX_DISABLE_MEM_ARENA"] == "1"
    assert env["OMP_NUM_THREADS"] == "1"


@pytest.mark.asyncio
async def test_gemini_flash_tts_https_cwe319_key_resolution_cost_and_synth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # CWE-319: HTTP base_url MUST be rejected
    with pytest.raises(ValueError, match="HTTPS"):
        GeminiFlashTtsProvider(base_url="http://generativelanguage.googleapis.com")
    with pytest.raises(ValueError, match="HTTPS"):
        GeminiFlashTtsProvider(base_url="not-a-url")

    provider = GeminiFlashTtsProvider()
    assert provider.manifest.id == "gemini_2_5_flash_tts"
    assert provider.manifest.kind == PluginKind.VOICE
    assert provider.manifest.priority == 25
    assert provider.manifest.config["commercial_safe"] is True

    # Cost formula: duration * 32 tokens/sec * $10 / 1M tokens
    assert provider.estimate_audio_cost_usd(60.0) == pytest.approx(60.0 * 32.0 * 10.0 / 1_000_000.0)
    assert provider.estimate_audio_cost_usd(0.0) == 0.0
    with pytest.raises(ValueError, match="non-negative"):
        provider.estimate_audio_cost_usd(-1.0)

    payload = provider.build_tts_request_payload("سلام", voice_name="Kore", lang="fa")
    assert payload["generationConfig"]["responseModalities"] == ["AUDIO"]
    assert (
        payload["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"][
            "voiceName"
        ]
        == "Kore"
    )

    # Missing key raises ValueError without leaking secrets
    monkeypatch.delenv("CREDENTIALS_DIRECTORY", raising=False)
    monkeypatch.delenv("PERSIANCRAFT_GEMINI_API_KEY", raising=False)
    assert provider.healthcheck()["ok"] is False
    with pytest.raises(ValueError, match="Gemini API key"):
        await provider.synthesize_text("سلام")

    # Key resolved from $CREDENTIALS_DIRECTORY/gemini_api_key first, then env
    cred_dir = tmp_path / "creds"
    cred_dir.mkdir()
    (cred_dir / "gemini_api_key").write_text("cred_secret_token\n", encoding="utf-8")
    monkeypatch.setenv("CREDENTIALS_DIRECTORY", str(cred_dir))
    assert provider.healthcheck()["ok"] is True

    captured: dict[str, Any] = {}
    fake_pcm = b"\x01\x02\x03\x04PCM_AUDIO"

    class _FakeResp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "inlineData": {
                                        "mimeType": "audio/L16;rate=24000",
                                        "data": base64.b64encode(fake_pcm).decode("ascii"),
                                    }
                                }
                            ]
                        }
                    }
                ]
            }

    class _FakeClient:
        async def post(
            self,
            url: str,
            *,
            json: dict[str, Any],
            headers: dict[str, str],
        ) -> _FakeResp:
            captured["url"] = url
            captured["json"] = json
            captured["headers"] = headers
            return _FakeResp()

    res = await provider.synthesize_text("سلام دنیا", client=_FakeClient())  # type: ignore[arg-type]
    assert captured["url"].startswith("https://generativelanguage.googleapis.com/v1beta/models/")
    assert "key=" not in captured["url"]
    assert "cred_secret_token" not in captured["url"]
    assert captured["headers"]["x-goog-api-key"] == "cred_secret_token"
    assert res["audio_bytes"] == fake_pcm
    assert res["mime_type"] == "audio/L16;rate=24000"

    # Also test env fallback
    monkeypatch.delenv("CREDENTIALS_DIRECTORY", raising=False)
    monkeypatch.setenv("PERSIANCRAFT_GEMINI_API_KEY", "env_secret_token")
    res_env = await provider.synthesize_text("تست", client=_FakeClient())  # type: ignore[arg-type]
    assert captured["headers"]["x-goog-api-key"] == "env_secret_token"
    assert res_env["audio_bytes"] == fake_pcm


def test_faster_whisper_aligner_and_mms_non_commercial_block(tmp_path: Path) -> None:
    fw = FasterWhisperStableTsAligner()
    assert fw.manifest.id == "faster_whisper_stable_ts"
    assert fw.manifest.priority == 15
    assert fw.manifest.ram_budget_mb == 480
    assert fw.manifest.config["license"] == "MIT"
    assert fw.manifest.config["commercial_safe"] is True
    assert fw.manifest.config["onnx_cpu_mem_arena"] is False
    assert fw.manifest.config["isolate_subprocess"] is True

    rt_cfg = fw.build_runtime_config()
    assert rt_cfg == {
        "compute_type": "int8",
        "cpu_threads": 2,
        "enable_cpu_mem_arena": False,
        "license": "MIT",
    }
    sub_cmd = fw.build_subprocess_cmd(
        tmp_path / "a.wav", tmp_path / "t.txt", tmp_path / "o.json", lang="fa"
    )
    assert "--compute-type" in sub_cmd and "int8" in sub_cmd
    assert "--lang" in sub_cmd and "fa" in sub_cmd

    # stable-ts segments->words format with overlapping/out-of-order timestamps + crosswalk
    display_text = "فشنگ 9mm سریع"
    raw_segments = {
        "segments": [
            {
                "words": [
                    {"word": "فَشَنگ", "start": 0.0, "end": 0.35},
                    {"word": "نُه", "start": 0.30, "end": 0.55},  # overlaps previous -> clamped!
                ]
            },
            {
                "words": [
                    {"word": f"میلی{ZWNJ}متری", "start": 0.55, "end": 0.90},
                    {"word": "سریع", "start": 0.95, "end": 0.80},  # end < start -> clamped!
                ]
            },
        ]
    }
    timeline = fw.align(tmp_path / "a.wav", display_text, raw_alignment=raw_segments)
    assert timeline.source_aligner == "faster_whisper_stable_ts"
    assert [w.display_word for w in timeline.words] == ["فشنگ", "9mm", "9mm", "سریع"]
    for idx, item in enumerate(timeline.words):
        assert item.end_ms >= item.start_ms
        if idx > 0:
            assert item.start_ms >= timeline.words[idx - 1].end_ms

    # Flat words format works too
    flat = fw.align(
        tmp_path / "a.wav",
        "سلام دنیا",
        raw_alignment={
            "words": [
                {"word": "سلام", "start_ms": 0, "end_ms": 300},
                {"word": "دنیا", "start_ms": 320, "end_ms": 700},
            ]
        },
    )
    assert [w.word for w in flat.words] == ["سلام", "دنیا"]
    assert flat.total_duration_ms == 700

    # MmsOnnxQ8Aligner is disabled and blocks commercial use by default
    mms = MmsOnnxQ8Aligner()
    assert mms.manifest.enabled is False
    assert mms.manifest.config["license"] == "CC-BY-NC-4.0"
    assert mms.manifest.config["commercial_safe"] is False
    health = mms.healthcheck()
    assert health["commercial_safe"] is False
    assert health["license"] == "CC-BY-NC-4.0"

    with pytest.raises(PermissionError, match="CC-BY-NC-4.0"):
        mms.align(tmp_path / "a.wav", "سلام")

    research_tl = mms.align(tmp_path / "a.wav", "سلام", allow_non_commercial=True)
    assert len(research_tl.words) == 1


def test_commercial_matting_provider_profiles_and_bria_block() -> None:
    provider = CommercialMattingProvider()
    assert isinstance(provider, MediaProvider)
    assert provider.manifest.id == "commercial_matting"
    assert provider.manifest.kind == PluginKind.MEDIA
    assert provider.manifest.priority == 25
    assert set(ALLOWED_MATTING_MODELS) == {"modnet", "birefnet-general-lite"}
    assert "bria-rmbg-2.0" in BLOCKED_MATTING_MODELS

    # Defaults per profile
    m_4gb = provider.select_model("4gb_safe")
    assert m_4gb["model_id"] == "modnet"
    assert m_4gb["license"] == "Apache-2.0"
    assert m_4gb["commercial_safe"] is True

    m_6gb = provider.select_model("6gb_studio")
    assert m_6gb["model_id"] == "birefnet-general-lite"
    assert m_6gb["license"] == "MIT"
    assert m_6gb["commercial_safe"] is True

    # Rejects birefnet-general-lite on 4gb_safe unless explicit override
    with pytest.raises(ValueError, match="allow_4gb_override"):
        provider.select_model("4gb_safe", requested_model="birefnet-general-lite")
    m_override = provider.select_model(
        "4gb_safe", requested_model="birefnet-general-lite", allow_4gb_override=True
    )
    assert m_override["model_id"] == "birefnet-general-lite"

    # Blocks bria-rmbg-2.0, any bria*, and unknown models
    for bad_model in ("bria-rmbg-2.0", "BRIA-RMBG-1.4", "unknown-nc-model"):
        with pytest.raises(ValueError):
            provider.select_model("6gb_studio", requested_model=bad_model)

    # ONNX session options enforce enable_cpu_mem_arena=False
    opts = provider.build_onnx_session_options(ort_module=_make_fake_ort_module())
    assert opts.enable_cpu_mem_arena is False

    # validate_asset rejects unsafe path and blocked model
    assert provider.validate_asset("cutouts/person.png", {"model": "modnet"})["valid"] is True
    assert (
        provider.validate_asset("cutouts/person.png", {"model": "bria-rmbg-2.0"})["valid"] is False
    )
    assert provider.validate_asset("../evil.png", {})["valid"] is False


def test_audio_master_loudnorm_parser_librubberband_whitelist_and_live_two_pass(
    tmp_path: Path,
) -> None:
    sample_stderr = """
    ffmpeg version 6.1.1
    [Parsed_loudnorm_4 @ 0x123]
    {
        "input_i" : "-18.42",
        "input_tp" : "-3.10",
        "input_lra" : "5.20",
        "input_thresh" : "-28.80",
        "output_i" : "-14.01",
        "output_tp" : "-1.02",
        "output_lra" : "4.90",
        "output_thresh" : "-24.50",
        "normalization_type" : "linear",
        "target_offset" : "0.12"
    }
    """
    parsed = parse_loudnorm_pass1_json(sample_stderr)
    assert parsed["input_i"] == pytest.approx(-18.42)
    assert parsed["input_tp"] == pytest.approx(-3.10)
    assert parsed["input_lra"] == pytest.approx(5.20)
    assert parsed["input_thresh"] == pytest.approx(-28.80)
    assert parsed["target_offset"] == pytest.approx(0.12)
    assert parsed["normalization_type"] == "linear"

    # Rejects missing block, missing field, non-finite -inf/nan
    with pytest.raises(ValueError, match="loudnorm JSON"):
        parse_loudnorm_pass1_json("no json here")
    with pytest.raises(ValueError, match="Non-finite"):
        parse_loudnorm_pass1_json(
            '{"input_i":"-inf","input_tp":"-1","input_lra":"0",'
            '"input_thresh":"-70","target_offset":"0","normalization_type":"dynamic"}'
        )
    with pytest.raises(ValueError, match="Missing required"):
        parse_loudnorm_pass1_json('{"input_i":"-14.0","normalization_type":"linear"}')

    master = FfmpegTwoPassAudioMaster()
    spec = _make_audio_spec(post_atempo=1.05, target_lufs=-14.0)

    # Pass 1 analysis args: protocol_whitelist, print_format=json, LRA=11, dual_mono=true, -f null -
    pass1_args = master.build_pass1_analysis_args(
        tmp_path / "v.wav", spec, use_librubberband=True
    )
    assert "-protocol_whitelist" in pass1_args
    wl_idx = pass1_args.index("-protocol_whitelist")
    assert pass1_args[wl_idx + 1] == "file,pipe"
    assert wl_idx < pass1_args.index("-i")
    assert pass1_args[-3:] == ["-f", "null", "-"]
    af_pass1 = pass1_args[pass1_args.index("-af") + 1]
    assert "rubberband=tempo=1.050:formant=preserved" in af_pass1
    assert "atempo=" not in af_pass1
    assert "loudnorm=I=-14:TP=-1.0:LRA=11:dual_mono=true:print_format=json" in af_pass1

    # Pass 2 args: linear=true:dual_mono=true, LRA=11, protocol_whitelist before -i
    pass2_args = master.build_master_ffmpeg_args(
        tmp_path / "v.wav",
        tmp_path / "out.m4a",
        spec,
        measured_loudnorm=parsed,
        use_librubberband=True,
    )
    assert "-protocol_whitelist" in pass2_args
    assert pass2_args.index("-protocol_whitelist") < pass2_args.index("-i")
    af_pass2 = pass2_args[pass2_args.index("-af") + 1]
    assert "rubberband=tempo=1.050:formant=preserved" in af_pass2
    assert "loudnorm=I=-14:TP=-1.0:LRA=11:linear=true:dual_mono=true:" in af_pass2

    # Real live FFmpeg 2-pass loudnorm smoke test on generated 1s 440Hz sine WAV
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        pytest.skip("ffmpeg not installed")

    sine_wav = tmp_path / "sine_1s.wav"
    gen = subprocess.run(  # noqa: S603
        [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-t",
            "1",
            "-i",
            "sine=frequency=440:sample_rate=48000",
            str(sine_wav),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert gen.returncode == 0, gen.stderr

    # Detect whether host FFmpeg was compiled with --enable-librubberband (`rubberband` filter)
    filters_proc = subprocess.run(  # noqa: S603
        [ffmpeg_bin, "-hide_banner", "-filters"],
        capture_output=True,
        text=True,
        check=False,
    )
    has_rubberband = " rubberband " in filters_proc.stdout

    live_p1 = master.build_pass1_analysis_args(
        sine_wav, spec, use_librubberband=has_rubberband
    )
    res_p1 = subprocess.run(  # noqa: S603
        [ffmpeg_bin, *live_p1[1:]], capture_output=True, text=True, check=False
    )
    assert res_p1.returncode == 0, res_p1.stderr
    measured = parse_loudnorm_pass1_json(res_p1.stderr)
    assert math.isfinite(measured["input_i"])
    assert measured["normalization_type"] in {"linear", "dynamic"}

    out_m4a = tmp_path / "mastered_2pass.m4a"
    live_p2 = master.build_master_ffmpeg_args(
        sine_wav,
        out_m4a,
        spec,
        measured_loudnorm=measured,
        use_librubberband=has_rubberband,
    )
    res_p2 = subprocess.run(  # noqa: S603
        [ffmpeg_bin, *live_p2[1:]], capture_output=True, text=True, check=False
    )
    assert res_p2.returncode == 0, res_p2.stderr
    assert out_m4a.is_file() and out_m4a.stat().st_size > 0


def test_taste_profiler_cielab_rhythm_variance_and_determinism() -> None:
    # Exact IEC 61966-2-1 sRGB -> XYZ D65 -> CIE L*a*b* reference values
    l_blk, a_blk, b_blk = srgb_to_cielab(0, 0, 0)
    assert (l_blk, a_blk, b_blk) == pytest.approx((0.0, 0.0, 0.0), abs=1e-4)

    l_wht, a_wht, b_wht = srgb_to_cielab(255, 255, 255)
    assert l_wht == pytest.approx(100.0, abs=1e-2)
    assert abs(a_wht) < 0.05 and abs(b_wht) < 0.05

    l_red, a_red, b_red = srgb_to_cielab(255, 0, 0)
    assert l_red == pytest.approx(53.23, abs=0.1)
    assert a_red == pytest.approx(80.11, abs=0.15)
    assert b_red == pytest.approx(67.22, abs=0.15)

    with pytest.raises(ValueError, match="0..255"):
        srgb_to_cielab(256, 0, 0)

    rgb_samples = [
        (11, 31, 58),
        (18, 44, 80),
        (56, 189, 248),
        (249, 115, 22),
        (248, 250, 252),
    ]
    pal = compute_palette_median_mad(rgb_samples)
    assert pal["sample_count"] == 5
    assert set(pal["cielab_median"]) == {"L", "a", "b"}
    assert set(pal["cielab_mad"]) == {"L", "a", "b"}
    assert pal["roles"]["background"] == "#0B1F3A"
    assert pal["roles"]["text_primary"] == "#F8FAFC"
    assert len(pal["representative_hex"]) >= 3

    # Fast viral vs deep explainer cut rhythm
    fast = analyze_cut_rhythm([1500, 3200, 5000, 6800, 8400], total_duration_ms=10000)
    assert fast["cut_count"] == 5
    assert fast["recommended_duration_band"] == "fast_viral"
    assert fast["p10_beat_ms"] <= fast["median_beat_ms"] <= fast["p90_beat_ms"]

    deep = analyze_cut_rhythm([5000, 11000, 17500], total_duration_ms=24000)
    assert deep["recommended_duration_band"] == "deep_explainer"

    with pytest.raises(ValueError, match="out of bounds"):
        analyze_cut_rhythm([12000], total_duration_ms=10000)

    # Temporal variance mask: top & middle fluctuate heavily, bottom stays static -> "bottom"
    frames = [
        [
            [0.1, 0.9],  # top (high variance)
            [0.2, 0.8],  # middle (moderate variance)
            [0.5, 0.5],  # bottom (zero variance)
        ],
        [
            [0.9, 0.1],
            [0.6, 0.4],
            [0.5, 0.5],
        ],
        [
            [0.1, 0.9],
            [0.2, 0.8],
            [0.5, 0.5],
        ],
    ]
    mask = compute_temporal_variance_mask(frames)
    assert mask["recommended_caption_band"] == "bottom"
    assert mask["band_variance"]["bottom"] == 0.0
    assert mask["band_variance"]["top"] > mask["band_variance"]["middle"] > 0.0

    with pytest.raises(ValueError, match="At least 2 frames"):
        compute_temporal_variance_mask([frames[0]])

    # Deterministic style pack extraction (0 LLMs, identical across runs)
    pack_a = extract_style_pack(
        "ref_blueprint_v1",
        "Reference Blueprint",
        rgb_samples=rgb_samples,
        cut_timestamps_ms=[1500, 3200, 5000],
        total_duration_ms=7000,
        frame_luma_grids=frames,
    )
    pack_b = extract_style_pack(
        "ref_blueprint_v1",
        "Reference Blueprint",
        rgb_samples=rgb_samples,
        cut_timestamps_ms=[1500, 3200, 5000],
        total_duration_ms=7000,
        frame_luma_grids=frames,
    )
    assert pack_a == pack_b
    assert pack_a["schema_version"] == "1.0"
    assert pack_a["llm_calls"] == 0
    assert pack_a["motion_mask"]["recommended_caption_band"] == "bottom"


def test_registry_and_plugins_json_have_zero_enabled_non_commercial_plugins() -> None:
    settings = Settings()
    registry = register_builtin_plugins(PluginRegistry(), settings)

    # New Phase 3 plugins are registered with expected enabled states & priorities
    fw = registry.get("faster_whisper_stable_ts")
    assert fw.manifest.enabled is True
    assert fw.manifest.priority == 15

    matting = registry.get("commercial_matting")
    assert matting.manifest.enabled is True
    assert matting.manifest.priority == 25

    gemini = registry.get("gemini_2_5_flash_tts")
    assert gemini.manifest.enabled is False
    assert gemini.manifest.priority == 25

    mms = registry.get("mms_q8_onnx")
    assert mms.manifest.enabled is False

    # Audit config/plugins.json: NO enabled plugin may carry an NC or commercial_safe=False flag
    plugins_json_path = settings.resolved_config_dir() / "plugins.json"
    raw_cfg = json.loads(plugins_json_path.read_text(encoding="utf-8"))["plugins"]
    assert raw_cfg["mms_q8_onnx"]["enabled"] is False

    for pid, entry in raw_cfg.items():
        if not entry.get("enabled", False):
            continue
        cfg = entry.get("config", {})
        assert cfg.get("commercial_safe", True) is not False, f"{pid} is non-commercial!"
        lic = str(cfg.get("license", "")).upper()
        assert "NC" not in lic.split("-"), f"{pid} has non-commercial license: {lic}"
        manifest = registry.get(pid).manifest
        assert manifest.config.get("commercial_safe", True) is not False


@pytest.mark.asyncio
async def test_pr7_coderabbit_review_regressions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from persiancraft.core.domain import AudioBlockSpec
    from persiancraft.pipeline.runner import _call_with_supported_kwargs
    from persiancraft.workers.ava82m_tts import main as ava_worker_main
    from persiancraft.workers.ava82m_tts import synthesize_ava82m_to_wav

    # 1. master.py respects manifest.config["two_pass_lra"] in BOTH Pass 1 and Pass 2
    master = FfmpegTwoPassAudioMaster()
    master.manifest.config["two_pass_lra"] = 5
    spec = _make_audio_spec(post_atempo=1.0, target_lufs=-14.0)
    p1 = master.build_pass1_analysis_args(tmp_path / "v.wav", spec)
    assert "LRA=5" in p1[p1.index("-af") + 1]
    p2 = master.build_master_ffmpeg_args(
        tmp_path / "v.wav",
        tmp_path / "o.m4a",
        spec,
        measured_loudnorm={
            "input_i": -18.0,
            "input_tp": -2.0,
            "input_lra": 5.0,
            "input_thresh": -28.0,
            "target_offset": 0.1,
        },
    )
    assert "LRA=5:linear=true:dual_mono=true" in p2[p2.index("-af") + 1]

    # 2. matting.py honors manifest.config default_6gb_model / default_4gb_model overrides
    matting = CommercialMattingProvider()
    matting.manifest.config["default_6gb_model"] = "modnet"
    assert matting.select_model("6gb_studio")["model_id"] == "modnet"
    matting.manifest.config["default_6gb_model"] = "bria-rmbg-2.0"
    with pytest.raises(ValueError, match="blocked"):
        matting.select_model("6gb_studio")

    # 3. TinyAvaPreviewProvider.load(missing) preserves prior active session & loaded state
    tiny = TinyAvaPreviewProvider()
    good_onnx = tmp_path / "good.onnx"
    good_onnx.write_bytes(b"ONNX")
    fake_ort = _make_fake_ort_module()
    tiny.load(good_onnx, ort_module=fake_ort)
    prev_session = tiny.session
    assert prev_session is not None
    with pytest.raises(RuntimeError, match="Failed to load Tiny Ava v2"):
        tiny.load(tmp_path / "missing.onnx", ort_module=fake_ort)
    assert tiny.is_loaded is True
    assert tiny.session is prev_session

    # 4. persiancraft.workers.ava82m_tts exists, runs via python -m, and publishes WAV atomically
    help_proc = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "persiancraft.workers.ava82m_tts", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0
    assert "--text" in help_proc.stdout and "--output" in help_proc.stdout

    class _FakeAvaMod:
        @staticmethod
        def synthesize(*, text: str, speaker: str) -> bytes:
            assert text == "سلام" and speaker == "narrator"
            return b"RIFF_FAKE_AVA_WAV"

    ava_wav = tmp_path / "ava.wav"
    ava_res = synthesize_ava82m_to_wav("سلام", ava_wav, speaker="narrator", ava_module=_FakeAvaMod)
    assert ava_res["ok"] is True
    assert ava_wav.read_bytes() == b"RIFF_FAKE_AVA_WAV"
    assert ava_worker_main(["--text", "   ", "--output", str(ava_wav)]) == 2

    # 5. GeminiFlashTtsProvider.synthesize() integrates with PipelineRunner without leaking EL key
    monkeypatch.delenv("CREDENTIALS_DIRECTORY", raising=False)
    monkeypatch.setenv("PERSIANCRAFT_GEMINI_API_KEY", "gemini_own_key_only")
    gemini = GeminiFlashTtsProvider()
    seen_headers: dict[str, str] = {}

    class _Resp:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, Any]:
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {
                                    "inlineData": {
                                        "mimeType": "audio/wav",
                                        "data": base64.b64encode(b"RIFF_GEM").decode("ascii"),
                                    }
                                }
                            ]
                        }
                    }
                ]
            }

    class _Client:
        async def post(self, url: str, *, json: Any, headers: dict[str, str]) -> _Resp:
            _ = (url, json)
            seen_headers.update(headers)
            return _Resp()

    block = AudioBlockSpec(
        block_index=0,
        is_hook_block=True,
        beat_ids=["b1"],
        combined_tts_text="سلام دنیا",
        voice_id="Kore",
        model_id="gemini-2.5-flash-preview-tts",
    )
    synth_out = await _call_with_supported_kwargs(
        gemini.synthesize,
        block,
        audio_config=AudioConfigSpec(voice_id="Kore"),
        lang="fa",
        api_key="ELEVENLABS_KEY_MUST_NOT_LEAK",
        client=_Client(),
    )
    assert seen_headers["x-goog-api-key"] == "gemini_own_key_only"
    assert synth_out["audio_bytes"] == b"RIFF_GEM"
    assert synth_out["ext"] == "wav"
    assert synth_out["actual_credits"] == 0

    # 6. taste_profiler keeps full float variance precision before caption-band selection
    tiny_frames = [
        [[0.0], [0.0], [0.0]],
        [[0.0], [0.002], [0.001]],
    ]
    tiny_mask = compute_temporal_variance_mask(tiny_frames)
    assert tiny_mask["recommended_caption_band"] == "top"

    # 7. extract_style_pack uses fullmatch so trailing newline is rejected
    with pytest.raises(ValueError, match="pack_id"):
        extract_style_pack(
            "ref\n",
            "Trailing Newline",
            rgb_samples=[(10, 20, 30)],
            cut_timestamps_ms=[1000],
            total_duration_ms=2000,
        )
