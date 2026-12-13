"""TDD suite for PR-F2: 3-stem audio master, SFX bus & vault, ElevenLabs fixes, ONNX G2P & .pls."""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import time
import wave
from pathlib import Path
from typing import Any

import httpx
import pytest

FFMPEG_BIN = shutil.which("ffmpeg")
FFPROBE_BIN = shutil.which("ffprobe")


def _write_pcm16_sine_wav(
    path: Path, *, duration_s: float = 0.25, freq_hz: float = 440.0, amp: float = 0.8
) -> Path:
    import math

    sr = 48000
    n_frames = max(1, int(round(duration_s * sr)))
    frames = bytearray()
    for idx in range(n_frames):
        val = int(round(amp * 32767.0 * math.sin(2.0 * math.pi * freq_hz * (idx / sr))))
        val = max(-32768, min(32767, val))
        frames.extend(struct.pack("<hh", val, val))
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(bytes(frames))
    return path


def _read_float32_wav_samples(path: Path) -> tuple[int, int, int, list[tuple[float, float]]]:
    data = path.read_bytes()
    assert data[:4] == b"RIFF" and data[8:12] == b"WAVE"
    pos = 12
    fmt_tag = channels = sr = bits = 0
    raw_audio = b""
    while pos + 8 <= len(data):
        cid = data[pos : pos + 4]
        csize = struct.unpack("<I", data[pos + 4 : pos + 8])[0]
        cbody = data[pos + 8 : pos + 8 + csize]
        if cid == b"fmt ":
            fmt_tag, channels, sr, _br, _ba, bits = struct.unpack("<HHIIHH", cbody[:16])
        elif cid == b"data":
            raw_audio = cbody
        pos += 8 + csize + (csize & 1)
    pairs = list(struct.iter_unpack("<ff", raw_audio))
    return fmt_tag, channels, sr, [(float(l_v), float(r_v)) for l_v, r_v in pairs]


def test_sfx_bus_mixes_float32_wav_post_atempo_with_declick_and_pan(tmp_path: Path) -> None:
    from persiancraft.providers.audio.sfx_bus import mix_sfx_bus

    cue_wav = _write_pcm16_sine_wav(tmp_path / "cue.wav", duration_s=0.15, amp=0.95)
    out_wav = tmp_path / "sfx_bus.wav"
    mix_sfx_bus(
        [
            {"path": cue_wav, "beat_start_ms": 500, "offset_ms": 100, "gain_db": 0.0, "pan": -1.0},
            {"path": cue_wav, "beat_start_ms": 500, "offset_ms": 100, "gain_db": 0.0, "pan": 0.0},
        ],
        total_duration_ms=1200,
        output_wav=out_wav,
        post_atempo=1.2,
        sample_rate=48000,
        fade_ms=3.0,
    )
    fmt_tag, channels, sr, samples = _read_float32_wav_samples(out_wav)
    assert fmt_tag == 3
    assert channels == 2
    assert sr == 48000
    assert len(samples) == 48000  # 1200ms / 1.2 = 1000ms @ 48kHz

    # Cue triggers at (500 + 100) / 1.2 = 500ms -> index 24000; earlier samples are silent.
    assert max(max(abs(l_v), abs(r_v)) for l_v, r_v in samples[:23900]) == 0.0
    peak = max(max(abs(l_v), abs(r_v)) for l_v, r_v in samples)
    assert 0.1 < peak <= 0.95
    # Hard-left pan + center pan -> left energy strictly exceeds right energy.
    l_energy = sum(l_v * l_v for l_v, _ in samples[24000:31200])
    r_energy = sum(r_v * r_v for _, r_v in samples[24000:31200])
    assert l_energy > r_energy

    if FFMPEG_BIN is not None:
        probe_res = subprocess.run(  # noqa: S603
            [FFMPEG_BIN, "-v", "error", "-i", str(out_wav), "-f", "null", "-"],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        assert probe_res.returncode == 0, probe_res.stderr

    # Out-of-bounds cue skips decoding cleanly (never opens missing file)
    from array import array

    from persiancraft.providers.audio.sfx_bus import write_float32_stereo_wav

    bounded_wav = tmp_path / "bounded_bus.wav"
    mix_sfx_bus(
        [
            {"path": cue_wav, "beat_start_ms": 50, "offset_ms": 0, "gain_db": 0.0, "pan": 0.0},
            {"path": tmp_path / "never_opened.wav", "beat_start_ms": 5000, "offset_ms": 0},
        ],
        total_duration_ms=100,
        output_wav=bounded_wav,
    )
    assert bounded_wav.is_file()
    dbl_wav = write_float32_stereo_wav(tmp_path / "dbl.wav", array("d", [0.25, -0.25, 0.5, -0.5]))
    ft_d, ch_d, sr_d, smp_d = _read_float32_wav_samples(dbl_wav)
    assert (ft_d, ch_d, sr_d, len(smp_d)) == (3, 2, 48000, 2)


async def test_sfx_vault_resolves_local_first_blocks_traversal_and_normalizes_48k(
    tmp_path: Path,
) -> None:
    from persiancraft.providers.audio.sfx_vault import DEFAULT_MECHANICAL_PRESETS, SfxVault

    assert {"slide", "click", "burn", "riser", "spin", "pop", "drop", "spring"} <= set(
        DEFAULT_MECHANICAL_PRESETS
    )
    vault_root = tmp_path / "audio_vault"
    local_click = _write_pcm16_sine_wav(vault_root / "sfx" / "click.wav", duration_s=0.1)

    vault = SfxVault(vault_root)
    assert vault.resolve("click", kind="sfx") == local_click.resolve()
    assert vault.resolve("missing_sound", kind="sfx") is None

    for bad_id in ("../secret", "sfx/nested", "bad\\id", "has space", ""):
        with pytest.raises(ValueError):
            vault.resolve(bad_id, kind="sfx")

    if FFMPEG_BIN is None:
        return

    src_wav = _write_pcm16_sine_wav(tmp_path / "raw_sfx.wav", duration_s=0.1)

    class _FakeEl:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        async def generate_sfx(
            self, prompt: str, *, duration_seconds: float | None = 1.5, **_kw: Any
        ) -> bytes:
            self.calls.append({"prompt": prompt, "duration_seconds": duration_seconds})
            return src_wav.read_bytes()

    fake_el = _FakeEl()
    resolved_spring = await vault.resolve_or_generate(
        "spring", duration_s=0.4, elevenlabs=fake_el
    )
    assert resolved_spring.is_file()
    assert len(fake_el.calls) == 1
    assert fake_el.calls[0]["prompt"] == DEFAULT_MECHANICAL_PRESETS["spring"]
    # Second call hits local vault cache without regenerating
    resolved_spring_2 = await vault.resolve_or_generate("spring", elevenlabs=fake_el)
    assert resolved_spring_2 == resolved_spring
    assert len(fake_el.calls) == 1

    # Raw headerless s16le 48kHz mono PCM bytes ingest cleanly without FFmpeg error
    raw_s16le_pcm = struct.pack("<" + "h" * 2400, *([1200, -1200] * 1200))
    pcm_wav = vault.ingest_to_48k_stereo_wav(raw_s16le_pcm, vault_root / "sfx" / "raw_pcm_sfx.wav")
    assert pcm_wav.is_file() and pcm_wav.stat().st_size > 44


async def test_elevenlabs_previous_request_ids_last_three_generate_sfx_and_oauth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from persiancraft.core.domain import AudioConfigSpec
    from persiancraft.core.settings import Settings
    from persiancraft.providers.voice.elevenlabs_rest import ElevenLabsRestVoiceProvider

    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.delenv("PERSIANCRAFT_ELEVENLABS_API_KEY", raising=False)

    token_file = tmp_path / "oauth_tokens.json"
    token_file.write_text(
        json.dumps(
            {
                "access_token": "expired_tok",
                "refresh_token": "refresh_secret_123",
                "obtained_at": int(time.time()) - 4000,
                "expires_in": 3600,
                "token_endpoint": "https://api.elevenlabs.io/v1/oauth/token",
                "client_id": "client_123",
                "resource": "https://api.elevenlabs.io",
            }
        ),
        encoding="utf-8",
    )
    os.chmod(token_file, 0o600)

    settings = Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        elevenlabs_oauth_token_path=token_file,
    )
    provider = ElevenLabsRestVoiceProvider(settings=settings)

    payload = provider.build_tts_payload(
        "تست",
        AudioConfigSpec(model_id="eleven_v4_turbo", voice_id="v1"),
        previous_request_ids=["r1", "r2", "r3", "r4", "r5"],
    )
    assert payload["previous_request_ids"] == ["r3", "r4", "r5"]

    captured: list[dict[str, Any]] = []
    oauth_forms: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/oauth/token"):
            oauth_forms.append(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "access_token": "fresh_oauth_bearer_tok",
                    "refresh_token": "refresh_secret_456",
                    "expires_in": 3600,
                },
            )
        captured.append(
            {
                "path": request.url.path,
                "query": str(request.url.query),
                "auth": request.headers.get("authorization"),
                "body": json.loads(request.content.decode("utf-8")),
            }
        )
        return httpx.Response(200, content=b"ID3_SFX_BYTES")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        sfx_a, sfx_b = await asyncio.gather(
            provider.generate_sfx("metallic spring snap", duration_seconds=0.8, client=client),
            provider.generate_sfx("metallic click", duration_seconds=0.4, client=client),
        )

    assert sfx_a == b"ID3_SFX_BYTES" and sfx_b == b"ID3_SFX_BYTES"
    assert len(oauth_forms) == 1 and "resource=" in oauth_forms[0]
    assert len(captured) == 2
    assert captured[0]["path"] == "/v1/sound-generation"
    assert "mp3_44100_192" in captured[0]["query"]
    assert captured[0]["auth"] == "Bearer fresh_oauth_bearer_tok"
    assert captured[1]["auth"] == "Bearer fresh_oauth_bearer_tok"
    assert captured[0]["body"]["model_id"] == "eleven_text_to_sound_v3"
    saved_tokens = json.loads(token_file.read_text(encoding="utf-8"))
    assert saved_tokens["access_token"] == "fresh_oauth_bearer_tok"
    assert "obtained_at" in saved_tokens and "expires_at" in saved_tokens
    assert (os.stat(token_file).st_mode & 0o777) == 0o600

    # Read-only parent directory must abort BEFORE calling refresh endpoint
    ro_calls = {"refresh": 0}
    token_file.write_text(
        json.dumps(
            {
                "access_token": "",
                "refresh_token": "refresh_secret_123",
                "token_endpoint": "https://api.elevenlabs.io/v1/oauth/token",
            }
        ),
        encoding="utf-8",
    )

    def _ro_handler(request: httpx.Request) -> httpx.Response:
        ro_calls["refresh"] += 1
        return httpx.Response(200, json={"access_token": "x"})

    with monkeypatch.context() as mp:
        mp.setattr(os, "access", lambda *_a: False)
        async with httpx.AsyncClient(transport=httpx.MockTransport(_ro_handler)) as ro_client:
            with pytest.raises(PermissionError, match="not writable"):
                await provider.generate_sfx("snap", client=ro_client)
    assert ro_calls["refresh"] == 0

    # SSRF block on untrusted or loopback/IP token_endpoint
    for bad_endpoint in ("https://127.0.0.1/oauth/token", "https://evil.example/oauth/token"):
        token_file.write_text(
            json.dumps(
                {
                    "access_token": "",
                    "refresh_token": "refresh_secret_123",
                    "token_endpoint": bad_endpoint,
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="Forbidden|IP literals|Untrusted"):
            await provider.generate_sfx("snap")


@pytest.mark.skipif(
    FFMPEG_BIN is None or FFPROBE_BIN is None, reason="ffmpeg/ffprobe required for 3-stem master"
)
def test_master_3stem_50ms_ramps_vocal_pocket_and_alimiter_real_ffmpeg(tmp_path: Path) -> None:
    from persiancraft.core.domain import (
        AudioConfigSpec,
        BeatSpec,
        OverlayLayerSpec,
        OverlayLayerType,
        ProjectMeta,
        ProjectSpecV1,
        TimeWindowMs,
    )
    from persiancraft.providers.audio.master import (
        FfmpegTwoPassAudioMaster,
        parse_loudnorm_pass1_json,
    )
    from persiancraft.providers.audio.sfx_bus import mix_sfx_bus

    assert FFMPEG_BIN is not None
    voice_wav = _write_pcm16_sine_wav(
        tmp_path / "voice.wav", duration_s=1.2, freq_hz=240.0, amp=0.5
    )
    bgm_wav = _write_pcm16_sine_wav(tmp_path / "bgm.wav", duration_s=1.2, freq_hz=440.0, amp=0.25)
    cue_wav = _write_pcm16_sine_wav(tmp_path / "cue.wav", duration_s=0.2, freq_hz=880.0, amp=0.6)
    sfx_wav = mix_sfx_bus(
        [{"path": cue_wav, "beat_start_ms": 200, "offset_ms": 0, "gain_db": -3.0, "pan": 0.25}],
        total_duration_ms=1200,
        output_wav=tmp_path / "sfx_bus.wav",
    )

    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="master_3stem", title="آزمون مستر"),
        audio_config=AudioConfigSpec(bgm_id="ambient", target_lufs=-14.0, post_atempo=1.0),
        custom_overlays=[
            OverlayLayerSpec(
                id="ad-1",
                layer_type=OverlayLayerType.SPONSOR_BANNER,
                time_window=TimeWindowMs(start_ms=200, end_ms=800),
                audio_duck_db=-6.0,
                is_paid_promotion=True,
            )
        ],
        beats=[
            BeatSpec(id="b1", index=0, is_hook=True, display_text="سلام", tts_text="سلام")
        ],
    )
    master = FfmpegTwoPassAudioMaster()
    fg = ";".join(
        master.build_master_filtergraph(spec, has_bgm=True, has_sfx=True, min_duration_s=1.5)
    )
    assert "between(t,0.200,0.800)" in fg and ":eval=frame" in fg
    assert "equalizer=f=3000:t=q:w=1.0:g=-3.0" in fg
    assert "aformat=sample_fmts=fltp:sample_rates=48000:channel_layouts=stereo" in fg
    assert "amix=inputs=3:duration=first:normalize=0:dropout_transition=0" in fg
    assert "alimiter=limit=0.891:attack=5:release=50:level=disabled:latency=1" in fg
    assert fg.index("apad=whole_dur=1.500") < fg.index("amix=")
    assert fg.index("alimiter=limit=0.891") < fg.index("loudnorm=")

    p1_cmd = master.build_pass1_analysis_args(voice_wav, spec, bgm_path=bgm_wav, sfx_path=sfx_wav)
    p1_cmd[0] = FFMPEG_BIN
    p1 = subprocess.run(p1_cmd, capture_output=True, text=True, check=False, timeout=60)  # noqa: S603
    assert p1.returncode == 0, p1.stderr
    measured = parse_loudnorm_pass1_json(p1.stderr)

    out_m4a = tmp_path / "master_3stem.m4a"
    p2_cmd = master.build_master_ffmpeg_args(
        voice_wav,
        out_m4a,
        spec,
        bgm_path=bgm_wav,
        sfx_path=sfx_wav,
        measured_loudnorm=measured,
    )
    p2_cmd[0] = FFMPEG_BIN
    p2 = subprocess.run(p2_cmd, capture_output=True, text=True, check=False, timeout=60)  # noqa: S603
    assert p2.returncode == 0, p2.stderr
    assert out_m4a.is_file() and out_m4a.stat().st_size > 0

    ebur = subprocess.run(  # noqa: S603
        [FFMPEG_BIN, "-i", str(out_m4a), "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert ebur.returncode == 0
    import re

    summary_idx = ebur.stderr.rfind("Summary:")
    summary_text = ebur.stderr[summary_idx:] if summary_idx != -1 else ebur.stderr
    m_i = re.search(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS", summary_text)
    m_tp = re.search(r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS", summary_text)
    assert m_i is not None and -15.5 <= float(m_i.group(1)) <= -12.5, ebur.stderr
    assert m_tp is not None and float(m_tp.group(1)) <= -0.9, ebur.stderr


def test_runner_preserves_sample_rate_and_channels_and_wires_bgm_sfx(tmp_path: Path) -> None:
    from persiancraft.core.domain import (
        AudioConfigSpec,
        BeatSpec,
        ProjectMeta,
        ProjectSpecV1,
        SfxCue,
    )
    from persiancraft.pipeline.runner import (
        PipelineExecutionError,
        _master_live_audio_for_render,
        _normalize_synthesis_output,
    )
    from persiancraft.providers.audio.master import FfmpegTwoPassAudioMaster

    _bytes, _align, _cred, _ext, meta = _normalize_synthesis_output(
        {
            "audio_bytes": b"RIFFDATA",
            "ext": "wav",
            "credits_spent": 5,
            "sample_rate_hz": 44100,
            "channels": 2,
        },
        default_credits=5,
        default_ext="wav",
    )
    assert meta["sample_rate_hz"] == 44100
    assert meta["channels"] == 2

    if FFMPEG_BIN is None:
        return
    assets_root = tmp_path / "assets"
    audio_vault = assets_root / "audio"
    _write_pcm16_sine_wav(audio_vault / "bgm" / "studio_bed.wav", duration_s=0.6, amp=0.2)
    _write_pcm16_sine_wav(audio_vault / "sfx" / "click.wav", duration_s=0.1, amp=0.7)
    voice_wav = _write_pcm16_sine_wav(tmp_path / "voice.wav", duration_s=0.6, amp=0.5)

    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="wire_3stem", title="آزمون سه‌لایه"),
        audio_config=AudioConfigSpec(bgm_id="studio_bed", target_lufs=-14.0, post_atempo=1.2),
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                display_text="سلام",
                tts_text="سلام",
                target_duration_ms=600,
                sfx_cues=[SfxCue(sfx_id="click", offset_ms=100, gain_db=-3.0)],
            )
        ],
    )
    render_dir = tmp_path / "render"
    out_m4a, copy_ok = _master_live_audio_for_render(
        spec,
        [{"audio_path": str(voice_wav)}],
        FfmpegTwoPassAudioMaster(),
        [],
        render_dir,
        render_dir / "master_audio.m4a",
        min_duration_s=1.0,
        assets_root=assets_root,
    )
    assert out_m4a is not None and out_m4a.is_file()
    assert copy_ok is True
    sfx_bus_path = render_dir / "sfx_bus.wav"
    assert sfx_bus_path.is_file()
    # min_duration_s=1.0 (post-atempo) must NOT be divided by atempo=1.2 again!
    _ft, _ch, sfx_sr, sfx_samples = _read_float32_wav_samples(sfx_bus_path)
    assert len(sfx_samples) == sfx_sr  # 1.0s @ 48kHz = 48000 frames

    # Final timed_beats already on post-alignment timeline must NOT be double-divided by atempo
    out_tb, _ = _master_live_audio_for_render(
        spec,
        [{"audio_path": str(voice_wav)}],
        FfmpegTwoPassAudioMaster(),
        [],
        render_dir,
        render_dir / "master_tb.m4a",
        min_duration_s=1.0,
        assets_root=assets_root,
        timed_beats=[{"id": "b1", "start_ms": 500, "end_ms": 1000}],
    )
    assert out_tb is not None and out_tb.is_file()
    _ft2, _ch2, _sr2, tb_samples = _read_float32_wav_samples(sfx_bus_path)
    # 500ms + 100ms offset = 600ms -> frames before 590ms (~28320) are silent!
    assert max(max(abs(l_v), abs(r_v)) for l_v, r_v in tb_samples[:28300]) == 0.0

    bad_bgm_spec = spec.model_copy(
        update={"audio_config": AudioConfigSpec(bgm_id="../escape", target_lufs=-14.0)}
    )
    with pytest.raises(PipelineExecutionError) as err_bgm:
        _master_live_audio_for_render(
            bad_bgm_spec,
            [{"audio_path": str(voice_wav)}],
            FfmpegTwoPassAudioMaster(),
            [],
            render_dir,
            render_dir / "bad.m4a",
            assets_root=assets_root,
        )
    assert err_bgm.value.code == "invalid_audio_asset_id"


def test_g2p_onnx_2graph_runs_mock_encoder_decoder_and_falls_back_cleanly(tmp_path: Path) -> None:
    from persiancraft.providers.persian_nlp.adapters import PersianG2pTinyAdapter

    # Absent files -> explicit pure_python fallback (never claims onnx_2graph without sessions)
    fallback = PersianG2pTinyAdapter(
        encoder_path=tmp_path / "missing_enc.onnx",
        decoder_path=tmp_path / "missing_dec.onnx",
    )
    assert fallback.backend == "pure_python"
    assert fallback.predict_phonemes_onnx("سلام") is None

    enc_path = tmp_path / "g2p_encoder.onnx"
    dec_path = tmp_path / "g2p_decoder.onnx"
    enc_path.write_bytes(b"mock-enc")
    dec_path.write_bytes(b"mock-dec")

    target_bytes = list(b"salam")
    target_ids = [b + 3 for b in target_bytes] + [1]  # ByT5 EOS=1 (</s>)

    class _FakeTensor:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeSess:
        def __init__(self, path: str, **_kw: Any) -> None:
            self.is_enc = "encoder" in path

        def get_inputs(self) -> list[_FakeTensor]:
            return (
                [_FakeTensor("input_ids")]
                if self.is_enc
                else [_FakeTensor("decoder_input_ids"), _FakeTensor("encoder_hidden_states")]
            )

        def run(self, _out: Any, feeds: dict[str, Any]) -> list[Any]:
            if self.is_enc:
                return [[[0.1, 0.2]]]
            dec_ids = feeds["decoder_input_ids"][0]
            step = len(dec_ids) - 1
            if step >= len(target_ids):
                raise AssertionError(f"Decoder invoked past EOS=1 at step {step}")
            next_id = target_ids[step]
            logits = [0.0] * 300
            logits[next_id] = 10.0
            return [[logits]]

    class _FakeOrt:
        class SessionOptions:
            def __init__(self) -> None:
                self.enable_cpu_mem_arena = True
                self.enable_mem_pattern = True
                self.intra_op_num_threads = 0
                self.inter_op_num_threads = 0

        @staticmethod
        def InferenceSession(path: str, **_kw: Any) -> _FakeSess:
            return _FakeSess(path)

    adapter = PersianG2pTinyAdapter(
        encoder_path=enc_path, decoder_path=dec_path, ort_module=_FakeOrt
    )
    assert adapter.backend == "onnx_2graph"
    assert adapter.predict_phonemes_onnx("سلام") == "salam"
    ezafe = adapter.predict_ezafe_candidates("کتابِ من")
    assert ezafe and ezafe[0]["backend"] == "pure_python"


def test_parse_pls_lexicon_extracts_alias_and_phoneme_and_blocks_xxe(tmp_path: Path) -> None:
    from persiancraft.providers.persian_nlp.adapters import parse_pls_lexicon
    from persiancraft.providers.voice.elevenlabs_rest import build_pronunciation_rules_payload

    pls_file = tmp_path / "pronunciation.pls"
    pls_file.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<lexicon version="1.0" xmlns="http://www.w3.org/2005/01/pronunciation-lexicon"
         alphabet="ipa" xml:lang="fa-IR">
  <lexeme>
    <grapheme>PSI</grapheme>
    <alias>پی اس آی</alias>
  </lexeme>
  <lexeme>
    <grapheme>Cavitation</grapheme>
    <phoneme alphabet="ipa">kævɪˈteɪʃən</phoneme>
  </lexeme>
</lexicon>
""",
        encoding="utf-8",
    )
    entries = parse_pls_lexicon(pls_file)
    assert len(entries) == 2
    assert entries[0] == {"term": "PSI", "rule_type": "alias", "replacement": "پی اس آی"}
    assert entries[1] == {
        "term": "Cavitation",
        "rule_type": "phoneme",
        "replacement": "kævɪˈteɪʃən",
        "alphabet": "ipa",
    }
    payload = build_pronunciation_rules_payload("cutaway_terms", entries)
    assert len(payload["rules"]) == 2

    # UTF-16 BOM + prefer="true" sorting
    utf16_pls = """<?xml version="1.0" encoding="UTF-16"?>
<lexicon version="1.0" xmlns="http://www.w3.org/2005/01/pronunciation-lexicon" alphabet="ipa">
  <lexeme>
    <grapheme>RPM</grapheme>
    <alias>آرپی‌ام</alias>
    <alias prefer="true">دور در دقیقه</alias>
  </lexeme>
</lexicon>
""".encode("utf-16")
    utf16_entries = parse_pls_lexicon(utf16_pls)
    assert [e["replacement"] for e in utf16_entries] == ["دور در دقیقه", "آرپی‌ام"]

    xxe_file = tmp_path / "xxe.pls"
    xxe_file.write_text(
        """<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE lexicon [
  <!ENTITY secret SYSTEM "file:///etc/passwd">
]>
<lexicon version="1.0"><lexeme><grapheme>&secret;</grapheme><alias>x</alias></lexeme></lexicon>
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        parse_pls_lexicon(xxe_file)
