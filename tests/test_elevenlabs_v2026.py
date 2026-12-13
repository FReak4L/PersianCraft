"""Comprehensive unit tests for PersianCraft v0.2 late-2026 ElevenLabs suite (zero live calls)."""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from persiancraft.core.domain import AudioBlockSpec, AudioConfigSpec
from persiancraft.core.ledger import (
    ELEVENLABS_DEPRECATED_MODELS,
    estimate_music_credits,
    estimate_scribe_cost_usd,
)
from persiancraft.core.security import SecurityViolationError
from persiancraft.core.settings import Settings
from persiancraft.providers.voice import (
    Ava82mFallbackProvider,
    ElevenLabsDubbingV2Client,
    ElevenLabsMcpVoiceProvider,
    ElevenLabsMusicProvider,
    ElevenLabsRestVoiceProvider,
    ElevenLabsScribeV3Client,
    HumanDeepFilterProvider,
    Kokoro82mEnglishProvider,
    TinyAvaPreviewProvider,
)
from persiancraft.providers.voice.elevenlabs_dubbing import SUPPORTED_DUBBING_LANGS
from persiancraft.providers.voice.elevenlabs_music import (
    DEPRECATED_MUSIC_MODELS,
    DEPRECATED_SFX_MODELS,
    MUSIC_MODEL_ID,
    SFX_MODEL_ID,
)
from persiancraft.providers.voice.elevenlabs_qa_scribe import (
    MAX_SCRIBE_KEYTERMS,
    SCRIBE_MODEL_ID,
    compute_persian_wer,
)
from persiancraft.providers.voice.elevenlabs_rest import (
    DEFAULT_AUDIO_EFFECT_IDS,
    HISTORY_DOWNLOAD_FORMATS,
    IVC_PREP_PRESET,
    LEGACY_DEFAULT_VOICE_IDS,
    LEGACY_VOICE_SUNSET_ISO,
    PRODUCT_CONCURRENCY_LIMITS,
    STEREO_AUDIO_EFFECT_IDS,
    _effects_catalog_cache,
    build_effects_spec,
    build_pronunciation_rules_payload,
    get_product_semaphore,
    is_legacy_voice_id,
    parse_response_telemetry,
    validate_allowed_ips_config,
    validate_elevenlabs_base_url,
    validate_voice_id,
)

# ----------------------------------------------------------------------
# 1. Pre-Dec-31 Legacy Voice Guard, IVC Prep Preset & IP Allowlist
# ----------------------------------------------------------------------


def test_legacy_voice_guard_ivc_preset_and_allowed_ips() -> None:
    assert len(LEGACY_DEFAULT_VOICE_IDS) == 9
    assert LEGACY_VOICE_SUNSET_ISO == "2026-12-31T23:59:59Z"

    for legacy_id in LEGACY_DEFAULT_VOICE_IDS:
        assert is_legacy_voice_id(legacy_id) is True
        with pytest.raises(ValueError, match="2026-12-31"):
            validate_voice_id(legacy_id)
        allowed = validate_voice_id(legacy_id, allow_legacy=True)
        assert allowed["valid"] is True
        assert allowed["is_legacy"] is True
        assert allowed["warning"] is not None
        assert "2026-12-31" in allowed["warning"]

    assert is_legacy_voice_id("voice_ivc_persian_01") is False
    clean = validate_voice_id("voice_ivc_persian_01")
    assert clean == {"valid": True, "is_legacy": False, "warning": None}

    with pytest.raises(ValueError, match="non-empty"):
        validate_voice_id("   ")

    # IVC clean-room prep preset
    assert IVC_PREP_PRESET == {
        "rms_db": -20.0,
        "true_peak_db": -3.0,
        "bitrate_kbps": 192,
        "format": "mp3",
        "sample_rate_hz": 44100,
        "channels": 1,
    }

    # Allowed IPs CIDR validation (IPv4 + IPv6 + deduplication)
    normalized = validate_allowed_ips_config(
        ["203.0.113.10", "198.51.100.0/24", "2001:db8::/32", "203.0.113.10/32"]
    )
    assert normalized == ["203.0.113.10/32", "198.51.100.0/24", "2001:db8::/32"]

    for bad_cidr in ["not-an-ip", "999.0.0.1/24", "10.0.0.0/33", ""]:
        with pytest.raises(ValueError, match="Invalid CIDR/IP"):
            validate_allowed_ips_config([bad_cidr])


# ----------------------------------------------------------------------
# 2. EffectsSpec Catalog (TTL Cache) + Stereo Output Format Guard
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_effects_catalog_ttl_cache_and_stereo_format_guard() -> None:
    assert DEFAULT_AUDIO_EFFECT_IDS == ("phone", "old_radio", "hall", "cafe", "pan")
    assert isinstance(STEREO_AUDIO_EFFECT_IDS, frozenset)
    assert set(STEREO_AUDIO_EFFECT_IDS) == {"hall", "cafe", "pan"}

    provider = ElevenLabsRestVoiceProvider()
    _effects_catalog_cache.clear()
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        assert request.method == "GET"
        assert request.url.path == "/v1/audio-effects/catalog"
        assert request.headers["xi-api-key"] == "test-key"
        return httpx.Response(
            200,
            json={
                "environments": [{"id": "hall", "name": "Concert Hall"}],
                "filter_presets": [{"id": "phone", "name": "Telephone"}],
                "background_noises": [{"id": "cafe", "name": "Cafe Chatter"}],
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        first = await provider.fetch_audio_effects_catalog(api_key="test-key", client=client)
        second = await provider.fetch_audio_effects_catalog(api_key="test-key", client=client)
        refreshed = await provider.fetch_audio_effects_catalog(
            api_key="test-key", force_refresh=True, client=client
        )

    assert len(first) == 3
    assert {item["category"] for item in first} == {
        "environment",
        "filter_preset",
        "background_noise",
    }
    assert second == first
    assert refreshed == first
    assert call_count == 2  # 1st fetch + force_refresh (2nd hit TTL cache)

    # Documented EffectsSpec (audio_effects) builder + stereo auto-switching
    mono_spec = build_effects_spec("phone", intensity=0.6)
    assert mono_spec == {"filter_preset_id": "phone"}
    assert provider.select_output_format(False, 0.0, None, effects_spec=mono_spec) == "pcm_24000"

    hall_spec = provider.build_effects_spec("hall", intensity=0.8)
    assert hall_spec == {"environment_id": "hall", "send_level": 0.8}
    assert (
        provider.select_output_format(False, 0.0, None, effects_spec=hall_spec) == "opus_48000_128"
    )
    assert (
        provider.select_output_format(
            False, 0.0, None, effects_spec=hall_spec, prefer_mp3_stereo=True
        )
        == "mp3_44100_192"
    )

    # Environment with send_level=0 turns reverb off -> mono pcm_24000 stays valid.
    dry_env_spec = {"environment_id": "small_room", "send_level": 0.0}
    assert (
        provider.select_output_format(False, 0.0, None, effects_spec=dry_env_spec) == "pcm_24000"
    )
    # Arbitrary custom environment_id with positive send_level requires stereo.
    wet_env_spec = {"environment_id": "cathedral", "send_level": 0.5}
    assert (
        provider.select_output_format(False, 0.0, None, effects_spec=wet_env_spec)
        == "opus_48000_128"
    )

    pan_spec = build_effects_spec("pan", intensity=0.5, pan=-0.4)
    assert pan_spec == {"pan": pytest.approx(-0.4)}
    assert (
        provider.select_output_format(False, 0.0, None, effects_spec=pan_spec) == "opus_48000_128"
    )

    with pytest.raises(ValueError, match="intensity"):
        build_effects_spec("hall", intensity=1.5)
    with pytest.raises(ValueError, match="pan"):
        build_effects_spec("pan", pan=1.2)


# ----------------------------------------------------------------------
# 3. Zero-Credit History Recovery, Bidirectional Stitching, Pron Dict, WS v4
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_zero_credit_history_recovery() -> None:
    provider = ElevenLabsRestVoiceProvider()

    with pytest.raises(ValueError, match="at least one"):
        await provider.recover_history_audio([], api_key="test-key")

    assert set(HISTORY_DOWNLOAD_FORMATS) == {"default", "wav"}
    with pytest.raises(ValueError, match="Unsupported history download output_format"):
        await provider.recover_history_audio(
            ["hist_001"], api_key="test-key", output_format="mp3_44100_192"
        )

    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            content=b"RIFF_RECOVERED_WAV",
            headers={"content-type": "audio/wav"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await provider.recover_history_audio(
            ["hist_001", "hist_002"],
            api_key="test-key",
            output_format="wav",
            client=client,
        )

    assert captured["path"] == "/v1/history/download"
    assert captured["body"] == {
        "history_item_ids": ["hist_001", "hist_002"],
        "output_format": "wav",
    }
    assert res["audio_bytes"] == b"RIFF_RECOVERED_WAV"
    assert res["content_type"] == "audio/wav"
    assert res["credits_spent"] == 0
    assert res["recovered_ids"] == ["hist_001", "hist_002"]


def test_bidirectional_stitching_and_ws_v4_endpoint_guard() -> None:
    provider = ElevenLabsRestVoiceProvider()

    # v4_turbo supports up to 3 previous & 3 next request IDs + effects_spec
    cfg_v4 = AudioConfigSpec(model_id="eleven_v4_turbo", voice_id="voice_fa_01")
    payload_v4 = provider.build_tts_payload(
        "سلام دنیا",
        cfg_v4,
        previous_request_ids=["p1", "p2", "p3", "p4"],
        next_request_ids=["n1", "n2", "n3", "n4"],
        effects_spec=build_effects_spec("cafe", intensity=0.5),
    )
    assert payload_v4["previous_request_ids"] == ["p2", "p3", "p4"]
    assert payload_v4["next_request_ids"] == ["n1", "n2", "n3"]
    assert payload_v4["audio_effects"] == {"environment_id": "cafe", "send_level": 0.5}
    assert "effects_spec" not in payload_v4

    # eleven_v3 NEVER includes previous_request_ids or next_request_ids
    cfg_v3 = AudioConfigSpec(model_id="eleven_v3", voice_id="voice_fa_01", stability=0.4)
    payload_v3 = provider.build_tts_payload(
        "تست",
        cfg_v3,
        previous_request_ids=["p1"],
        next_request_ids=["n1"],
    )
    assert "previous_request_ids" not in payload_v3
    assert "next_request_ids" not in payload_v3
    assert payload_v3["voice_settings"]["stability"] == 0.5

    # WebSocket v4 MUST route to /v1/text-to-dialogue/stream-input
    ws_v4 = provider.build_websocket_url(
        "voice_fa_01", model_id="eleven_v4_turbo", output_format="pcm_24000"
    )
    assert ws_v4 == (
        "wss://api.elevenlabs.io/v1/text-to-dialogue/stream-input"
        "?model_id=eleven_v4_turbo&output_format=pcm_24000"
    )
    assert "/text-to-speech/" not in ws_v4

    ws_v4_base = provider.build_websocket_url("voice_fa_01", model_id="eleven_v4")
    assert "/v1/text-to-dialogue/stream-input" in ws_v4_base

    # Non-v4 models use /v1/text-to-speech/{voice_id}/stream-input
    ws_v2 = provider.build_websocket_url(
        "voice/01", model_id="eleven_multilingual_v2", output_format="mp3_44100_128"
    )
    assert ws_v2 == (
        "wss://api.elevenlabs.io/v1/text-to-speech/voice%2F01/stream-input"
        "?model_id=eleven_multilingual_v2&output_format=mp3_44100_128"
    )

    # eleven_v4 & eleven_v4_turbo omit 'seed' even when configured; non-v4 models include it.
    for v4_model in ("eleven_v4", "eleven_v4_turbo"):
        p_v4_seed = provider.build_tts_payload(
            "تست", AudioConfigSpec(model_id=v4_model, voice_id="voice_fa_01", seed=42)
        )
        assert "seed" not in p_v4_seed
    p_v2_seed = provider.build_tts_payload(
        "تست",
        AudioConfigSpec(model_id="eleven_multilingual_v2", voice_id="voice_fa_01", seed=42),
    )
    assert p_v2_seed["seed"] == 42


@pytest.mark.asyncio
async def test_pronunciation_dictionary_sync() -> None:
    provider = ElevenLabsRestVoiceProvider()
    entries = [
        {"term": "Claude", "rule_type": "alias", "replacement": "کلود"},
        {"term": "PersianCraft", "rule_type": "phoneme", "replacement": "pɛrʒənkræft"},
    ]
    payload = build_pronunciation_rules_payload("fa_core", entries, description="Persian terms")
    assert payload == {
        "name": "fa_core",
        "description": "Persian terms",
        "rules": [
            {"type": "alias", "string_to_replace": "Claude", "alias": "کلود"},
            {
                "type": "phoneme",
                "string_to_replace": "PersianCraft",
                "phoneme": "pɛrʒənkræft",
                "alphabet": "ipa",
            },
        ],
    }

    with pytest.raises(ValueError, match="Unsupported pronunciation rule_type"):
        build_pronunciation_rules_payload("bad", [{"term": "x", "rule_type": "regex"}])

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/pronunciation-dictionaries/add-from-rules"
        sent = json.loads(request.content.decode("utf-8"))
        assert len(sent["rules"]) == 2
        return httpx.Response(200, json={"id": "dict_123", "version_id": "ver_1"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await provider.sync_pronunciation_dictionary(
            "fa_core", entries, api_key="test-key", client=client
        )

    assert res["id"] == "dict_123"
    assert res["version_id"] == "ver_1"
    assert res["rule_count"] == 2


# ----------------------------------------------------------------------
# 4. Concurrency Semaphores, Telemetry, Synthesize & Capabilities
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrency_semaphores_telemetry_and_synthesize() -> None:
    assert PRODUCT_CONCURRENCY_LIMITS == {"tts": 4, "sfx": 5, "music": 2}
    with pytest.raises(ValueError, match="Unknown ElevenLabs product"):
        get_product_semaphore("unknown")

    # Verify music semaphore strictly caps concurrency at 2
    sem = get_product_semaphore("music")
    assert sem is get_product_semaphore("music")
    active = 0
    peak = 0

    async def _task() -> None:
        nonlocal active, peak
        async with get_product_semaphore("music"):
            active += 1
            peak = max(peak, active)
            await asyncio.sleep(0.02)
            active -= 1

    await asyncio.gather(*(_task() for _ in range(6)))
    assert peak == 2

    # Telemetry parser
    telem = parse_response_telemetry(
        {
            "Character-Cost": "42",
            "Request-Id": "req_xyz",
            "Current-Concurrent-Requests": "2",
            "Maximum-Concurrent-Requests": "4",
        }
    )
    assert telem == {
        "character_cost": 42,
        "request_id": "req_xyz",
        "current_concurrent_requests": 2,
        "maximum_concurrent_requests": 4,
    }

    # Provider manifest capabilities & synthesize with injected client
    provider = ElevenLabsRestVoiceProvider()
    for cap in ("effects_spec", "history_recovery", "ws_v4_dialogue", "legacy_voice_guard"):
        assert cap in provider.manifest.capabilities

    captured: dict[str, Any] = {}
    fake_audio = b"OPUS_STEREO_BYTES"

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            headers={
                "character-cost": "18",
                "request-id": "req_synth_1",
                "current-concurrent-requests": "1",
                "maximum-concurrent-requests": "4",
            },
            json={
                "audio_base64": base64.b64encode(fake_audio).decode("ascii"),
                "alignment": {"characters": list("سلام")},
            },
        )

    block = AudioBlockSpec(
        block_index=0,
        is_hook_block=True,
        beat_ids=["b1"],
        combined_tts_text="سلام دنیا",
        voice_id="voice_infinity_fa",
        model_id="eleven_v4_turbo",
    )
    cfg = AudioConfigSpec(voice_id="voice_infinity_fa", model_id="eleven_v4_turbo")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await provider.synthesize(
            block,
            audio_config=cfg,
            api_key="test-key",
            previous_request_ids=["prev_1"],
            next_request_ids=["next_1"],
            effects_spec=build_effects_spec("hall", intensity=0.7),
            prefer_mp3_stereo=True,
            client=client,
        )

    assert "output_format=mp3_44100_192" in captured["url"]
    assert captured["body"]["previous_request_ids"] == ["prev_1"]
    assert captured["body"]["next_request_ids"] == ["next_1"]
    assert captured["body"]["audio_effects"] == {"environment_id": "hall", "send_level": 0.7}
    assert res["audio_bytes"] == fake_audio
    assert res["output_format"] == "mp3_44100_192"
    assert res["credits_spent"] == 18
    assert res["request_id"] == "req_synth_1"
    assert res["telemetry"]["maximum_concurrent_requests"] == 4

    # Legacy voice blocked during synthesize unless explicitly opted in
    legacy_block = block.model_copy(update={"voice_id": "21m00Tcm4TlvDq8ikWAM"})
    with pytest.raises(ValueError, match="2026-12-31"):
        await provider.synthesize(legacy_block, audio_config=cfg, api_key="test-key")


# ----------------------------------------------------------------------
# 5. ElevenLabsMusicProvider & SFX Vault Harvest Planner
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_music_v25_compose_atomic_vault_and_harvest_planner(tmp_path: Path) -> None:
    assert MUSIC_MODEL_ID == "music_v2_5"
    assert "music_v1" in DEPRECATED_MUSIC_MODELS
    assert SFX_MODEL_ID == "eleven_text_to_sound_v3"
    assert "sound_v2" in DEPRECATED_SFX_MODELS

    provider = ElevenLabsMusicProvider()

    # Deprecated music_v1 rejected
    with pytest.raises(ValueError, match="2027-01-31"):
        provider.build_music_payload("ambient persian santoor", model_id="music_v1")

    # CWE-319: Reject plain http:// ElevenLabs base URLs before sending xi-api-key
    with pytest.raises(ValueError, match="HTTPS"):
        validate_elevenlabs_base_url("http://api.elevenlabs.io")
    insecure_music = ElevenLabsMusicProvider(
        Settings(elevenlabs_base_url="http://api.elevenlabs.io")
    )
    with pytest.raises(ValueError, match="HTTPS"):
        await insecure_music.compose_music("ambient beat", api_key="test-key")

    # Music v2.5 CompositionPlan uses chunks[] and omits mutually exclusive top-level prompt
    plan_payload = provider.build_music_payload(
        "lo-fi persian tar beat", duration_ms=30_000, instrumental=True, glue_loop=True
    )
    assert plan_payload["model_id"] == "music_v2_5"
    assert "prompt" not in plan_payload
    assert "composition_plan" in plan_payload
    assert set(plan_payload["composition_plan"].keys()) == {"chunks"}
    chunk = plan_payload["composition_plan"]["chunks"][0]
    assert "[Glue]" in chunk["text"]
    assert chunk["duration_ms"] == 30_000
    assert chunk["context_adherence"] == "high"
    assert "lo-fi persian tar beat" in chunk["positive_styles"]

    # Prompt mode omits composition_plan (mutually exclusive)
    prompt_payload = provider.build_music_payload(
        "lo-fi persian tar beat",
        duration_ms=30_000,
        instrumental=True,
        glue_loop=True,
        use_composition_plan=False,
    )
    assert "composition_plan" not in prompt_payload
    assert "[Glue]" in prompt_payload["prompt"]
    assert prompt_payload["music_length_ms"] == 30_000
    assert prompt_payload["force_instrumental"] is True

    # Path traversal slug rejected before any network call
    vault_dir = tmp_path / "assets" / "sfx_vault"
    with pytest.raises(ValueError, match="Unsafe vault slug"):
        await provider.compose_music(
            "ambient beat",
            api_key="test-key",
            save_to_vault_dir=vault_dir,
            slug="../escape_me",
        )

    # Mocked compose_music parses documented multipart/mixed response & writes vault atomically
    boundary = "persiancraft_boundary_2026"
    meta_part_json = json.dumps({"title": "Persian Synth Bed", "bpm": 96}).encode("utf-8")
    multipart_body = (
        f"--{boundary}\r\n"
        "Content-Type: application/json\r\n\r\n"
    ).encode() + meta_part_json + (
        f"\r\n--{boundary}\r\n"
        "Content-Type: audio/mpeg\r\n\r\n"
    ).encode() + b"ID3_FAKE_MUSIC_V25" + f"\r\n--{boundary}--\r\n".encode()

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/music/detailed"
        body = json.loads(request.content.decode("utf-8"))
        assert body["model_id"] == "music_v2_5"
        assert "composition_plan" in body and "prompt" not in body
        return httpx.Response(
            200,
            content=multipart_body,
            headers={
                "content-type": f'multipart/mixed; boundary="{boundary}"',
                "request-id": "req_music_1",
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await provider.compose_music(
            "persian synth bed",
            duration_ms=30_000,
            api_key="test-key",
            save_to_vault_dir=vault_dir,
            slug="bed_persian_synth_01",
            client=client,
        )

    assert res["audio_bytes"] == b"ID3_FAKE_MUSIC_V25"
    assert res["content_type"] == "audio/mpeg"
    assert res["composition_metadata"] == {"title": "Persian Synth Bed", "bpm": 96}
    assert res["estimated_credits"] == 500
    assert res["estimated_usd"] == pytest.approx(0.075)
    assert res["audio_path"] is not None and res["audio_path"].is_file()
    assert res["audio_path"].read_bytes() == b"ID3_FAKE_MUSIC_V25"
    assert res["meta_path"] is not None and res["meta_path"].is_file()
    assert list(vault_dir.glob(".tmp_*")) == []

    # Rollback safety: if metadata replace fails, prior audio & meta stay intact (no desync)
    from persiancraft.providers.voice import elevenlabs_music as em_mod

    orig_replace = em_mod.os.replace
    calls = {"count": 0}

    def _failing_second_replace(src: Any, dst: Any) -> None:
        calls["count"] += 1
        if calls["count"] == 2:
            raise OSError("Simulated ENOSPC on meta replace")
        orig_replace(src, dst)

    old_audio_bytes = res["audio_path"].read_bytes()
    old_meta_bytes = res["meta_path"].read_bytes()
    em_mod.os.replace = _failing_second_replace
    try:
        with pytest.raises(OSError, match="ENOSPC"):
            em_mod._atomic_write_pair(
                res["audio_path"], b"NEW_AUDIO_SHOULD_ROLLBACK", res["meta_path"], b"{}"
            )
    finally:
        em_mod.os.replace = orig_replace
    assert res["audio_path"].read_bytes() == old_audio_bytes
    assert res["meta_path"].read_bytes() == old_meta_bytes
    assert list(vault_dir.glob(".tmp_*")) == []

    meta = json.loads(res["meta_path"].read_text(encoding="utf-8"))
    assert meta["slug"] == "bed_persian_synth_01"
    assert meta["model_id"] == "music_v2_5"
    assert meta["glue_loop"] is True

    # Vault harvest planner: <5s manual (40 cr/s) vs auto/>=5s (200 cr) + Music USD ($0.15/min)
    harvest = provider.plan_sfx_vault_harvest(
        sfx_specs=[
            {"slug": "whoosh_fast", "duration_seconds": 1.5},  # 60 cr
            {"slug": "auto_boom"},  # 200 cr (flagged: missing manual duration)
            {"slug": "long_rain", "duration_seconds": 6.0},  # 200 cr (flagged: >=5s)
        ],
        music_specs=[
            {"slug": "bed_60s", "duration_ms": 60_000},  # 1000 cr, $0.15
        ],
    )
    assert harvest["sfx_total_credits"] == 460
    assert harvest["music_total_credits"] == 1000
    assert harvest["total_credits"] == 1460
    assert harvest["music_total_usd"] == pytest.approx(0.15)
    assert len(harvest["optimization_flags"]) == 2
    assert {f["name"] for f in harvest["optimization_flags"]} == {"auto_boom", "long_rain"}
    assert all(f["max_savings_pct"] == 80 for f in harvest["optimization_flags"])

    # Deprecated sound_v2 rejected in harvest planner
    with pytest.raises(ValueError, match="2027-03-01"):
        provider.plan_sfx_vault_harvest([{"slug": "old", "model_id": "sound_v2"}], [])


# ----------------------------------------------------------------------
# 6. Scribe v3 Persian WER, Keyterm Cap & Content Provenance
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_scribe_v3_persian_wer_transcribe_and_provenance() -> None:
    assert SCRIBE_MODEL_ID == "scribe_v3"
    assert MAX_SCRIBE_KEYTERMS == 1000

    # Normalization + audio tag/IPA/punctuation stripping -> exact 0.0 WER
    ref = "[excited] سلام /sælɒːm/، من می‌دانم کتاب فارسی عالی است!"
    hyp = "سلام من مي\u200cدانم كتاب فارسي عالي است"
    exact = compute_persian_wer(ref, hyp)
    assert exact["wer"] == 0.0
    assert exact["substitutions"] == 0
    assert exact["deletions"] == 0
    assert exact["insertions"] == 0
    assert exact["ref_words"] == 7
    assert exact["hyp_words"] == 7

    # Exact Levenshtein S / D / I counts
    # ref: ["یک", "دو", "سه", "چهار"] (4 words)
    # hyp: ["یک", "پنج", "سه", "چهار", "شش"] -> 1 sub (دو->پنج), 1 ins (شش) => 2/4 = 0.5
    diff = compute_persian_wer("یک دو سه چهار", "یک پنج سه چهار شش")
    assert diff["substitutions"] == 1
    assert diff["deletions"] == 0
    assert diff["insertions"] == 1
    assert diff["wer"] == pytest.approx(0.5)

    # Empty reference edge cases
    assert compute_persian_wer("", "")["wer"] == 0.0
    empty_ref = compute_persian_wer("", "سلام دنیا")
    assert empty_ref["wer"] == 1.0
    assert empty_ref["insertions"] == 2

    # Keyterm deduplication & 1000 cap
    client_scribe = ElevenLabsScribeV3Client()
    raw_terms = [f"term_{i}" for i in range(1200)] + ["term_0", "term_1", "  "]
    fields = client_scribe.build_transcribe_fields(language_code="fa", keyterms=raw_terms)
    assert fields["model_id"] == "scribe_v3"
    assert len(fields["keyterms"]) == 1000
    assert fields["keyterms"][0] == "term_0"
    assert fields["keyterms"][-1] == "term_999"

    # Mocked transcribe + verify_content_provenance
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if request.url.path == "/v1/speech-to-text":
            assert b"scribe_v3" in request.content
            return httpx.Response(
                200,
                json={"text": "سلام دنیا", "language_code": "fa"},
                headers={"request-id": "req_scribe_1"},
            )
        if request.url.path == "/v1/content-provenance/watermark":
            return httpx.Response(
                200,
                json={"is_watermarked": True, "confidence": 0.99},
                headers={"request-id": "req_prov_1"},
            )
        raise AssertionError(f"Unexpected path: {request.url.path}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        tr = await client_scribe.transcribe(
            b"RIFF_FAKE_WAV",
            "clip.wav",
            language_code="fa",
            keyterms=["تهران", "کلود"],
            api_key="test-key",
            client=http_client,
        )
        prov = await client_scribe.verify_content_provenance(
            b"ID3_FAKE_MP3",
            "clip.mp3",
            api_key="test-key",
            client=http_client,
        )

    assert seen_paths == ["/v1/speech-to-text", "/v1/content-provenance/watermark"]
    assert tr["text"] == "سلام دنیا"
    assert tr["telemetry"]["request_id"] == "req_scribe_1"
    assert prov["is_watermarked"] is True
    assert prov["telemetry"]["request_id"] == "req_prov_1"


# ----------------------------------------------------------------------
# 7. Dubbing v2 Client & SSRF Webhook Guard
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_dubbing_v2_ssrf_webhook_guard_and_lifecycle() -> None:
    assert isinstance(SUPPORTED_DUBBING_LANGS, frozenset)
    assert set(SUPPORTED_DUBBING_LANGS) == {"fa", "en", "ar", "tr", "de", "fr", "es"}
    dub = ElevenLabsDubbingV2Client()

    # Language validation
    with pytest.raises(ValueError, match="Unsupported source_lang"):
        dub.build_dubbing_fields("zz", "en")
    with pytest.raises(ValueError, match="must differ"):
        dub.build_dubbing_fields("fa", "fa")

    # SSRF webhook blocking
    ssrf_urls = [
        ("http://hooks.example.com/cb", ["93.184.216.34"]),
        ("https://localhost/cb", ["127.0.0.1"]),
        ("https://127.0.0.1/cb", ["127.0.0.1"]),
        ("https://169.254.169.254/latest/meta-data", ["169.254.169.254"]),
        ("https://internal.corp/hook", ["10.0.0.5"]),
        ("https://[::1]/hook", ["::1"]),
    ]
    for bad_url, resolved in ssrf_urls:
        with pytest.raises(SecurityViolationError):
            dub.build_dubbing_fields(
                "fa",
                "en",
                webhook_url=bad_url,
                url_resolver=lambda _h, ips=resolved: ips,
            )

    # Valid public HTTPS webhook passes
    ok_fields = dub.build_dubbing_fields(
        "fa",
        "en",
        name="ep01_dub",
        watermark=False,
        webhook_url="https://hooks.persiancraft.example/dub",
        num_speakers=2,
        url_resolver=lambda _h: ["93.184.216.34"],
    )
    assert ok_fields["webhook_url"] == "https://hooks.persiancraft.example/dub"
    assert ok_fields["num_speakers"] == 2

    # Full Dubbing v2 project lifecycle: create -> add language -> status -> download
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/v1/dubbing/project":
            assert b"dubbing_v2" in request.content
            return httpx.Response(200, json={"project_id": "proj_777", "model_id": "dubbing_v2"})
        if request.method == "POST" and request.url.path == "/v1/dubbing/project/proj_777/language":
            body = json.loads(request.content.decode("utf-8"))
            assert body == {"target_language": "ar", "model_id": "dubbing_v2"}
            return httpx.Response(200, json={"project_id": "proj_777", "target_language": "ar"})
        if request.method == "GET" and request.url.path == "/v1/dubbing/project/proj_777":
            return httpx.Response(200, json={"project_id": "proj_777", "status": "completed"})
        if (
            request.method == "GET"
            and request.url.path == "/v1/dubbing/project/proj_777/language/en/audio"
        ):
            return httpx.Response(
                200, content=b"ID3_DUBBED_EN", headers={"content-type": "audio/mpeg"}
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        created = await dub.create_dubbing_job(
            b"FAKE_MP4",
            "fa",
            "en",
            webhook_url="https://hooks.persiancraft.example/dub",
            api_key="test-key",
            client=http_client,
            url_resolver=lambda _h: ["93.184.216.34"],
        )
        added = await dub.add_target_language(
            "proj_777", "ar", api_key="test-key", client=http_client
        )
        status = await dub.get_dubbing_status("proj_777", api_key="test-key", client=http_client)
        audio = await dub.download_dubbed_audio(
            "proj_777", "en", api_key="test-key", client=http_client
        )

    assert created["project_id"] == "proj_777"
    assert added["target_language"] == "ar"
    assert status["status"] == "completed"
    assert audio["audio_bytes"] == b"ID3_DUBBED_EN"
    assert audio["target_lang"] == "en"


# ----------------------------------------------------------------------
# 8. Ledger Estimators & Package Exports
# ----------------------------------------------------------------------


def test_ledger_music_scribe_estimators_and_voice_exports() -> None:
    assert ELEVENLABS_DEPRECATED_MODELS == {
        "music_v1": "2027-01-31",
        "sound_v2": "2027-03-01",
    }
    assert estimate_music_credits(60.0) == 1000
    assert estimate_music_credits(30.0) == 500
    assert estimate_music_credits(30.0, promo_mult=0.5) == 250
    with pytest.raises(ValueError, match="2027-01-31"):
        estimate_music_credits(30.0, model_id="music_v1")
    with pytest.raises(ValueError, match="strictly positive"):
        estimate_music_credits(0.0)

    assert estimate_scribe_cost_usd(3600.0) == pytest.approx(0.20)
    assert estimate_scribe_cost_usd(1800.0) == pytest.approx(0.10)
    assert estimate_scribe_cost_usd(0.0) == 0.0
    with pytest.raises(ValueError, match="non-negative"):
        estimate_scribe_cost_usd(-1.0)

    # Confirm all existing + new classes exported from persiancraft.providers.voice
    exported = [
        Ava82mFallbackProvider,
        ElevenLabsDubbingV2Client,
        ElevenLabsMcpVoiceProvider,
        ElevenLabsMusicProvider,
        ElevenLabsRestVoiceProvider,
        ElevenLabsScribeV3Client,
        HumanDeepFilterProvider,
        Kokoro82mEnglishProvider,
        TinyAvaPreviewProvider,
    ]
    assert all(cls is not None for cls in exported)
