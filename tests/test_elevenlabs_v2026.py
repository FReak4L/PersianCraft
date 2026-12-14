"""Comprehensive behavioral tests for V7 Wave 3: ElevenLabs Dec-2026 savings & Local CPU DSP."""

from __future__ import annotations

import asyncio
import base64
import importlib
import io
import json
import math
import stat
import struct
import subprocess
import sys
import types
import wave
from pathlib import Path
from typing import Any

import httpx
import pytest

from persiancraft.core.cas import (
    build_semantic_audio_blocks,
    compute_audio_cache_key,
    sanitize_tts_text_for_model,
)
from persiancraft.core.domain import (
    AudioBlockSpec,
    AudioConfigSpec,
    BeatSpec,
    ProjectMeta,
    ProjectSpecV1,
)
from persiancraft.core.ledger import (
    ELEVENLABS_DEPRECATED_MODELS,
    estimate_music_credits,
    estimate_scribe_cost_usd,
    estimate_tts_credits,
)
from persiancraft.providers import voice as voice_pkg
from persiancraft.providers.audio import master as master_mod
from persiancraft.providers.audio import sfx_bus as sfx_bus_mod
from persiancraft.providers.audio import sfx_vault as sfx_vault_mod
from persiancraft.providers.voice import (
    ElevenLabsRestVoiceProvider,
    GeminiFlashTtsProvider,
    HumanDeepFilterProvider,
    SileroVadSegmenter,
    TinyAvaPreviewProvider,
    create_onnx_session_options,
    trim_silence_edges_binary_search,
)
from persiancraft.providers.voice import elevenlabs_rest as rest_mod
from persiancraft.providers.voice.elevenlabs_rest import (
    DEFAULT_AUDIO_EFFECT_IDS,
    HISTORY_DOWNLOAD_FORMATS,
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
    resolve_effective_effects_spec,
    validate_elevenlabs_base_url,
    validate_voice_id,
)
from persiancraft.workers.demucs_sep import (
    DEMUCS_CHANNELS,
    DEMUCS_CHUNK_SAMPLES,
    DEMUCS_SAMPLE_RATE,
    DEMUCS_STEM_ORDER,
    DemucsOnnxSeparator,
    separate_stereo_array,
)

# ----------------------------------------------------------------------
# 1. Pre-Dec-31 Legacy Voice Guard & HTTPS CWE-319 Enforcement
# ----------------------------------------------------------------------


def test_legacy_voice_guard_and_https_cwe319() -> None:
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
    assert validate_voice_id("voice_ivc_persian_01") == {
        "valid": True,
        "is_legacy": False,
        "warning": None,
    }

    with pytest.raises(ValueError, match="non-empty"):
        validate_voice_id("   ")
    with pytest.raises(ValueError, match="HTTPS"):
        validate_elevenlabs_base_url("http://api.elevenlabs.io")


# ----------------------------------------------------------------------
# 2. EffectsSpec Catalog (TTL Cache), Auto EffectsSpec & Stereo Format Guard
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_effects_catalog_ttl_cache_and_auto_stereo_effects_spec() -> None:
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
    assert call_count == 2

    # Module-level EffectsSpec builder + stereo auto-switching
    mono_spec = build_effects_spec("phone", intensity=0.6)
    assert mono_spec == {"filter_preset_id": "phone"}
    assert provider.select_output_format(False, 0.0, None, effects_spec=mono_spec) == "pcm_24000"

    hall_spec = build_effects_spec("hall", intensity=0.8)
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

    dry_env_spec = {"environment_id": "small_room", "send_level": 0.0}
    assert (
        provider.select_output_format(False, 0.0, None, effects_spec=dry_env_spec) == "pcm_24000"
    )

    pan_spec = build_effects_spec("pan", intensity=0.5, pan=-0.4)
    assert pan_spec == {"pan": pytest.approx(-0.4)}
    assert (
        provider.select_output_format(False, 0.0, None, effects_spec=pan_spec) == "opus_48000_128"
    )

    # Auto-derivation from AudioConfigSpec (environment_id & stereo_pan)
    cfg_env = AudioConfigSpec(voice_id="v_fa", environment_id="hall", stereo_pan=-0.25)
    assert resolve_effective_effects_spec(cfg_env) == {
        "environment_id": "hall",
        "send_level": 0.7,
        "pan": -0.25,
    }
    cfg_pan = AudioConfigSpec(voice_id="v_fa", stereo_pan=0.4)
    assert resolve_effective_effects_spec(cfg_pan) == {"pan": 0.4}
    assert resolve_effective_effects_spec(AudioConfigSpec(voice_id="v_fa")) is None

    # Synthesize with effects_spec=None automatically builds audio_effects & forces opus_48000_128.
    captured_reqs: list[tuple[str, dict[str, Any]]] = []

    def synth_handler(request: httpx.Request) -> httpx.Response:
        captured_reqs.append((str(request.url), json.loads(request.content.decode("utf-8"))))
        return httpx.Response(
            200,
            headers={"character-cost": "10", "request-id": "req_fx_1"},
            json={"audio_base64": base64.b64encode(b"OPUS_STEREO").decode("ascii")},
        )

    block = AudioBlockSpec(
        block_index=0,
        is_hook_block=True,
        beat_ids=["b0"],
        combined_tts_text="سلام دنیا",
        voice_id="voice_fa_01",
        model_id="eleven_v4_turbo",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(synth_handler)) as client:
        res_env = await provider.synthesize(
            block, audio_config=cfg_env, api_key="test-key", client=client
        )
        res_pan = await provider.synthesize(
            block, audio_config=cfg_pan, api_key="test-key", client=client
        )

    assert "output_format=opus_48000_128" in captured_reqs[0][0]
    assert "pcm_" not in captured_reqs[0][0]
    assert captured_reqs[0][1]["audio_effects"] == {
        "environment_id": "hall",
        "send_level": 0.7,
        "pan": -0.25,
    }
    assert res_env["output_format"] == "opus_48000_128"

    assert "output_format=opus_48000_128" in captured_reqs[1][0]
    assert captured_reqs[1][1]["audio_effects"] == {"pan": 0.4}
    assert res_pan["output_format"] == "opus_48000_128"

    with pytest.raises(ValueError, match="intensity"):
        build_effects_spec("hall", intensity=1.5)
    with pytest.raises(ValueError, match="pan"):
        build_effects_spec("pan", pan=1.2)


# ----------------------------------------------------------------------
# 3. Zero-Credit History Recovery, Stitching, Pron Dict & Pooled 60s Timeout
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_zero_credit_history_recovery_and_pooled_60s_timeouts() -> None:
    provider = ElevenLabsRestVoiceProvider()

    with pytest.raises(ValueError, match="at least one"):
        await provider.recover_history_audio([], api_key="test-key")

    assert set(HISTORY_DOWNLOAD_FORMATS) == {"default", "wav"}
    with pytest.raises(ValueError, match="Unsupported history download output_format"):
        await provider.recover_history_audio(
            ["hist_001"], api_key="test-key", output_format="mp3_44100_192"
        )

    seen_timeouts: dict[str, dict[str, Any]] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_timeouts[request.url.path] = dict(request.extensions.get("timeout") or {})
        if request.url.path == "/v1/history/download":
            body = json.loads(request.content.decode("utf-8"))
            assert body == {"history_item_ids": ["hist_001", "hist_002"], "output_format": "wav"}
            return httpx.Response(
                200, content=b"RIFF_RECOVERED_WAV", headers={"content-type": "audio/wav"}
            )
        if request.url.path == "/v1/sound-generation":
            assert "output_format=opus_48000_128" in str(request.url)
            body = json.loads(request.content.decode("utf-8"))
            assert body["model_id"] == "eleven_text_to_sound_v3"
            assert body["duration_seconds"] == pytest.approx(1.2)
            return httpx.Response(200, content=b"OggS_OPUS_SFX")
        return httpx.Response(
            200,
            headers={"character-cost": "10", "request-id": "req_t60"},
            json={"audio_base64": base64.b64encode(b"PCM_OK").decode("ascii")},
        )

    # Pooled client has 30s default timeout; every synthesis/SFX/recovery POST MUST override to 60s.
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), timeout=30.0
    ) as pooled_client:
        provider.set_http_client(pooled_client)
        rec = await provider.recover_history_audio(
            ["hist_001", "hist_002"], api_key="test-key", output_format="wav"
        )
        sfx_bytes = await provider.generate_sfx(
            "crisp UI click", duration_seconds=1.2, api_key="test-key"
        )
        block = AudioBlockSpec(
            block_index=0,
            is_hook_block=True,
            beat_ids=["b0"],
            combined_tts_text="سلام دنیا",
            voice_id="voice_fa_01",
            model_id="eleven_v4_turbo",
        )
        await provider.synthesize(
            block,
            audio_config=AudioConfigSpec(voice_id="voice_fa_01", model_id="eleven_v4_turbo"),
            api_key="test-key",
        )

    assert rec["audio_bytes"] == b"RIFF_RECOVERED_WAV"
    assert rec["credits_spent"] == 0
    assert sfx_bytes == b"OggS_OPUS_SFX"
    assert seen_timeouts["/v1/history/download"]["read"] == 60.0
    assert seen_timeouts["/v1/sound-generation"]["read"] == 60.0
    assert seen_timeouts["/v1/text-to-speech/voice_fa_01/with-timestamps"]["read"] == 60.0


def test_bidirectional_stitching_flash_fa_rejection_and_sfx_v3_bounds() -> None:
    provider = ElevenLabsRestVoiceProvider()

    # v4_turbo supports up to 3 previous & 3 next request IDs + effects_spec, omits seed.
    cfg_v4 = AudioConfigSpec(model_id="eleven_v4_turbo", voice_id="voice_fa_01", seed=42)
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
    assert "seed" not in payload_v4

    # eleven_v3 NEVER includes previous_request_ids or next_request_ids; clamps stability.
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

    # Hard-reject eleven_flash_v2_5 on Persian (lang='fa'), allow on lang='en'.
    cfg_flash = AudioConfigSpec(model_id="eleven_flash_v2_5", voice_id="voice_en_01", seed=42)
    with pytest.raises(
        ValueError,
        match=(
            r"eleven_flash_v2_5 does not support Persian \(lang='fa'\); "
            r"use eleven_v4 or eleven_v4_turbo"
        ),
    ):
        provider.build_tts_payload("سلام", cfg_flash, lang="fa")
    en_payload = provider.build_tts_payload("Hello world", cfg_flash, lang="en")
    assert en_payload["model_id"] == "eleven_flash_v2_5"
    assert en_payload["seed"] == 42

    # SFX v3 pins model_id and strictly enforces 0.5 <= duration_seconds < 5.0.
    ok_sfx = provider.build_sfx_payload("subtle whoosh", duration_seconds=0.5)
    assert ok_sfx["model_id"] == "eleven_text_to_sound_v3"
    assert ok_sfx["duration_seconds"] == 0.5
    for bad_dur in (None, 0.0, 0.49, 5.0, 6.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="duration_seconds"):
            provider.build_sfx_payload("boom", duration_seconds=bad_dur)


@pytest.mark.asyncio
async def test_pronunciation_dictionary_sync_and_sfx_pcm_48000_format() -> None:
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

    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if request.url.path == "/v1/pronunciation-dictionaries/add-from-rules":
            sent = json.loads(request.content.decode("utf-8"))
            assert len(sent["rules"]) == 2
            return httpx.Response(200, json={"id": "dict_123", "version_id": "ver_1"})
        return httpx.Response(200, content=b"\x00\x01" * 16)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        res = await provider.sync_pronunciation_dictionary(
            "fa_core", entries, api_key="test-key", client=client
        )
        pcm_sfx = await provider.generate_sfx(
            "tick",
            duration_seconds=0.6,
            output_format="pcm_48000",
            api_key="test-key",
            client=client,
        )

    assert res["id"] == "dict_123"
    assert res["rule_count"] == 2
    assert pcm_sfx == b"\x00\x01" * 16
    assert any("output_format=pcm_48000" in u for u in seen_urls)


# ----------------------------------------------------------------------
# 4. Concurrency Semaphores, Telemetry, Synthesize & TTS CAS Miss Fixes
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_concurrency_semaphores_telemetry_and_synthesize() -> None:
    assert PRODUCT_CONCURRENCY_LIMITS == {"tts": 4, "sfx": 5, "music": 2}
    with pytest.raises(ValueError, match="Unknown ElevenLabs product"):
        get_product_semaphore("unknown")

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

    provider = ElevenLabsRestVoiceProvider()
    for cap in ("effects_spec", "history_recovery", "hybrid_v4_routing", "legacy_voice_guard"):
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
                "history-item-id": "hist_synth_1",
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
    assert res["history_item_id"] == "hist_synth_1"

    legacy_block = block.model_copy(update={"voice_id": "21m00Tcm4TlvDq8ikWAM"})
    with pytest.raises(ValueError, match="2026-12-31"):
        await provider.synthesize(legacy_block, audio_config=cfg, api_key="test-key")


def test_cas_v4_seed_exclusion_sanitized_text_effects_and_hybrid_routing() -> None:
    # 1. Seed is excluded from CAS key on eleven_v4* (API ignores seed), preserved on non-v4.
    for v4_model in ("eleven_v4", "eleven_v4_turbo"):
        k_s1 = compute_audio_cache_key(
            "سلام دنیا", "v1", v4_model, {"stability": 0.45}, "v1", "pcm_24000", "fa", seed=42
        )
        k_s2 = compute_audio_cache_key(
            "سلام دنیا", "v1", v4_model, {"stability": 0.45}, "v1", "pcm_24000", "fa", seed=999
        )
        k_none = compute_audio_cache_key(
            "سلام دنیا", "v1", v4_model, {"stability": 0.45}, "v1", "pcm_24000", "fa", seed=None
        )
        assert k_s1 == k_s2 == k_none

    k_v2_a = compute_audio_cache_key(
        "سلام", "v1", "eleven_multilingual_v2", {}, "v1", "pcm_24000", "fa", seed=42
    )
    k_v2_b = compute_audio_cache_key(
        "سلام", "v1", "eleven_multilingual_v2", {}, "v1", "pcm_24000", "fa", seed=99
    )
    assert k_v2_a != k_v2_b

    # 2. Post-sanitization text hashing avoids false CAS misses on stripped tags / SSML breaks.
    k_raw_tags = compute_audio_cache_key(
        "[a] [b] [c] سلام <break time='0.5s'/> دنیا",
        "v1",
        "eleven_v4_turbo",
        {},
        "v1",
        "pcm_24000",
        "fa",
        seed=None,
    )
    k_clean_tags = compute_audio_cache_key(
        sanitize_tts_text_for_model(
            "[a] [b] [c] سلام <break time='0.5s'/> دنیا", supports_audio_tags=True
        ),
        "v1",
        "eleven_v4_turbo",
        {},
        "v1",
        "pcm_24000",
        "fa",
        seed=None,
    )
    assert k_raw_tags == k_clean_tags

    # 3. Canonical effects_spec (with wire format fixed) and wire output_format separate CAS keys.
    k_pcm_dry = compute_audio_cache_key(
        "سلام", "v1", "eleven_v4_turbo", {}, "v1", "pcm_24000", "fa", seed=None
    )
    k_opus_dry = compute_audio_cache_key(
        "سلام", "v1", "eleven_v4_turbo", {}, "v1", "opus_48000_128", "fa", seed=None
    )
    k_hall_03 = compute_audio_cache_key(
        "سلام",
        "v1",
        "eleven_v4_turbo",
        {},
        "v1",
        "opus_48000_128",
        "fa",
        seed=None,
        effects_spec={"environment_id": "hall", "send_level": 0.3},
    )
    k_hall_07 = compute_audio_cache_key(
        "سلام",
        "v1",
        "eleven_v4_turbo",
        {},
        "v1",
        "opus_48000_128",
        "fa",
        seed=None,
        effects_spec={"environment_id": "hall", "send_level": 0.7},
    )
    assert k_hall_03 != k_hall_07
    assert k_opus_dry != k_hall_07
    assert k_pcm_dry != k_opus_dry

    # Exact validated float precision in effects_spec matches REST wire values (no 4dp rounding).
    k_hall_70001 = compute_audio_cache_key(
        "سلام",
        "v1",
        "eleven_v4_turbo",
        {},
        "v1",
        "opus_48000_128",
        "fa",
        seed=None,
        effects_spec={"environment_id": "hall", "send_level": 0.70001},
    )
    k_hall_70002 = compute_audio_cache_key(
        "سلام",
        "v1",
        "eleven_v4_turbo",
        {},
        "v1",
        "opus_48000_128",
        "fa",
        seed=None,
        effects_spec={"environment_id": "hall", "send_level": 0.70002},
    )
    assert k_hall_70001 != k_hall_70002

    # 4. Hybrid Hook/Body routing: Hook=eleven_v4 (1.0x), Body=eleven_v4_turbo (0.5x) >=40% off.
    beats = [
        BeatSpec(
            id="b0",
            index=0,
            is_hook=True,
            display_text="چرا این ترفند مهم است؟",
            tts_text="چرا این ترفند مهم است؟",
        ),
        *[
            BeatSpec(
                id=f"b{i}",
                index=i,
                is_hook=False,
                display_text=(
                    f"توضیح کامل و دقیق بخش شماره {i} درباره معماری پردازش صدا روی سرور ارزان."
                ),
                tts_text=(
                    f"توضیح کامل و دقیق بخش شماره {i} درباره معماری پردازش صدا روی سرور ارزان."
                ),
            )
            for i in range(1, 6)
        ],
    ]
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="hyb_demo", title="تست هیبرید", lang="fa"),
        beats=beats,
        audio_config=AudioConfigSpec(voice_id="v_fa", model_id="eleven_v4"),
    )
    hyb_blocks = build_semantic_audio_blocks(spec)
    assert hyb_blocks[0].is_hook_block is True
    assert hyb_blocks[0].model_id == "eleven_v4"
    assert all(b.model_id == "eleven_v4_turbo" for b in hyb_blocks[1:])

    full_blocks = build_semantic_audio_blocks(spec, hybrid_hook_body=False)
    assert all(b.model_id == "eleven_v4" for b in full_blocks)

    hyb_cost = sum(estimate_tts_credits(b.combined_tts_text, b.model_id) for b in hyb_blocks)
    full_cost = sum(estimate_tts_credits(b.combined_tts_text, b.model_id) for b in full_blocks)
    savings_pct = (full_cost - hyb_cost) / float(full_cost)
    assert savings_pct >= 0.40


# ----------------------------------------------------------------------
# 5. Local CPU DSP: TinyAva ONNX, Stateful Silero VAD, DeepFilter & Demucs
# ----------------------------------------------------------------------


def test_tiny_ava_synthesize_onnx_and_offline_fallback(tmp_path: Path) -> None:
    provider = TinyAvaPreviewProvider()
    block = AudioBlockSpec(
        block_index=0,
        is_hook_block=True,
        beat_ids=["b0"],
        combined_tts_text="[excited] سلام دنیا تست",
        voice_id="tiny_ava",
        model_id="tiny_ava_v2",
    )

    # 1. Live synthesis without ONNX weights MUST fail (never emit preview silence);
    #    dry_run=True retains timing-only offline fallback without audio_bytes.
    assert provider.can_synthesize_live() is False
    with pytest.raises(RuntimeError, match="unavailable for live synthesis"):
        provider.synthesize(block)

    offline = provider.synthesize(block, dry_run=True)
    assert offline["mode"] == "offline_fallback"
    assert offline["credits_spent"] == 0
    assert offline["sample_rate_hz"] == 24000
    assert offline["audio_bytes"] is None
    assert [w.word for w in offline["word_timeline"].words] == ["سلام", "دنیا", "تست"]
    assert offline["alignment"]["total_duration_ms"] == offline["word_timeline"].total_duration_ms

    # 2. Real mehdi-hf/tiny-ava v2 ONNX input/output contract via mock ORT session.
    seen_feeds: list[dict[str, Any]] = []

    class _FakeSessOpts:
        enable_cpu_mem_arena = True
        enable_mem_pattern = True
        intra_op_num_threads = 4
        inter_op_num_threads = 4

    class _FakeTinyAvaSession:
        def __init__(self, _path: str, *, sess_options: Any = None, providers: Any = None) -> None:
            self.sess_options = sess_options
            self.providers = providers

        def run(self, _out_names: Any, feed: dict[str, Any]) -> list[Any]:
            seen_feeds.append(feed)
            n_toks = len(feed["tokens"][0])
            audio = [[0.0] * 2400]
            durations = [[4.0] * n_toks]
            return [audio, durations]

    fake_ort = types.SimpleNamespace(
        SessionOptions=_FakeSessOpts,
        InferenceSession=_FakeTinyAvaSession,
    )
    model_file = tmp_path / "tiny-ava-v2.onnx"
    model_file.write_bytes(b"FAKE_TINY_AVA")

    res = provider.synthesize(block, model_path=model_file, ort_module=fake_ort)
    assert res["mode"] == "onnx"
    assert res["credits_spent"] == 0
    assert len(seen_feeds) == 1
    feed = seen_feeds[0]
    assert len(feed["tokens"]) == 1 and len(feed["tokens"][0]) > 0
    assert len(feed["stress"]) == 1 and len(feed["stress"][0]) == len(feed["tokens"][0])
    assert len(feed["voice"]) == 1
    assert float(feed["speed"]) == pytest.approx(1.0)
    assert float(feed["pitch_shift"]) == pytest.approx(0.0)
    assert float(feed["pitch_range"]) == pytest.approx(1.0)
    with wave.open(io.BytesIO(res["audio_bytes"]), "rb") as wf:
        assert wf.getframerate() == 24000
        assert wf.getnchannels() == 1
        assert wf.getnframes() == 2400
    assert len(res["word_timeline"].words) == 3
    assert res["word_timeline"].total_duration_ms > 0
    provider.evict()


def test_silero_vad_stateful_onnx_16k_8k_and_close(tmp_path: Path) -> None:
    calls: list[dict[str, Any]] = []

    class _FakeSessOpts:
        enable_cpu_mem_arena = True
        enable_mem_pattern = True
        intra_op_num_threads = 4
        inter_op_num_threads = 4

    class _FakeSileroSession:
        def __init__(self, _path: str, *, sess_options: Any = None, providers: Any = None) -> None:
            self.sess_options = sess_options

        def run(self, _out_names: Any, feed: dict[str, Any]) -> list[Any]:
            x_row = list(feed["input"][0])
            st = feed["state"]
            st_shape = (len(st), len(st[0]), len(st[0][0]))
            st_sum = sum(sum(sum(inner) for inner in mid) for mid in st)
            sr_val = int(feed["sr"])
            calls.append(
                {
                    "input_shape": (len(feed["input"]), len(x_row)),
                    "state_shape": st_shape,
                    "state_sum": float(st_sum),
                    "sr": sr_val,
                }
            )
            ctx_len = 64 if sr_val == 16000 else 32
            frame = x_row[ctx_len:]
            rms = math.sqrt(sum(v * v for v in frame) / max(1, len(frame)))
            prob = [[0.92 if rms > 0.1 else 0.05]]
            next_state = [[[float(v) + 1.0 for v in inner] for inner in mid] for mid in st]
            return [prob, next_state]

    fake_ort = types.SimpleNamespace(
        SessionOptions=_FakeSessOpts,
        InferenceSession=_FakeSileroSession,
    )
    vad_model = tmp_path / "silero_vad.onnx"
    vad_model.write_bytes(b"FAKE_SILERO")
    vad = SileroVadSegmenter(model_path=vad_model, ort_module=fake_ort)
    assert vad.session_options.enable_cpu_mem_arena is False
    assert vad.session_options.enable_mem_pattern is False
    assert vad.session_options.intra_op_num_threads <= 2
    assert vad.session_options.inter_op_num_threads == 1

    # 16 kHz: 512 frame + 64 context = 576, state=[2, 1, 128], sr=16000
    def _pcm_tone(sr: int, chunks_amp: list[tuple[int, float]]) -> bytes:
        vals: list[int] = []
        for n_samples, amp in chunks_amp:
            for i in range(n_samples):
                v = amp * math.sin(2.0 * math.pi * 440.0 * i / sr)
                vals.append(max(-32768, min(32767, round(v * 32767.0))))
        return struct.pack(f"<{len(vals)}h", *vals)

    pcm16k = _pcm_tone(16000, [(3200, 0.0), (3200, 0.5), (3200, 0.0)])
    segs16 = vad.detect_speech_segments(pcm16k, sample_rate=16000, speech_threshold=0.5)
    assert len(segs16) == 1
    assert calls[0]["input_shape"] == (1, 576)
    assert calls[0]["state_shape"] == (2, 1, 128)
    assert calls[0]["sr"] == 16000
    # Verify recurrent state propagated across chunks.
    assert calls[1]["state_sum"] > calls[0]["state_sum"]

    # 8 kHz: 256 frame + 32 context = 288, sr=8000
    calls.clear()
    pcm8k = _pcm_tone(8000, [(1600, 0.0), (1600, 0.5), (1600, 0.0)])
    segs8 = vad.detect_speech_segments(pcm8k, sample_rate=8000, speech_threshold=0.5)
    assert len(segs8) == 1
    assert calls[0]["input_shape"] == (1, 288)
    assert calls[0]["sr"] == 8000

    # Close releases session and falls back cleanly to RMS.
    vad.close()
    assert vad.session is None
    rms_segs = vad.detect_speech_segments(pcm16k, sample_rate=16000, threshold_rms=0.05)
    assert len(rms_segs) == 1


def test_human_deepfilter_denoise_wav_security_and_exec(tmp_path: Path) -> None:
    deep = HumanDeepFilterProvider()
    in_root = tmp_path / "inputs"
    out_root = tmp_path / "outputs"
    in_root.mkdir()
    out_root.mkdir()

    wav_in = in_root / "mic.wav"
    with wave.open(str(wav_in), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(b"\x00\x00" * 480)

    # Path containment rejects traversal and root escape.
    with pytest.raises(ValueError, match="traversal"):
        deep.denoise_wav("../escape.wav", out_root)
    outside = tmp_path / "outside.wav"
    outside.write_bytes(wav_in.read_bytes())
    with pytest.raises(ValueError, match="escapes allowed root"):
        deep.denoise_wav(outside, out_root, allowed_input_root=in_root)

    # Execute fake shell=False deep-filter script and verify flags + output path.
    args_log = tmp_path / "args.txt"
    fake_bin = tmp_path / "deep-filter"
    fake_bin.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$@\" > \"{args_log}\"\n"
        "OUT_DIR=''\n"
        "while [ $# -gt 0 ]; do\n"
        "  case \"$1\" in\n"
        "    -o) OUT_DIR=\"$2\"; shift 2 ;;\n"
        "    -a) shift 2 ;;\n"
        "    -D) shift ;;\n"
        "    *) IN_FILE=\"$1\"; shift ;;\n"
        "  esac\n"
        "done\n"
        "cp \"$IN_FILE\" \"$OUT_DIR/$(basename \"$IN_FILE\")\"\n",
        encoding="utf-8",
    )
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IXUSR)

    out_wav = deep.denoise_wav(
        wav_in,
        out_root / "denoised",
        deepfilter_bin=str(fake_bin),
        allowed_input_root=in_root,
        allowed_output_root=out_root,
    )
    assert out_wav.is_file()
    recorded_args = args_log.read_text(encoding="utf-8").splitlines()
    assert recorded_args[:3] == ["-D", "-a", "18"]
    assert "-o" in recorded_args


def test_demucs_onnx_worker_overlap_add_atomic_wavs_and_cli_help(tmp_path: Path) -> None:
    assert DEMUCS_SAMPLE_RATE == 44100
    assert DEMUCS_CHANNELS == 2
    assert DEMUCS_CHUNK_SAMPLES == 343_980
    assert DEMUCS_STEM_ORDER == ("drums", "bass", "other", "vocals")

    # Build a synthetic 2.5-chunk stereo mix and verify exact Hann overlap-add reconstruction.
    chunk_len = 1024
    total_len = 2500
    left = [
        0.4 * math.sin(2.0 * math.pi * 440.0 * i / float(DEMUCS_SAMPLE_RATE))
        for i in range(total_len)
    ]
    right = [
        0.3 * math.cos(2.0 * math.pi * 660.0 * i / float(DEMUCS_SAMPLE_RATE))
        for i in range(total_len)
    ]
    mix = [left, right]

    class _FakeSessOpts:
        enable_cpu_mem_arena = True
        enable_mem_pattern = True
        intra_op_num_threads = 8
        inter_op_num_threads = 8

    captured_shapes: list[tuple[int, ...]] = []
    captured_opts: list[Any] = []

    class _FakeDemucsSession:
        def __init__(self, _path: str, *, sess_options: Any = None, providers: Any = None) -> None:
            captured_opts.append(sess_options)

        def get_inputs(self) -> list[Any]:
            return [types.SimpleNamespace(name="mix")]

        def run(self, _out: Any, feed: dict[str, Any]) -> list[Any]:
            x = feed["mix"]
            batch_ch = x[0]
            captured_shapes.append((len(x), len(batch_ch), len(batch_ch[0])))
            # Split 60% into vocals [3] and 40% across drums+bass+other [0..2].
            drums = [[0.1 * float(v) for v in ch] for ch in batch_ch]
            bass = [[0.1 * float(v) for v in ch] for ch in batch_ch]
            other = [[0.2 * float(v) for v in ch] for ch in batch_ch]
            vocs = [[0.6 * float(v) for v in ch] for ch in batch_ch]
            return [[ [drums, bass, other, vocs] ]]

    vocals, accomp, chunks = separate_stereo_array(
        mix, _FakeDemucsSession("m"), chunk_samples=chunk_len, overlap=0.25
    )
    assert chunks >= 3
    assert captured_shapes[0] == (1, 2, chunk_len)
    for ch in range(2):
        for i in range(total_len):
            assert abs(float(vocals[ch][i]) - 0.6 * mix[ch][i]) < 1e-5
            assert abs(float(accomp[ch][i]) - 0.4 * mix[ch][i]) < 1e-5

    # Full file separation with atomic vocals.wav / accompaniment.wav writes & path containment.
    in_wav = tmp_path / "song.wav"
    pcm_buf = bytearray(total_len * 4)
    for i in range(total_len):
        struct.pack_into(
            "<hh",
            pcm_buf,
            i * 4,
            round(left[i] * 32767.0),
            round(right[i] * 32767.0),
        )
    with wave.open(str(in_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(bytes(pcm_buf))

    model_file = tmp_path / "htdemucs.onnx"
    model_file.write_bytes(b"FAKE_HTDEMUCS")
    fake_ort = types.SimpleNamespace(
        SessionOptions=_FakeSessOpts,
        InferenceSession=_FakeDemucsSession,
    )
    sep = DemucsOnnxSeparator(
        model_path=model_file,
        ort_module=fake_ort,
        intra_op_num_threads=2,
        chunk_samples=chunk_len,
    )
    cmd = sep.build_subprocess_cmd(in_wav, tmp_path / "stems")
    assert "-m" in cmd and "persiancraft.workers.demucs_sep" in cmd

    out_dir = tmp_path / "stems"
    res = sep.separate_file(
        in_wav, out_dir, allowed_input_root=tmp_path, allowed_output_root=tmp_path
    )
    assert res["ok"] is True
    assert res["onnx_cpu_mem_arena"] is False
    assert captured_opts[-1].enable_cpu_mem_arena is False
    assert captured_opts[-1].enable_mem_pattern is False
    assert captured_opts[-1].intra_op_num_threads == 2
    assert captured_opts[-1].inter_op_num_threads == 1
    assert Path(res["vocals_path"]).is_file()
    assert Path(res["accompaniment_path"]).is_file()
    assert list(out_dir.glob(".*")) == []

    # Path traversal rejected
    with pytest.raises(ValueError, match="traversal"):
        sep.separate_file("../bad.wav", out_dir)

    # Subprocess CLI --help exits 0 cleanly without PyTorch.
    proc = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "persiancraft.workers.demucs_sep", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "--input" in proc.stdout and "--model" in proc.stdout


# ----------------------------------------------------------------------
# 6. Ledger Estimators, Voice Exports & Pillar 1 Dead-Code Pruning Checks
# ----------------------------------------------------------------------


def test_ledger_estimators_voice_exports_and_pruned_dead_code() -> None:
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

    # Confirm exact surviving exports in persiancraft.providers.voice
    assert set(voice_pkg.__all__) == {
        "ElevenLabsRestVoiceProvider",
        "GeminiFlashTtsProvider",
        "HumanDeepFilterProvider",
        "PiperFarsiProvider",
        "SileroVadSegmenter",
        "TinyAvaPreviewProvider",
        "create_onnx_session_options",
        "trim_silence_edges_binary_search",
    }
    for cls in (
        ElevenLabsRestVoiceProvider,
        GeminiFlashTtsProvider,
        HumanDeepFilterProvider,
        SileroVadSegmenter,
        TinyAvaPreviewProvider,
        create_onnx_session_options,
        trim_silence_edges_binary_search,
    ):
        assert cls is not None

    # Confirm deleted modules and zero-caller helpers are gone.
    for deleted_mod in (
        "persiancraft.providers.voice.elevenlabs_dubbing",
        "persiancraft.providers.voice.elevenlabs_music",
        "persiancraft.providers.voice.elevenlabs_mcp",
        "persiancraft.workers.ava82m_tts",
    ):
        with pytest.raises(ModuleNotFoundError):
            importlib.import_module(deleted_mod)

    for removed_rest_sym in (
        "IVC_PREP_PRESET",
        "_clamp_v3_stability",
        "validate_allowed_ips_config",
    ):
        assert not hasattr(rest_mod, removed_rest_sym)
    for removed_method in (
        "build_websocket_url",
        "build_effects_spec",
        "build_pronunciation_rules_payload",
        "build_dialogue_payload",
        "sanity_check_alignment",
    ):
        assert not hasattr(ElevenLabsRestVoiceProvider, removed_method)

    assert not hasattr(sfx_vault_mod, "DEFAULT_MECHANICAL_PRESETS")
    assert not hasattr(sfx_vault_mod.SfxVault, "resolve_or_generate")


# ----------------------------------------------------------------------
# 7. Stage 4 R3-A Remediation Regressions (B1 CAS, M2, M3, M4, m1, m3, m5)
# ----------------------------------------------------------------------


def _make_wav_bytes_custom(
    *,
    fmt_tag: int,
    bits_per_sample: int,
    channels: int = 1,
    sample_rate: int = 24000,
    num_frames: int = 1200,
    subformat_guid: bytes | None = None,
) -> bytes:
    bytes_per_sample = bits_per_sample // 8
    block_align = channels * bytes_per_sample
    byte_rate = sample_rate * block_align
    data_payload = b"\x00" * (num_frames * block_align)
    if fmt_tag == 0xFFFE:
        guid = subformat_guid or (
            b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
        )
        fmt_body = struct.pack(
            "<HHIIHHHHI16s",
            0xFFFE,
            channels,
            sample_rate,
            byte_rate,
            block_align,
            bits_per_sample,
            22,
            bits_per_sample,
            1 if channels == 1 else 3,
            guid,
        )
    else:
        fmt_body = struct.pack(
            "<HHIIHH",
            fmt_tag,
            channels,
            sample_rate,
            byte_rate,
            block_align,
            bits_per_sample,
        )
    riff_body = (
        b"WAVE"
        + b"fmt "
        + struct.pack("<I", len(fmt_body))
        + fmt_body
        + b"data"
        + struct.pack("<I", len(data_payload))
        + data_payload
    )
    return b"RIFF" + struct.pack("<I", len(riff_body)) + riff_body


def test_r3a_b1_cas_rejects_encoded_containers_under_pcm_and_32bit_wav() -> None:
    import shutil as _shutil

    from persiancraft.core import cas as cas_mod

    # Encoded containers MUST be rejected even when output_format="pcm_24000"
    mp3_id3 = b"ID3\x04\x00\x00\x00\x00\x00\x00" + (b"\x11\x22" * 512)
    mp3_bare = b"\xff\xfb\x90\x00" + (b"\x33\x44" * 512)
    ogg_opus = b"OggS\x00\x02" + (b"\x55\x66" * 512)
    flac_stub = b"fLaC\x00\x00\x00\x22" + (b"\x77\x88" * 512)
    for encoded_blob in (mp3_id3, mp3_bare, ogg_opus, flac_stub):
        assert cas_mod.encode_audio_to_flac_bytes(encoded_blob, output_format="pcm_24000") is None

    # _is_integer_pcm_wav restricts integer PCM to {8, 16, 24} bits and excludes 32-bit/float
    wav_16 = _make_wav_bytes_custom(fmt_tag=1, bits_per_sample=16)
    wav_24 = _make_wav_bytes_custom(fmt_tag=1, bits_per_sample=24)
    wav_32_pcm = _make_wav_bytes_custom(fmt_tag=1, bits_per_sample=32)
    wav_32_ext_pcm = _make_wav_bytes_custom(fmt_tag=0xFFFE, bits_per_sample=32)
    wav_32_float = _make_wav_bytes_custom(fmt_tag=3, bits_per_sample=32)
    wav_24_ext_pcm = _make_wav_bytes_custom(fmt_tag=0xFFFE, bits_per_sample=24)

    assert cas_mod._is_integer_pcm_wav(wav_16) is True
    assert cas_mod._is_integer_pcm_wav(wav_24) is True
    assert cas_mod._is_integer_pcm_wav(wav_24_ext_pcm) is True
    assert cas_mod._is_integer_pcm_wav(wav_32_pcm) is False
    assert cas_mod._is_integer_pcm_wav(wav_32_ext_pcm) is False
    assert cas_mod._is_integer_pcm_wav(wav_32_float) is False

    # 32-bit PCM / extensible / float WAVs must never be transcoded (even if pcm_* format passed)
    for bad_wav in (wav_32_pcm, wav_32_ext_pcm, wav_32_float):
        assert cas_mod.encode_audio_to_flac_bytes(bad_wav) is None
        assert cas_mod.encode_audio_to_flac_bytes(bad_wav, output_format="pcm_24000") is None

    # Raw s16le PCM starting with -1 (0xFFFF) MUST still encode cleanly to FLAC
    if _shutil.which("ffmpeg") is not None:
        pcm_neg_ones = struct.pack("<4800h", *([-1] * 4800))
        res_pcm = cas_mod.encode_audio_to_flac_bytes(pcm_neg_ones, output_format="pcm_24000")
        assert res_pcm is not None
        assert res_pcm[0].startswith(b"fLaC") and res_pcm[1] == "flac"


@pytest.mark.asyncio
async def test_r3a_m2_pooled_timeouts_format_parity_and_hybrid_v4_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from persiancraft.core import cas as cas_mod
    from persiancraft.core.settings import Settings

    # 1. Pooled active_client.post() passes explicit timeout=60.0 in OAuth refresh & pron_dict sync
    recorded_timeouts: list[tuple[str, Any]] = []

    class _SpyPooledClient:
        is_closed = False

        async def post(self, url: str, **kwargs: Any) -> httpx.Response:
            recorded_timeouts.append((url, kwargs.get("timeout")))
            req = httpx.Request("POST", url)
            if "oauth" in url:
                return httpx.Response(
                    200,
                    json={"access_token": "tok_new_r3a", "expires_in": 3600},
                    request=req,
                )
            return httpx.Response(
                200, json={"id": "dict_r3a", "version_id": "v1"}, request=req
            )

    tok_file = tmp_path / "oauth_r3a.json"
    tok_file.write_text(
        json.dumps(
            {
                "access_token": "tok_expired",
                "refresh_token": "ref_r3a",
                "expires_at": 1.0,
                "token_endpoint": "https://api.elevenlabs.io/oauth/token",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.delenv("PERSIANCRAFT_ELEVENLABS_API_KEY", raising=False)
    monkeypatch.setattr(Settings, "get_elevenlabs_api_key", lambda _self: None)
    settings = Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        elevenlabs_oauth_token_path=tok_file,
    )
    spy_client: Any = _SpyPooledClient()
    rest = ElevenLabsRestVoiceProvider(settings=settings, http_client=spy_client)
    await rest.sync_pronunciation_dictionary(
        "fa_r3a",
        [{"term": "AI", "rule_type": "alias", "replacement": "ای آی"}],
        client=spy_client,
    )
    assert len(recorded_timeouts) == 2
    assert all(t == 60.0 for _u, t in recorded_timeouts), recorded_timeouts

    # 2. CAS & REST parity: whitespace environment_id, bool pan, explicit mono output_format
    assert rest.select_output_format(False, 0.0, "   ") == "pcm_24000"
    assert cas_mod.select_tts_wire_output_format(0.0, "   ") == "pcm_24000"
    assert rest_mod._effects_spec_requires_stereo({"pan": True}) is False
    assert cas_mod._effects_spec_requires_stereo({"pan": True}) is False
    assert rest.select_output_format(False, 0.0, None, effects_spec={"pan": True}) == "pcm_24000"
    assert (
        rest.select_output_format(False, 0.0, None, output_format="mp3_44100_128")
        == "mp3_44100_128"
    )
    assert (
        cas_mod.select_tts_wire_output_format(0.0, None, explicit_output_format="mp3_44100_128")
        == "mp3_44100_128"
    )
    # Stereo still overrides explicit mono output_format in both CAS and REST
    assert (
        rest.select_output_format(
            False, 0.4, None, prefer_mp3_stereo=True, output_format="mp3_44100_128"
        )
        == "mp3_44100_192"
    )

    # Verify rest.synthesize honors explicit mono output_format on the wire
    seen_urls: list[str] = []

    def _mono_handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "audio_base64": base64.b64encode(b"ID3\x04\x00" + b"\x00" * 16).decode("ascii"),
                "alignment": {},
            },
            headers={"request-id": "req_mono_mp3"},
        )

    block = AudioBlockSpec(
        block_index=0,
        is_hook_block=True,
        beat_ids=["b1"],
        combined_tts_text="سلام",
        voice_id="custom_fa_voice_01",
        model_id="eleven_v4_turbo",
    )
    cfg = AudioConfigSpec(voice_id="custom_fa_voice_01", model_id="eleven_v4_turbo")
    synth_res = await rest.synthesize(
        block,
        audio_config=cfg,
        api_key="test-key",
        output_format="mp3_44100_128",
        transport=httpx.MockTransport(_mono_handler),
    )
    assert synth_res["output_format"] == "mp3_44100_128"
    assert any("output_format=mp3_44100_128" in u for u in seen_urls)

    # 3. hybrid_v4 alias recognized as v4 in build_tts_payload & CAS
    cfg_hyb = AudioConfigSpec(
        voice_id="custom_fa_voice_01",
        model_id="hybrid_v4",
        seed=99,
        clone_strength=0.45,
    )
    hyb_payload = rest.build_tts_payload("[whisper] سلام دنیا", cfg_hyb, lang="fa")
    assert hyb_payload["model_id"] == "eleven_v4_turbo"
    assert "seed" not in hyb_payload
    assert "[whisper]" in hyb_payload["text"]
    assert hyb_payload["voice_settings"]["clone_strength"] == pytest.approx(0.45)
    assert cas_mod.model_supports_audio_tags("hybrid_v4") is True
    k_seed1 = compute_audio_cache_key("سلام", "v1", "hybrid_v4", {}, "v1", "pcm_24000", "fa", 1)
    k_seed2 = compute_audio_cache_key("سلام", "v1", "hybrid_v4", {}, "v1", "pcm_24000", "fa", 2)
    assert k_seed1 == k_seed2


def test_r3a_m3_deepfilter_option_delimiter_and_stale_output_isolation(tmp_path: Path) -> None:
    deep = HumanDeepFilterProvider()
    cmd = deep.build_deepfilter_cmd(Path("-evil.wav"), tmp_path / "out")
    dash_idx = cmd.index("--")
    assert cmd[dash_idx + 1] == "-evil.wav"

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    wav_in = in_dir / "mic.wav"
    with wave.open(str(wav_in), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes(b"\x00\x00" * 480)

    # Pre-seed stale output in out_dir; noop deep-filter must NOT return stale file!
    stale_out = out_dir / "mic.wav"
    stale_out.write_bytes(b"STALE_AUDIO")
    noop_bin = tmp_path / "deep-filter-noop"
    noop_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    noop_bin.chmod(noop_bin.stat().st_mode | stat.S_IXUSR)

    with pytest.raises(RuntimeError, match="produced no valid WAV"):
        deep.denoise_wav(wav_in, out_dir, deepfilter_bin=str(noop_bin))

    # Malformed non-WAV text written by deep-filter MUST be rejected before publishing.
    malformed_bin = tmp_path / "deep-filter-malformed"
    malformed_bin.write_text(
        "#!/bin/sh\n"
        "OUT_DIR=''\n"
        "while [ $# -gt 0 ]; do\n"
        "  case \"$1\" in\n"
        "    -o) OUT_DIR=\"$2\"; shift 2 ;;\n"
        "    -a) shift 2 ;;\n"
        "    -D|--) shift ;;\n"
        "    *) IN_FILE=\"$1\"; shift ;;\n"
        "  esac\n"
        "done\n"
        "printf 'FRESH_DF3_WAV' > \"$OUT_DIR/mic_DeepFilterNet3.wav\"\n",
        encoding="utf-8",
    )
    malformed_bin.chmod(malformed_bin.stat().st_mode | stat.S_IXUSR)
    with pytest.raises(RuntimeError, match="produced no valid WAV"):
        deep.denoise_wav(wav_in, out_dir, deepfilter_bin=str(malformed_bin))
    assert not (out_dir / "mic_DeepFilterNet3.wav").exists()

    # When deep-filter writes a valid <stem>_DeepFilterNet3.wav, it returns the FRESH WAV!
    df3_bin = tmp_path / "deep-filter-df3"
    df3_bin.write_text(
        "#!/bin/sh\n"
        "OUT_DIR=''\n"
        "while [ $# -gt 0 ]; do\n"
        "  case \"$1\" in\n"
        "    -o) OUT_DIR=\"$2\"; shift 2 ;;\n"
        "    -a) shift 2 ;;\n"
        "    -D|--) shift ;;\n"
        "    *) IN_FILE=\"$1\"; shift ;;\n"
        "  esac\n"
        "done\n"
        "cp \"$IN_FILE\" \"$OUT_DIR/mic_DeepFilterNet3.wav\"\n",
        encoding="utf-8",
    )
    df3_bin.chmod(df3_bin.stat().st_mode | stat.S_IXUSR)

    fresh_out = deep.denoise_wav(wav_in, out_dir, deepfilter_bin=str(df3_bin))
    assert fresh_out.name == "mic_DeepFilterNet3.wav"
    assert fresh_out.read_bytes() == wav_in.read_bytes()


def test_r3a_m1_demucs_guards_shape_init_and_option_injection(tmp_path: Path) -> None:
    from persiancraft.workers import demucs_sep as demucs_mod

    # 1. >100 MiB sparse WAV rejected BEFORE reading into RAM
    huge_wav = tmp_path / "huge.wav"
    with huge_wav.open("wb") as fh:
        fh.truncate(100 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="exceeds"):
        demucs_mod._read_wav_44k_stereo_native(huge_wav, None)

    # 2. separate_stereo_array raises RuntimeError (never raw IndexError) on bad ONNX shapes
    mix = [[0.1] * 64, [0.1] * 64]

    class _BadShapeSession:
        def __init__(self, out_val: Any) -> None:
            self._out = out_val

        def run(self, _out: Any, _feed: dict[str, Any]) -> Any:
            return self._out

    bad_outputs: list[Any] = [
        [],
        [[]],  # batch 0
        [[[[[0.0] * 64, [0.0] * 64] for _ in range(3)]]],  # only 3 stems
        [[[[[0.0] * 64] for _ in range(4)]]],  # only 1 channel
        [[[[[0.0] * 10, [0.0] * 10] for _ in range(4)]]],  # time axis < seg_len (64)
    ]
    for bad in bad_outputs:
        with pytest.raises(RuntimeError):
            separate_stereo_array(mix, _BadShapeSession(bad), chunk_samples=64, overlap=0.0)

    # 3. DemucsOnnxSeparator.__init__ validates intra_op_num_threads & overlap
    for bad_threads in (0, 3, -1, True):
        with pytest.raises(ValueError, match="intra_op_num_threads"):
            DemucsOnnxSeparator(intra_op_num_threads=bad_threads)
    for bad_overlap in (-0.1, 0.5, 0.9, float("nan"), True):
        with pytest.raises(ValueError, match="overlap"):
            DemucsOnnxSeparator(overlap=bad_overlap)

    # 4. build_subprocess_cmd uses --flag=<val> so leading-dash paths cannot inject options
    sep = DemucsOnnxSeparator(model_path=Path("-evil_model.onnx"))
    cmd = sep.build_subprocess_cmd(Path("-evil.wav"), Path("-evil_out"))
    assert "--input=-evil.wav" in cmd
    assert "--output-dir=-evil_out" in cmd
    assert "--model=-evil_model.onnx" in cmd
    parsed = demucs_mod._build_parser().parse_args(cmd[3:])
    assert parsed.input == "-evil.wav"
    assert parsed.output_dir == "-evil_out"
    assert parsed.model == "-evil_model.onnx"


def test_r3a_m3_tiny_ava_non_finite_onnx_durations_clamped(tmp_path: Path) -> None:
    model_file = tmp_path / "tiny_ava_nan.onnx"
    model_file.write_bytes(b"FAKE_ONNX")

    class _FakeOpts:
        enable_cpu_mem_arena = True
        enable_mem_pattern = True
        intra_op_num_threads = 4
        inter_op_num_threads = 4

    def _make_nan_session_cls(durs: list[float]) -> type[Any]:
        class _NanSession:
            def __init__(self, *_a: Any, **_kw: Any) -> None:
                self._durs = list(durs)

            def run(self, _out: Any, _feed: dict[str, Any]) -> list[Any]:
                return [[0.0] * 240, self._durs]

        return _NanSession

    for raw_durations in (
        [float("nan"), float("inf"), float("-inf")],  # word-level (3 words)
        [float("nan")] * 12,  # mismatched length -> total_frames branch
    ):
        fake_ort = types.SimpleNamespace(
            SessionOptions=_FakeOpts,
            InferenceSession=_make_nan_session_cls(raw_durations),
        )
        provider = TinyAvaPreviewProvider()
        block = AudioBlockSpec(
            block_index=0,
            is_hook_block=True,
            beat_ids=["b1"],
            combined_tts_text="سلام دنیا تست",
            voice_id="tiny_ava_v2",
            model_id="tiny_ava_v2",
        )
        res = provider.synthesize(block, model_path=model_file, ort_module=fake_ort)
        assert res["mode"] == "onnx"
        assert len(res["word_timeline"].words) == 3
        assert all(w.start_ms >= 0 and w.end_ms >= w.start_ms for w in res["word_timeline"].words)


def test_r3a_m5_settings_removed_elevenlabs_mcp_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from persiancraft.core.settings import Settings

    assert "elevenlabs_mcp_url" not in Settings.model_fields
    assert "elevenlabs_mcp_promo_active" not in Settings.model_fields
    # Legacy env vars are silently ignored thanks to extra="ignore"
    monkeypatch.setenv("PERSIANCRAFT_ELEVENLABS_MCP_URL", "https://api.elevenlabs.io/v1/mcp")
    monkeypatch.setenv("PERSIANCRAFT_ELEVENLABS_MCP_PROMO_ACTIVE", "true")
    s = Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        _env_file=None,  # type: ignore[call-arg]
    )
    assert not hasattr(s, "elevenlabs_mcp_url")
    assert not hasattr(s, "elevenlabs_mcp_promo_active")
    assert not hasattr(sfx_bus_mod, "decode_audio_to_stereo_f32")
    assert not hasattr(master_mod, "build_smart_pacing_filter")


# ----------------------------------------------------------------------
# 8. PR #46 CodeRabbit Track A Regressions (CAS, REST, Demucs, Local DSP)
# ----------------------------------------------------------------------


def test_pr46_cra_cas_upgrade_compat_partial_pcm_frame_and_custom_synth_text() -> None:
    import hashlib

    from persiancraft.core import cas as cas_mod

    # 1. Pre-upgrade CAS key parity for unchanged dry mono requests (effects_spec omitted when None)
    legacy_payload = {
        "v": 1,
        "voice_provider": "elevenlabs_rest",
        "text_norm": "سلام دنیا",
        "voice_id": "v1",
        "model_id": "eleven_v4_turbo",
        "voice_settings": {"stability": 0.45},
        "pronunciation_dict_ver": "v1",
        "output_format": "pcm_24000",
        "lang": "fa",
        "seed": None,
        "context_hash": "",
    }
    legacy_key = hashlib.sha256(
        json.dumps(
            legacy_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()
    upgraded_key = compute_audio_cache_key(
        "سلام دنیا",
        "v1",
        "eleven_v4_turbo",
        {"stability": 0.45},
        "v1",
        "pcm_24000",
        "fa",
        seed=None,
    )
    assert upgraded_key == legacy_key

    # 2. Non-REST / custom synthesizer text preserves distinct keys for literal [ABC]
    k_rest_a = compute_audio_cache_key(
        "Say [ABC] now", "v1", "eleven_multilingual_v2", {}, "v1", "pcm_24000", "en", seed=None
    )
    k_rest_b = compute_audio_cache_key(
        "Say now", "v1", "eleven_multilingual_v2", {}, "v1", "pcm_24000", "en", seed=None
    )
    assert k_rest_a == k_rest_b

    k_custom_a = compute_audio_cache_key(
        "Say [ABC] now",
        "v1",
        "eleven_multilingual_v2",
        {},
        "v1",
        "pcm_24000",
        "en",
        seed=None,
        sanitize_for_rest=False,
    )
    k_custom_b = compute_audio_cache_key(
        "Say now",
        "v1",
        "eleven_multilingual_v2",
        {},
        "v1",
        "pcm_24000",
        "en",
        seed=None,
        sanitize_for_rest=False,
    )
    assert k_custom_a != k_custom_b

    # Non-REST voice_provider also keeps literal text distinct by default
    k_other_a = compute_audio_cache_key(
        "Say [ABC] now",
        "v1",
        "eleven_multilingual_v2",
        {},
        "v1",
        "pcm_24000",
        "en",
        seed=None,
        voice_provider="custom_voice_plugin",
    )
    k_other_b = compute_audio_cache_key(
        "Say now",
        "v1",
        "eleven_multilingual_v2",
        {},
        "v1",
        "pcm_24000",
        "en",
        seed=None,
        voice_provider="custom_voice_plugin",
    )
    assert k_other_a != k_other_b

    # 3. _is_integer_pcm_wav requires >=1 complete PCM frame (rejects partial frames, keeps 1-frame)
    def _wav_with_raw_data(channels: int, bits: int, raw_data: bytes) -> bytes:
        block_align = channels * (bits // 8)
        fmt_body = struct.pack(
            "<HHIIHH", 1, channels, 24000, 24000 * block_align, block_align, bits
        )
        riff_body = (
            b"WAVE"
            + b"fmt "
            + struct.pack("<I", len(fmt_body))
            + fmt_body
            + b"data"
            + struct.pack("<I", len(raw_data))
            + raw_data
        )
        return b"RIFF" + struct.pack("<I", len(riff_body)) + riff_body

    # Mono 16-bit: 1-byte data is incomplete (<2 bytes), 2-byte data is 1 complete frame
    assert cas_mod._is_integer_pcm_wav(_wav_with_raw_data(1, 16, b"\x00")) is False
    assert cas_mod._is_integer_pcm_wav(_wav_with_raw_data(1, 16, b"\x00\x00")) is True
    assert cas_mod._is_integer_pcm_wav(_wav_with_raw_data(1, 16, b"\x00\x00\x00")) is False
    # Stereo 16-bit: 4 bytes = 1 complete frame; 2 or 6 bytes rejected
    assert cas_mod._is_integer_pcm_wav(_wav_with_raw_data(2, 16, b"\x00" * 2)) is False
    assert cas_mod._is_integer_pcm_wav(_wav_with_raw_data(2, 16, b"\x00" * 4)) is True
    assert cas_mod._is_integer_pcm_wav(_wav_with_raw_data(2, 16, b"\x00" * 6)) is False
    # Partial frame WAV rejected by encode_audio_to_flac_bytes
    assert cas_mod.encode_audio_to_flac_bytes(_wav_with_raw_data(1, 16, b"\x00")) is None


@pytest.mark.asyncio
async def test_pr46_cra_elevenlabs_never_confuses_request_id_with_history_item_id() -> None:
    provider = ElevenLabsRestVoiceProvider()

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/history":
            assert request.url.params.get("voice_id") == "voice_fa_01"
            return httpx.Response(
                200,
                json={
                    "history": [
                        {"history_item_id": "hist_other", "request_id": "req_other"},
                        {"history_item_id": "hist_real_42", "request_id": "req_only_42"},
                    ],
                    "has_more": False,
                },
            )
        return httpx.Response(
            200,
            headers={"character-cost": "10", "request-id": "req_only_42"},
            json={"audio_base64": base64.b64encode(b"PCM_DATA").decode("ascii")},
        )

    block = AudioBlockSpec(
        block_index=0,
        is_hook_block=True,
        beat_ids=["b0"],
        combined_tts_text="سلام دنیا",
        voice_id="voice_fa_01",
        model_id="eleven_v4_turbo",
    )
    cfg = AudioConfigSpec(voice_id="voice_fa_01", model_id="eleven_v4_turbo")
    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        res = await provider.synthesize(block, audio_config=cfg, api_key="test-key", client=client)
        assert res["request_id"] == "req_only_42"
        assert res["history_item_id"] == ""

        resolved = await provider.resolve_history_item_id(
            "req_only_42", voice_id="voice_fa_01", api_key="test-key", client=client
        )
        assert resolved == "hist_real_42"

        missing = await provider.resolve_history_item_id(
            "req_not_found", voice_id="voice_fa_01", api_key="test-key", client=client
        )
        assert missing is None


def test_pr46_cra_tiny_ava_tokenizer_no_persian_latin_collision_and_checkpoint_vocab(
    tmp_path: Path,
) -> None:
    seen_feeds: list[dict[str, Any]] = []

    class _FakeOpts:
        enable_cpu_mem_arena = True
        enable_mem_pattern = True
        intra_op_num_threads = 4
        inter_op_num_threads = 4

    class _CaptureSession:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def run(self, _out: Any, feed: dict[str, Any]) -> list[Any]:
            seen_feeds.append(feed)
            return [[0.0] * 480, [4.0] * len(feed["tokens"][0])]

    fake_ort = types.SimpleNamespace(SessionOptions=_FakeOpts, InferenceSession=_CaptureSession)
    model_file = tmp_path / "tiny-ava.onnx"
    model_file.write_bytes(b"FAKE_TINY_AVA")

    # 1. Default collision-free vocabulary separates Persian 'ا' and Latin 'K'
    provider = TinyAvaPreviewProvider()
    for ch in ("ا", "K"):
        blk = AudioBlockSpec(
            block_index=0,
            is_hook_block=True,
            beat_ids=["b0"],
            combined_tts_text=ch,
            voice_id="tiny_ava",
            model_id="tiny_ava_v2",
        )
        provider.synthesize(blk, model_path=model_file, ort_module=fake_ort)
    toks_alef = [int(x) for x in seen_feeds[0]["tokens"][0]]
    toks_latin_k = [int(x) for x in seen_feeds[1]["tokens"][0]]
    assert toks_alef != toks_latin_k
    provider.evict()

    # 2. Companion checkpoint tokenizer.json is loaded and applied to both Persian & Latin text
    seen_feeds.clear()
    tok_json = tmp_path / "tokenizer.json"
    tok_json.write_text(
        json.dumps({"model": {"vocab": {"<unk>": 1, "ا": 301, "K": 402, "س": 305}}}),
        encoding="utf-8",
    )
    provider2 = TinyAvaPreviewProvider()
    for txt in ("اس", "K"):
        blk = AudioBlockSpec(
            block_index=0,
            is_hook_block=True,
            beat_ids=["b0"],
            combined_tts_text=txt,
            voice_id="tiny_ava",
            model_id="tiny_ava_v2",
        )
        provider2.synthesize(blk, model_path=model_file, ort_module=fake_ort)
    assert [int(x) for x in seen_feeds[0]["tokens"][0]] == [301, 305]
    assert [int(x) for x in seen_feeds[1]["tokens"][0]] == [402]
    provider2.evict()


def test_pr46_cra_demucs_atomic_pair_memory_bound_overlap_and_cli_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from persiancraft.workers import demucs_sep as demucs_mod

    # 1. Overlap 0.4999999 round-trips cleanly without ':g' rounding to 0.5
    model_file = tmp_path / "htdemucs.onnx"
    model_file.write_bytes(b"FAKE_HTDEMUCS")
    sep_edge = DemucsOnnxSeparator(model_path=model_file, overlap=0.4999999)
    cmd_edge = sep_edge.build_subprocess_cmd(tmp_path / "in.wav", tmp_path / "out")
    assert "--overlap=0.4999999" in cmd_edge
    parsed_edge = demucs_mod._build_parser().parse_args(cmd_edge[3:])
    assert parsed_edge.overlap == pytest.approx(0.4999999)
    assert DemucsOnnxSeparator(model_path=model_file, overlap=parsed_edge.overlap).overlap < 0.5

    sep_def = DemucsOnnxSeparator(model_path=model_file)
    cmd_def = sep_def.build_subprocess_cmd(tmp_path / "in.wav", tmp_path / "out")
    assert "--overlap=0.25" in cmd_def

    # 2. Direct CLI call with --overlap=0.5 returns exit code 2 and ERROR: on stderr
    rc = demucs_mod.main(
        [
            "--input",
            str(tmp_path / "in.wav"),
            "--output-dir",
            str(tmp_path / "out"),
            "--model",
            str(model_file),
            "--overlap",
            "0.5",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 2
    assert captured.err.startswith("ERROR:")

    # 3. Decoded audio memory cap enforced in separate_stereo_array, native WAV, and FFmpeg stream
    class _DummySession:
        def run(self, *_a: Any) -> Any:
            raise AssertionError("must reject oversized audio before ONNX inference")

    with pytest.raises(ValueError, match="max_decoded_frames"):
        separate_stereo_array(
            [[0.0] * 128, [0.0] * 128],
            _DummySession(),
            chunk_samples=64,
            max_decoded_frames=64,
        )

    # Streaming FFmpeg stdout cap terminates early when decoded stream exceeds frame limit
    fake_mp3 = tmp_path / "long.mp3"
    fake_mp3.write_bytes(b"ID3_FAKE_LONG")
    killed = {"flag": False}

    class _FakeInfiniteStdout:
        def read(self, n: int = 65536) -> bytes:
            return b"\x00" * n

        def close(self) -> None:
            pass

    class _FakeProc:
        stdout = _FakeInfiniteStdout()
        returncode = 0

        def poll(self) -> int | None:
            return -9 if killed["flag"] else None

        def kill(self) -> None:
            killed["flag"] = True

        def wait(self, timeout: float | None = None) -> int:
            return -9 if killed["flag"] else 0

    monkeypatch.setattr(demucs_mod.shutil, "which", lambda _name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(demucs_mod.subprocess, "Popen", lambda *_a, **_kw: _FakeProc())
    with pytest.raises(ValueError, match="max_decoded_frames"):
        demucs_mod._decode_audio_to_44k_stereo_f32(fake_mp3, None, max_decoded_frames=32)
    assert killed["flag"] is True

    # 4. Atomic stem-pair publication leaves previous complete pair untouched on mid-write failure
    in_wav = tmp_path / "pair_in.wav"
    with wave.open(str(in_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(struct.pack("<128h", *([1000, -1000] * 64)))

    class _FakeOpts:
        enable_cpu_mem_arena = True
        enable_mem_pattern = True
        intra_op_num_threads = 2
        inter_op_num_threads = 1

    class _FakePairSession:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def get_inputs(self) -> list[Any]:
            return [types.SimpleNamespace(name="mix")]

        def run(self, _out: Any, feed: dict[str, Any]) -> list[Any]:
            x = feed["mix"][0]
            zeros = [[0.0 for _ in ch] for ch in x]
            return [[[zeros, zeros, zeros, x]]]

    fake_ort = types.SimpleNamespace(SessionOptions=_FakeOpts, InferenceSession=_FakePairSession)
    sep = DemucsOnnxSeparator(model_path=model_file, ort_module=fake_ort, chunk_samples=64)
    out_dir = tmp_path / "atomic_stems"
    res1 = sep.separate_file(in_wav, out_dir)
    manifest_path = Path(res1["manifest_path"])
    first_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    first_vocals_bytes = Path(res1["vocals_path"]).read_bytes()
    first_accomp_bytes = Path(res1["accompaniment_path"]).read_bytes()

    orig_write_wav = demucs_mod._write_stereo_pcm16_wav_atomic
    write_calls = {"n": 0}

    def _fail_second_stem(target: Path, stereo: Any, np_mod: Any) -> Path:
        write_calls["n"] += 1
        if write_calls["n"] == 2:
            raise OSError("ENOSPC simulated on accompaniment.wav")
        return orig_write_wav(target, stereo, np_mod)

    monkeypatch.setattr(demucs_mod, "_write_stereo_pcm16_wav_atomic", _fail_second_stem)
    with pytest.raises(OSError, match="ENOSPC"):
        sep.separate_file(in_wav, out_dir)

    # Previous complete pair & manifest remain intact and zero hidden staging dirs remain!
    assert json.loads(manifest_path.read_text(encoding="utf-8")) == first_manifest
    assert Path(res1["vocals_path"]).read_bytes() == first_vocals_bytes
    assert Path(res1["accompaniment_path"]).read_bytes() == first_accomp_bytes
    assert list(out_dir.glob(".*")) == []


# ----------------------------------------------------------------------
# 9. PR #46 CodeRabbit Round 2 Track A Regressions (CAS, REST, Demucs)
# ----------------------------------------------------------------------


def test_pr46_r2_cas_legacy_dry_mono_lookup_and_exact_pan_precision() -> None:
    import hashlib

    from persiancraft.core.cas import (
        build_semantic_audio_blocks,
        compute_legacy_dry_mono_cache_keys,
        is_compatible_legacy_cas_entry,
    )
    from persiancraft.core.domain import AudioConfigSpec, BeatSpec, ProjectMeta, ProjectSpecV1

    # 1. Exact pan float precision matches REST wire values (no 6dp collision).
    k_pan_1 = compute_audio_cache_key(
        "سلام",
        "v1",
        "eleven_v4_turbo",
        {"stability": 0.45},
        "v1",
        "opus_48000_128",
        "fa",
        seed=None,
        effects_spec={"pan": 0.1000001},
    )
    k_pan_2 = compute_audio_cache_key(
        "سلام",
        "v1",
        "eleven_v4_turbo",
        {"stability": 0.45},
        "v1",
        "opus_48000_128",
        "fa",
        seed=None,
        effects_spec={"pan": 0.1000002},
    )
    assert k_pan_1 != k_pan_2

    # 2. Pre-upgrade dry-mono project (no extensions.output_format -> merge-base hashed "flac").
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="proj_leg", title="Legacy", lang="fa"),
        audio_config=AudioConfigSpec(
            voice_provider="elevenlabs_rest",
            voice_id="v_fa_leg",
            model_id="eleven_v4_turbo",
            stability=0.45,
            similarity_boost=0.75,
        ),
        beats=[
            BeatSpec(
                id="b0",
                index=0,
                is_hook=True,
                display_text="سلام دنیا",
                tts_text="سلام دنیا",
                target_duration_ms=2000,
            ),
            BeatSpec(
                id="b1",
                index=1,
                is_hook=False,
                display_text="ادامه متن",
                tts_text="ادامه متن",
                target_duration_ms=2000,
            ),
        ],
    )
    blocks = build_semantic_audio_blocks(spec)
    legacy_map = compute_legacy_dry_mono_cache_keys(spec, blocks)
    assert len(legacy_map) == len(blocks)

    # Compute exact merge-base (07942f6) hook key with output_format="flac".
    base_payload = {
        "v": 1,
        "voice_provider": "elevenlabs_rest",
        "text_norm": blocks[0].combined_tts_text,
        "voice_id": "v_fa_leg",
        "model_id": "eleven_v4_turbo",
        "voice_settings": {
            "stability": 0.45,
            "similarity_boost": 0.75,
            "stereo_pan": 0.0,
            "environment_id": None,
        },
        "pronunciation_dict_ver": spec.audio_config.pronunciation_dict_version,
        "output_format": "flac",
        "lang": "fa",
        "seed": None,
        "context_hash": "",
    }
    expected_legacy_key = hashlib.sha256(
        json.dumps(
            base_payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()
    assert expected_legacy_key in legacy_map[blocks[0].cache_key]
    assert blocks[0].cache_key != expected_legacy_key

    # Compatible metadata is accepted; changed model, effects, or format are rejected.
    good_entry = {
        "key": expected_legacy_key,
        "audio_path": "cas/a.flac",
        "meta": {
            "provider": "elevenlabs_rest",
            "model_id": "eleven_v4_turbo",
            "voice_id": "v_fa_leg",
            "output_format": "pcm_24000",
        },
    }
    assert is_compatible_legacy_cas_entry(
        good_entry, blocks[0], expected_provider="elevenlabs_rest"
    )
    assert not is_compatible_legacy_cas_entry(
        {**good_entry, "meta": {**good_entry["meta"], "model_id": "eleven_v3"}},
        blocks[0],
        expected_provider="elevenlabs_rest",
    )
    assert not is_compatible_legacy_cas_entry(
        {**good_entry, "meta": {**good_entry["meta"], "effects_spec": {"effect_id": "phone"}}},
        blocks[0],
        expected_provider="elevenlabs_rest",
    )
    assert not is_compatible_legacy_cas_entry(
        {
            **good_entry,
            "audio_path": "cas/a.mp3",
            "meta": {**good_entry["meta"], "output_format": "mp3_44100_128"},
        },
        blocks[0],
        expected_provider="elevenlabs_rest",
    )


@pytest.mark.asyncio
async def test_pr46_r2_elevenlabs_resolve_history_paginates_and_guards_truncation() -> None:
    from persiancraft.providers.voice.elevenlabs_rest import HistoryLookupIncompleteError

    provider = ElevenLabsRestVoiceProvider()
    seen_cursors: list[str | None] = []

    def _paginated_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/history"
        cursor = request.url.params.get("start_after_history_item_id")
        seen_cursors.append(cursor)
        if cursor is None:
            return httpx.Response(
                200,
                json={
                    "history": [
                        {"history_item_id": f"h_p1_{i}", "request_id": f"r_p1_{i}"}
                        for i in range(60)
                    ],
                    "last_history_item_id": "h_p1_59",
                    "has_more": True,
                },
            )
        if cursor == "h_p1_59":
            return httpx.Response(
                200,
                json={
                    "history": [
                        {"history_item_id": f"h_p2_{i}", "request_id": f"r_p2_{i}"}
                        for i in range(60)
                    ],
                    "last_history_item_id": "h_p2_59",
                    "has_more": True,
                },
            )
        assert cursor == "h_p2_59"
        return httpx.Response(
            200,
            json={
                "history": [
                    {"history_item_id": "h_p3_target", "request_id": "req_deep_121"},
                ],
                "last_history_item_id": "h_p3_target",
                "has_more": False,
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_paginated_handler)) as client:
        found = await provider.resolve_history_item_id(
            "req_deep_121", voice_id="v1", api_key="test-key", page_size=60, client=client
        )
        assert found == "h_p3_target"
        assert seen_cursors == [None, "h_p1_59", "h_p2_59"]

        # Exhausted history (has_more=False) returns None cleanly.
        seen_cursors.clear()
        not_found = await provider.resolve_history_item_id(
            "req_absent", voice_id="v1", api_key="test-key", page_size=60, client=client
        )
        assert not_found is None
        assert seen_cursors == [None, "h_p1_59", "h_p2_59"]

        # Truncated pagination (max_pages reached while has_more=True) raises loud error!
        with pytest.raises(HistoryLookupIncompleteError, match="max_pages"):
            await provider.resolve_history_item_id(
                "req_deep_121",
                voice_id="v1",
                api_key="test-key",
                page_size=60,
                max_pages=2,
                client=client,
            )

    # Cyclic / missing cursor while has_more=True also raises HistoryLookupIncompleteError.
    def _cyclic_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "history": [{"history_item_id": "h_loop", "request_id": "r_other"}],
                "last_history_item_id": "h_loop",
                "has_more": True,
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_cyclic_handler)) as client:
        with pytest.raises(HistoryLookupIncompleteError, match="stalled"):
            await provider.resolve_history_item_id(
                "req_target", voice_id="v1", api_key="test-key", client=client
            )


def test_pr46_r2_demucs_disjoint_zero_overlap_cli_flags_precheck_empty_wav_and_ffmpeg_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import struct
    import wave

    from persiancraft.workers import demucs_sep as demucs_mod

    # 1. Zero-overlap tail stays strictly disjoint on hop grid: total=9, chunk=8, hop=8 -> [0, 8].
    assert demucs_mod._compute_chunk_starts(9, 8, 8) == [0, 8]

    class _RecordChunkSession:
        def __init__(self) -> None:
            self.seen_inputs: list[list[float]] = []

        def get_inputs(self) -> list[Any]:
            return [types.SimpleNamespace(name="mix")]

        def run(self, _out: Any, feed: dict[str, Any]) -> list[Any]:
            x = feed["mix"]
            left = [float(v) for v in x[0][0]]
            self.seen_inputs.append(left)
            zeros = [[0.0] * len(left), [0.0] * len(left)]
            vocals = [list(left), [float(v) for v in x[0][1]]]
            return [[[zeros, zeros, zeros, vocals]]]

    ramp = [0.05 * (i + 1) for i in range(9)]
    for disable_np in (False, True):
        sess = _RecordChunkSession()
        if disable_np:
            monkeypatch.setattr(demucs_mod, "_try_import_numpy", lambda: None)
        else:
            monkeypatch.undo()
        voc, _acc, chunks = separate_stereo_array(
            [ramp, ramp], sess, chunk_samples=8, overlap=0.0, max_decoded_frames=32
        )
        assert chunks == 2
        assert len(sess.seen_inputs) == 2
        # Chunk 0 saw frames 0..7; chunk 1 saw ONLY frame 8 padded with 7 zeros (no overlap!).
        assert sess.seen_inputs[0] == pytest.approx(ramp[:8], abs=1e-6)
        assert sess.seen_inputs[1] == pytest.approx([ramp[8]] + [0.0] * 7, abs=1e-6)
        out_l = [float(v) for v in voc[0]]
        assert len(out_l) == 9
        assert out_l == pytest.approx(ramp, abs=1e-6)

    # 2. build_subprocess_cmd propagates --chunk-samples and --max-decoded-frames; CLI enforces it.
    model_file = tmp_path / "htdemucs.onnx"
    model_file.write_bytes(b"FAKE_DEMUCS")
    sep_cfg = DemucsOnnxSeparator(
        model_path=model_file,
        chunk_samples=128,
        overlap=0.0,
        max_decoded_frames=64,
    )
    cmd = sep_cfg.build_subprocess_cmd(tmp_path / "in.wav", tmp_path / "out")
    parsed = demucs_mod._build_parser().parse_args(cmd[3:])
    assert parsed.chunk_samples == 128
    assert parsed.max_decoded_frames == 64

    wav_65 = tmp_path / "frames65.wav"
    with wave.open(str(wav_65), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(struct.pack("<130h", *([100, -100] * 65)))

    class _FakeOpts:
        enable_cpu_mem_arena = True
        enable_mem_pattern = True
        intra_op_num_threads = 2
        inter_op_num_threads = 1

    class _DummySess:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def get_inputs(self) -> list[Any]:
            return [types.SimpleNamespace(name="mix")]

        def run(self, _out: Any, feed: dict[str, Any]) -> list[Any]:
            x = feed["mix"][0]
            zeros = [[0.0 for _ in ch] for ch in x]
            return [[[zeros, zeros, zeros, x]]]

    fake_ort = types.SimpleNamespace(SessionOptions=_FakeOpts, InferenceSession=_DummySess)
    monkeypatch.setattr(demucs_mod.importlib, "import_module", lambda _name: fake_ort)
    rc_cap = demucs_mod.main(
        [
            f"--input={wav_65}",
            f"--output-dir={tmp_path / 'cap_out'}",
            f"--model={model_file}",
            "--chunk-samples=128",
            "--max-decoded-frames=64",
        ]
    )
    assert rc_cap == 2

    # 3. Pre-conversion frame-cap check rejects oversized sequence BEFORE allocating/iterating.
    class _ExplodingChannel:
        def __len__(self) -> int:
            return 100

        def __iter__(self) -> Any:
            raise AssertionError("must reject oversized sized input before converting")

    with pytest.raises(ValueError, match="max_decoded_frames"):
        separate_stereo_array(
            [_ExplodingChannel(), _ExplodingChannel()],
            _DummySess(),
            chunk_samples=32,
            max_decoded_frames=64,
        )

    # 4. Zero-frame WAV is rejected before publishing or overwriting an existing valid manifest.
    out_dir = tmp_path / "reuse_out"
    sep_live = DemucsOnnxSeparator(
        model_path=model_file, ort_module=fake_ort, chunk_samples=64, max_decoded_frames=256
    )
    res_good = sep_live.separate_file(wav_65, out_dir)
    good_manifest = json.loads(Path(res_good["manifest_path"]).read_text(encoding="utf-8"))

    empty_wav = tmp_path / "empty.wav"
    with wave.open(str(empty_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(44100)
        wf.writeframes(b"")

    with pytest.raises(ValueError, match="zero frames"):
        sep_live.separate_file(empty_wav, out_dir)
    assert json.loads(Path(res_good["manifest_path"]).read_text(encoding="utf-8")) == good_manifest

    # 5. Native >100 MiB read-limit error falls back to bounded FFmpeg streaming decode.
    ffmpeg_called = {"n": 0}
    sample_f32 = struct.pack("<4f", 0.25, -0.25, 0.5, -0.5)

    class _FakeStreamStdout:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload
            self._sent = False

        def read(self, _n: int = -1) -> bytes:
            if self._sent:
                return b""
            self._sent = True
            return self._payload

        def close(self) -> None:
            pass

    class _FakeFFmpegProc:
        def __init__(self) -> None:
            self.stdout = _FakeStreamStdout(sample_f32)
            self.returncode = 0

        def wait(self, timeout: float | None = None) -> int:
            return 0

        def poll(self) -> int:
            return 0

        def kill(self) -> None:
            pass

    monkeypatch.setattr(
        demucs_mod,
        "_read_wav_44k_stereo_native",
        lambda *_a, **_kw: (_ for _ in ()).throw(
            ValueError("WAV file 'big.wav' exceeds 104857600-byte native read limit")
        ),
    )
    monkeypatch.setattr(demucs_mod.shutil, "which", lambda _name: "/usr/bin/ffmpeg")

    def _fake_popen(*_a: Any, **_kw: Any) -> _FakeFFmpegProc:
        ffmpeg_called["n"] += 1
        return _FakeFFmpegProc()

    monkeypatch.setattr(demucs_mod.subprocess, "Popen", _fake_popen)
    decoded = demucs_mod._decode_audio_to_44k_stereo_f32(wav_65, None, max_decoded_frames=64)
    assert ffmpeg_called["n"] == 1
    assert len(decoded) == 2 and len(decoded[0]) == 2
    assert decoded[0] == pytest.approx([0.25, 0.5], abs=1e-6)
    assert decoded[1] == pytest.approx([-0.25, -0.5], abs=1e-6)


@pytest.mark.asyncio
async def test_pr46_r3_resolve_history_item_id_fails_closed_on_http_error_or_missing_has_more() -> (
    None
):
    from persiancraft.providers.voice.elevenlabs_rest import HistoryLookupIncompleteError

    provider = ElevenLabsRestVoiceProvider()

    # 1. HTTP 503 raises HistoryLookupIncompleteError (not raw HTTPStatusError, never None)
    def _http_503(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, text="Service Unavailable")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_http_503)) as client:
        with pytest.raises(HistoryLookupIncompleteError, match="503"):
            await provider.resolve_history_item_id(
                "req_503", voice_id="voice_fa_01", api_key="test-key", client=client
            )

    # 2. Malformed JSON raises HistoryLookupIncompleteError
    def _bad_json(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"{not-json")

    async with httpx.AsyncClient(transport=httpx.MockTransport(_bad_json)) as client:
        with pytest.raises(HistoryLookupIncompleteError, match="JSON|failed"):
            await provider.resolve_history_item_id(
                "req_bad_json", voice_id="voice_fa_01", api_key="test-key", client=client
            )

    # 3. Missing or non-bool has_more fails closed instead of returning None
    for body in (
        {"history": []},
        {"history": [], "has_more": None},
        {"history": [], "has_more": "false"},
    ):

        def _missing_has_more(
            _request: httpx.Request, payload: dict[str, Any] = body
        ) -> httpx.Response:
            return httpx.Response(200, json=payload)

        async with httpx.AsyncClient(transport=httpx.MockTransport(_missing_has_more)) as client:
            with pytest.raises(HistoryLookupIncompleteError, match="has_more"):
                await provider.resolve_history_item_id(
                    "req_missing", voice_id="voice_fa_01", api_key="test-key", client=client
                )

    # 4. Matching request_id row without usable string history_item_id fails closed
    for bad_hid in ("", 123, None):

        def _unresolved_row(
            _request: httpx.Request, bad_val: Any = bad_hid
        ) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "history": [{"request_id": "req_empty_hid", "history_item_id": bad_val}],
                    "has_more": False,
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(_unresolved_row)) as client:
            with pytest.raises(HistoryLookupIncompleteError, match="usable history_item_id"):
                await provider.resolve_history_item_id(
                    "req_empty_hid", voice_id="voice_fa_01", api_key="test-key", client=client
                )

    # 5. Auth header / OAuth failure (even HTTP 404) classifies as HistoryLookupIncompleteError
    async def _broken_auth(*_a: Any, **_kw: Any) -> dict[str, str]:
        req = httpx.Request("POST", "https://api.elevenlabs.io/oauth/token")
        resp = httpx.Response(404, request=req, text="OAuth endpoint not found")
        raise httpx.HTTPStatusError("404 Not Found", request=req, response=resp)

    orig_build_auth = provider._build_auth_headers
    provider._build_auth_headers = _broken_auth  # type: ignore[method-assign]
    try:
        with pytest.raises(HistoryLookupIncompleteError, match="authentication failed"):
            await provider.resolve_history_item_id("req_auth_503", voice_id="voice_fa_01")
        with pytest.raises(HistoryLookupIncompleteError, match="authentication failed"):
            await provider.recover_history_audio(["hist_auth_404"])
    finally:
        provider._build_auth_headers = orig_build_auth  # type: ignore[method-assign]


def test_pr46_r3_legacy_cas_key_uses_original_block_text_and_validates_exact_int_meta(
    tmp_path: Path,
) -> None:
    import hashlib

    from persiancraft.core.cas import (
        _compute_legacy_flac_block_key,
        build_semantic_audio_blocks,
        compute_legacy_dry_mono_cache_keys,
        is_compatible_legacy_cas_entry,
    )
    from persiancraft.core.domain import BeatSpec, ProjectMeta, ProjectSpecV1

    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="proj_r3_cas", title="R3 Legacy CAS Check"),
        beats=[
            BeatSpec(id="b0", index=0, tts_text="[whispers] سلام دنیا", display_text="سلام"),
            BeatSpec(id="b1", index=1, tts_text="[calm] بخش اول", display_text="اول"),
            BeatSpec(id="b2", index=2, tts_text="بخش دوم", display_text="دوم"),
            BeatSpec(id="b3", index=3, tts_text="بخش سوم", display_text="سوم"),
            BeatSpec(id="b4", index=4, tts_text="بخش چهارم", display_text="چهارم"),
        ],
        audio_config=AudioConfigSpec(
            voice_id="voice_fa_01",
            model_id="eleven_multilingual_v2",
            voice_provider="elevenlabs_rest",
        ),
    )
    blocks = build_semantic_audio_blocks(
        spec, max_body_beats_per_block=2, stitch_body_context=True
    )
    assert len(blocks) == 3  # Hook + 2 Body blocks

    legacy_map = compute_legacy_dry_mono_cache_keys(
        spec, blocks, stitch_body_context=True, sanitize_for_rest=True
    )
    voice_settings = {
        "stability": spec.audio_config.stability,
        "similarity_boost": spec.audio_config.similarity_boost,
        "stereo_pan": spec.audio_config.stereo_pan,
        "environment_id": spec.audio_config.environment_id,
        "clone_strength": spec.audio_config.clone_strength,
    }
    # Hook block merge-base key hashed block.combined_tts_text BEFORE inline tag stripping
    expected_hook_orig = _compute_legacy_flac_block_key(
        text_norm=blocks[0].combined_tts_text,
        voice_id=blocks[0].voice_id,
        model_id=blocks[0].model_id,
        voice_settings=voice_settings,
        pronunciation_dict_ver=spec.audio_config.pronunciation_dict_version,
        lang=spec.project_meta.lang,
        seed=spec.audio_config.seed,
        context_hash="",
        voice_provider=spec.audio_config.voice_provider,
    )
    assert expected_hook_orig in legacy_map[blocks[0].cache_key]

    # Second Body block stitched chain hashes previous Body block's ORIGINAL legacy key
    expected_b1_orig = _compute_legacy_flac_block_key(
        text_norm=blocks[1].combined_tts_text,
        voice_id=blocks[1].voice_id,
        model_id=blocks[1].model_id,
        voice_settings=voice_settings,
        pronunciation_dict_ver=spec.audio_config.pronunciation_dict_version,
        lang=spec.project_meta.lang,
        seed=spec.audio_config.seed,
        context_hash="",
        voice_provider=spec.audio_config.voice_provider,
    )
    expected_b2_ctx = hashlib.sha256(f"stitch_v1:{expected_b1_orig}".encode()).hexdigest()[:16]
    expected_b2_orig = _compute_legacy_flac_block_key(
        text_norm=blocks[2].combined_tts_text,
        voice_id=blocks[2].voice_id,
        model_id=blocks[2].model_id,
        voice_settings=voice_settings,
        pronunciation_dict_ver=spec.audio_config.pronunciation_dict_version,
        lang=spec.project_meta.lang,
        seed=spec.audio_config.seed,
        context_hash=expected_b2_ctx,
        voice_provider=spec.audio_config.voice_provider,
    )
    assert expected_b2_orig in legacy_map[blocks[2].cache_key]

    # Malformed channels / sample_rate_hz metadata must not raise ValueError or coerce floats/bools
    fake_wav = str(tmp_path / "fake.wav")
    base_meta = {
        "provider": "elevenlabs_rest",
        "model_id": blocks[0].model_id,
        "voice_id": blocks[0].voice_id,
        "output_format": "pcm_24000",
    }
    for bad_fields in (
        {"channels": "mono", "sample_rate_hz": 24000},
        {"channels": 1, "sample_rate_hz": 24000.5},
        {"channels": 1, "sample_rate_hz": "24000.000000000001"},
        {"channels": True, "sample_rate_hz": 24000},
        {"channels": 1, "sample_rate_hz": "24k"},
    ):
        entry = {"audio_path": fake_wav, "meta": {**base_meta, **bad_fields}}
        assert (
            is_compatible_legacy_cas_entry(
                entry, blocks[0], expected_provider="elevenlabs_rest"
            )
            is False
        )
    good_entry = {
        "audio_path": fake_wav,
        "meta": {**base_meta, "channels": 1, "sample_rate_hz": 24000},
    }
    assert (
        is_compatible_legacy_cas_entry(
            good_entry, blocks[0], expected_provider="elevenlabs_rest"
        )
        is True
    )

    # Custom text_normalizer remapping alpha -> beta MUST NOT emit original-text ('alpha') key
    custom_spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="proj_r4_custom", title="Custom Normalizer"),
        beats=[BeatSpec(id="b0", index=0, tts_text="alpha", display_text="alpha")],
        audio_config=AudioConfigSpec(
            voice_id="voice_fa_01",
            model_id="eleven_v4_turbo",
            voice_provider="elevenlabs_rest",
        ),
    )

    def _remap(txt: str, _mid: str) -> str:
        return "beta" if txt == "alpha" else txt

    custom_blocks = build_semantic_audio_blocks(custom_spec, text_normalizer=_remap)
    custom_legacy = compute_legacy_dry_mono_cache_keys(
        custom_spec, custom_blocks, text_normalizer=_remap
    )
    alpha_legacy = _compute_legacy_flac_block_key(
        text_norm="alpha",
        voice_id=custom_blocks[0].voice_id,
        model_id=custom_blocks[0].model_id,
        voice_settings=voice_settings,
        pronunciation_dict_ver=custom_spec.audio_config.pronunciation_dict_version,
        lang=custom_spec.project_meta.lang,
        seed=custom_spec.audio_config.seed,
        context_hash="",
        voice_provider="elevenlabs_rest",
    )
    assert alpha_legacy not in custom_legacy.get(custom_blocks[0].cache_key, [])

    # Two blocks sharing a current cache_key MUST merge/dedup legacy candidates (never overwrite!)
    dup_spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="proj_r4_dup", title="Shared Key Merge"),
        beats=[
            BeatSpec(id="b0", index=0, tts_text="[whispers] سلام", display_text="سلام"),
            BeatSpec(id="b1", index=1, tts_text="سلام", display_text="سلام"),
        ],
        audio_config=AudioConfigSpec(
            voice_id="voice_fa_01",
            model_id="eleven_multilingual_v2",
            voice_provider="elevenlabs_rest",
        ),
    )
    dup_blocks = build_semantic_audio_blocks(dup_spec, sanitize_for_rest=True)
    assert dup_blocks[0].cache_key == dup_blocks[1].cache_key
    dup_legacy = compute_legacy_dry_mono_cache_keys(dup_spec, dup_blocks, sanitize_for_rest=True)
    hook_orig_key = _compute_legacy_flac_block_key(
        text_norm=dup_blocks[0].combined_tts_text,
        voice_id=dup_blocks[0].voice_id,
        model_id=dup_blocks[0].model_id,
        voice_settings=voice_settings,
        pronunciation_dict_ver=dup_spec.audio_config.pronunciation_dict_version,
        lang=dup_spec.project_meta.lang,
        seed=dup_spec.audio_config.seed,
        context_hash="",
        voice_provider="elevenlabs_rest",
    )
    assert hook_orig_key in dup_legacy[dup_blocks[0].cache_key]


@pytest.mark.asyncio
async def test_pr46_r3_runner_cancellation_propagates_after_settlement() -> None:
    import asyncio
    import threading

    from persiancraft.pipeline.runner import _run_in_thread_held_until_settled

    entered = threading.Event()
    release = threading.Event()
    settled = False

    def _settle_work() -> str:
        nonlocal settled
        entered.set()
        release.wait(timeout=5.0)
        settled = True
        return "settled"

    task = asyncio.create_task(_run_in_thread_held_until_settled(_settle_work))
    await asyncio.to_thread(entered.wait, 5.0)
    task.cancel()
    await asyncio.sleep(0.05)
    assert not task.done(), "Must hold until background settlement completes"
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert settled is True
