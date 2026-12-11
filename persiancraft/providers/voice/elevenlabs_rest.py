"""ElevenLabs REST v4/v3 voice, dialogue, SFX v3, and timestamp alignment provider."""

from __future__ import annotations

import math
from typing import Any

import httpx

from persiancraft.core.domain import AudioConfigSpec, PluginKind, PluginManifest
from persiancraft.core.settings import Settings

_STITCHING_SUPPORTED_MODELS = frozenset(
    {"eleven_v4", "eleven_v4_turbo", "eleven_multilingual_v2"}
)
_HALF_RATE_MODELS = frozenset({"eleven_v4_turbo", "eleven_flash_v2_5", "eleven_turbo_v2_5"})


def _clamp_v3_stability(value: float) -> float:
    """Clamp eleven_v3 stability to the API-enforced discrete set {0.0, 0.5, 1.0}."""
    if value <= 0.25:
        return 0.0
    if value < 0.75:
        return 0.5
    return 1.0


class ElevenLabsRestVoiceProvider:
    """Primary cloud VoiceProvider targeting ElevenLabs REST v4/v4_turbo/v3 APIs."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        self.manifest = PluginManifest(
            id="elevenlabs_rest",
            kind=PluginKind.VOICE,
            name="ElevenLabs REST Provider",
            version="1.0.0",
            enabled=True,
            priority=10,
            ram_budget_mb=90,
            requires_network=True,
            requires_subprocess=False,
            capabilities=[
                "fa",
                "en",
                "v4",
                "v4_turbo",
                "with_timestamps",
                "text_to_dialogue",
                "sfx_v3",
                "pron_dict_sync",
            ],
            config={
                "base_url": self._settings.elevenlabs_base_url,
                "default_model_fa": "eleven_v4_turbo",
                "premium_model_fa": "eleven_v4",
            },
            description="ElevenLabs REST v4/v4_turbo TTS with timestamps, dialogue, and SFX v3.",
        )

    def healthcheck(self) -> dict[str, Any]:
        api_key_present = self._settings.get_elevenlabs_api_key() is not None
        return {
            "ok": True,
            "api_key_configured": api_key_present,
            "base_url": self._settings.elevenlabs_base_url,
            "requires_network": True,
        }

    def estimate_credits(self, text: str, model_id: str, promo_mult: float = 1.0) -> int:
        stripped = text.strip()
        if not stripped:
            return 0
        rate = 0.5 if model_id in _HALF_RATE_MODELS else 1.0
        return max(1, math.ceil(len(stripped) * rate * max(0.0, promo_mult)))

    def select_output_format(
        self,
        dialogue_mode: bool,
        stereo_pan: float,
        environment_id: str | None,
    ) -> str:
        """Select opus_48000_128 for stereo pan/reverb to avoid mono pcm_* 400 errors."""
        _ = dialogue_mode
        if abs(stereo_pan) > 1e-6 or bool(environment_id):
            return "opus_48000_128"
        return "pcm_24000"

    def build_tts_payload(
        self,
        text: str,
        config: AudioConfigSpec,
        *,
        previous_request_ids: list[str] | None = None,
        pronunciation_dictionary_locators: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Build ElevenLabs TTS JSON body enforcing v4/v3 model-specific API constraints."""
        model_id = config.model_id
        is_v3 = model_id == "eleven_v3" or model_id.startswith("eleven_v3")
        is_v4 = model_id in {"eleven_v4", "eleven_v4_turbo"} or model_id.startswith("eleven_v4")

        if is_v3:
            voice_settings: dict[str, Any] = {
                "stability": _clamp_v3_stability(config.stability),
                "similarity_boost": float(config.similarity_boost),
            }
        elif is_v4:
            # v4/v4_turbo strictly forbid speed/style sliders
            voice_settings = {
                "stability": float(config.stability),
                "similarity_boost": float(config.similarity_boost),
            }
        else:
            voice_settings = {
                "stability": float(config.stability),
                "similarity_boost": float(config.similarity_boost),
            }

        payload: dict[str, Any] = {
            "text": text,
            "model_id": model_id,
            "voice_settings": voice_settings,
        }

        if config.seed is not None:
            payload["seed"] = int(config.seed)

        # Request stitching ONLY on eleven_v4 / eleven_v4_turbo / eleven_multilingual_v2,
        # NEVER on eleven_v3.
        if previous_request_ids and not is_v3 and model_id in _STITCHING_SUPPORTED_MODELS:
            payload["previous_request_ids"] = list(previous_request_ids)[:3]

        if pronunciation_dictionary_locators:
            payload["pronunciation_dictionary_locators"] = list(pronunciation_dictionary_locators)[
                :3
            ]

        return payload

    def build_dialogue_payload(
        self,
        inputs: list[dict[str, Any]],
        *,
        model_id: str = "eleven_v4",
        language_code: str = "fa",
    ) -> dict[str, Any]:
        """Build Text-to-Dialogue payload explicitly specifying model_id (default eleven_v4)."""
        return {
            "model_id": model_id,
            "language_code": language_code,
            "inputs": list(inputs),
        }

    def build_sfx_payload(
        self,
        prompt: str,
        duration_seconds: float | None = 1.5,
        *,
        loop: bool = False,
        prompt_influence: float = 0.4,
    ) -> dict[str, Any]:
        """Build Sound Generation v3 payload using eleven_text_to_sound_v3."""
        payload: dict[str, Any] = {
            "model_id": "eleven_text_to_sound_v3",
            "text": prompt,
            "loop": bool(loop),
            "prompt_influence": float(prompt_influence),
        }
        if duration_seconds is not None:
            payload["duration_seconds"] = float(duration_seconds)
        return payload

    def parse_character_alignment_to_words(
        self,
        alignment: dict[str, Any],
        *,
        strip_brackets: bool = True,
    ) -> list[dict[str, Any]]:
        """Convert ElevenLabs character-level timestamps into word records, stripping [tags]."""
        source = alignment
        if "characters" not in source:
            if isinstance(source.get("normalized_alignment"), dict):
                source = source["normalized_alignment"]
            elif isinstance(source.get("alignment"), dict):
                source = source["alignment"]

        chars: list[str] = list(source.get("characters", []))
        starts: list[float] = list(source.get("character_start_times_seconds", []))
        ends: list[float] = list(source.get("character_end_times_seconds", []))
        count = min(len(chars), len(starts), len(ends))

        words: list[dict[str, Any]] = []
        buf: list[str] = []
        word_start: float | None = None
        word_end: float | None = None
        bracket_depth = 0

        def _flush() -> None:
            nonlocal buf, word_start, word_end
            if buf and word_start is not None and word_end is not None:
                start_ms = max(0, int(round(word_start * 1000)))
                end_ms = max(start_ms, int(round(word_end * 1000)))
                words.append(
                    {
                        "word": "".join(buf),
                        "start_ms": start_ms,
                        "end_ms": end_ms,
                    }
                )
            buf = []
            word_start = None
            word_end = None

        for idx in range(count):
            ch = chars[idx]
            s_sec = float(starts[idx])
            e_sec = float(ends[idx])

            if strip_brackets:
                if ch == "[":
                    _flush()
                    bracket_depth += 1
                    continue
                if ch == "]":
                    if bracket_depth > 0:
                        bracket_depth -= 1
                    continue
                if bracket_depth > 0:
                    continue

            if ch.isspace():
                _flush()
                continue

            if word_start is None:
                word_start = s_sec
            word_end = max(e_sec, word_start)
            buf.append(ch)

        _flush()
        return words

    def sanity_check_alignment(
        self,
        words: list[dict[str, Any]],
        audio_duration_ms: int,
        *,
        tolerance: float = 0.08,
    ) -> bool:
        """Verify monotonic non-overlapping word timestamps and duration agreement."""
        if audio_duration_ms <= 0 or not words:
            return False

        prev_end = -1
        for item in words:
            start_ms = int(item["start_ms"])
            end_ms = int(item["end_ms"])
            if start_ms < 0 or end_ms < start_ms:
                return False
            if prev_end >= 0 and start_ms < prev_end:
                return False
            prev_end = end_ms

        last_end_ms = int(words[-1]["end_ms"])
        drift = abs(last_end_ms - audio_duration_ms) / float(audio_duration_ms)
        return drift <= tolerance

    async def smoke_test_live(
        self,
        api_key: str,
        voice_id: str,
        *,
        text: str = "سلام دنیا تست کوتاه",
    ) -> dict[str, Any]:
        """Run a minimal 1-call REST check reading the character-cost header."""
        base_url = self._settings.elevenlabs_base_url.rstrip("/")
        output_format = "pcm_24000"
        url = f"{base_url}/v1/text-to-speech/{voice_id}?output_format={output_format}"
        cfg = AudioConfigSpec(voice_id=voice_id, model_id="eleven_v4_turbo")
        payload = self.build_tts_payload(text, cfg)
        headers = {
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "application/octet-stream",
        }
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(url, json=payload, headers=headers)
        char_cost_raw = resp.headers.get("character-cost")
        char_cost = int(char_cost_raw) if char_cost_raw and char_cost_raw.isdigit() else None
        return {
            "ok": resp.status_code == 200,
            "status_code": resp.status_code,
            "character_cost": char_cost,
            "bytes_received": len(resp.content),
            "model_id": cfg.model_id,
            "output_format": output_format,
        }
