"""ElevenLabs REST v4/v3 voice, dialogue, SFX v3, effects, and timestamp alignment provider."""

from __future__ import annotations

import asyncio
import base64
import contextvars
import ipaddress
import json
import math
import os
import tempfile
import time
import urllib.parse
import weakref
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx

from persiancraft.core.cas import (
    clamp_v3_stability,
    model_supports_audio_tags,
    resolve_hybrid_block_model_id,
    sanitize_tts_text_for_model,
    select_tts_wire_output_format,
)
from persiancraft.core.domain import AudioBlockSpec, AudioConfigSpec, PluginKind, PluginManifest
from persiancraft.core.ledger import ELEVENLABS_MODEL_RATES, estimate_tts_credits
from persiancraft.core.persian import strip_audio_tags
from persiancraft.core.security import register_runtime_secret
from persiancraft.core.settings import Settings

_STITCHING_SUPPORTED_MODELS = frozenset(
    {
        "eleven_v4",
        "eleven_v4_turbo",
        "eleven_v4_hybrid",
        "hybrid_v4",
        "eleven_multilingual_v2",
        "eleven_flash_v2_5",
        "eleven_turbo_v2_5",
    }
)

# ElevenLabs legacy premade voice IDs slated for sunset on 2026-12-31.
LEGACY_DEFAULT_VOICE_IDS: frozenset[str] = frozenset(
    {
        "21m00Tcm4TlvDq8ikWAM",  # Rachel (legacy)
        "AZnzlk1XvdvUeBnXmlld",  # Domi (legacy)
        "EXAVITQu4vr4xnSDxMaL",  # Bella (legacy)
        "ErXwobaYiN019PkySvjV",  # Antoni (legacy)
        "MF3mGyEYCl7XYWbV9V6O",  # Elli (legacy)
        "TxGEqnHWrfWFTfGW9XjX",  # Josh (legacy)
        "VR6AewLTigWG4xSOukaG",  # Arnold (legacy)
        "pNInz6obpgDQGcFmaJgB",  # Adam (legacy)
        "yoZ06aMxZJJ28mfd3POQ",  # Sam (legacy)
    }
)

LEGACY_VOICE_SUNSET_ISO: str = "2026-12-31T23:59:59Z"

# Free audio effects catalog defaults & stereo-requiring subset.
DEFAULT_AUDIO_EFFECT_IDS: tuple[str, ...] = ("phone", "old_radio", "hall", "cafe", "pan")
STEREO_AUDIO_EFFECT_IDS: frozenset[str] = frozenset({"hall", "cafe", "pan"})
FILTER_PRESET_EFFECT_IDS: frozenset[str] = frozenset(
    {"phone", "old_radio", "walkie_talkie", "pa_system", "laptop_mic"}
)
ENVIRONMENT_EFFECT_IDS: frozenset[str] = frozenset(
    {"hall", "cafe", "room", "small_room", "concert_hall", "tunnel", "cathedral", "closet"}
)
HISTORY_DOWNLOAD_FORMATS: frozenset[str] = frozenset({"default", "wav"})


class HistoryLookupIncompleteError(RuntimeError):
    """Raised when GET /v1/history cannot exhaust all pages to prove a request_id is absent."""

# Per-product concurrency ceilings enforced via asyncio.Semaphore.
PRODUCT_CONCURRENCY_LIMITS: dict[str, int] = {
    "tts": 4,
    "sfx": 5,
    "music": 2,
}

_EFFECTS_CATALOG_TTL_SECONDS: float = 3600.0
_effects_catalog_cache: dict[str, tuple[float, list[dict[str, Any]]]] = {}

_LOOP_SEMAPHORES: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[str, asyncio.Semaphore]
] = weakref.WeakKeyDictionary()
_FALLBACK_SEMAPHORES: dict[str, asyncio.Semaphore] = {}
_HELD_PRODUCT_SEMAPHORES: contextvars.ContextVar[frozenset[str]] = contextvars.ContextVar(
    "_HELD_PRODUCT_SEMAPHORES", default=frozenset()
)

__all__ = [
    "DEFAULT_AUDIO_EFFECT_IDS",
    "ELEVENLABS_MODEL_RATES",
    "ENVIRONMENT_EFFECT_IDS",
    "FILTER_PRESET_EFFECT_IDS",
    "HISTORY_DOWNLOAD_FORMATS",
    "LEGACY_DEFAULT_VOICE_IDS",
    "LEGACY_VOICE_SUNSET_ISO",
    "PRODUCT_CONCURRENCY_LIMITS",
    "STEREO_AUDIO_EFFECT_IDS",
    "ElevenLabsPostResponseError",
    "ElevenLabsRestVoiceProvider",
    "build_effects_spec",
    "build_pronunciation_rules_payload",
    "clamp_v3_stability",
    "get_product_semaphore",
    "hold_product_semaphore",
    "is_legacy_voice_id",
    "parse_response_telemetry",
    "resolve_effective_effects_spec",
    "supports_request_stitching",
    "validate_elevenlabs_base_url",
    "validate_voice_id",
]


class ElevenLabsPostResponseError(httpx.DecodingError, ValueError):
    """Raised when an HTTP 2xx ElevenLabs response payload is malformed or missing audio."""

    def __init__(self, message: str, *, request: httpx.Request | None = None) -> None:
        httpx.DecodingError.__init__(self, message, request=request)


def supports_request_stitching(model_id: str) -> bool:
    """Return True if the ElevenLabs model supports previous_request_ids stitching."""
    cleaned = (model_id or "").strip().lower()
    if not cleaned or cleaned.startswith("eleven_v3"):
        return False
    return cleaned in _STITCHING_SUPPORTED_MODELS or cleaned.startswith(
        ("eleven_v4", "eleven_flash", "eleven_turbo")
    )


_sanitize_tts_text_for_model = sanitize_tts_text_for_model


def _reject_unsupported_persian_model(model_id: str, lang: str | None) -> None:
    """Hard-reject models lacking Persian support (e.g. eleven_flash_v2_5 on lang='fa')."""
    model_lower = (model_id or "").strip().lower()
    lang_clean = (lang or "").strip().lower()
    if model_lower == "eleven_flash_v2_5" and (lang_clean == "fa" or lang_clean.startswith("fa-")):
        raise ValueError(
            "eleven_flash_v2_5 does not support Persian (lang='fa'); "
            "use eleven_v4 or eleven_v4_turbo"
        )


def is_legacy_voice_id(voice_id: str) -> bool:
    """Return True if voice_id is one of the 9 legacy premade IDs sunsetting Dec 31, 2026."""
    cleaned = voice_id.strip() if isinstance(voice_id, str) else ""
    return cleaned in LEGACY_DEFAULT_VOICE_IDS


def validate_voice_id(voice_id: str, *, allow_legacy: bool = False) -> dict[str, Any]:
    """Validate an ElevenLabs voice_id and guard against pre-Dec-31 legacy premade voices."""
    if not isinstance(voice_id, str) or not voice_id.strip():
        raise ValueError("voice_id must be a non-empty string")
    cleaned = voice_id.strip()
    is_legacy = is_legacy_voice_id(cleaned)
    if is_legacy:
        warning = (
            f"Voice ID '{cleaned}' is a legacy ElevenLabs premade voice sunsetting on "
            f"{LEGACY_VOICE_SUNSET_ISO}; migrate to a Voice Library, IVC, or Infinity voice."
        )
        if not allow_legacy:
            raise ValueError(warning)
        return {"valid": True, "is_legacy": True, "warning": warning}
    return {"valid": True, "is_legacy": False, "warning": None}


def validate_elevenlabs_base_url(
    base_url: str,
    *,
    allow_insecure_http: bool = False,
) -> str:
    """Enforce HTTPS on ElevenLabs API base URLs before sending xi-api-key (CWE-319 guard)."""
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("elevenlabs_base_url must be a non-empty HTTPS URL")
    cleaned = base_url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    scheme = parsed.scheme.lower()
    if scheme == "https" and parsed.netloc:
        return cleaned
    if allow_insecure_http and scheme == "http" and parsed.netloc:
        return cleaned
    raise ValueError(
        f"Insecure or invalid ElevenLabs base URL '{base_url}': "
        "HTTPS scheme with non-empty host is required before attaching xi-api-key"
    )


def build_effects_spec(
    effect_id: str,
    *,
    intensity: float = 0.7,
    pan: float = 0.0,
    send_level: float | None = None,
    distance: float | None = None,
    background_noise_id: str | None = None,
) -> dict[str, Any]:
    """Build a documented ElevenLabs audio_effects (EffectsSpec) payload for TTS synthesis.

    Maps filter presets (e.g. 'phone', 'old_radio') to `filter_preset_id`, spatial/reverb
    environments (e.g. 'hall', 'cafe') to `environment_id` + `send_level`, and stereo
    panning to `pan`.
    """
    if not isinstance(effect_id, str) or not effect_id.strip():
        raise ValueError("effect_id must be a non-empty string")
    effective_send = float(intensity) if send_level is None else float(send_level)
    if not (0.0 <= effective_send <= 1.0):
        raise ValueError("intensity / send_level must be between 0.0 and 1.0")
    if not (-1.0 <= float(pan) <= 1.0):
        raise ValueError("pan must be between -1.0 and 1.0")
    if distance is not None and not (0.0 <= float(distance) <= 1.0):
        raise ValueError("distance must be between 0.0 and 1.0")

    cleaned = effect_id.strip()
    spec: dict[str, Any] = {}
    if cleaned == "pan":
        spec["pan"] = float(pan)
    elif cleaned in FILTER_PRESET_EFFECT_IDS:
        spec["filter_preset_id"] = cleaned
    else:
        spec["environment_id"] = cleaned
        spec["send_level"] = effective_send

    if abs(float(pan)) > 1e-6 and "pan" not in spec:
        spec["pan"] = float(pan)
    if distance is not None:
        spec["distance"] = float(distance)
    if background_noise_id is not None and background_noise_id.strip():
        spec["background_noise_id"] = background_noise_id.strip()
    return spec


def resolve_effective_effects_spec(
    audio_config: AudioConfigSpec,
    effects_spec: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Resolve explicit or auto-derived 0-credit EffectsSpec from AudioConfigSpec."""
    if effects_spec is not None:
        return dict(effects_spec)
    env_id = (audio_config.environment_id or "").strip()
    pan = float(audio_config.stereo_pan)
    if env_id:
        return build_effects_spec(env_id, pan=pan)
    if abs(pan) > 1e-6:
        return build_effects_spec("pan", pan=pan)
    return None


def _effects_spec_requires_stereo(effects_spec: dict[str, Any] | None) -> bool:
    """Return True if an audio_effects (EffectsSpec) object requires stereo output."""
    if not effects_spec or not isinstance(effects_spec, dict):
        return False

    # Documented ElevenLabs rule: environment_id with send_level > 0 (default 1.0) produces stereo.
    env_id = effects_spec.get("environment_id")
    if isinstance(env_id, str) and env_id.strip():
        raw_send = effects_spec.get("send_level", 1.0)
        try:
            send_val = float(raw_send)
        except (TypeError, ValueError):
            send_val = 1.0
        if send_val > 0.0:
            return True

    pan_val = effects_spec.get("pan")
    if (
        isinstance(pan_val, (int, float))
        and not isinstance(pan_val, bool)
        and abs(float(pan_val)) > 1e-6
    ):
        return True

    # Backward compatibility with legacy shorthand dicts carrying effect_id/effects.
    effect_id = effects_spec.get("effect_id")
    if isinstance(effect_id, str) and effect_id.strip() in STEREO_AUDIO_EFFECT_IDS:
        return True
    nested = effects_spec.get("effects")
    if isinstance(nested, list):
        for item in nested:
            if isinstance(item, str) and item.strip() in STEREO_AUDIO_EFFECT_IDS:
                return True
            if isinstance(item, dict) and _effects_spec_requires_stereo(item):
                return True
    return False


def build_pronunciation_rules_payload(
    name: str,
    entries: list[dict[str, Any]],
    *,
    description: str = "",
) -> dict[str, Any]:
    """Convert DB pron_dict rows into an ElevenLabs add-from-rules JSON payload."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Pronunciation dictionary name must be non-empty")
    if not entries:
        raise ValueError("At least one pronunciation rule entry is required")

    rules: list[dict[str, Any]] = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each pronunciation entry must be a dict")
        rule_type = str(entry.get("rule_type") or entry.get("type") or "").strip().lower()
        string_to_replace = str(
            entry.get("term") or entry.get("string_to_replace") or ""
        ).strip()
        if not string_to_replace:
            raise ValueError("Pronunciation entry missing 'term' / 'string_to_replace'")

        if rule_type == "alias":
            alias_val = str(entry.get("replacement") or entry.get("alias") or "").strip()
            if not alias_val:
                raise ValueError(f"Alias rule for '{string_to_replace}' missing replacement")
            rules.append(
                {
                    "type": "alias",
                    "string_to_replace": string_to_replace,
                    "alias": alias_val,
                }
            )
        elif rule_type == "phoneme":
            phoneme_val = str(entry.get("replacement") or entry.get("phoneme") or "").strip()
            if not phoneme_val:
                raise ValueError(f"Phoneme rule for '{string_to_replace}' missing phoneme")
            alphabet = str(entry.get("alphabet") or "ipa").strip() or "ipa"
            rules.append(
                {
                    "type": "phoneme",
                    "string_to_replace": string_to_replace,
                    "phoneme": phoneme_val,
                    "alphabet": alphabet,
                }
            )
        else:
            raise ValueError(
                f"Unsupported pronunciation rule_type '{rule_type}'; expected 'alias' or 'phoneme'"
            )

    payload: dict[str, Any] = {
        "name": name.strip(),
        "rules": rules,
    }
    if description.strip():
        payload["description"] = description.strip()
    return payload


def get_product_semaphore(product: str) -> asyncio.Semaphore:
    """Return the per-event-loop asyncio.Semaphore enforcing ElevenLabs product concurrency."""
    key = product.strip().lower()
    if key not in PRODUCT_CONCURRENCY_LIMITS:
        raise ValueError(
            f"Unknown ElevenLabs product '{product}'; expected one of "
            f"{sorted(PRODUCT_CONCURRENCY_LIMITS)}"
        )
    limit = PRODUCT_CONCURRENCY_LIMITS[key]
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        sem = _FALLBACK_SEMAPHORES.get(key)
        if sem is None:
            sem = asyncio.Semaphore(limit)
            _FALLBACK_SEMAPHORES[key] = sem
        return sem

    bucket = _LOOP_SEMAPHORES.get(loop)
    if bucket is None:
        bucket = {}
        _LOOP_SEMAPHORES[loop] = bucket
    sem = bucket.get(key)
    if sem is None:
        sem = asyncio.Semaphore(limit)
        bucket[key] = sem
    return sem


@asynccontextmanager
async def hold_product_semaphore(product: str) -> AsyncGenerator[None]:
    """Acquire per-product semaphore re-entrantly within the current asyncio Task."""
    key = product.strip().lower()
    held = _HELD_PRODUCT_SEMAPHORES.get()
    if key in held:
        yield
        return
    async with get_product_semaphore(key):
        token = _HELD_PRODUCT_SEMAPHORES.set(held | {key})
        try:
            yield
        finally:
            _HELD_PRODUCT_SEMAPHORES.reset(token)


_MAX_OAUTH_EXPIRES_IN_SECONDS: int = 365 * 86400


def _parse_finite_positive_expires_in(raw: Any, default: int = 3600) -> int:
    """Parse OAuth expires_in safely, falling back to default on bool/NaN/Inf/overflow/<=0."""
    if isinstance(raw, bool) or raw is None:
        return default
    if isinstance(raw, (int, float)):
        try:
            val = float(raw)
        except (TypeError, ValueError, OverflowError):
            return default
    elif isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return default
        try:
            val = float(stripped)
        except (ValueError, OverflowError):
            return default
    else:
        return default
    if not math.isfinite(val) or val <= 0.0:
        return default
    return min(_MAX_OAUTH_EXPIRES_IN_SECONDS, max(1, int(val)))


def _parse_optional_int(value: str | None) -> int | None:
    if value is None:
        return None
    stripped = str(value).strip()
    if not stripped:
        return None
    try:
        return int(stripped)
    except ValueError:
        return None


def parse_response_telemetry(headers: Mapping[str, str]) -> dict[str, Any]:
    """Extract ElevenLabs billing and concurrency telemetry from HTTP response headers."""
    lowered = {str(k).lower(): str(v) for k, v in headers.items()}
    return {
        "character_cost": _parse_optional_int(lowered.get("character-cost")),
        "request_id": (lowered.get("request-id") or lowered.get("x-request-id") or "").strip(),
        "current_concurrent_requests": _parse_optional_int(
            lowered.get("current-concurrent-requests")
        ),
        "maximum_concurrent_requests": _parse_optional_int(
            lowered.get("maximum-concurrent-requests")
        ),
    }


class ElevenLabsRestVoiceProvider:
    """Primary cloud VoiceProvider targeting ElevenLabs REST v4/v4_turbo/v3 APIs."""

    def __init__(
        self,
        settings: Settings | None = None,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings or Settings()
        self._http_client: httpx.AsyncClient | None = http_client
        self.manifest = PluginManifest(
            id="elevenlabs_rest",
            kind=PluginKind.VOICE,
            name="ElevenLabs REST Provider",
            version="1.1.0",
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
                "hybrid_v4_routing",
                "with_timestamps",
                "sfx_v3",
                "pron_dict_sync",
                "effects_spec",
                "history_recovery",
                "legacy_voice_guard",
            ],
            config={
                "base_url": self._settings.elevenlabs_base_url,
                "default_model_fa": "eleven_v4_turbo",
                "premium_model_fa": "eleven_v4",
            },
            description="ElevenLabs REST v4/v4_turbo TTS with timestamps, dialogue, and SFX v3.",
        )

    def set_http_client(self, client: httpx.AsyncClient | None) -> None:
        """Attach or replace the lifespan-managed pooled httpx.AsyncClient."""
        self._http_client = client

    def _get_reusable_client(
        self,
        explicit_client: httpx.AsyncClient | None = None,
    ) -> httpx.AsyncClient | None:
        if explicit_client is not None:
            return explicit_client
        if self._http_client is not None and not self._http_client.is_closed:
            return self._http_client
        return None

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
        return estimate_tts_credits(stripped, model_id, promo_mult=promo_mult)

    def _resolve_api_key(self, api_key: str | None) -> str:
        resolved = api_key if api_key is not None else self._settings.get_elevenlabs_api_key()
        if not resolved or not resolved.strip():
            raise ValueError("ElevenLabs API key is required for cloud TTS synthesis")
        cleaned = resolved.strip()
        register_runtime_secret(cleaned)
        return cleaned

    @staticmethod
    def _write_json_atomic_0600(path: Path, payload: Mapping[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_str = tempfile.mkstemp(prefix=f".{path.name}_", suffix=".tmp", dir=str(path.parent))
        tmp_path = Path(tmp_str)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(dict(payload), fh, ensure_ascii=False, indent=2)
            os.chmod(tmp_path, 0o600)
            os.replace(tmp_path, path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def _validate_oauth_token_url(self, raw_url: str) -> str:
        parsed = urllib.parse.urlparse(raw_url.strip())
        if parsed.scheme != "https" or not parsed.netloc or not parsed.hostname:
            raise ValueError("ElevenLabs OAuth token endpoint must use https://")
        host = parsed.hostname.lower().rstrip(".")
        if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
            raise ValueError(f"Forbidden OAuth token host: {host}")
        try:
            ipaddress.ip_address(host)
        except ValueError:
            pass
        else:
            raise ValueError(f"IP literals are not allowed for OAuth token host: {host}")
        base_host = urllib.parse.urlparse(
            validate_elevenlabs_base_url(self._settings.elevenlabs_base_url)
        ).hostname
        allowed_base = (base_host or "").lower().rstrip(".")
        if host != "elevenlabs.io" and not host.endswith(".elevenlabs.io") and host != allowed_base:
            raise ValueError(f"Untrusted OAuth token host: {host}")
        return raw_url.strip()

    _OAUTH_REFRESH_LOCKS: weakref.WeakKeyDictionary[
        asyncio.AbstractEventLoop, dict[Path, asyncio.Lock]
    ] = weakref.WeakKeyDictionary()
    # Per-resolved-path in-memory fallback cache when disk persistence fails on RO filesystems.
    # Maps resolved token_path -> (originating_disk_fingerprint, rotation_gen, updated_token_data).
    _OAUTH_MEM_TOKEN_CACHE: dict[
        Path, tuple[tuple[str, str, float, float], int, dict[str, Any]]
    ] = {}

    @classmethod
    def _get_oauth_refresh_lock(cls, oauth_path: Path) -> asyncio.Lock:
        loop = asyncio.get_running_loop()
        bucket = cls._OAUTH_REFRESH_LOCKS.get(loop)
        if bucket is None:
            bucket = {}
            cls._OAUTH_REFRESH_LOCKS[loop] = bucket
        resolved = oauth_path.resolve()
        lock = bucket.get(resolved)
        if lock is None:
            lock = asyncio.Lock()
            bucket[resolved] = lock
        return lock

    @staticmethod
    def _is_oauth_path_writable(token_path: Path) -> bool:
        parent = token_path.parent
        if not os.access(parent, os.W_OK):
            return False
        st_rdonly = getattr(os, "ST_RDONLY", 0)
        if st_rdonly and hasattr(os, "statvfs"):
            try:
                if os.statvfs(parent).f_flag & st_rdonly:
                    return False
            except OSError:
                return False
        return True

    @staticmethod
    def _parse_oauth_expiry(token_data: Mapping[str, Any]) -> float:
        expires_at_raw = token_data.get("expires_at")
        if expires_at_raw is not None and not isinstance(expires_at_raw, bool):
            try:
                exp_at = float(expires_at_raw)
            except (TypeError, ValueError, OverflowError):
                exp_at = 0.0
            if math.isfinite(exp_at) and exp_at > 0.0:
                return exp_at
        obtained_raw = token_data.get("obtained_at")
        if obtained_raw is not None and not isinstance(obtained_raw, bool):
            try:
                obtained = float(obtained_raw)
            except (TypeError, ValueError, OverflowError):
                obtained = 0.0
            if math.isfinite(obtained) and obtained > 0.0:
                exp_in = _parse_finite_positive_expires_in(
                    token_data.get("expires_in"), default=3600
                )
                return obtained + float(exp_in)
        return 0.0

    @classmethod
    def _oauth_disk_fingerprint(
        cls, token_data: Mapping[str, Any]
    ) -> tuple[str, str, float, float]:
        raw_obt = token_data.get("obtained_at")
        obtained_f = 0.0
        if raw_obt is not None and not isinstance(raw_obt, bool):
            try:
                cand = float(raw_obt)
                if math.isfinite(cand) and cand > 0.0:
                    obtained_f = cand
            except (TypeError, ValueError, OverflowError):
                obtained_f = 0.0
        return (
            str(token_data.get("access_token") or "").strip(),
            str(token_data.get("refresh_token") or "").strip(),
            cls._parse_oauth_expiry(token_data),
            obtained_f,
        )

    async def _build_auth_headers(
        self,
        api_key: str | None = None,
        *,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> dict[str, str]:
        raw_key = api_key if api_key is not None else self._settings.get_elevenlabs_api_key()
        if raw_key and raw_key.strip():
            cleaned = raw_key.strip()
            register_runtime_secret(cleaned)
            return {"xi-api-key": cleaned}

        oauth_path = self._settings.elevenlabs_oauth_token_path
        if oauth_path is not None:
            token_path = oauth_path.resolve()
            if not token_path.is_file():
                token_path = None
        else:
            token_path = None
        if token_path is not None:
            async with self._get_oauth_refresh_lock(token_path):
                disk_data = json.loads(token_path.read_text(encoding="utf-8"))
                if not isinstance(disk_data, dict):
                    raise ValueError("Invalid OAuth token file format: expected JSON object")

                disk_fp = self._oauth_disk_fingerprint(disk_data)
                token_data: dict[str, Any] = disk_data
                cred_generation = 0
                cached_entry = self._OAUTH_MEM_TOKEN_CACHE.get(token_path)
                if cached_entry is not None:
                    cached_disk_fp, cached_gen, mem_data = cached_entry
                    if cached_disk_fp == disk_fp and cached_gen > cred_generation:
                        # Overlay only rotated credential fields onto fresh disk_data so
                        # operator edits to token_endpoint/client_id/resource take effect.
                        token_data = dict(disk_data)
                        for cred_key in (
                            "access_token",
                            "refresh_token",
                            "token_type",
                            "expires_in",
                            "expires_at",
                            "obtained_at",
                        ):
                            if cred_key in mem_data:
                                token_data[cred_key] = mem_data[cred_key]
                        cred_generation = cached_gen
                    else:
                        self._OAUTH_MEM_TOKEN_CACHE.pop(token_path, None)

                access_token = str(token_data.get("access_token") or "").strip()
                refresh_token = str(token_data.get("refresh_token") or "").strip()
                if access_token:
                    register_runtime_secret(access_token)
                if refresh_token:
                    register_runtime_secret(refresh_token)

                now_f = time.time()
                expires_at = self._parse_oauth_expiry(token_data)
                still_unexpired = bool(access_token) and expires_at > 0.0 and now_f < expires_at
                needs_refresh = not access_token or (
                    expires_at > 0.0 and now_f >= expires_at - 120.0
                )
                if needs_refresh and refresh_token:
                    if not self._is_oauth_path_writable(token_path):
                        if still_unexpired:
                            return {"Authorization": f"Bearer {access_token}"}
                        raise PermissionError(
                            f"OAuth token directory is not writable for refresh persist: "
                            f"{token_path.parent}"
                        )
                    raw_token_url = str(
                        token_data.get("token_endpoint") or token_data.get("token_url") or ""
                    ).strip()
                    token_url = self._validate_oauth_token_url(raw_token_url)
                    form_data: dict[str, str] = {
                        "grant_type": "refresh_token",
                        "refresh_token": refresh_token,
                    }
                    client_id = str(token_data.get("client_id") or "").strip()
                    if client_id:
                        form_data["client_id"] = client_id
                    resource = str(token_data.get("resource") or "").strip()
                    if resource:
                        form_data["resource"] = resource

                    active_client = (
                        None if transport is not None else self._get_reusable_client(client)
                    )
                    if active_client is not None:
                        resp = await active_client.post(
                            token_url,
                            data=form_data,
                            timeout=60.0,
                            follow_redirects=False,
                        )
                    else:
                        async with httpx.AsyncClient(
                            timeout=30.0, transport=transport, follow_redirects=False
                        ) as owned_client:
                            resp = await owned_client.post(
                                token_url, data=form_data, follow_redirects=False
                            )
                    resp.raise_for_status()
                    refreshed = resp.json()
                    if not isinstance(refreshed, dict):
                        raise ValueError(
                            "ElevenLabs OAuth refresh response must be a JSON object"
                        )
                    raw_access = refreshed.get("access_token")
                    if not isinstance(raw_access, str) or not raw_access.strip():
                        raise ValueError(
                            "ElevenLabs OAuth refresh response missing valid 'access_token'"
                        )
                    new_access = raw_access.strip()
                    register_runtime_secret(new_access)
                    access_token = new_access
                    updated_data = dict(token_data)
                    updated_data["access_token"] = new_access
                    raw_refresh = refreshed.get("refresh_token")
                    new_refresh = raw_refresh.strip() if isinstance(raw_refresh, str) else ""
                    if new_refresh:
                        register_runtime_secret(new_refresh)
                        updated_data["refresh_token"] = new_refresh
                    now_ts = int(time.time())
                    expires_in = _parse_finite_positive_expires_in(
                        refreshed.get("expires_in"), default=3600
                    )
                    updated_data["obtained_at"] = now_ts
                    updated_data["expires_in"] = expires_in
                    updated_data["expires_at"] = now_ts + expires_in
                    try:
                        self._write_json_atomic_0600(token_path, updated_data)
                        self._OAUTH_MEM_TOKEN_CACHE.pop(token_path, None)
                    except (PermissionError, OSError):
                        # Preserve rotated access/refresh tokens in memory keyed by originating
                        # disk fingerprint + monotonic generation so subsequent calls never
                        # re-send a revoked refresh_token even when expires_in is shorter.
                        self._OAUTH_MEM_TOKEN_CACHE[token_path] = (
                            disk_fp,
                            cred_generation + 1,
                            dict(updated_data),
                        )
                        if not still_unexpired:
                            raise

                if access_token:
                    return {"Authorization": f"Bearer {access_token}"}

        raise ValueError("ElevenLabs API key or OAuth token is required for cloud synthesis")

    def build_tts_url(
        self,
        voice_id: str,
        *,
        with_timestamps: bool = True,
        output_format: str = "pcm_24000",
    ) -> str:
        """Build URL-encoded ElevenLabs TTS endpoint URL (HTTPS enforced)."""
        base_url = validate_elevenlabs_base_url(self._settings.elevenlabs_base_url)
        quoted_voice_id = urllib.parse.quote(voice_id, safe="")
        quoted_format = urllib.parse.quote(output_format, safe="")
        suffix = "/with-timestamps" if with_timestamps else ""
        return (
            f"{base_url}/v1/text-to-speech/{quoted_voice_id}{suffix}"
            f"?output_format={quoted_format}"
        )

    def select_output_format(
        self,
        dialogue_mode: bool,
        stereo_pan: float,
        environment_id: str | None,
        *,
        effects_spec: dict[str, Any] | None = None,
        prefer_mp3_stereo: bool = False,
        output_format: str | None = None,
    ) -> str:
        """Select stereo opus_48000_128 / mp3_44100_192 for pan/reverb/stereo effects."""
        _ = dialogue_mode
        return select_tts_wire_output_format(
            stereo_pan,
            environment_id,
            effects_spec=effects_spec,
            prefer_mp3_stereo=prefer_mp3_stereo,
            explicit_output_format=output_format,
        )

    def build_tts_payload(
        self,
        text: str,
        config: AudioConfigSpec,
        *,
        lang: str = "fa",
        previous_request_ids: list[str] | None = None,
        next_request_ids: list[str] | None = None,
        pronunciation_dictionary_locators: list[dict[str, Any]] | None = None,
        effects_spec: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build ElevenLabs TTS JSON body enforcing v4/v3 model-specific API constraints."""
        model_id = (config.model_id or "").strip()
        model_lower = model_id.lower()
        if model_lower in {"hybrid_v4", "eleven_v4_hybrid"}:
            model_id = "eleven_v4_turbo"
            model_lower = "eleven_v4_turbo"
        _reject_unsupported_persian_model(model_id, lang)
        is_v3 = model_lower.startswith("eleven_v3")
        is_v4 = model_lower.startswith("eleven_v4")

        sanitized_text = _sanitize_tts_text_for_model(
            text, supports_audio_tags=model_supports_audio_tags(model_id)
        )

        if is_v3:
            voice_settings: dict[str, Any] = {
                "stability": clamp_v3_stability(config.stability),
                "similarity_boost": float(config.similarity_boost),
            }
        elif is_v4:
            # v4/v4_turbo strictly forbid speed/style sliders; emit clone_strength when active
            voice_settings = {
                "stability": float(config.stability),
                "similarity_boost": float(config.similarity_boost),
            }
            if config.clone_strength > 0.0:
                voice_settings["clone_strength"] = float(config.clone_strength)
        else:
            voice_settings = {
                "stability": float(config.stability),
                "similarity_boost": float(config.similarity_boost),
            }

        payload: dict[str, Any] = {
            "text": sanitized_text,
            "model_id": model_id,
            "voice_settings": voice_settings,
        }

        # Live ElevenLabs eleven_v4/eleven_v4_turbo reject 'seed' with HTTP 400 {"param":"seed"}.
        if config.seed is not None and not is_v4:
            payload["seed"] = int(config.seed)

        # Bidirectional request stitching ONLY on models that support it
        # (eleven_v4*, eleven_multilingual_v2, eleven_flash*, eleven_turbo*), NEVER on eleven_v3*.
        if supports_request_stitching(model_id):
            if previous_request_ids:
                cleaned_prev = [rid for rid in previous_request_ids if rid]
                if cleaned_prev:
                    payload["previous_request_ids"] = cleaned_prev[-3:]
            if next_request_ids:
                cleaned_next = [rid for rid in next_request_ids if rid]
                if cleaned_next:
                    payload["next_request_ids"] = cleaned_next[:3]

        if pronunciation_dictionary_locators:
            payload["pronunciation_dictionary_locators"] = list(pronunciation_dictionary_locators)[
                :3
            ]

        if effects_spec:
            payload["audio_effects"] = dict(effects_spec)

        return payload

    def build_sfx_payload(
        self,
        prompt: str,
        duration_seconds: float | None = 1.5,
        *,
        loop: bool = False,
        prompt_influence: float = 0.4,
    ) -> dict[str, Any]:
        """Build Sound Generation v3 payload pinning eleven_text_to_sound_v3 and [0.5, 5.0)s."""
        if (
            duration_seconds is None
            or isinstance(duration_seconds, bool)
            or not isinstance(duration_seconds, (int, float))
        ):
            raise ValueError(
                "Explicit duration_seconds in [0.5, 5.0) is required for SFX v3 "
                "(prevents the 200-credit flat billing trap)"
            )
        dur = float(duration_seconds)
        if not math.isfinite(dur) or dur < 0.5 or dur >= 5.0:
            raise ValueError(
                f"SFX duration_seconds={duration_seconds!r} out of bounds; "
                "must satisfy 0.5 <= duration_seconds < 5.0"
            )
        return {
            "model_id": "eleven_text_to_sound_v3",
            "text": prompt,
            "loop": bool(loop),
            "prompt_influence": float(prompt_influence),
            "duration_seconds": dur,
        }

    async def generate_sfx(
        self,
        prompt: str,
        *,
        duration_seconds: float | None = 1.5,
        loop: bool = False,
        prompt_influence: float = 0.4,
        output_format: str = "opus_48000_128",
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> bytes:
        """Synthesize a custom SFX clip via POST /v1/sound-generation."""
        base_url = validate_elevenlabs_base_url(self._settings.elevenlabs_base_url)
        quoted_fmt = urllib.parse.quote(output_format.strip(), safe="")
        url = f"{base_url}/v1/sound-generation?output_format={quoted_fmt}"
        payload = self.build_sfx_payload(
            prompt,
            duration_seconds=duration_seconds,
            loop=loop,
            prompt_influence=prompt_influence,
        )
        auth_headers = await self._build_auth_headers(
            api_key, client=client, transport=transport
        )
        headers = {
            **auth_headers,
            "Content-Type": "application/json",
            "Accept": "audio/*",
        }
        active_client = None if transport is not None else self._get_reusable_client(client)
        async with hold_product_semaphore("sfx"):
            if active_client is not None:
                resp = await active_client.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=60.0,
                    follow_redirects=False,
                )
            else:
                async with httpx.AsyncClient(
                    timeout=60.0, transport=transport, follow_redirects=False
                ) as owned_client:
                    resp = await owned_client.post(
                        url, json=payload, headers=headers, follow_redirects=False
                    )
        resp.raise_for_status()
        return bytes(resp.content)

    async def fetch_audio_effects_catalog(
        self,
        api_key: str | None = None,
        *,
        force_refresh: bool = False,
        client: httpx.AsyncClient | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch and TTL-cache the free ElevenLabs audio effects catalog.

        Normalizes documented collections (`environments`, `filter_presets`/`filters`,
        `background_noises`) as well as fallback `effects`/`audio_effects` lists into
        tagged catalog dicts so responses are never cached as an empty list.
        """
        base_url = validate_elevenlabs_base_url(self._settings.elevenlabs_base_url)
        now = time.monotonic()
        if not force_refresh:
            cached = _effects_catalog_cache.get(base_url)
            if cached is not None and cached[0] > now:
                return [dict(item) for item in cached[1]]

        auth_headers = await self._build_auth_headers(api_key, client=client)
        url = f"{base_url}/v1/audio-effects/catalog"
        headers = {**auth_headers, "Accept": "application/json"}

        active_client = self._get_reusable_client(client)
        if active_client is not None:
            resp = await active_client.get(url, headers=headers, follow_redirects=False)
        else:
            async with httpx.AsyncClient(timeout=30.0, follow_redirects=False) as owned_client:
                resp = await owned_client.get(url, headers=headers, follow_redirects=False)
        resp.raise_for_status()
        body = resp.json()

        items: list[dict[str, Any]] = []
        if isinstance(body, list):
            items = [dict(item) for item in body if isinstance(item, dict)]
        elif isinstance(body, dict):
            collection_map = (
                ("environments", "environment"),
                ("filter_presets", "filter_preset"),
                ("filters", "filter_preset"),
                ("background_noises", "background_noise"),
            )
            for key, category in collection_map:
                raw_col = body.get(key)
                if isinstance(raw_col, list):
                    for entry in raw_col:
                        if isinstance(entry, dict):
                            normalized = dict(entry)
                            normalized.setdefault("category", category)
                            items.append(normalized)
            if not items:
                raw_fallback = body.get("effects") or body.get("audio_effects") or []
                if isinstance(raw_fallback, list):
                    items = [dict(entry) for entry in raw_fallback if isinstance(entry, dict)]

        _effects_catalog_cache[base_url] = (now + _EFFECTS_CATALOG_TTL_SECONDS, items)
        return [dict(item) for item in items]

    async def resolve_history_item_id(
        self,
        request_id: str,
        *,
        voice_id: str | None = None,
        api_key: str | None = None,
        page_size: int = 100,
        max_pages: int = 50,
        client: httpx.AsyncClient | None = None,
    ) -> str | None:
        """Resolve an ElevenLabs request_id to its history_item_id across all /v1/history pages."""
        cleaned_req = str(request_id or "").strip()
        if not cleaned_req:
            return None
        bounded_page_size = max(1, min(1000, int(page_size)))
        bounded_max_pages = max(1, int(max_pages))
        try:
            auth_headers = await self._build_auth_headers(api_key, client=client)
        except Exception as exc:
            raise HistoryLookupIncompleteError(
                f"ElevenLabs /v1/history authentication failed during recovery lookup: {exc}"
            ) from exc
        base_url = validate_elevenlabs_base_url(self._settings.elevenlabs_base_url)
        cleaned_voice = str(voice_id).strip() if voice_id and str(voice_id).strip() else ""
        headers = {**auth_headers, "Accept": "application/json"}

        async def _scan_pages(http_client: httpx.AsyncClient) -> str | None:
            start_after: str | None = None
            seen_cursors: set[str] = set()
            saw_matching_unresolved_row = False
            for _page_idx in range(bounded_max_pages):
                params: dict[str, Any] = {"page_size": bounded_page_size}
                if cleaned_voice:
                    params["voice_id"] = cleaned_voice
                if start_after:
                    params["start_after_history_item_id"] = start_after
                query = urllib.parse.urlencode(params)
                url = f"{base_url}/v1/history?{query}"
                try:
                    resp = await http_client.get(
                        url,
                        headers=headers,
                        timeout=30.0,
                        follow_redirects=False,
                    )
                    resp.raise_for_status()
                    body = resp.json()
                except (httpx.HTTPError, ValueError) as exc:
                    raise HistoryLookupIncompleteError(
                        f"ElevenLabs /v1/history request failed during recovery lookup: {exc}"
                    ) from exc
                if not isinstance(body, dict) or not isinstance(body.get("history"), list):
                    raise HistoryLookupIncompleteError(
                        "Malformed ElevenLabs /v1/history response payload"
                    )
                raw_history = body["history"]
                for entry in raw_history:
                    if not isinstance(entry, dict):
                        continue
                    entry_req_id = str(entry.get("request_id") or "").strip()
                    if entry_req_id == cleaned_req:
                        raw_hid = entry.get("history_item_id")
                        hist_id = raw_hid.strip() if isinstance(raw_hid, str) else ""
                        if hist_id:
                            return hist_id
                        saw_matching_unresolved_row = True
                raw_has_more = body.get("has_more")
                if not isinstance(raw_has_more, bool):
                    raise HistoryLookupIncompleteError(
                        "ElevenLabs /v1/history response missing boolean 'has_more' flag"
                    )
                if not raw_has_more:
                    if saw_matching_unresolved_row:
                        raise HistoryLookupIncompleteError(
                            f"ElevenLabs /v1/history matched request_id={cleaned_req!r} "
                            "without a usable history_item_id"
                        )
                    return None
                next_cursor = str(body.get("last_history_item_id") or "").strip()
                if not next_cursor and raw_history and isinstance(raw_history[-1], dict):
                    next_cursor = str(raw_history[-1].get("history_item_id") or "").strip()
                if not next_cursor or next_cursor in seen_cursors:
                    raise HistoryLookupIncompleteError(
                        "ElevenLabs /v1/history pagination stalled with missing or cyclic cursor "
                        "while has_more=True"
                    )
                seen_cursors.add(next_cursor)
                start_after = next_cursor
            raise HistoryLookupIncompleteError(
                f"ElevenLabs /v1/history pagination exceeded max_pages={bounded_max_pages} "
                f"while has_more=True for request_id={cleaned_req!r}"
            )

        active_client = self._get_reusable_client(client)
        if active_client is not None:
            return await _scan_pages(active_client)
        async with httpx.AsyncClient(timeout=30.0, follow_redirects=False) as owned_client:
            return await _scan_pages(owned_client)

    async def recover_history_audio(
        self,
        history_item_ids: list[str],
        *,
        api_key: str | None = None,
        output_format: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        """Download previously generated audio via POST /v1/history/download at zero credits."""
        ids = [str(item).strip() for item in history_item_ids if str(item).strip()]
        if not ids:
            raise ValueError("history_item_ids must contain at least one non-empty ID")

        payload: dict[str, Any] = {"history_item_ids": ids}
        if output_format is not None and output_format.strip():
            fmt = output_format.strip().lower()
            if fmt not in HISTORY_DOWNLOAD_FORMATS:
                raise ValueError(
                    f"Unsupported history download output_format '{output_format}'; "
                    f"expected one of {sorted(HISTORY_DOWNLOAD_FORMATS)}"
                )
            payload["output_format"] = fmt

        try:
            auth_headers = await self._build_auth_headers(api_key, client=client)
        except Exception as exc:
            raise HistoryLookupIncompleteError(
                f"ElevenLabs /v1/history/download authentication failed: {exc}"
            ) from exc
        base_url = validate_elevenlabs_base_url(self._settings.elevenlabs_base_url)
        url = f"{base_url}/v1/history/download"
        headers = {
            **auth_headers,
            "Content-Type": "application/json",
            "Accept": "*/*",
        }

        active_client = self._get_reusable_client(client)
        if active_client is not None:
            resp = await active_client.post(
                url,
                json=payload,
                headers=headers,
                timeout=60.0,
                follow_redirects=False,
            )
        else:
            async with httpx.AsyncClient(timeout=60.0, follow_redirects=False) as owned_client:
                resp = await owned_client.post(
                    url, json=payload, headers=headers, follow_redirects=False
                )
        resp.raise_for_status()

        return {
            "audio_bytes": resp.content,
            "content_type": resp.headers.get("content-type", "application/octet-stream"),
            "credits_spent": 0,
            "recovered_ids": ids,
        }

    async def sync_pronunciation_dictionary(
        self,
        name: str,
        entries: list[dict[str, Any]],
        *,
        api_key: str | None = None,
        description: str = "",
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        """Push DB pronunciation rules via POST /v1/pronunciation-dictionaries/add-from-rules."""
        payload = build_pronunciation_rules_payload(name, entries, description=description)
        auth_headers = await self._build_auth_headers(api_key, client=client)
        base_url = validate_elevenlabs_base_url(self._settings.elevenlabs_base_url)
        url = f"{base_url}/v1/pronunciation-dictionaries/add-from-rules"
        headers = {
            **auth_headers,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        active_client = self._get_reusable_client(client)
        if active_client is not None:
            resp = await active_client.post(
                url,
                json=payload,
                headers=headers,
                timeout=60.0,
                follow_redirects=False,
            )
        else:
            async with httpx.AsyncClient(timeout=30.0, follow_redirects=False) as owned_client:
                resp = await owned_client.post(
                    url, json=payload, headers=headers, follow_redirects=False
                )
        resp.raise_for_status()
        body = resp.json()
        result = dict(body) if isinstance(body, dict) else {"response": body}
        result.setdefault("rule_count", len(payload["rules"]))
        return result

    def parse_character_alignment_to_words(
        self,
        alignment: dict[str, Any],
        *,
        strip_brackets: bool = True,
    ) -> list[dict[str, Any]]:
        """Convert ElevenLabs character timestamps into word records, stripping [tags] and /IPA/."""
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

        # Compute exact character offset ranges for [audio tags] and /IPA/ markers via core/persian.
        skip_ranges: list[tuple[int, int]] = []
        char_offsets: list[tuple[int, int]] = []
        if strip_brackets and count > 0:
            offset = 0
            for idx in range(count):
                ch_str = str(chars[idx])
                char_offsets.append((offset, offset + len(ch_str)))
                offset += len(ch_str)
            full_text = "".join(str(chars[idx]) for idx in range(count))
            _, spans = strip_audio_tags(full_text)
            skip_ranges = [(int(s["start"]), int(s["end"])) for s in spans]

        def _in_skip_span(pos_start: int, pos_end: int) -> bool:
            return any(
                pos_start < sp_end and pos_end > sp_start for sp_start, sp_end in skip_ranges
            )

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
            ch = str(chars[idx])
            s_sec = float(starts[idx])
            e_sec = float(ends[idx])

            if strip_brackets:
                c_start, c_end = char_offsets[idx]
                if _in_skip_span(c_start, c_end):
                    _flush()
                    continue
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

            ws = word_start
            current_start = s_sec if ws is None else ws
            word_start = current_start
            word_end = max(e_sec, current_start)
            buf.append(ch)

        _flush()
        return words

    async def synthesize(
        self,
        block: AudioBlockSpec,
        *,
        audio_config: AudioConfigSpec,
        lang: str = "fa",
        api_key: str | None = None,
        previous_request_ids: list[str] | None = None,
        next_request_ids: list[str] | None = None,
        effects_spec: dict[str, Any] | None = None,
        pronunciation_dictionary_locators: list[dict[str, Any]] | None = None,
        prefer_mp3_stereo: bool = False,
        output_format: str | None = None,
        allow_legacy_voice: bool = False,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        try_begin_dispatch: Callable[[], bool] | None = None,
        **_extra: Any,
    ) -> dict[str, Any]:
        """Synthesize an AudioBlockSpec via ElevenLabs /with-timestamps REST API."""
        effective_model = resolve_hybrid_block_model_id(
            block.model_id or audio_config.model_id,
            is_hook_block=block.is_hook_block,
            hybrid_hook_body=False,
        )
        _reject_unsupported_persian_model(effective_model, lang)

        auth_headers = await self._build_auth_headers(
            api_key, client=client, transport=transport
        )

        voice_id = (block.voice_id or audio_config.voice_id).strip()
        if not voice_id:
            raise ValueError("ElevenLabs voice_id is required for cloud TTS synthesis")
        validate_voice_id(voice_id, allow_legacy=allow_legacy_voice)

        effective_cfg = audio_config.model_copy(
            update={"voice_id": voice_id, "model_id": effective_model}
        )
        resolved_effects = resolve_effective_effects_spec(effective_cfg, effects_spec)
        resolved_output_format = self.select_output_format(
            effective_cfg.dialogue_mode,
            effective_cfg.stereo_pan,
            effective_cfg.environment_id,
            effects_spec=resolved_effects,
            prefer_mp3_stereo=prefer_mp3_stereo,
            output_format=output_format,
        )
        url = self.build_tts_url(
            voice_id,
            with_timestamps=True,
            output_format=resolved_output_format,
        )
        cleaned_prev_ids = (
            [rid for rid in previous_request_ids if rid][-3:]
            if previous_request_ids
            else None
        )
        payload = self.build_tts_payload(
            block.combined_tts_text,
            effective_cfg,
            lang=lang,
            previous_request_ids=cleaned_prev_ids,
            next_request_ids=next_request_ids,
            pronunciation_dictionary_locators=pronunciation_dictionary_locators,
            effects_spec=resolved_effects,
        )
        if lang:
            payload["language_code"] = lang

        headers = {
            **auth_headers,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        active_client = None if transport is not None else self._get_reusable_client(client)
        async with hold_product_semaphore("tts"):
            if try_begin_dispatch is not None and not try_begin_dispatch():
                raise asyncio.CancelledError("TTS block cancelled before HTTP dispatch")
            if active_client is not None:
                resp = await active_client.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=60.0,
                    follow_redirects=False,
                )
            else:
                async with httpx.AsyncClient(
                    timeout=60.0, transport=transport, follow_redirects=False
                ) as owned_client:
                    resp = await owned_client.post(
                        url, json=payload, headers=headers, follow_redirects=False
                    )
        resp.raise_for_status()
        body = resp.json()
        if not isinstance(body, dict):
            raise ElevenLabsPostResponseError(
                "ElevenLabs /with-timestamps response must be a JSON object"
            )

        audio_b64 = body.get("audio_base64")
        if not isinstance(audio_b64, str) or not audio_b64:
            raise ElevenLabsPostResponseError(
                "ElevenLabs /with-timestamps response missing 'audio_base64'"
            )
        try:
            audio_bytes = base64.b64decode(audio_b64)
        except ValueError as exc:
            raise ElevenLabsPostResponseError(
                f"ElevenLabs /with-timestamps response contained invalid base64 audio: {exc}"
            ) from exc

        alignment = body.get("normalized_alignment") or body.get("alignment") or {}
        if not isinstance(alignment, dict):
            alignment = {}

        telemetry = parse_response_telemetry(resp.headers)
        if telemetry["character_cost"] is not None:
            credits_spent = int(telemetry["character_cost"])
        else:
            credits_spent = self.estimate_credits(str(payload["text"]), effective_model)

        request_id = (
            resp.headers.get("request-id")
            or resp.headers.get("x-request-id")
            or telemetry["request_id"]
            or str(body.get("request_id") or "")
        ).strip()
        history_item_id = (
            resp.headers.get("history-item-id")
            or resp.headers.get("x-history-item-id")
            or str(body.get("history_item_id") or "")
        ).strip()
        return {
            "audio_bytes": audio_bytes,
            "alignment": alignment,
            "output_format": resolved_output_format,
            "credits_spent": credits_spent,
            "request_id": request_id,
            "history_item_id": history_item_id,
            "telemetry": telemetry,
        }

    async def smoke_test_live(
        self,
        api_key: str,
        voice_id: str,
        *,
        text: str = "سلام دنیا تست کوتاه",
    ) -> dict[str, Any]:
        """Run a minimal 1-call REST check reading the character-cost header."""
        output_format = "pcm_24000"
        url = self.build_tts_url(
            voice_id,
            with_timestamps=False,
            output_format=output_format,
        )
        cfg = AudioConfigSpec(voice_id=voice_id, model_id="eleven_v4_turbo")
        payload = self.build_tts_payload(text, cfg)
        headers = {
            "xi-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "application/octet-stream",
        }
        active_client = self._get_reusable_client()
        if active_client is not None:
            resp = await active_client.post(
                url, json=payload, headers=headers, timeout=15.0, follow_redirects=False
            )
        else:
            async with httpx.AsyncClient(timeout=15.0, follow_redirects=False) as owned_client:
                resp = await owned_client.post(
                    url, json=payload, headers=headers, follow_redirects=False
                )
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
