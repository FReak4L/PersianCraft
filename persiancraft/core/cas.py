"""Semantic AudioBlock partitioning and atomic Content-Addressable Store (CAS)."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from persiancraft.core.db import Database, utc_now_iso
from persiancraft.core.domain import AudioBlockSpec, BeatSpec, ProjectSpecV1
from persiancraft.core.persian import normalize_persian

_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9_-]{8,128}$")
_SAFE_EXT_RE = re.compile(r"^[A-Za-z0-9]{1,10}$")
_PCM_FORMAT_RE = re.compile(r"^pcm_(\d{4,6})$", re.IGNORECASE)
_SSML_BREAK_RE = re.compile(r"(?i)<break\b[^<>]*/?>")
_INLINE_AUDIO_TAG_RE = re.compile(r"\[[^\[\]\n]{1,80}\]")
_AUTO_FLAC_EXTS: frozenset[str] = frozenset({"wav", "pcm", "flac"})
_IGNORED_VOICE_SETTINGS: frozenset[str] = frozenset({"dialogue_mode"})
_FILTER_PRESET_EFFECT_IDS: frozenset[str] = frozenset(
    {"phone", "old_radio", "walkie_talkie", "pa_system", "laptop_mic"}
)
_STEREO_AUDIO_EFFECT_IDS: frozenset[str] = frozenset({"hall", "cafe", "pan"})
_STALE_TMP_MAX_AGE_SECONDS: float = 3600.0
_V3_STABILITY_MAP_VERSION: int = 2
_PCM_SUBFORMAT_GUID: bytes = (
    b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
)
_FLAC_LOSSLESS_PCM_BITS: frozenset[int] = frozenset({8, 16, 24})


def _is_valid_mpeg_frame_sync(data: bytes) -> bool:
    """Return True iff data begins with a valid MPEG audio frame header (MP1/MP2/MP3)."""
    return (
        len(data) >= 4
        and data[0] == 0xFF
        and (data[1] & 0xE0) == 0xE0
        and (data[1] & 0x18) != 0x08
        and (data[1] & 0x06) != 0x00
        and (data[2] & 0xF0) != 0xF0
        and (data[2] & 0x0C) != 0x0C
    )


def _is_riff_wave(data: bytes) -> bool:
    return len(data) >= 44 and data[:4] == b"RIFF" and data[8:12] == b"WAVE"


def _is_integer_pcm_wav(data: bytes) -> bool:
    """Return True iff data is RIFF/WAVE with >=1 complete 8/16/24-bit integer PCM frame."""
    if not _is_riff_wave(data):
        return False
    pos = 12
    fmt_ok = False
    frame_bytes = 0
    data_sizes: list[int] = []
    total_len = len(data)
    while pos + 8 <= total_len:
        cid = data[pos : pos + 4]
        csize = struct.unpack("<I", data[pos + 4 : pos + 8])[0]
        body_end = pos + 8 + csize
        if body_end > total_len:
            return False
        cbody = data[pos + 8 : body_end]
        if cid == b"fmt ":
            if len(cbody) < 16:
                return False
            fmt_tag, channels, sample_rate, _br, _ba, bits_per_sample = struct.unpack(
                "<HHIIHH", cbody[:16]
            )
            if channels < 1 or sample_rate <= 0:
                return False
            if fmt_tag == 1:
                if bits_per_sample not in _FLAC_LOSSLESS_PCM_BITS:
                    return False
                frame_bytes = channels * (bits_per_sample // 8)
                fmt_ok = frame_bytes > 0
            elif fmt_tag == 0xFFFE:
                if len(cbody) < 40 or cbody[24:40] != _PCM_SUBFORMAT_GUID:
                    return False
                valid_bits = struct.unpack("<H", cbody[18:20])[0]
                if bits_per_sample not in _FLAC_LOSSLESS_PCM_BITS:
                    return False
                if valid_bits != 0 and (
                    valid_bits > bits_per_sample or valid_bits not in _FLAC_LOSSLESS_PCM_BITS
                ):
                    return False
                frame_bytes = channels * (bits_per_sample // 8)
                fmt_ok = frame_bytes > 0
            else:
                return False
        elif cid == b"data":
            data_sizes.append(csize)
        pos = body_end + (csize & 1)
    return (
        fmt_ok
        and frame_bytes > 0
        and bool(data_sizes)
        and all(sz >= frame_bytes and (sz % frame_bytes) == 0 for sz in data_sizes)
    )


def encode_audio_to_flac_bytes(
    audio_bytes: bytes,
    *,
    output_format: str = "",
    channels: int = 1,
    ffmpeg_bin: str | None = None,
) -> tuple[bytes, str] | None:
    """Losslessly compress genuine 8/16/24-bit PCM RIFF/WAVE or s16le pcm_* into RFC 9639 FLAC."""
    if not isinstance(audio_bytes, (bytes, bytearray)) or not audio_bytes:
        return None
    if isinstance(channels, bool) or not isinstance(channels, int) or not (1 <= channels <= 8):
        return None
    raw = bytes(audio_bytes)
    fmt_clean = (output_format or "").strip().lower()
    pcm_match = _PCM_FORMAT_RE.match(fmt_clean)
    if (
        raw.startswith(b"fLaC")
        or raw.startswith(b"ID3")
        or raw.startswith(b"OggS")
        or _is_valid_mpeg_frame_sync(raw)
    ):
        return None

    input_args: list[str]
    if _is_riff_wave(raw):
        if not _is_integer_pcm_wav(raw):
            return None
        input_args = ["-f", "wav", "-i", "pipe:0"]
    else:
        if pcm_match is None:
            return None
        sample_rate = int(pcm_match.group(1))
        frame_bytes = 2 * channels
        if (
            not (8000 <= sample_rate <= 192000)
            or len(raw) < frame_bytes
            or (len(raw) % frame_bytes) != 0
        ):
            return None
        input_args = [
            "-f",
            "s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            "-i",
            "pipe:0",
        ]

    exe = ffmpeg_bin or shutil.which("ffmpeg")
    if not exe:
        return None

    try:
        with tempfile.TemporaryDirectory(prefix="pc_flac_") as tmp_dir:
            out_path = Path(tmp_dir) / "out.flac"
            cmd = [
                exe,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-max_alloc",
                "67108864",
                "-protocol_whitelist",
                "file,pipe",
                *input_args,
                "-c:a",
                "flac",
                "-compression_level",
                "5",
                "-f",
                "flac",
                str(out_path),
            ]
            proc = subprocess.run(  # noqa: S603
                cmd,
                input=raw,
                capture_output=True,
                timeout=30.0,
                check=False,
            )
            if proc.returncode != 0 or not out_path.is_file():
                return None
            out = out_path.read_bytes()
    except (OSError, subprocess.SubprocessError):
        return None

    if len(out) >= 42 and out.startswith(b"fLaC"):
        return (out, "flac")
    return None


def clamp_v3_stability(value: float) -> float:
    """Clamp eleven_v3 stability to the API-enforced discrete set {0.0, 0.5, 1.0}."""
    if value <= 0.38:
        return 0.0
    if value < 0.60:
        return 0.5
    return 1.0


_clamp_v3_stability = clamp_v3_stability


def model_supports_audio_tags(model_id: str) -> bool:
    """Return True when the TTS model accepts inline [audio tags] (eleven_v3*, eleven_v4*)."""
    lower = (model_id or "").strip().lower()
    return lower == "hybrid_v4" or lower.startswith(("eleven_v3", "eleven_v4"))


def sanitize_tts_text_for_model(text: str, *, supports_audio_tags: bool) -> str:
    """Sanitize inline [audio tags] and stray SSML <break/> tags according to model tier."""
    if not text:
        return ""
    if not supports_audio_tags:
        cleaned = _INLINE_AUDIO_TAG_RE.sub("", text)
    else:
        cleaned = _SSML_BREAK_RE.sub(" — ", text)
        seen = 0

        def _cap_tag(match: re.Match[str]) -> str:
            nonlocal seen
            seen += 1
            return match.group(0) if seen <= 2 else ""

        cleaned = _INLINE_AUDIO_TAG_RE.sub(_cap_tag, cleaned)

    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r" +([،؛.!؟:])", r"\1", cleaned)
    return cleaned.strip(" \t")


def resolve_billable_tts_text(
    text: str,
    model_id: str,
    *,
    voice_provider: str = "elevenlabs_rest",
    text_normalizer: Callable[[str, str], str] | None = None,
    sanitize_for_rest: bool | None = None,
) -> str:
    """Resolve the exact text spoken and billed by the selected synthesizer for CAS & preflight."""
    if text_normalizer is not None:
        return str(text_normalizer(text, model_id))
    apply_rest = (
        sanitize_for_rest
        if sanitize_for_rest is not None
        else ((voice_provider or "").strip().lower() == "elevenlabs_rest")
    )
    if apply_rest:
        return sanitize_tts_text_for_model(
            text,
            supports_audio_tags=model_supports_audio_tags(model_id),
        )
    return text


def prepare_billable_audio_blocks(
    blocks: list[AudioBlockSpec],
    *,
    voice_provider: str = "elevenlabs_rest",
    text_normalizer: Callable[[str, str], str] | None = None,
    sanitize_for_rest: bool | None = None,
) -> list[AudioBlockSpec]:
    """Return copies of blocks with `combined_tts_text` normalized for credit estimation."""
    return [
        b.model_copy(
            update={
                "combined_tts_text": resolve_billable_tts_text(
                    b.combined_tts_text,
                    b.model_id,
                    voice_provider=voice_provider,
                    text_normalizer=text_normalizer,
                    sanitize_for_rest=sanitize_for_rest,
                )
            }
        )
        for b in blocks
    ]


def resolve_hybrid_block_model_id(
    configured_model_id: str,
    *,
    is_hook_block: bool,
    hybrid_hook_body: bool = True,
) -> str:
    """Route Hook Block 0 to eleven_v4 and Body Blocks to eleven_v4_turbo in hybrid mode."""
    raw = (configured_model_id or "").strip()
    lower = raw.lower()
    if lower in {"eleven_v4_hybrid", "hybrid_v4"}:
        return "eleven_v4" if is_hook_block else "eleven_v4_turbo"
    if lower == "eleven_v4" and hybrid_hook_body:
        return "eleven_v4" if is_hook_block else "eleven_v4_turbo"
    return raw


def _derive_default_effects_spec(
    environment_id: str | None,
    stereo_pan: float,
) -> dict[str, Any] | None:
    """Derive canonical 0-credit ElevenLabs EffectsSpec from AudioConfigSpec fields."""
    env = (environment_id or "").strip()
    pan = float(stereo_pan)
    if env:
        spec: dict[str, Any]
        if env == "pan":
            spec = {"pan": pan}
        elif env in _FILTER_PRESET_EFFECT_IDS:
            spec = {"filter_preset_id": env}
        else:
            spec = {"environment_id": env, "send_level": 0.7}
        if abs(pan) > 1e-6 and "pan" not in spec:
            spec["pan"] = pan
        return spec
    if abs(pan) > 1e-6:
        return {"pan": pan}
    return None


def _effects_spec_requires_stereo(effects_spec: dict[str, Any] | None) -> bool:
    """Return True if an audio_effects (EffectsSpec) payload requires stereo output."""
    if not effects_spec or not isinstance(effects_spec, dict):
        return False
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
    effect_id = effects_spec.get("effect_id")
    if isinstance(effect_id, str) and effect_id.strip() in _STEREO_AUDIO_EFFECT_IDS:
        return True
    nested = effects_spec.get("effects")
    if isinstance(nested, list):
        for item in nested:
            if isinstance(item, str) and item.strip() in _STEREO_AUDIO_EFFECT_IDS:
                return True
            if isinstance(item, dict) and _effects_spec_requires_stereo(item):
                return True
    return False


def _canonicalize_effects_spec(effects_spec: dict[str, Any] | None) -> dict[str, Any] | None:
    """Normalize an EffectsSpec dict for deterministic CAS hashing matching wire values."""
    if not effects_spec or not isinstance(effects_spec, dict):
        return None
    normalized: dict[str, Any] = {}
    for k, v in effects_spec.items():
        if v is None:
            continue
        key = str(k).strip()
        if not key:
            continue
        if isinstance(v, str):
            cleaned = v.strip()
            if cleaned:
                normalized[key] = cleaned
        elif isinstance(v, float) and not isinstance(v, bool):
            normalized[key] = 0.0 if v == 0.0 else float(v)
        elif isinstance(v, dict):
            sub = _canonicalize_effects_spec(v)
            if sub:
                normalized[key] = sub
        elif isinstance(v, list):
            cleaned_list: list[Any] = []
            for item in v:
                if isinstance(item, dict):
                    sub_item = _canonicalize_effects_spec(item)
                    if sub_item:
                        cleaned_list.append(sub_item)
                elif isinstance(item, float) and not isinstance(item, bool):
                    cleaned_list.append(0.0 if item == 0.0 else float(item))
                elif isinstance(item, str):
                    s_item = item.strip()
                    if s_item:
                        cleaned_list.append(s_item)
                elif item is not None:
                    cleaned_list.append(item)
            if cleaned_list:
                normalized[key] = cleaned_list
        else:
            normalized[key] = v
    return normalized or None


def _canonicalize_local_audio_identity(
    local_audio_identity: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Normalize local recording/DSP identity metadata for deterministic CAS hashing."""
    if not local_audio_identity or not isinstance(local_audio_identity, dict):
        return None
    normalized: dict[str, Any] = {}
    for k, v in local_audio_identity.items():
        if v is None:
            continue
        key = str(k).strip()
        if not key:
            continue
        if isinstance(v, str):
            cleaned = v.strip()
            if cleaned:
                normalized[key] = cleaned
        elif isinstance(v, float) and not isinstance(v, bool):
            normalized[key] = 0.0 if v == 0.0 else float(v)
        elif isinstance(v, dict):
            sub = _canonicalize_local_audio_identity(v)
            if sub:
                normalized[key] = sub
        else:
            normalized[key] = v
    return normalized or None


def select_tts_wire_output_format(
    stereo_pan: float,
    environment_id: str | None,
    *,
    effects_spec: dict[str, Any] | None = None,
    prefer_mp3_stereo: bool = False,
    explicit_output_format: str | None = None,
) -> str:
    """Resolve the actual wire output_format sent to TTS (stereo forces opus/mp3, never pcm_*)."""
    has_pan = not isinstance(stereo_pan, bool) and abs(float(stereo_pan)) > 1e-6
    needs_stereo = (
        has_pan
        or bool((environment_id or "").strip())
        or _effects_spec_requires_stereo(effects_spec)
    )
    if needs_stereo:
        return "mp3_44100_192" if prefer_mp3_stereo else "opus_48000_128"
    if isinstance(explicit_output_format, str) and explicit_output_format.strip():
        return explicit_output_format.strip()
    return "pcm_24000"


def _canonicalize_voice_settings(
    voice_settings: dict[str, Any],
    model_id: str,
) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    model_lower = (model_id or "").strip().lower()
    is_v3 = model_lower.startswith("eleven_v3")
    is_v4 = model_lower.startswith("eleven_v4") or model_lower == "hybrid_v4"
    for k, v in voice_settings.items():
        if k in _IGNORED_VOICE_SETTINGS:
            continue
        if k == "clone_strength":
            # clone_strength affects API payload ONLY on eleven_v4* when strictly > 0.0.
            if (
                is_v4
                and isinstance(v, (int, float))
                and not isinstance(v, bool)
                and float(v) > 0.0
            ):
                cs_val = float(v)
                rounded_cs = round(cs_val, 4)
                normalized[k] = rounded_cs if rounded_cs > 0.0 else round(cs_val, 6)
            continue
        if (
            k == "stability"
            and is_v3
            and isinstance(v, (int, float))
            and not isinstance(v, bool)
        ):
            normalized[k] = clamp_v3_stability(float(v))
            normalized["v3_stability_map_v"] = _V3_STABILITY_MAP_VERSION
        elif k == "stereo_pan" and isinstance(v, (int, float)) and not isinstance(v, bool):
            pan_val = float(v)
            if abs(pan_val) > 1e-6:
                normalized[k] = round(pan_val, 6)
                normalized["stereo_pan_active"] = 1 if pan_val > 0 else -1
            else:
                normalized[k] = 0.0
        elif isinstance(v, float):
            normalized[k] = round(v, 4)
        else:
            normalized[k] = v
    return normalized


def compute_audio_cache_key(
    text_norm: str,
    voice_id: str,
    model_id: str,
    voice_settings: dict[str, Any],
    pronunciation_dict_ver: str,
    output_format: str,
    lang: str,
    seed: int | None,
    context_hash: str = "",
    voice_provider: str = "elevenlabs_rest",
    effects_spec: dict[str, Any] | None = None,
    *,
    text_normalizer: Callable[[str, str], str] | None = None,
    sanitize_for_rest: bool | None = None,
    local_audio_identity: dict[str, Any] | None = None,
) -> str:
    """Compute a deterministic canonical-JSON SHA-256 cache key for an AudioBlock."""
    cleaned_model = (model_id or "").strip()
    cleaned_lower = cleaned_model.lower()
    is_v4 = cleaned_lower.startswith("eleven_v4") or cleaned_lower == "hybrid_v4"
    effective_text = resolve_billable_tts_text(
        text_norm,
        cleaned_model,
        voice_provider=voice_provider,
        text_normalizer=text_normalizer,
        sanitize_for_rest=sanitize_for_rest,
    )
    canonical_voice_settings = _canonicalize_voice_settings(voice_settings, cleaned_model)
    canonical_effects = _canonicalize_effects_spec(effects_spec)
    canonical_local_audio = _canonicalize_local_audio_identity(local_audio_identity)
    # ElevenLabs API strips `seed` on eleven_v4*; normalize to None to eliminate false CAS misses.
    effective_seed = None if is_v4 else seed
    canonical_payload: dict[str, Any] = {
        "v": 1,
        "voice_provider": voice_provider,
        "text_norm": effective_text,
        "voice_id": voice_id,
        "model_id": cleaned_model,
        "voice_settings": canonical_voice_settings,
        "pronunciation_dict_ver": pronunciation_dict_ver,
        "output_format": output_format,
        "lang": lang,
        "seed": effective_seed,
        "context_hash": context_hash,
    }
    if canonical_effects is not None:
        canonical_payload["effects_spec"] = canonical_effects
    if canonical_local_audio is not None:
        canonical_payload["local_audio_identity"] = canonical_local_audio
    encoded = json.dumps(
        canonical_payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _normalize_block_text(beats: list[BeatSpec]) -> str:
    return " ".join(
        " ".join(normalize_persian(beat.tts_text).split()) for beat in beats
    ).strip()


def _split_breath_groups(beats: list[BeatSpec], max_beats: int) -> list[list[BeatSpec]]:
    """Split a contiguous same-speaker/same-voice beat run into balanced 2-3 beat breath-groups."""
    n = len(beats)
    if n == 0:
        return []
    if n <= max_beats:
        return [beats]

    groups: list[list[BeatSpec]] = []
    idx = 0
    while idx < n:
        remaining = n - idx
        if remaining <= max_beats:
            groups.append(beats[idx:])
            break
        # Avoid leaving a 1-beat orphan when max_beats >= 3 (e.g. 4 -> [2, 2], 7 -> [3, 2, 2])
        take = max_beats - 1 if max_beats >= 3 and remaining == max_beats + 1 else max_beats
        groups.append(beats[idx : idx + take])
        idx += take
    return groups


def build_semantic_audio_blocks(
    spec: ProjectSpecV1,
    *,
    max_body_beats_per_block: int = 3,
    stitch_body_context: bool = False,
    hybrid_hook_body: bool = True,
    text_normalizer: Callable[[str, str], str] | None = None,
    sanitize_for_rest: bool | None = None,
    local_audio_identity: dict[str, Any] | None = None,
) -> list[AudioBlockSpec]:
    """Partition ProjectSpecV1 beats into Hook Block 0 + speaker-safe Body breath-groups.

    Hook beats (`is_hook=True` or beat 0) are strictly isolated into Block 0 so Hook A/B
    edits never invalidate Body block cache keys. When `hybrid_hook_body=True` and the
    configured model is `eleven_v4` (or `eleven_v4_hybrid`/`hybrid_v4`), Hook Block 0
    stays on `eleven_v4` while Body blocks route to `eleven_v4_turbo` (0.5x cost).
    When `stitch_body_context=True`, Body blocks after the first hash up to the last 3
    preceding Body block cache keys into `context_hash` so stitched prosody invalidates
    downstream Body blocks without ever coupling Body keys to Hook Block 0.
    """
    if max_body_beats_per_block < 1:
        raise ValueError("max_body_beats_per_block must be >= 1")

    ordered_beats = sorted(spec.beats, key=lambda b: b.index)
    hook_beats: list[BeatSpec] = []
    body_beats: list[BeatSpec] = []

    for pos, beat in enumerate(ordered_beats):
        if beat.is_hook or pos == 0:
            hook_beats.append(beat)
        else:
            body_beats.append(beat)

    audio_cfg = spec.audio_config
    raw_ext_effects = spec.extensions.get("effects_spec")
    effective_effects = (
        dict(raw_ext_effects)
        if isinstance(raw_ext_effects, dict)
        else _derive_default_effects_spec(audio_cfg.environment_id, audio_cfg.stereo_pan)
    )
    raw_ext_format = spec.extensions.get("output_format")
    explicit_fmt = str(raw_ext_format).strip() if raw_ext_format is not None else None
    output_format = select_tts_wire_output_format(
        audio_cfg.stereo_pan,
        audio_cfg.environment_id,
        effects_spec=effective_effects,
        prefer_mp3_stereo=bool(spec.extensions.get("prefer_mp3_stereo")),
        explicit_output_format=explicit_fmt or None,
    )
    voice_settings = {
        "stability": audio_cfg.stability,
        "similarity_boost": audio_cfg.similarity_boost,
        "stereo_pan": audio_cfg.stereo_pan,
        "environment_id": audio_cfg.environment_id,
        "clone_strength": audio_cfg.clone_strength,
    }

    def _make_block(
        block_index: int,
        beats_in_block: list[BeatSpec],
        *,
        is_hook_block: bool,
        context_hash: str = "",
    ) -> AudioBlockSpec:
        first = beats_in_block[0]
        voice_id = first.voice_id_override or audio_cfg.voice_id
        combined_text = _normalize_block_text(beats_in_block)
        block_model_id = resolve_hybrid_block_model_id(
            audio_cfg.model_id,
            is_hook_block=is_hook_block,
            hybrid_hook_body=hybrid_hook_body,
        )
        cache_key = compute_audio_cache_key(
            text_norm=combined_text,
            voice_id=voice_id,
            model_id=block_model_id,
            voice_settings=voice_settings,
            pronunciation_dict_ver=audio_cfg.pronunciation_dict_version,
            output_format=output_format,
            lang=spec.project_meta.lang,
            seed=audio_cfg.seed,
            context_hash=context_hash,
            voice_provider=audio_cfg.voice_provider,
            effects_spec=effective_effects,
            text_normalizer=text_normalizer,
            sanitize_for_rest=sanitize_for_rest,
            local_audio_identity=local_audio_identity,
        )
        return AudioBlockSpec(
            block_index=block_index,
            is_hook_block=is_hook_block,
            beat_ids=[b.id for b in beats_in_block],
            combined_tts_text=combined_text,
            speaker_id=first.speaker_id,
            voice_id=voice_id,
            model_id=block_model_id,
            cache_key=cache_key,
        )

    blocks: list[AudioBlockSpec] = []
    blocks.append(_make_block(0, hook_beats, is_hook_block=True, context_hash=""))

    # Group contiguous Body runs by (speaker_id, effective_voice_id)
    speaker_runs: list[list[BeatSpec]] = []
    for beat in body_beats:
        voice = beat.voice_id_override or audio_cfg.voice_id
        if not speaker_runs:
            speaker_runs.append([beat])
            continue
        prev = speaker_runs[-1][-1]
        prev_voice = prev.voice_id_override or audio_cfg.voice_id
        if beat.speaker_id == prev.speaker_id and voice == prev_voice:
            speaker_runs[-1].append(beat)
        else:
            speaker_runs.append([beat])

    next_index = 1
    prev_body_keys: list[str] = []
    for run in speaker_runs:
        for group in _split_breath_groups(run, max_body_beats_per_block):
            if stitch_body_context and prev_body_keys:
                stitch_seed = "stitch_v1:" + "|".join(prev_body_keys[-3:])
                body_context_hash = hashlib.sha256(stitch_seed.encode("utf-8")).hexdigest()[:16]
            else:
                body_context_hash = ""
            body_block = _make_block(
                next_index,
                group,
                is_hook_block=False,
                context_hash=body_context_hash,
            )
            blocks.append(body_block)
            prev_body_keys.append(body_block.cache_key)
            next_index += 1

    return blocks


def compute_tts_block_char_budgets(
    spec: ProjectSpecV1,
    *,
    max_body_beats_per_block: int = 3,
    hybrid_hook_body: bool = True,
) -> list[tuple[str, int]]:
    """Return authoritative per-request billable TTS char counts matching `ledger.reserve()`.

    Covers all semantic main audio blocks (sorted by `beat.index`) plus every non-empty
    `hook_variants[i]` block using the exact same normalization as `prepare_billable_audio_blocks`.
    """
    raw_blocks = build_semantic_audio_blocks(
        spec,
        max_body_beats_per_block=max_body_beats_per_block,
        hybrid_hook_body=hybrid_hook_body,
    )
    voice_provider = spec.audio_config.voice_provider
    billable_blocks = prepare_billable_audio_blocks(
        raw_blocks,
        voice_provider=voice_provider,
    )
    budgets: list[tuple[str, int]] = [
        (f"block[{blk.block_index}]", len(blk.combined_tts_text)) for blk in billable_blocks
    ]

    hook_model_id = resolve_hybrid_block_model_id(
        spec.audio_config.model_id,
        is_hook_block=True,
        hybrid_hook_body=hybrid_hook_body,
    )
    for v_idx, variant in enumerate(spec.hook_variants):
        if not variant:
            continue
        ordered_variant = sorted(variant, key=lambda b: b.index)
        combined_text = _normalize_block_text(ordered_variant)
        billable_text = resolve_billable_tts_text(
            combined_text,
            hook_model_id,
            voice_provider=voice_provider,
        )
        budgets.append((f"hook_variant[{v_idx}]", len(billable_text)))
    return budgets


def _compute_legacy_flac_block_key(
    *,
    text_norm: str,
    voice_id: str,
    model_id: str,
    voice_settings: dict[str, Any],
    pronunciation_dict_ver: str,
    lang: str,
    seed: int | None,
    context_hash: str,
    voice_provider: str,
    preserve_v4_seed: bool = False,
) -> str:
    """Compute a pre-upgrade dry-mono ('flac') CAS key matching merge-base hashing semantics."""
    cleaned_model = (model_id or "").strip()
    cleaned_lower = cleaned_model.lower()
    is_v4 = cleaned_lower.startswith("eleven_v4") or cleaned_lower == "hybrid_v4"
    effective_seed = seed if (preserve_v4_seed or not is_v4) else None
    canonical_voice_settings = _canonicalize_voice_settings(voice_settings, cleaned_model)
    canonical_payload: dict[str, Any] = {
        "v": 1,
        "voice_provider": voice_provider,
        "text_norm": text_norm,
        "voice_id": voice_id,
        "model_id": cleaned_model,
        "voice_settings": canonical_voice_settings,
        "pronunciation_dict_ver": pronunciation_dict_ver,
        "output_format": "flac",
        "lang": lang,
        "seed": effective_seed,
        "context_hash": context_hash,
    }
    encoded = json.dumps(
        canonical_payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def compute_legacy_dry_mono_cache_keys(
    spec: ProjectSpecV1,
    blocks: list[AudioBlockSpec],
    *,
    stitch_body_context: bool = False,
    text_normalizer: Callable[[str, str], str] | None = None,
    sanitize_for_rest: bool | None = None,
    local_audio_identity: dict[str, Any] | None = None,
) -> dict[str, list[str]]:
    """Map current dry-mono ('pcm_24000') block cache keys to pre-upgrade ('flac') candidate keys.

    Only returns legacy candidates when the project has no explicit `extensions.output_format`,
    no audio effects / stereo pan / environment, no local audio identity, and resolves to the
    default dry-mono `pcm_24000` wire format. New writes still use the corrected `pcm_24000` key;
    callers MUST validate any hit with `is_compatible_legacy_cas_entry`.
    """
    if local_audio_identity is not None or not blocks:
        return {}
    raw_ext_format = spec.extensions.get("output_format")
    explicit_fmt = str(raw_ext_format).strip() if raw_ext_format is not None else ""
    if explicit_fmt:
        return {}
    audio_cfg = spec.audio_config
    raw_ext_effects = spec.extensions.get("effects_spec")
    effective_effects = (
        dict(raw_ext_effects)
        if isinstance(raw_ext_effects, dict)
        else _derive_default_effects_spec(audio_cfg.environment_id, audio_cfg.stereo_pan)
    )
    if _canonicalize_effects_spec(effective_effects) is not None:
        return {}
    wire_fmt = select_tts_wire_output_format(
        audio_cfg.stereo_pan,
        audio_cfg.environment_id,
        effects_spec=effective_effects,
        prefer_mp3_stereo=bool(spec.extensions.get("prefer_mp3_stereo")),
        explicit_output_format=None,
    )
    if wire_fmt != "pcm_24000":
        return {}

    voice_settings = {
        "stability": audio_cfg.stability,
        "similarity_boost": audio_cfg.similarity_boost,
        "stereo_pan": audio_cfg.stereo_pan,
        "environment_id": audio_cfg.environment_id,
        "clone_strength": audio_cfg.clone_strength,
    }
    legacy_map: dict[str, list[str]] = {}
    prev_orig_std_body: list[str] = []
    prev_orig_v4seed_body: list[str] = []
    prev_san_std_body: list[str] = []
    prev_san_v4seed_body: list[str] = []

    def _append_variant(
        blk: AudioBlockSpec,
        text_val: str,
        is_v4_model: bool,
        prev_std: list[str],
        prev_v4: list[str],
        out_candidates: list[str],
    ) -> None:
        if stitch_body_context and not blk.is_hook_block and prev_std:
            std_ctx = hashlib.sha256(
                ("stitch_v1:" + "|".join(prev_std[-3:])).encode("utf-8")
            ).hexdigest()[:16]
        else:
            std_ctx = ""

        cand_std = _compute_legacy_flac_block_key(
            text_norm=text_val,
            voice_id=blk.voice_id,
            model_id=blk.model_id,
            voice_settings=voice_settings,
            pronunciation_dict_ver=audio_cfg.pronunciation_dict_version,
            lang=spec.project_meta.lang,
            seed=audio_cfg.seed,
            context_hash=std_ctx,
            voice_provider=audio_cfg.voice_provider,
            preserve_v4_seed=False,
        )
        if cand_std != blk.cache_key and cand_std not in out_candidates:
            out_candidates.append(cand_std)
        if not blk.is_hook_block:
            prev_std.append(cand_std)

        if is_v4_model and audio_cfg.seed is not None:
            if stitch_body_context and not blk.is_hook_block and prev_v4:
                v4_ctx = hashlib.sha256(
                    ("stitch_v1:" + "|".join(prev_v4[-3:])).encode("utf-8")
                ).hexdigest()[:16]
            else:
                v4_ctx = ""
            cand_v4 = _compute_legacy_flac_block_key(
                text_norm=text_val,
                voice_id=blk.voice_id,
                model_id=blk.model_id,
                voice_settings=voice_settings,
                pronunciation_dict_ver=audio_cfg.pronunciation_dict_version,
                lang=spec.project_meta.lang,
                seed=audio_cfg.seed,
                context_hash=v4_ctx,
                voice_provider=audio_cfg.voice_provider,
                preserve_v4_seed=True,
            )
            if cand_v4 != blk.cache_key and cand_v4 not in out_candidates:
                out_candidates.append(cand_v4)
            if not blk.is_hook_block:
                prev_v4.append(cand_v4)

    for block in blocks:
        original_text = block.combined_tts_text
        effective_text = resolve_billable_tts_text(
            original_text,
            block.model_id,
            voice_provider=audio_cfg.voice_provider,
            text_normalizer=text_normalizer,
            sanitize_for_rest=sanitize_for_rest,
        )
        candidates: list[str] = []
        cleaned_lower = (block.model_id or "").strip().lower()
        is_v4 = cleaned_lower.startswith("eleven_v4") or cleaned_lower == "hybrid_v4"

        # Merge-base REST requests hashed the original block-normalized text (plus stitched Body
        # chain). Only generate original-text candidates when no custom text_normalizer remaps the
        # request text; otherwise hash only effective_text so custom normalizers cannot hit stale
        # legacy REST audio for a different input string.
        if text_normalizer is None:
            _append_variant(
                block,
                original_text,
                is_v4,
                prev_orig_std_body,
                prev_orig_v4seed_body,
                candidates,
            )
            if effective_text != original_text:
                _append_variant(
                    block,
                    effective_text,
                    is_v4,
                    prev_san_std_body,
                    prev_san_v4seed_body,
                    candidates,
                )
            else:
                if not block.is_hook_block and prev_orig_std_body:
                    prev_san_std_body.append(prev_orig_std_body[-1])
                if not block.is_hook_block and prev_orig_v4seed_body:
                    prev_san_v4seed_body.append(prev_orig_v4seed_body[-1])
        else:
            _append_variant(
                block,
                effective_text,
                is_v4,
                prev_san_std_body,
                prev_san_v4seed_body,
                candidates,
            )

        if candidates:
            existing = legacy_map.setdefault(block.cache_key, [])
            for cand in candidates:
                if cand not in existing:
                    existing.append(cand)
    return legacy_map


def is_compatible_legacy_cas_entry(
    entry: dict[str, Any] | None,
    block: AudioBlockSpec,
    *,
    expected_provider: str,
    expected_output_format: str = "pcm_24000",
) -> bool:
    """Return True iff a legacy 'flac'-keyed CAS entry matches the exact dry-mono request."""
    if not isinstance(entry, dict):
        return False
    audio_path = str(entry.get("audio_path") or "").strip()
    if not audio_path:
        return False
    meta = entry.get("meta")
    if not isinstance(meta, dict):
        return False

    if str(meta.get("provider") or "").strip() != expected_provider.strip():
        return False
    if str(meta.get("model_id") or "").strip() != block.model_id.strip():
        return False
    if str(meta.get("voice_id") or "").strip() != block.voice_id.strip():
        return False
    if _canonicalize_effects_spec(meta.get("effects_spec")) is not None:
        return False
    if _canonicalize_effects_spec(meta.get("audio_effects")) is not None:
        return False

    audio_ext = Path(audio_path).suffix.lstrip(".").lower()
    meta_fmt = str(meta.get("output_format") or "").strip().lower()
    exp_fmt = expected_output_format.strip().lower()
    if exp_fmt == "pcm_24000":
        if audio_ext not in {"flac", "pcm", "wav"}:
            return False
        if meta_fmt not in {"", "flac", "pcm_24000"}:
            return False
        def _matches_exact_int(raw_val: Any, expected: int) -> bool:
            if raw_val is None:
                return True
            if isinstance(raw_val, bool):
                return False
            if isinstance(raw_val, int):
                return raw_val == expected
            if isinstance(raw_val, float):
                return raw_val.is_integer() and int(raw_val) == expected
            if isinstance(raw_val, str):
                cleaned = raw_val.strip()
                if not cleaned:
                    return False
                from decimal import Decimal, InvalidOperation

                try:
                    parsed = Decimal(cleaned)
                except InvalidOperation:
                    return False
                return parsed.is_finite() and parsed == Decimal(expected)
            return False

        if not _matches_exact_int(meta.get("channels"), 1):
            return False
        return _matches_exact_int(meta.get("sample_rate_hz"), 24000)
    return meta_fmt == exp_fmt


def build_whole_project_local_audio_block(
    spec: ProjectSpecV1,
    *,
    local_audio_identity: dict[str, Any],
) -> AudioBlockSpec:
    """Build a single whole-project AudioBlockSpec bound to a local recording's content identity."""
    ordered_beats = sorted(spec.beats, key=lambda b: b.index)
    audio_cfg = spec.audio_config
    first = ordered_beats[0]
    voice_id = first.voice_id_override or audio_cfg.voice_id
    combined_text = _normalize_block_text(ordered_beats)
    voice_settings = {
        "stability": audio_cfg.stability,
        "similarity_boost": audio_cfg.similarity_boost,
        "stereo_pan": audio_cfg.stereo_pan,
        "environment_id": audio_cfg.environment_id,
        "clone_strength": audio_cfg.clone_strength,
    }
    cache_key = compute_audio_cache_key(
        text_norm=combined_text,
        voice_id=voice_id,
        model_id=(audio_cfg.model_id or "").strip(),
        voice_settings=voice_settings,
        pronunciation_dict_ver=audio_cfg.pronunciation_dict_version,
        output_format="wav",
        lang=spec.project_meta.lang,
        seed=audio_cfg.seed,
        context_hash="",
        voice_provider=audio_cfg.voice_provider,
        effects_spec=None,
        sanitize_for_rest=False,
        local_audio_identity=local_audio_identity,
    )
    return AudioBlockSpec(
        block_index=0,
        is_hook_block=True,
        beat_ids=[b.id for b in ordered_beats],
        combined_tts_text=combined_text,
        speaker_id=first.speaker_id,
        voice_id=voice_id,
        model_id=(audio_cfg.model_id or "").strip(),
        cache_key=cache_key,
    )


def _fsync_directory(dir_path: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    dir_fd = os.open(str(dir_path), flags)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", dir=str(target_path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
        _fsync_directory(target_path.parent)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _validate_cas_key(key: str) -> str:
    if not _SAFE_KEY_RE.match(key):
        raise ValueError(f"Invalid CAS key: '{key}'")
    return key


def _validate_ext(ext: str) -> str:
    cleaned = ext.lstrip(".").lower()
    if not _SAFE_EXT_RE.match(cleaned):
        raise ValueError(f"Invalid CAS extension: '{ext}'")
    return cleaned


class ContentAddressableStore:
    """Atomic disk + SQLite Content-Addressable Store for synthesized audio and alignments."""

    def __init__(self, cas_dir: Path, db: Database) -> None:
        self.cas_dir = Path(cas_dir)
        self.cas_dir.mkdir(parents=True, exist_ok=True)
        self._lock_path = self.cas_dir / ".cas.lock"
        self.db = db

    @contextmanager
    def _cas_lock(self, *, exclusive: bool) -> Generator[None]:
        """Acquire permanent never-unlinked `<cas_dir>/.cas.lock` strictly before DB txns."""
        self.cas_dir.mkdir(parents=True, exist_ok=True)
        mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fd = os.open(str(self._lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            fcntl.flock(fd, mode)
            try:
                yield
            finally:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _shard_dir(self, key: str) -> Path:
        return self.cas_dir / key[:2]

    def _sidecar_paths(self, key: str) -> tuple[Path, Path]:
        shard = self._shard_dir(key)
        return shard / f"{key}.alignment.json", shard / f"{key}.meta.json"

    def has(self, key: str) -> bool:
        """Return True iff key is tracked in media_blobs and its audio file exists on disk."""
        if not key or not _SAFE_KEY_RE.match(key):
            return False
        with self._cas_lock(exclusive=False):
            blob = self.db.get_media_blob(key)
            if blob is None:
                return False
            return Path(blob["path"]).is_file()

    def get_entry(self, key: str) -> dict[str, Any] | None:
        """Retrieve stored audio path, alignment, and metadata under LOCK_SH, touching last_used."""
        if not key or not _SAFE_KEY_RE.match(key):
            return None
        with self._cas_lock(exclusive=False):
            blob = self.db.get_media_blob(key)
            if blob is None:
                return None
            audio_path = Path(blob["path"])
            if not audio_path.is_file():
                return None

            align_path, meta_path = self._sidecar_paths(key)
            alignment: dict[str, Any] = {}
            meta: dict[str, Any] = {}
            if align_path.is_file():
                alignment = json.loads(align_path.read_text(encoding="utf-8"))
            if meta_path.is_file():
                meta = json.loads(meta_path.read_text(encoding="utf-8"))

            self.db.touch_media_blob(key)
            return {
                "key": key,
                "audio_path": audio_path,
                "alignment": alignment,
                "meta": meta,
                "size_bytes": int(blob["size_bytes"]),
                "ref_count": int(blob["ref_count"]),
                "pinned": bool(blob["pinned"]),
                "last_used_at": str(blob["last_used_at"]),
            }

    def put_atomic(
        self,
        key: str,
        audio_bytes: bytes,
        alignment_dict: dict[str, Any],
        meta_dict: dict[str, Any],
        *,
        ext: str = "flac",
        pinned: bool = True,
        ref_count: int | None = None,
        auto_flac: bool = True,
    ) -> dict[str, Any]:
        """Atomically write audio + sidecars under LOCK_SH and register in SQLite.

        Never unlinks already-promoted content-addressed blobs on DB error so concurrent
        writers/readers can never lose an active blob.
        """
        _validate_cas_key(key)
        clean_ext = _validate_ext(ext)
        if not audio_bytes:
            raise ValueError("audio_bytes must be non-empty")

        payload_bytes = bytes(audio_bytes)
        stored_ext = clean_ext
        flac_meta: dict[str, Any] = {}
        output_format = str(meta_dict.get("output_format") or "").strip()
        is_pcm_format = output_format.lower().startswith("pcm_")
        raw_channels = meta_dict.get("channels", 1)
        if raw_channels is None:
            raw_channels = 1
        pcm_channels = (
            raw_channels
            if isinstance(raw_channels, int)
            and not isinstance(raw_channels, bool)
            and 1 <= raw_channels <= 8
            else None
        )
        if (
            auto_flac
            and clean_ext in _AUTO_FLAC_EXTS
            and (
                _is_integer_pcm_wav(payload_bytes)
                or (is_pcm_format and pcm_channels is not None)
            )
        ):
            encoded = encode_audio_to_flac_bytes(
                payload_bytes,
                output_format=output_format,
                channels=pcm_channels if pcm_channels is not None else 1,
            )
            if encoded is not None:
                flac_bytes, flac_ext = encoded
                flac_meta = {
                    "original_ext": clean_ext,
                    "flac_compressed": True,
                }
                payload_bytes = flac_bytes
                stored_ext = flac_ext
        if stored_ext == "flac" and is_pcm_format and not payload_bytes.startswith(b"fLaC"):
            stored_ext = "pcm"

        shard = self._shard_dir(key)
        audio_path = shard / f"{key}.{stored_ext}"
        align_path, meta_path = self._sidecar_paths(key)

        align_bytes = json.dumps(
            alignment_dict, sort_keys=True, ensure_ascii=False, indent=2
        ).encode("utf-8")
        meta_payload = {
            **meta_dict,
            **flac_meta,
            "cas_key": key,
            "ext": stored_ext,
            "size_bytes": len(payload_bytes),
            "stored_at": utc_now_iso(),
        }
        meta_bytes = json.dumps(
            meta_payload, sort_keys=True, ensure_ascii=False, indent=2
        ).encode("utf-8")

        with self._cas_lock(exclusive=True):
            for target_path, payload in (
                (audio_path, payload_bytes),
                (align_path, align_bytes),
                (meta_path, meta_bytes),
            ):
                _atomic_write_bytes(target_path, payload)

            effective_refs = ref_count if ref_count is not None else (1 if pinned else 0)
            blob = self.db.upsert_media_blob(
                sha256=key,
                kind="audio_cas",
                path=str(audio_path),
                size_bytes=len(payload_bytes),
                ref_count=effective_refs,
                pinned=pinned,
                last_used_at=utc_now_iso(),
            )

        return {
            "key": key,
            "audio_path": audio_path,
            "alignment": alignment_dict,
            "meta": meta_payload,
            "size_bytes": int(blob["size_bytes"]),
            "ref_count": int(blob["ref_count"]),
            "pinned": bool(blob["pinned"]),
            "last_used_at": str(blob["last_used_at"]),
        }

    def set_pinned(self, key: str, pinned: bool) -> bool:
        """Toggle pinned status on an existing CAS blob under exclusive CAS lock."""
        with self._cas_lock(exclusive=True), self.db.transaction(immediate=True) as conn:
            cur = conn.execute(
                "UPDATE media_blobs SET pinned = ? WHERE sha256 = ?",
                (1 if pinned else 0, key),
            )
            return cur.rowcount > 0

    def _sweep_stale_tmp_files(self, *, max_age_seconds: float = _STALE_TMP_MAX_AGE_SECONDS) -> int:
        cutoff = time.time() - max_age_seconds
        swept = 0
        for tmp_path in self.cas_dir.rglob(".tmp_*"):
            try:
                if tmp_path.is_file() and tmp_path.stat().st_mtime < cutoff:
                    tmp_path.unlink(missing_ok=True)
                    swept += 1
            except OSError:
                continue
        return swept

    def _reconcile_unregistered_shard_files(self, registered_keys: set[str]) -> int:
        """Reclaim promoted shard files without a media_blobs row while holding LOCK_EX."""
        reclaimed = 0
        for entry in self.cas_dir.iterdir():
            if (
                not entry.is_dir()
                or entry.is_symlink()
                or len(entry.name) != 2
                or any(c not in "0123456789abcdef" for c in entry.name)
            ):
                continue
            for file_path in entry.iterdir():
                name = file_path.name
                if name.startswith(".tmp_") or file_path.is_symlink() or not file_path.is_file():
                    continue
                key_prefix = name.split(".", 1)[0]
                if (
                    not _SAFE_KEY_RE.match(key_prefix)
                    or key_prefix[:2] != entry.name
                    or key_prefix in registered_keys
                ):
                    continue
                try:
                    file_path.unlink(missing_ok=True)
                    reclaimed += 1
                except OSError:
                    continue
        return reclaimed

    def gc_unreferenced(
        self,
        max_age_days: int = 7,
        *,
        max_total_bytes: int | None = None,
        unpin_hook_after_days: int | None = None,
    ) -> int:
        """Garbage-collect unpinned, unreferenced blobs older than `max_age_days` or over cap.

        Also sweeps stale `.tmp_*` files older than 1 hour and reconciles promoted shard
        files that lack a `media_blobs` registration under LOCK_EX. Never deletes pinned blobs
        unless `unpin_hook_after_days` is explicitly provided to expire stale pinned hooks.
        """
        if (
            isinstance(max_age_days, bool)
            or not isinstance(max_age_days, int)
            or max_age_days < 0
        ):
            raise ValueError("max_age_days must be a non-negative integer")
        if max_total_bytes is not None and (
            isinstance(max_total_bytes, bool)
            or not isinstance(max_total_bytes, int)
            or max_total_bytes < 0
        ):
            raise ValueError("max_total_bytes must be a non-negative integer or None")
        if unpin_hook_after_days is not None and (
            isinstance(unpin_hook_after_days, bool)
            or not isinstance(unpin_hook_after_days, int)
            or unpin_hook_after_days < 0
        ):
            raise ValueError("unpin_hook_after_days must be a non-negative integer or None")

        with self._cas_lock(exclusive=True):
            self._sweep_stale_tmp_files()

            cutoff = (datetime.now(UTC) - timedelta(days=max_age_days)).isoformat()
            to_unlink: list[tuple[str, Path]] = []

            with self.db.transaction(immediate=True) as conn:
                if unpin_hook_after_days is not None:
                    hook_cutoff = (
                        datetime.now(UTC) - timedelta(days=unpin_hook_after_days)
                    ).isoformat()
                    conn.execute(
                        """
                        UPDATE media_blobs
                        SET pinned = 0,
                            ref_count = CASE WHEN ref_count <= 1 THEN 0 ELSE ref_count - 1 END
                        WHERE pinned = 1
                          AND last_used_at < ?
                        """,
                        (hook_cutoff,),
                    )

                candidates = conn.execute(
                    """
                    SELECT sha256, path FROM media_blobs
                    WHERE pinned = 0
                      AND ref_count <= 0
                      AND last_used_at < ?
                    """,
                    (cutoff,),
                ).fetchall()

                for row in candidates:
                    key = str(row["sha256"])
                    audio_path = Path(str(row["path"]))
                    cur = conn.execute(
                        """
                        DELETE FROM media_blobs
                        WHERE sha256 = ?
                          AND pinned = 0
                          AND ref_count <= 0
                          AND last_used_at < ?
                        """,
                        (key, cutoff),
                    )
                    if cur.rowcount > 0:
                        to_unlink.append((key, audio_path))

                if max_total_bytes is not None:
                    total_row = conn.execute(
                        "SELECT COALESCE(SUM(size_bytes), 0) AS total FROM media_blobs"
                    ).fetchone()
                    total_bytes = int(total_row["total"]) if total_row else 0
                    if total_bytes > max_total_bytes:
                        lru_rows = conn.execute(
                            """
                            SELECT sha256, path, size_bytes FROM media_blobs
                            WHERE pinned = 0
                              AND ref_count <= 0
                            ORDER BY last_used_at ASC, sha256 ASC
                            """
                        ).fetchall()
                        for row in lru_rows:
                            if total_bytes <= max_total_bytes:
                                break
                            key = str(row["sha256"])
                            audio_path = Path(str(row["path"]))
                            size_b = int(row["size_bytes"])
                            cur = conn.execute(
                                """
                                DELETE FROM media_blobs
                                WHERE sha256 = ?
                                  AND pinned = 0
                                  AND ref_count <= 0
                                """,
                                (key,),
                            )
                            if cur.rowcount > 0:
                                total_bytes = max(0, total_bytes - size_b)
                                to_unlink.append((key, audio_path))

                registered_keys = {
                    str(r["sha256"])
                    for r in conn.execute("SELECT sha256 FROM media_blobs").fetchall()
                }

            for key, audio_path in to_unlink:
                align_path, meta_path = self._sidecar_paths(key)
                for file_path in (audio_path, align_path, meta_path):
                    try:
                        file_path.unlink(missing_ok=True)
                    except OSError:
                        continue

            self._reconcile_unregistered_shard_files(registered_keys)

            return len(to_unlink)
