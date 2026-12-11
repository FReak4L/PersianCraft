"""ElevenLabs Music v2.5 composition & SFX v3 Vault harvest planner."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import urllib.parse
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

from persiancraft.core.ledger import (
    ELEVENLABS_DEPRECATED_MODELS,
    MUSIC_USD_PER_MINUTE,
    estimate_music_credits,
    estimate_sfx_credits,
)
from persiancraft.core.settings import Settings
from persiancraft.providers.voice.elevenlabs_rest import (
    get_product_semaphore,
    parse_response_telemetry,
)

MUSIC_MODEL_ID: str = "music_v2_5"
DEPRECATED_MUSIC_MODELS: frozenset[str] = frozenset({"music_v1"})
SFX_MODEL_ID: str = "eleven_text_to_sound_v3"
DEPRECATED_SFX_MODELS: frozenset[str] = frozenset({"sound_v2"})

_SAFE_SLUG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,95}$")

__all__ = [
    "DEPRECATED_MUSIC_MODELS",
    "DEPRECATED_SFX_MODELS",
    "MUSIC_MODEL_ID",
    "SFX_MODEL_ID",
    "ElevenLabsMusicProvider",
    "sanitize_vault_slug",
]


def sanitize_vault_slug(slug: str) -> str:
    """Validate a vault filename slug, strictly blocking path traversal and separators."""
    if not isinstance(slug, str) or not slug.strip():
        raise ValueError("Vault slug must be a non-empty string")
    cleaned = slug.strip()
    if (
        ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or "\x00" in cleaned
        or cleaned.startswith(".")
        or not _SAFE_SLUG_RE.match(cleaned)
    ):
        raise ValueError(
            f"Unsafe vault slug '{slug}': must match [A-Za-z0-9][A-Za-z0-9_-]{{0,95}} "
            "with no path separators or traversal sequences"
        )
    return cleaned


def _extension_for_output_format(output_format: str) -> str:
    lowered = output_format.strip().lower()
    if lowered.startswith("mp3"):
        return "mp3"
    if lowered.startswith("opus"):
        return "opus"
    if lowered.startswith("wav") or lowered.startswith("pcm"):
        return "wav"
    if lowered.startswith("flac"):
        return "flac"
    return "bin"


def _atomic_write_bytes(target_path: Path, data: bytes) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.parent / f".tmp_{uuid.uuid4().hex}_{target_path.name}"
    try:
        with tmp_path.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class ElevenLabsMusicProvider:
    """ElevenLabs Music v2.5 (/v1/music/detailed) composer and SFX Vault harvest planner."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()

    def _resolve_api_key(self, api_key: str | None) -> str:
        resolved = api_key if api_key is not None else self._settings.get_elevenlabs_api_key()
        if not resolved or not resolved.strip():
            raise ValueError("ElevenLabs API key is required for Music v2.5 composition")
        return resolved.strip()

    def build_music_payload(
        self,
        prompt: str,
        *,
        duration_ms: int = 30_000,
        model_id: str = MUSIC_MODEL_ID,
        instrumental: bool = True,
        glue_loop: bool = True,
        sections: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Build /v1/music/detailed composition plan with [Glue] loop metadata."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Music prompt must be a non-empty string")
        if int(duration_ms) <= 0:
            raise ValueError("duration_ms must be strictly positive")

        cleaned_model = model_id.strip()
        if cleaned_model in DEPRECATED_MUSIC_MODELS:
            sunset = ELEVENLABS_DEPRECATED_MODELS.get(cleaned_model, "2027-01-31")
            raise ValueError(
                f"Music model '{cleaned_model}' is deprecated (sunsets {sunset}); "
                f"use '{MUSIC_MODEL_ID}' instead"
            )

        cleaned_prompt = prompt.strip()
        effective_prompt = (
            f"{cleaned_prompt} [Glue]"
            if glue_loop and "[Glue]" not in cleaned_prompt
            else cleaned_prompt
        )

        if sections is not None:
            plan_sections = [dict(sec) for sec in sections]
        else:
            plan_sections = [
                {
                    "section_name": "main_loop" if glue_loop else "main",
                    "duration_ms": int(duration_ms),
                    "positive_local_styles": ["seamless loop [Glue]"] if glue_loop else [],
                    "negative_local_styles": ["vocals"] if instrumental else [],
                    "lines": [],
                }
            ]

        positive_global = [cleaned_prompt]
        if glue_loop and "[Glue]" not in cleaned_prompt:
            positive_global.append("[Glue]")

        composition_plan: dict[str, Any] = {
            "positive_global_styles": positive_global,
            "negative_global_styles": ["vocals", "singing"] if instrumental else [],
            "sections": plan_sections,
        }
        if glue_loop:
            composition_plan["seamless_loop"] = True
            composition_plan["loop_transition"] = "[Glue]"

        return {
            "model_id": cleaned_model,
            "prompt": effective_prompt,
            "music_length_ms": int(duration_ms),
            "force_instrumental": bool(instrumental),
            "composition_plan": composition_plan,
        }

    async def compose_music(
        self,
        prompt: str,
        *,
        duration_ms: int = 30_000,
        model_id: str = MUSIC_MODEL_ID,
        instrumental: bool = True,
        glue_loop: bool = True,
        sections: list[dict[str, Any]] | None = None,
        output_format: str = "mp3_44100_192",
        api_key: str | None = None,
        save_to_vault_dir: Path | None = None,
        slug: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        """Compose music via POST /v1/music/detailed under the music concurrency semaphore (2)."""
        payload = self.build_music_payload(
            prompt,
            duration_ms=duration_ms,
            model_id=model_id,
            instrumental=instrumental,
            glue_loop=glue_loop,
            sections=sections,
        )

        safe_slug: str | None = None
        if save_to_vault_dir is not None:
            if not slug:
                raise ValueError("slug is required when save_to_vault_dir is specified")
            safe_slug = sanitize_vault_slug(slug)

        resolved_key = self._resolve_api_key(api_key)
        base_url = self._settings.elevenlabs_base_url.rstrip("/")
        quoted_format = urllib.parse.quote(output_format.strip(), safe="")
        url = f"{base_url}/v1/music/detailed?output_format={quoted_format}"
        headers = {
            "xi-api-key": resolved_key,
            "Content-Type": "application/json",
            "Accept": "*/*",
        }

        async with get_product_semaphore("music"):
            if client is not None:
                resp = await client.post(url, json=payload, headers=headers)
            else:
                async with httpx.AsyncClient(timeout=120.0) as owned_client:
                    resp = await owned_client.post(url, json=payload, headers=headers)
        resp.raise_for_status()

        content_type = resp.headers.get("content-type", "audio/mpeg")
        if "application/json" in content_type.lower():
            body = resp.json()
            audio_b64 = body.get("audio_base64")
            if not isinstance(audio_b64, str) or not audio_b64:
                raise ValueError("ElevenLabs /v1/music/detailed JSON response missing audio_base64")
            audio_bytes = base64.b64decode(audio_b64)
        else:
            audio_bytes = resp.content

        telemetry = parse_response_telemetry(resp.headers)
        duration_sec = int(duration_ms) / 1000.0
        est_credits = estimate_music_credits(duration_sec, model_id=model_id)
        est_usd = round((duration_sec / 60.0) * MUSIC_USD_PER_MINUTE, 6)

        audio_path: Path | None = None
        meta_path: Path | None = None
        if save_to_vault_dir is not None and safe_slug is not None:
            vault_root = Path(save_to_vault_dir).resolve()
            vault_root.mkdir(parents=True, exist_ok=True)
            ext = _extension_for_output_format(output_format)
            candidate_audio = (vault_root / f"{safe_slug}.{ext}").resolve()
            candidate_meta = (vault_root / f"{safe_slug}.meta.json").resolve()
            if candidate_audio.parent != vault_root or candidate_meta.parent != vault_root:
                raise ValueError(f"Vault path traversal rejected for slug '{slug}'")

            _atomic_write_bytes(candidate_audio, audio_bytes)
            sidecar = {
                "slug": safe_slug,
                "model_id": payload["model_id"],
                "prompt": payload["prompt"],
                "duration_ms": int(duration_ms),
                "instrumental": bool(instrumental),
                "glue_loop": bool(glue_loop),
                "output_format": output_format,
                "content_type": content_type,
                "sha256": hashlib.sha256(audio_bytes).hexdigest(),
                "bytes": len(audio_bytes),
                "request_id": telemetry["request_id"],
                "estimated_credits": est_credits,
                "estimated_usd": est_usd,
                "created_at": datetime.now(UTC).isoformat(),
            }
            _atomic_write_bytes(
                candidate_meta,
                json.dumps(sidecar, ensure_ascii=False, indent=2).encode("utf-8"),
            )
            audio_path = candidate_audio
            meta_path = candidate_meta

        return {
            "audio_bytes": audio_bytes,
            "content_type": content_type,
            "model_id": payload["model_id"],
            "duration_ms": int(duration_ms),
            "glue_loop": bool(glue_loop),
            "request_id": telemetry["request_id"],
            "telemetry": telemetry,
            "estimated_credits": est_credits,
            "estimated_usd": est_usd,
            "audio_path": audio_path,
            "meta_path": meta_path,
        }

    def plan_sfx_vault_harvest(
        self,
        sfx_specs: list[dict[str, Any]],
        music_specs: list[dict[str, Any]],
        *,
        promo_mult: float = 1.0,
    ) -> dict[str, Any]:
        """Estimate SFX v3 + Music v2.5 harvest cost and flag >=5s/auto SFX savings."""
        if promo_mult < 0:
            raise ValueError("promo_mult must be >= 0")

        sfx_items: list[dict[str, Any]] = []
        music_items: list[dict[str, Any]] = []
        optimization_flags: list[dict[str, Any]] = []
        sfx_total_credits = 0
        music_total_credits = 0
        music_total_usd = 0.0

        for idx, spec in enumerate(sfx_specs):
            model_id = str(spec.get("model_id") or SFX_MODEL_ID).strip()
            if model_id in DEPRECATED_SFX_MODELS:
                sunset = ELEVENLABS_DEPRECATED_MODELS.get(model_id, "2027-03-01")
                raise ValueError(
                    f"SFX model '{model_id}' is deprecated (sunsets {sunset}); "
                    f"use '{SFX_MODEL_ID}' instead"
                )
            duration_raw = spec.get("duration_seconds")
            duration_s = float(duration_raw) if duration_raw is not None else None
            credits = estimate_sfx_credits(duration_s, promo_mult=promo_mult)
            sfx_total_credits += credits
            item_name = str(spec.get("slug") or spec.get("name") or f"sfx_{idx}")
            sfx_items.append(
                {
                    "index": idx,
                    "name": item_name,
                    "model_id": model_id,
                    "duration_seconds": duration_s,
                    "credits": credits,
                }
            )
            if duration_s is None or duration_s >= 5.0:
                reason = (
                    "Missing manual duration_seconds (auto mode bills 200 cr flat; "
                    "setting manual duration <5s at 40 cr/s saves up to 80%)."
                    if duration_s is None
                    else (
                        f"Duration {duration_s:.2f}s >= 5.0s bills 200 cr flat; "
                        "trimming manual duration <5s (40 cr/s) saves up to 80%."
                    )
                )
                optimization_flags.append(
                    {
                        "index": idx,
                        "name": item_name,
                        "duration_seconds": duration_s,
                        "credits": credits,
                        "max_savings_pct": 80,
                        "reason": reason,
                    }
                )

        for idx, spec in enumerate(music_specs):
            model_id = str(spec.get("model_id") or MUSIC_MODEL_ID).strip()
            if model_id in DEPRECATED_MUSIC_MODELS:
                sunset = ELEVENLABS_DEPRECATED_MODELS.get(model_id, "2027-01-31")
                raise ValueError(
                    f"Music model '{model_id}' is deprecated (sunsets {sunset}); "
                    f"use '{MUSIC_MODEL_ID}' instead"
                )
            if spec.get("duration_seconds") is not None:
                duration_s = float(spec["duration_seconds"])
            elif spec.get("duration_ms") is not None:
                duration_s = float(spec["duration_ms"]) / 1000.0
            else:
                duration_s = 30.0
            credits = estimate_music_credits(duration_s, model_id=model_id, promo_mult=promo_mult)
            usd = round((duration_s / 60.0) * MUSIC_USD_PER_MINUTE * promo_mult, 6)
            music_total_credits += credits
            music_total_usd += usd
            item_name = str(spec.get("slug") or spec.get("name") or f"music_{idx}")
            music_items.append(
                {
                    "index": idx,
                    "name": item_name,
                    "model_id": model_id,
                    "duration_seconds": duration_s,
                    "credits": credits,
                    "usd": usd,
                }
            )

        return {
            "sfx_count": len(sfx_items),
            "music_count": len(music_items),
            "sfx_total_credits": sfx_total_credits,
            "music_total_credits": music_total_credits,
            "total_credits": sfx_total_credits + music_total_credits,
            "music_total_usd": round(music_total_usd, 6),
            "sfx_items": sfx_items,
            "music_items": music_items,
            "optimization_flags": optimization_flags,
        }
