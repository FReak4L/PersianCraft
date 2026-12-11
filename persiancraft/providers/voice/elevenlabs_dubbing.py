"""ElevenLabs Dubbing v2 multilingual client with SSRF-hardened webhook validation."""

from __future__ import annotations

import mimetypes
import urllib.parse
from collections.abc import Callable
from typing import Any

import httpx

from persiancraft.core.security import validate_external_url
from persiancraft.core.settings import Settings
from persiancraft.providers.voice.elevenlabs_rest import parse_response_telemetry

SUPPORTED_DUBBING_LANGS: frozenset[str] = frozenset({"fa", "en", "ar", "tr", "de", "fr", "es"})

__all__ = [
    "SUPPORTED_DUBBING_LANGS",
    "ElevenLabsDubbingV2Client",
]


def _guess_media_mime(filename: str) -> str:
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


class ElevenLabsDubbingV2Client:
    """Async client for ElevenLabs Dubbing v2 REST endpoints (/v1/dubbing)."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()

    def _resolve_api_key(self, api_key: str | None) -> str:
        resolved = api_key if api_key is not None else self._settings.get_elevenlabs_api_key()
        if not resolved or not resolved.strip():
            raise ValueError("ElevenLabs API key is required for Dubbing v2 requests")
        return resolved.strip()

    def build_dubbing_fields(
        self,
        source_lang: str,
        target_lang: str,
        *,
        name: str = "",
        watermark: bool = False,
        webhook_url: str | None = None,
        num_speakers: int = 1,
        url_resolver: Callable[[str], Any] | None = None,
    ) -> dict[str, Any]:
        """Validate dubbing parameters and SSRF-check webhook_url via validate_external_url."""
        src = source_lang.strip().lower() if isinstance(source_lang, str) else ""
        tgt = target_lang.strip().lower() if isinstance(target_lang, str) else ""
        if src not in SUPPORTED_DUBBING_LANGS:
            raise ValueError(
                f"Unsupported source_lang '{source_lang}'; supported: "
                f"{sorted(SUPPORTED_DUBBING_LANGS)}"
            )
        if tgt not in SUPPORTED_DUBBING_LANGS:
            raise ValueError(
                f"Unsupported target_lang '{target_lang}'; supported: "
                f"{sorted(SUPPORTED_DUBBING_LANGS)}"
            )
        if src == tgt:
            raise ValueError(f"source_lang and target_lang must differ (both '{src}')")
        if int(num_speakers) < 1:
            raise ValueError("num_speakers must be >= 1")

        fields: dict[str, Any] = {
            "source_lang": src,
            "target_lang": tgt,
            "num_speakers": int(num_speakers),
            "watermark": bool(watermark),
        }
        if name and name.strip():
            fields["name"] = name.strip()

        if webhook_url is not None and webhook_url.strip():
            validated_url = validate_external_url(webhook_url, resolver=url_resolver)
            fields["webhook_url"] = validated_url

        return fields

    async def create_dubbing_job(
        self,
        media_bytes: bytes,
        source_lang: str,
        target_lang: str,
        *,
        filename: str = "input.mp4",
        name: str = "",
        watermark: bool = False,
        webhook_url: str | None = None,
        num_speakers: int = 1,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
        url_resolver: Callable[[str], Any] | None = None,
    ) -> dict[str, Any]:
        """Submit a dubbing job via POST /v1/dubbing."""
        if not media_bytes:
            raise ValueError("media_bytes must be non-empty")

        fields = self.build_dubbing_fields(
            source_lang,
            target_lang,
            name=name,
            watermark=watermark,
            webhook_url=webhook_url,
            num_speakers=num_speakers,
            url_resolver=url_resolver,
        )
        resolved_key = self._resolve_api_key(api_key)

        form_data: dict[str, str] = {
            "source_lang": str(fields["source_lang"]),
            "target_lang": str(fields["target_lang"]),
            "num_speakers": str(fields["num_speakers"]),
            "watermark": "true" if fields["watermark"] else "false",
        }
        if "name" in fields:
            form_data["name"] = str(fields["name"])
        if "webhook_url" in fields:
            form_data["webhook_url"] = str(fields["webhook_url"])

        base_url = self._settings.elevenlabs_base_url.rstrip("/")
        url = f"{base_url}/v1/dubbing"
        headers = {"xi-api-key": resolved_key, "Accept": "application/json"}
        files = {"file": (filename, media_bytes, _guess_media_mime(filename))}

        if client is not None:
            resp = await client.post(url, data=form_data, files=files, headers=headers)
        else:
            async with httpx.AsyncClient(timeout=120.0) as owned_client:
                resp = await owned_client.post(url, data=form_data, files=files, headers=headers)
        resp.raise_for_status()
        body = resp.json()
        result = dict(body) if isinstance(body, dict) else {"response": body}
        result["telemetry"] = parse_response_telemetry(resp.headers)
        return result

    async def get_dubbing_status(
        self,
        dubbing_id: str,
        *,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        """Poll dubbing job status via GET /v1/dubbing/{dubbing_id}."""
        if not isinstance(dubbing_id, str) or not dubbing_id.strip():
            raise ValueError("dubbing_id must be a non-empty string")
        resolved_key = self._resolve_api_key(api_key)
        quoted_id = urllib.parse.quote(dubbing_id.strip(), safe="")
        base_url = self._settings.elevenlabs_base_url.rstrip("/")
        url = f"{base_url}/v1/dubbing/{quoted_id}"
        headers = {"xi-api-key": resolved_key, "Accept": "application/json"}

        if client is not None:
            resp = await client.get(url, headers=headers)
        else:
            async with httpx.AsyncClient(timeout=30.0) as owned_client:
                resp = await owned_client.get(url, headers=headers)
        resp.raise_for_status()
        body = resp.json()
        result = dict(body) if isinstance(body, dict) else {"response": body}
        result["telemetry"] = parse_response_telemetry(resp.headers)
        return result

    async def download_dubbed_audio(
        self,
        dubbing_id: str,
        target_lang: str,
        *,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        """Download completed dubbed audio via GET /v1/dubbing/{dubbing_id}/audio/{lang}."""
        if not isinstance(dubbing_id, str) or not dubbing_id.strip():
            raise ValueError("dubbing_id must be a non-empty string")
        tgt = target_lang.strip().lower() if isinstance(target_lang, str) else ""
        if tgt not in SUPPORTED_DUBBING_LANGS:
            raise ValueError(
                f"Unsupported target_lang '{target_lang}'; supported: "
                f"{sorted(SUPPORTED_DUBBING_LANGS)}"
            )

        resolved_key = self._resolve_api_key(api_key)
        cleaned_id = dubbing_id.strip()
        quoted_id = urllib.parse.quote(cleaned_id, safe="")
        quoted_lang = urllib.parse.quote(tgt, safe="")
        base_url = self._settings.elevenlabs_base_url.rstrip("/")
        url = f"{base_url}/v1/dubbing/{quoted_id}/audio/{quoted_lang}"
        headers = {"xi-api-key": resolved_key, "Accept": "*/*"}

        if client is not None:
            resp = await client.get(url, headers=headers)
        else:
            async with httpx.AsyncClient(timeout=120.0) as owned_client:
                resp = await owned_client.get(url, headers=headers)
        resp.raise_for_status()

        return {
            "audio_bytes": resp.content,
            "content_type": resp.headers.get("content-type", "audio/mpeg"),
            "dubbing_id": cleaned_id,
            "target_lang": tgt,
            "telemetry": parse_response_telemetry(resp.headers),
        }
