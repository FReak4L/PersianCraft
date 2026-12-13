"""ElevenLabs Dubbing v2 multilingual client with SSRF-hardened webhook validation."""

from __future__ import annotations

import mimetypes
import urllib.parse
from collections.abc import Callable
from typing import Any

import httpx

from persiancraft.core.security import ssrf_safe_fetch, validate_external_url
from persiancraft.core.settings import Settings
from persiancraft.providers.voice.elevenlabs_rest import (
    parse_response_telemetry,
    validate_elevenlabs_base_url,
)

DUBBING_MODEL_ID: str = "dubbing_v2"
SUPPORTED_DUBBING_LANGS: frozenset[str] = frozenset({"fa", "en", "ar", "tr", "de", "fr", "es"})

__all__ = [
    "DUBBING_MODEL_ID",
    "SUPPORTED_DUBBING_LANGS",
    "ElevenLabsDubbingV2Client",
]


def _guess_media_mime(filename: str) -> str:
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


class _NonOwningAsyncTransport(httpx.AsyncBaseTransport):
    """Wrap a borrowed AsyncBaseTransport so short-lived clients cannot close it."""

    def __init__(self, inner: httpx.AsyncBaseTransport) -> None:
        self._inner = inner

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        return await self._inner.handle_async_request(request)

    async def aclose(self) -> None:
        return None


class ElevenLabsDubbingV2Client:
    """Async client for ElevenLabs Dubbing v2 project endpoints (/v1/dubbing/project)."""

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
            "model_id": DUBBING_MODEL_ID,
            "source_language": src,
            "target_language": tgt,
            "num_speakers": int(num_speakers),
            "watermark": bool(watermark),
        }
        if name and name.strip():
            fields["reference"] = name.strip()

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
        """Create a Dubbing v2 project via POST /v1/dubbing/project (`model_id='dubbing_v2'`)."""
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
        base_url = validate_elevenlabs_base_url(self._settings.elevenlabs_base_url)
        resolved_key = self._resolve_api_key(api_key)

        form_data: dict[str, str] = {
            "model_id": str(fields["model_id"]),
            "source_language": str(fields["source_language"]),
            "target_language": str(fields["target_language"]),
            "num_speakers": str(fields["num_speakers"]),
            "watermark": "true" if fields["watermark"] else "false",
        }
        if "reference" in fields:
            form_data["reference"] = str(fields["reference"])
        if "webhook_url" in fields:
            form_data["webhook_url"] = str(fields["webhook_url"])

        url = f"{base_url}/v1/dubbing/project"
        headers = {"xi-api-key": resolved_key, "Accept": "application/json"}
        files = {"file": (filename, media_bytes, _guess_media_mime(filename))}

        if client is not None:
            resp = await client.post(
                url, data=form_data, files=files, headers=headers, follow_redirects=False
            )
        else:
            async with httpx.AsyncClient(timeout=120.0, follow_redirects=False) as owned_client:
                resp = await owned_client.post(
                    url, data=form_data, files=files, headers=headers, follow_redirects=False
                )
        resp.raise_for_status()
        body = resp.json()
        result = dict(body) if isinstance(body, dict) else {"response": body}
        result["telemetry"] = parse_response_telemetry(resp.headers)
        return result

    async def add_target_language(
        self,
        project_id: str,
        target_lang: str,
        *,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        """Queue a target language via POST /v1/dubbing/project/{id}/language."""
        if not isinstance(project_id, str) or not project_id.strip():
            raise ValueError("project_id must be a non-empty string")
        tgt = target_lang.strip().lower() if isinstance(target_lang, str) else ""
        if tgt not in SUPPORTED_DUBBING_LANGS:
            raise ValueError(
                f"Unsupported target_lang '{target_lang}'; supported: "
                f"{sorted(SUPPORTED_DUBBING_LANGS)}"
            )
        base_url = validate_elevenlabs_base_url(self._settings.elevenlabs_base_url)
        resolved_key = self._resolve_api_key(api_key)
        quoted_id = urllib.parse.quote(project_id.strip(), safe="")
        url = f"{base_url}/v1/dubbing/project/{quoted_id}/language"
        headers = {
            "xi-api-key": resolved_key,
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        payload = {"target_language": tgt, "model_id": DUBBING_MODEL_ID}

        if client is not None:
            resp = await client.post(url, json=payload, headers=headers, follow_redirects=False)
        else:
            async with httpx.AsyncClient(timeout=60.0, follow_redirects=False) as owned_client:
                resp = await owned_client.post(
                    url, json=payload, headers=headers, follow_redirects=False
                )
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
        """Poll Dubbing v2 project status via GET /v1/dubbing/project/{project_id}."""
        if not isinstance(dubbing_id, str) or not dubbing_id.strip():
            raise ValueError("dubbing_id must be a non-empty string")
        base_url = validate_elevenlabs_base_url(self._settings.elevenlabs_base_url)
        resolved_key = self._resolve_api_key(api_key)
        quoted_id = urllib.parse.quote(dubbing_id.strip(), safe="")
        url = f"{base_url}/v1/dubbing/project/{quoted_id}"
        headers = {"xi-api-key": resolved_key, "Accept": "application/json"}

        if client is not None:
            resp = await client.get(url, headers=headers, follow_redirects=False)
        else:
            async with httpx.AsyncClient(timeout=30.0, follow_redirects=False) as owned_client:
                resp = await owned_client.get(url, headers=headers, follow_redirects=False)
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
        signed_download_url: str | None = None,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
        url_resolver: Callable[[str], Any] | None = None,
    ) -> dict[str, Any]:
        """Download completed Dubbing v2 audio via project endpoint or SSRF-checked signed URL."""
        if not isinstance(dubbing_id, str) or not dubbing_id.strip():
            raise ValueError("dubbing_id must be a non-empty string")
        tgt = target_lang.strip().lower() if isinstance(target_lang, str) else ""
        if tgt not in SUPPORTED_DUBBING_LANGS:
            raise ValueError(
                f"Unsupported target_lang '{target_lang}'; supported: "
                f"{sorted(SUPPORTED_DUBBING_LANGS)}"
            )

        cleaned_id = dubbing_id.strip()
        if signed_download_url and signed_download_url.strip():
            raw_transport = getattr(client, "_transport", None) if client is not None else None
            transport: httpx.AsyncBaseTransport | None = (
                _NonOwningAsyncTransport(raw_transport)
                if isinstance(raw_transport, httpx.AsyncBaseTransport)
                else None
            )
            fetched = await ssrf_safe_fetch(
                signed_download_url,
                headers={"Accept": "*/*"},
                timeout=120.0,
                max_bytes=50 * 1024 * 1024,
                resolver=url_resolver,
                transport=transport,
            )
            resp_headers = httpx.Headers(fetched["headers"])
            if int(fetched["status_code"]) >= 400:
                req = httpx.Request("GET", str(fetched["url"]))
                err_resp = httpx.Response(
                    int(fetched["status_code"]),
                    headers=resp_headers,
                    content=fetched["content"],
                    request=req,
                )
                err_resp.raise_for_status()
            return {
                "audio_bytes": fetched["content"],
                "content_type": resp_headers.get("content-type", "audio/mpeg"),
                "dubbing_id": cleaned_id,
                "target_lang": tgt,
                "telemetry": parse_response_telemetry(resp_headers),
            }

        base_url = validate_elevenlabs_base_url(self._settings.elevenlabs_base_url)
        resolved_key = self._resolve_api_key(api_key)
        quoted_id = urllib.parse.quote(cleaned_id, safe="")
        quoted_lang = urllib.parse.quote(tgt, safe="")
        url = f"{base_url}/v1/dubbing/project/{quoted_id}/language/{quoted_lang}/audio"
        headers = {"xi-api-key": resolved_key, "Accept": "*/*"}

        if client is not None:
            resp = await client.get(url, headers=headers, follow_redirects=False)
        else:
            async with httpx.AsyncClient(timeout=120.0, follow_redirects=False) as owned_client:
                resp = await owned_client.get(url, headers=headers, follow_redirects=False)
        resp.raise_for_status()

        return {
            "audio_bytes": resp.content,
            "content_type": resp.headers.get("content-type", "audio/mpeg"),
            "dubbing_id": cleaned_id,
            "target_lang": tgt,
            "telemetry": parse_response_telemetry(resp.headers),
        }
