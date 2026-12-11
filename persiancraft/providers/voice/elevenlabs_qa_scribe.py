"""ElevenLabs Scribe v3 Persian QA transcription, WER scoring, and Content Provenance."""

from __future__ import annotations

import mimetypes
import re
from typing import Any

import httpx

from persiancraft.core.persian import NBSP, normalize_persian, strip_audio_tags
from persiancraft.core.settings import Settings
from persiancraft.providers.voice.elevenlabs_rest import (
    parse_response_telemetry,
    validate_elevenlabs_base_url,
)

SCRIBE_MODEL_ID: str = "scribe_v3"
MAX_SCRIBE_KEYTERMS: int = 1000

_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670]")
_PUNCT_RE = re.compile(r"[.,،؛!؟:?…\"'«»()\[\]{}<>/\\|~`@#$%^&*+=\-–—_]+")

__all__ = [
    "MAX_SCRIBE_KEYTERMS",
    "SCRIBE_MODEL_ID",
    "ElevenLabsScribeV3Client",
    "compute_persian_wer",
]


def _tokenize_persian_for_wer(text: str) -> list[str]:
    """Normalize Persian text, strip audio/IPA tags, diacritics, and punctuation into words."""
    if not text:
        return []
    stripped, _ = strip_audio_tags(text)
    normalized = normalize_persian(stripped).replace(NBSP, " ")
    no_diacritics = _DIACRITICS_RE.sub("", normalized)
    no_punct = _PUNCT_RE.sub(" ", no_diacritics).lower()
    return [tok for tok in no_punct.split() if tok]


def compute_persian_wer(reference: str, hypothesis: str) -> dict[str, Any]:
    """Compute exact word-level Persian WER via Levenshtein DP after normalization."""
    ref_words = _tokenize_persian_for_wer(reference)
    hyp_words = _tokenize_persian_for_wer(hypothesis)

    m = len(ref_words)
    n = len(hyp_words)

    if m == 0:
        return {
            "wer": 0.0 if n == 0 else 1.0,
            "substitutions": 0,
            "deletions": 0,
            "insertions": n,
            "ref_words": 0,
            "hyp_words": n,
        }

    # dp[i][j] = (distance, op) where op in {'M', 'S', 'D', 'I'}
    dp: list[list[int]] = [[0] * (n + 1) for _ in range(m + 1)]
    ops: list[list[str]] = [[""] * (n + 1) for _ in range(m + 1)]

    for i in range(1, m + 1):
        dp[i][0] = i
        ops[i][0] = "D"
    for j in range(1, n + 1):
        dp[0][j] = j
        ops[0][j] = "I"

    for i in range(1, m + 1):
        r_tok = ref_words[i - 1]
        for j in range(1, n + 1):
            if r_tok == hyp_words[j - 1]:
                dp[i][j] = dp[i - 1][j - 1]
                ops[i][j] = "M"
            else:
                sub_cost = dp[i - 1][j - 1] + 1
                del_cost = dp[i - 1][j] + 1
                ins_cost = dp[i][j - 1] + 1
                best = min(sub_cost, del_cost, ins_cost)
                dp[i][j] = best
                if best == sub_cost:
                    ops[i][j] = "S"
                elif best == del_cost:
                    ops[i][j] = "D"
                else:
                    ops[i][j] = "I"

    substitutions = 0
    deletions = 0
    insertions = 0
    i, j = m, n
    while i > 0 or j > 0:
        op = ops[i][j]
        if op == "M":
            i -= 1
            j -= 1
        elif op == "S":
            substitutions += 1
            i -= 1
            j -= 1
        elif op == "D":
            deletions += 1
            i -= 1
        elif op == "I":
            insertions += 1
            j -= 1
        else:
            break

    wer = round((substitutions + deletions + insertions) / float(m), 6)
    return {
        "wer": wer,
        "substitutions": substitutions,
        "deletions": deletions,
        "insertions": insertions,
        "ref_words": m,
        "hyp_words": n,
    }


def _guess_audio_mime(filename: str) -> str:
    guessed, _ = mimetypes.guess_type(filename)
    return guessed or "application/octet-stream"


class ElevenLabsScribeV3Client:
    """ElevenLabs Scribe v3 Speech-to-Text QA and Content Provenance watermark client."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()

    def _resolve_api_key(self, api_key: str | None) -> str:
        resolved = api_key if api_key is not None else self._settings.get_elevenlabs_api_key()
        if not resolved or not resolved.strip():
            raise ValueError("ElevenLabs API key is required for Scribe v3 requests")
        return resolved.strip()

    def build_transcribe_fields(
        self,
        *,
        language_code: str = "fa",
        keyterms: list[str] | None = None,
        timestamps_granularity: str = "word",
        diarize: bool = False,
    ) -> dict[str, Any]:
        """Build Scribe v3 transcription fields, deduplicating and capping keyterms <= 1000."""
        fields: dict[str, Any] = {
            "model_id": SCRIBE_MODEL_ID,
            "language_code": language_code.strip() if language_code else "fa",
            "timestamps_granularity": timestamps_granularity.strip() or "word",
            "diarize": bool(diarize),
        }
        if keyterms:
            deduped: list[str] = []
            seen: set[str] = set()
            for raw in keyterms:
                term = str(raw).strip()
                if not term or term in seen:
                    continue
                seen.add(term)
                deduped.append(term)
                if len(deduped) >= MAX_SCRIBE_KEYTERMS:
                    break
            if deduped:
                fields["keyterms"] = deduped
        return fields

    async def transcribe(
        self,
        audio_bytes: bytes,
        filename: str = "clip.wav",
        *,
        language_code: str = "fa",
        keyterms: list[str] | None = None,
        timestamps_granularity: str = "word",
        diarize: bool = False,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        """Transcribe audio via POST /v1/speech-to-text using scribe_v3."""
        if not audio_bytes:
            raise ValueError("audio_bytes must be non-empty")
        resolved_key = self._resolve_api_key(api_key)
        fields = self.build_transcribe_fields(
            language_code=language_code,
            keyterms=keyterms,
            timestamps_granularity=timestamps_granularity,
            diarize=diarize,
        )

        form_data: dict[str, Any] = {
            "model_id": str(fields["model_id"]),
            "language_code": str(fields["language_code"]),
            "timestamps_granularity": str(fields["timestamps_granularity"]),
            "diarize": "true" if fields["diarize"] else "false",
        }
        if fields.get("keyterms"):
            form_data["keyterms"] = list(fields["keyterms"])

        base_url = validate_elevenlabs_base_url(self._settings.elevenlabs_base_url)
        url = f"{base_url}/v1/speech-to-text"
        headers = {"xi-api-key": resolved_key, "Accept": "application/json"}
        files = {"file": (filename, audio_bytes, _guess_audio_mime(filename))}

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

    async def verify_content_provenance(
        self,
        audio_bytes: bytes,
        filename: str = "clip.mp3",
        *,
        api_key: str | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> dict[str, Any]:
        """Verify ElevenLabs Content Provenance audio watermark (Beta)."""
        if not audio_bytes:
            raise ValueError("audio_bytes must be non-empty")
        resolved_key = self._resolve_api_key(api_key)
        base_url = validate_elevenlabs_base_url(self._settings.elevenlabs_base_url)
        url = f"{base_url}/v1/content-provenance/watermark"
        headers = {"xi-api-key": resolved_key, "Accept": "application/json"}
        files = {"file": (filename, audio_bytes, _guess_audio_mime(filename))}

        if client is not None:
            resp = await client.post(url, files=files, headers=headers)
        else:
            async with httpx.AsyncClient(timeout=60.0) as owned_client:
                resp = await owned_client.post(url, files=files, headers=headers)
        resp.raise_for_status()
        body = resp.json()
        result = dict(body) if isinstance(body, dict) else {"response": body}
        result["telemetry"] = parse_response_telemetry(resp.headers)
        return result
