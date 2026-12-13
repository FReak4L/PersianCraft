"""ElevenLabs Scribe v3 Persian QA transcription, WER scoring, and Content Provenance."""

from __future__ import annotations

import mimetypes
import re
from collections.abc import Sequence
from typing import Any

import httpx

from persiancraft.core.persian import NBSP, ZWNJ, normalize_persian, strip_audio_tags
from persiancraft.core.settings import Settings
from persiancraft.providers.persian_nlp.adapters import ParsiNormTtsVerbalizer
from persiancraft.providers.voice.elevenlabs_rest import (
    parse_response_telemetry,
    validate_elevenlabs_base_url,
)

SCRIBE_MODEL_ID: str = "scribe_v3"
MAX_SCRIBE_KEYTERMS: int = 1000
MAX_SCRIBE_KEYTERM_CHARS: int = 50

_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670]")
_PUNCT_RE = re.compile(r"[.,،؛!؟:?…\"'«»()\[\]{}<>/\\|~`@#$%^&*+=\-–—_]+")
_ASR_DIGIT_TABLE = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
_ASR_CHAR_FOLD_TABLE = str.maketrans(
    {
        "آ": "ا",
        "أ": "ا",
        "إ": "ا",
        "ٱ": "ا",
        "ؤ": "و",
        "ئ": "ی",
        "ة": "ه",
        "ۀ": "ه",
    }
)
_ASR_PREFIX_CLITIC_RE = re.compile(r"(?<![\u0600-\u06ff])((?:بر)?ن?می)\s+(?=[\u0600-\u06ff])")
_ASR_SUFFIX_CLITIC_RE = re.compile(
    r"(?<=[\u0600-\u06ff]{2})\s+(ها(?:ی(?:ی|م|ت|ش|مان|تان|شان)?)?|تر(?:ین)?)(?![\u0600-\u06ff])"
)
_CER_STRIP_RE = re.compile(rf"[\s{ZWNJ}]+")
_ASR_VERBALIZER = ParsiNormTtsVerbalizer()

__all__ = [
    "MAX_SCRIBE_KEYTERMS",
    "MAX_SCRIBE_KEYTERM_CHARS",
    "SCRIBE_MODEL_ID",
    "ElevenLabsScribeV3Client",
    "compute_persian_wer",
]


def _normalize_persian_asr(text: str, *, verbalize_numbers: bool = True) -> str:
    """Symmetric Persian ASR normalizer folding digits, Hamza/Alef/Heh, ZWNJ & split clitics."""
    if not text:
        return ""
    stripped, _ = strip_audio_tags(text)
    out = normalize_persian(stripped).replace(NBSP, " ")
    out = out.translate(_ASR_DIGIT_TABLE)
    if verbalize_numbers:
        out = _ASR_VERBALIZER.verbalize(out)
    out = _DIACRITICS_RE.sub("", out)
    out = out.translate(_ASR_CHAR_FOLD_TABLE)
    out = _PUNCT_RE.sub(" ", out).lower()
    out = out.replace(ZWNJ, "")
    out = _ASR_PREFIX_CLITIC_RE.sub(r"\1", out)
    out = _ASR_SUFFIX_CLITIC_RE.sub(r"\1", out)
    return " ".join(out.split())


def _levenshtein_distance(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Compute exact Levenshtein edit distance in O(min(len(a), len(b))) memory."""
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return len(seq_a)
    prev = list(range(len(seq_b) + 1))
    for i, a_item in enumerate(seq_a, start=1):
        curr = [i]
        for j, b_item in enumerate(seq_b, start=1):
            cost = 0 if a_item == b_item else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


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
    """Compute strict Persian WER plus normalized ASR WER and CER."""
    ref_words = _tokenize_persian_for_wer(reference)
    hyp_words = _tokenize_persian_for_wer(hypothesis)

    norm_ref = _normalize_persian_asr(reference)
    norm_hyp = _normalize_persian_asr(hypothesis)
    norm_ref_words = norm_ref.split()
    norm_hyp_words = norm_hyp.split()
    if not norm_ref_words:
        wer_normalized = 0.0 if not norm_hyp_words else 1.0
    else:
        wer_normalized = round(
            _levenshtein_distance(norm_ref_words, norm_hyp_words) / float(len(norm_ref_words)),
            6,
        )

    ref_chars = _CER_STRIP_RE.sub("", norm_ref)
    hyp_chars = _CER_STRIP_RE.sub("", norm_hyp)
    if not ref_chars:
        cer = 0.0 if not hyp_chars else 1.0
    else:
        cer = round(_levenshtein_distance(ref_chars, hyp_chars) / float(len(ref_chars)), 6)

    m = len(ref_words)
    n = len(hyp_words)

    if m == 0:
        return {
            "wer": 0.0 if n == 0 else 1.0,
            "wer_normalized": wer_normalized,
            "cer": cer,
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
        "wer_normalized": wer_normalized,
        "cer": cer,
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
                if not term:
                    continue
                if len(term) > MAX_SCRIBE_KEYTERM_CHARS:
                    clipped = term[:MAX_SCRIBE_KEYTERM_CHARS]
                    if " " in clipped and term[MAX_SCRIBE_KEYTERM_CHARS] != " ":
                        word_trimmed = clipped.rsplit(" ", 1)[0].strip()
                        term = word_trimmed or clipped.strip()
                    else:
                        term = clipped.strip()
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
            resp = await client.post(url, files=files, headers=headers, follow_redirects=False)
        else:
            async with httpx.AsyncClient(timeout=60.0, follow_redirects=False) as owned_client:
                resp = await owned_client.post(
                    url, files=files, headers=headers, follow_redirects=False
                )
        resp.raise_for_status()
        body = resp.json()
        result = dict(body) if isinstance(body, dict) else {"response": body}
        result["telemetry"] = parse_response_telemetry(resp.headers)
        return result
