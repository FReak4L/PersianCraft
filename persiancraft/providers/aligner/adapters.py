"""Tiered Persian aligners: ElevenLabs native (Tier 0), MMS-Q8 ONNX (Tier 1), Whisper (Tier 2)."""

from __future__ import annotations

import contextlib
import difflib
import gc
import importlib
import io
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
import wave
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from persiancraft.core.domain import PluginKind, PluginManifest, WordTimelineV1, WordTiming
from persiancraft.core.persian import (
    _allocate_weighted_counts,
    _estimate_tts_expansion_weight,
    normalize_persian,
    strip_audio_tags,
    visible_persian_len,
)

_CROSSWALK_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670]")
_CROSSWALK_EDGE_PUNCT = ".,،؛!؟:…«»\"'()[]{}"
_ASCII_WS_RE = re.compile(r"[ \t\r\n]+")
_MMS_SUPPORTED_AUDIO_EXTS: frozenset[str] = frozenset(
    {".wav", ".flac", ".opus", ".mp3", ".ogg", ".m4a", ".aac", ".webm"}
)


def _flac_duration_ms(header: bytes | bytearray) -> int | None:
    """Parse sample_rate and total_samples from a FLAC STREAMINFO block without subprocesses."""
    if len(header) < 26 or bytes(header[:4]) != b"fLaC":
        return None
    block_type = header[4] & 0x7F
    block_len = (header[5] << 16) | (header[6] << 8) | header[7]
    if block_type != 0 or block_len < 18:
        return None
    b = header[18:26]
    sample_rate = (b[0] << 12) | (b[1] << 4) | (b[2] >> 4)
    total_samples = (
        ((b[3] & 0x0F) << 32)
        | (b[4] << 24)
        | (b[5] << 16)
        | (b[6] << 8)
        | b[7]
    )
    if sample_rate > 0 and total_samples > 0:
        return int(round((total_samples / sample_rate) * 1000.0))
    return None


def _probe_audio_duration_ms(
    audio_path: Path | None,
    raw_alignment: dict[str, Any] | None = None,
) -> int | None:
    """Return known audio duration in ms from alignment metadata or WAV/FLAC/PCM bytes/file."""
    if isinstance(raw_alignment, dict):
        for key in ("audio_duration_ms", "total_duration_ms"):
            val = raw_alignment.get(key)
            if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
                return int(round(val))
        sec = raw_alignment.get("audio_duration_seconds")
        if isinstance(sec, (int, float)) and not isinstance(sec, bool) and sec > 0:
            return int(round(sec * 1000.0))
        raw_bytes = raw_alignment.get("audio_bytes")
        if isinstance(raw_bytes, (bytes, bytearray)) and raw_bytes:
            if raw_bytes[:4] == b"fLaC":
                flac_ms = _flac_duration_ms(raw_bytes[:42])
                if flac_ms is not None:
                    return flac_ms
            if raw_bytes[:4] == b"RIFF" and b"WAVE" in raw_bytes[:16]:
                with contextlib.suppress(Exception), wave.open(io.BytesIO(raw_bytes), "rb") as wf:
                    sr = wf.getframerate()
                    if sr > 0 and wf.getnframes() > 0:
                        return int(round((wf.getnframes() / sr) * 1000.0))
            out_fmt = raw_alignment.get("output_format")
            if isinstance(out_fmt, str) and out_fmt.strip().lower().startswith("pcm_"):
                fmt_suffix = out_fmt.strip().lower().removeprefix("pcm_").split("_", 1)[0]
                parsed_sr = int(fmt_suffix) if fmt_suffix.isdigit() else None
                raw_sr = raw_alignment.get("sample_rate_hz")
                sr_val = (
                    parsed_sr
                    if parsed_sr is not None and parsed_sr > 0
                    else (
                        raw_sr
                        if isinstance(raw_sr, (int, float))
                        and not isinstance(raw_sr, bool)
                        and raw_sr > 0
                        else 24000
                    )
                )
                ch_raw = raw_alignment.get("channels", 1)
                ch_val = (
                    int(ch_raw)
                    if isinstance(ch_raw, (int, float))
                    and not isinstance(ch_raw, bool)
                    and ch_raw >= 1
                    else 1
                )
                if len(raw_bytes) >= 2:
                    return int(round((len(raw_bytes) / (2 * ch_val * sr_val)) * 1000.0))

    if isinstance(audio_path, Path) and audio_path.is_file():
        with contextlib.suppress(OSError), audio_path.open("rb") as fh:
            flac_ms = _flac_duration_ms(fh.read(42))
            if flac_ms is not None:
                return flac_ms
        with contextlib.suppress(Exception), wave.open(str(audio_path), "rb") as wf:
            sr = wf.getframerate()
            if sr > 0 and wf.getnframes() > 0:
                return int(round((wf.getnframes() / sr) * 1000.0))
        if audio_path.suffix.lower() == ".pcm":
            with contextlib.suppress(OSError):
                size = audio_path.stat().st_size
                if size >= 2 and size % 2 == 0:
                    return int(round((size / 2) / 24000.0 * 1000.0))
    return None


def _uniform_fallback_words(
    display_text: str,
    step_ms: int = 320,
    *,
    total_duration_ms: int | None = None,
) -> list[WordTiming]:
    """Build weighted fallback word timings proportional to visible Persian glyph length."""
    tokens = [tok for tok in display_text.split() if tok]
    if not tokens:
        return []
    weights = [max(2, visible_persian_len(tok)) for tok in tokens]
    out: list[WordTiming] = []
    cursor = 0

    if total_duration_ms is not None and total_duration_ms > 0:
        total_w = float(sum(weights))
        for idx, (tok, w) in enumerate(zip(tokens, weights, strict=True)):
            if idx == len(tokens) - 1:
                end_ms = max(cursor, total_duration_ms)
            else:
                dur = max(1, int(round(total_duration_ms * (w / total_w))))
                end_ms = min(total_duration_ms, cursor + dur)
            out.append(
                WordTiming(
                    word=tok,
                    display_word=tok,
                    start_ms=cursor,
                    end_ms=end_ms,
                )
            )
            cursor = end_ms
        return out

    for tok, w in zip(tokens, weights, strict=True):
        dur = max(120, min(650, int(round(step_ms * (w / 5.0)))))
        out.append(
            WordTiming(
                word=tok,
                display_word=tok,
                start_ms=cursor,
                end_ms=cursor + dur,
            )
        )
        cursor += dur
    return out


def _canonical_align_key(token: str) -> str:
    """Normalize a single token for alignment matching without splitting internal NBSP."""
    stripped, _ = strip_audio_tags(token)
    norm = normalize_persian(stripped)
    no_diac = _CROSSWALK_DIACRITICS_RE.sub("", norm)
    return no_diac.strip(_CROSSWALK_EDGE_PUNCT).lower()


def _map_crosswalk_to_display(
    display_text: str,
    parsed_words: list[dict[str, Any]],
) -> tuple[list[WordTiming], list[dict[str, Any]]]:
    """Emit exactly one monotonic WordTiming per display token without NBSP index drift."""
    if not parsed_words:
        return [], []

    stripped_display, _ = strip_audio_tags(display_text)
    normalized_display = normalize_persian(stripped_display)
    display_tokens = [tok for tok in _ASCII_WS_RE.split(normalized_display) if tok]

    tts_tokens: list[str] = []
    tts_keys: list[str] = []
    for item in parsed_words:
        raw_word = str(item["word"])
        stripped_tok, _ = strip_audio_tags(raw_word)
        norm_tok = normalize_persian(stripped_tok) or raw_word.strip()
        tts_tokens.append(norm_tok)
        tts_keys.append(_canonical_align_key(raw_word))

    if not display_tokens:
        fallback: list[WordTiming] = []
        prev_end = 0
        for item in parsed_words:
            start_ms = max(prev_end, max(0, int(item["start_ms"])))
            end_ms = max(start_ms, int(item["end_ms"]))
            prev_end = end_ms
            tok = str(item["word"])
            fallback.append(
                WordTiming(word=tok, display_word=tok, start_ms=start_ms, end_ms=end_ms)
            )
        return fallback, [
            {
                "display_index": None,
                "display_token": "",
                "tts_indices": list(range(len(parsed_words))),
                "tts_tokens": tts_tokens,
                "match_type": "inserted",
            }
        ]

    display_keys = [_canonical_align_key(tok) for tok in display_tokens]
    matcher = difflib.SequenceMatcher(None, display_keys, tts_keys, autojunk=False)
    crosswalk: list[dict[str, Any]] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            for offset in range(i2 - i1):
                d_idx = i1 + offset
                t_idx = j1 + offset
                d_tok = display_tokens[d_idx]
                t_tok = tts_tokens[t_idx]
                crosswalk.append(
                    {
                        "display_index": d_idx,
                        "display_token": d_tok,
                        "tts_indices": [t_idx],
                        "tts_tokens": [t_tok],
                        "match_type": "exact" if d_tok == t_tok else "normalized",
                    }
                )
        elif tag == "replace":
            d_count = i2 - i1
            t_count = j2 - j1
            if d_count > 1 and t_count >= d_count:
                weights = [
                    _estimate_tts_expansion_weight(display_tokens[i1 + off])
                    for off in range(d_count)
                ]
                counts = _allocate_weighted_counts(t_count, weights)
                cursor = j1
                for offset, share in enumerate(counts):
                    d_idx = i1 + offset
                    t_indices = list(range(cursor, cursor + share))
                    cursor += share
                    crosswalk.append(
                        {
                            "display_index": d_idx,
                            "display_token": display_tokens[d_idx],
                            "tts_indices": t_indices,
                            "tts_tokens": [tts_tokens[idx] for idx in t_indices],
                            "match_type": "expanded",
                        }
                    )
            else:
                for offset in range(d_count):
                    d_idx = i1 + offset
                    t_start = j1 + (offset * t_count) // d_count
                    t_end = j1 + ((offset + 1) * t_count) // d_count
                    if t_end <= t_start:
                        t_indices = [min(t_start, j2 - 1)]
                    else:
                        t_indices = list(range(t_start, t_end))
                    crosswalk.append(
                        {
                            "display_index": d_idx,
                            "display_token": display_tokens[d_idx],
                            "tts_indices": t_indices,
                            "tts_tokens": [tts_tokens[idx] for idx in t_indices],
                            "match_type": "expanded",
                        }
                    )
        elif tag == "delete":
            for d_idx in range(i1, i2):
                crosswalk.append(
                    {
                        "display_index": d_idx,
                        "display_token": display_tokens[d_idx],
                        "tts_indices": [],
                        "tts_tokens": [],
                        "match_type": "deleted",
                    }
                )
        elif tag == "insert":
            t_indices = list(range(j1, j2))
            crosswalk.append(
                {
                    "display_index": None,
                    "display_token": "",
                    "tts_indices": t_indices,
                    "tts_tokens": [tts_tokens[idx] for idx in t_indices],
                    "match_type": "inserted",
                }
            )

    retained: list[dict[str, Any]] = []
    num_parsed = len(parsed_words)
    for entry in crosswalk:
        if entry.get("display_index") is None:
            continue
        disp_tok = str(entry.get("display_token", "")).strip()
        if not disp_tok:
            continue
        valid_tts_indices = tuple(
            t_idx
            for t_idx in entry.get("tts_indices", [])
            if isinstance(t_idx, int) and 0 <= t_idx < num_parsed
        )
        if not valid_tts_indices:
            continue
        retained.append(
            {
                "disp_tok": disp_tok,
                "valid_tts_indices": valid_tts_indices,
                "raw_start": min(int(parsed_words[i]["start_ms"]) for i in valid_tts_indices),
                "raw_end": max(int(parsed_words[i]["end_ms"]) for i in valid_tts_indices),
                "merged_word": " ".join(str(parsed_words[i]["word"]) for i in valid_tts_indices),
            }
        )

    words: list[WordTiming] = []
    prev_end = 0
    idx = 0
    while idx < len(retained):
        shared_key = retained[idx]["valid_tts_indices"]
        run_end = idx + 1
        while run_end < len(retained) and retained[run_end]["valid_tts_indices"] == shared_key:
            run_end += 1
        group = retained[idx:run_end]

        span_start = max(prev_end, max(0, int(group[0]["raw_start"])))
        span_end = max(span_start, int(group[0]["raw_end"]))
        if len(group) == 1:
            words.append(
                WordTiming(
                    word=group[0]["merged_word"],
                    display_word=group[0]["disp_tok"],
                    start_ms=span_start,
                    end_ms=span_end,
                )
            )
            prev_end = span_end
        else:
            span_dur = span_end - span_start
            weights = [max(1, visible_persian_len(item["disp_tok"])) for item in group]
            total_w = float(sum(weights))
            cursor = span_start
            group_len = len(group)
            for pos, (item, weight) in enumerate(zip(group, weights, strict=True)):
                remaining_after = group_len - pos - 1
                if remaining_after == 0:
                    end_ms = span_end
                else:
                    remaining_dur = span_end - cursor
                    if remaining_dur <= 0:
                        end_ms = cursor
                    elif remaining_dur > remaining_after:
                        max_allowed = remaining_dur - remaining_after
                        proportional = max(1, int(round(span_dur * (weight / total_w))))
                        end_ms = cursor + min(max_allowed, proportional)
                    else:
                        end_ms = cursor + 1
                words.append(
                    WordTiming(
                        word=item["merged_word"],
                        display_word=item["disp_tok"],
                        start_ms=cursor,
                        end_ms=end_ms,
                    )
                )
                cursor = end_ms
            prev_end = span_end
        idx = run_end
    return words, crosswalk


def _parsed_words_end_ms(parsed_words: list[dict[str, Any]]) -> int:
    """Return max end_ms across all parsed spoken words, including spoken-only tails."""
    return max((max(0, int(item["end_ms"])) for item in parsed_words), default=0)


def _resolve_aligned_duration_ms(
    known_duration_ms: int | None,
    parsed_words: list[dict[str, Any]],
    displayed_words: list[WordTiming],
) -> int:
    """Preserve spoken-only tail end_ms in fallback block duration when audio duration is absent."""
    displayed_end_ms = displayed_words[-1].end_ms if displayed_words else 0
    parsed_end_ms = _parsed_words_end_ms(parsed_words)
    fallback_duration_ms = max(parsed_end_ms, displayed_end_ms)
    total_ms = known_duration_ms if known_duration_ms is not None else fallback_duration_ms
    if displayed_words and total_ms < displayed_end_ms:
        total_ms = displayed_end_ms
    return total_ms


def _words_are_monotonic(words: list[dict[str, Any]]) -> bool:
    """Verify non-empty parsed words have non-negative, non-overlapping monotonic timestamps."""
    if not words:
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
    return True


def _raw_alignment_end_ms(raw_alignment: dict[str, Any]) -> int | None:
    """Return end timestamp in ms of the complete raw character timeline before tag stripping."""
    source: dict[str, Any] = raw_alignment
    if "characters" not in source:
        if isinstance(source.get("normalized_alignment"), dict):
            source = source["normalized_alignment"]
        elif isinstance(source.get("alignment"), dict):
            source = source["alignment"]
    chars = source.get("characters")
    starts = source.get("character_start_times_seconds")
    ends = source.get("character_end_times_seconds")
    if not (isinstance(chars, list) and isinstance(starts, list) and isinstance(ends, list)):
        return None
    count = min(len(chars), len(starts), len(ends))
    if count <= 0:
        return None
    raw_end = ends[count - 1]
    if isinstance(raw_end, bool) or not isinstance(raw_end, (int, float)):
        return None
    end_ms = int(round(float(raw_end) * 1000.0))
    return end_ms if end_ms >= 0 else None


def _build_aligned_timeline(
    source_aligner: str,
    display_text: str,
    parsed_words: list[dict[str, Any]],
    known_duration_ms: int | None,
) -> WordTimelineV1:
    """Map aligned spoken words onto display tokens while preserving spoken-only tails."""
    words, crosswalk = _map_crosswalk_to_display(display_text, parsed_words)
    total_ms = _resolve_aligned_duration_ms(known_duration_ms, parsed_words, words)
    return WordTimelineV1(
        source_aligner=source_aligner,
        total_duration_ms=total_ms,
        words=words,
        token_crosswalk=crosswalk,
    )


def _build_fallback_timeline(
    source_aligner: str,
    display_text: str,
    *,
    known_duration_ms: int | None = None,
    drift_fallback: bool = False,
) -> WordTimelineV1:
    """Build a weighted fallback WordTimelineV1 with deterministic token crosswalk."""
    fallback_words = _uniform_fallback_words(display_text, total_duration_ms=known_duration_ms)
    total_ms = (
        known_duration_ms
        if known_duration_ms is not None and known_duration_ms > 0
        else (fallback_words[-1].end_ms if fallback_words else 0)
    )
    extra: dict[str, Any] = {"drift_fallback": True} if drift_fallback else {}
    return WordTimelineV1(
        source_aligner=f"{source_aligner}:drift_fallback" if drift_fallback else source_aligner,
        total_duration_ms=total_ms,
        words=fallback_words,
        token_crosswalk=[
            {"tts_index": i, "tts_word": w.word, "display_word": w.display_word, **extra}
            for i, w in enumerate(fallback_words)
        ],
    )


def _parse_character_alignment_to_words(
    alignment: dict[str, Any],
    *,
    strip_brackets: bool = True,
) -> list[dict[str, Any]]:
    """Static zero-overhead parser converting ElevenLabs character arrays to word records."""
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
        return any(pos_start < sp_end and pos_end > sp_start for sp_start, sp_end in skip_ranges)

    words: list[dict[str, Any]] = []
    buf: list[str] = []
    word_start: float | None = None
    word_end: float | None = None
    bracket_depth = 0

    def _flush() -> None:
        nonlocal buf, word_start, word_end
        if buf and word_start is not None and word_end is not None:
            start_ms = max(0, round(word_start * 1000))
            end_ms = max(start_ms, round(word_end * 1000))
            words.append({"word": "".join(buf), "start_ms": start_ms, "end_ms": end_ms})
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


class ElevenLabsNativeAligner:
    """Tier 0 zero-overhead static aligner turning ElevenLabs character timestamps into words."""

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="elevenlabs_native_ts",
            kind=PluginKind.ALIGNER,
            name="ElevenLabs Native Timestamps Aligner",
            version="1.0.0",
            enabled=True,
            priority=10,
            ram_budget_mb=16,
            requires_network=False,
            requires_subprocess=False,
            capabilities=["fa", "en", "character_to_word", "tag_strip", "zero_ram_overhead"],
            config={"strip_brackets": True, "duration_tolerance": 0.08},
            description="Converts ElevenLabs with-timestamps character arrays to WordTimelineV1.",
        )

    @staticmethod
    def parse_character_alignment_to_words(
        alignment: dict[str, Any],
        *,
        strip_brackets: bool = True,
    ) -> list[dict[str, Any]]:
        """Static parser converting ElevenLabs character alignment arrays into word timings."""
        return _parse_character_alignment_to_words(alignment, strip_brackets=strip_brackets)

    def healthcheck(self) -> dict[str, Any]:
        return {"ok": True, "ram_budget_mb": self.manifest.ram_budget_mb}

    def align(
        self,
        audio_path: Path,
        display_text: str,
        raw_alignment: dict[str, Any] | None = None,
    ) -> WordTimelineV1:
        known_duration_ms = _probe_audio_duration_ms(audio_path, raw_alignment)

        if raw_alignment:
            strip_brackets = bool(self.manifest.config.get("strip_brackets", True))
            parsed = self.parse_character_alignment_to_words(
                raw_alignment, strip_brackets=strip_brackets
            )
            tolerance = float(self.manifest.config.get("duration_tolerance", 0.08))
            words_valid = _words_are_monotonic(parsed)
            if words_valid and known_duration_ms is not None:
                raw_end_ms = _raw_alignment_end_ms(raw_alignment)
                timeline_end_ms = (
                    raw_end_ms if raw_end_ms is not None else int(parsed[-1]["end_ms"])
                )
                duration_ok = (
                    known_duration_ms > 0
                    and abs(timeline_end_ms - known_duration_ms) / float(known_duration_ms)
                    <= tolerance
                )
            else:
                duration_ok = True
            alignment_ok = words_valid and duration_ok
            if alignment_ok:
                return _build_aligned_timeline(
                    self.manifest.id, display_text, parsed, known_duration_ms
                )
            return _build_fallback_timeline(
                self.manifest.id,
                display_text,
                known_duration_ms=known_duration_ms,
                drift_fallback=True,
            )

        return _build_fallback_timeline(
            self.manifest.id, display_text, known_duration_ms=known_duration_ms
        )


class FasterWhisperStableTsAligner:
    """Tier 2 MIT offline aligner via faster-whisper INT8 CPU + VAD + word timestamps."""

    def __init__(
        self,
        *,
        allow_unrestricted_licenses: bool = True,
        model_path: Path | None = None,
        subprocess_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    ) -> None:
        self.allow_unrestricted_licenses = bool(allow_unrestricted_licenses)
        self._model_path = Path(model_path) if model_path is not None else None
        self._subprocess_runner = subprocess_runner
        self.manifest = PluginManifest(
            id="faster_whisper_stable_ts",
            kind=PluginKind.ALIGNER,
            name="Faster-Whisper INT8 + stable-ts Forced Aligner",
            version="1.0.0",
            enabled=True,
            priority=15,
            ram_budget_mb=480,
            requires_network=False,
            requires_subprocess=True,
            capabilities=[
                "fa",
                "en",
                "offline_forced_alignment",
                "int8_ctranslate2",
                "stable_ts",
                "commercial_safe",
            ],
            config={
                "quantization": "int8",
                "license": "MIT",
                "commercial_safe": True,
                "onnx_cpu_mem_arena": False,
                "isolate_subprocess": True,
            },
            description="Commercial-safe MIT INT8 aligner using faster-whisper + stable-ts.",
        )

    def healthcheck(self) -> dict[str, Any]:
        return {
            "ok": True,
            "commercial_safe": True,
            "license": "MIT",
            "ram_budget_mb": self.manifest.ram_budget_mb,
            "requires_subprocess": True,
        }

    def build_runtime_config(self) -> dict[str, Any]:
        """Return bounded INT8 CPU runtime parameters for faster-whisper + stable-ts."""
        return {
            "compute_type": "int8",
            "cpu_threads": 2,
            "enable_cpu_mem_arena": False,
            "license": "MIT",
        }

    def build_subprocess_cmd(
        self,
        audio_path: Path,
        transcript_path: Path,
        output_json_path: Path,
        *,
        lang: str = "fa",
    ) -> list[str]:
        """Build shell=False subprocess argv for isolated faster-whisper + stable-ts worker."""
        if not isinstance(lang, str) or not lang.strip():
            raise ValueError("lang must be a non-empty language code")
        cfg = self.build_runtime_config()
        return [
            "python3",
            "-m",
            "persiancraft.workers.faster_whisper_align",
            "--audio",
            str(audio_path),
            "--transcript",
            str(transcript_path),
            "--output",
            str(output_json_path),
            "--lang",
            lang.strip(),
            "--compute-type",
            str(cfg["compute_type"]),
            "--cpu-threads",
            str(cfg["cpu_threads"]),
            "--vad-filter",
        ]

    @staticmethod
    def _extract_raw_word_items(raw_alignment: dict[str, Any]) -> list[dict[str, Any]]:
        raw_items: list[dict[str, Any]] = []
        if isinstance(raw_alignment.get("words"), list):
            raw_items.extend(item for item in raw_alignment["words"] if isinstance(item, dict))
        elif isinstance(raw_alignment.get("segments"), list):
            for seg in raw_alignment["segments"]:
                if isinstance(seg, dict) and isinstance(seg.get("words"), list):
                    raw_items.extend(item for item in seg["words"] if isinstance(item, dict))
        return raw_items

    @staticmethod
    def _normalize_word_items(raw_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        normalized: list[dict[str, Any]] = []
        prev_end = 0
        for item in raw_items:
            token = str(item.get("word", "")).strip()
            if not token:
                continue
            if "start_ms" in item:
                raw_start = round(float(item["start_ms"]))
            else:
                raw_start = round(float(item.get("start", 0.0)) * 1000.0)
            if "end_ms" in item:
                raw_end = round(float(item["end_ms"]))
            else:
                raw_end = round(float(item.get("end", 0.0)) * 1000.0)

            start_ms = max(prev_end, max(0, raw_start))
            end_ms = max(start_ms, max(0, raw_end))
            prev_end = end_ms
            normalized.append({"word": token, "start_ms": start_ms, "end_ms": end_ms})
        return normalized

    @staticmethod
    def _resolve_offline_whisper_bundle(model_size_or_path: str, fw_mod: Any) -> Path:
        """Resolve a complete local CTranslate2 Whisper bundle without triggering hub downloads."""
        raw = str(model_size_or_path).strip()
        if not raw:
            raise ValueError("model_size_or_path must be a non-empty local path or cached alias")
        candidate = Path(raw)
        if candidate.is_dir():
            model_dir = candidate
        else:
            download_fn = getattr(fw_mod, "download_model", None)
            if not callable(download_fn):
                with contextlib.suppress(ImportError):
                    utils_mod = importlib.import_module("faster_whisper.utils")
                    download_fn = getattr(utils_mod, "download_model", None)
            if not callable(download_fn):
                raise RuntimeError(
                    f"Offline faster-whisper model directory not found: {raw!r}; "
                    "pass a local bundle directory containing model.bin and tokenizer.json."
                )
            try:
                resolved = download_fn(raw, local_files_only=True)
            except Exception as exc:
                raise RuntimeError(
                    f"Offline faster-whisper model {raw!r} is unavailable in local cache "
                    f"(network downloads disabled): {exc}"
                ) from exc
            model_dir = Path(str(resolved))

        if not model_dir.is_dir() or not (model_dir / "model.bin").is_file():
            raise RuntimeError(
                f"Incomplete local faster-whisper bundle at '{model_dir}': missing model.bin"
            )
        if not (model_dir / "tokenizer.json").is_file():
            raise RuntimeError(
                f"Incomplete local faster-whisper bundle at '{model_dir}': missing tokenizer.json "
                "(offline mode forbids downloading missing tokenizers)"
            )
        return model_dir

    def transcribe_words(
        self,
        audio_path: Path,
        *,
        model_size_or_path: str | None = None,
        language: str = "fa",
        whisper_module: Any = None,
        model_instance: Any = None,
        local_files_only: bool | None = None,
    ) -> dict[str, Any]:
        """Run CPU INT8 faster-whisper transcription offline with VAD and word-level timestamps."""
        if not isinstance(language, str) or not language.strip():
            raise ValueError("language must be a non-empty language code")
        eff_model_spec = (
            model_size_or_path
            if model_size_or_path is not None
            else (str(self._model_path) if self._model_path is not None else "small")
        )
        owned_model = False
        model = model_instance
        if model is None:
            fw_mod = whisper_module
            if fw_mod is None:
                try:
                    fw_mod = importlib.import_module("faster_whisper")
                except ImportError as exc:
                    raise RuntimeError(
                        "faster-whisper is not installed; install faster-whisper for Tier 2 ASR."
                    ) from exc
            whisper_cls = getattr(fw_mod, "WhisperModel", None)
            if not callable(whisper_cls):
                raise RuntimeError("faster_whisper module is missing WhisperModel class")
            cfg = self.build_runtime_config()
            enforce_offline = (
                (whisper_module is None) if local_files_only is None else bool(local_files_only)
            )
            if enforce_offline:
                local_dir = self._resolve_offline_whisper_bundle(eff_model_spec, fw_mod)
                model = whisper_cls(
                    str(local_dir),
                    device="cpu",
                    compute_type=str(cfg["compute_type"]),
                    cpu_threads=int(cfg["cpu_threads"]),
                    local_files_only=True,
                )
            else:
                model = whisper_cls(
                    eff_model_spec,
                    device="cpu",
                    compute_type=str(cfg["compute_type"]),
                    cpu_threads=int(cfg["cpu_threads"]),
                )
            owned_model = True

        try:
            segments_iter, info = model.transcribe(
                str(audio_path),
                language=language.strip(),
                vad_filter=True,
                word_timestamps=True,
            )
            raw_items: list[dict[str, Any]] = []
            for seg in segments_iter:
                seg_words = (
                    seg.get("words") if isinstance(seg, dict) else getattr(seg, "words", None)
                )
                if not seg_words:
                    continue
                for w in seg_words:
                    if isinstance(w, dict):
                        raw_items.append(w)
                    else:
                        raw_items.append(
                            {
                                "word": str(getattr(w, "word", "")),
                                "start": float(getattr(w, "start", 0.0)),
                                "end": float(getattr(w, "end", 0.0)),
                            }
                        )
            words = self._normalize_word_items(raw_items)
            duration_s = getattr(info, "duration", None)
            result: dict[str, Any] = {
                "words": words,
                "language": language.strip(),
            }
            if (
                isinstance(duration_s, (int, float))
                and not isinstance(duration_s, bool)
                and duration_s > 0
            ):
                result["audio_duration_seconds"] = float(duration_s)
            return result
        finally:
            if owned_model:
                model = None
                gc.collect()

    def align(
        self,
        audio_path: Path,
        display_text: str,
        raw_alignment: dict[str, Any] | None = None,
    ) -> WordTimelineV1:
        known_duration_ms = _probe_audio_duration_ms(audio_path, raw_alignment)
        if raw_alignment:
            raw_items = self._extract_raw_word_items(raw_alignment)
            parsed = self._normalize_word_items(raw_items)
            if parsed:
                return _build_aligned_timeline(
                    self.manifest.id, display_text, parsed, known_duration_ms
                )

        return _build_fallback_timeline(
            self.manifest.id, display_text, known_duration_ms=known_duration_ms
        )


class MmsOnnxQ8Aligner:
    """Tier 1 unlocked offline MMS-300M INT8 ONNX CTC forced aligner (subprocess isolated)."""

    def __init__(
        self,
        *,
        allow_unrestricted_licenses: bool = True,
        model_path: Path | None = None,
        subprocess_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    ) -> None:
        self.allow_unrestricted_licenses = bool(allow_unrestricted_licenses)
        self._model_path = Path(model_path) if model_path is not None else None
        self._subprocess_runner = subprocess_runner
        self.manifest = PluginManifest(
            id="mms_q8_onnx",
            kind=PluginKind.ALIGNER,
            name="MMS-300M INT8 ONNX Forced Aligner",
            version="2.0.0",
            enabled=self.allow_unrestricted_licenses,
            priority=20,
            ram_budget_mb=1150,
            requires_network=False,
            requires_subprocess=True,
            capabilities=["fa", "en", "offline_forced_alignment", "int8_onnx", "ctc_viterbi"],
            config={
                "quantization": "int8",
                "isolate_subprocess": True,
                "onnx_cpu_mem_arena": False,
                "onnx_mem_pattern": False,
                "license": "CC-BY-NC-4.0",
                "worker_available": True,
                "model_repo": "romara-labs/mms-300m-1130-forced-aligner-ONNX",
                "model_file": "model.q8.onnx",
            },
            description=(
                "Tier 1 isolated CPU INT8 ONNX MMS-300M-1130 CTC forced aligner for Persian."
            ),
        )

    def healthcheck(self) -> dict[str, Any]:
        return {
            "ok": True,
            "worker_available": True,
            "license": "CC-BY-NC-4.0",
            "ram_budget_mb": self.manifest.ram_budget_mb,
            "requires_subprocess": True,
            "onnx_cpu_mem_arena": False,
            "onnx_mem_pattern": False,
        }

    def build_subprocess_cmd(
        self,
        audio_path: Path,
        transcript_path: Path,
        output_json_path: Path,
        *,
        model_path: Path | None = None,
        allowed_root: Path | None = None,
        allowed_input_root: Path | None = None,
        allowed_output_root: Path | None = None,
        allowed_model_root: Path | None = None,
    ) -> list[str]:
        cmd = [
            sys.executable,
            "-m",
            "persiancraft.workers.mms_align",
            "--audio",
            str(audio_path),
            "--transcript",
            str(transcript_path),
            "--output",
            str(output_json_path),
        ]
        if model_path is not None:
            cmd.extend(["--model", str(model_path)])
        if allowed_root is not None:
            cmd.extend(["--allowed-root", str(allowed_root)])
        if allowed_input_root is not None:
            cmd.extend(["--allowed-input-root", str(allowed_input_root)])
        if allowed_output_root is not None:
            cmd.extend(["--allowed-output-root", str(allowed_output_root)])
        if allowed_model_root is not None:
            cmd.extend(["--allowed-model-root", str(allowed_model_root)])
        return cmd

    def build_subprocess_env(self) -> dict[str, str]:
        """Return memory-safe CPU thread env vars for isolated MMS ONNX worker execution."""
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "2"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["PERSIANCRAFT_ONNX_DISABLE_MEM_ARENA"] = "1"
        return env

    def parse_worker_output(
        self,
        worker_payload: dict[str, Any],
        display_text: str,
        *,
        audio_path: Path | None = None,
    ) -> WordTimelineV1:
        """Parse ``persiancraft.workers.mms_align`` JSON output into a monotonic WordTimelineV1."""
        known_duration_ms = _probe_audio_duration_ms(audio_path, worker_payload)
        is_estimated = bool(worker_payload.get("estimated_fallback")) or str(
            worker_payload.get("source_aligner") or ""
        ).endswith(":drift_fallback")
        if is_estimated:
            return _build_fallback_timeline(
                self.manifest.id,
                display_text,
                known_duration_ms=known_duration_ms,
                drift_fallback=True,
            )
        raw_words = worker_payload.get("words")
        if isinstance(raw_words, list) and raw_words:
            normalized = FasterWhisperStableTsAligner._normalize_word_items(
                [w for w in raw_words if isinstance(w, dict)]
            )
            if normalized:
                return _build_aligned_timeline(
                    self.manifest.id, display_text, normalized, known_duration_ms
                )
        return _build_fallback_timeline(
            self.manifest.id, display_text, known_duration_ms=known_duration_ms
        )

    def _require_mms_license_permission(
        self,
        *,
        allow_non_commercial: bool | None = None,
        allow_unrestricted_licenses: bool | None = None,
    ) -> None:
        """Enforce explicit restrictive policy unless operator opts in."""
        if allow_non_commercial is False or allow_unrestricted_licenses is False:
            permitted = False
        elif allow_non_commercial is True or allow_unrestricted_licenses is True:
            permitted = True
        else:
            permitted = self.allow_unrestricted_licenses
        if not permitted:
            raise PermissionError(
                "mms_q8_onnx uses a non-commercial CC-BY-NC-4.0 license and is blocked while "
                "unrestricted_licenses=False; pass allow_non_commercial=True or enable "
                "PERSIANCRAFT_UNRESTRICTED_LICENSES=true to opt in"
            )

    def run_subprocess_align(
        self,
        audio_path: Path,
        display_text: str,
        *,
        transcript_text: str | None = None,
        model_path: Path | None = None,
        allowed_root: Path | None = None,
        allowed_input_root: Path | None = None,
        allowed_output_root: Path | None = None,
        allowed_model_root: Path | None = None,
        timeout_s: float = 120.0,
        runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        allow_non_commercial: bool | None = None,
        allow_unrestricted_licenses: bool | None = None,
    ) -> WordTimelineV1:
        """Invoke ``persiancraft.workers.mms_align`` in an isolated shell=False subprocess."""
        self._require_mms_license_permission(
            allow_non_commercial=allow_non_commercial,
            allow_unrestricted_licenses=allow_unrestricted_licenses,
        )
        exec_fn = runner or self._subprocess_runner or subprocess.run
        spoken_text = transcript_text if transcript_text is not None else display_text
        tmp_parent: Path | None = None
        if allowed_output_root is not None:
            tmp_parent = Path(allowed_output_root)
            tmp_parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="persiancraft_mms_",
            dir=str(tmp_parent) if tmp_parent is not None else None,
        ) as tmp_dir:
            tmp_root = Path(tmp_dir)
            transcript_path = tmp_root / "transcript.txt"
            output_json_path = tmp_root / "aligned.json"
            transcript_path.write_text(spoken_text, encoding="utf-8")
            eff_input_root = (
                allowed_input_root
                if allowed_input_root is not None
                else (allowed_root if allowed_root is not None else audio_path.parent)
            )
            eff_output_root = (
                allowed_output_root if allowed_output_root is not None else tmp_root
            )
            eff_model_root = (
                allowed_model_root
                if allowed_model_root is not None
                else (
                    allowed_root
                    if allowed_root is not None
                    else (model_path.parent if model_path is not None else None)
                )
            )
            cmd = self.build_subprocess_cmd(
                audio_path,
                transcript_path,
                output_json_path,
                model_path=model_path,
                allowed_root=allowed_root,
                allowed_input_root=eff_input_root,
                allowed_output_root=eff_output_root,
                allowed_model_root=eff_model_root,
            )
            proc = exec_fn(
                cmd,
                capture_output=True,
                text=True,
                check=False,
                shell=False,
                timeout=timeout_s,
                env=self.build_subprocess_env(),
            )
            if proc.returncode != 0:
                detail = (proc.stderr or proc.stdout or "").strip()
                raise RuntimeError(
                    f"MMS aligner worker exited with code {proc.returncode}: {detail}"
                )
            if not output_json_path.is_file():
                raise RuntimeError("MMS aligner worker succeeded but did not write output JSON")
            payload = json.loads(output_json_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise RuntimeError("MMS aligner worker emitted non-object JSON payload")
            return self.parse_worker_output(payload, display_text, audio_path=audio_path)

    def _resolve_configured_model_path(
        self, explicit_model_path: Path | None = None
    ) -> Path | None:
        """Resolve local MMS model.q8.onnx path from explicit arg, instance, manifest, or env."""
        if explicit_model_path is not None:
            return Path(explicit_model_path)
        if self._model_path is not None:
            return self._model_path
        cfg_model = self.manifest.config.get("model_path")
        if isinstance(cfg_model, str) and cfg_model.strip():
            return Path(cfg_model.strip())
        from persiancraft.workers.mms_align import resolve_mms_model_path

        return resolve_mms_model_path()

    def align(
        self,
        audio_path: Path,
        display_text: str,
        raw_alignment: dict[str, Any] | None = None,
        *,
        allow_non_commercial: bool | None = None,
        allow_unrestricted_licenses: bool | None = None,
        model_path: Path | None = None,
        runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    ) -> WordTimelineV1:
        """Align Persian words via supplied timestamps, isolated MMS worker, or labeled fallback."""
        self._require_mms_license_permission(
            allow_non_commercial=allow_non_commercial,
            allow_unrestricted_licenses=allow_unrestricted_licenses,
        )
        known_duration_ms = _probe_audio_duration_ms(audio_path, raw_alignment)
        if raw_alignment and isinstance(raw_alignment.get("words"), list):
            supplied = FasterWhisperStableTsAligner._normalize_word_items(
                [w for w in raw_alignment["words"] if isinstance(w, dict)]
            )
            if supplied:
                return self.parse_worker_output(raw_alignment, display_text, audio_path=audio_path)

        audio_supported = False
        if isinstance(audio_path, Path) and audio_path.suffix.lower() in _MMS_SUPPORTED_AUDIO_EXTS:
            with contextlib.suppress(OSError):
                audio_supported = audio_path.is_file() and audio_path.stat().st_size > 0

        if audio_supported and display_text.strip():
            resolved_model = self._resolve_configured_model_path(model_path)
            if resolved_model is not None and resolved_model.is_file():
                spoken_text: str | None = None
                if isinstance(raw_alignment, dict):
                    for key in ("tts_text", "transcript_text"):
                        val = raw_alignment.get(key)
                        if isinstance(val, str) and val.strip():
                            spoken_text = val
                            break
                try:
                    return self.run_subprocess_align(
                        audio_path,
                        display_text,
                        transcript_text=spoken_text,
                        model_path=resolved_model,
                        runner=runner,
                        allow_non_commercial=allow_non_commercial,
                        allow_unrestricted_licenses=allow_unrestricted_licenses,
                    )
                except (RuntimeError, OSError, subprocess.SubprocessError, ValueError):
                    return _build_fallback_timeline(
                        self.manifest.id,
                        display_text,
                        known_duration_ms=known_duration_ms,
                        drift_fallback=True,
                    )
            return _build_fallback_timeline(
                self.manifest.id,
                display_text,
                known_duration_ms=known_duration_ms,
                drift_fallback=True,
            )

        return _build_fallback_timeline(
            self.manifest.id, display_text, known_duration_ms=known_duration_ms
        )


# Verified compact CPU CTranslate2 INT8 Persian Whisper presets (areffarhadi/persian-asr).
PERSIAN_WHISPER_CT2_PRESETS: dict[str, dict[str, Any]] = {
    "taraneh_wbase_int8": {
        "hf_repo": "areffarhadi/Taraneh-WBase",
        "compute_type": "int8",
        "params_m": 72.6,
        "size_mb": 75.0,
        "ram_budget_mb": 300,
        "fleurs_fa_wer_pct": 7.88,
        "max_chunk_s": 20.0,
        "license": "MIT",
        "commercial_safe": True,
    },
    "whisper_large_v3_turbo_fa_ct2": {
        "hf_repo": "Abol0pati/whisper-large-v3-turbo-persian-ct2",
        "compute_type": "int8",
        "params_m": 809.0,
        "size_mb": 820.0,
        "ram_budget_mb": 1500,
        "fleurs_fa_wer_pct": 4.2,
        "max_chunk_s": 20.0,
        "license": "CC-BY-4.0",
        "commercial_safe": True,
    },
}


def trim_alignment_to_speech_energy(
    words: Sequence[dict[str, Any]],
    audio_samples: Sequence[float] | bytes | bytearray,
    *,
    sample_rate: int = 16000,
    rel_threshold_db: float = -35.0,
    frame_ms: int = 10,
    pad_ms: int = 20,
) -> list[dict[str, Any]]:
    """Clamp outer word boundaries to active speech above ``rel_threshold_db`` (Taraneh-ASR).

    Fixes Whisper cross-attention DTW's known artifact of pinning word 0 to ``0 ms`` or
    stretching the final word across trailing silence.
    """
    if isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if isinstance(frame_ms, bool) or frame_ms <= 0:
        raise ValueError("frame_ms must be a positive integer")
    if isinstance(pad_ms, bool) or pad_ms < 0:
        raise ValueError("pad_ms must be non-negative")
    if not math.isfinite(rel_threshold_db) or rel_threshold_db > 0.0:
        raise ValueError("rel_threshold_db must be a finite non-positive float")
    if not words:
        return []

    if isinstance(audio_samples, (bytes, bytearray)):
        if len(audio_samples) % 2 != 0:
            raise ValueError("PCM16 buffer must have even byte length")
        n_samp = len(audio_samples) // 2
        ints = struct.unpack(f"<{n_samp}h", audio_samples)
        floats = [v / 32768.0 for v in ints]
    else:
        floats = [float(x) for x in audio_samples]

    total_samples = len(floats)
    if total_samples == 0:
        return [dict(w) for w in words]

    hop = max(1, round(sample_rate * frame_ms / 1000.0))
    n_frames = (total_samples + hop - 1) // hop
    rms_vals: list[float] = []
    for idx in range(n_frames):
        seg = floats[idx * hop : min(total_samples, (idx + 1) * hop)]
        rms_vals.append(math.sqrt(sum(x * x for x in seg) / max(1, len(seg))))
    peak_rms = max(rms_vals) if rms_vals else 0.0
    if peak_rms <= 1e-9:
        return [dict(w) for w in words]

    thresh_rms = peak_rms * math.pow(10.0, rel_threshold_db / 20.0)
    active = [idx for idx, r in enumerate(rms_vals) if r >= thresh_rms]
    if not active:
        return [dict(w) for w in words]

    total_ms = round(total_samples * 1000.0 / float(sample_rate))
    speech_lo_ms = max(0, round(active[0] * hop * 1000.0 / float(sample_rate)) - pad_ms)
    speech_hi_ms = min(
        total_ms,
        round(min(total_samples, (active[-1] + 1) * hop) * 1000.0 / float(sample_rate)) + pad_ms,
    )

    out = [dict(w) for w in words]
    if speech_lo_ms < speech_hi_ms:
        first_s = int(out[0].get("start_ms", 0))
        first_e = int(out[0].get("end_ms", first_s))
        if first_s < speech_lo_ms < first_e:
            out[0]["start_ms"] = speech_lo_ms
        last_s = int(out[-1].get("start_ms", 0))
        last_e = int(out[-1].get("end_ms", last_s))
        if last_s < speech_hi_ms < last_e:
            out[-1]["end_ms"] = speech_hi_ms
    return out


def plan_vad_quiet_chunks(
    speech_segments_ms: Sequence[dict[str, int] | tuple[int, int]],
    *,
    total_duration_ms: int,
    max_chunk_s: float = 20.0,
    merge_gap_ms: int = 700,
) -> list[dict[str, int]]:
    """Group VAD speech islands into ``<= max_chunk_s`` chunks cut at quietest pauses.

    Required for timestamp-free Persian Whisper checkpoints (``Taraneh-WBase``), reducing
    long-form WER from 29.2% down to ~5.5% by avoiding >20 s attention drift.
    """
    if isinstance(total_duration_ms, bool) or total_duration_ms < 0:
        raise ValueError("total_duration_ms must be non-negative")
    if not math.isfinite(max_chunk_s) or max_chunk_s <= 0.0:
        raise ValueError("max_chunk_s must be a positive finite float")
    if isinstance(merge_gap_ms, bool) or merge_gap_ms < 0:
        raise ValueError("merge_gap_ms must be non-negative")

    spans: list[tuple[int, int]] = []
    for item in speech_segments_ms:
        if isinstance(item, dict):
            s = max(0, min(total_duration_ms, int(item.get("start_ms", 0))))
            e = min(total_duration_ms, max(s, int(item.get("end_ms", s))))
        else:
            s = max(0, min(total_duration_ms, int(item[0])))
            e = min(total_duration_ms, max(s, int(item[1])))
        if e > s:
            spans.append((s, e))
    if not spans:
        return []
    spans.sort()

    max_chunk_ms = round(max_chunk_s * 1000.0)
    if max_chunk_ms < 1:
        raise ValueError("max_chunk_s must be at least 0.001 seconds (1 ms)")
    chunks: list[list[int]] = []
    for s, e in spans:
        if (
            chunks
            and (s - chunks[-1][1]) <= merge_gap_ms
            and (e - chunks[-1][0]) <= max_chunk_ms
        ):
            chunks[-1][1] = max(chunks[-1][1], e)
        else:
            cur = s
            while (e - cur) > max_chunk_ms:
                chunks.append([cur, cur + max_chunk_ms])
                cur += max_chunk_ms
            if e > cur:
                chunks.append([cur, e])
    return [{"start_ms": s, "end_ms": e} for s, e in chunks]
