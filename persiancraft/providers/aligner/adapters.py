"""Native ElevenLabs timestamp aligner, Faster-Whisper+stable-ts (MIT), and MMS-Q8 (NC)."""

from __future__ import annotations

import contextlib
import difflib
import io
import re
import wave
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
from persiancraft.providers.voice.elevenlabs_rest import ElevenLabsRestVoiceProvider

_CROSSWALK_DIACRITICS_RE = re.compile(r"[\u064b-\u065f\u0670]")
_CROSSWALK_EDGE_PUNCT = ".,،؛!؟:…«»\"'()[]{}"
_ASCII_WS_RE = re.compile(r"[ \t\r\n]+")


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


class ElevenLabsNativeAligner:
    """Zero-overhead aligner turning ElevenLabs character timestamps into WordTimelineV1."""

    def __init__(self) -> None:
        self._parser = ElevenLabsRestVoiceProvider()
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
            parsed = self._parser.parse_character_alignment_to_words(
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
    """Commercial-safe (MIT) offline forced aligner via faster-whisper INT8 + stable-ts."""

    def __init__(self, *, allow_unrestricted_licenses: bool = False) -> None:
        self.allow_unrestricted_licenses = bool(allow_unrestricted_licenses)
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
    """Offline MMS INT8 ONNX CTC forced aligner (blocked for commercial use: CC-BY-NC-4.0)."""

    _BLOCKED_REASON = (
        "Non-commercial CC-BY-NC-4.0 weights; "
        "use faster_whisper_stable_ts (MIT) or elevenlabs_native_ts"
    )

    def __init__(self, *, allow_unrestricted_licenses: bool = False) -> None:
        self.allow_unrestricted_licenses = bool(allow_unrestricted_licenses)
        self.manifest = PluginManifest(
            id="mms_q8_onnx",
            kind=PluginKind.ALIGNER,
            name="MMS-300M INT8 ONNX Forced Aligner",
            version="1.0.0",
            enabled=False,
            priority=20,
            ram_budget_mb=1150,
            requires_network=False,
            requires_subprocess=True,
            capabilities=["fa", "en", "offline_forced_alignment", "int8_onnx"],
            config={
                "quantization": "int8",
                "isolate_subprocess": True,
                "license": "CC-BY-NC-4.0",
                "commercial_safe": False,
                "blocked_reason": self._BLOCKED_REASON,
            },
            description="Non-commercial (CC-BY-NC-4.0) CTC forced aligner; disabled by default.",
        )

    def healthcheck(self) -> dict[str, Any]:
        return {
            "ok": True,
            "worker_available": False,
            "commercial_safe": False,
            "license": "CC-BY-NC-4.0",
            "blocked_reason": self._BLOCKED_REASON,
            "ram_budget_mb": self.manifest.ram_budget_mb,
            "requires_subprocess": True,
        }

    def build_subprocess_cmd(
        self, audio_path: Path, transcript_path: Path, output_json_path: Path
    ) -> list[str]:
        return [
            "python3",
            "-m",
            "persiancraft.workers.mms_align",
            "--audio",
            str(audio_path),
            "--transcript",
            str(transcript_path),
            "--output",
            str(output_json_path),
        ]

    def align(
        self,
        audio_path: Path,
        display_text: str,
        raw_alignment: dict[str, Any] | None = None,
        *,
        allow_non_commercial: bool = False,
        allow_unrestricted_licenses: bool = False,
    ) -> WordTimelineV1:
        if not (
            allow_non_commercial
            or allow_unrestricted_licenses
            or self.allow_unrestricted_licenses
        ):
            raise PermissionError(self._BLOCKED_REASON)
        _ = audio_path
        if raw_alignment and isinstance(raw_alignment.get("words"), list):
            words = [
                WordTiming(
                    word=str(w["word"]),
                    display_word=str(w.get("display_word", w["word"])),
                    start_ms=int(w["start_ms"]),
                    end_ms=int(w["end_ms"]),
                )
                for w in raw_alignment["words"]
            ]
            total_ms = int(raw_alignment.get("total_duration_ms", words[-1].end_ms if words else 0))
            return WordTimelineV1(
                source_aligner=self.manifest.id,
                total_duration_ms=total_ms,
                words=words,
                token_crosswalk=[
                    {"tts_index": i, "tts_word": w.word, "display_word": w.display_word}
                    for i, w in enumerate(words)
                ],
            )

        return _build_fallback_timeline(self.manifest.id, display_text)
