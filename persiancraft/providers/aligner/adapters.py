"""Native ElevenLabs timestamp aligner, Faster-Whisper+stable-ts (MIT), and MMS-Q8 (NC)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from persiancraft.core.domain import PluginKind, PluginManifest, WordTimelineV1, WordTiming
from persiancraft.core.persian import build_token_crosswalk
from persiancraft.providers.voice.elevenlabs_rest import ElevenLabsRestVoiceProvider


def _uniform_fallback_words(display_text: str, step_ms: int = 320) -> list[WordTiming]:
    tokens = [tok for tok in display_text.split() if tok]
    out: list[WordTiming] = []
    cursor = 0
    for tok in tokens:
        out.append(
            WordTiming(
                word=tok,
                display_word=tok,
                start_ms=cursor,
                end_ms=cursor + step_ms,
            )
        )
        cursor += step_ms
    return out


def _map_crosswalk_to_display(
    display_text: str,
    parsed_words: list[dict[str, Any]],
) -> tuple[list[WordTiming], list[dict[str, Any]]]:
    """Attach canonical display_word via token crosswalk while preserving monotonic timestamps."""
    tts_joined = " ".join(str(item["word"]) for item in parsed_words)
    crosswalk = build_token_crosswalk(display_text, tts_joined)

    tts_idx_to_display: dict[int, str] = {}
    for entry in crosswalk:
        disp_tok = str(entry.get("display_token", "")).strip()
        if not disp_tok:
            continue
        for t_idx in entry.get("tts_indices", []):
            if isinstance(t_idx, int) and t_idx not in tts_idx_to_display:
                tts_idx_to_display[t_idx] = disp_tok

    words: list[WordTiming] = []
    for idx, item in enumerate(parsed_words):
        disp = tts_idx_to_display.get(idx, str(item["word"]))
        words.append(
            WordTiming(
                word=str(item["word"]),
                display_word=disp,
                start_ms=int(item["start_ms"]),
                end_ms=int(item["end_ms"]),
            )
        )
    return words, crosswalk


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
        _ = audio_path

        if raw_alignment:
            strip_brackets = bool(self.manifest.config.get("strip_brackets", True))
            parsed = self._parser.parse_character_alignment_to_words(
                raw_alignment, strip_brackets=strip_brackets
            )
            words, crosswalk = _map_crosswalk_to_display(display_text, parsed)
            total_ms = words[-1].end_ms if words else 0
            return WordTimelineV1(
                source_aligner=self.manifest.id,
                total_duration_ms=total_ms,
                words=words,
                token_crosswalk=crosswalk,
            )

        fallback_words = _uniform_fallback_words(display_text)
        total_ms = fallback_words[-1].end_ms if fallback_words else 0
        return WordTimelineV1(
            source_aligner=self.manifest.id,
            total_duration_ms=total_ms,
            words=fallback_words,
            token_crosswalk=[
                {"tts_index": i, "tts_word": w.word, "display_word": w.display_word}
                for i, w in enumerate(fallback_words)
            ],
        )


class FasterWhisperStableTsAligner:
    """Commercial-safe (MIT) offline forced aligner via faster-whisper INT8 + stable-ts."""

    def __init__(self) -> None:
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
            "int8",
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
        _ = audio_path
        if raw_alignment:
            raw_items = self._extract_raw_word_items(raw_alignment)
            parsed = self._normalize_word_items(raw_items)
            if parsed:
                words, crosswalk = _map_crosswalk_to_display(display_text, parsed)
                total_ms = int(
                    raw_alignment.get("total_duration_ms", words[-1].end_ms if words else 0)
                )
                if words and total_ms < words[-1].end_ms:
                    total_ms = words[-1].end_ms
                return WordTimelineV1(
                    source_aligner=self.manifest.id,
                    total_duration_ms=total_ms,
                    words=words,
                    token_crosswalk=crosswalk,
                )

        fallback_words = _uniform_fallback_words(display_text)
        total_ms = fallback_words[-1].end_ms if fallback_words else 0
        return WordTimelineV1(
            source_aligner=self.manifest.id,
            total_duration_ms=total_ms,
            words=fallback_words,
            token_crosswalk=[
                {"tts_index": i, "tts_word": w.word, "display_word": w.display_word}
                for i, w in enumerate(fallback_words)
            ],
        )


class MmsOnnxQ8Aligner:
    """Offline MMS INT8 ONNX CTC forced aligner (blocked for commercial use: CC-BY-NC-4.0)."""

    _BLOCKED_REASON = (
        "Non-commercial CC-BY-NC-4.0 weights; "
        "use faster_whisper_stable_ts (MIT) or elevenlabs_native_ts"
    )

    def __init__(self) -> None:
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
    ) -> WordTimelineV1:
        if not allow_non_commercial:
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

        fallback_words = _uniform_fallback_words(display_text)
        total_ms = fallback_words[-1].end_ms if fallback_words else 0
        return WordTimelineV1(
            source_aligner=self.manifest.id,
            total_duration_ms=total_ms,
            words=fallback_words,
            token_crosswalk=[
                {"tts_index": i, "tts_word": w.word, "display_word": w.display_word}
                for i, w in enumerate(fallback_words)
            ],
        )
