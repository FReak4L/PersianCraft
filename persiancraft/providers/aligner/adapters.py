"""Native ElevenLabs timestamp aligner and offline MMS-Q8 ONNX forced aligner."""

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
            tts_joined = " ".join(item["word"] for item in parsed)
            crosswalk = build_token_crosswalk(display_text, tts_joined)

            # Map each TTS token index in crosswalk back to its canonical display token so
            # expanded Persian numbers/acronyms (e.g. "9mm" -> ["نُه", "میلی‌متری"]) stay locked.
            tts_idx_to_display: dict[int, str] = {}
            for entry in crosswalk:
                disp_tok = str(entry.get("display_token", "")).strip()
                if not disp_tok:
                    continue
                for t_idx in entry.get("tts_indices", []):
                    if isinstance(t_idx, int) and t_idx not in tts_idx_to_display:
                        tts_idx_to_display[t_idx] = disp_tok

            words: list[WordTiming] = []
            for idx, item in enumerate(parsed):
                disp = tts_idx_to_display.get(idx, item["word"])
                words.append(
                    WordTiming(
                        word=item["word"],
                        display_word=disp,
                        start_ms=item["start_ms"],
                        end_ms=item["end_ms"],
                    )
                )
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


class MmsOnnxQ8Aligner:
    """Offline MMS INT8 ONNX CTC forced aligner isolated in a subprocess."""

    def __init__(self) -> None:
        self.manifest = PluginManifest(
            id="mms_q8_onnx",
            kind=PluginKind.ALIGNER,
            name="MMS-300M INT8 ONNX Forced Aligner",
            version="1.0.0",
            enabled=True,
            priority=20,
            ram_budget_mb=1150,
            requires_network=False,
            requires_subprocess=True,
            capabilities=["fa", "en", "offline_forced_alignment", "int8_onnx"],
            config={"quantization": "int8", "isolate_subprocess": True},
            description="Offline subprocess-isolated CTC forced aligner for human/local audio.",
        )

    def healthcheck(self) -> dict[str, Any]:
        return {
            "ok": True,
            "worker_available": False,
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
    ) -> WordTimelineV1:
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
