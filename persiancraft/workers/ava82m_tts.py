"""Isolated subprocess CLI worker for Ava-82M Persian offline TTS (Apache-2.0).

Invoked by `Ava82mFallbackProvider.build_isolated_subprocess_cmd()` inside an isolated
virtual environment where optional `ava_tts` (`0.2.0`) is installed without polluting the
main PersianCraft API environment.
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import uuid
from pathlib import Path
from typing import Any


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.parent / f".tmp_{uuid.uuid4().hex}_{target.name}"
    try:
        with tmp_path.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m persiancraft.workers.ava82m_tts",
        description="Isolated Ava-82M Persian offline neural TTS worker",
    )
    parser.add_argument("--text", required=True, help="Normalized Persian text to synthesize")
    parser.add_argument("--speaker", default="default", help="Ava-82M speaker identifier")
    parser.add_argument("--output", required=True, help="Target output WAV file path")
    return parser


def synthesize_ava82m_to_wav(
    text: str,
    output_path: Path,
    *,
    speaker: str = "default",
    ava_module: Any | None = None,
) -> dict[str, Any]:
    """Run Ava-82M synthesis and publish the WAV file atomically."""
    cleaned_text = text.strip() if isinstance(text, str) else ""
    if not cleaned_text:
        raise ValueError("text must be a non-empty string")
    cleaned_speaker = speaker.strip() if isinstance(speaker, str) else ""
    if not cleaned_speaker:
        raise ValueError("speaker must be a non-empty string")

    mod = ava_module
    if mod is None:
        try:
            mod = importlib.import_module("ava_tts")
        except ImportError as exc:
            raise RuntimeError(
                "Optional dependency 'ava_tts' (0.2.0, Apache-2.0) is not installed in this "
                "virtual environment. Install it inside the dedicated Ava-82M worker venv."
            ) from exc

    synth_fn = getattr(mod, "synthesize", None)
    if not callable(synth_fn):
        raise RuntimeError("Loaded 'ava_tts' module does not expose a callable synthesize() API")

    wav_bytes = synth_fn(text=cleaned_text, speaker=cleaned_speaker)
    if not isinstance(wav_bytes, (bytes, bytearray)) or not wav_bytes:
        raise RuntimeError("ava_tts.synthesize() returned empty audio output")

    target = Path(output_path)
    _atomic_write_bytes(target, bytes(wav_bytes))
    return {
        "ok": True,
        "output": str(target),
        "bytes": len(wav_bytes),
        "speaker": cleaned_speaker,
    }


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    os.environ.setdefault("PERSIANCRAFT_ONNX_DISABLE_MEM_ARENA", "1")
    try:
        synthesize_ava82m_to_wav(args.text, Path(args.output), speaker=args.speaker)
        return 0
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
