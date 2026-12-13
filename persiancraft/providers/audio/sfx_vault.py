"""Local-first audio vault for SFX/BGM with safe ID validation and FFmpeg normalization."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Literal

__all__ = [
    "DEFAULT_MECHANICAL_PRESETS",
    "SfxVault",
    "validate_audio_asset_id",
]

_ASSET_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_ALLOWED_KINDS = ("sfx", "bgm")
_RESOLVE_EXTS = (".wav", ".flac", ".m4a", ".mp3", ".ogg", ".aac")

DEFAULT_MECHANICAL_PRESETS: dict[str, str] = {
    "slide": "Crisp metallic mechanical slide and latch glide, dry studio foley, clean transient",
    "click": "Tight precision mechanical switch click, crisp dry transient, studio close mic",
    "burn": "Warm subtle torch ignition whoosh and controlled thermal hiss, studio clean foley",
    "riser": "Smooth cinematic tension riser sweep building cleanly over 1.5 seconds, wide stereo",
    "spin": "Fast aerodynamic gyroscopic spin and whirr, clean mechanical motion, stereo",
    "pop": "Clean punchy UI micro-pop with subtle wood resonance, dry studio foley",
    "drop": "Deep controlled sub-bass impact drop with tight decay, clean broadcast master",
    "spring": "Taut metallic spring compression and sharp release snap, dry close-mic foley",
    "snap": "Sharp metallic detent snap, single dry transient, no reverb tail",
    "latch": "Solid precision metal latch locking into place, tight mechanical foley",
    "tick": "Crisp mechanical escapement tick, dry close mic, short decay",
    "whoosh": "Clean airy transition whoosh, smooth stereo pan, studio quality",
}


def validate_audio_asset_id(asset_id: str) -> str:
    """Validate an SFX/BGM asset identifier against path traversal and unsafe characters."""
    if not isinstance(asset_id, str) or not _ASSET_ID_RE.fullmatch(asset_id):
        raise ValueError(
            f"Invalid audio asset_id {asset_id!r}: must match ^[A-Za-z0-9_-]{{1,64}}$"
        )
    return asset_id


class SfxVault:
    """Resolves local audio first, optionally generating and normalizing SFX to 48 kHz WAV."""

    def __init__(self, vault_root: str | Path) -> None:
        self.root = Path(vault_root).resolve()

    def _kind_dir(self, kind: Literal["sfx", "bgm"] | str) -> Path:
        norm_kind = str(kind).strip().lower()
        if norm_kind not in _ALLOWED_KINDS:
            raise ValueError(
                f"Unsupported audio vault kind {kind!r}; expected one of {_ALLOWED_KINDS}"
            )
        return (self.root / norm_kind).resolve()

    def resolve(self, asset_id: str, *, kind: Literal["sfx", "bgm"] | str = "sfx") -> Path | None:
        """Return an existing local asset path under ``<root>/<kind>/``, or ``None`` if absent."""
        clean_id = validate_audio_asset_id(asset_id)
        kind_dir = self._kind_dir(kind)
        if not kind_dir.is_dir():
            return None
        for ext in _RESOLVE_EXTS:
            candidate = (kind_dir / f"{clean_id}{ext}").resolve()
            if not candidate.is_relative_to(kind_dir):
                raise ValueError(f"Resolved asset path escapes vault directory: {candidate}")
            if candidate.is_file():
                return candidate
        return None

    @staticmethod
    def _is_self_describing_audio(raw: bytes) -> bool:
        if len(raw) < 4:
            return False
        if raw[:4] in (b"RIFF", b"OggS", b"fLaC", b"FORM") or raw[:3] == b"ID3":
            return True
        if raw[0] == 0xFF and (raw[1] & 0xE0) == 0xE0:
            return True
        return len(raw) >= 8 and raw[4:8] == b"ftyp"

    def ingest_to_48k_stereo_wav(
        self,
        source: bytes | bytearray | str | Path,
        dest_wav: str | Path,
        *,
        input_format: str | None = None,
        raw_sample_rate: int = 48000,
        raw_channels: int = 1,
    ) -> Path:
        """Transcode raw audio bytes or a local file to 48 kHz stereo float32 WAV atomically."""
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("FFmpeg is required to normalize vault audio to 48 kHz stereo WAV")

        dest = Path(dest_wav).resolve()
        if not dest.is_relative_to(self.root):
            raise ValueError(f"Destination WAV path escapes vault root: {dest}")
        dest.parent.mkdir(parents=True, exist_ok=True)

        tmp_src_path: Path | None = None
        tmp_out_fd, tmp_out_str = tempfile.mkstemp(
            prefix=f".{dest.stem}_", suffix=".wav", dir=str(dest.parent)
        )
        os.close(tmp_out_fd)
        tmp_out_path = Path(tmp_out_str)

        try:
            in_fmt_args: list[str] = []
            if isinstance(source, (bytes, bytearray)):
                raw_bytes = bytes(source)
                if input_format is not None or not self._is_self_describing_audio(raw_bytes):
                    in_fmt_args = [
                        "-f",
                        input_format or "s16le",
                        "-ar",
                        str(int(raw_sample_rate)),
                        "-ac",
                        str(int(raw_channels)),
                    ]
                fd, src_str = tempfile.mkstemp(
                    prefix=".raw_sfx_", suffix=".bin", dir=str(dest.parent)
                )
                tmp_src_path = Path(src_str)
                with os.fdopen(fd, "wb") as fh:
                    fh.write(raw_bytes)
                input_path = tmp_src_path
            else:
                input_path = Path(source).resolve()
                if input_format is not None or input_path.suffix.lower() == ".pcm":
                    in_fmt_args = [
                        "-f",
                        input_format or "s16le",
                        "-ar",
                        str(int(raw_sample_rate)),
                        "-ac",
                        str(int(raw_channels)),
                    ]

            proc = subprocess.run(  # noqa: S603
                [
                    ffmpeg,
                    "-y",
                    "-v",
                    "error",
                    "-protocol_whitelist",
                    "file,pipe",
                    *in_fmt_args,
                    "-i",
                    str(input_path),
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-c:a",
                    "pcm_f32le",
                    str(tmp_out_path),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=60,
            )
            if (
                proc.returncode != 0
                or not tmp_out_path.is_file()
                or tmp_out_path.stat().st_size == 0
            ):
                raise RuntimeError(
                    "FFmpeg failed normalizing audio asset to 48kHz stereo WAV: "
                    f"{proc.stderr.strip()}"
                )
            os.replace(tmp_out_path, dest)
            return dest
        except Exception:
            if tmp_out_path.exists():
                tmp_out_path.unlink(missing_ok=True)
            raise
        finally:
            if tmp_src_path is not None and tmp_src_path.exists():
                tmp_src_path.unlink(missing_ok=True)

    async def resolve_or_generate(
        self,
        asset_id: str,
        *,
        kind: Literal["sfx", "bgm"] | str = "sfx",
        prompt: str | None = None,
        duration_s: float | None = 1.5,
        elevenlabs: Any | None = None,
    ) -> Path:
        """Resolve local asset first, falling back to ElevenLabs SFX generation when missing."""
        existing = self.resolve(asset_id, kind=kind)
        if existing is not None:
            return existing

        clean_id = validate_audio_asset_id(asset_id)
        norm_kind = str(kind).strip().lower()
        if norm_kind != "sfx":
            raise FileNotFoundError(
                f"BGM asset '{clean_id}' not found in {self._kind_dir(norm_kind)}"
            )

        resolved_prompt = (prompt or DEFAULT_MECHANICAL_PRESETS.get(clean_id) or "").strip()
        if elevenlabs is None or not resolved_prompt:
            raise FileNotFoundError(
                f"SFX asset '{clean_id}' not found in local vault and generation is unavailable"
            )

        gen_fn = getattr(elevenlabs, "generate_sfx", None)
        if not callable(gen_fn):
            raise RuntimeError("Provided elevenlabs client does not expose async generate_sfx()")

        raw_audio = bytes(await gen_fn(resolved_prompt, duration_seconds=duration_s))
        if not raw_audio:
            raise ValueError(
                f"ElevenLabs generate_sfx returned empty audio bytes for '{clean_id}'"
            )
        dest_wav = self._kind_dir("sfx") / f"{clean_id}.wav"
        return self.ingest_to_48k_stereo_wav(raw_audio, dest_wav)
