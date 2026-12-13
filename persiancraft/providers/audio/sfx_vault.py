"""Local-first audio vault for SFX/BGM with safe ID validation and FFmpeg normalization."""

from __future__ import annotations

import os
import re
import shutil
import struct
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
_ALLOWED_RAW_PCM_FORMATS: frozenset[str] = frozenset(
    {
        "s8",
        "u8",
        "s16le",
        "s16be",
        "u16le",
        "u16be",
        "s24le",
        "s24be",
        "u24le",
        "u24be",
        "s32le",
        "s32be",
        "u32le",
        "u32be",
        "f32le",
        "f32be",
        "f64le",
        "f64be",
        "mulaw",
        "alaw",
    }
)
_ALLOWED_CONTAINER_AUDIO_FORMATS: frozenset[str] = frozenset(
    {
        "wav",
        "mp3",
        "ogg",
        "opus",
        "flac",
        "aac",
        "adts",
        "aiff",
        "caf",
        "m4a",
        "mov",
        "mp4",
        "matroska",
        "webm",
    }
)
_ALLOWED_AUDIO_INPUT_FORMATS: frozenset[str] = (
    _ALLOWED_RAW_PCM_FORMATS | _ALLOWED_CONTAINER_AUDIO_FORMATS
)
# Map allowlisted user-facing format aliases to actual FFmpeg input demuxer names.
_INPUT_FORMAT_DEMUXER_ALIASES: dict[str, str] = {
    "adts": "aac",
    "opus": "ogg",
}
_IEEE_FLOAT_SUBFORMAT_GUID = b"\x03\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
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
    def _inspect_adts_header(raw: bytes) -> tuple[Literal["none", "complete", "truncated"], int]:
        """Classify a leading ADTS AAC frame header as complete, truncated, or absent."""
        if len(raw) < 7 or raw[0] != 0xFF or (raw[1] & 0xF6) != 0xF0:
            return ("none", 0)
        adts_hdr_len = 7 if (raw[1] & 0x01) else 9
        adts_profile = (raw[2] >> 6) & 0x03
        adts_sr_idx = (raw[2] >> 2) & 0x0F
        # ADTS channel configuration 0 is valid when layout is carried in a Program Config Element.
        adts_chan_cfg = ((raw[2] & 0x01) << 2) | ((raw[3] >> 6) & 0x03)
        adts_frame_len = ((raw[3] & 0x03) << 11) | (raw[4] << 3) | (raw[5] >> 5)
        if adts_profile == 3 or adts_sr_idx > 12 or not (0 <= adts_chan_cfg <= 7):
            return ("none", 0)
        if adts_frame_len < adts_hdr_len:
            return ("none", 0)
        if adts_frame_len > len(raw):
            return ("truncated", adts_frame_len)
        return ("complete", adts_frame_len)

    @classmethod
    def _is_self_describing_audio(cls, raw: bytes) -> bool:
        if len(raw) < 4:
            return False
        if raw[:4] in (b"RIFF", b"OggS", b"fLaC", b"FORM") or raw[:3] == b"ID3":
            return True
        if len(raw) >= 8 and raw[4:8] == b"ftyp":
            return True
        # ADTS AAC frame header (12-bit sync 0xFFF, Layer 00, valid profile/sr_idx/channels/len)
        adts_state, _adts_len = cls._inspect_adts_header(raw)
        if adts_state == "complete":
            return True
        if adts_state == "truncated":
            return False
        # Bare MPEG Audio Layer II/III (MP2/MP3) frame header; excludes Layer 0 (reserved) and
        # Layer I (0xFF 0xFF false positives on raw s16le PCM starting with -1).
        if raw[0] == 0xFF and (raw[1] & 0xE0) == 0xE0:
            mpeg_ver = (raw[1] >> 3) & 0x03
            mpeg_layer = (raw[1] >> 1) & 0x03
            bitrate_idx = (raw[2] >> 4) & 0x0F
            sr_idx = (raw[2] >> 2) & 0x03
            if (
                mpeg_ver != 0x01
                and mpeg_layer in (1, 2)
                and bitrate_idx not in (0x00, 0x0F)
                and sr_idx != 0x03
            ):
                return True
        return False

    @staticmethod
    def _validate_normalized_wav(wav_path: Path) -> bool:
        """Verify FFmpeg produced a valid 48 kHz stereo IEEE float32 WAV with >= 1 audio frame."""
        if not wav_path.is_file():
            return False
        data = wav_path.read_bytes()
        if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
            return False
        pos = 12
        fmt_ok = False
        data_size = 0
        while pos + 8 <= len(data):
            cid = data[pos : pos + 4]
            csize = struct.unpack("<I", data[pos + 4 : pos + 8])[0]
            cbody = data[pos + 8 : pos + 8 + csize]
            if cid == b"fmt " and len(cbody) == csize and len(cbody) >= 16:
                fmt_tag, channels, sr, _br, _ba, bits = struct.unpack("<HHIIHH", cbody[:16])
                is_ieee_f32 = fmt_tag == 3 or (
                    fmt_tag == 0xFFFE
                    and len(cbody) >= 40
                    and cbody[24:40] == _IEEE_FLOAT_SUBFORMAT_GUID
                )
                fmt_ok = is_ieee_f32 and channels == 2 and sr == 48000 and bits == 32
            elif cid == b"data":
                if len(cbody) != csize:
                    return False
                data_size = csize
                break
            pos += 8 + csize + (csize & 1)
        return fmt_ok and data_size > 0 and (data_size % 8 == 0)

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
        if input_format is not None:
            if not isinstance(input_format, str):
                raise ValueError(f"Invalid input_format {input_format!r}")
            cleaned_input_format: str | None = input_format.strip().lower()
            if cleaned_input_format not in _ALLOWED_AUDIO_INPUT_FORMATS:
                raise ValueError(
                    f"Unsupported or unsafe input_format {input_format!r}; "
                    "expected an allowed audio/PCM demuxer"
                )
            ffmpeg_input_format: str | None = _INPUT_FORMAT_DEMUXER_ALIASES.get(
                cleaned_input_format, cleaned_input_format
            )
        else:
            cleaned_input_format = None
            ffmpeg_input_format = None

        if (
            isinstance(raw_sample_rate, bool)
            or not isinstance(raw_sample_rate, int)
            or raw_sample_rate <= 0
        ):
            raise ValueError(f"raw_sample_rate must be a positive integer, got {raw_sample_rate!r}")
        if (
            isinstance(raw_channels, bool)
            or not isinstance(raw_channels, int)
            or not (1 <= raw_channels <= 8)
        ):
            raise ValueError(f"raw_channels must be an integer in 1..8, got {raw_channels!r}")

        if isinstance(source, (bytes, bytearray)):
            raw_bytes: bytes | None = bytes(source)
            if not raw_bytes:
                raise ValueError("Audio source bytes must be non-empty")
            if cleaned_input_format is None:
                adts_state, adts_frame_len = self._inspect_adts_header(raw_bytes)
                if adts_state == "truncated":
                    raise ValueError(
                        "Truncated ADTS AAC audio stream: declared first frame length "
                        f"({adts_frame_len} bytes) exceeds input buffer ({len(raw_bytes)} bytes)"
                    )
            source_path: Path | None = None
        else:
            raw_bytes = None
            source_path = Path(source).resolve()
            if not source_path.is_file():
                raise FileNotFoundError(f"Audio source file not found: {source_path}")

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
            if raw_bytes is not None:
                if ffmpeg_input_format is not None:
                    in_fmt_args = ["-f", ffmpeg_input_format]
                    if cleaned_input_format in _ALLOWED_RAW_PCM_FORMATS:
                        in_fmt_args.extend(
                            ["-ar", str(raw_sample_rate), "-ac", str(raw_channels)]
                        )
                elif not self._is_self_describing_audio(raw_bytes):
                    in_fmt_args = [
                        "-f",
                        "s16le",
                        "-ar",
                        str(raw_sample_rate),
                        "-ac",
                        str(raw_channels),
                    ]
                fd, src_str = tempfile.mkstemp(
                    prefix=".raw_sfx_", suffix=".bin", dir=str(dest.parent)
                )
                tmp_src_path = Path(src_str)
                try:
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(raw_bytes)
                except Exception:
                    if tmp_src_path.exists():
                        tmp_src_path.unlink(missing_ok=True)
                    raise
                input_path = tmp_src_path
            else:
                assert source_path is not None
                input_path = source_path
                if ffmpeg_input_format is not None:
                    in_fmt_args = ["-f", ffmpeg_input_format]
                    if cleaned_input_format in _ALLOWED_RAW_PCM_FORMATS:
                        in_fmt_args.extend(
                            ["-ar", str(raw_sample_rate), "-ac", str(raw_channels)]
                        )
                elif input_path.suffix.lower() == ".pcm":
                    in_fmt_args = [
                        "-f",
                        "s16le",
                        "-ar",
                        str(raw_sample_rate),
                        "-ac",
                        str(raw_channels),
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
            if proc.returncode != 0 or not self._validate_normalized_wav(tmp_out_path):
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
