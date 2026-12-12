"""Chrome 158 Headless CDP + FFmpeg libx264 deterministic vertical video render backend."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from persiancraft.core.domain import CompositionGraphV1, PluginKind, PluginManifest
from persiancraft.core.settings import Settings

_DEFAULT_PROFILES: dict[str, dict[str, Any]] = {
    "4gb_safe": {
        "x264_threads": 2,
        "x264_rc_lookahead": 20,
        "x264_preset": "veryfast",
    },
    "6gb_studio": {
        "x264_threads": 3,
        "x264_rc_lookahead": 30,
        "x264_preset": "faster",
    },
}

_ALLOWED_FRAME_FORMATS: frozenset[str] = frozenset({"jpeg", "png"})
_FRAME_FORMAT_TO_VCODEC: dict[str, str] = {
    "jpeg": "mjpeg",
    "png": "png",
}
_ALLOWED_X264_PRESETS: frozenset[str] = frozenset(
    {"ultrafast", "superfast", "veryfast", "faster", "fast", "medium"}
)
_DEFAULT_PRESET_BY_PROFILE: dict[str, str] = {
    "4gb_safe": "veryfast",
    "6gb_studio": "faster",
}
_DEFAULT_JPEG_QUALITY = 92
_MIN_JPEG_QUALITY = 60
_MAX_JPEG_QUALITY = 100


def _validate_frame_format(frame_format: str) -> str:
    if not isinstance(frame_format, str) or frame_format not in _ALLOWED_FRAME_FORMATS:
        raise ValueError(
            f"Unsupported frame_format {frame_format!r}; expected one of: jpeg, png"
        )
    return frame_format


def _validate_jpeg_quality(jpeg_quality: int) -> int:
    if (
        isinstance(jpeg_quality, bool)
        or not isinstance(jpeg_quality, int)
        or not (_MIN_JPEG_QUALITY <= jpeg_quality <= _MAX_JPEG_QUALITY)
    ):
        raise ValueError(
            f"Invalid jpeg_quality {jpeg_quality!r}; expected integer in "
            f"{_MIN_JPEG_QUALITY}..{_MAX_JPEG_QUALITY}"
        )
    return jpeg_quality


def _resolve_x264_preset(profile: str, prof: dict[str, Any], preset: str | None) -> str:
    candidate = (
        preset
        if preset is not None
        else prof.get("x264_preset", _DEFAULT_PRESET_BY_PROFILE.get(profile, "faster"))
    )
    if not isinstance(candidate, str) or candidate not in _ALLOWED_X264_PRESETS:
        raise ValueError(
            f"Unsupported x264 preset {candidate!r}; expected one of: "
            "ultrafast, superfast, veryfast, faster, fast, medium"
        )
    return candidate


_AUDIO_DEMUXER_BY_EXT: dict[str, str] = {
    ".wav": "wav",
    ".mp3": "mp3",
    ".ogg": "ogg",
    ".opus": "ogg",
    ".aac": "aac",
    ".flac": "flac",
    ".m4a": "mov,mp4,m4a,3gp,3g2,mj2",
    ".mp4": "mov,mp4,m4a,3gp,3g2,mj2",
    ".webm": "matroska,webm",
    ".mkv": "matroska,webm",
}


def _infer_audio_demuxer(audio_path: Path) -> str | None:
    """Infer an explicit FFmpeg demuxer name from an audio file suffix."""
    return _AUDIO_DEMUXER_BY_EXT.get(Path(audio_path).suffix.lower())


class Chrome158CdpFfmpegBackend:
    """Deterministic BeginFrame Chrome 158 CDP + FFmpeg libx264 BT.709 render backend."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        self.manifest = PluginManifest(
            id="chrome158_cdp_ffmpeg",
            kind=PluginKind.RENDER,
            name="Chrome 158 CDP + FFmpeg x264 Backend",
            version="1.0.0",
            enabled=True,
            priority=10,
            ram_budget_mb=1700,
            requires_network=False,
            requires_subprocess=True,
            capabilities=[
                "cdp_begin_frame",
                "1080x1920",
                "30fps",
                "60fps",
                "libx264_bt709",
                "hook_ab_gop_splice",
            ],
            config={
                "default_profile": self._settings.runtime_profile,
                "maxrate": "8M",
                "bufsize": "8M",
            },
            description="Renders deterministic frames via Chrome CDP and encodes MP4 via FFmpeg.",
        )

    def healthcheck(self) -> dict[str, Any]:
        return {
            "ok": True,
            "default_profile": self.manifest.config.get("default_profile", "6gb_studio"),
            "ram_budget_mb": self.manifest.ram_budget_mb,
            "requires_subprocess": True,
        }

    def _load_profile(self, profile: str) -> dict[str, Any]:
        cfg_path = self._settings.resolved_config_dir() / "runtime_profiles.json"
        if cfg_path.is_file():
            try:
                raw = json.loads(cfg_path.read_text(encoding="utf-8"))
                profiles = raw.get("profiles", raw)
                if isinstance(profiles, dict) and isinstance(profiles.get(profile), dict):
                    return profiles[profile]
            except (OSError, ValueError):
                pass
        return _DEFAULT_PROFILES.get(profile, _DEFAULT_PROFILES["6gb_studio"])

    def build_ffmpeg_args(
        self,
        graph: CompositionGraphV1,
        audio_path: Path,
        output_path: Path,
        *,
        profile: str = "6gb_studio",
        audio_stream_copy: bool = False,
        frame_format: str = "jpeg",
        preset: str | None = None,
        source_width: int | None = None,
        source_height: int | None = None,
    ) -> list[str]:
        """Build shell=False FFmpeg args with closed 0.5s GOP, BT.709, 48kHz AAC, NO editlist 0."""
        validated_format = _validate_frame_format(frame_format)
        vcodec = _FRAME_FORMAT_TO_VCODEC[validated_format]
        prof = self._load_profile(profile)
        effective_preset = _resolve_x264_preset(profile, prof, preset)
        threads = int(prof.get("x264_threads", 3))
        rc_lookahead = int(prof.get("x264_rc_lookahead", 30))

        # 0.5-second closed GOP: 30 frames @60fps, 15 frames @30fps
        keyint = 30 if graph.fps == 60 else (15 if graph.fps == 30 else max(1, graph.fps // 2))
        x264_params = (
            f"threads={threads}:lookahead_threads=1:rc-lookahead={rc_lookahead}:"
            f"keyint={keyint}:min-keyint={keyint}:scenecut=0:ref=3:bframes=2:open-gop=0"
        )

        # Skip redundant Lanczos resize when CDP viewport matches output dimensions.
        eff_src_w = source_width if source_width is not None else graph.width
        eff_src_h = source_height if source_height is not None else graph.height
        if eff_src_w != graph.width or eff_src_h != graph.height:
            vf_filter = (
                f"scale={graph.width}:{graph.height}:flags=lanczos:"
                "out_color_matrix=bt709:out_range=tv,format=yuv420p"
            )
        else:
            vf_filter = "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"

        # IMPORTANT: STRICTLY NO "-use_editlist 0" so AAC priming delay stays in sync!
        # Stdin video format matches renderer/engine/cdp_pipe.mjs (`image2pipe` + `mjpeg`|`png`).
        # Lock protocol_whitelist to file,pipe before each input and pin audio demuxer.
        args: list[str] = [
            "ffmpeg",
            "-y",
            "-protocol_whitelist",
            "file,pipe",
            "-f",
            "image2pipe",
            "-vcodec",
            vcodec,
            "-framerate",
            str(graph.fps),
            "-i",
            "pipe:0",
            "-protocol_whitelist",
            "file,pipe",
        ]
        audio_demuxer = _infer_audio_demuxer(audio_path)
        if audio_demuxer is not None:
            args.extend(["-f", audio_demuxer])

        copy_audio = (
            audio_stream_copy and Path(audio_path).suffix.lower() in {".m4a", ".aac"}
        )
        args.extend(
            [
                "-i",
                str(audio_path),
                "-vf",
                vf_filter,
                "-c:v",
                "libx264",
                "-preset",
                effective_preset,
                "-crf",
                "20",
                "-pix_fmt",
                "yuv420p",
                "-colorspace",
                "bt709",
                "-color_primaries",
                "bt709",
                "-color_trc",
                "bt709",
                "-color_range",
                "tv",
                "-x264-params",
                x264_params,
                "-maxrate",
                "8M",
                "-bufsize",
                "8M",
            ]
        )
        if copy_audio:
            args.extend(["-c:a", "copy"])
        else:
            args.extend(
                [
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-af",
                    "aresample=async=1:first_pts=0",
                ]
            )
        args.extend(
            [
                "-movflags",
                "+faststart",
                "-shortest",
                str(output_path),
            ]
        )
        return args

    def build_cdp_pipe_cli_args(
        self,
        bundle_path: Path,
        output_path: Path,
        *,
        profile: str | None = None,
        audio_path: Path | None = None,
        assets_root: Path | None = None,
        audio_stream_copy: bool = False,
        frame_format: str = "jpeg",
        jpeg_quality: int = _DEFAULT_JPEG_QUALITY,
        preset: str | None = None,
        port: int = 0,
        dry_run: bool = False,
    ) -> list[str]:
        """Build validated CLI arguments for invoking renderer/engine/cdp_pipe.mjs."""
        effective_profile = profile or self._settings.runtime_profile
        prof = self._load_profile(effective_profile)
        validated_format = _validate_frame_format(frame_format)
        validated_quality = _validate_jpeg_quality(jpeg_quality)
        effective_preset = _resolve_x264_preset(effective_profile, prof, preset)

        cli_args: list[str] = [
            "--bundle",
            str(bundle_path),
            "--output",
            str(output_path),
            "--profile",
            effective_profile,
            "--frame-format",
            validated_format,
            "--jpeg-quality",
            str(validated_quality),
            "--preset",
            effective_preset,
        ]
        if port > 0:
            cli_args.extend(["--port", str(port)])
        if audio_path is not None:
            cli_args.extend(["--audio", str(audio_path)])
        if assets_root is not None:
            cli_args.extend(["--assets-root", str(assets_root)])
        if audio_stream_copy:
            cli_args.append("--audio-copy-verified")
        if dry_run:
            cli_args.append("--dry-run")
        return cli_args

    def build_chrome_sandbox_flags(self, render_port: int) -> list[str]:
        """Build hardened headless Chrome 158 flags pinned to localhost render server only."""
        return [
            "--headless=new",
            "--enable-begin-frame-control",
            "--disable-dev-shm-usage",
            "--renderer-process-limit=1",
            "--disable-gpu",
            "--disable-background-networking",
            "--disable-extensions",
            "--mute-audio",
            "--hide-scrollbars",
            "--proxy-server=http://127.0.0.1:0",
            f"--proxy-bypass-list=127.0.0.1:{render_port}",
        ]

    def format_concat_manifest(self, hook_path: Path, body_path: Path) -> str:
        """Format FFmpeg concat demuxer manifest lines for GOP-aligned Hook A/B splicing."""
        def _escape(p: Path) -> str:
            return str(p).replace("'", "'\\''")

        return f"file '{_escape(hook_path)}'\nfile '{_escape(body_path)}'\n"

    def build_hook_ab_splice_args(
        self,
        hook_path: Path,
        body_path: Path,
        output_path: Path,
        *,
        concat_list_path: Path | None = None,
    ) -> list[str]:
        """Build lossless GOP-boundary -c copy concat args for 10%-cost Hook A/B variants."""
        _ = (hook_path, body_path)
        manifest_path = concat_list_path or output_path.with_suffix(".concat.txt")
        return [
            "ffmpeg",
            "-y",
            "-protocol_whitelist",
            "file,pipe",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(manifest_path),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
