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
    },
    "6gb_studio": {
        "x264_threads": 3,
        "x264_rc_lookahead": 30,
    },
}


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
    ) -> list[str]:
        """Build shell=False FFmpeg args with closed 0.5s GOP, BT.709, 48kHz AAC, NO editlist 0."""
        prof = self._load_profile(profile)
        threads = int(prof.get("x264_threads", 3))
        rc_lookahead = int(prof.get("x264_rc_lookahead", 30))

        # 0.5-second closed GOP: 30 frames @60fps, 15 frames @30fps
        keyint = 30 if graph.fps == 60 else (15 if graph.fps == 30 else max(1, graph.fps // 2))
        x264_params = (
            f"threads={threads}:lookahead_threads=1:rc-lookahead={rc_lookahead}:"
            f"keyint={keyint}:min-keyint={keyint}:scenecut=0:ref=3:bframes=2:open-gop=0"
        )

        # IMPORTANT: STRICTLY NO "-use_editlist 0" so AAC priming delay stays in sync!
        # Stdin video format matches renderer/engine/cdp_pipe.mjs (`image2pipe` + `png`).
        # Lock protocol_whitelist to file,pipe before each input and pin audio demuxer.
        args: list[str] = [
            "ffmpeg",
            "-y",
            "-protocol_whitelist",
            "file,pipe",
            "-f",
            "image2pipe",
            "-vcodec",
            "png",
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
                (
                    f"scale={graph.width}:{graph.height}:flags=lanczos:"
                    "out_color_matrix=bt709:out_range=tv,format=yuv420p"
                ),
                "-c:v",
                "libx264",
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
