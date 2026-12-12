"""Chrome 158 Headless CDP + FFmpeg libx264 deterministic vertical video render backend."""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from persiancraft.core.domain import CompositionGraphV1, PluginKind, PluginManifest
from persiancraft.core.security import redact_secrets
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
_DEFAULT_RENDER_TIMEOUT_SECONDS = 300.0
_MAX_RENDER_TIMEOUT_SECONDS = 3600.0
_DEFAULT_PREVIEW_TIMEOUT_SECONDS = 120.0
_GRACEFUL_TERMINATE_WAIT_SECONDS = 3.0
_MAX_PREVIEW_FRAMES = 16
_MAX_CONTACT_SHEET_DIM = 6
_MAX_CONTACT_SHEET_CELLS = 24
_CONTACT_SHEET_RE = re.compile(r"^\s*([1-9]\d?)\s*[xX]\s*([1-9]\d?)\s*$")
_PLAYWRIGHT_REVISION_RE = re.compile(r"chromium[^0-9]*(\d+)")
_PLAYWRIGHT_SYSTEM_CACHE_ROOT = Path("/root/.cache/ms-playwright")
_PREVIEW_IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})


def _is_executable_file(candidate: Path) -> bool:
    try:
        return candidate.is_file() and os.access(candidate, os.X_OK)
    except OSError:
        return False


def _resolve_candidate_binary(raw: str | None) -> Path | None:
    if not raw or not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    path = Path(cleaned)
    if _is_executable_file(path):
        return path.resolve()
    if "/" not in cleaned and "\\" not in cleaned:
        found = shutil.which(cleaned)
        if found:
            found_path = Path(found)
            if _is_executable_file(found_path):
                return found_path.resolve()
    return None


def _playwright_revision_sort_key(path: Path) -> tuple[int, str]:
    match = _PLAYWRIGHT_REVISION_RE.search(str(path))
    rev = int(match.group(1)) if match else -1
    return (rev, str(path))


def resolve_chrome_binary(explicit: str | None = None) -> Path | None:
    """Discover a real executable Chromium/Chrome binary across env, PATH, and Playwright cache."""
    # 1. Explicit override, PERSIANCRAFT_CHROME_BIN, CHROME_PATH
    for raw in (
        explicit,
        os.environ.get("PERSIANCRAFT_CHROME_BIN"),
        os.environ.get("CHROME_PATH"),
    ):
        resolved = _resolve_candidate_binary(raw)
        if resolved is not None:
            return resolved

    # 2. Standard system binaries on PATH
    for name in ("chromium", "chromium-browser", "google-chrome"):
        found = shutil.which(name)
        if found:
            candidate = Path(found)
            if _is_executable_file(candidate):
                return candidate.resolve()

    # 3. Playwright browser cache globs (newest revision wins)
    cache_roots: list[Path] = []
    home_cache = Path.home() / ".cache" / "ms-playwright"
    cache_roots.append(home_cache)
    if home_cache != _PLAYWRIGHT_SYSTEM_CACHE_ROOT:
        cache_roots.append(_PLAYWRIGHT_SYSTEM_CACHE_ROOT)

    for root in cache_roots:
        if not root.is_dir():
            continue
        try:
            matches = list(root.glob("chromium*/chrome-linux*/chrome"))
        except OSError:
            continue
        for match in sorted(matches, key=_playwright_revision_sort_key, reverse=True):
            if _is_executable_file(match):
                return match.resolve()

    return None


def _validate_preview_timestamps(
    preview_frames: Sequence[int] | str | None,
) -> list[int]:
    """Validate preview frame timestamps (non-negative integer milliseconds)."""
    if preview_frames is None:
        return []

    raw_items: list[Any]
    if isinstance(preview_frames, str):
        stripped = preview_frames.strip()
        if not stripped:
            return []
        raw_items = [part.strip() for part in stripped.split(",")]
    else:
        raw_items = list(preview_frames)

    if len(raw_items) > _MAX_PREVIEW_FRAMES:
        raise ValueError(
            f"Too many preview_frames ({len(raw_items)}); maximum allowed is {_MAX_PREVIEW_FRAMES}"
        )

    validated: list[int] = []
    for item in raw_items:
        if isinstance(item, bool):
            raise ValueError(f"Invalid preview frame timestamp: {item!r}")
        if isinstance(item, int):
            ms = item
        elif isinstance(item, str):
            if not re.fullmatch(r"\d+", item):
                raise ValueError(
                    f"Invalid preview frame timestamp {item!r}; expected non-negative integer ms"
                )
            ms = int(item)
        else:
            raise ValueError(
                f"Invalid preview frame timestamp {item!r}; expected non-negative integer ms"
            )
        if ms < 0:
            raise ValueError(f"Preview frame timestamp must be >= 0, got {ms}")
        validated.append(ms)
    return validated


def _validate_contact_sheet(contact_sheet: str | tuple[int, int] | None) -> str | None:
    """Validate contact-sheet grid specification (`<cols>x<rows>`)."""
    if contact_sheet is None:
        return None

    if isinstance(contact_sheet, tuple):
        if len(contact_sheet) != 2:
            raise ValueError(
                f"Invalid contact_sheet tuple {contact_sheet!r}; expected (cols, rows)"
            )
        cols, rows = contact_sheet
        if (
            isinstance(cols, bool)
            or isinstance(rows, bool)
            or not isinstance(cols, int)
            or not isinstance(rows, int)
        ):
            raise ValueError(
                f"Invalid contact_sheet dimensions {contact_sheet!r}; expected positive integers"
            )
    elif isinstance(contact_sheet, str):
        match = _CONTACT_SHEET_RE.fullmatch(contact_sheet)
        if not match:
            raise ValueError(
                f"Invalid contact_sheet {contact_sheet!r}; expected '<cols>x<rows>' (e.g. '3x2')"
            )
        cols, rows = int(match.group(1)), int(match.group(2))
    else:
        raise ValueError(f"Invalid contact_sheet type: {type(contact_sheet).__name__}")

    if not (1 <= cols <= _MAX_CONTACT_SHEET_DIM and 1 <= rows <= _MAX_CONTACT_SHEET_DIM):
        raise ValueError(
            f"contact_sheet dimensions {cols}x{rows} out of bounds "
            f"(1..{_MAX_CONTACT_SHEET_DIM} per axis)"
        )
    if cols * rows > _MAX_CONTACT_SHEET_CELLS:
        raise ValueError(
            f"contact_sheet cell count {cols * rows} exceeds maximum {_MAX_CONTACT_SHEET_CELLS}"
        )
    return f"{cols}x{rows}"


def _write_json_atomic(target_path: Path, payload: dict[str, Any]) -> None:
    """Atomically persist JSON payload via temp file + fsync + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except BaseException:
        if tmp_path is not None:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
        raise


def _compute_render_timeout(
    bundle_payload: dict[str, Any],
    timeout_seconds: float | None,
) -> float:
    """Determine subprocess timeout (default 300s, scaled up for longform videos)."""
    if timeout_seconds is not None:
        if isinstance(timeout_seconds, bool) or timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be > 0, got {timeout_seconds!r}")
        return float(timeout_seconds)

    raw_dur: Any = None
    graph = bundle_payload.get("composition_graph")
    if isinstance(graph, dict):
        raw_dur = graph.get("total_duration_ms")
    if raw_dur is None:
        canvas = bundle_payload.get("canvas")
        if isinstance(canvas, dict):
            raw_dur = canvas.get("total_duration_ms")
    if isinstance(raw_dur, (int, float)) and not isinstance(raw_dur, bool) and raw_dur > 60_000:
        scaled = (float(raw_dur) / 1000.0) * 5.0 + 120.0
        return min(_MAX_RENDER_TIMEOUT_SECONDS, max(_DEFAULT_RENDER_TIMEOUT_SECONDS, scaled))
    return _DEFAULT_RENDER_TIMEOUT_SECONDS


def _build_chrome_subprocess_env(chrome_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    chrome_str = str(chrome_path)
    env["PERSIANCRAFT_CHROME_BIN"] = chrome_str
    env["CHROME_BIN"] = chrome_str
    geteuid = getattr(os, "geteuid", None)
    if callable(geteuid) and geteuid() == 0:
        env.setdefault("PERSIANCRAFT_CHROME_NO_SANDBOX", "1")
    return env


def _run_cdp_subprocess(
    cmd: list[str],
    *,
    env: dict[str, str],
    timeout_seconds: float,
    timeout_label: str,
) -> subprocess.CompletedProcess[str]:
    """Run cdp_pipe.mjs with graceful SIGTERM -> 3s wait -> SIGKILL cleanup on timeout."""
    proc = subprocess.Popen(  # noqa: S603
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired as exc:
        with contextlib.suppress(OSError):
            proc.terminate()
        try:
            stdout_tail, stderr_tail = proc.communicate(timeout=_GRACEFUL_TERMINATE_WAIT_SECONDS)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError):
                proc.kill()
            with contextlib.suppress(OSError):
                proc.wait()
            stdout_tail, stderr_tail = proc.communicate()
        detail = redact_secrets((stderr_tail or stdout_tail or "").strip()[-800:])
        msg = redact_secrets(f"{timeout_label} timed out after {timeout_seconds:.1f}s")
        if detail:
            msg = f"{msg}: {detail}"
        raise RuntimeError(msg) from exc
    except BaseException:
        with contextlib.suppress(OSError):
            proc.terminate()
        try:
            proc.wait(timeout=_GRACEFUL_TERMINATE_WAIT_SECONDS)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(OSError):
                proc.kill()
            with contextlib.suppress(OSError):
                proc.wait()
        raise
    return subprocess.CompletedProcess(
        args=cmd,
        returncode=int(proc.returncode if proc.returncode is not None else 1),
        stdout=stdout or "",
        stderr=stderr or "",
    )


def _collect_preview_images(output_path: Path, stdout_text: str) -> list[Path]:
    """Collect non-empty generated preview/contact-sheet image paths from disk & stdout JSON."""
    candidates: list[Path] = []
    seen: set[Path] = set()

    def _add(p: Path) -> None:
        try:
            resolved = p.resolve()
        except OSError:
            return
        if resolved not in seen and resolved.is_file() and resolved.stat().st_size > 0:
            seen.add(resolved)
            candidates.append(resolved)

    if output_path.is_file():
        _add(output_path)
    elif output_path.is_dir():
        for child in sorted(output_path.iterdir()):
            if child.suffix.lower() in _PREVIEW_IMAGE_EXTS:
                _add(child)

    if stdout_text.strip():
        try:
            parsed = json.loads(stdout_text.strip().splitlines()[-1])
        except ValueError:
            try:
                parsed = json.loads(stdout_text)
            except ValueError:
                parsed = None
        if isinstance(parsed, dict):
            for key in ("output_path", "contact_sheet", "contact_sheet_path"):
                val = parsed.get(key)
                if isinstance(val, str) and val.strip():
                    _add(Path(val))
            for key in ("images", "frames", "output_paths", "preview_paths"):
                seq = parsed.get(key)
                if isinstance(seq, list):
                    for item in seq:
                        if isinstance(item, str) and item.strip():
                            _add(Path(item))
                        elif isinstance(item, dict):
                            for subk in ("path", "output_path", "file"):
                                subval = item.get(subk)
                                if isinstance(subval, str) and subval.strip():
                                    _add(Path(subval))
    return candidates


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

    def _resolve_cdp_pipe_script(self) -> Path:
        primary = self._settings.base_dir / "renderer" / "engine" / "cdp_pipe.mjs"
        if primary.is_file():
            return primary
        fallback = Path(__file__).resolve().parents[3] / "renderer" / "engine" / "cdp_pipe.mjs"
        return fallback if fallback.is_file() else primary

    def healthcheck(self) -> dict[str, Any]:
        node_bin = shutil.which("node")
        ffmpeg_bin = shutil.which("ffmpeg")
        cdp_pipe_path = self._resolve_cdp_pipe_script()
        chrome_path = resolve_chrome_binary()

        node_ok = node_bin is not None
        ffmpeg_ok = ffmpeg_bin is not None
        cdp_pipe_ok = cdp_pipe_path.is_file()
        chrome_ok = chrome_path is not None

        return {
            "ok": bool(node_ok and ffmpeg_ok),
            "default_profile": self.manifest.config.get("default_profile", "6gb_studio"),
            "ram_budget_mb": self.manifest.ram_budget_mb,
            "requires_subprocess": True,
            "live_render_ready": bool(node_ok and ffmpeg_ok and cdp_pipe_ok and chrome_ok),
            "chromium_available": chrome_ok,
            "chromium_path": str(chrome_path) if chrome_path else None,
            "node_available": node_ok,
            "ffmpeg_available": ffmpeg_ok,
            "cdp_pipe_available": cdp_pipe_ok,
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
                    "aresample=async=1:first_pts=0,apad",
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

    def execute_render_bundle(
        self,
        bundle_payload: dict[str, Any],
        output_mp4: Path,
        *,
        bundle_path: Path | None = None,
        audio_path: Path | None = None,
        assets_root: Path | None = None,
        profile: str | None = None,
        audio_stream_copy: bool = False,
        frame_format: str = "jpeg",
        jpeg_quality: int = _DEFAULT_JPEG_QUALITY,
        preset: str | None = None,
        port: int = 0,
        chrome_bin: str | None = None,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Atomically persist bundle JSON and execute live CDP -> FFmpeg MP4 render."""
        effective_timeout = _compute_render_timeout(bundle_payload, timeout_seconds)
        node_bin = shutil.which("node")
        if not node_bin:
            raise RuntimeError("Node.js binary ('node') is required for live CDP rendering")

        cdp_pipe_path = self._resolve_cdp_pipe_script()
        if not cdp_pipe_path.is_file():
            raise RuntimeError(f"CDP render script not found: {cdp_pipe_path}")

        chrome_path = resolve_chrome_binary(chrome_bin)
        if chrome_path is None:
            raise RuntimeError(
                "No executable Chromium/Chrome binary found. Install Chromium or set "
                "PERSIANCRAFT_CHROME_BIN / CHROME_PATH."
            )

        resolved_output = Path(output_mp4).resolve()
        resolved_output.parent.mkdir(parents=True, exist_ok=True)
        resolved_bundle = (
            Path(bundle_path).resolve()
            if bundle_path is not None
            else (resolved_output.parent / "render_bundle.json")
        )
        _write_json_atomic(resolved_bundle, bundle_payload)

        cli_args = self.build_cdp_pipe_cli_args(
            resolved_bundle,
            resolved_output,
            profile=profile,
            audio_path=audio_path,
            assets_root=assets_root,
            audio_stream_copy=audio_stream_copy,
            frame_format=frame_format,
            jpeg_quality=jpeg_quality,
            preset=preset,
            port=port,
            dry_run=False,
        )
        cmd = [node_bin, str(cdp_pipe_path), *cli_args]
        env = _build_chrome_subprocess_env(chrome_path)

        t0 = time.monotonic()
        proc = _run_cdp_subprocess(
            cmd,
            env=env,
            timeout_seconds=effective_timeout,
            timeout_label=f"Live CDP render for {resolved_output}",
        )
        elapsed_ms = int(round((time.monotonic() - t0) * 1000.0))

        if proc.returncode != 0:
            stderr_tail = redact_secrets((proc.stderr or proc.stdout or "").strip()[-1500:])
            raise RuntimeError(
                f"Live CDP render failed with exit code {proc.returncode}: {stderr_tail}"
            )

        if not resolved_output.is_file() or resolved_output.stat().st_size <= 0:
            raise RuntimeError(
                f"Live CDP render exited 0 but produced missing/empty MP4: {resolved_output}"
            )

        return {
            "output_mp4": str(resolved_output),
            "bundle_path": str(resolved_bundle),
            "bytes": resolved_output.stat().st_size,
            "elapsed_ms": elapsed_ms,
            "chrome_path": str(chrome_path),
        }

    def execute_preview_frames(
        self,
        bundle_payload: dict[str, Any],
        output_path: Path,
        *,
        preview_frames: Sequence[int] | str | None = None,
        contact_sheet: str | tuple[int, int] | None = None,
        bundle_path: Path | None = None,
        assets_root: Path | None = None,
        frame_format: str = "jpeg",
        jpeg_quality: int = _DEFAULT_JPEG_QUALITY,
        port: int = 0,
        chrome_bin: str | None = None,
        timeout_seconds: float = _DEFAULT_PREVIEW_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        """Render selected preview frames and/or a contact-sheet image via cdp_pipe.mjs."""
        validated_timestamps = _validate_preview_timestamps(preview_frames)
        validated_sheet = _validate_contact_sheet(contact_sheet)
        if not validated_timestamps and validated_sheet is None:
            raise ValueError("At least one of preview_frames or contact_sheet must be provided")

        validated_format = _validate_frame_format(frame_format)
        validated_quality = _validate_jpeg_quality(jpeg_quality)
        if isinstance(timeout_seconds, bool) or timeout_seconds <= 0:
            raise ValueError(f"timeout_seconds must be > 0, got {timeout_seconds!r}")

        node_bin = shutil.which("node")
        if not node_bin:
            raise RuntimeError("Node.js binary ('node') is required for preview frame rendering")

        cdp_pipe_path = self._resolve_cdp_pipe_script()
        if not cdp_pipe_path.is_file():
            raise RuntimeError(f"CDP render script not found: {cdp_pipe_path}")

        chrome_path = resolve_chrome_binary(chrome_bin)
        if chrome_path is None:
            raise RuntimeError(
                "No executable Chromium/Chrome binary found. Install Chromium or set "
                "PERSIANCRAFT_CHROME_BIN / CHROME_PATH."
            )

        resolved_output = Path(output_path).resolve()
        if resolved_output.is_dir():
            default_ext = ".png" if validated_format == "png" else ".jpg"
            default_name = (
                f"contact_sheet{default_ext}"
                if validated_sheet is not None
                else f"preview{default_ext}"
            )
            target_file = resolved_output / default_name
        else:
            resolved_output.parent.mkdir(parents=True, exist_ok=True)
            target_file = resolved_output

        resolved_bundle = (
            Path(bundle_path).resolve()
            if bundle_path is not None
            else (target_file.parent / "preview_bundle.json")
        )
        _write_json_atomic(resolved_bundle, bundle_payload)

        # cdp_pipe.mjs keeps --preview-frames and --contact-sheet separate per invocation.
        invocations: list[tuple[list[str], Path]] = []
        base_args: list[str] = [
            "--bundle",
            str(resolved_bundle),
            "--frame-format",
            validated_format,
            "--jpeg-quality",
            str(validated_quality),
        ]
        if port > 0:
            base_args.extend(["--port", str(port)])
        if assets_root is not None:
            base_args.extend(["--assets-root", str(assets_root)])

        if validated_timestamps and validated_sheet is not None:
            preview_ext = target_file.suffix or (".png" if validated_format == "png" else ".jpg")
            preview_target = target_file.with_name(f"{target_file.stem}_preview{preview_ext}")
            invocations.append(
                (
                    [
                        *base_args,
                        "--output",
                        str(preview_target),
                        "--preview-frames",
                        ",".join(str(ms) for ms in validated_timestamps),
                    ],
                    preview_target,
                )
            )
            invocations.append(
                (
                    [
                        *base_args,
                        "--output",
                        str(target_file),
                        "--contact-sheet",
                        validated_sheet,
                    ],
                    target_file,
                )
            )
        elif validated_timestamps:
            invocations.append(
                (
                    [
                        *base_args,
                        "--output",
                        str(target_file),
                        "--preview-frames",
                        ",".join(str(ms) for ms in validated_timestamps),
                    ],
                    target_file,
                )
            )
        else:
            assert validated_sheet is not None
            invocations.append(
                (
                    [
                        *base_args,
                        "--output",
                        str(target_file),
                        "--contact-sheet",
                        validated_sheet,
                    ],
                    target_file,
                )
            )

        env = _build_chrome_subprocess_env(chrome_path)
        t0 = time.monotonic()
        generated_images: list[Path] = []
        seen_images: set[Path] = set()

        for cli_args, inv_output in invocations:
            cmd = [node_bin, str(cdp_pipe_path), *cli_args]
            proc = _run_cdp_subprocess(
                cmd,
                env=env,
                timeout_seconds=float(timeout_seconds),
                timeout_label=f"Preview render for {inv_output}",
            )

            if proc.returncode != 0:
                stderr_tail = redact_secrets((proc.stderr or proc.stdout or "").strip()[-1500:])
                raise RuntimeError(
                    f"Preview render failed with exit code {proc.returncode}: {stderr_tail}"
                )

            for img in _collect_preview_images(inv_output, proc.stdout or ""):
                if img not in seen_images:
                    seen_images.add(img)
                    generated_images.append(img)

        elapsed_ms = int(round((time.monotonic() - t0) * 1000.0))

        if not generated_images:
            raise RuntimeError(
                f"Preview render exited 0 but produced no image files at {target_file}"
            )

        total_bytes = sum(img.stat().st_size for img in generated_images)
        return {
            "output_path": str(target_file),
            "bundle_path": str(resolved_bundle),
            "images": [str(img) for img in generated_images],
            "bytes": total_bytes,
            "preview_frames": validated_timestamps,
            "contact_sheet": validated_sheet,
            "elapsed_ms": elapsed_ms,
            "chrome_path": str(chrome_path),
        }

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
