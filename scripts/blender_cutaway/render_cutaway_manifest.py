"""Subject-agnostic headless Blender cutaway shot-manifest renderer & Rec. 709 muxer.

CLI usage:
    blender -b cutaway_studio_master.blend --factory-startup \
        --python render_cutaway_manifest.py -- shot_manifest.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    import bpy as _default_bpy  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - outside Blender runtime
    _default_bpy = None

try:
    from bpy_extras.object_utils import (  # type: ignore[import-not-found]
        world_to_camera_view as _default_world_to_camera_view,
    )
except ImportError:  # pragma: no cover - outside Blender runtime
    _default_world_to_camera_view = None

try:
    from mathutils import Vector as _MathutilsVector  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - outside Blender runtime
    _MathutilsVector = None

from scripts.blender_cutaway.build_cutaway_studio_master import configure_studio_scene  # noqa: E402

__all__ = [
    "build_plate_mux_ffmpeg_args",
    "main",
    "project_anchors_to_2d",
    "render_manifest",
    "resolve_safe_asset_path",
    "validate_shot_manifest",
]

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_ALLOWED_FPS = frozenset({24, 25, 30, 50, 60})


def resolve_safe_asset_path(raw_path: str, *, base_dir: Path) -> Path:
    """Resolve an asset path strictly inside ``base_dir``, blocking path traversal."""
    if not isinstance(raw_path, str) or not raw_path.strip() or "\x00" in raw_path:
        raise ValueError(f"Invalid manifest asset_path: {raw_path!r}")
    root = base_dir.resolve()
    candidate = Path(raw_path)
    if candidate.is_absolute():
        raise ValueError(f"Manifest asset_path must be relative, got absolute path: {raw_path!r}")
    resolved = (root / candidate).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Manifest asset_path escapes base directory '{root}': {raw_path!r}")
    return resolved


def validate_shot_manifest(
    manifest: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
) -> dict[str, Any]:
    """Validate and normalize a ``shot_manifest.json`` mapping."""
    if not isinstance(manifest, Mapping):
        raise ValueError("shot_manifest must be a JSON object")

    subject_id = str(manifest.get("subject_id") or "").strip()
    if not _SAFE_ID_RE.fullmatch(subject_id):
        raise ValueError(
            f"Invalid subject_id {subject_id!r}: must match ^[A-Za-z0-9_-]{{1,64}}$"
        )

    fps = manifest.get("fps", 60)
    if isinstance(fps, bool) or not isinstance(fps, int) or fps not in _ALLOWED_FPS:
        raise ValueError(f"Invalid manifest fps {fps!r}; expected one of {sorted(_ALLOWED_FPS)}")

    raw_res = manifest.get("resolution", [1080, 1920])
    if isinstance(raw_res, list | tuple) and len(raw_res) == 2:
        width, height = int(raw_res[0]), int(raw_res[1])
    elif isinstance(raw_res, Mapping):
        width = int(raw_res.get("width", 1080))
        height = int(raw_res.get("height", 1920))
    else:
        raise ValueError(f"Invalid manifest resolution: {raw_res!r}")
    if not (16 <= width <= 4096 and 16 <= height <= 4096):
        raise ValueError(f"Manifest resolution out of bounds: {width}x{height}")

    raw_shots = manifest.get("shots")
    if not isinstance(raw_shots, list) or not raw_shots:
        raise ValueError("Manifest 'shots' must be a non-empty list")

    validated_shots: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, raw_shot in enumerate(raw_shots):
        if not isinstance(raw_shot, Mapping):
            raise ValueError(f"shots[{idx}] must be an object")
        shot_id = str(raw_shot.get("id") or "").strip()
        if not _SAFE_ID_RE.fullmatch(shot_id):
            raise ValueError(
                f"shots[{idx}].id {shot_id!r} must match ^[A-Za-z0-9_-]{{1,64}}$"
            )
        if shot_id in seen_ids:
            raise ValueError(f"Duplicate shot id in manifest: {shot_id!r}")
        seen_ids.add(shot_id)

        raw_dur = raw_shot.get("duration_s", 0.0)
        if isinstance(raw_dur, bool) or not isinstance(raw_dur, int | float):
            raise ValueError(f"shots[{idx}].duration_s must be numeric, got {raw_dur!r}")
        duration_s = float(raw_dur)
        if not math.isfinite(duration_s) or duration_s <= 0.0 or duration_s > 300.0:
            raise ValueError(
                f"shots[{idx}].duration_s must be finite in (0, 300], got {duration_s}"
            )

        raw_cut = raw_shot.get("cutaway_plane_pct", 50.0)
        if isinstance(raw_cut, bool) or not isinstance(raw_cut, int | float):
            raise ValueError(f"shots[{idx}].cutaway_plane_pct must be numeric, got {raw_cut!r}")
        cutaway_pct = float(raw_cut)
        if not math.isfinite(cutaway_pct) or not (0.0 <= cutaway_pct <= 100.0):
            raise ValueError(
                f"shots[{idx}].cutaway_plane_pct must be finite in [0, 100], got {cutaway_pct}"
            )

        raw_asset = raw_shot.get("asset_path")
        safe_asset: str | None = None
        if raw_asset is not None and str(raw_asset).strip():
            raw_asset_str = str(raw_asset).strip()
            if base_dir is not None:
                resolve_safe_asset_path(raw_asset_str, base_dir=base_dir)
            elif Path(raw_asset_str).is_absolute() or ".." in Path(raw_asset_str).parts:
                raise ValueError(f"Unsafe shots[{idx}].asset_path: {raw_asset_str!r}")
            safe_asset = raw_asset_str

        anchors = raw_shot.get("anchors", [])
        if not isinstance(anchors, list):
            raise ValueError(f"shots[{idx}].anchors must be a list")

        part_transforms = raw_shot.get("part_transforms", [])
        if not isinstance(part_transforms, list):
            raise ValueError(f"shots[{idx}].part_transforms must be a list")

        camera_track = raw_shot.get("camera_track", {})
        if not isinstance(camera_track, Mapping | list):
            raise ValueError(f"shots[{idx}].camera_track must be an object or list")

        shot_copy = dict(raw_shot)
        shot_copy["id"] = shot_id
        shot_copy["duration_s"] = duration_s
        shot_copy["cutaway_plane_pct"] = cutaway_pct
        shot_copy["asset_path"] = safe_asset
        shot_copy["anchors"] = list(anchors)
        shot_copy["part_transforms"] = list(part_transforms)
        validated_shots.append(shot_copy)

    normalized = dict(manifest)
    normalized["subject_id"] = subject_id
    normalized["fps"] = fps
    normalized["resolution"] = [width, height]
    normalized["shots"] = validated_shots
    return normalized


def _to_vector3(coords: list[float] | tuple[float, float, float]) -> Any:
    if _MathutilsVector is not None:
        return _MathutilsVector((float(coords[0]), float(coords[1]), float(coords[2])))
    return (float(coords[0]), float(coords[1]), float(coords[2]))


def _compute_world_anchor_coord(bpy_mod: Any, anchor: Mapping[str, Any]) -> Any:
    obj_name = str(anchor.get("object_name") or "").strip()
    local_offset = anchor.get("local_offset") or [0.0, 0.0, 0.0]
    offset_vec = _to_vector3(local_offset)
    obj = bpy_mod.data.objects.get(obj_name) if obj_name else None
    if obj is not None and hasattr(obj, "matrix_world"):
        mat = obj.matrix_world
        try:
            return mat @ offset_vec
        except TypeError:
            loc = getattr(obj, "location", (0.0, 0.0, 0.0))
            return _to_vector3(
                (loc[0] + offset_vec[0], loc[1] + offset_vec[1], loc[2] + offset_vec[2])
            )
    if "world_pos" in anchor and isinstance(anchor["world_pos"], list | tuple):
        return _to_vector3(anchor["world_pos"])
    return offset_vec


def project_anchors_to_2d(
    bpy_mod: Any,
    world_to_camera_view_fn: Callable[[Any, Any, Any], Any],
    scene: Any,
    camera_obj: Any,
    anchors: list[Mapping[str, Any]],
    *,
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    """Project 3D scene anchors into normalized & pixel 2D camera space (top-left origin)."""
    projected: list[dict[str, Any]] = []
    for anchor in anchors:
        world_pt = _compute_world_anchor_coord(bpy_mod, anchor)
        ndc = world_to_camera_view_fn(scene, camera_obj, world_pt)
        nx, ny, depth = float(ndc[0]), float(ndc[1]), float(ndc[2])
        in_frame = (0.0 <= nx <= 1.0) and (0.0 <= ny <= 1.0) and (depth > 0.0)
        projected.append(
            {
                "id": str(anchor.get("id") or "anchor"),
                "label": str(anchor.get("label") or ""),
                "nx": round(nx, 6),
                "ny": round(ny, 6),
                "x_px": round(nx * width, 2),
                "y_px": round((1.0 - ny) * height, 2),
                "depth_m": round(depth, 5),
                "in_frame": in_frame,
            }
        )
    return projected


def build_plate_mux_ffmpeg_args(
    frames_pattern: Path,
    output_mp4: Path,
    *,
    fps: int,
    width: int,
    height: int,
) -> list[str]:
    """Build explicit Rec. 709 FFmpeg command muxing rendered PNG frames to plate MP4.

    Enforces ``bt709``, ``yuv420p``, closed 0.5s GOP, ``+faststart``, and strictly
    avoids ``-use_editlist 0``.
    """
    gop_frames = max(1, int(fps) // 2)
    return [
        "ffmpeg",
        "-y",
        "-protocol_whitelist",
        "file,pipe",
        "-framerate",
        str(int(fps)),
        "-i",
        str(frames_pattern),
        "-vf",
        f"scale={int(width)}:{int(height)}:flags=lanczos:"
        "out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-r",
        str(int(fps)),
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "16",
        "-g",
        str(gop_frames),
        "-keyint_min",
        str(gop_frames),
        "-sc_threshold",
        "0",
        "-x264-params",
        "open-gop=0",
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
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]


def _import_shot_asset(bpy_mod: Any, asset_file: Path) -> None:
    suffix = asset_file.suffix.lower()
    if suffix in {".glb", ".gltf"}:
        bpy_mod.ops.import_scene.gltf(filepath=str(asset_file))
    elif suffix == ".obj":
        wm = bpy_mod.ops.wm
        if hasattr(wm, "obj_import"):
            wm.obj_import(filepath=str(asset_file))
        else:
            bpy_mod.ops.import_scene.obj(filepath=str(asset_file))
    else:
        raise ValueError(f"Unsupported 3D asset extension '{suffix}'; expected .glb/.gltf/.obj")


def _apply_keyframes_for_shot(
    bpy_mod: Any,
    shot: Mapping[str, Any],
    *,
    start_frame: int,
    end_frame: int,
) -> None:
    cutter = bpy_mod.data.objects.get("Cutaway_Cutter")
    if cutter is not None:
        cut_pct = float(shot.get("cutaway_plane_pct", 50.0))
        # Map 0..100% cutaway plane slider cleanly onto Y cross-section sweep
        cutter.location.y = -0.25 + (cut_pct / 100.0) * 0.25
        if hasattr(cutter, "keyframe_insert"):
            cutter.keyframe_insert(data_path="location", frame=start_frame)

    for pt in shot.get("part_transforms", []):
        if not isinstance(pt, Mapping):
            continue
        obj_name = str(pt.get("object_name") or "").strip()
        obj = bpy_mod.data.objects.get(obj_name)
        if obj is None:
            continue
        if "location_start" in pt and hasattr(obj, "keyframe_insert"):
            obj.location = tuple(pt["location_start"])
            obj.keyframe_insert(data_path="location", frame=start_frame)
        if "location_end" in pt and hasattr(obj, "keyframe_insert"):
            obj.location = tuple(pt["location_end"])
            obj.keyframe_insert(data_path="location", frame=end_frame)
        if "rotation_end" in pt and hasattr(obj, "keyframe_insert"):
            if "rotation_start" in pt:
                obj.rotation_euler = tuple(pt["rotation_start"])
                obj.keyframe_insert(data_path="rotation_euler", frame=start_frame)
            obj.rotation_euler = tuple(pt["rotation_end"])
            obj.keyframe_insert(data_path="rotation_euler", frame=end_frame)


def render_manifest(
    bpy_mod: Any,
    manifest_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    world_to_camera_view_fn: Callable[[Any, Any, Any], Any] | None = None,
    run_ffmpeg: bool = True,
) -> dict[str, Any]:
    """Execute headless cutaway rendering & 2D HUD anchor export for all manifest shots."""
    m_path = Path(manifest_path).resolve()
    base_dir = m_path.parent
    raw_manifest = json.loads(m_path.read_text(encoding="utf-8"))
    manifest = validate_shot_manifest(raw_manifest, base_dir=base_dir)

    fps = int(manifest["fps"])
    width, height = int(manifest["resolution"][0]), int(manifest["resolution"][1])
    scene = configure_studio_scene(bpy_mod, width=width, height=height, fps=fps)

    out_root = Path(output_dir).resolve() if output_dir else (base_dir / "renders").resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    proj_fn = world_to_camera_view_fn or _default_world_to_camera_view
    imported_assets: set[str] = set()
    shot_results: list[dict[str, Any]] = []

    for shot in manifest["shots"]:
        shot_id = str(shot["id"])
        duration_s = float(shot["duration_s"])
        n_frames = max(1, int(round(duration_s * fps)))
        start_frame = 1
        end_frame = n_frames

        if shot.get("asset_path"):
            resolved_asset = resolve_safe_asset_path(str(shot["asset_path"]), base_dir=base_dir)
            if not resolved_asset.is_file():
                raise FileNotFoundError(
                    f"Manifest shot '{shot_id}' asset_path not found: {resolved_asset}"
                )
            if str(resolved_asset) not in imported_assets:
                _import_shot_asset(bpy_mod, resolved_asset)
                imported_assets.add(str(resolved_asset))

        scene.frame_start = start_frame
        scene.frame_end = end_frame
        _apply_keyframes_for_shot(bpy_mod, shot, start_frame=start_frame, end_frame=end_frame)

        shot_frames_dir = out_root / f"{shot_id}_frames"
        shot_frames_dir.mkdir(parents=True, exist_ok=True)
        anchor_frames: list[dict[str, Any]] = []

        for f_idx in range(start_frame, end_frame + 1):
            scene.frame_set(f_idx)
            frame_png = shot_frames_dir / f"frame_{f_idx:05d}.png"
            scene.render.filepath = str(frame_png)
            bpy_mod.ops.render.render(write_still=True)

            anchors_2d: list[dict[str, Any]] = []
            if proj_fn is not None and scene.camera is not None and shot["anchors"]:
                anchors_2d = project_anchors_to_2d(
                    bpy_mod,
                    proj_fn,
                    scene,
                    scene.camera,
                    shot["anchors"],
                    width=width,
                    height=height,
                )
            anchor_frames.append(
                {
                    "frame": f_idx,
                    "time_s": round((f_idx - 1) / float(fps), 4),
                    "telemetry": {
                        "cutaway_plane_pct": shot["cutaway_plane_pct"],
                        "slowmo_factor": float(shot.get("slowmo_factor", 1.0)),
                        "highlight_part": shot.get("highlight_part"),
                    },
                    "anchors": anchors_2d,
                }
            )

        anchors_json = out_root / f"{shot_id}_anchors.json"
        anchors_json.write_text(
            json.dumps(
                {
                    "subject_id": manifest["subject_id"],
                    "shot_id": shot_id,
                    "fps": fps,
                    "resolution": [width, height],
                    "frames": anchor_frames,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        plate_mp4 = out_root / f"{shot_id}.mp4"
        mux_cmd = build_plate_mux_ffmpeg_args(
            shot_frames_dir / "frame_%05d.png",
            plate_mp4,
            fps=fps,
            width=width,
            height=height,
        )
        if run_ffmpeg:
            ffmpeg_bin = shutil.which("ffmpeg")
            if ffmpeg_bin is None:
                raise RuntimeError("FFmpeg is required to mux rendered PNG sequence into plate MP4")
            exec_cmd = [ffmpeg_bin, *mux_cmd[1:]]
            proc = subprocess.run(  # noqa: S603
                exec_cmd,
                capture_output=True,
                text=True,
                check=False,
                timeout=300,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"FFmpeg plate mux failed for '{shot_id}': {proc.stderr.strip()}"
                )

        shot_results.append(
            {
                "shot_id": shot_id,
                "frame_count": n_frames,
                "anchors_json": str(anchors_json),
                "plate_mp4": str(plate_mp4),
                "mux_cmd": mux_cmd,
            }
        )

    return {
        "subject_id": manifest["subject_id"],
        "fps": fps,
        "resolution": [width, height],
        "shots": shot_results,
    }


def _parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if "--" in args_list:
        args_list = args_list[args_list.index("--") + 1 :]
    parser = argparse.ArgumentParser(description="Render Cutaway Shot Manifest via Blender.")
    parser.add_argument("manifest", type=Path, help="Path to shot_manifest.json")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--skip-ffmpeg", action="store_true")
    return parser.parse_args(args_list)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for headless Blender shot-manifest rendering."""
    if _default_bpy is None:
        raise RuntimeError(
            "Blender Python runtime ('bpy') is required to run render_cutaway_manifest.py"
        )
    ns = _parse_cli_args(argv)
    render_manifest(
        _default_bpy,
        ns.manifest,
        output_dir=ns.output_dir,
        run_ffmpeg=not ns.skip_ffmpeg,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - Blender CLI entry
    raise SystemExit(main())
