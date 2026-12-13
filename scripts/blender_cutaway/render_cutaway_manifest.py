"""Subject-agnostic headless Blender cutaway shot-manifest renderer & Rec. 709 muxer.

CLI usage:
    blender -b cutaway_studio_master.blend --factory-startup \
        --python render_cutaway_manifest.py -- shot_manifest.json
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
import re
import shutil
import subprocess
import sys
import uuid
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
    from bpy_extras.anim_utils import (  # type: ignore[import-not-found]
        action_get_channelbag_for_slot as _default_action_get_channelbag_for_slot,
    )
except ImportError:  # pragma: no cover - outside Blender 4.4+ runtime
    _default_action_get_channelbag_for_slot = None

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

try:
    from persiancraft.providers.render.plate_mux import (  # noqa: E402
        build_plate_mux_ffmpeg_args,
        mux_frames_to_mp4,
        resolve_safe_asset_path,
        validate_shot_manifest,
        write_anchors_envelope,
    )
except ImportError:  # pragma: no cover - standalone Blender Python without app deps
    _plate_mux_file = Path(_REPO_ROOT) / "persiancraft" / "providers" / "render" / "plate_mux.py"
    _spec = importlib.util.spec_from_file_location("_persiancraft_plate_mux", _plate_mux_file)
    if _spec is None or _spec.loader is None:
        raise
    _plate_mux_mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_plate_mux_mod)
    build_plate_mux_ffmpeg_args = _plate_mux_mod.build_plate_mux_ffmpeg_args
    mux_frames_to_mp4 = _plate_mux_mod.mux_frames_to_mp4
    resolve_safe_asset_path = _plate_mux_mod.resolve_safe_asset_path
    validate_shot_manifest = _plate_mux_mod.validate_shot_manifest
    write_anchors_envelope = _plate_mux_mod.write_anchors_envelope
from scripts.blender_cutaway.build_cutaway_studio_master import (  # noqa: E402
    apply_cutaway_boolean,
    configure_studio_scene,
)

__all__ = [
    "build_plate_mux_ffmpeg_args",
    "main",
    "mux_frames_to_mp4",
    "project_anchors_to_2d",
    "render_manifest",
    "resolve_safe_asset_path",
    "validate_shot_manifest",
    "write_anchors_envelope",
]

_RIG_OBJECT_NAMES = frozenset(
    {
        "Rig_Camera",
        "Camera_Target",
        "Studio_Key_Light",
        "Studio_Rim_Light",
        "Studio_LineArt",
        "Studio_Floor",
        "Studio_BackWall",
        "Cutaway_Cutter",
    }
)


def _to_vector3(coords: list[float] | tuple[float, float, float]) -> Any:
    if _MathutilsVector is not None:
        return _MathutilsVector((float(coords[0]), float(coords[1]), float(coords[2])))
    return (float(coords[0]), float(coords[1]), float(coords[2]))


def _strip_blender_dup_suffix(name: str) -> str:
    return re.sub(r"\.\d{3}$", "", name)


def _is_mesh_object(obj: Any) -> bool:
    obj_type = getattr(obj, "type", None)
    if obj_type is not None:
        return str(obj_type).upper() == "MESH"
    data = getattr(obj, "data", None)
    if data is None:
        return False
    return any(hasattr(data, attr) for attr in ("polygons", "faces", "verts", "vertices"))


def _resolve_scoped_objects(
    bpy_mod: Any,
    obj_name: str,
    *,
    active_asset_objects: list[Any] | None = None,
    inactive_object_ids: set[int] | None = None,
) -> list[Any]:
    """Resolve ``obj_name`` scoped to active asset objects (with Blender ``.NNN`` fallback)."""
    target = str(obj_name or "").strip()
    if not target:
        return []
    blocked = inactive_object_ids or set()
    active = active_asset_objects or []

    exact_active = [
        o for o in active if id(o) not in blocked and str(getattr(o, "name", "")) == target
    ]
    if exact_active:
        return exact_active

    stripped_active = [
        o
        for o in active
        if id(o) not in blocked
        and _strip_blender_dup_suffix(str(getattr(o, "name", ""))) == target
    ]
    if stripped_active:
        return stripped_active

    subject_col = bpy_mod.data.collections.get("Subject_Assembly")
    col_objs = _iter_collection_objects(subject_col)
    if col_objs:
        exact_col = [
            o for o in col_objs if id(o) not in blocked and str(getattr(o, "name", "")) == target
        ]
        if exact_col:
            return exact_col

    direct = bpy_mod.data.objects.get(target)
    if direct is not None and id(direct) not in blocked:
        return [direct]

    if col_objs:
        stripped_col = [
            o
            for o in col_objs
            if id(o) not in blocked
            and _strip_blender_dup_suffix(str(getattr(o, "name", ""))) == target
        ]
        if stripped_col:
            return stripped_col

    return []


def _resolve_scoped_object(
    bpy_mod: Any,
    obj_name: str,
    *,
    active_asset_objects: list[Any] | None = None,
    inactive_object_ids: set[int] | None = None,
) -> Any | None:
    matches = _resolve_scoped_objects(
        bpy_mod,
        obj_name,
        active_asset_objects=active_asset_objects,
        inactive_object_ids=inactive_object_ids,
    )
    return matches[0] if matches else None


def _compute_world_anchor_coord(
    bpy_mod: Any,
    anchor: Mapping[str, Any],
    *,
    active_asset_objects: list[Any] | None = None,
    inactive_object_ids: set[int] | None = None,
) -> Any:
    obj_name = str(anchor.get("object_name") or "").strip()
    local_offset = anchor.get("local_offset") or [0.0, 0.0, 0.0]
    offset_vec = _to_vector3(local_offset)
    obj = (
        _resolve_scoped_object(
            bpy_mod,
            obj_name,
            active_asset_objects=active_asset_objects,
            inactive_object_ids=inactive_object_ids,
        )
        if obj_name
        else None
    )
    if obj is not None:
        ctx = getattr(bpy_mod, "context", None)
        get_depsgraph = getattr(ctx, "evaluated_depsgraph_get", None)
        eval_get = getattr(obj, "evaluated_get", None)
        eval_obj = (
            eval_get(get_depsgraph())
            if callable(get_depsgraph) and callable(eval_get)
            else obj
        )
        if hasattr(eval_obj, "matrix_world"):
            mat = eval_obj.matrix_world
            try:
                return mat @ offset_vec
            except TypeError:
                loc = getattr(eval_obj, "location", (0.0, 0.0, 0.0))
                loc_xyz = _read_vec3(loc)
                return _to_vector3(
                    (
                        loc_xyz[0] + offset_vec[0],
                        loc_xyz[1] + offset_vec[1],
                        loc_xyz[2] + offset_vec[2],
                    )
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
    active_asset_objects: list[Any] | None = None,
    inactive_object_ids: set[int] | None = None,
) -> list[dict[str, Any]]:
    """Project 3D scene anchors into normalized & pixel 2D camera space (top-left origin)."""
    projected: list[dict[str, Any]] = []
    for anchor in anchors:
        world_pt = _compute_world_anchor_coord(
            bpy_mod,
            anchor,
            active_asset_objects=active_asset_objects,
            inactive_object_ids=inactive_object_ids,
        )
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


def _import_shot_asset(bpy_mod: Any, asset_file: Path) -> None:
    suffix = asset_file.suffix.lower()
    if suffix == ".blend":
        with bpy_mod.data.libraries.load(str(asset_file), link=False) as (data_from, data_to):
            data_to.objects = [
                name for name in data_from.objects if name not in _RIG_OBJECT_NAMES
            ]
    elif suffix in {".glb", ".gltf"}:
        bpy_mod.ops.import_scene.gltf(filepath=str(asset_file))
    elif suffix == ".obj":
        wm = bpy_mod.ops.wm
        if hasattr(wm, "obj_import"):
            wm.obj_import(filepath=str(asset_file))
        else:
            bpy_mod.ops.import_scene.obj(filepath=str(asset_file))
    else:
        raise ValueError(
            f"Unsupported 3D asset extension '{suffix}'; expected .blend/.glb/.gltf/.obj"
        )


def _iter_data_objects(bpy_mod: Any) -> list[Any]:
    objs = bpy_mod.data.objects
    if isinstance(objs, Mapping):
        return list(objs.values())
    return list(objs)


def _iter_collection_objects(col: Any) -> list[Any]:
    if col is None or not hasattr(col, "objects"):
        return []
    objs = col.objects
    if isinstance(objs, Mapping):
        return list(objs.values())
    return list(objs)


def _read_vec3(val: Any) -> tuple[float, float, float]:
    if hasattr(val, "x") and hasattr(val, "y") and hasattr(val, "z"):
        return (float(val.x), float(val.y), float(val.z))
    return (float(val[0]), float(val[1]), float(val[2]))


def _write_vec3(obj: Any, attr: str, coords: tuple[float, float, float]) -> None:
    cur = getattr(obj, attr, None)
    if cur is not None and hasattr(cur, "x") and hasattr(cur, "y") and hasattr(cur, "z"):
        cur.x = float(coords[0])
        cur.y = float(coords[1])
        cur.z = float(coords[2])
    else:
        setattr(obj, attr, (float(coords[0]), float(coords[1]), float(coords[2])))


def _resolve_channelbag_getter() -> Callable[[Any, Any], Any] | None:
    if _default_action_get_channelbag_for_slot is not None:
        return _default_action_get_channelbag_for_slot
    anim_utils = sys.modules.get("bpy_extras.anim_utils")
    if anim_utils is None:
        bpy_extras = sys.modules.get("bpy_extras")
        anim_utils = getattr(bpy_extras, "anim_utils", None) if bpy_extras is not None else None
    getter = getattr(anim_utils, "action_get_channelbag_for_slot", None)
    return getter if callable(getter) else None


def _iter_fcurves(action: Any, action_slot: Any = None) -> list[Any]:
    """Read F-curves for ``action_slot`` (>=4.4 slotted actions) or legacy ``action.fcurves``."""
    if action is None:
        return []
    if action_slot is not None:
        cb_getter = _resolve_channelbag_getter()
        if cb_getter is not None:
            bag = cb_getter(action, action_slot)
            if bag is None:
                return []
            return list(getattr(bag, "fcurves", []) or [])
        # Without bpy_extras.anim_utils, match ONLY bags explicitly bound to action_slot.
        slot_handle = getattr(action_slot, "handle", None)
        layers = getattr(action, "layers", None)
        if layers:
            matched_curves: list[Any] = []
            for layer in layers:
                for strip in getattr(layer, "strips", []) or []:
                    for bag in getattr(strip, "channelbags", []) or []:
                        bag_slot = getattr(bag, "slot", None)
                        bag_handle = getattr(bag, "slot_handle", None)
                        if (bag_slot is not None and bag_slot == action_slot) or (
                            slot_handle is not None and bag_handle == slot_handle
                        ):
                            matched_curves.extend(getattr(bag, "fcurves", []) or [])
            return matched_curves
    # In Blender 4.4/4.5+, slotted Actions expose BOTH layers/slots and a legacy .fcurves proxy
    # for slot 0. Never fall through to legacy .fcurves on slotted/layered actions!
    if hasattr(action, "layers") or hasattr(action, "slots"):
        return []
    # Legacy Blender <4.4 fallback.
    direct = getattr(action, "fcurves", None)
    if direct is not None:
        return list(direct)
    return []


def _set_keyframe_interpolation(
    obj: Any, *, data_path: str, frame: int, interpolation: str
) -> None:
    anim_data = getattr(obj, "animation_data", None)
    if anim_data is None:
        return
    action = getattr(anim_data, "action", None)
    action_slot = getattr(anim_data, "action_slot", None)
    for fcurve in _iter_fcurves(action, action_slot):
        if getattr(fcurve, "data_path", None) != data_path:
            continue
        for kp in getattr(fcurve, "keyframe_points", []) or []:
            co = getattr(kp, "co", None)
            if co is not None and abs(float(co[0]) - float(frame)) < 0.5:
                kp.interpolation = str(interpolation)


def _resolve_geonodes_socket_id(mod: Any, socket_name: str) -> str:
    node_group = getattr(mod, "node_group", None)
    interface = getattr(node_group, "interface", None)
    items_tree = getattr(interface, "items_tree", None)
    if items_tree is not None:
        for item in items_tree:
            if getattr(item, "name", None) == socket_name:
                ident = getattr(item, "identifier", None)
                if ident:
                    return str(ident)
    return socket_name


def _get_geonodes_input_rna(mod: Any, ident: str) -> Any | None:
    """Resolve Blender 5.2+ ``mod.properties.inputs.<ident>`` RNA socket when available."""
    props = getattr(mod, "properties", None)
    inputs_rna = getattr(props, "inputs", None) if props is not None else None
    if inputs_rna is None:
        return None
    sock_rna = getattr(inputs_rna, ident, None)
    if sock_rna is not None and hasattr(sock_rna, "value"):
        return sock_rna
    return None


def _get_geonodes_input(mod: Any, ident: str) -> Any:
    """Read Geometry Nodes modifier input across Blender 4.3-5.1 (IDProp) and 5.2+ (RNA)."""
    sock_rna = _get_geonodes_input_rna(mod, ident)
    if sock_rna is not None:
        return sock_rna.value
    try:
        return mod[ident]
    except (KeyError, TypeError):
        return None


def _set_geonodes_input(
    mod: Any,
    ident: str,
    value: Any,
    *,
    strict: bool = True,
) -> bool:
    """Write Geometry Nodes modifier input across Blender 4.3-5.1 (IDProp) and 5.2+ (RNA)."""
    sock_rna = _get_geonodes_input_rna(mod, ident)
    if sock_rna is not None:
        try:
            sock_rna.value = value
            return True
        except (AttributeError, KeyError, TypeError, ValueError):
            if strict:
                raise
            return False
    try:
        mod[ident] = value
        return True
    except (KeyError, TypeError, ValueError):
        if strict:
            raise
        return False


def _geonodes_input_data_path(mod: Any, ident: str) -> str:
    """Return animation keyframe data_path for a Geometry Nodes input (4.3-5.1 & 5.2+)."""
    sock_rna = _get_geonodes_input_rna(mod, ident)
    if sock_rna is not None:
        path_from_id = getattr(sock_rna, "path_from_id", None)
        if callable(path_from_id):
            with contextlib.suppress(TypeError, ValueError, RuntimeError):
                resolved = path_from_id("value")
                if resolved:
                    return str(resolved)
        return f'modifiers["{mod.name}"].properties.inputs.{ident}.value'
    return f'modifiers["{mod.name}"]["{ident}"]'


def _get_modifier(obj: Any, modifier_name: str) -> Any | None:
    mods = getattr(obj, "modifiers", None)
    if mods is None:
        return None
    if hasattr(mods, "get"):
        found = mods.get(modifier_name)
        if found is not None:
            return found
    for mod in mods:
        if getattr(mod, "name", None) == modifier_name:
            return mod
    return None


def _reset_and_capture_baselines(
    bpy_mod: Any,
    shot: Mapping[str, Any],
    baselines: dict[str, tuple[Any, ...]],
    cam_state: dict[str, Any],
    *,
    active_asset_objects: list[Any] | None = None,
    inactive_object_ids: set[int] | None = None,
) -> None:
    scene = bpy_mod.context.scene
    cam = getattr(scene, "camera", None)
    if cam is not None and "lens" not in cam_state:
        cam_data = getattr(cam, "data", None)
        if cam_data is not None and hasattr(cam_data, "lens"):
            cam_state["lens"] = float(cam_data.lens)

    touch_objs: list[Any] = []
    cutter = bpy_mod.data.objects.get("Cutaway_Cutter")
    if cutter is not None:
        touch_objs.append(cutter)
    if cam is not None:
        touch_objs.append(cam)
    cam_target = bpy_mod.data.objects.get("Camera_Target")
    if cam_target is not None:
        touch_objs.append(cam_target)

    subject_col = bpy_mod.data.collections.get("Subject_Assembly")
    touch_objs.extend(_iter_collection_objects(subject_col))

    for obj_name in list(shot.get("visible_objects", [])) + list(shot.get("hidden_objects", [])):
        touch_objs.extend(
            _resolve_scoped_objects(
                bpy_mod,
                str(obj_name),
                active_asset_objects=active_asset_objects,
                inactive_object_ids=inactive_object_ids,
            )
        )

    for pt in shot.get("part_transforms", []):
        if isinstance(pt, Mapping):
            obj_name = str(pt.get("object_name") or "").strip()
            obj = (
                _resolve_scoped_object(
                    bpy_mod,
                    obj_name,
                    active_asset_objects=active_asset_objects,
                    inactive_object_ids=inactive_object_ids,
                )
                if obj_name
                else None
            )
            if obj is not None:
                touch_objs.append(obj)

    geonodes_baselines: dict[tuple[str, str, str], Any] = cam_state.setdefault(
        "geonodes_baselines", {}
    )
    for gp in shot.get("geonodes_params", []):
        if not isinstance(gp, Mapping):
            continue
        obj_name = str(gp.get("object_name") or "").strip()
        mod_name = str(gp.get("modifier_name") or "").strip()
        sock_name = str(gp.get("socket_name") or "").strip()
        obj = (
            _resolve_scoped_object(
                bpy_mod,
                obj_name,
                active_asset_objects=active_asset_objects,
                inactive_object_ids=inactive_object_ids,
            )
            if obj_name
            else None
        )
        if obj is not None:
            touch_objs.append(obj)
            resolved_name = str(getattr(obj, "name", obj_name))
            mod = _get_modifier(obj, mod_name) if mod_name else None
            if mod is not None and sock_name:
                ident = _resolve_geonodes_socket_id(mod, sock_name)
                key = (resolved_name, mod_name, ident)
                if key not in geonodes_baselines:
                    with_val = _get_geonodes_input(mod, ident)
                    if with_val is not None:
                        geonodes_baselines[key] = with_val

    for obj in touch_objs:
        name = str(getattr(obj, "name", id(obj)))
        if name not in baselines:
            baselines[name] = (
                _read_vec3(getattr(obj, "location", (0.0, 0.0, 0.0))),
                _read_vec3(getattr(obj, "rotation_euler", (0.0, 0.0, 0.0))),
                _read_vec3(getattr(obj, "scale", (1.0, 1.0, 1.0))),
                bool(getattr(obj, "hide_render", False)),
                bool(getattr(obj, "hide_viewport", False)),
            )

    # Restore every previously touched object and clear stale F-curves before keying new shot.
    for obj_name, base_vals in baselines.items():
        obj = bpy_mod.data.objects.get(obj_name)
        if obj is None and cam is not None and str(getattr(cam, "name", "")) == obj_name:
            obj = cam
        if obj is None:
            continue
        if hasattr(obj, "animation_data_clear"):
            obj.animation_data_clear()
        _write_vec3(obj, "location", base_vals[0])
        _write_vec3(obj, "rotation_euler", base_vals[1])
        if len(base_vals) >= 3 and hasattr(obj, "scale"):
            _write_vec3(obj, "scale", base_vals[2])
        if len(base_vals) >= 5:
            obj.hide_render = bool(base_vals[3])
            obj.hide_viewport = bool(base_vals[4])

    for (obj_name, mod_name, ident), base_val in geonodes_baselines.items():
        obj = bpy_mod.data.objects.get(obj_name)
        mod = _get_modifier(obj, mod_name) if obj is not None else None
        if mod is not None:
            _set_geonodes_input(mod, ident, base_val, strict=False)

    if cam is not None and "lens" in cam_state:
        if hasattr(cam, "animation_data_clear"):
            cam.animation_data_clear()
        cam_data = getattr(cam, "data", None)
        if cam_data is not None:
            if hasattr(cam_data, "animation_data_clear"):
                cam_data.animation_data_clear()
            if hasattr(cam_data, "lens"):
                cam_data.lens = float(cam_state["lens"])


def _cutter_y_to_cutaway_pct(y_coord: float) -> float:
    return round(((float(y_coord) + 0.25) / 0.25) * 100.0, 4)


def _interpolated_cutaway_pct(
    shot: Mapping[str, Any],
    frame_idx: int,
    start_frame: int,
    end_frame: int,
) -> float:
    start_pct = float(shot.get("cutaway_plane_pct", 50.0))
    raw_end = shot.get("cutaway_plane_pct_end")
    if raw_end is None or end_frame <= start_frame:
        return start_pct
    t = max(0.0, min(1.0, (frame_idx - start_frame) / float(end_frame - start_frame)))
    return round(start_pct + (float(raw_end) - start_pct) * t, 4)


def _evaluated_cutaway_pct(
    bpy_mod: Any,
    shot: Mapping[str, Any],
    frame_idx: int,
    start_frame: int,
    end_frame: int,
) -> float:
    """Export depsgraph-evaluated cutaway slider percentage from Cutaway_Cutter world Y."""
    cutter = bpy_mod.data.objects.get("Cutaway_Cutter")
    if cutter is not None:
        ctx = getattr(bpy_mod, "context", None)
        get_depsgraph = getattr(ctx, "evaluated_depsgraph_get", None)
        eval_get = getattr(cutter, "evaluated_get", None)
        if callable(get_depsgraph) and callable(eval_get):
            depsgraph = get_depsgraph()
            cutter_eval = eval_get(depsgraph)
            mw = getattr(cutter_eval, "matrix_world", None)
            trans = getattr(mw, "translation", None)
            if trans is not None:
                return _cutter_y_to_cutaway_pct(_read_vec3(trans)[1])
            eval_loc = getattr(cutter_eval, "location", None)
            if eval_loc is not None:
                return _cutter_y_to_cutaway_pct(_read_vec3(eval_loc)[1])
        mw = getattr(cutter, "matrix_world", None)
        trans = getattr(mw, "translation", None)
        if trans is not None:
            return _cutter_y_to_cutaway_pct(_read_vec3(trans)[1])
        if shot.get("cutaway_plane_pct_end") is None:
            loc = getattr(cutter, "location", None)
            if loc is not None:
                return _cutter_y_to_cutaway_pct(_read_vec3(loc)[1])
    return _interpolated_cutaway_pct(shot, frame_idx, start_frame, end_frame)


def _apply_keyframes_for_shot(
    bpy_mod: Any,
    shot: Mapping[str, Any],
    *,
    start_frame: int,
    end_frame: int,
    baselines: dict[str, tuple[Any, ...]] | None = None,
    cam_state: dict[str, Any] | None = None,
    inactive_object_ids: set[int] | None = None,
    active_asset_objects: list[Any] | None = None,
) -> None:
    if baselines is not None and cam_state is not None:
        _reset_and_capture_baselines(
            bpy_mod,
            shot,
            baselines,
            cam_state,
            active_asset_objects=active_asset_objects,
            inactive_object_ids=inactive_object_ids,
        )

    blocked_ids = inactive_object_ids or set()
    active_objs = active_asset_objects or []
    visible_objects = [str(x) for x in shot.get("visible_objects", [])]
    hidden_objects = [str(x) for x in shot.get("hidden_objects", [])]
    if visible_objects:
        vis_set = set(visible_objects)
        subject_col = bpy_mod.data.collections.get("Subject_Assembly")
        existing_col = {
            getattr(o, "name", id(o)) for o in _iter_collection_objects(subject_col)
        }
        for obj in _iter_collection_objects(subject_col):
            obj.hide_render = True
            obj.hide_viewport = True
        for obj_name in vis_set:
            matched = _resolve_scoped_objects(
                bpy_mod,
                obj_name,
                active_asset_objects=active_objs,
                inactive_object_ids=blocked_ids,
            )
            for obj in matched:
                obj.hide_render = False
                obj.hide_viewport = False
                obj_key = str(getattr(obj, "name", ""))
                if (
                    subject_col is not None
                    and hasattr(subject_col, "objects")
                    and obj_key not in _RIG_OBJECT_NAMES
                    and obj_key not in existing_col
                ):
                    subject_col.objects.link(obj)
                    existing_col.add(obj_key)
    for obj_name in hidden_objects:
        for obj in _resolve_scoped_objects(
            bpy_mod,
            obj_name,
            active_asset_objects=active_objs,
            inactive_object_ids=blocked_ids,
        ):
            obj.hide_render = True
            obj.hide_viewport = True

    cutter = bpy_mod.data.objects.get("Cutaway_Cutter")
    if cutter is not None:
        cut_pct = float(shot.get("cutaway_plane_pct", 50.0))
        # Map 0..100% cutaway plane slider cleanly onto Y cross-section sweep
        cutter.location.y = -0.25 + (cut_pct / 100.0) * 0.25
        if hasattr(cutter, "keyframe_insert"):
            cutter.keyframe_insert(data_path="location", frame=start_frame)
        if shot.get("cutaway_plane_pct_end") is not None:
            cut_pct_end = float(shot["cutaway_plane_pct_end"])
            cutter.location.y = -0.25 + (cut_pct_end / 100.0) * 0.25
            if hasattr(cutter, "keyframe_insert"):
                cutter.keyframe_insert(data_path="location", frame=end_frame)

    cam = getattr(bpy_mod.context.scene, "camera", None)
    cam_track = shot.get("camera_track")
    if cam is not None and isinstance(cam_track, Mapping):
        cam_data = getattr(cam, "data", None)
        if (
            cam_track.get("fov_mm") is not None
            and cam_data is not None
            and hasattr(cam_data, "lens")
        ):
            cam_data.lens = float(cam_track["fov_mm"])
            if cam_track.get("fov_mm_end") is not None:
                if hasattr(cam_data, "keyframe_insert"):
                    cam_data.keyframe_insert(data_path="lens", frame=start_frame)
                cam_data.lens = float(cam_track["fov_mm_end"])
                if hasattr(cam_data, "keyframe_insert"):
                    cam_data.keyframe_insert(data_path="lens", frame=end_frame)

        has_loc_track = "location_start" in cam_track or "location_end" in cam_track
        if "location_start" in cam_track:
            _write_vec3(cam, "location", tuple(cam_track["location_start"]))
            if hasattr(cam, "keyframe_insert"):
                cam.keyframe_insert(data_path="location", frame=start_frame)
        if "location_end" in cam_track:
            _write_vec3(cam, "location", tuple(cam_track["location_end"]))
            if hasattr(cam, "keyframe_insert"):
                cam.keyframe_insert(data_path="location", frame=end_frame)

        cam_target = bpy_mod.data.objects.get("Camera_Target")
        if cam_target is not None:
            if "target_start" in cam_track:
                _write_vec3(cam_target, "location", tuple(cam_track["target_start"]))
                if hasattr(cam_target, "keyframe_insert"):
                    cam_target.keyframe_insert(data_path="location", frame=start_frame)
            if "target_end" in cam_track:
                _write_vec3(cam_target, "location", tuple(cam_track["target_end"]))
                if hasattr(cam_target, "keyframe_insert"):
                    cam_target.keyframe_insert(data_path="location", frame=end_frame)

        if not has_loc_track:
            dx_pct = float(cam_track.get("dx_pct", 0.0) or 0.0)
            dy_pct = float(cam_track.get("dy_pct", 0.0) or 0.0)
            if dx_pct != 0.0 or dy_pct != 0.0:
                base_loc = _read_vec3(getattr(cam, "location", (0.0, 0.0, 0.0)))
                _write_vec3(cam, "location", base_loc)
                if hasattr(cam, "keyframe_insert"):
                    cam.keyframe_insert(data_path="location", frame=start_frame)
                _write_vec3(
                    cam,
                    "location",
                    (
                        base_loc[0] + (dx_pct / 100.0) * 0.1,
                        base_loc[1],
                        base_loc[2] + (dy_pct / 100.0) * 0.1,
                    ),
                )
                if hasattr(cam, "keyframe_insert"):
                    cam.keyframe_insert(data_path="location", frame=end_frame)

    for pt in shot.get("part_transforms", []):
        if not isinstance(pt, Mapping):
            continue
        obj_name = str(pt.get("object_name") or "").strip()
        obj = (
            _resolve_scoped_object(
                bpy_mod,
                obj_name,
                active_asset_objects=active_objs,
                inactive_object_ids=blocked_ids,
            )
            if obj_name
            else None
        )
        if obj is None:
            continue
        if "location_start" in pt:
            _write_vec3(obj, "location", tuple(pt["location_start"]))
            if hasattr(obj, "keyframe_insert"):
                obj.keyframe_insert(data_path="location", frame=start_frame)
        if "location_end" in pt:
            _write_vec3(obj, "location", tuple(pt["location_end"]))
            if hasattr(obj, "keyframe_insert"):
                obj.keyframe_insert(data_path="location", frame=end_frame)
        if "rotation_start" in pt:
            _write_vec3(obj, "rotation_euler", tuple(pt["rotation_start"]))
            if hasattr(obj, "keyframe_insert"):
                obj.keyframe_insert(data_path="rotation_euler", frame=start_frame)
        if "rotation_end" in pt:
            _write_vec3(obj, "rotation_euler", tuple(pt["rotation_end"]))
            if hasattr(obj, "keyframe_insert"):
                obj.keyframe_insert(data_path="rotation_euler", frame=end_frame)
        if "scale_start" in pt:
            _write_vec3(obj, "scale", tuple(pt["scale_start"]))
            if hasattr(obj, "keyframe_insert"):
                obj.keyframe_insert(data_path="scale", frame=start_frame)
        if "scale_end" in pt:
            _write_vec3(obj, "scale", tuple(pt["scale_end"]))
            if hasattr(obj, "keyframe_insert"):
                obj.keyframe_insert(data_path="scale", frame=end_frame)

        for kf in pt.get("keyframes", []):
            if not isinstance(kf, Mapping):
                continue
            t_val = max(0.0, min(1.0, float(kf.get("t", 0.0))))
            kf_frame = start_frame + round(t_val * (end_frame - start_frame))
            interp = kf.get("interpolation")
            for key_name, attr_name in (
                ("location", "location"),
                ("rotation", "rotation_euler"),
                ("scale", "scale"),
            ):
                if key_name in kf:
                    _write_vec3(obj, attr_name, tuple(kf[key_name]))
                    if hasattr(obj, "keyframe_insert"):
                        obj.keyframe_insert(data_path=attr_name, frame=kf_frame)
                        if interp:
                            _set_keyframe_interpolation(
                                obj,
                                data_path=attr_name,
                                frame=kf_frame,
                                interpolation=str(interp),
                            )

    for gp in shot.get("geonodes_params", []):
        if not isinstance(gp, Mapping):
            continue
        obj_name = str(gp.get("object_name") or "").strip()
        mod_name = str(gp.get("modifier_name") or "").strip()
        sock_name = str(gp.get("socket_name") or "").strip()
        obj = (
            _resolve_scoped_object(
                bpy_mod,
                obj_name,
                active_asset_objects=active_objs,
                inactive_object_ids=blocked_ids,
            )
            if obj_name
            else None
        )
        mod = _get_modifier(obj, mod_name) if obj is not None and mod_name else None
        if obj is None or mod is None or not sock_name:
            continue
        ident = _resolve_geonodes_socket_id(mod, sock_name)
        data_path = _geonodes_input_data_path(mod, ident)
        if (
            "value_start" in gp
            and _set_geonodes_input(mod, ident, gp["value_start"])
            and hasattr(obj, "keyframe_insert")
        ):
            obj.keyframe_insert(data_path=data_path, frame=start_frame)
        if (
            "value_end" in gp
            and _set_geonodes_input(mod, ident, gp["value_end"])
            and hasattr(obj, "keyframe_insert")
        ):
            obj.keyframe_insert(data_path=data_path, frame=end_frame)
        for kf in gp.get("keyframes", []):
            if not isinstance(kf, Mapping) or "value" not in kf:
                continue
            t_val = max(0.0, min(1.0, float(kf.get("t", 0.0))))
            kf_frame = start_frame + round(t_val * (end_frame - start_frame))
            if _set_geonodes_input(mod, ident, kf["value"]) and hasattr(obj, "keyframe_insert"):
                obj.keyframe_insert(data_path=data_path, frame=kf_frame)


def render_manifest(
    bpy_mod: Any,
    manifest_path: str | Path,
    *,
    output_dir: str | Path | None = None,
    world_to_camera_view_fn: Callable[[Any, Any, Any], Any] | None = None,
    run_ffmpeg: bool = True,
    only_shots: set[str] | None = None,
    frame_step: int = 1,
    render_scale: float = 1.0,
    eevee_samples: int | None = None,
    midpoint_only: bool = False,
    cleanup_frames: bool = False,
    run_plate_qa: bool = False,
) -> dict[str, Any]:
    """Execute headless cutaway rendering & 2D HUD anchor export for all manifest shots."""
    if isinstance(frame_step, bool) or int(frame_step) < 1:
        raise ValueError(f"frame_step must be >= 1, got {frame_step!r}")
    step_n = int(frame_step)
    scale_f = float(render_scale)
    if not math.isfinite(scale_f) or scale_f <= 0.0:
        raise ValueError(f"render_scale must be > 0, got {render_scale!r}")

    if run_plate_qa and (not run_ffmpeg or midpoint_only):
        raise ValueError(
            "run_plate_qa=True requires FFmpeg MP4 muxing (cannot combine with "
            "run_ffmpeg=False or midpoint_only=True)"
        )

    m_path = Path(manifest_path).resolve()
    base_dir = m_path.parent
    raw_manifest = json.loads(m_path.read_text(encoding="utf-8"))
    manifest = validate_shot_manifest(raw_manifest, base_dir=base_dir)

    if only_shots is not None:
        valid_ids = {str(s["id"]) for s in manifest["shots"]}
        unknown_ids = sorted(only_shots - valid_ids)
        if unknown_ids:
            raise ValueError(
                f"Unknown shot id(s) in only_shots: {unknown_ids}; "
                f"valid ids: {sorted(valid_ids)}"
            )

    fps = int(manifest["fps"])
    width, height = int(manifest["resolution"][0]), int(manifest["resolution"][1])
    scene = configure_studio_scene(
        bpy_mod,
        width=width,
        height=height,
        fps=fps,
        eevee_samples=int(eevee_samples) if eevee_samples is not None else None,
        use_shadows=None,
        use_raytracing=None,
    )
    res_pct = max(1, int(round(100.0 * scale_f)))
    scene.render.resolution_percentage = res_pct

    out_root = Path(output_dir).resolve() if output_dir else (base_dir / "renders").resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    proj_fn = world_to_camera_view_fn or _default_world_to_camera_view
    imported_asset_objects: dict[str, list[tuple[Any, bool, bool]]] = {}
    baselines: dict[str, tuple[Any, ...]] = {}
    cam_state: dict[str, Any] = {}
    shot_results: list[dict[str, Any]] = []

    for shot in manifest["shots"]:
        shot_id = str(shot["id"])
        if only_shots is not None and shot_id not in only_shots:
            continue
        duration_s = float(shot["duration_s"])
        n_frames = max(1, int(round(duration_s * fps)))
        start_frame = 1
        end_frame = n_frames

        active_asset_key: str | None = None
        shot_asset = shot.get("asset_path") or manifest.get("asset_path")
        if shot_asset:
            resolved_asset = resolve_safe_asset_path(str(shot_asset), base_dir=base_dir)
            if not resolved_asset.is_file():
                raise FileNotFoundError(
                    f"Manifest shot '{shot_id}' asset_path not found: {resolved_asset}"
                )
            active_asset_key = str(resolved_asset)
            if active_asset_key not in imported_asset_objects:
                before_names = {getattr(o, "name", id(o)) for o in _iter_data_objects(bpy_mod)}
                _import_shot_asset(bpy_mod, resolved_asset)
                new_objs = [
                    o
                    for o in _iter_data_objects(bpy_mod)
                    if getattr(o, "name", id(o)) not in before_names
                ]
                subject_col = bpy_mod.data.collections.get("Subject_Assembly")
                if subject_col is not None and hasattr(subject_col, "objects"):
                    existing_col = {
                        getattr(o, "name", id(o))
                        for o in _iter_collection_objects(subject_col)
                    }
                    for obj in new_objs:
                        if getattr(obj, "hide_render", False):
                            continue
                        if getattr(obj, "name", id(obj)) not in existing_col:
                            subject_col.objects.link(obj)
                if resolved_asset.suffix.lower() in {".glb", ".gltf", ".obj"}:
                    cutter_obj = bpy_mod.data.objects.get("Cutaway_Cutter")
                    mats_store = getattr(bpy_mod.data, "materials", None)
                    hatch_mat = (
                        mats_store.get("Mat_Cutaway_Hatch")
                        if mats_store is not None and hasattr(mats_store, "get")
                        else None
                    )
                    if cutter_obj is not None:
                        for obj in new_objs:
                            obj_name_str = str(getattr(obj, "name", ""))
                            if (
                                obj_name_str in _RIG_OBJECT_NAMES
                                or getattr(obj, "hide_render", False)
                                or not _is_mesh_object(obj)
                            ):
                                continue
                            has_cutaway = any(
                                getattr(m, "type", None) == "BOOLEAN"
                                and getattr(m, "object", None) == cutter_obj
                                for m in getattr(obj, "modifiers", ())
                            )
                            if not has_cutaway:
                                apply_cutaway_boolean(
                                    bpy_mod,
                                    obj,
                                    cutter_obj,
                                    hatch_material=hatch_mat,
                                )
                imported_asset_objects[active_asset_key] = [
                    (
                        obj,
                        bool(getattr(obj, "hide_render", False)),
                        bool(getattr(obj, "hide_viewport", False)),
                    )
                    for obj in new_objs
                ]

        inactive_obj_ids: set[int] = set()
        active_asset_objs: list[Any] = []
        for asset_key, obj_records in imported_asset_objects.items():
            if asset_key == active_asset_key:
                active_asset_objs.extend(obj for obj, _hr, _hv in obj_records)
            else:
                inactive_obj_ids.update(id(obj) for obj, _hr, _hv in obj_records)

        _reset_and_capture_baselines(
            bpy_mod,
            shot,
            baselines,
            cam_state,
            active_asset_objects=active_asset_objs,
            inactive_object_ids=inactive_obj_ids,
        )

        # Toggle per-shot visibility so cached multi-asset imports never render simultaneously,
        # while preserving initial hidden helpers (e.g. cutaway cutters).
        for asset_key, obj_records in imported_asset_objects.items():
            visible = asset_key == active_asset_key
            for obj, init_hide_render, init_hide_viewport in obj_records:
                if visible:
                    obj.hide_render = init_hide_render
                    obj.hide_viewport = init_hide_viewport
                else:
                    obj.hide_render = True
                    obj.hide_viewport = True

        scene.frame_start = start_frame
        scene.frame_end = end_frame
        _apply_keyframes_for_shot(
            bpy_mod,
            shot,
            start_frame=start_frame,
            end_frame=end_frame,
            inactive_object_ids=inactive_obj_ids,
            active_asset_objects=active_asset_objs,
        )

        shot_frames_dir = out_root / f"{shot_id}_frames"
        anchor_frames: list[dict[str, Any]] = []

        if midpoint_only:
            mid_frame = (start_frame + end_frame) // 2
            scene.frame_set(mid_frame)
            mid_png = out_root / f"{shot_id}_mid.png"
            scene.render.filepath = str(mid_png)
            bpy_mod.ops.render.render(write_still=True)

            mid_w = max(1, (width * res_pct) // 100)
            mid_h = max(1, (height * res_pct) // 100)
            anchors_2d: list[dict[str, Any]] = []
            if proj_fn is not None and scene.camera is not None and shot["anchors"]:
                anchors_2d = project_anchors_to_2d(
                    bpy_mod,
                    proj_fn,
                    scene,
                    scene.camera,
                    shot["anchors"],
                    width=mid_w,
                    height=mid_h,
                    active_asset_objects=active_asset_objs,
                    inactive_object_ids=inactive_obj_ids,
                )
            anchor_frames.append(
                {
                    "frame": mid_frame,
                    "time_s": round((mid_frame - 1) / float(fps), 4),
                    "telemetry": {
                        "cutaway_plane_pct": _evaluated_cutaway_pct(
                            bpy_mod, shot, mid_frame, start_frame, end_frame
                        ),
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
                        "resolution": [mid_w, mid_h],
                        "frames": anchor_frames,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            shot_results.append(
                {
                    "shot_id": shot_id,
                    "frame_count": 1,
                    "midpoint_png": str(mid_png),
                    "anchors_json": str(anchors_json),
                }
            )
            continue

        shot_frames_dir.mkdir(parents=True, exist_ok=True)
        for stale_png in shot_frames_dir.glob("frame_*.png"):
            stale_png.unlink()

        rendered_count = 0
        for seq_idx, f_idx in enumerate(range(start_frame, end_frame + 1, step_n), start=1):
            scene.frame_set(f_idx)
            frame_png = shot_frames_dir / f"frame_{seq_idx:05d}.png"
            scene.render.filepath = str(frame_png)
            bpy_mod.ops.render.render(write_still=True)
            rendered_count += 1

            anchors_2d = []
            if proj_fn is not None and scene.camera is not None and shot["anchors"]:
                anchors_2d = project_anchors_to_2d(
                    bpy_mod,
                    proj_fn,
                    scene,
                    scene.camera,
                    shot["anchors"],
                    width=width,
                    height=height,
                    active_asset_objects=active_asset_objs,
                    inactive_object_ids=inactive_obj_ids,
                )
            anchor_frames.append(
                {
                    "frame": f_idx,
                    "time_s": round((f_idx - 1) / float(fps), 4),
                    "telemetry": {
                        "cutaway_plane_pct": _evaluated_cutaway_pct(
                            bpy_mod, shot, f_idx, start_frame, end_frame
                        ),
                        "slowmo_factor": float(shot.get("slowmo_factor", 1.0)),
                        "highlight_part": shot.get("highlight_part"),
                    },
                    "anchors": anchors_2d,
                }
            )

        anchors_json = out_root / f"{shot_id}_anchors.json"
        anchors_payload = json.dumps(
            {
                "subject_id": manifest["subject_id"],
                "shot_id": shot_id,
                "fps": fps,
                "resolution": [width, height],
                "frames": anchor_frames,
            },
            ensure_ascii=False,
            indent=2,
        )

        plate_mp4 = out_root / f"{shot_id}.mp4"
        mux_cmd = build_plate_mux_ffmpeg_args(
            shot_frames_dir / "frame_%05d.png",
            plate_mp4,
            fps=fps,
            width=width,
            height=height,
            n_frames=n_frames,
            input_fps=(float(fps) / float(step_n)) if step_n > 1 else None,
        )
        qa_passed: bool | None = None
        if run_ffmpeg:
            ffmpeg_bin = shutil.which("ffmpeg")
            if ffmpeg_bin is None:
                raise RuntimeError("FFmpeg is required to mux rendered PNG sequence into plate MP4")
            staging_dir = out_root / f".{shot_id}.staging.{uuid.uuid4().hex}"
            staged_mp4 = staging_dir / f"{shot_id}.mp4"
            staged_anchors = staging_dir / f"{shot_id}_anchors.json"
            staged_mux_cmd = [*mux_cmd[:-1], str(staged_mp4)]
            try:
                staging_dir.mkdir(parents=True, exist_ok=True)
                exec_cmd = [ffmpeg_bin, *staged_mux_cmd[1:]]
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
                if run_plate_qa:
                    from persiancraft.pipeline.media_qa import MediaExpectations, run_media_qa

                    qa_receipt = run_media_qa(
                        staged_mp4,
                        MediaExpectations(
                            width=width,
                            height=height,
                            fps=float(fps),
                            duration_s=duration_s,
                            require_audio=False,
                            target_lufs=None,
                        ),
                    )
                    qa_passed = qa_receipt.get("verdict") == "PASS"
                    probe_info = qa_receipt.get("probe")
                    has_unexpected_audio = (
                        isinstance(probe_info, Mapping) and probe_info.get("acodec") is not None
                    )
                    if not qa_passed or has_unexpected_audio:
                        raise RuntimeError(
                            f"Plate QA failed for '{shot_id}': "
                            f"verdict={qa_receipt.get('verdict')} "
                            f"failed={qa_receipt.get('failed_ids')} "
                            f"unexpected_audio={has_unexpected_audio}"
                        )
                staged_anchors.write_text(anchors_payload, encoding="utf-8")
                staged_mp4.replace(plate_mp4)
                staged_anchors.replace(anchors_json)
            finally:
                shutil.rmtree(staging_dir, ignore_errors=True)
            if cleanup_frames:
                shutil.rmtree(shot_frames_dir, ignore_errors=True)
        else:
            anchors_json.write_text(anchors_payload, encoding="utf-8")

        shot_entry: dict[str, Any] = {
            "shot_id": shot_id,
            "frame_count": n_frames,
            "rendered_frames": rendered_count,
            "anchors_json": str(anchors_json),
            "mux_cmd": mux_cmd,
        }
        if run_ffmpeg:
            shot_entry["plate_mp4"] = str(plate_mp4)
        if qa_passed is not None:
            shot_entry["qa_passed"] = qa_passed
        shot_results.append(shot_entry)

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
    parser.add_argument("--only", type=str, default=None)
    parser.add_argument("--frame-step", type=int, default=1)
    parser.add_argument("--render-scale", type=float, default=1.0)
    parser.add_argument("--eevee-samples", type=int, default=None)
    parser.add_argument("--midpoint-only", action="store_true")
    parser.add_argument("--cleanup-frames", action="store_true")
    parser.add_argument("--qa", action="store_true")
    return parser.parse_args(args_list)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for headless Blender shot-manifest rendering."""
    if _default_bpy is None:
        raise RuntimeError(
            "Blender Python runtime ('bpy') is required to run render_cutaway_manifest.py"
        )
    ns = _parse_cli_args(argv)
    only_shots = (
        {s.strip() for s in ns.only.split(",") if s.strip()} if ns.only is not None else None
    )
    render_manifest(
        _default_bpy,
        ns.manifest,
        output_dir=ns.output_dir,
        run_ffmpeg=not ns.skip_ffmpeg,
        only_shots=only_shots,
        frame_step=ns.frame_step,
        render_scale=ns.render_scale,
        eevee_samples=ns.eevee_samples,
        midpoint_only=ns.midpoint_only,
        cleanup_frames=ns.cleanup_frames,
        run_plate_qa=ns.qa,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - Blender CLI entry
    raise SystemExit(main())
