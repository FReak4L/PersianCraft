"""Subject-agnostic Blender 4.3-5.3 Cutaway Studio Master Rig Builder.

CLI usage:
    blender -b --factory-startup --python build_cutaway_studio_master.py -- \
        --output cutaway_studio_master.blend
"""

from __future__ import annotations

import argparse
import contextlib
import math
import re
import sys
from pathlib import Path
from typing import Any

try:
    import bpy as _default_bpy  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - outside Blender runtime
    _default_bpy = None

try:
    import bmesh as _default_bmesh  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - outside Blender runtime
    _default_bmesh = None

__all__ = [
    "apply_cutaway_boolean",
    "build_cel_particle_fx_geonodes",
    "build_cel_toon_material",
    "build_cutaway_hatch_material",
    "build_parametric_coil_spring_geonodes",
    "build_screen_space_lineart_thickness_geonodes",
    "build_studio_backdrop",
    "build_studio_master",
    "configure_studio_scene",
    "create_lineart_grease_pencil",
    "get_blender_version",
    "get_grease_pencil_collection",
    "hex_to_linear_rgba",
    "is_mesh_watertight",
    "main",
    "resolve_boolean_solver",
    "resolve_eevee_engine",
    "srgb_to_linear",
]


def srgb_to_linear(r: float, g: float, b: float) -> tuple[float, float, float]:
    """Convert sRGB channels in [0, 1] to scene-linear RGB (IEC 61966-2-1)."""

    def _conv(c: float) -> float:
        clamped = max(0.0, min(1.0, float(c)))
        if clamped <= 0.04045:
            return clamped / 12.92
        return ((clamped + 0.055) / 1.055) ** 2.4

    return (_conv(r), _conv(g), _conv(b))


def hex_to_linear_rgba(hex_color: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    """Parse ``#RRGGBB`` hex color into scene-linear RGBA tuple."""
    cleaned = str(hex_color).strip().lstrip("#")
    if not re.fullmatch(r"[0-9A-Fa-f]{6}", cleaned):
        raise ValueError(f"Expected 6-digit hex color, got {hex_color!r}")
    r = int(cleaned[0:2], 16) / 255.0
    g = int(cleaned[2:4], 16) / 255.0
    b = int(cleaned[4:6], 16) / 255.0
    lr, lg, lb = srgb_to_linear(r, g, b)
    return (lr, lg, lb, float(alpha))


def get_blender_version(bpy_mod: Any) -> tuple[int, int, int]:
    """Return a normalized 3-tuple (major, minor, patch) from ``bpy.app.version``."""
    raw = tuple(getattr(getattr(bpy_mod, "app", None), "version", (4, 3, 0)))
    padded = list(raw[:3]) + [0] * max(0, 3 - len(raw))
    return (int(padded[0]), int(padded[1]), int(padded[2]))


def resolve_eevee_engine(version: tuple[int, ...]) -> str:
    """Return EEVEE engine identifier compatible with Blender 4.3-5.3."""
    ver = tuple(int(v) for v in (list(version[:3]) + [0, 0, 0])[:3])
    return "BLENDER_EEVEE" if ver >= (5, 0, 0) else "BLENDER_EEVEE_NEXT"


def resolve_boolean_solver(version: tuple[int, ...], *, is_watertight: bool = True) -> str:
    """Return Boolean modifier solver: MANIFOLD on >= 4.5 for watertight meshes else EXACT."""
    ver = tuple(int(v) for v in (list(version[:3]) + [0, 0, 0])[:3])
    return "MANIFOLD" if (ver >= (4, 5, 0) and is_watertight) else "EXACT"


def _are_directed_half_edges_watertight(face_loops: list[list[int]]) -> bool:
    """Return True iff directed half-edges form a closed, consistently wound 2-manifold."""
    half_edges: set[tuple[int, int]] = set()
    next_around: dict[int, dict[int, int]] = {}
    for verts in face_loops:
        n = len(verts)
        if n < 3:
            return False
        v_ids = [int(v) for v in verts]
        if len(set(v_ids)) != n:
            return False
        for idx in range(n):
            prev_v = v_ids[(idx - 1) % n]
            a = v_ids[idx]
            b = v_ids[(idx + 1) % n]
            he = (a, b)
            if he in half_edges:
                return False
            half_edges.add(he)
            vert_map = next_around.setdefault(a, {})
            if prev_v in vert_map:
                return False
            vert_map[prev_v] = b
    if not half_edges or not all((b, a) in half_edges for (a, b) in half_edges):
        return False
    for trans in next_around.values():
        start = next(iter(trans))
        cur = start
        visited = 0
        limit = len(trans)
        while visited < limit:
            nxt = trans.get(cur)
            if nxt is None:
                return False
            cur = nxt
            visited += 1
            if cur == start:
                break
        if cur != start or visited != limit:
            return False
    return True


def _bmesh_vertices_single_face_fan(bm: Any) -> bool:
    """Return True iff every bmesh vertex with incident faces forms one connected face fan."""
    bm_faces = getattr(bm, "faces", None)
    if bm_faces is not None and hasattr(bm_faces, "index_update"):
        with contextlib.suppress(TypeError, AttributeError):
            bm_faces.index_update()

    bm_verts = getattr(bm, "verts", None)
    if bm_verts is not None:
        checked_any_link_info = False
        for vert in bm_verts:
            if getattr(vert, "is_manifold", True) is False:
                return False
            link_faces = getattr(vert, "link_faces", None)
            link_edges = getattr(vert, "link_edges", None)
            if link_faces is None or link_edges is None:
                continue
            checked_any_link_info = True
            retained_faces = list(link_faces)
            if not retained_faces:
                continue
            raw_indices = [getattr(f, "index", None) for f in retained_faces]
            use_indices = all(
                isinstance(idx, int) and not isinstance(idx, bool) and idx >= 0
                for idx in raw_indices
            ) and len({int(idx) for idx in raw_indices}) == len(retained_faces)
            if use_indices:
                key_fn: Any = lambda f: int(f.index)  # noqa: E731
            else:
                all_hashable = True
                for f in retained_faces:
                    try:
                        hash(f)
                    except TypeError:
                        all_hashable = False
                        break
                key_fn = (lambda f: f) if all_hashable else id

            face_keys = {key_fn(f) for f in retained_faces}
            if not face_keys:
                continue
            adj: dict[Any, set[Any]] = {fkey: set() for fkey in face_keys}
            for edge in link_edges:
                edge_faces = list(getattr(edge, "link_faces", ()))
                e_fkeys = [key_fn(f) for f in edge_faces if key_fn(f) in face_keys]
                if len(e_fkeys) == 2:
                    f0, f1 = e_fkeys
                    adj[f0].add(f1)
                    adj[f1].add(f0)
            start_fkey = next(iter(face_keys))
            seen: set[Any] = {start_fkey}
            stack = [start_fkey]
            while stack:
                cur = stack.pop()
                for nbr in adj[cur]:
                    if nbr not in seen:
                        seen.add(nbr)
                        stack.append(nbr)
            if len(seen) != len(face_keys):
                return False
        if checked_any_link_info:
            return True

    if bm_faces:
        first_face = bm_faces[0]
        if hasattr(first_face, "verts"):
            loops = [
                [int(getattr(v, "index", id(v))) for v in getattr(face, "verts", ())]
                for face in bm_faces
            ]
            return _are_directed_half_edges_watertight(loops)
    return True


def _inspect_mesh_watertight(mesh: Any, *, bmesh_mod: Any = None) -> bool | None:
    """Return True if mesh is a consistently wound closed 2-manifold, False if not, None unknown."""
    if mesh is None:
        return None
    bm_mod = bmesh_mod if bmesh_mod is not None else _default_bmesh
    if bm_mod is not None:
        bm = bm_mod.new()
        try:
            bm.from_mesh(mesh)
            if len(bm.edges) == 0 or len(bm.faces) == 0:
                return False
            edges_ok = all(
                len(edge.link_faces) == 2 and getattr(edge, "is_contiguous", True)
                for edge in bm.edges
            )
            if not edges_ok:
                return False
            return _bmesh_vertices_single_face_fan(bm)
        except (TypeError, AttributeError):
            pass
        finally:
            bm.free()

    polygons = getattr(mesh, "polygons", None)
    if polygons:
        return _are_directed_half_edges_watertight(
            [list(getattr(poly, "vertices", ())) for poly in polygons]
        )

    faces = getattr(mesh, "faces", None)
    if faces:
        return _are_directed_half_edges_watertight([list(face) for face in faces])

    edges = getattr(mesh, "edges", None)
    if edges and hasattr(edges[0], "link_faces"):
        return all(
            len(edge.link_faces) == 2 and getattr(edge, "is_contiguous", True)
            for edge in edges
        )

    return None


def is_mesh_watertight(mesh: Any, *, bmesh_mod: Any = None) -> bool:
    """Return True iff ``mesh`` exposes closed manifold topology (all edges shared by 2 faces)."""
    return _inspect_mesh_watertight(mesh, bmesh_mod=bmesh_mod) is True


def get_grease_pencil_collection(data: Any) -> Any:
    """Resolve GPv3 data-block collection across Blender 4.3-5.3 APIs."""
    gp_v3 = getattr(data, "grease_pencils_v3", None)
    if gp_v3 is not None:
        return gp_v3
    gp_legacy = getattr(data, "grease_pencils", None)
    if gp_legacy is not None:
        return gp_legacy
    raise AttributeError("Blender data object exposes neither grease_pencils_v3 nor grease_pencils")


def _new_or_get(collection: Any, name: str) -> Any:
    existing = collection.get(name) if hasattr(collection, "get") else None
    if existing is not None:
        return existing
    return collection.new(name)


def configure_studio_scene(
    bpy_mod: Any,
    *,
    width: int = 1080,
    height: int = 1920,
    fps: int = 60,
    eevee_samples: int | None = 16,
    use_shadows: bool | None = True,
    use_raytracing: bool | None = False,
) -> Any:
    """Configure EEVEE engine, Standard view transform (avoiding AgX washout), and render size."""
    scene = bpy_mod.context.scene
    version = get_blender_version(bpy_mod)

    scene.render.engine = resolve_eevee_engine(version)
    scene.render.resolution_x = int(width)
    scene.render.resolution_y = int(height)
    scene.render.resolution_percentage = 100
    scene.render.fps = int(fps)
    scene.render.fps_base = 1.0
    if hasattr(scene.render, "image_settings"):
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGBA"

    # Explicit Standard view transform so cel shaders keep crisp studio colors (never AgX washout).
    view_settings = scene.view_settings
    view_settings.view_transform = "Standard"
    view_settings.look = "None"
    view_settings.exposure = 0.0

    eevee = getattr(scene, "eevee", None)
    if eevee is not None:
        if eevee_samples is not None and hasattr(eevee, "taa_render_samples"):
            eevee.taa_render_samples = int(eevee_samples)
        if use_raytracing is not None and hasattr(eevee, "use_raytracing"):
            eevee.use_raytracing = bool(use_raytracing)
        if use_shadows is not None and hasattr(eevee, "use_shadows"):
            eevee.use_shadows = bool(use_shadows)
        if hasattr(eevee, "use_taa_reprojection"):
            eevee.use_taa_reprojection = False

    world = getattr(scene, "world", None)
    node_tree = getattr(world, "node_tree", None) if world is not None else None
    if node_tree is not None:
        nodes = getattr(node_tree, "nodes", None)
        bg = nodes.get("Background") if nodes is not None and hasattr(nodes, "get") else None
        if bg is not None and hasattr(bg, "inputs"):
            _set_socket_default(bg, "Color", hex_to_linear_rgba("#EFE7D8"))
            # Low ambient preserves dynamic 3-band cel shading (backdrop uses Emission).
            _set_socket_default(bg, "Strength", 0.22)

    return scene


def _set_constant_ramp_stops(
    color_ramp: Any,
    stops: list[tuple[float, tuple[float, float, float, float]]],
) -> None:
    if color_ramp is None:
        return
    color_ramp.interpolation = "CONSTANT"
    elements = getattr(color_ramp, "elements", [])
    if hasattr(elements, "new"):
        while len(elements) < len(stops):
            elements.new(0.5)
    if len(elements) >= len(stops):
        # Update handles in reverse order when positions increase to avoid Blender sort collisions.
        for idx in range(len(stops) - 1, -1, -1):
            pos, rgba = stops[idx]
            elements[idx].position = float(pos)
            elements[idx].color = rgba
    elif len(elements) >= 2:
        elements[0].position = float(stops[0][0])
        elements[0].color = stops[0][1]
        elements[1].position = float(stops[-1][0])
        elements[1].color = stops[-1][1]


def _set_socket_default(node: Any, socket_name: str, value: Any) -> None:
    inputs = getattr(node, "inputs", None)
    if inputs is None:
        return
    try:
        sock = inputs[socket_name]
    except (KeyError, TypeError, IndexError):
        return
    if hasattr(sock, "default_value"):
        sock.default_value = value


def _enable_material_nodes(bpy_mod: Any, mat: Any) -> Any:
    if (get_blender_version(bpy_mod) < (5, 0, 0) or getattr(mat, "node_tree", None) is None) and (
        hasattr(mat, "use_nodes")
    ):
        mat.use_nodes = True
    return mat.node_tree


def build_cel_toon_material(
    bpy_mod: Any,
    name: str,
    *,
    shadow_rgb: tuple[float, float, float],
    mid_rgb: tuple[float, float, float],
    highlight_rgb: tuple[float, float, float],
    stops: tuple[float, float, float] = (0.0, 0.34, 0.76),
    emission_strength: float = 1.0,
) -> Any:
    """Create 3-stop stepped cel/toon material (Diffuse -> ShaderToRGB -> ColorRamp -> Emission)."""
    mat = _new_or_get(bpy_mod.data.materials, name)
    node_tree = _enable_material_nodes(bpy_mod, mat)
    nodes = node_tree.nodes
    links = node_tree.links
    if hasattr(nodes, "clear"):
        nodes.clear()

    diffuse = nodes.new("ShaderNodeBsdfDiffuse")
    shader_to_rgb = nodes.new("ShaderNodeShaderToRGB")
    ramp = nodes.new("ShaderNodeValToRGB")
    color_ramp = getattr(ramp, "color_ramp", None)
    if color_ramp is not None:
        color_ramp.interpolation = "CONSTANT"
        elements = getattr(color_ramp, "elements", [])
        if hasattr(elements, "new"):
            while len(elements) < 3:
                elements.new(float(stops[1]))
        # Re-index AFTER elements.new() because Blender RNA shifts indices on insertion!
        if len(elements) >= 3:
            elements[2].position = float(stops[2])
            elements[2].color = (*highlight_rgb, 1.0)
            elements[1].position = float(stops[1])
            elements[1].color = (*mid_rgb, 1.0)
            elements[0].position = float(stops[0])
            elements[0].color = (*shadow_rgb, 1.0)
        elif len(elements) >= 2:
            elements[1].position = float(stops[2])
            elements[1].color = (*highlight_rgb, 1.0)
            elements[0].position = float(stops[0])
            elements[0].color = (*shadow_rgb, 1.0)

    emission = nodes.new("ShaderNodeEmission")
    effective_strength = float(emission_strength) if float(emission_strength) > 0.0 else 1.0
    _set_socket_default(emission, "Strength", effective_strength)
    output = nodes.new("ShaderNodeOutputMaterial")

    links.new(diffuse.outputs["BSDF"], shader_to_rgb.inputs["Shader"])
    links.new(shader_to_rgb.outputs["Color"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], emission.inputs["Color"])
    links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return mat


def build_cutaway_hatch_material(bpy_mod: Any, name: str = "Mat_Cutaway_Hatch") -> Any:
    """Create object-locked 45-degree procedural cross-section hatch shader."""
    mat = _new_or_get(bpy_mod.data.materials, name)
    node_tree = _enable_material_nodes(bpy_mod, mat)
    nodes = node_tree.nodes
    links = node_tree.links
    if hasattr(nodes, "clear"):
        nodes.clear()

    tex_coord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    _set_socket_default(mapping, "Rotation", (0.0, 0.0, math.radians(45.0)))
    _set_socket_default(mapping, "Scale", (24.0, 24.0, 24.0))

    wave = nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "DIAGONAL"
    _set_socket_default(wave, "Scale", 8.0)

    ramp = nodes.new("ShaderNodeValToRGB")
    color_ramp = getattr(ramp, "color_ramp", None)
    _set_constant_ramp_stops(
        color_ramp,
        [
            (0.0, hex_to_linear_rgba("#141210")),
            (0.34, hex_to_linear_rgba("#E6DAC6")),
        ],
    )

    emission = nodes.new("ShaderNodeEmission")
    _set_socket_default(emission, "Strength", 1.0)
    output = nodes.new("ShaderNodeOutputMaterial")

    # Object coordinates keep hatching locked to the geometry during camera pans
    links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], wave.inputs["Vector"])
    links.new(wave.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], emission.inputs["Color"])
    links.new(emission.outputs["Emission"], output.inputs["Surface"])
    return mat


def apply_cutaway_boolean(
    bpy_mod: Any,
    target_obj: Any,
    cutter_obj: Any,
    *,
    hatch_material: Any | None = None,
    name: str = "CutawayBoolean",
    is_watertight: bool | None = None,
) -> Any:
    """Attach DIFFERENCE Boolean cutaway modifier with TRANSFER material and solver guard."""
    version = get_blender_version(bpy_mod)
    if hatch_material is not None and hasattr(cutter_obj, "data"):
        mats = getattr(cutter_obj.data, "materials", None)
        if mats is not None and hasattr(mats, "append") and len(mats) == 0:
            mats.append(hatch_material)

    if is_watertight is None:
        detected = _inspect_mesh_watertight(getattr(target_obj, "data", None))
        watertight = True if detected is None else detected
    else:
        watertight = bool(is_watertight)

    mod = target_obj.modifiers.new(name=name, type="BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.object = cutter_obj
    mod.material_mode = "TRANSFER"
    mod.solver = resolve_boolean_solver(version, is_watertight=watertight)
    if hasattr(mod, "use_self"):
        mod.use_self = True
    return mod


def _screen_space_tree_matches_scale(tree: Any, expected_scale: float) -> bool:
    """Return True iff ``tree`` is a ScreenSpace LineArt group matching ``expected_scale``."""
    nodes = getattr(tree, "nodes", None)
    if not nodes:
        return False
    has_set_radius = False
    matched_scale = False
    for node in nodes:
        bl_id = getattr(node, "bl_idname", None)
        if bl_id == "GeometryNodeSetCurveRadius":
            has_set_radius = True
        elif bl_id == "ShaderNodeMath" and getattr(node, "operation", None) == "MULTIPLY":
            inputs = getattr(node, "inputs", None)
            if inputs is not None and len(inputs) > 1:
                raw_val = getattr(inputs[1], "default_value", None)
                if isinstance(raw_val, (int, float)) and math.isclose(
                    float(raw_val), expected_scale, rel_tol=1e-6, abs_tol=1e-9
                ):
                    matched_scale = True
    return has_set_radius and matched_scale


def build_screen_space_lineart_thickness_geonodes(
    bpy_mod: Any,
    name: str = "Geo_ScreenSpaceLineArtThickness",
    *,
    thickness_scale: float = 0.003111,
) -> Any:
    """Build zero-dependency screen-space GPv3 stroke thickness Geometry Nodes tree."""
    clamped_scale = max(1e-5, float(thickness_scale))
    node_groups = bpy_mod.data.node_groups
    existing = node_groups.get(name) if hasattr(node_groups, "get") else None
    if existing is not None:
        if _screen_space_tree_matches_scale(existing, clamped_scale):
            return existing
        existing_nodes = getattr(existing, "nodes", None)
        if existing_nodes is not None and len(existing_nodes) > 0:
            base_scaled_name = f"{name}_{clamped_scale:.6g}"
            candidate_name = base_scaled_name
            suffix_idx = 2
            while True:
                cand = node_groups.get(candidate_name) if hasattr(node_groups, "get") else None
                if cand is None:
                    tree = node_groups.new(candidate_name, "GeometryNodeTree")
                    break
                if _screen_space_tree_matches_scale(cand, clamped_scale):
                    return cand
                cand_nodes = getattr(cand, "nodes", None)
                if cand_nodes is None or len(cand_nodes) == 0:
                    tree = cand
                    break
                candidate_name = f"{base_scaled_name}_{suffix_idx}"
                suffix_idx += 1
        else:
            tree = existing
        if hasattr(tree, "nodes") and hasattr(tree.nodes, "clear"):
            tree.nodes.clear()
        if hasattr(tree, "links") and hasattr(tree.links, "clear"):
            tree.links.clear()
        interface = getattr(tree, "interface", None)
        if interface is not None and hasattr(interface, "clear"):
            interface.clear()
    else:
        tree = node_groups.new(name, "GeometryNodeTree")
        interface = getattr(tree, "interface", None)
    if interface is not None and hasattr(interface, "new_socket"):
        interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    nodes = tree.nodes
    links = tree.links
    if hasattr(nodes, "clear"):
        nodes.clear()

    group_in = nodes.new("NodeGroupInput")
    active_cam = nodes.new("GeometryNodeInputActiveCamera")
    obj_info = nodes.new("GeometryNodeObjectInfo")
    if hasattr(obj_info, "transform_space"):
        obj_info.transform_space = "RELATIVE"
    else:
        with contextlib.suppress(AttributeError):
            obj_info.transform_space = "RELATIVE"
    pos_node = nodes.new("GeometryNodeInputPosition")
    vec_dist = nodes.new("ShaderNodeVectorMath")
    vec_dist.operation = "DISTANCE"
    mult_node = nodes.new("ShaderNodeMath")
    mult_node.operation = "MULTIPLY"
    mult_node.inputs[1].default_value = clamped_scale
    set_radius = nodes.new("GeometryNodeSetCurveRadius")
    group_out = nodes.new("NodeGroupOutput")

    links.new(active_cam.outputs["Active Camera"], obj_info.inputs["Object"])
    links.new(obj_info.outputs["Location"], vec_dist.inputs[0])
    links.new(pos_node.outputs["Position"], vec_dist.inputs[1])
    links.new(vec_dist.outputs["Value"], mult_node.inputs[0])
    links.new(group_in.outputs["Geometry"], set_radius.inputs["Curve"])
    links.new(mult_node.outputs["Value"], set_radius.inputs["Radius"])
    links.new(set_radius.outputs["Curve"], group_out.inputs["Geometry"])
    return tree


def create_lineart_grease_pencil(
    bpy_mod: Any,
    target_collection: Any,
    camera_obj: Any,
    *,
    name: str = "Studio_LineArt",
    stroke_radius: float = 0.0028,
    stroke_thickness: int = 4,
    screen_space_scale: float | None = None,
) -> Any:
    """Create GPv3 Line Art object with screen-space thickness modifier (Blender 4.3-5.3)."""
    version = get_blender_version(bpy_mod)
    gp_store = get_grease_pencil_collection(bpy_mod.data)
    gp_data = gp_store.new(name)

    ink_mat = _new_or_get(bpy_mod.data.materials, "Mat_LineArt_Ink")
    if hasattr(bpy_mod.data.materials, "create_gpencil_data"):
        bpy_mod.data.materials.create_gpencil_data(ink_mat)
    gp_mat = getattr(ink_mat, "grease_pencil", None)
    if gp_mat is not None:
        gp_mat.show_stroke = True
        gp_mat.color = (0.012, 0.010, 0.008, 1.0)
    gp_mats = getattr(gp_data, "materials", None)
    if gp_mats is not None and hasattr(gp_mats, "append") and ink_mat.name not in gp_mats:
        gp_mats.append(ink_mat)

    layers = getattr(gp_data, "layers", None)
    if layers is not None and len(layers) == 0:
        layer = layers.new("Lines")
        frames = getattr(layer, "frames", None)
        if frames is not None and len(frames) == 0:
            frames.new(1)

    gp_obj = bpy_mod.data.objects.new(name, gp_data)
    bpy_mod.context.scene.collection.objects.link(gp_obj)

    mod = gp_obj.modifiers.new(name="LineArt", type="LINEART")
    if target_collection is not None:
        mod.source_type = "COLLECTION"
        mod.source_collection = target_collection
    else:
        mod.source_type = "SCENE"

    mod.use_contour = True
    mod.use_crease = True
    mod.use_material = True
    mod.use_intersection = True
    mod.use_custom_camera = True
    mod.source_camera = camera_obj
    mod.target_layer = "Lines"
    mod.target_material = ink_mat

    if version >= (4, 5, 0):
        mod.radius = float(stroke_radius)
    else:
        mod.thickness = int(stroke_thickness)
    if hasattr(mod, "crease_threshold"):
        mod.crease_threshold = math.radians(38.0)

    node_groups = getattr(bpy_mod.data, "node_groups", None)
    if node_groups is not None:
        # LineArt halves `radius` internally to `point.radius`, while SetCurveRadius sets it 1:1.
        calibrated_scale = (
            float(screen_space_scale)
            if screen_space_scale is not None
            else round(max(1e-5, (float(stroke_radius) * 0.5) / 0.45), 6)
        )
        ss_tree = build_screen_space_lineart_thickness_geonodes(
            bpy_mod,
            name="Geo_ScreenSpaceLineArtThickness",
            thickness_scale=calibrated_scale,
        )
        ss_mod = gp_obj.modifiers.new(name="ScreenSpace_Thickness", type="NODES")
        ss_mod.node_group = ss_tree

    return gp_obj


def build_parametric_coil_spring_geonodes(
    bpy_mod: Any,
    name: str = "Geo_CoilSpring",
) -> Any:
    """Build non-distorting procedural coil spring Geometry Nodes tree."""
    tree = bpy_mod.data.node_groups.new(name, "GeometryNodeTree")
    interface = getattr(tree, "interface", None)
    has_material_socket = False
    if interface is not None and hasattr(interface, "new_socket"):
        interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        for sock_name, default_val in (
            ("Turns", 6.5),
            ("StartRadius", 0.012),
            ("Height", 0.08),
            ("WireRadius", 0.0018),
        ):
            sock = interface.new_socket(
                name=sock_name, in_out="INPUT", socket_type="NodeSocketFloat"
            )
            if hasattr(sock, "default_value"):
                sock.default_value = default_val
        try:
            interface.new_socket(
                name="Material", in_out="INPUT", socket_type="NodeSocketMaterial"
            )
            has_material_socket = True
        except Exception:
            has_material_socket = False

    nodes = tree.nodes
    links = tree.links
    group_in = nodes.new("NodeGroupInput")
    spiral = nodes.new("GeometryNodeCurveSpiral")
    profile = nodes.new("GeometryNodeCurvePrimitiveCircle")
    curve_to_mesh = nodes.new("GeometryNodeCurveToMesh")
    shade_smooth = nodes.new("GeometryNodeSetShadeSmooth")
    group_out = nodes.new("NodeGroupOutput")

    _set_socket_default(profile, "Resolution", 12)
    _set_socket_default(spiral, "Resolution", 24)

    links.new(group_in.outputs["Turns"], spiral.inputs["Rotations"])
    links.new(group_in.outputs["StartRadius"], spiral.inputs["Start Radius"])
    links.new(group_in.outputs["StartRadius"], spiral.inputs["End Radius"])
    links.new(group_in.outputs["Height"], spiral.inputs["Height"])
    links.new(group_in.outputs["WireRadius"], profile.inputs["Radius"])
    links.new(spiral.outputs["Curve"], curve_to_mesh.inputs["Curve"])
    links.new(profile.outputs["Curve"], curve_to_mesh.inputs["Profile Curve"])
    links.new(curve_to_mesh.outputs["Mesh"], shade_smooth.inputs["Geometry"])
    if has_material_socket:
        set_mat = nodes.new("GeometryNodeSetMaterial")
        links.new(shade_smooth.outputs["Geometry"], set_mat.inputs["Geometry"])
        links.new(group_in.outputs["Material"], set_mat.inputs["Material"])
        links.new(set_mat.outputs["Geometry"], group_out.inputs["Geometry"])
    else:
        links.new(shade_smooth.outputs["Geometry"], group_out.inputs["Geometry"])
    return tree


def build_cel_particle_fx_geonodes(
    bpy_mod: Any,
    name: str = "Geo_CelParticleFX",
) -> Any:
    """Build stylized cel-shaded particle/gas FX node tree (PointsToVolume -> VolumeToMesh)."""
    tree = bpy_mod.data.node_groups.new(name, "GeometryNodeTree")
    interface = getattr(tree, "interface", None)
    if interface is not None and hasattr(interface, "new_socket"):
        interface.new_socket(name="Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")

    nodes = tree.nodes
    links = tree.links
    group_in = nodes.new("NodeGroupInput")
    pts_to_vol = nodes.new("GeometryNodePointsToVolume")
    vol_to_mesh = nodes.new("GeometryNodeVolumeToMesh")
    shade_smooth = nodes.new("GeometryNodeSetShadeSmooth")
    group_out = nodes.new("NodeGroupOutput")

    links.new(group_in.outputs["Geometry"], pts_to_vol.inputs["Points"])
    links.new(pts_to_vol.outputs["Volume"], vol_to_mesh.inputs["Volume"])
    links.new(vol_to_mesh.outputs["Mesh"], shade_smooth.inputs["Geometry"])
    links.new(shade_smooth.outputs["Geometry"], group_out.inputs["Geometry"])
    return tree


def _ensure_collection(bpy_mod: Any, scene: Any, name: str) -> Any:
    col = _new_or_get(bpy_mod.data.collections, name)
    children = getattr(scene.collection, "children", None)
    if children is not None:
        existing_names = {getattr(c, "name", "") for c in children}
        if col.name not in existing_names:
            children.link(col)
    return col


def build_studio_backdrop(bpy_mod: Any, scene: Any) -> dict[str, Any]:
    """Create studio floor & pegboard back wall in separate ``Studio_Environment`` collection."""
    env_col = _ensure_collection(bpy_mod, scene, "Studio_Environment")

    # Floor plane: 2.4x2.4 m at z = -0.105 with warm cream drafting tile grid
    floor_mat = _new_or_get(bpy_mod.data.materials, "Mat_Studio_Floor")
    floor_tree = _enable_material_nodes(bpy_mod, floor_mat)
    f_nodes = floor_tree.nodes
    f_links = floor_tree.links
    if hasattr(f_nodes, "clear"):
        f_nodes.clear()
    f_tc = f_nodes.new("ShaderNodeTexCoord")
    f_brick = f_nodes.new("ShaderNodeTexBrick")
    if hasattr(f_brick, "inputs"):
        for sock_name, val in (
            ("Color1", hex_to_linear_rgba("#E3D8C5")),
            ("Color2", hex_to_linear_rgba("#DFD3BE")),
            ("Mortar", hex_to_linear_rgba("#CFC1A8")),
            ("Scale", 12.0),
            ("Mortar Size", 0.015),
            ("Mortar Smooth", 0.0),
            ("Bias", 0.0),
            ("Brick Width", 1.0),
            ("Row Height", 1.0),
        ):
            f_brick.inputs[sock_name].default_value = val
    f_emit = f_nodes.new("ShaderNodeEmission")
    _set_socket_default(f_emit, "Strength", 1.0)
    f_out = f_nodes.new("ShaderNodeOutputMaterial")
    f_links.new(f_tc.outputs["Object"], f_brick.inputs["Vector"])
    f_links.new(f_brick.outputs["Color"], f_emit.inputs["Color"])
    f_links.new(f_emit.outputs["Emission"], f_out.inputs["Surface"])

    floor_mesh = bpy_mod.data.meshes.new("Studio_Floor")
    if hasattr(floor_mesh, "from_pydata"):
        floor_mesh.from_pydata(
            [(-1.2, -1.2, 0.0), (1.2, -1.2, 0.0), (1.2, 1.2, 0.0), (-1.2, 1.2, 0.0)],
            [],
            [(0, 1, 2, 3)],
        )
    if hasattr(floor_mesh, "materials"):
        floor_mesh.materials.append(floor_mat)
    floor_obj = bpy_mod.data.objects.new("Studio_Floor", floor_mesh)
    floor_obj.location = (0.0, 0.0, -0.105)
    env_col.objects.link(floor_obj)

    # Vertical back wall at y = 0.30 with subtle dot pegboard pattern
    wall_mat = _new_or_get(bpy_mod.data.materials, "Mat_Studio_BackWall")
    wall_tree = _enable_material_nodes(bpy_mod, wall_mat)
    w_nodes = wall_tree.nodes
    w_links = wall_tree.links
    if hasattr(w_nodes, "clear"):
        w_nodes.clear()
    w_tc = w_nodes.new("ShaderNodeTexCoord")
    w_vor = w_nodes.new("ShaderNodeTexVoronoi")
    w_vor.feature = "F1"
    w_vor.distance = "EUCLIDEAN"
    if hasattr(w_vor, "inputs"):
        w_vor.inputs["Scale"].default_value = 28.0
        w_vor.inputs["Randomness"].default_value = 0.0
    w_ramp = w_nodes.new("ShaderNodeValToRGB")
    _set_constant_ramp_stops(
        getattr(w_ramp, "color_ramp", None),
        [
            (0.0, hex_to_linear_rgba("#DFD3BE")),
            (0.14, hex_to_linear_rgba("#EFE7D8")),
        ],
    )
    w_emit = w_nodes.new("ShaderNodeEmission")
    _set_socket_default(w_emit, "Strength", 1.0)
    w_out = w_nodes.new("ShaderNodeOutputMaterial")
    w_links.new(w_tc.outputs["Object"], w_vor.inputs["Vector"])
    w_links.new(w_vor.outputs["Distance"], w_ramp.inputs["Fac"])
    w_links.new(w_ramp.outputs["Color"], w_emit.inputs["Color"])
    w_links.new(w_emit.outputs["Emission"], w_out.inputs["Surface"])

    wall_mesh = bpy_mod.data.meshes.new("Studio_BackWall")
    if hasattr(wall_mesh, "from_pydata"):
        wall_mesh.from_pydata(
            [(-1.2, 0.0, -1.2), (1.2, 0.0, -1.2), (1.2, 0.0, 1.2), (-1.2, 0.0, 1.2)],
            [],
            [(0, 1, 2, 3)],
        )
    if hasattr(wall_mesh, "materials"):
        wall_mesh.materials.append(wall_mat)
    wall_obj = bpy_mod.data.objects.new("Studio_BackWall", wall_mesh)
    wall_obj.location = (0.0, 0.30, 0.0)
    env_col.objects.link(wall_obj)

    return {"collection": env_col, "floor": floor_obj, "back_wall": wall_obj}


def build_studio_master(
    bpy_mod: Any,
    output_blend: str | Path,
    *,
    width: int = 1080,
    height: int = 1920,
    fps: int = 60,
    eevee_samples: int = 16,
    use_shadows: bool = True,
) -> Path:
    """Assemble full Cutaway Studio master rig and write ``output_blend``."""
    scene = configure_studio_scene(
        bpy_mod,
        width=width,
        height=height,
        fps=fps,
        eevee_samples=eevee_samples,
        use_shadows=use_shadows,
    )
    subject_col = _ensure_collection(bpy_mod, scene, "Subject_Assembly")
    build_studio_backdrop(bpy_mod, scene)

    # Camera target empty + Track-To studio camera
    target_obj = bpy_mod.data.objects.new("Camera_Target", None)
    target_obj.location = (0.0, 0.0, 0.0)
    if hasattr(target_obj, "empty_display_size"):
        target_obj.empty_display_size = 0.05
    scene.collection.objects.link(target_obj)

    cam_data = bpy_mod.data.cameras.new("Rig_Camera")
    cam_data.lens = 50.0
    cam_obj = bpy_mod.data.objects.new("Rig_Camera", cam_data)
    cam_obj.location = (0.06, -0.44, 0.05)
    cam_obj.rotation_euler = (math.radians(86.0), 0.0, 0.0)
    constraints = getattr(cam_obj, "constraints", None)
    if constraints is not None and hasattr(constraints, "new"):
        track = constraints.new(type="TRACK_TO")
        track.target = target_obj
        track.track_axis = "TRACK_NEGATIVE_Z"
        track.up_axis = "UP_Y"
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # Directional SUN key light + subtle AREA fill/rim light tuned for 3-band cel shading
    key_data = bpy_mod.data.lights.new("Studio_Key_Light", type="SUN")
    key_data.energy = 1.65
    key_obj = bpy_mod.data.objects.new("Studio_Key_Light", key_data)
    key_obj.rotation_euler = (math.radians(52.0), math.radians(-14.0), math.radians(-34.0))
    scene.collection.objects.link(key_obj)

    rim_data = bpy_mod.data.lights.new("Studio_Rim_Light", type="AREA")
    rim_data.energy = 5.0
    rim_obj = bpy_mod.data.objects.new("Studio_Rim_Light", rim_data)
    rim_obj.location = (-0.4, 0.35, 0.45)
    rim_constraints = getattr(rim_obj, "constraints", None)
    if rim_constraints is not None and hasattr(rim_constraints, "new"):
        rim_track = rim_constraints.new(type="TRACK_TO")
        rim_track.target = target_obj
        rim_track.track_axis = "TRACK_NEGATIVE_Z"
        rim_track.up_axis = "UP_Y"
    scene.collection.objects.link(rim_obj)

    # Cutaway hatch shader + cutter volume
    hatch_mat = build_cutaway_hatch_material(bpy_mod)
    cutter_mesh = bpy_mod.data.meshes.new("Cutaway_Cutter")
    if hasattr(cutter_mesh, "from_pydata"):
        hs = 0.25
        verts = [
            (-hs, -hs, -hs),
            (hs, -hs, -hs),
            (hs, hs, -hs),
            (-hs, hs, -hs),
            (-hs, -hs, hs),
            (hs, -hs, hs),
            (hs, hs, hs),
            (-hs, hs, hs),
        ]
        faces = [
            (0, 3, 2, 1),
            (4, 5, 6, 7),
            (0, 1, 5, 4),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (3, 0, 4, 7),
        ]
        cutter_mesh.from_pydata(verts, [], faces)
    cutter_obj = bpy_mod.data.objects.new("Cutaway_Cutter", cutter_mesh)
    cutter_obj.location = (0.0, -0.15, 0.0)
    cutter_obj.display_type = "WIRE"
    cutter_obj.hide_render = True
    scene.collection.objects.link(cutter_obj)
    if hasattr(cutter_mesh, "materials"):
        cutter_mesh.materials.append(hatch_mat)

    create_lineart_grease_pencil(bpy_mod, subject_col, cam_obj)
    build_parametric_coil_spring_geonodes(bpy_mod)
    build_cel_particle_fx_geonodes(bpy_mod)

    out_path = Path(output_blend).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy_mod.ops.wm.save_as_mainfile(filepath=str(out_path))
    return out_path


def _parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if "--" in args_list:
        args_list = args_list[args_list.index("--") + 1 :]
    parser = argparse.ArgumentParser(description="Build Cutaway Studio Master .blend rig.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("cutaway_studio_master.blend"),
        help="Output .blend path",
    )
    parser.add_argument("--width", type=int, default=1080)
    parser.add_argument("--height", type=int, default=1920)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--eevee-samples", type=int, default=16)
    shadow_group = parser.add_mutually_exclusive_group()
    shadow_group.add_argument(
        "--use-shadows",
        dest="use_shadows",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Enable selective EEVEE shadows (default)",
    )
    shadow_group.add_argument(
        "--no-shadows",
        "--no-use-shadows",
        dest="use_shadows",
        action="store_false",
        default=argparse.SUPPRESS,
        help="Disable EEVEE shadows",
    )
    parser.set_defaults(use_shadows=True)
    return parser.parse_args(args_list)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for headless Blender studio rig generation."""
    if _default_bpy is None:
        raise RuntimeError(
            "Blender Python runtime ('bpy') is required to run build_cutaway_studio_master.py"
        )
    ns = _parse_cli_args(argv)
    build_studio_master(
        _default_bpy,
        ns.output,
        width=ns.width,
        height=ns.height,
        fps=ns.fps,
        eevee_samples=ns.eevee_samples,
        use_shadows=ns.use_shadows,
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - Blender CLI entry
    raise SystemExit(main())
