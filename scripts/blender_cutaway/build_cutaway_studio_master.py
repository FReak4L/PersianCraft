"""Subject-agnostic Blender 4.3-5.3 Cutaway Studio Master Rig Builder.

CLI usage:
    blender -b --factory-startup --python build_cutaway_studio_master.py -- \
        --output cutaway_studio_master.blend
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

try:
    import bpy as _default_bpy  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - outside Blender runtime
    _default_bpy = None

__all__ = [
    "apply_cutaway_boolean",
    "build_cel_particle_fx_geonodes",
    "build_cutaway_hatch_material",
    "build_parametric_coil_spring_geonodes",
    "build_studio_master",
    "configure_studio_scene",
    "create_lineart_grease_pencil",
    "get_blender_version",
    "get_grease_pencil_collection",
    "main",
    "resolve_boolean_solver",
    "resolve_eevee_engine",
]


def get_blender_version(bpy_mod: Any) -> tuple[int, int, int]:
    """Return a normalized 3-tuple (major, minor, patch) from ``bpy.app.version``."""
    raw = tuple(getattr(getattr(bpy_mod, "app", None), "version", (4, 3, 0)))
    padded = list(raw[:3]) + [0] * max(0, 3 - len(raw))
    return (int(padded[0]), int(padded[1]), int(padded[2]))


def resolve_eevee_engine(version: tuple[int, ...]) -> str:
    """Return EEVEE engine identifier compatible with Blender 4.3-5.3."""
    ver = tuple(int(v) for v in (list(version[:3]) + [0, 0, 0])[:3])
    return "BLENDER_EEVEE" if ver >= (5, 0, 0) else "BLENDER_EEVEE_NEXT"


def resolve_boolean_solver(version: tuple[int, ...]) -> str:
    """Return Boolean modifier solver: MANIFOLD on >= 4.5 else EXACT."""
    ver = tuple(int(v) for v in (list(version[:3]) + [0, 0, 0])[:3])
    return "MANIFOLD" if ver >= (4, 5, 0) else "EXACT"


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
    eevee_samples: int = 16,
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
    if eevee is not None and hasattr(eevee, "taa_render_samples"):
        eevee.taa_render_samples = int(eevee_samples)

    world = getattr(scene, "world", None)
    if world is not None and getattr(world, "use_nodes", False):
        node_tree = getattr(world, "node_tree", None)
        nodes = getattr(node_tree, "nodes", None)
        bg = nodes.get("Background") if nodes and hasattr(nodes, "get") else None
        if bg is not None and hasattr(bg, "inputs") and len(bg.inputs) > 0:
            bg.inputs[0].default_value = (0.915, 0.867, 0.784, 1.0)
            if len(bg.inputs) > 1:
                bg.inputs[1].default_value = 1.0

    return scene


def build_cutaway_hatch_material(bpy_mod: Any, name: str = "Mat_Cutaway_Hatch") -> Any:
    """Create object-locked 45-degree procedural cross-section hatch shader."""
    mat = _new_or_get(bpy_mod.data.materials, name)
    mat.use_nodes = True
    node_tree = mat.node_tree
    nodes = node_tree.nodes
    links = node_tree.links
    if hasattr(nodes, "clear"):
        nodes.clear()

    tex_coord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    if hasattr(mapping, "inputs") and len(mapping.inputs) > 2:
        mapping.inputs[2].default_value = (0.0, 0.0, math.radians(45.0))
    if hasattr(mapping, "inputs") and len(mapping.inputs) > 3:
        mapping.inputs[3].default_value = (24.0, 24.0, 24.0)

    wave = nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "DIAGONAL"
    if hasattr(wave, "inputs") and len(wave.inputs) > 1:
        wave.inputs[1].default_value = 8.0

    ramp = nodes.new("ShaderNodeValToRGB")
    color_ramp = getattr(ramp, "color_ramp", None)
    if color_ramp is not None:
        color_ramp.interpolation = "CONSTANT"
        elements = getattr(color_ramp, "elements", [])
        if len(elements) >= 2:
            elements[0].position = 0.0
            elements[0].color = (0.012, 0.010, 0.008, 1.0)  # Ink #141210 linear
            elements[1].position = 0.35
            elements[1].color = (0.830, 0.760, 0.650, 1.0)  # Warm cream hatch

    shader = nodes.new("ShaderNodeBsdfPrincipled")
    if hasattr(shader, "inputs") and len(shader.inputs) > 2:
        # Low metallic, matte studio response for clear cross-section readability
        shader.inputs[2].default_value = 0.65
    output = nodes.new("ShaderNodeOutputMaterial")

    # Object coordinates keep hatching locked to the geometry during camera pans
    links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], wave.inputs["Vector"])
    links.new(wave.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], shader.inputs["Base Color"])
    links.new(shader.outputs["BSDF"], output.inputs["Surface"])
    return mat


def apply_cutaway_boolean(
    bpy_mod: Any,
    target_obj: Any,
    cutter_obj: Any,
    *,
    hatch_material: Any | None = None,
    name: str = "CutawayBoolean",
) -> Any:
    """Attach DIFFERENCE Boolean cutaway modifier with TRANSFER material and solver guard."""
    version = get_blender_version(bpy_mod)
    if hatch_material is not None and hasattr(cutter_obj, "data"):
        mats = getattr(cutter_obj.data, "materials", None)
        if mats is not None and hasattr(mats, "append") and len(mats) == 0:
            mats.append(hatch_material)

    mod = target_obj.modifiers.new(name=name, type="BOOLEAN")
    mod.operation = "DIFFERENCE"
    mod.object = cutter_obj
    mod.material_mode = "TRANSFER"
    mod.solver = resolve_boolean_solver(version)
    if hasattr(mod, "use_self"):
        mod.use_self = True
    return mod


def create_lineart_grease_pencil(
    bpy_mod: Any,
    target_collection: Any,
    camera_obj: Any,
    *,
    name: str = "Studio_LineArt",
    stroke_radius: float = 0.004,
    stroke_thickness: int = 4,
) -> Any:
    """Create GPv3 Line Art object linked to camera with Blender 4.3-4.5+ radius/thickness guard."""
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

    return gp_obj


def build_parametric_coil_spring_geonodes(
    bpy_mod: Any,
    name: str = "Geo_CoilSpring",
) -> Any:
    """Build non-distorting procedural coil spring Geometry Nodes tree."""
    tree = bpy_mod.data.node_groups.new(name, "GeometryNodeTree")
    interface = getattr(tree, "interface", None)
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

    nodes = tree.nodes
    links = tree.links
    group_in = nodes.new("NodeGroupInput")
    spiral = nodes.new("GeometryNodeCurveSpiral")
    profile = nodes.new("GeometryNodeCurvePrimitiveCircle")
    curve_to_mesh = nodes.new("GeometryNodeCurveToMesh")
    group_out = nodes.new("NodeGroupOutput")

    if hasattr(profile, "inputs") and "Resolution" in profile.inputs:
        profile.inputs["Resolution"].default_value = 12
    if hasattr(spiral, "inputs") and "Resolution" in spiral.inputs:
        spiral.inputs["Resolution"].default_value = 24

    links.new(group_in.outputs["Turns"], spiral.inputs["Rotations"])
    links.new(group_in.outputs["StartRadius"], spiral.inputs["Start Radius"])
    links.new(group_in.outputs["StartRadius"], spiral.inputs["End Radius"])
    links.new(group_in.outputs["Height"], spiral.inputs["Height"])
    links.new(group_in.outputs["WireRadius"], profile.inputs["Radius"])
    links.new(spiral.outputs["Curve"], curve_to_mesh.inputs["Curve"])
    links.new(profile.outputs["Curve"], curve_to_mesh.inputs["Profile Curve"])
    links.new(curve_to_mesh.outputs["Mesh"], group_out.inputs["Geometry"])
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


def build_studio_master(
    bpy_mod: Any,
    output_blend: str | Path,
    *,
    width: int = 1080,
    height: int = 1920,
    fps: int = 60,
) -> Path:
    """Assemble full Cutaway Studio master rig and write ``output_blend``."""
    scene = configure_studio_scene(bpy_mod, width=width, height=height, fps=fps)
    subject_col = _ensure_collection(bpy_mod, scene, "Subject_Assembly")

    # Studio camera
    cam_data = bpy_mod.data.cameras.new("Rig_Camera")
    cam_data.lens = 50.0
    cam_obj = bpy_mod.data.objects.new("Rig_Camera", cam_data)
    cam_obj.location = (0.0, -0.45, 0.04)
    cam_obj.rotation_euler = (math.radians(86.0), 0.0, 0.0)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    # Key light for warm studio look
    light_data = bpy_mod.data.lights.new("Studio_Key_Light", type="AREA")
    light_data.energy = 120.0
    light_obj = bpy_mod.data.objects.new("Studio_Key_Light", light_data)
    light_obj.location = (0.4, -0.5, 0.6)
    scene.collection.objects.link(light_obj)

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
    return parser.parse_args(args_list)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for headless Blender studio rig generation."""
    if _default_bpy is None:
        raise RuntimeError(
            "Blender Python runtime ('bpy') is required to run build_cutaway_studio_master.py"
        )
    ns = _parse_cli_args(argv)
    build_studio_master(_default_bpy, ns.output, width=ns.width, height=ns.height, fps=ns.fps)
    return 0


if __name__ == "__main__":  # pragma: no cover - Blender CLI entry
    raise SystemExit(main())
