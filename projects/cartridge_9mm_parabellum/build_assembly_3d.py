"""Procedural 3D Cel-Shaded Cutaway Assembly Builder for cartridge_9mm_parabellum.

Runs inside headless Blender 4.3-5.3 on top of ``cutaway_studio_master.blend`` to
construct true 3D cel-shaded mechanical cutaway sub-assemblies (with 3-band
ShaderToRGB toon materials, MANIFOLD/EXACT 45-degree Boolean cross-section
hatching, GPv3 LINEART outlines, and a parametric Geometry Nodes helical recoil
spring seated strictly inside the lower guide-rod channel).

CLI usage:
    blender -b cutaway_studio_master.blend --factory-startup \
        --python projects/cartridge_9mm_parabellum/build_assembly_3d.py -- \
        --output /path/to/cartridge_9mm_assembly.blend
"""

from __future__ import annotations

import argparse
import contextlib
import math
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

try:
    import bmesh  # type: ignore[import-not-found]
    import bpy  # type: ignore[import-not-found]
    from mathutils import Matrix  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - outside Blender runtime
    bmesh = None
    bpy = None
    Matrix = None

from scripts.blender_cutaway.build_cutaway_studio_master import (  # noqa: E402
    apply_cutaway_boolean,
    build_cel_toon_material,
    build_cutaway_hatch_material,
    build_parametric_coil_spring_geonodes,
    hex_to_linear_rgba,
)


def _rgb(hex_color: str) -> tuple[float, float, float]:
    rgba = hex_to_linear_rgba(hex_color)
    return (rgba[0], rgba[1], rgba[2])


def _link_subject(obj: Any, col: Any) -> Any:
    if obj.name not in col.objects:
        col.objects.link(obj)
    return obj


def _set_material(obj: Any, mat: Any) -> None:
    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)


def _apply_dihedral_sharp_edges(bm: Any, *, sharp_angle_deg: float = 35.0) -> None:
    """Smooth faces while marking edges sharp when dihedral angle >= ``sharp_angle_deg``."""
    if hasattr(bm, "normal_update"):
        bm.normal_update()
    threshold = math.radians(float(sharp_angle_deg))
    for face in bm.faces:
        face.smooth = True
    for edge in bm.edges:
        link_faces = getattr(edge, "link_faces", None)
        if link_faces is not None and len(link_faces) != 2:
            edge.smooth = False
            continue
        # Mark edges sharp when dihedral angle >= 35 degrees
        # (avoids removed use_auto_smooth & 5.0+ Essentials .blend issues)
        edge.smooth = edge.calc_face_angle(0.0) < threshold


def _set_smooth(mesh: Any, smooth: bool = True, *, sharp_angle_deg: float = 35.0) -> None:
    """Apply flat shading or bmesh dihedral sharp-edge smooth shading (Blender 4.3-5.3 safe)."""
    if not smooth:
        for poly in getattr(mesh, "polygons", ()):
            poly.use_smooth = False
        return
    if bmesh is not None:
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            _apply_dihedral_sharp_edges(bm, sharp_angle_deg=sharp_angle_deg)
            bm.to_mesh(mesh)
        finally:
            bm.free()
        return
    for poly in getattr(mesh, "polygons", ()):
        poly.use_smooth = True


def _make_lathe_mesh(
    name: str,
    profile_rz: list[tuple[float, float]],
    *,
    segments: int = 36,
    axis: str = "Z",
    closed_ends: bool = True,
) -> Any:
    """Create a watertight revolved 3D mesh from a 2D (radius, axial_coord) profile."""
    bm = bmesh.new()
    try:
        rings: list[list[Any]] = []
        for r, ax in profile_rz:
            if r <= 1e-6:
                v = bm.verts.new((ax, 0.0, 0.0) if axis == "X" else (0.0, 0.0, ax))
                rings.append([v])
            else:
                ring: list[Any] = []
                for i in range(segments):
                    ang = (2.0 * math.pi * i) / segments
                    c, s = math.cos(ang), math.sin(ang)
                    pt = (ax, r * c, r * s) if axis == "X" else (r * c, r * s, ax)
                    ring.append(bm.verts.new(pt))
                rings.append(ring)

        for idx in range(len(rings) - 1):
            r0 = rings[idx]
            r1 = rings[idx + 1]
            if len(r0) == 1 and len(r1) == 1:
                continue
            if len(r0) == 1:
                apex = r0[0]
                for i in range(segments):
                    v_a = r1[i]
                    v_b = r1[(i + 1) % segments]
                    with contextlib.suppress(ValueError):
                        bm.faces.new((apex, v_b, v_a))
            elif len(r1) == 1:
                apex = r1[0]
                for i in range(segments):
                    v_a = r0[i]
                    v_b = r0[(i + 1) % segments]
                    with contextlib.suppress(ValueError):
                        bm.faces.new((v_a, v_b, apex))
            else:
                for i in range(segments):
                    nxt = (i + 1) % segments
                    with contextlib.suppress(ValueError):
                        bm.faces.new((r0[i], r0[nxt], r1[nxt], r1[i]))

        if closed_ends:
            if len(rings[0]) > 1:
                with contextlib.suppress(ValueError):
                    bm.faces.new(list(reversed(rings[0])))
            if len(rings[-1]) > 1:
                with contextlib.suppress(ValueError):
                    bm.faces.new(rings[-1])

        # Weld closed profile seams so hollow tubes/cases are 100% watertight for MANIFOLD Boolean!
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        _apply_dihedral_sharp_edges(bm, sharp_angle_deg=35.0)
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
        return mesh
    finally:
        bm.free()


def _make_box_obj(
    name: str,
    size: tuple[float, float, float],
    center: tuple[float, float, float],
    mat: Any,
    col: Any,
    *,
    bevel: float = 0.0012,
) -> Any:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    sx, sy, sz = size
    cx, cy, cz = center
    for v in bm.verts:
        v.co.x = v.co.x * sx + cx
        v.co.y = v.co.y * sy + cy
        v.co.z = v.co.z * sz + cz
    if bevel > 0.0:
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=bevel,
            segments=2,
            affect="EDGES",
            clamp_overlap=True,
        )
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    _set_smooth(mesh, False)
    obj = bpy.data.objects.new(name, mesh)
    _set_material(obj, mat)
    return _link_subject(obj, col)


def _make_cylinder_obj(
    name: str,
    radius: float,
    length: float,
    center: tuple[float, float, float],
    mat: Any,
    col: Any,
    *,
    axis: str = "X",
    segments: int = 32,
) -> Any:
    half = length * 0.5
    profile = [(0.0, -half), (radius, -half), (radius, half), (0.0, half)]
    mesh = _make_lathe_mesh(
        f"{name}_Mesh", profile, segments=segments, axis=axis, closed_ends=False
    )
    obj = bpy.data.objects.new(name, mesh)
    obj.location = center
    _set_material(obj, mat)
    return _link_subject(obj, col)


def _make_hollow_tube_obj(
    name: str,
    r_outer: float,
    r_inner: float,
    x0: float,
    x1: float,
    mat: Any,
    col: Any,
    *,
    axis: str = "X",
    segments: int = 40,
) -> Any:
    profile = [
        (r_inner, x0),
        (r_outer, x0),
        (r_outer, x1),
        (r_inner, x1),
        (r_inner, x0),
    ]
    mesh = _make_lathe_mesh(
        f"{name}_Mesh", profile, segments=segments, axis=axis, closed_ends=False
    )
    obj = bpy.data.objects.new(name, mesh)
    _set_material(obj, mat)
    return _link_subject(obj, col)


def _make_static_cutter(name: str, y_plane: float, hatch_mat: Any, col: Any) -> Any:
    """Create a hidden static cutaway box removing all geometry with y < y_plane."""
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    # Box covers x in [-0.6, 0.6], y in [y_plane - 0.6, y_plane], z in [-0.6, 0.6]
    for v in bm.verts:
        v.co.x *= 1.2
        v.co.y = (v.co.y - 0.5) * 0.6 + y_plane
        v.co.z *= 1.2
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(f"{name}_Mesh")
    bm.to_mesh(mesh)
    bm.free()
    mesh.materials.append(hatch_mat)
    obj = bpy.data.objects.new(name, mesh)
    obj.hide_render = True
    obj.hide_viewport = True
    obj.display_type = "WIRE"
    if obj.name not in col.objects:
        col.objects.link(obj)
    return obj


def _make_ogive_profile(
    r_base: float,
    z_base: float,
    z_shoulder: float,
    z_tip: float,
    *,
    ogive_steps: int = 12,
) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = [
        (0.0, z_base),
        (r_base * 0.96, z_base),
        (r_base, z_base + 0.002),
        (r_base, z_shoulder),
    ]
    for i in range(1, ogive_steps + 1):
        t = i / ogive_steps
        # Smooth parabolic/tangent stubby 9mm ogive nose
        z = z_shoulder + (z_tip - z_shoulder) * t
        r = r_base * math.sqrt(max(0.0, 1.0 - (t**1.85)))
        pts.append((max(0.0, r), z))
    pts.append((0.0, z_tip))
    return pts


def _make_brass_case_profile(
    z_rim: float,
    z_mouth: float,
    r_base: float = 0.0205,
    r_mouth: float = 0.0196,
    wall: float = 0.0026,
    *,
    hollow_interior: bool = True,
) -> list[tuple[float, float]]:
    """9mm Parabellum rimless brass case with extractor groove, primer pocket & flash hole."""
    r_groove = r_base * 0.84
    r_pocket = 0.0078
    r_flash = 0.0024
    z_groove_bot = z_rim + 0.0042
    z_groove_top = z_rim + 0.0095
    z_web_bot = z_rim + 0.0090
    z_web_top = z_rim + 0.0145

    if not hollow_interior:
        return [
            (0.0, z_rim),
            (r_base * 0.96, z_rim),
            (r_base, z_rim + 0.0012),
            (r_base, z_groove_bot),
            (r_groove, z_groove_bot + 0.0010),
            (r_groove, z_groove_top - 0.0015),
            (r_base, z_groove_top),
            (r_mouth, z_mouth),
            (r_mouth - wall, z_mouth),
            (r_mouth - wall, z_mouth - 0.008),
            (0.0, z_mouth - 0.008),
        ]

    # Full closed cross-section loop for solid-walled hollow case with primer pocket + flash hole
    return [
        (r_flash, z_web_bot),
        (r_pocket, z_web_bot),
        (r_pocket, z_rim),
        (r_base * 0.96, z_rim),
        (r_base, z_rim + 0.0012),
        (r_base, z_groove_bot),
        (r_groove, z_groove_bot + 0.0010),
        (r_groove, z_groove_top - 0.0015),
        (r_base, z_groove_top),
        (r_mouth, z_mouth),
        (r_mouth - wall, z_mouth),
        (r_base - wall * 1.25, z_web_top),
        (r_flash, z_web_top),
        (r_flash, z_web_bot),
    ]


def _make_powder_grains_mesh(
    name: str,
    centers: list[tuple[float, float, float]],
    radius: float = 0.0024,
) -> Any:
    bm = bmesh.new()
    for cx, cy, cz in centers:
        mat = Matrix.Translation((cx, cy, cz)) @ Matrix.Rotation(
            (cx * 37.0 + cz * 53.0) % 6.28, 4, "Z"
        )
        bmesh.ops.create_icosphere(bm, subdivisions=1, radius=radius, matrix=mat)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    _set_smooth(mesh, False)
    return mesh


def _make_cel_flame_mesh(
    name: str,
    lobes: list[tuple[float, float, float, float]],
) -> Any:
    """Create stylized multi-lobed 3D cel-shaded combustion/gas puff cluster."""
    bm = bmesh.new()
    for cx, cy, cz, rad in lobes:
        mat = Matrix.Translation((cx, cy, cz))
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=rad, matrix=mat)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    _set_smooth(mesh, True)
    return mesh


def _make_helical_rifling_lands(
    name: str,
    x0: float,
    x1: float,
    r_bore: float,
    n_lands: int = 6,
    twist_turns: float = 0.75,
    land_depth: float = 0.0024,
    land_width_rad: float = 0.28,
    steps: int = 28,
) -> Any:
    """Create real 3D twisted helical rifling lands along the back half of a cutaway bore."""
    bm = bmesh.new()
    for land_idx in range(n_lands):
        base_ang = (2.0 * math.pi * land_idx) / n_lands
        prev_ring: list[Any] | None = None
        for s in range(steps + 1):
            t = s / steps
            x = x0 + (x1 - x0) * t
            ang = base_ang + 2.0 * math.pi * twist_turns * t
            a0 = ang - land_width_rad * 0.5
            a1 = ang + land_width_rad * 0.5
            r_in = r_bore - land_depth
            r_out = r_bore + 0.0005
            v0 = bm.verts.new((x, r_out * math.cos(a0), r_out * math.sin(a0)))
            v1 = bm.verts.new((x, r_in * math.cos(a0), r_in * math.sin(a0)))
            v2 = bm.verts.new((x, r_in * math.cos(a1), r_in * math.sin(a1)))
            v3 = bm.verts.new((x, r_out * math.cos(a1), r_out * math.sin(a1)))
            cur_ring = [v0, v1, v2, v3]
            if prev_ring is not None:
                for k in range(4):
                    nk = (k + 1) % 4
                    with contextlib.suppress(ValueError):
                        bm.faces.new((prev_ring[k], prev_ring[nk], cur_ring[nk], cur_ring[k]))
            else:
                with contextlib.suppress(ValueError):
                    bm.faces.new(list(reversed(cur_ring)))
            if s == steps:
                with contextlib.suppress(ValueError):
                    bm.faces.new(cur_ring)
            prev_ring = cur_ring
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    _set_smooth(mesh, False)
    return mesh


def _make_helical_ribbon(
    name: str,
    x0: float,
    x1: float,
    radius: float,
    turns: float = 1.6,
    phase: float = 0.0,
    width: float = 0.0026,
    steps: int = 36,
) -> Any:
    """Create a 3D helical streamline ribbon showing projectile spin."""
    bm = bmesh.new()
    prev_quad: list[Any] | None = None
    for s in range(steps + 1):
        t = s / steps
        x = x0 + (x1 - x0) * t
        ang = phase + 2.0 * math.pi * turns * t
        c, sn = math.cos(ang), math.sin(ang)
        r_lo = radius - width * 0.4
        r_hi = radius + width * 0.4
        dx = width * 0.45
        q = [
            bm.verts.new((x - dx, r_lo * c, r_lo * sn)),
            bm.verts.new((x + dx, r_lo * c, r_lo * sn)),
            bm.verts.new((x + dx, r_hi * c, r_hi * sn)),
            bm.verts.new((x - dx, r_hi * c, r_hi * sn)),
        ]
        if prev_quad is not None:
            for k in range(4):
                nk = (k + 1) % 4
                with contextlib.suppress(ValueError):
                    bm.faces.new((prev_quad[k], prev_quad[nk], q[nk], q[k]))
        else:
            with contextlib.suppress(ValueError):
                bm.faces.new(list(reversed(q)))
        if s == steps:
            with contextlib.suppress(ValueError):
                bm.faces.new(q)
        prev_quad = q
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    _set_smooth(mesh, True)
    return mesh


def _make_arrow_mesh(
    name: str,
    length: float = 0.022,
    shaft_r: float = 0.0024,
    head_r: float = 0.0056,
    head_len: float = 0.008,
) -> Any:
    """3D arrow along +X axis from x=0 to x=length."""
    shaft_end = max(0.002, length - head_len)
    profile = [
        (0.0, 0.0),
        (shaft_r, 0.0),
        (shaft_r, shaft_end),
        (head_r, shaft_end),
        (0.0, length),
    ]
    return _make_lathe_mesh(name, profile, segments=16, axis="X", closed_ends=False)


def _make_pistol_slide_mesh(name: str) -> Any:
    """Build a 3D pistol slide cutaway shell with ejection port, lug recesses & serrations."""
    bm = bmesh.new()

    def _add_box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> None:
        m = bmesh.ops.create_cube(bm, size=1.0)
        sx, sy, sz = (x1 - x0), (y1 - y0), (z1 - z0)
        cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
        for v in m["verts"]:
            v.co.x = v.co.x * sx + cx
            v.co.y = v.co.y * sy + cy
            v.co.z = v.co.z * sz + cz

    # Slide outer bounding: x in [-0.070, +0.072], y in [-0.017, +0.017], z in [-0.005, +0.032]
    # Keep sub-boxes cleanly separated by 0.0002m so MANIFOLD Boolean has zero self-intersections.
    # Top roof ahead of ejection port (x in [+0.014, +0.072])
    _add_box(0.0142, 0.0720, -0.0170, 0.0108, 0.0242, 0.0320)
    # Top roof behind ejection port (x in [-0.070, -0.020])
    _add_box(-0.0700, -0.0202, -0.0170, 0.0108, 0.0242, 0.0320)
    # 3 Internal top locking lug ribs under roof (x in [+0.016, +0.038])
    for lug_x in (0.0170, 0.0250, 0.0330):
        _add_box(lug_x, lug_x + 0.0040, -0.0120, 0.0106, 0.0202, 0.0240)

    # Rear breech block mass (solid block behind chamber, x in [-0.070, -0.024])
    _add_box(-0.0700, -0.0240, -0.0170, 0.0108, -0.0040, 0.0240)

    # Front muzzle bushing & recoil spring plug housing (x in [+0.062, +0.072])
    _add_box(0.0620, 0.0720, -0.0170, 0.0108, -0.0240, 0.0240)

    # Rear side wall (far +Y side stays intact so 3D interior depth reads cleanly!)
    _add_box(-0.0700, 0.0720, 0.0110, 0.0170, -0.0050, 0.0320)
    # Front side rail strip (bottom lip on -Y side, strictly below breech/muzzle)
    _add_box(-0.0238, 0.0618, -0.0170, -0.0110, -0.0050, 0.0020)

    # 6 Rear grip serration ribs on far +Y side
    for i in range(6):
        sx = -0.0650 + i * 0.0055
        _add_box(sx, sx + 0.0024, 0.0172, 0.0195, 0.0020, 0.0300)

    # Front & rear sights on top of slide for instant pistol silhouette recognition!
    _add_box(0.0580, 0.0660, -0.0030, 0.0030, 0.0322, 0.0382)
    _add_box(-0.0640, -0.0560, -0.0070, 0.0070, 0.0322, 0.0382)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    _set_smooth(mesh, False)
    return mesh


def _make_tilting_barrel_mesh(name: str, *, include_feed_ramp: bool = False) -> Any:
    """Build 3D steel pistol barrel with chamber hood, 3 top locking lugs & lower cam lug."""
    bm = bmesh.new()

    def _add_box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> None:
        m = bmesh.ops.create_cube(bm, size=1.0)
        sx, sy, sz = (x1 - x0), (y1 - y0), (z1 - z0)
        cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
        for v in m["verts"]:
            v.co.x = v.co.x * sx + cx
            v.co.y = v.co.y * sy + cy
            v.co.z = v.co.z * sz + cz

    # Hollow barrel cylinder along X from x=-0.022 to +0.074 centered at z=+0.010
    r_out = 0.0115
    r_in = 0.0072
    segs = 28
    # Build thick hollow tube directly into bm (disjoint x segments by 0.0002m for clean MANIFOLD)
    for x0, x1, ro, ri in (
        (-0.0220, 0.0138, 0.0138, 0.0085),  # Reinforced chamber hood
        (0.0140, 0.0750, r_out, r_in),  # Forward barrel tube
    ):
        rings_out: list[list[Any]] = []
        rings_in: list[list[Any]] = []
        for x in (x0, x1):
            ro_ring = []
            ri_ring = []
            for i in range(segs):
                a = 2.0 * math.pi * i / segs
                c, s = math.cos(a), math.sin(a)
                ro_ring.append(bm.verts.new((x, ro * c, 0.010 + ro * s)))
                ri_ring.append(bm.verts.new((x, ri * c, 0.010 + ri * s)))
            rings_out.append(ro_ring)
            rings_in.append(ri_ring)
        for i in range(segs):
            ni = (i + 1) % segs
            bm.faces.new((rings_out[0][i], rings_out[0][ni], rings_out[1][ni], rings_out[1][i]))
            bm.faces.new((rings_in[0][ni], rings_in[0][i], rings_in[1][i], rings_in[1][ni]))
            bm.faces.new((rings_in[0][i], rings_in[0][ni], rings_out[0][ni], rings_out[0][i]))
            bm.faces.new((rings_out[1][i], rings_out[1][ni], rings_in[1][ni], rings_in[1][i]))

    # 3 Distinct top locking lugs strictly above outer barrel radius (z=0.0218..0.0258)
    for lug_x in (0.0125, 0.0210, 0.0290):
        _add_box(lug_x, lug_x + 0.0038, -0.0080, 0.0080, 0.0218, 0.0258)

    # Lower cam locking lug strictly below chamber hood (z=-0.011..-0.0040)
    _add_box(-0.0160, 0.0020, -0.0068, 0.0068, -0.0110, -0.0040)

    if include_feed_ramp:
        # Angled steel feed ramp strictly behind chamber mouth (x=-0.032..-0.0222)
        v_a = bm.verts.new((-0.0320, -0.007, -0.011))
        v_b = bm.verts.new((-0.0320, 0.007, -0.011))
        v_c = bm.verts.new((-0.0222, 0.007, 0.002))
        v_d = bm.verts.new((-0.0222, -0.007, 0.002))
        v_e = bm.verts.new((-0.0320, -0.007, -0.015))
        v_f = bm.verts.new((-0.0320, 0.007, -0.015))
        v_g = bm.verts.new((-0.0222, 0.007, -0.002))
        v_h = bm.verts.new((-0.0222, -0.007, -0.002))
        for face in (
            (v_a, v_b, v_c, v_d),
            (v_e, v_h, v_g, v_f),
            (v_a, v_d, v_h, v_e),
            (v_b, v_f, v_g, v_c),
            (v_a, v_e, v_f, v_b),
            (v_d, v_c, v_g, v_h),
        ):
            with contextlib.suppress(ValueError):
                bm.faces.new(face)

    # Shift vertices so object origin sits cleanly at the MUZZLE pivot (0.068, 0.0, 0.010)!
    # Rotating around local Y then tilts the rear chamber & locking lugs cleanly down!
    for v in bm.verts:
        v.co.x -= 0.068
        v.co.z -= 0.010

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    _set_smooth(mesh, False)
    return mesh


def build_cartridge_9mm_assembly(output_blend: str | Path) -> Path:
    """Populate the loaded Cutaway Studio scene with all 16-beat 3D cutaway parts."""
    scene = bpy.context.scene
    subject_col = bpy.data.collections.get("Subject_Assembly")
    if subject_col is None:
        subject_col = bpy.data.collections.new("Subject_Assembly")
        scene.collection.children.link(subject_col)

    helper_col = bpy.data.collections.get("Cutaway_Helpers")
    if helper_col is None:
        helper_col = bpy.data.collections.new("Cutaway_Helpers")
        scene.collection.children.link(helper_col)

    # 1. Build 3-band Cel Toon Materials + 45-deg Cutaway Hatch
    hatch_mat = build_cutaway_hatch_material(bpy, "Mat_Cutaway_Hatch")
    mat_copper = build_cel_toon_material(
        bpy,
        "Mat_Copper_Jacket",
        shadow_rgb=_rgb("#8E3C19"),
        mid_rgb=_rgb("#D96F3B"),
        highlight_rgb=_rgb("#F5A274"),
    )
    mat_brass = build_cel_toon_material(
        bpy,
        "Mat_Brass_Case",
        shadow_rgb=_rgb("#9A711B"),
        mid_rgb=_rgb("#E5B73D"),
        highlight_rgb=_rgb("#FDE790"),
    )
    mat_steel = build_cel_toon_material(
        bpy,
        "Mat_Gunmetal_Steel",
        shadow_rgb=_rgb("#485D72"),
        mid_rgb=_rgb("#7F98B2"),
        highlight_rgb=_rgb("#BBD0E4"),
    )
    mat_dark_steel = build_cel_toon_material(
        bpy,
        "Mat_Dark_Steel",
        shadow_rgb=_rgb("#2E3A47"),
        mid_rgb=_rgb("#53667A"),
        highlight_rgb=_rgb("#859BB0"),
    )
    mat_lead = build_cel_toon_material(
        bpy,
        "Mat_Lead_Core",
        shadow_rgb=_rgb("#3D4249"),
        mid_rgb=_rgb("#6D747E"),
        highlight_rgb=_rgb("#A0A7B1"),
    )
    mat_powder = build_cel_toon_material(
        bpy,
        "Mat_Powder_Grains",
        shadow_rgb=_rgb("#1B1917"),
        mid_rgb=_rgb("#36332F"),
        highlight_rgb=_rgb("#59554F"),
    )
    mat_flame = build_cel_toon_material(
        bpy,
        "Mat_Ignition_Flame",
        shadow_rgb=_rgb("#E03E2D"),
        mid_rgb=_rgb("#F59E28"),
        highlight_rgb=_rgb("#FFF27A"),
        emission_strength=1.0,
    )
    mat_crimson = build_cel_toon_material(
        bpy,
        "Mat_Accent_Crimson",
        shadow_rgb=_rgb("#8E1E14"),
        mid_rgb=_rgb("#D93829"),
        highlight_rgb=_rgb("#FF7466"),
    )
    mat_cream_dial = build_cel_toon_material(
        bpy,
        "Mat_Cream_Dial",
        shadow_rgb=_rgb("#D9CEBC"),
        mid_rgb=_rgb("#F7F2E8"),
        highlight_rgb=_rgb("#FFFFFF"),
    )
    mat_iris = build_cel_toon_material(
        bpy,
        "Mat_Eye_Iris",
        shadow_rgb=_rgb("#1D4B7A"),
        mid_rgb=_rgb("#377BC0"),
        highlight_rgb=_rgb("#7EB5EB"),
    )
    mat_ink = build_cel_toon_material(
        bpy,
        "Mat_Deep_Ink",
        shadow_rgb=_rgb("#100E0C"),
        mid_rgb=_rgb("#1E1B18"),
        highlight_rgb=_rgb("#332F2B"),
    )

    # Static cutaway plane cutter at y = -0.0005 (slices clean front half -Y, exposing +Y interior!)
    static_cutter = _make_static_cutter("Static_Cutaway_Cutter", -0.0005, hatch_mat, helper_col)

    def _add_cutaway(obj: Any) -> Any:
        apply_cutaway_boolean(bpy, obj, static_cutter, hatch_material=hatch_mat)
        return obj

    # ------------------------------------------------------------------
    # GROUP A: Vertical Cartridge Assemblies (b1, b2, b3, b5)
    # Center around z = 0.005 (spans z in [-0.062, +0.072] -> ideal y in [26%, 68%])
    # ------------------------------------------------------------------
    v_tip_mesh = _make_lathe_mesh(
        "V_Copper_Tip_Full_Mesh",
        _make_ogive_profile(0.0190, 0.016, 0.036, 0.072),
        segments=36,
        axis="Z",
        closed_ends=False,
    )
    v_tip_full = bpy.data.objects.new("V_Copper_Tip_Full", v_tip_mesh)
    _set_material(v_tip_full, mat_copper)
    _link_subject(v_tip_full, subject_col)

    v_case_full_mesh = _make_lathe_mesh(
        "V_Brass_Case_Full_Mesh",
        _make_brass_case_profile(-0.062, 0.020, hollow_interior=False),
        segments=36,
        axis="Z",
        closed_ends=False,
    )
    v_case_full = bpy.data.objects.new("V_Brass_Case_Full", v_case_full_mesh)
    _set_material(v_case_full, mat_brass)
    _link_subject(v_case_full, subject_col)

    # Cutaway vertical bullet (copper jacket shell + inner lead core)
    v_tip_cut_mesh = _make_lathe_mesh(
        "V_Copper_Tip_Cut_Mesh",
        _make_ogive_profile(0.0190, 0.014, 0.036, 0.072),
        segments=36,
        axis="Z",
        closed_ends=False,
    )
    v_tip_cut = bpy.data.objects.new("V_Copper_Tip_Cut", v_tip_cut_mesh)
    _set_material(v_tip_cut, mat_copper)
    _link_subject(v_tip_cut, subject_col)
    _add_cutaway(v_tip_cut)

    v_lead_cut_mesh = _make_lathe_mesh(
        "V_Lead_Core_Cut_Mesh",
        _make_ogive_profile(0.0154, 0.015, 0.035, 0.066),
        segments=32,
        axis="Z",
        closed_ends=False,
    )
    v_lead_cut = bpy.data.objects.new("V_Lead_Core_Cut", v_lead_cut_mesh)
    _set_material(v_lead_cut, mat_lead)
    _link_subject(v_lead_cut, subject_col)
    _add_cutaway(v_lead_cut)

    # Cutaway vertical hollow brass case
    v_case_cut_mesh = _make_lathe_mesh(
        "V_Brass_Case_Cut_Mesh",
        _make_brass_case_profile(-0.062, 0.020, hollow_interior=True),
        segments=36,
        axis="Z",
        closed_ends=False,
    )
    v_case_cut = bpy.data.objects.new("V_Brass_Case_Cut", v_case_cut_mesh)
    _set_material(v_case_cut, mat_brass)
    _link_subject(v_case_cut, subject_col)
    _add_cutaway(v_case_cut)

    # Vertical powder charge pellets inside hollow cavity (origin at case base z=-0.046!)
    v_grain_pts: list[tuple[float, float, float]] = []
    for layer_idx in range(7):
        z_l = 0.002 + layer_idx * 0.0076
        for k in range(6):
            ang = 0.25 + (math.pi - 0.50) * (k / 5.0)
            rad = 0.004 + (0.0085 if (layer_idx + k) % 2 == 0 else 0.0035)
            v_grain_pts.append((rad * math.cos(ang), abs(rad * math.sin(ang)) + 0.002, z_l))
    v_powder_obj = bpy.data.objects.new(
        "V_Powder_Charge",
        _make_powder_grains_mesh("V_Powder_Charge_Mesh", v_grain_pts, radius=0.0031),
    )
    v_powder_obj.location = (0.0, 0.0, -0.046)
    _set_material(v_powder_obj, mat_powder)
    _link_subject(v_powder_obj, subject_col)

    # Vertical primer cup + anvil seated at base (-0.062..-0.053)
    v_primer_mesh = _make_lathe_mesh(
        "V_Primer_Cup_Mesh",
        [
            (0.0, -0.0622),
            (0.0074, -0.0622),
            (0.0074, -0.0535),
            (0.0052, -0.0535),
            (0.0052, -0.0588),
            (0.0, -0.0588),
        ],
        segments=28,
        axis="Z",
        closed_ends=False,
    )
    v_primer = bpy.data.objects.new("V_Primer_Cup", v_primer_mesh)
    _set_material(v_primer, mat_crimson)
    _link_subject(v_primer, subject_col)
    _add_cutaway(v_primer)

    # b3 Funnel + Pouring stream of powder grains
    funnel_mesh = _make_lathe_mesh(
        "V_Powder_Funnel_Mesh",
        [
            (0.0045, 0.050),
            (0.0062, 0.050),
            (0.0235, 0.082),
            (0.0210, 0.082),
            (0.0045, 0.053),
            (0.0045, 0.050),
        ],
        segments=32,
        axis="Z",
        closed_ends=False,
    )
    v_funnel = bpy.data.objects.new("V_Powder_Funnel", funnel_mesh)
    _set_material(v_funnel, mat_steel)
    _link_subject(v_funnel, subject_col)

    pour_pts = [
        (0.0018 * math.sin(i * 1.9), 0.0035 + 0.0014 * math.cos(i * 1.4), 0.005 + i * 0.0052)
        for i in range(11)
    ]
    v_pour = bpy.data.objects.new(
        "V_Pour_Stream",
        _make_powder_grains_mesh("V_Pour_Stream_Mesh", pour_pts, radius=0.0024),
    )
    _set_material(v_pour, mat_powder)
    _link_subject(v_pour, subject_col)

    # ------------------------------------------------------------------
    # GROUP B: b4 Deflagration Mound & Cel Combustion Flame
    # ------------------------------------------------------------------
    dish_mesh = _make_lathe_mesh(
        "Deflagration_Dish_Mesh",
        [
            (0.0, -0.044),
            (0.068, -0.044),
            (0.072, -0.036),
            (0.064, -0.036),
            (0.060, -0.039),
            (0.0, -0.039),
        ],
        segments=36,
        axis="Z",
        closed_ends=False,
    )
    dish_obj = bpy.data.objects.new("Deflagration_Dish", dish_mesh)
    _set_material(dish_obj, mat_dark_steel)
    _link_subject(dish_obj, subject_col)

    mound_mesh = _make_lathe_mesh(
        "Deflagration_Mound_Mesh",
        [
            (0.0, -0.039),
            (0.052, -0.039),
            (0.042, -0.028),
            (0.028, -0.015),
            (0.013, -0.005),
            (0.0, -0.002),
        ],
        segments=28,
        axis="Z",
        closed_ends=False,
    )
    mound_obj = bpy.data.objects.new("Deflagration_Mound", mound_mesh)
    _set_material(mound_obj, mat_powder)
    _link_subject(mound_obj, subject_col)

    flame_b4 = bpy.data.objects.new(
        "Deflagration_Flame",
        _make_cel_flame_mesh(
            "Deflagration_Flame_Mesh",
            [
                (0.000, 0.000, 0.010, 0.016),
                (-0.014, 0.002, 0.005, 0.012),
                (0.015, -0.002, 0.007, 0.013),
                (-0.006, 0.003, 0.025, 0.011),
                (0.008, -0.002, 0.028, 0.010),
                (0.000, 0.000, 0.040, 0.008),
            ],
        ),
    )
    _set_material(flame_b4, mat_flame)
    _link_subject(flame_b4, subject_col)

    # ------------------------------------------------------------------
    # GROUP C: Horizontal Firing, Pressure, Bore, Rifling & Obturation (b6..b13)
    # Axis along +X, centered vertically at z = 0.000
    # ------------------------------------------------------------------
    h_case_cut_mesh = _make_lathe_mesh(
        "H_Brass_Case_Cut_Mesh",
        _make_brass_case_profile(-0.046, 0.014, r_base=0.0165, r_mouth=0.0158, wall=0.0024),
        segments=36,
        axis="X",
        closed_ends=False,
    )
    h_case_cut = bpy.data.objects.new("H_Brass_Case_Cut", h_case_cut_mesh)
    _set_material(h_case_cut, mat_brass)
    _link_subject(h_case_cut, subject_col)
    _add_cutaway(h_case_cut)

    h_primer_mesh = _make_lathe_mesh(
        "H_Primer_Cup_Mesh",
        [
            (0.0, -0.0462),
            (0.0064, -0.0462),
            (0.0064, -0.0390),
            (0.0044, -0.0390),
            (0.0044, -0.0432),
            (0.0, -0.0432),
        ],
        segments=28,
        axis="X",
        closed_ends=False,
    )
    h_primer = bpy.data.objects.new("H_Primer_Cup", h_primer_mesh)
    _set_material(h_primer, mat_crimson)
    _link_subject(h_primer, subject_col)
    _add_cutaway(h_primer)

    # Dimpled spark jet originating cleanly at the primer flash hole (-0.036, 0.003, 0.0)
    spark_b6 = bpy.data.objects.new(
        "Ignition_Spark",
        _make_cel_flame_mesh(
            "Ignition_Spark_Mesh",
            [
                (0.002, 0.000, 0.000, 0.0065),
                (0.011, 0.001, 0.004, 0.0075),
                (0.012, 0.001, -0.004, 0.0075),
                (0.020, 0.001, 0.000, 0.0090),
            ],
        ),
    )
    spark_b6.location = (-0.036, 0.003, 0.0)
    _set_material(spark_b6, mat_flame)
    _link_subject(spark_b6, subject_col)

    h_powder_pts: list[tuple[float, float, float]] = []
    for xi in range(6):
        px = -0.031 + xi * 0.0062
        for zi in range(-2, 3):
            pz = zi * 0.0042
            if pz * pz < 0.0115 * 0.0115:
                h_powder_pts.append((px, 0.004 + (0.002 if (xi + zi) % 2 == 0 else 0.005), pz))
    h_powder = bpy.data.objects.new(
        "H_Powder_Bed",
        _make_powder_grains_mesh("H_Powder_Bed_Mesh", h_powder_pts, radius=0.0024),
    )
    _set_material(h_powder, mat_powder)
    _link_subject(h_powder, subject_col)

    # Horizontal Copper Bullet (used in b6, b7, b8, b9, b10, b12, b13)
    h_bullet_mesh = _make_lathe_mesh(
        "H_Copper_Bullet_Mesh",
        _make_ogive_profile(0.0150, 0.008, 0.024, 0.052),
        segments=36,
        axis="X",
        closed_ends=False,
    )
    h_bullet = bpy.data.objects.new("H_Copper_Bullet", h_bullet_mesh)
    _set_material(h_bullet, mat_copper)
    _link_subject(h_bullet, subject_col)

    # b6 Cutaway Steel Breech Block + Stepped Firing Pin
    breech_block = _make_hollow_tube_obj(
        "Breech_Block_Cut",
        r_outer=0.029,
        r_inner=0.0055,
        x0=-0.088,
        x1=-0.047,
        mat=mat_steel,
        col=subject_col,
        axis="X",
    )
    _add_cutaway(breech_block)

    fpin_mesh = _make_lathe_mesh(
        "Firing_Pin_Mesh",
        [
            (0.0, -0.095),
            (0.0050, -0.095),
            (0.0050, -0.062),
            (0.0032, -0.060),
            (0.0032, -0.048),
            (0.0018, -0.0462),
            (0.0, -0.0460),
        ],
        segments=24,
        axis="X",
        closed_ends=False,
    )
    firing_pin = bpy.data.objects.new("Firing_Pin", fpin_mesh)
    _set_material(firing_pin, mat_crimson)
    _link_subject(firing_pin, subject_col)

    # b7 & b8 Cutaway Steel Barrel Bore
    barrel_bore = _make_hollow_tube_obj(
        "Barrel_Bore_Cut",
        r_outer=0.027,
        r_inner=0.0156,
        x0=-0.072,
        x1=0.078,
        mat=mat_steel,
        col=subject_col,
        axis="X",
    )
    _add_cutaway(barrel_bore)

    # b7 & b8 Expanding Gas Plume originating cleanly at rear of chamber (-0.040, 0.003, 0.0)
    gas_plume = bpy.data.objects.new(
        "Gas_Expansion",
        _make_cel_flame_mesh(
            "Gas_Expansion_Mesh",
            [
                (0.006, 0.000, 0.000, 0.0115),
                (0.018, 0.000, 0.004, 0.0115),
                (0.020, 0.000, -0.004, 0.0115),
                (0.034, 0.000, 0.002, 0.0125),
                (0.048, 0.000, -0.002, 0.0115),
            ],
        ),
    )
    gas_plume.location = (-0.040, 0.003, 0.0)
    _set_material(gas_plume, mat_flame)
    _link_subject(gas_plume, subject_col)

    # b7 True 3D Pressure Gauge (centered above barrel at z=+0.056)
    gauge_bezel = _make_hollow_tube_obj(
        "Pressure_Gauge_Bezel",
        r_outer=0.024,
        r_inner=0.020,
        x0=-0.008,
        x1=0.008,
        mat=mat_dark_steel,
        col=subject_col,
        axis="X",
    )
    gauge_bezel.rotation_euler = (0.0, 0.0, math.radians(90.0))
    gauge_bezel.location = (0.0, 0.0, 0.056)

    gauge_face = _make_cylinder_obj(
        "Pressure_Gauge_Face",
        radius=0.0202,
        length=0.009,
        center=(0.0, 0.002, 0.056),
        mat=mat_cream_dial,
        col=subject_col,
        axis="X",
    )
    gauge_face.rotation_euler = (0.0, 0.0, math.radians(90.0))

    # Danger zone arc segment on right side of gauge (origin at its own center!)
    danger_arc = _make_box_obj(
        "Pressure_Gauge_Danger",
        size=(0.0055, 0.004, 0.015),
        center=(0.0, 0.0, 0.0),
        mat=mat_crimson,
        col=subject_col,
        bevel=0.0005,
    )
    danger_arc.location = (0.0135, -0.0038, 0.060)
    danger_arc.rotation_euler = (0.0, math.radians(24.0), 0.0)

    # Gauge rotating 3D needle (pivots around its own origin at gauge center!)
    needle_mesh = _make_arrow_mesh(
        "Pressure_Gauge_Needle_Mesh",
        length=0.017,
        shaft_r=0.0014,
        head_r=0.0030,
        head_len=0.0045,
    )
    gauge_needle = bpy.data.objects.new("Pressure_Gauge_Needle", needle_mesh)
    gauge_needle.location = (0.0, -0.0055, 0.056)
    _set_material(gauge_needle, mat_crimson)
    _link_subject(gauge_needle, subject_col)

    # b9 Smoothbore Stub + 3D Wobble Trajectory Ribbon
    smooth_stub = _make_hollow_tube_obj(
        "Smooth_Barrel_Stub",
        r_outer=0.025,
        r_inner=0.0156,
        x0=-0.080,
        x1=-0.026,
        mat=mat_steel,
        col=subject_col,
        axis="X",
    )
    _add_cutaway(smooth_stub)

    wobble_trail = bpy.data.objects.new(
        "Wobble_Trail_3D",
        _make_helical_ribbon(
            "Wobble_Trail_Mesh",
            x0=-0.026,
            x1=0.058,
            radius=0.011,
            turns=1.1,
            width=0.0022,
            steps=32,
        ),
    )
    _set_material(wobble_trail, mat_crimson)
    _link_subject(wobble_trail, subject_col)

    # b10 Helical Rifling Barrel + Real 3D Twisted Rifling Lands + Spin Streamlines
    rifling_barrel = _make_hollow_tube_obj(
        "Barrel_Rifling_Cut",
        r_outer=0.027,
        r_inner=0.0156,
        x0=-0.082,
        x1=0.022,
        mat=mat_steel,
        col=subject_col,
        axis="X",
    )
    _add_cutaway(rifling_barrel)

    rifling_lands = bpy.data.objects.new(
        "Barrel_Rifling_Lands",
        _make_helical_rifling_lands(
            "Barrel_Rifling_Lands_Mesh",
            x0=-0.080,
            x1=0.020,
            r_bore=0.0156,
            n_lands=6,
            twist_turns=0.75,
        ),
    )
    _set_material(rifling_lands, mat_dark_steel)
    _link_subject(rifling_lands, subject_col)
    _add_cutaway(rifling_lands)

    spin_ribbon_a = bpy.data.objects.new(
        "Spin_Ribbon_A",
        _make_helical_ribbon(
            "Spin_Ribbon_A_Mesh",
            x0=0.018,
            x1=0.058,
            radius=0.0165,
            turns=1.7,
            phase=0.0,
            width=0.0024,
        ),
    )
    _set_material(spin_ribbon_a, mat_flame)
    _link_subject(spin_ribbon_a, subject_col)

    spin_ribbon_b = bpy.data.objects.new(
        "Spin_Ribbon_B",
        _make_helical_ribbon(
            "Spin_Ribbon_B_Mesh",
            x0=0.018,
            x1=0.058,
            radius=0.0165,
            turns=1.7,
            phase=math.pi,
            width=0.0024,
        ),
    )
    _set_material(spin_ribbon_b, mat_flame)
    _link_subject(spin_ribbon_b, subject_col)

    # ------------------------------------------------------------------
    # GROUP D: b11 (<1 ms) 3D Stopwatch + Stylized 3D Blinking Eye
    # ------------------------------------------------------------------
    sw_bezel = _make_hollow_tube_obj(
        "Stopwatch_Body",
        r_outer=0.032,
        r_inner=0.0265,
        x0=-0.010,
        x1=0.010,
        mat=mat_steel,
        col=subject_col,
        axis="X",
    )
    sw_bezel.rotation_euler = (0.0, 0.0, math.radians(90.0))
    sw_bezel.location = (-0.035, 0.0, 0.004)

    sw_face = _make_cylinder_obj(
        "Stopwatch_Face",
        radius=0.0268,
        length=0.011,
        center=(-0.035, 0.002, 0.004),
        mat=mat_cream_dial,
        col=subject_col,
        axis="X",
    )
    sw_face.rotation_euler = (0.0, 0.0, math.radians(90.0))

    _make_cylinder_obj(
        "Stopwatch_Crown",
        radius=0.0065,
        length=0.012,
        center=(-0.035, 0.0, 0.039),
        mat=mat_dark_steel,
        col=subject_col,
        axis="Z",
    )
    sw_hand_mesh = _make_arrow_mesh(
        "Stopwatch_Hand_Mesh", length=0.022, shaft_r=0.0016, head_r=0.0034, head_len=0.005
    )
    sw_hand = bpy.data.objects.new("Stopwatch_Hand", sw_hand_mesh)
    sw_hand.location = (-0.035, -0.0075, 0.004)
    _set_material(sw_hand, mat_crimson)
    _link_subject(sw_hand, subject_col)

    # 3D Stylized Eye at (+0.036, 0.0, 0.004)
    bm_eye = bmesh.new()
    bmesh.ops.create_uvsphere(bm_eye, u_segments=28, v_segments=18, radius=0.023)
    mesh_eye = bpy.data.meshes.new("Eye_Sclera_Mesh")
    bm_eye.to_mesh(mesh_eye)
    bm_eye.free()
    _set_smooth(mesh_eye, True)
    eye_sclera = bpy.data.objects.new("Eye_Sclera", mesh_eye)
    eye_sclera.location = (0.036, 0.0, 0.004)
    eye_sclera.scale = (1.15, 0.78, 0.88)
    _set_material(eye_sclera, mat_cream_dial)
    _link_subject(eye_sclera, subject_col)

    eye_iris = _make_cylinder_obj(
        "Eye_Iris",
        radius=0.0115,
        length=0.005,
        center=(0.036, -0.0165, 0.004),
        mat=mat_iris,
        col=subject_col,
        axis="X",
    )
    eye_iris.rotation_euler = (0.0, 0.0, math.radians(90.0))

    eye_pupil = _make_cylinder_obj(
        "Eye_Pupil",
        radius=0.0055,
        length=0.004,
        center=(0.036, -0.0185, 0.004),
        mat=mat_ink,
        col=subject_col,
        axis="X",
    )
    eye_pupil.rotation_euler = (0.0, 0.0, math.radians(90.0))

    # Eyelids (sleek curved eyelids sitting above/below iris, closing smoothly on blink)
    _make_box_obj(
        "Eye_Lid_Top",
        size=(0.048, 0.008, 0.009),
        center=(0.036, -0.017, 0.024),
        mat=mat_copper,
        col=subject_col,
        bevel=0.0028,
    )
    _make_box_obj(
        "Eye_Lid_Bottom",
        size=(0.048, 0.008, 0.008),
        center=(0.036, -0.017, -0.016),
        mat=mat_copper,
        col=subject_col,
        bevel=0.0028,
    )

    # ------------------------------------------------------------------
    # GROUP E: b12 & b13 Rearward Pressure Arrows + Chamber Seal / Obturation
    # ------------------------------------------------------------------
    chamber_wall = _make_hollow_tube_obj(
        "Chamber_Wall_Cut",
        r_outer=0.031,
        r_inner=0.0176,
        x0=-0.054,
        x1=0.064,
        mat=mat_steel,
        col=subject_col,
        axis="X",
    )
    _add_cutaway(chamber_wall)

    # Rearward & radial pressure arrows inside brass case (b12)
    bm_arr = bmesh.new()
    arrow_specs = [
        ((-0.014, 0.004, 0.000), (0.0, 0.0, math.pi)),  # Strong rearward arrow
        ((-0.022, 0.004, 0.002), (0.0, math.radians(-78.0), 0.0)),  # Radial up
        ((-0.022, 0.004, -0.002), (0.0, math.radians(78.0), 0.0)),  # Radial down
        ((-0.004, 0.004, 0.002), (0.0, math.radians(-82.0), 0.0)),  # Radial up front
        ((-0.004, 0.004, -0.002), (0.0, math.radians(82.0), 0.0)),  # Radial down front
    ]
    for pos, rot in arrow_specs:
        tmp_mesh = _make_arrow_mesh(
            "_tmp_arr", length=0.015, shaft_r=0.0020, head_r=0.0046, head_len=0.0055
        )
        tmp_bm = bmesh.new()
        tmp_bm.from_mesh(tmp_mesh)
        mat_xform = (
            Matrix.Translation(pos)
            @ Matrix.Rotation(rot[2], 4, "Z")
            @ Matrix.Rotation(rot[1], 4, "Y")
            @ Matrix.Rotation(rot[0], 4, "X")
        )
        bmesh.ops.transform(tmp_bm, matrix=mat_xform, verts=tmp_bm.verts)
        bpy.data.meshes.remove(tmp_mesh)
        # Merge into bm_arr
        m_tmp = bpy.data.meshes.new("_merge_tmp")
        tmp_bm.to_mesh(m_tmp)
        tmp_bm.free()
        bm_arr.from_mesh(m_tmp)
        bpy.data.meshes.remove(m_tmp)
    bmesh.ops.recalc_face_normals(bm_arr, faces=bm_arr.faces)
    arr_mesh = bpy.data.meshes.new("Pressure_Arrows_B12_Mesh")
    bm_arr.to_mesh(arr_mesh)
    bm_arr.free()
    arr_obj = bpy.data.objects.new("Pressure_Arrows_B12", arr_mesh)
    _set_material(arr_obj, mat_crimson)
    _link_subject(arr_obj, subject_col)

    # b13 Obturation radial seal glow rings between brass outer wall and steel chamber
    seal_ring = _make_hollow_tube_obj(
        "Obturation_Seal_Glow",
        r_outer=0.0175,
        r_inner=0.0160,
        x0=-0.036,
        x1=0.010,
        mat=mat_flame,
        col=subject_col,
        axis="X",
    )
    _add_cutaway(seal_ring)

    # ------------------------------------------------------------------
    # GROUP F: b14, b15, b16 True 3D Short-Recoil Slide, Tilting Barrel,
    # Extractor, Ejector, Magazine, Feed Ramp & Lower Guide-Rod Helical Spring!
    # ------------------------------------------------------------------
    slide_obj = bpy.data.objects.new(
        "Slide_Assembly", _make_pistol_slide_mesh("Slide_Assembly_Mesh")
    )
    _set_material(slide_obj, mat_steel)
    _link_subject(slide_obj, subject_col)
    _add_cutaway(slide_obj)

    tilt_barrel = bpy.data.objects.new(
        "Tilting_Barrel",
        _make_tilting_barrel_mesh("Tilting_Barrel_Mesh", include_feed_ramp=False),
    )
    tilt_barrel.location = (0.068, 0.0, 0.010)
    _set_material(tilt_barrel, mat_dark_steel)
    _link_subject(tilt_barrel, subject_col)
    _add_cutaway(tilt_barrel)

    feed_barrel = bpy.data.objects.new(
        "Barrel_With_FeedRamp",
        _make_tilting_barrel_mesh("Barrel_With_FeedRamp_Mesh", include_feed_ramp=True),
    )
    feed_barrel.location = (0.068, 0.0, 0.010)
    _set_material(feed_barrel, mat_dark_steel)
    _link_subject(feed_barrel, subject_col)
    _add_cutaway(feed_barrel)

    # Lower receiver frame + locking block (underneath slide, z in [-0.032, -0.005])
    receiver_frame = _make_box_obj(
        "Receiver_Frame",
        size=(0.146, 0.028, 0.022),
        center=(0.001, 0.006, -0.021),
        mat=mat_dark_steel,
        col=subject_col,
        bevel=0.0015,
    )
    _add_cutaway(receiver_frame)

    # Stationary Locking Block engaging lower barrel cam lug (crimson accent for visibility)
    _make_box_obj(
        "Locking_Block",
        size=(0.018, 0.014, 0.011),
        center=(-0.010, 0.005, -0.012),
        mat=mat_crimson,
        col=subject_col,
        bevel=0.001,
    )

    # Chambered 3D Brass Case for b14 & b15 (sized cleanly for tilting barrel inner R = 0.0085)
    b14_case_mesh = _make_lathe_mesh(
        "Chambered_Brass_Case_Mesh",
        _make_brass_case_profile(
            -0.022, 0.010, r_base=0.0080, r_mouth=0.0076, wall=0.0014, hollow_interior=False
        ),
        segments=28,
        axis="X",
        closed_ends=False,
    )
    b14_case = bpy.data.objects.new("Chambered_Brass_Case", b14_case_mesh)
    b14_case.location = (0.0, 0.0, 0.010)
    _set_material(b14_case, mat_brass)
    _link_subject(b14_case, subject_col)

    # b15 Extractor Claw (hooked onto brass rim) + Ejector Bar
    _make_box_obj(
        "Extractor_Claw",
        size=(0.022, 0.006, 0.005),
        center=(-0.030, -0.002, 0.0175),
        mat=mat_crimson,
        col=subject_col,
        bevel=0.0008,
    )
    _make_box_obj(
        "Ejector_Bar",
        size=(0.016, 0.006, 0.006),
        center=(-0.048, 0.004, 0.006),
        mat=mat_copper,
        col=subject_col,
        bevel=0.0008,
    )

    # b16 Lower Guide-Rod Channel + Parametric Geometry Nodes Helical Recoil Spring!
    # Strictly at x in [+0.004, +0.064], z = -0.014 (beneath barrel, forward of magazine)
    _make_cylinder_obj(
        "Lower_Guide_Rod",
        radius=0.0028,
        length=0.064,
        center=(0.034, 0.000, -0.014),
        mat=mat_dark_steel,
        col=subject_col,
        axis="X",
        segments=20,
    )
    # Dedicated steel floor rail framing the lower spring channel
    _make_box_obj(
        "Spring_Channel_Housing",
        size=(0.068, 0.018, 0.006),
        center=(0.034, 0.004, -0.025),
        mat=mat_steel,
        col=subject_col,
        bevel=0.0008,
    )

    # Bright steel cel shader for helical recoil spring so coils pop sharply inside lower channel
    mat_spring_steel = build_cel_toon_material(
        bpy,
        "Mat_Spring_Steel",
        shadow_rgb=_rgb("#5E7791"),
        mid_rgb=_rgb("#A6C0D8"),
        highlight_rgb=_rgb("#DFEEFC"),
    )
    # Parametric Geometry Nodes Helical Recoil Spring (Geo_CoilSpring -> CurveSpiral)
    spring_tree = bpy.data.node_groups.get("Geo_CoilSpring")
    if spring_tree is None:
        spring_tree = build_parametric_coil_spring_geonodes(bpy, "Geo_CoilSpring")
    spring_mesh = bpy.data.meshes.new("Recoil_Spring_Mesh")
    recoil_spring = bpy.data.objects.new("Recoil_Spring", spring_mesh)
    # Place spring base at x=+0.004, z=-0.014; rotate +90deg around Y so +Z spiral grows along +X!
    recoil_spring.location = (0.004, 0.000, -0.014)
    recoil_spring.rotation_euler = (0.0, math.radians(90.0), 0.0)
    _set_material(recoil_spring, mat_spring_steel)
    _link_subject(recoil_spring, subject_col)
    spring_mod = recoil_spring.modifiers.new(name="CoilSpring", type="NODES")
    spring_mod.node_group = spring_tree
    # Configure exact non-clipping coil dimensions via Blender 4.3+ interface socket identifiers
    socket_defaults = {
        "Turns": 6.5,
        "StartRadius": 0.0065,
        "Height": 0.058,
        "WireRadius": 0.0014,
        "Material": mat_spring_steel,
    }
    def _set_geonodes_input(mod: Any, ident: str, val: Any) -> None:
        props = getattr(mod, "properties", None)
        inputs_rna = getattr(props, "inputs", None) if props is not None else None
        sock_rna = getattr(inputs_rna, ident, None) if inputs_rna is not None else None
        if sock_rna is not None and hasattr(sock_rna, "value"):
            sock_rna.value = val
            return
        with contextlib.suppress(KeyError, TypeError):
            mod[ident] = val

    if hasattr(spring_tree, "interface") and hasattr(spring_tree.interface, "items_tree"):
        for item in spring_tree.interface.items_tree:
            if getattr(item, "in_out", "") == "INPUT" and item.name in socket_defaults:
                _set_geonodes_input(spring_mod, item.identifier, socket_defaults[item.name])

    # b16 Cutaway Magazine Well (strictly behind spring channel: x in [-0.062, -0.018])
    mag_well = _make_box_obj(
        "Magazine_Well_Cut",
        size=(0.044, 0.022, 0.056),
        center=(-0.040, 0.004, -0.032),
        mat=mat_dark_steel,
        col=subject_col,
        bevel=0.0012,
    )
    _add_cutaway(mag_well)

    # Stacked spare rounds inside magazine + active Feed_Cartridge (brass + copper tip)
    def _make_complete_mini_cartridge(
        name: str, loc: tuple[float, float, float], pitch_deg: float
    ) -> Any:
        c_mesh = _make_lathe_mesh(
            f"{name}_Case_Mesh",
            _make_brass_case_profile(
                -0.016, 0.010, r_base=0.0076, r_mouth=0.0073, wall=0.0013, hollow_interior=False
            ),
            segments=24,
            axis="X",
            closed_ends=False,
        )
        t_mesh = _make_lathe_mesh(
            f"{name}_Tip_Mesh",
            _make_ogive_profile(0.0070, 0.009, 0.016, 0.026),
            segments=24,
            axis="X",
            closed_ends=False,
        )
        case_obj = bpy.data.objects.new(name, c_mesh)
        case_obj.location = loc
        case_obj.rotation_euler = (0.0, math.radians(pitch_deg), 0.0)
        _set_material(case_obj, mat_brass)
        _link_subject(case_obj, subject_col)

        tip_obj = bpy.data.objects.new(f"{name}_Tip", t_mesh)
        tip_obj.parent = case_obj
        _set_material(tip_obj, mat_copper)
        _link_subject(tip_obj, subject_col)
        return case_obj

    _make_complete_mini_cartridge("Mag_Round_Lower", (-0.040, 0.002, -0.042), -8.0)
    _make_complete_mini_cartridge("Mag_Round_Mid", (-0.039, 0.002, -0.025), -8.0)
    _make_complete_mini_cartridge("Feed_Cartridge", (-0.038, 0.000, -0.009), -12.0)

    out_path = Path(output_blend).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_path))
    return out_path


def _parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    args_list = list(sys.argv[1:] if argv is None else argv)
    if "--" in args_list:
        args_list = args_list[args_list.index("--") + 1 :]
    parser = argparse.ArgumentParser(description="Build 3D 9mm Parabellum cutaway assembly .blend")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args(args_list)


def main(argv: list[str] | None = None) -> int:
    if bpy is None:
        raise RuntimeError("Blender runtime ('bpy') is required to run build_assembly_3d.py")
    ns = _parse_cli_args(argv)
    build_cartridge_9mm_assembly(ns.output)
    return 0


if __name__ == "__main__":  # pragma: no cover - Blender CLI entry
    raise SystemExit(main())
