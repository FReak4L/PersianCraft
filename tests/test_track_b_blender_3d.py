"""Domain 7 (Track B2) TDD tests for Blender 4.3-5.3 cutaway rig, renderer & 9mm parity."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import re
import subprocess
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from scripts.blender_cutaway.build_cutaway_studio_master import (
    _parse_cli_args as parse_master_cli_args,
)
from scripts.blender_cutaway.build_cutaway_studio_master import (
    apply_cutaway_boolean,
    build_cel_toon_material,
    build_cutaway_hatch_material,
    build_studio_master,
    configure_studio_scene,
    create_lineart_grease_pencil,
    hex_to_linear_rgba,
    is_mesh_watertight,
    resolve_boolean_solver,
)
from scripts.blender_cutaway.render_cutaway_manifest import (
    _iter_fcurves,
    _set_keyframe_interpolation,
    render_manifest,
)
from tests.test_blender_cutaway_scripts import (
    _FakeNode,
    _FakeNodeTree,
    _FakeObject,
    _FakeSocket,
    _make_fake_bpy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PROTO_DIR = REPO_ROOT / "projects" / "cartridge_9mm_parabellum"
ASSEMBLY_SCRIPT = PROTO_DIR / "build_assembly_3d.py"


class _StrictNamedSocketCollection(dict[str, _FakeSocket]):
    """Rejects integer indexing so tests prove named-socket-only access."""

    def __getitem__(self, key: Any) -> _FakeSocket:
        if isinstance(key, int):
            raise TypeError(f"Numeric socket index {key!r} is forbidden; use named sockets")
        if key not in self:
            self[key] = _FakeSocket(str(key))
        return super().__getitem__(key)


class _StrictNamedNode(_FakeNode):
    def __init__(self, node_type: str) -> None:
        super().__init__(node_type)
        self.inputs = _StrictNamedSocketCollection()  # type: ignore[assignment]
        self.outputs = _StrictNamedSocketCollection()  # type: ignore[assignment]


class _StrictNamedNodes(list[_StrictNamedNode]):
    def new(self, node_type: str) -> _StrictNamedNode:
        node = _StrictNamedNode(node_type)
        self.append(node)
        return node

    def get(self, _name: str) -> _StrictNamedNode | None:
        return None


def _cube_verts_faces() -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int, int]]]:
    verts = [
        (-1.0, -1.0, -1.0),
        (1.0, -1.0, -1.0),
        (1.0, 1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
    ]
    faces = [
        (0, 3, 2, 1),
        (4, 5, 6, 7),
        (0, 1, 5, 4),
        (1, 2, 6, 5),
        (2, 3, 7, 6),
        (3, 0, 4, 7),
    ]
    return verts, faces


def _load_assembly_module() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("_test_build_assembly_3d", ASSEMBLY_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_world_config_drops_deprecated_use_nodes_gate() -> None:
    # Blender 5.0+ world without a `use_nodes` attribute at all still configures Background.
    fake_bpy = _make_fake_bpy((5, 0, 0), use_v3_attr=True)
    bg_node = _StrictNamedNode("ShaderNodeBackground")
    world_tree = _FakeNodeTree()
    world_tree.nodes.get = lambda k: bg_node if k == "Background" else None  # type: ignore[method-assign]
    fake_bpy.context.scene.world = SimpleNamespace(node_tree=world_tree)

    configure_studio_scene(fake_bpy)
    assert bg_node.inputs["Color"].default_value == hex_to_linear_rgba("#EFE7D8")
    assert math.isclose(bg_node.inputs["Strength"].default_value, 0.22)

    # World with `use_nodes=False` and valid `node_tree` is NOT gated by deprecated `use_nodes`.
    bg_node2 = _StrictNamedNode("ShaderNodeBackground")
    world_tree2 = _FakeNodeTree()
    world_tree2.nodes.get = lambda k: bg_node2 if k == "Background" else None  # type: ignore[method-assign]
    fake_bpy.context.scene.world = SimpleNamespace(use_nodes=False, node_tree=world_tree2)

    configure_studio_scene(fake_bpy)
    assert bg_node2.inputs["Color"].default_value == hex_to_linear_rgba("#EFE7D8")
    assert math.isclose(bg_node2.inputs["Strength"].default_value, 0.22)

    # World with `node_tree=None` guards cleanly without writing deprecated `use_nodes = True`.
    class _ReadOnlyWorld:
        node_tree = None

        def __setattr__(self, name: str, value: Any) -> None:
            raise AssertionError(f"Should not mutate world.{name} = {value!r}")

    fake_bpy.context.scene.world = _ReadOnlyWorld()
    configure_studio_scene(fake_bpy)


def test_slotted_action_fcurve_interpolation_uses_channelbag_and_isolates_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    kp_a = SimpleNamespace(co=(5.0, 1.0), interpolation="BEZIER")
    kp_b = SimpleNamespace(co=(5.0, 2.0), interpolation="BEZIER")
    fc_a = SimpleNamespace(data_path="location", keyframe_points=[kp_a])
    fc_b = SimpleNamespace(data_path="location", keyframe_points=[kp_b])

    slot_a = SimpleNamespace(handle=101, name="SlotA")
    slot_b = SimpleNamespace(handle=202, name="SlotB")
    bag_a = SimpleNamespace(slot=slot_a, slot_handle=101, fcurves=[fc_a])
    bag_b = SimpleNamespace(slot=slot_b, slot_handle=202, fcurves=[fc_b])
    shared_action = SimpleNamespace(
        # Blender 4.4 legacy compat attribute only points to slot 0 (bag_b here to catch bugs!)
        fcurves=[fc_b],
        layers=[SimpleNamespace(strips=[SimpleNamespace(channelbags=[bag_b, bag_a])])],
    )

    calls: list[tuple[Any, Any]] = []

    def _fake_action_get_channelbag(action: Any, slot: Any) -> Any:
        calls.append((action, slot))
        if slot is slot_a:
            return bag_a
        if slot is slot_b:
            return bag_b
        return None

    fake_anim_utils = types.ModuleType("bpy_extras.anim_utils")
    fake_anim_utils.action_get_channelbag_for_slot = _fake_action_get_channelbag  # type: ignore[attr-defined]
    fake_bpy_extras = types.ModuleType("bpy_extras")
    fake_bpy_extras.anim_utils = fake_anim_utils  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "bpy_extras", fake_bpy_extras)
    monkeypatch.setitem(sys.modules, "bpy_extras.anim_utils", fake_anim_utils)

    obj_a = SimpleNamespace(
        animation_data=SimpleNamespace(action=shared_action, action_slot=slot_a)
    )
    _set_keyframe_interpolation(obj_a, data_path="location", frame=5, interpolation="CONSTANT")

    assert calls == [(shared_action, slot_a)]
    assert kp_a.interpolation == "CONSTANT"
    assert kp_b.interpolation == "BEZIER"

    # Blender 5.0+ slotted action with unbound action_slot=None must NOT mutate unrelated slots!
    kp_other = SimpleNamespace(co=(5.0, 3.0), interpolation="BEZIER")
    fc_other = SimpleNamespace(data_path="location", keyframe_points=[kp_other])
    bag_other = SimpleNamespace(slot_handle=303, fcurves=[fc_other])
    action_5_0 = SimpleNamespace(
        layers=[SimpleNamespace(strips=[SimpleNamespace(channelbags=[bag_other])])]
    )
    unbound_obj = SimpleNamespace(
        animation_data=SimpleNamespace(action=action_5_0, action_slot=None)
    )
    _set_keyframe_interpolation(unbound_obj, data_path="location", frame=5, interpolation="LINEAR")
    assert kp_other.interpolation == "BEZIER"

    # Legacy Blender <4.4 fallback (no bpy_extras.anim_utils, no action_slot, uses action.fcurves)
    monkeypatch.delitem(sys.modules, "bpy_extras.anim_utils", raising=False)
    monkeypatch.delitem(sys.modules, "bpy_extras", raising=False)
    kp_legacy = SimpleNamespace(co=(3.0, 0.0), interpolation="BEZIER")
    legacy_obj = SimpleNamespace(
        animation_data=SimpleNamespace(
            action=SimpleNamespace(
                fcurves=[SimpleNamespace(data_path="location", keyframe_points=[kp_legacy])]
            )
        )
    )
    _set_keyframe_interpolation(legacy_obj, data_path="location", frame=3, interpolation="LINEAR")
    assert kp_legacy.interpolation == "LINEAR"


def test_studio_rim_light_track_to_and_selective_eevee_shadows_defaults(tmp_path: Path) -> None:
    fake_bpy = _make_fake_bpy((5, 0, 0), use_v3_attr=True)
    fake_bpy.context.scene.eevee.use_shadows = False
    fake_bpy.context.scene.eevee.use_raytracing = True
    scene = configure_studio_scene(fake_bpy)
    assert scene.eevee.use_shadows is True
    assert scene.eevee.use_raytracing is False

    fake_bpy2 = _make_fake_bpy((5, 0, 0), use_v3_attr=True)
    fake_bpy2.context.scene.eevee.use_shadows = False
    fake_bpy2.context.scene.eevee.use_raytracing = True
    build_studio_master(fake_bpy2, tmp_path / "studio_defaults.blend")
    assert fake_bpy2.context.scene.eevee.use_shadows is True
    assert fake_bpy2.context.scene.eevee.use_raytracing is False

    # Opt-out case: start with shadows enabled and verify build_studio_master disables them
    fake_bpy_optout = _make_fake_bpy((5, 0, 0), use_v3_attr=True)
    fake_bpy_optout.context.scene.eevee.use_shadows = True
    build_studio_master(
        fake_bpy_optout,
        tmp_path / "studio_no_shadows.blend",
        use_shadows=False,
    )
    assert fake_bpy_optout.context.scene.eevee.use_shadows is False
    assert fake_bpy_optout.context.scene.eevee.use_raytracing is False

    rim_obj = fake_bpy2.data.objects["Studio_Rim_Light"]
    target_obj = fake_bpy2.data.objects["Camera_Target"]
    track_constraints = [c for c in rim_obj.constraints if c.type == "TRACK_TO"]
    assert len(track_constraints) == 1
    assert track_constraints[0].target is target_obj
    assert track_constraints[0].track_axis == "TRACK_NEGATIVE_Z"
    assert track_constraints[0].up_axis == "UP_Y"

    assert parse_master_cli_args([]).use_shadows is True
    assert parse_master_cli_args(["--use-shadows"]).use_shadows is True
    assert parse_master_cli_args(["--no-shadows"]).use_shadows is False
    assert parse_master_cli_args(["--no-use-shadows"]).use_shadows is False


def test_cel_toon_explicit_emission_and_hatch_named_sockets() -> None:
    fake_bpy = _make_fake_bpy((5, 0, 0), use_v3_attr=True)

    # Replace material node tree nodes with strict named-socket-only nodes to catch numeric indices
    def _make_strict_mat(name: str) -> Any:
        tree = _FakeNodeTree()
        tree.nodes = _StrictNamedNodes()  # type: ignore[assignment]
        return SimpleNamespace(name=name, use_nodes=False, node_tree=tree)

    fake_bpy.data.materials._factory = _make_strict_mat

    cel_mat = build_cel_toon_material(
        fake_bpy,
        "Mat_Cel_Strict",
        shadow_rgb=(0.1, 0.1, 0.1),
        mid_rgb=(0.4, 0.4, 0.4),
        highlight_rgb=(0.9, 0.9, 0.9),
    )
    node_types = [n.bl_idname for n in cel_mat.node_tree.nodes]
    assert node_types == [
        "ShaderNodeBsdfDiffuse",
        "ShaderNodeShaderToRGB",
        "ShaderNodeValToRGB",
        "ShaderNodeEmission",
        "ShaderNodeOutputMaterial",
    ]
    ramp_node = cel_mat.node_tree.nodes[2]
    emit_node = cel_mat.node_tree.nodes[3]
    out_node = cel_mat.node_tree.nodes[4]
    assert math.isclose(emit_node.inputs["Strength"].default_value, 1.0)
    assert (ramp_node.outputs["Color"], emit_node.inputs["Color"]) in cel_mat.node_tree.links
    assert (emit_node.outputs["Emission"], out_node.inputs["Surface"]) in cel_mat.node_tree.links

    hatch_mat = build_cutaway_hatch_material(fake_bpy, "Mat_Hatch_Strict")
    mapping_node = next(n for n in hatch_mat.node_tree.nodes if n.bl_idname == "ShaderNodeMapping")
    wave_node = next(n for n in hatch_mat.node_tree.nodes if n.bl_idname == "ShaderNodeTexWave")
    hatch_emit = next(n for n in hatch_mat.node_tree.nodes if n.bl_idname == "ShaderNodeEmission")
    assert math.isclose(mapping_node.inputs["Rotation"].default_value[2], math.radians(45.0))
    assert mapping_node.inputs["Scale"].default_value == (24.0, 24.0, 24.0)
    assert math.isclose(wave_node.inputs["Scale"].default_value, 8.0)
    assert math.isclose(hatch_emit.inputs["Strength"].default_value, 1.0)


def test_lineart_zero_dep_screen_space_thickness_geonodes() -> None:
    fake_bpy = _make_fake_bpy((5, 0, 0), use_v3_attr=True)
    cam_obj = _FakeObject("Rig_Camera")
    gp_obj = create_lineart_grease_pencil(fake_bpy, None, cam_obj, stroke_radius=0.0028)

    # modifiers[0] remains LineArt, modifiers[1] is self-contained Geometry Nodes thickness scaler
    assert len(gp_obj.modifiers) >= 2
    assert gp_obj.modifiers[0].name == "LineArt"
    assert gp_obj.modifiers[0].type == "LINEART"

    ss_mod = gp_obj.modifiers[1]
    assert ss_mod.type == "NODES"
    tree = ss_mod.node_group
    assert tree is not None
    assert tree.tree_type == "GeometryNodeTree"

    nodes_by_type = {n.bl_idname: n for n in tree.nodes}
    expected_nodes = {
        "NodeGroupInput",
        "GeometryNodeInputActiveCamera",
        "GeometryNodeObjectInfo",
        "GeometryNodeInputPosition",
        "ShaderNodeVectorMath",
        "ShaderNodeMath",
        "GeometryNodeSetCurveRadius",
        "NodeGroupOutput",
    }
    assert expected_nodes <= set(nodes_by_type)

    vec_math = nodes_by_type["ShaderNodeVectorMath"]
    scalar_math = nodes_by_type["ShaderNodeMath"]
    assert getattr(vec_math, "operation", None) == "DISTANCE"
    assert getattr(scalar_math, "operation", None) == "MULTIPLY"
    # Live Blender 4.5.9 LTS calibration: LineArt halves radius -> (0.0028 * 0.5) / 0.45 = 0.003111
    assert math.isclose(
        float(scalar_math.inputs[1].default_value),
        round((0.0028 * 0.5) / 0.45, 6),
        rel_tol=1e-6,
    )

    g_in = nodes_by_type["NodeGroupInput"]
    active_cam = nodes_by_type["GeometryNodeInputActiveCamera"]
    obj_info = nodes_by_type["GeometryNodeObjectInfo"]
    pos_node = nodes_by_type["GeometryNodeInputPosition"]
    set_rad = nodes_by_type["GeometryNodeSetCurveRadius"]
    g_out = nodes_by_type["NodeGroupOutput"]

    links = tree.links
    assert (active_cam.outputs["Active Camera"], obj_info.inputs["Object"]) in links
    assert (obj_info.outputs["Location"], vec_math.inputs[0]) in links
    assert (pos_node.outputs["Position"], vec_math.inputs[1]) in links
    assert (vec_math.outputs["Value"], scalar_math.inputs[0]) in links
    assert (g_in.outputs["Geometry"], set_rad.inputs["Curve"]) in links
    assert (scalar_math.outputs["Value"], set_rad.inputs["Radius"]) in links
    assert (set_rad.outputs["Curve"], g_out.inputs["Geometry"]) in links

    # Re-running create_lineart_grease_pencil reuses Geo_ScreenSpaceLineArtThickness by name
    gp_obj2 = create_lineart_grease_pencil(fake_bpy, None, cam_obj, stroke_radius=0.0028)
    assert gp_obj2.modifiers[1].node_group is tree
    assert list(fake_bpy.data.node_groups.keys()).count("Geo_ScreenSpaceLineArtThickness") == 1


def test_bmesh_dihedral_sharp_edges_on_9mm_assembly(monkeypatch: pytest.MonkeyPatch) -> None:
    src = ASSEMBLY_SCRIPT.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(ASSEMBLY_SCRIPT))
    assert not any(
        isinstance(node, ast.Attribute) and node.attr == "use_auto_smooth"
        for node in ast.walk(tree)
    )

    mod = _load_assembly_module()

    class _FakeBMEdge:
        def __init__(self, angle_deg: float, n_faces: int = 2) -> None:
            self._angle = math.radians(angle_deg)
            self.link_faces = [object()] * n_faces
            self.smooth = True

        def calc_face_angle(self, fallback: float = 0.0) -> float:
            return self._angle if len(self.link_faces) == 2 else fallback

    class _FakeBMFace:
        def __init__(self) -> None:
            self.smooth = False

    class _FakeBMesh:
        def __init__(self) -> None:
            self.faces = [_FakeBMFace(), _FakeBMFace()]
            self.edges = [
                _FakeBMEdge(10.0, 2),  # smooth curved lathe cylinder wall
                _FakeBMEdge(34.9, 2),  # strictly below 35 deg -> smooth
                _FakeBMEdge(35.0, 2),  # at 35 deg threshold -> sharp
                _FakeBMEdge(90.0, 2),  # machined rim / extractor groove -> sharp
                _FakeBMEdge(0.0, 1),  # boundary edge -> sharp
            ]
            self.normals_updated = False
            self.to_mesh_called = False
            self.freed = False

        def normal_update(self) -> None:
            self.normals_updated = True

        def from_mesh(self, _mesh: Any) -> None:
            pass

        def to_mesh(self, mesh: Any) -> None:
            self.to_mesh_called = True
            mesh._bm_snapshot = self

        def free(self) -> None:
            self.freed = True

    created_bm = _FakeBMesh()
    fake_bmesh_mod = SimpleNamespace(new=lambda: created_bm)
    monkeypatch.setattr(mod, "bmesh", fake_bmesh_mod)

    fake_mesh = SimpleNamespace(polygons=[], _bm_snapshot=None)
    mod._set_smooth(fake_mesh, True)

    assert created_bm.normals_updated is True
    assert created_bm.to_mesh_called is True
    assert created_bm.freed is True
    assert all(f.smooth is True for f in created_bm.faces)
    assert [e.smooth for e in created_bm.edges] == [True, True, False, False, False]


def test_auto_attach_cutaway_boolean_on_glb_and_obj_with_watertight_solver(
    tmp_path: Path,
) -> None:
    assert resolve_boolean_solver((5, 0, 0), is_watertight=True) == "MANIFOLD"
    assert resolve_boolean_solver((5, 0, 0), is_watertight=False) == "EXACT"
    assert resolve_boolean_solver((4, 3, 2), is_watertight=True) == "EXACT"

    fake_bpy = _make_fake_bpy((5, 0, 0), use_v3_attr=True)
    fake_bpy.data.collections.new("Subject_Assembly")
    cam = fake_bpy.data.objects.new("Rig_Camera", fake_bpy.data.cameras.new("Rig_Camera"))
    fake_bpy.context.scene.camera = cam
    cutter = fake_bpy.data.objects.new("Cutaway_Cutter", fake_bpy.data.meshes.new("Cutaway_Cutter"))
    hatch_mat = build_cutaway_hatch_material(fake_bpy, "Mat_Cutaway_Hatch")

    verts, closed_faces = _cube_verts_faces()
    open_faces = closed_faces[:-1]  # missing top lid -> boundary edges -> non-watertight!

    watertight_mesh = fake_bpy.data.meshes.new("Watertight_Mesh")
    watertight_mesh.from_pydata(verts, [], closed_faces)
    open_mesh = fake_bpy.data.meshes.new("Open_Mesh")
    open_mesh.from_pydata(verts, [], open_faces)

    # Direct apply_cutaway_boolean solver selection on watertight vs non-watertight meshes
    wt_obj = _FakeObject("WT", watertight_mesh)
    op_obj = _FakeObject("OP", open_mesh)
    assert apply_cutaway_boolean(fake_bpy, wt_obj, cutter, hatch_material=hatch_mat).solver == (
        "MANIFOLD"
    )
    assert apply_cutaway_boolean(fake_bpy, op_obj, cutter, hatch_material=hatch_mat).solver == (
        "EXACT"
    )

    # End-to-end render_manifest import of .glb and .obj auto-attaches CutawayBoolean to meshes only
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "part.glb").write_bytes(b"glTF")
    (tmp_path / "models" / "shell.obj").write_bytes(b"o Shell\n")

    def _imp_glb(*, filepath: str) -> None:
        m_wt = fake_bpy.data.meshes.new("GLB_Solid_Mesh")
        m_wt.from_pydata(verts, [], closed_faces)
        obj_wt = fake_bpy.data.objects.new("GLB_Solid", m_wt)
        obj_wt.type = "MESH"

        m_op = fake_bpy.data.meshes.new("GLB_Open_Mesh")
        m_op.from_pydata(verts, [], open_faces)
        obj_op = fake_bpy.data.objects.new("GLB_Open", m_op)
        obj_op.type = "MESH"

        root_empty = fake_bpy.data.objects.new("GLB_Root", None)
        root_empty.type = "EMPTY"

    def _imp_obj(*, filepath: str) -> None:
        m_obj = fake_bpy.data.meshes.new("OBJ_Solid_Mesh")
        m_obj.from_pydata(verts, [], closed_faces)
        o_wt = fake_bpy.data.objects.new("OBJ_Solid", m_obj)
        o_wt.type = "MESH"

    fake_bpy.ops.import_scene = SimpleNamespace(gltf=_imp_glb)
    fake_bpy.ops.wm.obj_import = _imp_obj

    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "subject_id": "auto_cutaway_demo",
                "fps": 30,
                "resolution": [1080, 1920],
                "shots": [
                    {"id": "s1", "duration_s": 0.1, "asset_path": "models/part.glb"},
                    {"id": "s2", "duration_s": 0.1, "asset_path": "models/shell.obj"},
                ],
            }
        ),
        encoding="utf-8",
    )

    render_manifest(fake_bpy, manifest_path, output_dir=tmp_path / "out", run_ffmpeg=False)

    glb_solid_mods = [
        m for m in fake_bpy.data.objects["GLB_Solid"].modifiers if m.type == "BOOLEAN"
    ]
    glb_open_mods = [
        m for m in fake_bpy.data.objects["GLB_Open"].modifiers if m.type == "BOOLEAN"
    ]
    obj_solid_mods = [
        m for m in fake_bpy.data.objects["OBJ_Solid"].modifiers if m.type == "BOOLEAN"
    ]
    empty_mods = [
        m for m in fake_bpy.data.objects["GLB_Root"].modifiers if m.type == "BOOLEAN"
    ]

    assert len(glb_solid_mods) == 1
    assert glb_solid_mods[0].object is cutter
    assert glb_solid_mods[0].operation == "DIFFERENCE"
    assert glb_solid_mods[0].material_mode == "TRANSFER"
    assert glb_solid_mods[0].solver == "MANIFOLD"

    assert len(glb_open_mods) == 1
    assert glb_open_mods[0].solver == "EXACT"

    assert len(obj_solid_mods) == 1
    assert obj_solid_mods[0].solver == "MANIFOLD"

    assert empty_mods == []


def test_unified_asset_scoped_lookup_across_all_shot_features(tmp_path: Path) -> None:
    fake_bpy = _make_fake_bpy((5, 0, 0), use_v3_attr=True)
    fake_bpy.data.collections.new("Subject_Assembly")
    cam = fake_bpy.data.objects.new("Rig_Camera", fake_bpy.data.cameras.new("Rig_Camera"))
    fake_bpy.context.scene.camera = cam
    fake_bpy.data.objects.new("Cutaway_Cutter")

    (tmp_path / "assets").mkdir()
    (tmp_path / "assets" / "a.glb").write_bytes(b"a")
    (tmp_path / "assets" / "b.glb").write_bytes(b"b")

    class _Mat4:
        def __init__(self, tx: float, ty: float, tz: float) -> None:
            self.translation = SimpleNamespace(x=tx, y=ty, z=tz)

        def __matmul__(self, vec: tuple[float, float, float]) -> tuple[float, float, float]:
            return (
                self.translation.x + vec[0],
                self.translation.y + vec[1],
                self.translation.z + vec[2],
            )

    def _imp_ab(*, filepath: str) -> None:
        stem = Path(filepath).stem
        if stem == "a":
            b_a = fake_bpy.data.objects.new("Body")
            b_a.matrix_world = _Mat4(1.0, 0.0, 0.0)
            s_a = fake_bpy.data.objects.new("Spring")
            m_a = s_a.modifiers.new("CoilMod", "NODES")
            m_a["Height"] = 0.05
            c_a = fake_bpy.data.objects.new("Cover")
            c_a.hide_render = False
        else:
            b_b = fake_bpy.data.objects.new("Body.001")
            b_b.location.x, b_b.location.y, b_b.location.z = (10.0, 0.0, 0.0)
            b_b.matrix_world = _Mat4(10.0, 0.0, 0.0)
            s_b = fake_bpy.data.objects.new("Spring.001")
            m_b = s_b.modifiers.new("CoilMod", "NODES")
            m_b["Height"] = 0.08
            c_b = fake_bpy.data.objects.new("Cover.001")
            c_b.hide_render = False

    fake_bpy.ops.import_scene = SimpleNamespace(gltf=_imp_ab)

    projected_world_pts: list[tuple[float, float, float]] = []

    def _capture_proj(_scene: Any, _cam: Any, pt: Any) -> tuple[float, float, float]:
        projected_world_pts.append((float(pt[0]), float(pt[1]), float(pt[2])))
        return (0.5, 0.5, 1.0)

    manifest_path = tmp_path / "scoped_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "subject_id": "scoped_lookup",
                "fps": 30,
                "resolution": [1080, 1920],
                "shots": [
                    {"id": "s1", "duration_s": 0.1, "asset_path": "assets/a.glb"},
                    {
                        "id": "s2",
                        "duration_s": 0.1,
                        "asset_path": "assets/b.glb",
                        "hidden_objects": ["Cover"],
                        "anchors": [
                            {
                                "id": "a_body",
                                "label": "Body",
                                "object_name": "Body",
                                "local_offset": [0.5, 0.0, 0.0],
                            }
                        ],
                        "part_transforms": [
                            {
                                "object_name": "Body",
                                "location_start": [10.0, 0.0, 0.0],
                                "location_end": [12.0, 0.0, 0.0],
                            }
                        ],
                        "geonodes_params": [
                            {
                                "object_name": "Spring",
                                "modifier_name": "CoilMod",
                                "socket_name": "Height",
                                "value_start": 0.08,
                                "value_end": 0.03,
                            }
                        ],
                    },
                    {"id": "s3", "duration_s": 0.1, "asset_path": "assets/a.glb"},
                ],
            }
        ),
        encoding="utf-8",
    )

    s2_snap: dict[str, Any] = {}
    orig_render = fake_bpy.ops.render.render

    def _spy_render(write_still: bool = False) -> None:
        if "s2_frames" in fake_bpy.context.scene.render.filepath and not s2_snap:
            s2_snap["cover_b_hidden"] = fake_bpy.data.objects["Cover.001"].hide_render
            s2_snap["body_b_x"] = fake_bpy.data.objects["Body.001"].location.x
            s2_snap["body_a_x"] = fake_bpy.data.objects["Body"].location.x
            s2_snap["spring_b_h"] = fake_bpy.data.objects["Spring.001"].modifiers[0]["Height"]
            s2_snap["spring_a_h"] = fake_bpy.data.objects["Spring"].modifiers[0]["Height"]
        orig_render(write_still=write_still)

    fake_bpy.ops.render.render = _spy_render
    render_manifest(
        fake_bpy,
        manifest_path,
        output_dir=tmp_path / "out",
        world_to_camera_view_fn=_capture_proj,
        run_ffmpeg=False,
    )

    # All 4 shot features targeted active asset's `.001` objects, never inactive asset A!
    assert s2_snap["cover_b_hidden"] is True
    assert math.isclose(s2_snap["body_b_x"], 12.0)
    assert math.isclose(s2_snap["body_a_x"], 0.0)
    assert math.isclose(s2_snap["spring_b_h"], 0.03)
    assert math.isclose(s2_snap["spring_a_h"], 0.05)
    # Anchor projection resolved Body.001 (x=10.0 + 0.5 offset = 10.5), not inactive Body (1.5)!
    assert projected_world_pts and math.isclose(projected_world_pts[0][0], 10.5)
    # Baseline capture & restore reset Body.001 and Spring.001 cleanly before Shot 3!
    assert math.isclose(fake_bpy.data.objects["Body.001"].location.x, 10.0)
    assert math.isclose(fake_bpy.data.objects["Spring.001"].modifiers[0]["Height"], 0.08)


def test_depsgraph_evaluated_cutaway_plane_pct_and_fallback(tmp_path: Path) -> None:
    fake_bpy = _make_fake_bpy((5, 0, 0), use_v3_attr=True)
    cam = fake_bpy.data.objects.new("Rig_Camera", fake_bpy.data.cameras.new("Rig_Camera"))
    fake_bpy.context.scene.camera = cam
    cutter = fake_bpy.data.objects.new("Cutaway_Cutter")

    # Non-linear Bezier curve evaluated per frame by depsgraph (linear would be 0, 50, 100!)
    bezier_y_by_frame = {
        1: -0.25,  # 0%
        2: -0.175,  # 30% (differs from linear midpoint 50%!)
        3: 0.0,  # 100%
    }
    depsgraph_calls: list[int] = []

    def _get_depsgraph() -> Any:
        depsgraph_calls.append(int(fake_bpy.context.scene.frame_current))
        return SimpleNamespace(frame=int(fake_bpy.context.scene.frame_current))

    def _evaluated_get(dg: Any) -> Any:
        y_val = bezier_y_by_frame[dg.frame]
        return SimpleNamespace(
            matrix_world=SimpleNamespace(translation=SimpleNamespace(x=0.0, y=y_val, z=0.0))
        )

    fake_bpy.context.evaluated_depsgraph_get = _get_depsgraph
    cutter.evaluated_get = _evaluated_get

    manifest_path = tmp_path / "dg_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "subject_id": "dg_demo",
                "fps": 30,
                "resolution": [1080, 1920],
                "shots": [
                    {
                        "id": "s1",
                        "duration_s": 0.1,
                        "cutaway_plane_pct": 0.0,
                        "cutaway_plane_pct_end": 100.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    summary = render_manifest(
        fake_bpy, manifest_path, output_dir=tmp_path / "out", run_ffmpeg=False
    )
    anchors = json.loads(Path(summary["shots"][0]["anchors_json"]).read_text(encoding="utf-8"))
    pcts = [f["telemetry"]["cutaway_plane_pct"] for f in anchors["frames"]]
    assert pcts == [0.0, 30.0, 100.0]
    assert depsgraph_calls == [1, 2, 3]

    # Midpoint mode also uses depsgraph-evaluated cutter transform
    mid_summary = render_manifest(
        fake_bpy, manifest_path, output_dir=tmp_path / "out_mid", midpoint_only=True
    )
    mid_anchors = json.loads(
        Path(mid_summary["shots"][0]["anchors_json"]).read_text(encoding="utf-8")
    )
    assert mid_anchors["frames"][0]["telemetry"]["cutaway_plane_pct"] == 30.0

    # Fallback when depsgraph is absent -> cutter.matrix_world.translation.y
    delattr(fake_bpy.context, "evaluated_depsgraph_get")
    delattr(cutter, "evaluated_get")
    cutter.matrix_world = SimpleNamespace(translation=SimpleNamespace(x=0.0, y=-0.075, z=0.0))
    fb_summary = render_manifest(
        fake_bpy, manifest_path, output_dir=tmp_path / "out_fb", midpoint_only=True
    )
    fb_anchors = json.loads(
        Path(fb_summary["shots"][0]["anchors_json"]).read_text(encoding="utf-8")
    )
    assert math.isclose(fb_anchors["frames"][0]["telemetry"]["cutaway_plane_pct"], 70.0)


def test_uuid_scoped_staging_and_omit_plate_mp4_when_skip_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_bpy = _make_fake_bpy((5, 0, 0), use_v3_attr=True)
    cam = fake_bpy.data.objects.new("Rig_Camera", fake_bpy.data.cameras.new("Rig_Camera"))
    fake_bpy.context.scene.camera = cam
    fake_bpy.data.objects.new("Cutaway_Cutter")

    manifest_path = tmp_path / "stage_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "subject_id": "staging_demo",
                "fps": 30,
                "resolution": [1080, 1920],
                "shots": [{"id": "s1", "duration_s": 0.1, "cutaway_plane_pct": 50.0}],
            }
        ),
        encoding="utf-8",
    )

    # run_ffmpeg=False MUST omit "plate_mp4" key completely
    skip_out = tmp_path / "skip_out"
    skip_summary = render_manifest(fake_bpy, manifest_path, output_dir=skip_out, run_ffmpeg=False)
    assert "plate_mp4" not in skip_summary["shots"][0]

    # run_ffmpeg=True MUST stage in UUID-scoped directory and clean up after success & failure
    monkeypatch.setattr(
        "scripts.blender_cutaway.render_cutaway_manifest.shutil.which",
        lambda _: "/usr/bin/ffmpeg",
    )
    staged_parents: list[Path] = []

    def _ok_subproc(cmd: list[str], **_kw: Any) -> Any:
        out_mp4 = Path(cmd[-1])
        staged_parents.append(out_mp4.parent)
        out_mp4.write_bytes(b"MP4_OK")
        return SimpleNamespace(returncode=0, stderr="")

    monkeypatch.setattr(
        "scripts.blender_cutaway.render_cutaway_manifest.subprocess.run", _ok_subproc
    )
    ok_out = tmp_path / "ok_out"
    res1 = render_manifest(fake_bpy, manifest_path, output_dir=ok_out, run_ffmpeg=True)
    res2 = render_manifest(fake_bpy, manifest_path, output_dir=ok_out, run_ffmpeg=True)

    assert "plate_mp4" in res1["shots"][0]
    assert Path(res1["shots"][0]["plate_mp4"]).is_file()
    assert "plate_mp4" in res2["shots"][0]
    assert len(staged_parents) == 2
    assert staged_parents[0] != staged_parents[1]
    for parent in staged_parents:
        assert parent.parent == ok_out.resolve()
        assert re.search(r"[0-9a-f]{32}", parent.name), f"Expected UUID hex in {parent.name}"
        assert not parent.exists(), f"Staging dir leaked after success: {parent}"

    # Failure cleans up UUID staging directory too
    fail_parents: list[Path] = []

    def _fail_subproc(cmd: list[str], **_kw: Any) -> Any:
        fail_parents.append(Path(cmd[-1]).parent)
        return SimpleNamespace(returncode=1, stderr="simulated mux failure")

    monkeypatch.setattr(
        "scripts.blender_cutaway.render_cutaway_manifest.subprocess.run", _fail_subproc
    )
    with pytest.raises(RuntimeError, match="FFmpeg plate mux failed"):
        render_manifest(fake_bpy, manifest_path, output_dir=ok_out, run_ffmpeg=True)
    assert len(fail_parents) == 1
    assert not fail_parents[0].exists()


def test_9mm_floor_clearance_and_video_md_timing_parity(tmp_path: Path) -> None:
    fake_bpy = _make_fake_bpy((5, 0, 0), use_v3_attr=True)
    build_studio_master(fake_bpy, tmp_path / "studio_floor.blend")
    floor_z = float(fake_bpy.data.objects["Studio_Floor"].location[2])
    # Must sit cleanly below V_Primer_Cup (b5 min z = -0.0962) and Magazine_Well_Cut (-0.060)
    assert floor_z < -0.0962
    assert math.isclose(floor_z, -0.105)

    video_md = (PROTO_DIR / "VIDEO.md").read_text(encoding="utf-8")
    beat_durations_ms: dict[str, int] = {}
    current_beat: str | None = None
    for line in video_md.splitlines():
        m_beat = re.match(r"^## Beat (b\d+)", line.strip())
        if m_beat:
            current_beat = m_beat.group(1)
            continue
        m_dur = re.match(r"^- duration_ms:\s*(\d+)", line.strip())
        if m_dur and current_beat is not None:
            beat_durations_ms[current_beat] = int(m_dur.group(1))

    assert len(beat_durations_ms) == 16
    manifest = json.loads((PROTO_DIR / "shot_manifest.json").read_text(encoding="utf-8"))
    shots_by_id = {s["id"]: s for s in manifest["shots"]}
    assert set(shots_by_id) == set(beat_durations_ms)

    for beat_id, video_ms in beat_durations_ms.items():
        shot_ms = round(float(shots_by_id[beat_id]["duration_s"]) * 1000)
        assert shot_ms >= video_ms, (
            f"Beat {beat_id} manifest duration ({shot_ms} ms) < VIDEO.md ({video_ms} ms)"
        )

    assert math.isclose(shots_by_id["b2"]["duration_s"], 2.8)
    assert math.isclose(shots_by_id["b3"]["duration_s"], 4.4)
    assert math.isclose(shots_by_id["b8"]["duration_s"], 4.2)
    assert math.isclose(shots_by_id["b12"]["duration_s"], 4.8)

    expected_total = round(sum(float(s["duration_s"]) for s in manifest["shots"]), 4)
    assert math.isclose(manifest["reference_track"]["total_duration_s"], expected_total)


def test_render_cutaway_manifest_stdlib_only_under_python_dash_S() -> None:
    proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-S",
            "-c",
            (
                f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); "
                "import scripts.blender_cutaway.render_cutaway_manifest; "
                "print('STDLIB_OK')"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr={proc.stderr!r}"
    assert "STDLIB_OK" in proc.stdout


def test_blocker1_hybrid_slotted_action_null_slot_and_wrapper_equality(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Blender 4.4 / 4.5 LTS hybrid slotted Action exposes BOTH .layers/.slots AND legacy .fcurves
    # (which proxies slot 0). When action_slot is None, must return [] and NEVER mutate slot 0!
    kp_slot0 = SimpleNamespace(co=(5.0, 1.0), interpolation="BEZIER")
    fc_slot0 = SimpleNamespace(data_path="location", keyframe_points=[kp_slot0])

    class _SlotWrapper:
        def __init__(self, key: str) -> None:
            self.key = key
            self.handle = None  # Force slot equality branch rather than handle branch

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _SlotWrapper) and self.key == other.key

    slot0_ref1 = _SlotWrapper("OBSlot0")
    slot0_ref2 = _SlotWrapper("OBSlot0")
    assert slot0_ref1 is not slot0_ref2 and slot0_ref1 == slot0_ref2

    bag0 = SimpleNamespace(slot=slot0_ref1, slot_handle=None, fcurves=[fc_slot0])
    hybrid_action = SimpleNamespace(
        fcurves=[fc_slot0],
        slots=[slot0_ref1],
        layers=[SimpleNamespace(strips=[SimpleNamespace(channelbags=[bag0])])],
    )

    monkeypatch.delitem(sys.modules, "bpy_extras.anim_utils", raising=False)
    monkeypatch.delitem(sys.modules, "bpy_extras", raising=False)

    assert _iter_fcurves(hybrid_action, None) == []
    unbound_obj = SimpleNamespace(
        animation_data=SimpleNamespace(action=hybrid_action, action_slot=None)
    )
    _set_keyframe_interpolation(
        unbound_obj, data_path="location", frame=5, interpolation="CONSTANT"
    )
    assert kp_slot0.interpolation == "BEZIER"

    # Distinct RNA wrapper instances compare equal via `==` (not `is`)
    bound_obj = SimpleNamespace(
        animation_data=SimpleNamespace(action=hybrid_action, action_slot=slot0_ref2)
    )
    _set_keyframe_interpolation(bound_obj, data_path="location", frame=5, interpolation="CONSTANT")
    assert kp_slot0.interpolation == "CONSTANT"


def test_blocker2_flipped_winding_closed_mesh_rejected_for_manifold() -> None:
    verts, closed_faces = _cube_verts_faces()
    # Invert exactly 1 face (winding reversed) while keeping every edge shared by 2 faces!
    flipped_faces = [tuple(reversed(closed_faces[0])), *closed_faces[1:]]

    fake_bpy = _make_fake_bpy((5, 0, 0), use_v3_attr=True)
    cutter = fake_bpy.data.objects.new("Cutaway_Cutter", fake_bpy.data.meshes.new("Cutaway_Cutter"))

    good_mesh = fake_bpy.data.meshes.new("GoodCube")
    good_mesh.from_pydata(verts, [], closed_faces)
    assert is_mesh_watertight(good_mesh) is True

    flipped_mesh = fake_bpy.data.meshes.new("FlippedCube")
    flipped_mesh.from_pydata(verts, [], flipped_faces)
    assert is_mesh_watertight(flipped_mesh) is False

    # Pure-Python polygons representation with 1 flipped face also returns False -> EXACT
    flipped_poly_mesh = SimpleNamespace(
        polygons=[SimpleNamespace(vertices=f) for f in flipped_faces]
    )
    assert is_mesh_watertight(flipped_poly_mesh) is False
    mod_flipped = apply_cutaway_boolean(fake_bpy, _FakeObject("Flip", flipped_mesh), cutter)
    assert mod_flipped.solver == "EXACT"

    # bmesh representation where an edge has len(link_faces) == 2 but is_contiguous == False
    class _NonContigBM:
        def __init__(self) -> None:
            self.faces = [object(), object()]
            self.edges = [
                SimpleNamespace(link_faces=[object(), object()], is_contiguous=True),
                SimpleNamespace(link_faces=[object(), object()], is_contiguous=False),
            ]
            self.freed = False

        def from_mesh(self, _m: Any) -> None:
            pass

        def free(self) -> None:
            self.freed = True

    bm_inst = _NonContigBM()
    assert is_mesh_watertight(good_mesh, bmesh_mod=SimpleNamespace(new=lambda: bm_inst)) is False
    assert bm_inst.freed is True


def test_blocker3_blender_52_nodes_modifier_rna_inputs_without_idprops(tmp_path: Path) -> None:
    fake_bpy = _make_fake_bpy((5, 2, 0), use_v3_attr=True)
    subj_col = fake_bpy.data.collections.new("Subject_Assembly")
    cam = fake_bpy.data.objects.new("Rig_Camera", fake_bpy.data.cameras.new("Rig_Camera"))
    fake_bpy.context.scene.camera = cam
    fake_bpy.data.objects.new("Cutaway_Cutter")

    class _RNASocket:
        def __init__(self, mod_name: str, ident: str, value: float) -> None:
            self._mod_name = mod_name
            self._ident = ident
            self.value = value

        def path_from_id(self, prop: str) -> str:
            return f'modifiers["{self._mod_name}"].properties.inputs.{self._ident}.{prop}'

    class _Blender52NodesModifier:
        def __init__(self, name: str) -> None:
            self.name = name
            self.type = "NODES"
            self.node_group = SimpleNamespace(
                interface=SimpleNamespace(
                    items_tree=[SimpleNamespace(name="Height", identifier="Socket_2")]
                )
            )
            self.properties = SimpleNamespace(
                inputs=SimpleNamespace(Socket_2=_RNASocket(name, "Socket_2", 0.058))
            )

        def __getitem__(self, _key: str) -> Any:
            raise TypeError("IDProperty subscript access removed in Blender 5.2+")

        def __setitem__(self, _key: str, _value: Any) -> None:
            raise TypeError("IDProperty subscript access removed in Blender 5.2+")

    spring_obj = fake_bpy.data.objects.new("Recoil_Spring")
    subj_col.objects.link(spring_obj)
    mod_52 = _Blender52NodesModifier("CoilSpring")
    spring_obj.modifiers.append(mod_52)  # type: ignore[arg-type]

    manifest_path = tmp_path / "b16_52_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "subject_id": "b16_52_demo",
                "fps": 30,
                "resolution": [1080, 1920],
                "shots": [
                    {
                        "id": "b16",
                        "duration_s": 0.1,
                        "geonodes_params": [
                            {
                                "object_name": "Recoil_Spring",
                                "modifier_name": "CoilSpring",
                                "socket_name": "Height",
                                "keyframes": [
                                    {"t": 0.0, "value": 0.024},
                                    {"t": 1.0, "value": 0.041},
                                ],
                            }
                        ],
                    },
                    {"id": "b17", "duration_s": 0.1},
                ],
            }
        ),
        encoding="utf-8",
    )

    b16_snap: dict[str, Any] = {}
    b17_snap: dict[str, Any] = {}
    orig_render = fake_bpy.ops.render.render

    def _spy(write_still: bool = False) -> None:
        if "b16_frames" in fake_bpy.context.scene.render.filepath and not b16_snap:
            b16_snap["keyframes"] = list(spring_obj.keyframes)
            b16_snap["height_after_keys"] = mod_52.properties.inputs.Socket_2.value
        if "b17_frames" in fake_bpy.context.scene.render.filepath and not b17_snap:
            b17_snap["height_during_b17"] = mod_52.properties.inputs.Socket_2.value
        orig_render(write_still=write_still)

    fake_bpy.ops.render.render = _spy
    render_manifest(fake_bpy, manifest_path, output_dir=tmp_path / "out", run_ffmpeg=False)

    expected_path = 'modifiers["CoilSpring"].properties.inputs.Socket_2.value'
    assert (expected_path, 1) in b16_snap["keyframes"]
    assert (expected_path, 3) in b16_snap["keyframes"]
    assert math.isclose(b16_snap["height_after_keys"], 0.041)
    # Restored 0.058 baseline cleanly during and after shot b17 without touching subscript IDProps
    assert math.isclose(b17_snap["height_during_b17"], 0.058)
    assert math.isclose(mod_52.properties.inputs.Socket_2.value, 0.058)


def test_blocker4_visible_objects_exact_precedence_hides_body_001_and_eq_modifier_check(
    tmp_path: Path,
) -> None:
    fake_bpy = _make_fake_bpy((5, 0, 0), use_v3_attr=True)
    fake_bpy.data.collections.new("Subject_Assembly")
    cam = fake_bpy.data.objects.new("Rig_Camera", fake_bpy.data.cameras.new("Rig_Camera"))
    fake_bpy.context.scene.camera = cam

    class _EqObj(_FakeObject):
        def __eq__(self, other: object) -> bool:
            return isinstance(other, _FakeObject) and self.name == other.name

    cutter = _EqObj("Cutaway_Cutter", fake_bpy.data.meshes.new("Cutaway_Cutter"))
    fake_bpy.data.objects["Cutaway_Cutter"] = cutter
    cutter_alias = _EqObj("Cutaway_Cutter", cutter.data)
    assert cutter_alias is not cutter and cutter_alias == cutter

    (tmp_path / "m").mkdir()
    (tmp_path / "m" / "pair.glb").write_bytes(b"glTF")
    verts, closed_faces = _cube_verts_faces()

    def _imp_pair(*, filepath: str) -> None:
        m1 = fake_bpy.data.meshes.new("Body_Mesh")
        m1.from_pydata(verts, [], closed_faces)
        body = fake_bpy.data.objects.new("Body", m1)
        body.type = "MESH"
        # Pre-seed an existing Boolean pointing to an RNA alias (== cutter, not `is` cutter)
        existing_mod = body.modifiers.new("PreCut", "BOOLEAN")
        existing_mod.object = cutter_alias

        m2 = fake_bpy.data.meshes.new("Body001_Mesh")
        m2.from_pydata(verts, [], closed_faces)
        body_dup = fake_bpy.data.objects.new("Body.001", m2)
        body_dup.type = "MESH"

    fake_bpy.ops.import_scene = SimpleNamespace(gltf=_imp_pair)

    manifest_path = tmp_path / "vis_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "subject_id": "exact_vis",
                "fps": 30,
                "resolution": [1080, 1920],
                "shots": [
                    {
                        "id": "s1",
                        "duration_s": 0.1,
                        "asset_path": "m/pair.glb",
                        "visible_objects": ["Body"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    render_manifest(fake_bpy, manifest_path, output_dir=tmp_path / "out", run_ffmpeg=False)

    # Exact-first precedence: Body is visible, Body.001 MUST stay hidden!
    assert fake_bpy.data.objects["Body"].hide_render is False
    assert fake_bpy.data.objects["Body"].hide_viewport is False
    assert fake_bpy.data.objects["Body.001"].hide_render is True
    assert fake_bpy.data.objects["Body.001"].hide_viewport is True
    # Minor 3: `==` detected existing Boolean targeting cutter_alias (no duplicate CutawayBoolean)
    body_bool_mods = [m for m in fake_bpy.data.objects["Body"].modifiers if m.type == "BOOLEAN"]
    assert len(body_bool_mods) == 1
    assert body_bool_mods[0].name == "PreCut"


def test_cr39_10_watertight_rejects_pinch_vertex_keeps_disjoint_shells() -> None:
    """#10: Two closed shells sharing one vertex fail 2-manifold check; disjoint shells pass."""
    # Closed tetrahedron A on verts (0, 1, 2, 3), consistently wound CCW outward
    tet_a = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    # Closed tetrahedron B sharing ONLY vertex 0 with A (verts 0, 4, 5, 6)
    tet_b_pinch = [(0, 5, 4), (0, 4, 6), (0, 6, 5), (4, 5, 6)]
    # Closed tetrahedron C disjoint from A (verts 4, 5, 6, 7)
    tet_c_disjoint = [(4, 6, 5), (4, 5, 7), (4, 7, 6), (5, 6, 7)]

    pinch_poly_mesh = SimpleNamespace(
        polygons=[SimpleNamespace(vertices=f) for f in (tet_a + tet_b_pinch)]
    )
    disjoint_poly_mesh = SimpleNamespace(
        polygons=[SimpleNamespace(vertices=f) for f in (tet_a + tet_c_disjoint)]
    )
    assert is_mesh_watertight(pinch_poly_mesh) is False
    assert is_mesh_watertight(disjoint_poly_mesh) is True

    # Verify bmesh path with link_faces / link_edges on vertices (even when is_manifold omitted)
    def _make_bmesh_from_tris(tris: list[tuple[int, int, int]]) -> Any:
        vert_map: dict[int, Any] = {}
        edge_map: dict[tuple[int, int], Any] = {}
        faces_list: list[Any] = []
        for tri in tris:
            f_verts = []
            for vid in tri:
                if vid not in vert_map:
                    vert_map[vid] = SimpleNamespace(index=vid, link_faces=[], link_edges=[])
                f_verts.append(vert_map[vid])
            face_obj = SimpleNamespace(verts=f_verts)
            faces_list.append(face_obj)
            for v in f_verts:
                v.link_faces.append(face_obj)
            for i in range(len(tri)):
                u, w = tri[i], tri[(i + 1) % len(tri)]
                ekey = (min(u, w), max(u, w))
                if ekey not in edge_map:
                    e_obj = SimpleNamespace(link_faces=[], is_contiguous=True)
                    edge_map[ekey] = e_obj
                    vert_map[u].link_edges.append(e_obj)
                    vert_map[w].link_edges.append(e_obj)
                edge_map[ekey].link_faces.append(face_obj)

        class _FakeBM:
            def __init__(self) -> None:
                self.verts = list(vert_map.values())
                self.edges = list(edge_map.values())
                self.faces = faces_list
                self.freed = False

            def from_mesh(self, _m: Any) -> None:
                pass

            def free(self) -> None:
                self.freed = True

        return _FakeBM()

    bm_pinch = _make_bmesh_from_tris(tet_a + tet_b_pinch)
    bm_disjoint = _make_bmesh_from_tris(tet_a + tet_c_disjoint)
    assert is_mesh_watertight(object(), bmesh_mod=SimpleNamespace(new=lambda: bm_pinch)) is False
    assert bm_pinch.freed is True
    assert is_mesh_watertight(object(), bmesh_mod=SimpleNamespace(new=lambda: bm_disjoint)) is True
    assert bm_disjoint.freed is True


def test_cr39_11_lineart_distinct_scales_preserve_existing_modifier_scale() -> None:
    """#11: Creating a second Line Art object at a new scale never mutates the first's group."""
    fake_bpy = _make_fake_bpy((5, 0, 0), use_v3_attr=True)
    cam_obj = _FakeObject("Rig_Camera")

    gp1 = create_lineart_grease_pencil(
        fake_bpy, None, cam_obj, name="LineArt_Fine", screen_space_scale=0.003
    )
    gp2 = create_lineart_grease_pencil(
        fake_bpy, None, cam_obj, name="LineArt_Bold", screen_space_scale=0.006
    )
    gp3 = create_lineart_grease_pencil(
        fake_bpy, None, cam_obj, name="LineArt_Fine_Copy", screen_space_scale=0.003
    )
    gp4 = create_lineart_grease_pencil(
        fake_bpy, None, cam_obj, name="LineArt_Bold_Copy", screen_space_scale=0.006
    )

    tree1 = gp1.modifiers[1].node_group
    tree2 = gp2.modifiers[1].node_group
    assert tree1 is not tree2
    assert gp3.modifiers[1].node_group is tree1
    assert gp4.modifiers[1].node_group is tree2

    def _mult_scale(tree: Any) -> float:
        for n in tree.nodes:
            if n.bl_idname == "ShaderNodeMath" and getattr(n, "operation", None) == "MULTIPLY":
                return float(n.inputs[1].default_value)
        raise AssertionError("Missing MULTIPLY node")

    assert math.isclose(_mult_scale(tree1), 0.003, rel_tol=1e-6)
    assert math.isclose(_mult_scale(tree2), 0.006, rel_tol=1e-6)


def test_cr39_13_exact_global_name_beats_collection_suffix_fallback(tmp_path: Path) -> None:
    """#13: Without an active asset, global exact 'Body' beats Subject_Assembly 'Body.001'."""
    fake_bpy = _make_fake_bpy((5, 0, 0), use_v3_attr=True)
    subj_col = fake_bpy.data.collections.new("Subject_Assembly")
    cam = fake_bpy.data.objects.new("Rig_Camera", fake_bpy.data.cameras.new("Rig_Camera"))
    fake_bpy.context.scene.camera = cam
    fake_bpy.data.objects.new("Cutaway_Cutter")

    # Preloaded scene: Body lives outside Subject_Assembly, Body.001 lives inside Subject_Assembly
    class _LocMat:
        def __init__(self, obj: Any) -> None:
            self._obj = obj

        def __matmul__(self, offset: Any) -> tuple[float, float, float]:
            loc = tuple(self._obj.location)
            return (
                float(loc[0]) + float(offset[0]),
                float(loc[1]) + float(offset[1]),
                float(loc[2]) + float(offset[2]),
            )

    body_global = fake_bpy.data.objects.new("Body")
    body_global.location = (0.0, 0.0, 0.0)
    body_global.matrix_world = _LocMat(body_global)
    body_col_dup = fake_bpy.data.objects.new("Body.001")
    body_col_dup.location = (0.5, 0.5, 0.5)
    body_col_dup.matrix_world = _LocMat(body_col_dup)
    subj_col.objects.link(body_col_dup)

    manifest_path = tmp_path / "global_exact.json"
    manifest_path.write_text(
        json.dumps(
            {
                "subject_id": "global_exact",
                "fps": 30,
                "resolution": [1080, 1920],
                "shots": [
                    {
                        "id": "s1",
                        "duration_s": 0.1,
                        "part_transforms": [
                            {"object_name": "Body", "location_start": [0.1, 0.2, 0.3]}
                        ],
                        "anchors": [{"id": "a_body", "object_name": "Body"}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    result = render_manifest(
        fake_bpy,
        manifest_path,
        output_dir=tmp_path / "out",
        world_to_camera_view_fn=lambda _sc, _cam, co: (co[0], co[1], 1.0),
        run_ffmpeg=False,
    )
    assert tuple(body_global.location) == (0.1, 0.2, 0.3)
    assert tuple(body_col_dup.location) == (0.5, 0.5, 0.5)
    anchors_data = json.loads(Path(result["shots"][0]["anchors_json"]).read_text(encoding="utf-8"))
    first_anchor = anchors_data["frames"][0]["anchors"][0]
    assert math.isclose(first_anchor["nx"], 0.1, rel_tol=1e-5)
    assert math.isclose(first_anchor["ny"], 0.2, rel_tol=1e-5)


def test_cr39_14_failed_requested_geonodes_write_propagates_error(tmp_path: Path) -> None:
    """#14: Failed requested Geometry Nodes assignment raises instead of silently skipping."""
    fake_bpy = _make_fake_bpy((4, 5, 0), use_v3_attr=True)
    subj_col = fake_bpy.data.collections.new("Subject_Assembly")
    cam = fake_bpy.data.objects.new("Rig_Camera", fake_bpy.data.cameras.new("Rig_Camera"))
    fake_bpy.context.scene.camera = cam
    fake_bpy.data.objects.new("Cutaway_Cutter")

    class _StrictIntIDPropModifier:
        def __init__(self, name: str) -> None:
            self.name = name
            self.type = "NODES"
            self.node_group = SimpleNamespace(
                interface=SimpleNamespace(
                    items_tree=[SimpleNamespace(name="Count", identifier="Socket_Int")]
                )
            )
            self._vals: dict[str, int] = {"Socket_Int": 2}

        def __getitem__(self, key: str) -> int:
            return self._vals[key]

        def __setitem__(self, key: str, value: Any) -> None:
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"Expected int for {key}, got {type(value).__name__}")
            self._vals[key] = value

    target_obj = fake_bpy.data.objects.new("Piston")
    subj_col.objects.link(target_obj)
    target_obj.modifiers.append(_StrictIntIDPropModifier("GeoInt"))  # type: ignore[arg-type]

    bad_manifest = tmp_path / "bad_int_gn.json"
    bad_manifest.write_text(
        json.dumps(
            {
                "subject_id": "bad_int_gn",
                "fps": 30,
                "resolution": [1080, 1920],
                "shots": [
                    {
                        "id": "s1",
                        "duration_s": 0.1,
                        "geonodes_params": [
                            {
                                "object_name": "Piston",
                                "modifier_name": "GeoInt",
                                "socket_name": "Count",
                                "value_start": 1.5,
                            }
                        ],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(TypeError, match="Expected int"):
        render_manifest(fake_bpy, bad_manifest, output_dir=tmp_path / "out", run_ffmpeg=False)


def test_cr39_r2_9_bmesh_transient_face_wrappers_classify_closed_mesh_watertight() -> None:
    """R2-#9: Transient Python BMFace wrappers with distinct id() still classify accurately."""
    tet_a = [(0, 2, 1), (0, 1, 3), (0, 3, 2), (1, 2, 3)]
    tet_b_pinch = [(0, 5, 4), (0, 4, 6), (0, 6, 5), (4, 5, 6)]

    class _TransientFaceWrapper:
        """Simulates Blender BMFace wrappers allocated fresh per traversal."""

        def __init__(self, idx: int) -> None:
            self.index = idx

    def _make_transient_bm(tris: list[tuple[int, int, int]]) -> Any:
        v_to_fids: dict[int, list[int]] = {}
        e_to_fids: dict[tuple[int, int], list[int]] = {}
        v_to_ekeys: dict[int, set[tuple[int, int]]] = {}
        for fidx, tri in enumerate(tris):
            for vid in tri:
                v_to_fids.setdefault(vid, []).append(fidx)
            for i in range(len(tri)):
                u, w = tri[i], tri[(i + 1) % len(tri)]
                ekey = (min(u, w), max(u, w))
                e_to_fids.setdefault(ekey, []).append(fidx)
                v_to_ekeys.setdefault(u, set()).add(ekey)
                v_to_ekeys.setdefault(w, set()).add(ekey)

        class _EdgeProxy:
            def __init__(self, fids: list[int]) -> None:
                self._fids = fids
                self.is_contiguous = True

            @property
            def link_faces(self) -> list[_TransientFaceWrapper]:
                return [_TransientFaceWrapper(fid) for fid in self._fids]

        edge_proxies = {k: _EdgeProxy(fids) for k, fids in e_to_fids.items()}

        class _VertProxy:
            def __init__(self, vid: int) -> None:
                self._fids = v_to_fids[vid]
                self._edges = [edge_proxies[k] for k in v_to_ekeys[vid]]

            @property
            def link_faces(self) -> list[_TransientFaceWrapper]:
                return [_TransientFaceWrapper(fid) for fid in self._fids]

            @property
            def link_edges(self) -> list[_EdgeProxy]:
                return self._edges

        class _FaceSeq(list[Any]):
            def index_update(self) -> None:
                pass

        class _TransientBM:
            def __init__(self) -> None:
                self.verts = [_VertProxy(vid) for vid in v_to_fids]
                self.edges = list(edge_proxies.values())
                self.faces = _FaceSeq(_TransientFaceWrapper(i) for i in range(len(tris)))
                self.freed = False

            def from_mesh(self, _m: Any) -> None:
                pass

            def free(self) -> None:
                self.freed = True

        return _TransientBM()

    bm_closed = _make_transient_bm(tet_a)
    bm_pinch = _make_transient_bm(tet_a + tet_b_pinch)
    assert is_mesh_watertight(object(), bmesh_mod=SimpleNamespace(new=lambda: bm_closed)) is True
    assert bm_closed.freed is True
    assert is_mesh_watertight(object(), bmesh_mod=SimpleNamespace(new=lambda: bm_pinch)) is False
    assert bm_pinch.freed is True



