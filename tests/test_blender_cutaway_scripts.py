"""Unit & Gate-1 verification tests for Blender 4.3-5.3 cutaway scripts & prototype data."""

from __future__ import annotations

import ast
import json
import math
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from defusedxml import ElementTree as DefusedET

from scripts.blender_cutaway.build_cutaway_studio_master import (
    apply_cutaway_boolean,
    build_cel_particle_fx_geonodes,
    build_cutaway_hatch_material,
    build_parametric_coil_spring_geonodes,
    build_studio_master,
    configure_studio_scene,
    create_lineart_grease_pencil,
    resolve_boolean_solver,
    resolve_eevee_engine,
)
from scripts.blender_cutaway.render_cutaway_manifest import (
    build_plate_mux_ffmpeg_args,
    project_anchors_to_2d,
    render_manifest,
    validate_shot_manifest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = REPO_ROOT / "scripts" / "blender_cutaway" / "build_cutaway_studio_master.py"
RENDER_SCRIPT = REPO_ROOT / "scripts" / "blender_cutaway" / "render_cutaway_manifest.py"
PROTO_DIR = REPO_ROOT / "projects" / "cartridge_9mm_parabellum"


class _FakeSocket:
    def __init__(self, name: str, default_value: Any = None) -> None:
        self.name = name
        self.default_value = default_value


class _FakeSocketCollection(dict[str, _FakeSocket]):
    def __getitem__(self, key: int | str) -> _FakeSocket:
        if isinstance(key, int):
            vals = list(self.values())
            while len(vals) <= key:
                s = _FakeSocket(f"in_{len(vals)}")
                self[s.name] = s
                vals.append(s)
            return vals[key]
        if key not in self:
            self[key] = _FakeSocket(key)
        return super().__getitem__(key)


class _FakeColorRampElement:
    def __init__(self, pos: float) -> None:
        self.position = pos
        self.color = (0.0, 0.0, 0.0, 1.0)


class _FakeColorRamp:
    def __init__(self) -> None:
        self.interpolation = "LINEAR"
        self.elements = [_FakeColorRampElement(0.0), _FakeColorRampElement(1.0)]


class _FakeNode:
    def __init__(self, node_type: str) -> None:
        self.bl_idname = node_type
        self.wave_type = ""
        self.bands_direction = ""
        self.color_ramp = _FakeColorRamp()
        self.inputs = _FakeSocketCollection(
            {f"in_{idx}": _FakeSocket(f"in_{idx}", (0.0, 0.0, 0.0)) for idx in range(4)}
        )
        self.outputs = _FakeSocketCollection()


class _FakeNodes(list[_FakeNode]):
    def new(self, node_type: str) -> _FakeNode:
        node = _FakeNode(node_type)
        self.append(node)
        return node

    def get(self, name: str) -> _FakeNode | None:
        return None


class _FakeLinks(list[tuple[_FakeSocket, _FakeSocket]]):
    def new(self, from_sock: _FakeSocket, to_sock: _FakeSocket) -> tuple[_FakeSocket, _FakeSocket]:
        link = (from_sock, to_sock)
        self.append(link)
        return link


class _FakeNodeTree:
    def __init__(self, name: str = "", tree_type: str = "") -> None:
        self.name = name
        self.tree_type = tree_type
        self.nodes = _FakeNodes()
        self.links = _FakeLinks()
        self.interface = type(
            "_Iface",
            (),
            {"new_socket": staticmethod(lambda **_kw: _FakeSocket(_kw.get("name", "")))},
        )()


class _FakeModifier:
    def __init__(self, name: str, mod_type: str) -> None:
        self.name = name
        self.type = mod_type


class _FakeModifiers(list[_FakeModifier]):
    def new(self, name: str, type: str) -> _FakeModifier:  # noqa: A002
        mod = _FakeModifier(name, type)
        self.append(mod)
        return mod


class _FakeLoc:
    def __init__(self) -> None:
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0


class _FakeObject:
    def __init__(self, name: str, data: Any = None) -> None:
        self.name = name
        self.data = data
        self.location = _FakeLoc()
        self.rotation_euler = (0.0, 0.0, 0.0)
        self.display_type = "TEXTURED"
        self.hide_render = False
        self.hide_viewport = False
        self.modifiers = _FakeModifiers()
        self.keyframes: list[tuple[str, int]] = []
        self.animation_data_clears = 0

    def keyframe_insert(self, data_path: str, frame: int) -> None:
        self.keyframes.append((data_path, frame))

    def animation_data_clear(self) -> None:
        self.animation_data_clears += 1
        self.keyframes.clear()


class _FakeBpyPropCollection(list[Any]):
    """Mimics Blender bpy_prop_collection: __contains__ accepts str names only."""

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            raise TypeError(
                f"bpy_prop_collection.__contains__ expects str, got {type(key).__name__}"
            )
        return any(getattr(item, "name", None) == key for item in self)


class _FakeStore(dict[str, Any]):
    def __init__(self, factory: Any) -> None:
        super().__init__()
        self._factory = factory

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            raise TypeError(
                f"bpy_prop_collection.__contains__ expects str, got {type(key).__name__}"
            )
        return super().__contains__(key)

    def new(self, name: str, *args: Any, **kwargs: Any) -> Any:
        item = self._factory(name, *args, **kwargs)
        self[name] = item
        return item

    def link(self, item: Any) -> None:
        self[getattr(item, "name", str(id(item)))] = item


class _FakeCollection:
    def __init__(self, name: str) -> None:
        self.name = name
        self.objects = _FakeStore(lambda n, d=None: _FakeObject(n, d))
        self.children = _FakeStore(lambda n: _FakeCollection(n))


def _make_fake_bpy(version: tuple[int, int, int], *, use_v3_attr: bool = False) -> Any:
    materials = _FakeStore(
        lambda name: type(
            "_Mat",
            (),
            {
                "name": name,
                "use_nodes": False,
                "node_tree": _FakeNodeTree(),
                "grease_pencil": SimpleNamespace(
                    show_stroke=False, color=(0.0, 0.0, 0.0, 1.0)
                ),
            },
        )()
    )
    materials.create_gpencil_data = lambda _mat: None  # type: ignore[attr-defined]
    meshes = _FakeStore(
        lambda name: type(
            "_Mesh",
            (),
            {
                "name": name,
                "materials": _FakeBpyPropCollection(),
                "verts": [],
                "faces": [],
                "from_pydata": lambda self, v, _e, f: (
                    setattr(self, "verts", list(v)),
                    setattr(self, "faces", list(f)),
                ),
            },
        )()
    )
    cameras = _FakeStore(lambda name: type("_Cam", (), {"name": name, "lens": 50.0})())
    lights = _FakeStore(
        lambda name, type="AREA": SimpleNamespace(name=name, type=type, energy=0.0)  # noqa: A002
    )
    node_groups = _FakeStore(lambda name, tree_type: _FakeNodeTree(name, tree_type))
    collections = _FakeStore(lambda name: _FakeCollection(name))
    objects = _FakeStore(lambda name, data=None: _FakeObject(name, data))

    def _new_gp(name: str) -> Any:
        frames = type("_Frames", (list,), {"new": lambda self, f: self.append(f)})()
        layers = type(
            "_Layers",
            (list,),
            {
                "new": lambda self, n: (
                    self.append(type("_Layer", (), {"name": n, "frames": frames})())
                    or self[-1]
                )
            },
        )()
        return type(
            "_GpData",
            (),
            {"name": name, "layers": layers, "materials": _FakeBpyPropCollection()},
        )()

    gp_store = _FakeStore(_new_gp)

    data_ns = type("_Data", (), {})()
    data_ns.materials = materials
    data_ns.meshes = meshes
    data_ns.cameras = cameras
    data_ns.lights = lights
    data_ns.node_groups = node_groups
    data_ns.collections = collections
    data_ns.objects = objects
    if use_v3_attr:
        data_ns.grease_pencils_v3 = gp_store
    else:
        data_ns.grease_pencils = gp_store

    scene = type("_Scene", (), {})()
    scene.collection = _FakeCollection("Scene Collection")
    scene.camera = None
    scene.frame_start = 1
    scene.frame_end = 1
    scene.frame_current = 1
    scene.frame_set = lambda f: setattr(scene, "frame_current", f)
    scene.render = type(
        "_Render",
        (),
        {
            "engine": "",
            "resolution_x": 0,
            "resolution_y": 0,
            "resolution_percentage": 0,
            "fps": 0,
            "fps_base": 1.0,
            "filepath": "",
            "image_settings": type("_Img", (), {"file_format": "", "color_mode": ""})(),
        },
    )()
    scene.view_settings = type(
        "_ViewSettings", (), {"view_transform": "AgX", "look": "", "exposure": 0.0}
    )()
    scene.eevee = type("_Eevee", (), {"taa_render_samples": 0})()
    bg_node = _FakeNode("ShaderNodeBackground")
    bg_node.inputs[0].default_value = (0.0, 0.0, 0.0, 1.0)
    world_tree = _FakeNodeTree()
    world_tree.nodes.get = lambda k: bg_node if k == "Background" else None  # type: ignore[method-assign]
    scene.world = type("_World", (), {"use_nodes": True, "node_tree": world_tree})()

    saved_paths: list[str] = []
    rendered_frames: list[str] = []

    def _save_as_mainfile(filepath: str) -> None:
        saved_paths.append(filepath)

    def _render_still(write_still: bool = False) -> None:
        if write_still and scene.render.filepath:
            Path(scene.render.filepath).write_bytes(b"PNG_STUB")
        rendered_frames.append(scene.render.filepath)

    bpy_mod = type("_Bpy", (), {})()
    bpy_mod.app = type("_App", (), {"version": version})()
    bpy_mod.data = data_ns
    bpy_mod.context = type("_Ctx", (), {"scene": scene})()
    bpy_mod.ops = type(
        "_Ops",
        (),
        {
            "wm": type("_Wm", (), {"save_as_mainfile": staticmethod(_save_as_mainfile)})(),
            "render": type("_ROps", (), {"render": staticmethod(_render_still)})(),
        },
    )()
    bpy_mod._saved_paths = saved_paths
    bpy_mod._rendered_frames = rendered_frames
    return bpy_mod


def test_blender_cutaway_scripts_compile_and_pass_gate_1() -> None:
    for script_path in (BUILD_SCRIPT, RENDER_SCRIPT):
        src = script_path.read_text(encoding="utf-8")
        ast.parse(src, filename=str(script_path))

    forbidden = re.compile(r"(bullet|9mm|parabellum|cartridge)", re.IGNORECASE)
    for py_file in (REPO_ROOT / "scripts").rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert forbidden.search(content) is None, f"Subject string leaked into {py_file}"


@pytest.mark.parametrize(
    ("version", "use_v3", "expected_engine", "expected_solver", "uses_radius"),
    [
        ((4, 3, 2), False, "BLENDER_EEVEE_NEXT", "EXACT", False),
        ((4, 5, 1), True, "BLENDER_EEVEE_NEXT", "MANIFOLD", True),
        ((5, 0, 0), True, "BLENDER_EEVEE", "MANIFOLD", True),
        ((5, 3, 0), True, "BLENDER_EEVEE", "MANIFOLD", True),
    ],
)
def test_build_cutaway_studio_version_guards_and_shaders(
    tmp_path: Path,
    version: tuple[int, int, int],
    use_v3: bool,
    expected_engine: str,
    expected_solver: str,
    uses_radius: bool,
) -> None:
    assert resolve_eevee_engine(version) == expected_engine
    assert resolve_boolean_solver(version) == expected_solver

    fake_bpy = _make_fake_bpy(version, use_v3_attr=use_v3)
    scene = configure_studio_scene(fake_bpy)
    assert scene.render.engine == expected_engine
    assert scene.view_settings.view_transform == "Standard"

    hatch_mat = build_cutaway_hatch_material(fake_bpy)
    node_types = [n.bl_idname for n in hatch_mat.node_tree.nodes]
    assert "ShaderNodeTexCoord" in node_types
    assert "ShaderNodeMapping" in node_types
    assert "ShaderNodeTexWave" in node_types
    mapping_node = next(
        n for n in hatch_mat.node_tree.nodes if n.bl_idname == "ShaderNodeMapping"
    )
    assert math.isclose(mapping_node.inputs[2].default_value[2], math.radians(45.0), rel_tol=1e-6)

    target_obj = _FakeObject("PartA", fake_bpy.data.meshes.new("PartA_Mesh"))
    cutter_obj = _FakeObject("Cutter", fake_bpy.data.meshes.new("Cutter_Mesh"))
    bool_mod = apply_cutaway_boolean(fake_bpy, target_obj, cutter_obj, hatch_material=hatch_mat)
    assert bool_mod.operation == "DIFFERENCE"
    assert bool_mod.material_mode == "TRANSFER"
    assert bool_mod.solver == expected_solver
    assert cutter_obj.data.materials == [hatch_mat]

    cam_obj = _FakeObject("Cam")
    gp_obj = create_lineart_grease_pencil(fake_bpy, None, cam_obj, stroke_radius=0.005)
    lineart_mod = gp_obj.modifiers[0]
    assert lineart_mod.use_contour is True
    assert lineart_mod.use_crease is True
    assert lineart_mod.use_material is True
    assert lineart_mod.use_intersection is True
    assert lineart_mod.use_custom_camera is True
    assert lineart_mod.source_camera is cam_obj
    assert lineart_mod.target_layer == "Lines"
    assert lineart_mod.target_material is fake_bpy.data.materials["Mat_LineArt_Ink"]
    assert lineart_mod.target_material.name in gp_obj.data.materials
    assert list(gp_obj.data.materials) == [lineart_mod.target_material]
    assert lineart_mod.target_material.grease_pencil.show_stroke is True
    if uses_radius:
        assert math.isclose(lineart_mod.radius, 0.005)
        assert not hasattr(lineart_mod, "thickness")
    else:
        assert lineart_mod.thickness == 4
        assert not hasattr(lineart_mod, "radius")

    spring_tree = build_parametric_coil_spring_geonodes(fake_bpy)
    spring_nodes = {n.bl_idname for n in spring_tree.nodes}
    assert {"GeometryNodeCurveSpiral", "GeometryNodeCurveToMesh"} <= spring_nodes

    fx_tree = build_cel_particle_fx_geonodes(fake_bpy)
    fx_nodes = {n.bl_idname for n in fx_tree.nodes}
    assert {"GeometryNodePointsToVolume", "GeometryNodeVolumeToMesh"} <= fx_nodes

    blend_out = tmp_path / "cutaway_studio_master.blend"
    saved = build_studio_master(fake_bpy, blend_out)
    assert saved == blend_out.resolve()
    assert fake_bpy._saved_paths == [str(blend_out.resolve())]
    cutter_created = fake_bpy.data.meshes["Cutaway_Cutter"]
    assert len(cutter_created.verts) == 8 and len(cutter_created.faces) == 6
    assert (0, 3, 2, 1) in cutter_created.faces
    assert fake_bpy.data.objects["Cutaway_Cutter"].hide_render is True


def test_render_cutaway_manifest_validation_projection_and_rec709_ffmpeg(tmp_path: Path) -> None:
    bad_manifest = {
        "subject_id": "test_unit",
        "fps": 60,
        "resolution": [1080, 1920],
        "shots": [
            {
                "id": "s1",
                "duration_s": 1.0,
                "asset_path": "../secret.glb",
                "cutaway_plane_pct": 50.0,
            }
        ],
    }
    with pytest.raises(ValueError, match="escapes|Unsafe"):
        validate_shot_manifest(bad_manifest, base_dir=tmp_path)

    for bad_dur in (True, float("nan"), -1.0):
        with pytest.raises(ValueError, match="duration_s"):
            validate_shot_manifest(
                {
                    "subject_id": "demo",
                    "fps": 60,
                    "resolution": [1080, 1920],
                    "shots": [{"id": "s1", "duration_s": bad_dur}],
                }
            )

    mux_cmd = build_plate_mux_ffmpeg_args(
        tmp_path / "frame_%05d.png",
        tmp_path / "out.mp4",
        fps=60,
        width=1080,
        height=1920,
    )
    joined = " ".join(mux_cmd)
    assert "out_color_matrix=bt709:out_range=tv,format=yuv420p" in joined
    assert "-r 60" in joined
    assert "-x264-params open-gop=0" in joined
    assert "-color_range tv" in joined
    assert "-colorspace bt709" in joined
    assert "-color_primaries bt709" in joined
    assert "-color_trc bt709" in joined
    assert "-pix_fmt yuv420p" in joined
    assert "-g 30 -keyint_min 30 -sc_threshold 0" in joined
    assert "-movflags +faststart" in joined
    assert "-use_editlist" not in joined

    fake_bpy = _make_fake_bpy((5, 0, 0), use_v3_attr=True)
    fake_bpy.data.objects.new("Cutaway_Cutter")
    cam = _FakeObject("Rig_Camera")
    fake_bpy.context.scene.camera = cam

    projected = project_anchors_to_2d(
        fake_bpy,
        lambda _s, _c, _p: (0.25, 0.75, 1.2),
        fake_bpy.context.scene,
        cam,
        [{"id": "tip", "label": "Tip", "world_pos": [0.0, 0.0, 0.0]}],
        width=1080,
        height=1920,
    )
    assert projected == [
        {
            "id": "tip",
            "label": "Tip",
            "nx": 0.25,
            "ny": 0.75,
            "x_px": 270.0,
            "y_px": 480.0,
            "depth_m": 1.2,
            "in_frame": True,
        }
    ]

    manifest_path = tmp_path / "shot_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "subject_id": "demo_widget",
                "fps": 30,
                "resolution": [1080, 1920],
                "shots": [
                    {
                        "id": "s1",
                        "duration_s": 0.1,
                        "cutaway_plane_pct": 60.0,
                        "slowmo_factor": 0.25,
                        "highlight_part": "Spring",
                        "anchors": [{"id": "a1", "label": "Valve", "world_pos": [0.0, 0.0, 0.0]}],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    summary = render_manifest(
        fake_bpy,
        manifest_path,
        output_dir=tmp_path / "out",
        world_to_camera_view_fn=lambda _s, _c, _p: (0.5, 0.5, 1.0),
        run_ffmpeg=False,
    )
    assert summary["shots"][0]["frame_count"] == 3
    anchors_data = json.loads(Path(summary["shots"][0]["anchors_json"]).read_text(encoding="utf-8"))
    assert len(anchors_data["frames"]) == 3
    assert anchors_data["frames"][0]["telemetry"]["cutaway_plane_pct"] == 60.0
    assert anchors_data["frames"][0]["anchors"][0]["x_px"] == 540.0
    assert anchors_data["frames"][0]["anchors"][0]["y_px"] == 960.0

    # Explicit missing asset_path must raise FileNotFoundError (never silent skip)
    missing_asset_manifest = tmp_path / "missing_asset_manifest.json"
    missing_asset_manifest.write_text(
        json.dumps(
            {
                "subject_id": "demo_widget",
                "fps": 30,
                "resolution": [1080, 1920],
                "shots": [
                    {
                        "id": "s1",
                        "duration_s": 0.1,
                        "asset_path": "models/missing.glb",
                        "cutaway_plane_pct": 50.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(FileNotFoundError, match="missing.glb"):
        render_manifest(
            fake_bpy,
            missing_asset_manifest,
            output_dir=tmp_path / "m_out",
            run_ffmpeg=False,
        )


def test_prototype_cartridge_9mm_parabellum_data_files_valid() -> None:
    video_md = (PROTO_DIR / "VIDEO.md").read_text(encoding="utf-8")
    assert "\u064a" not in video_md, "Arabic ي found in VIDEO.md"
    assert "\u0643" not in video_md, "Arabic ك found in VIDEO.md"
    beats = re.findall(r"^## Beat b\d+", video_md, flags=re.MULTILINE)
    assert len(beats) == 16

    manifest_raw = json.loads((PROTO_DIR / "shot_manifest.json").read_text(encoding="utf-8"))
    manifest = validate_shot_manifest(manifest_raw, base_dir=PROTO_DIR)
    assert manifest["subject_id"] == "cartridge_9mm_parabellum"
    assert manifest["fps"] == 60
    assert manifest["resolution"] == [1080, 1920]
    assert len(manifest["shots"]) == 16
    for shot in manifest["shots"]:
        assert f"plates/{shot['id']}.mp4" in video_md

    pls_raw = (PROTO_DIR / "pronunciation.pls").read_text(encoding="utf-8")
    root = DefusedET.fromstring(
        pls_raw, forbid_dtd=True, forbid_entities=True, forbid_external=True
    )
    lexemes = [el for el in root if el.tag.rsplit("}", 1)[-1] == "lexeme"]
    assert len(lexemes) == 8
    graphemes = {
        sub.text.strip()
        for lex in lexemes
        for sub in lex
        if sub.tag.rsplit("}", 1)[-1] == "grapheme" and sub.text
    }
    expected_terms = {
        "PSI",
        "RPM",
        "Parabellum",
        "Deflagration",
        "Obturation",
        "SAAMI",
        "mm",
        "ms",
    }
    assert expected_terms <= graphemes


def test_prototype_video_md_compiles_with_zero_repairs_and_passes_linter_live_run() -> None:
    from persiancraft.compositor.linter import ProjectLinter
    from persiancraft.providers.director.adapters import MarkdownVideoDirector

    video_md = (PROTO_DIR / "VIDEO.md").read_text(encoding="utf-8")
    pls_raw = (PROTO_DIR / "pronunciation.pls").read_text(encoding="utf-8")

    for label, text in (("VIDEO.md", video_md), ("pronunciation.pls", pls_raw)):
        assert "\u064a" not in text, f"Arabic ي found in {label}"
        assert "\u0643" not in text, f"Arabic ك found in {label}"

    pls_root = DefusedET.fromstring(
        pls_raw, forbid_dtd=True, forbid_entities=True, forbid_external=True
    )
    assert pls_root.tag.rsplit("}", 1)[-1] == "lexicon"
    lexemes = [el for el in pls_root if el.tag.rsplit("}", 1)[-1] == "lexeme"]
    assert len(lexemes) > 0

    spec, notes = MarkdownVideoDirector().parse_video_md_with_report(
        video_md, config_dir=REPO_ROOT / "config"
    )
    assert notes == [], f"Unexpected parse_video_md repairs: {notes}"
    assert len(spec.beats) == 16
    assert spec.project_meta.style_pack_id == "cutaway_studio"

    report = ProjectLinter().lint(spec, live_run=True)
    errors = [issue for issue in report.issues if str(issue.severity).upper() == "ERROR"]
    assert report.passed is True and report.error_count == 0, f"Linter failed: {errors}"
    assert errors == []


def test_render_manifest_isolation_camera_track_subject_linking_and_frame_cleanup(
    tmp_path: Path,
) -> None:
    for odd_res in ([1081, 1920], [1080, 1921]):
        with pytest.raises(ValueError, match="even"):
            validate_shot_manifest(
                {
                    "subject_id": "odd_check",
                    "fps": 30,
                    "resolution": odd_res,
                    "shots": [{"id": "s1", "duration_s": 1.0}],
                }
            )

    mux_cmd = build_plate_mux_ffmpeg_args(
        tmp_path / "frame_%05d.png",
        tmp_path / "out.mp4",
        fps=30,
        width=1080,
        height=1920,
        n_frames=6,
    )
    assert "-frames:v" in mux_cmd
    assert mux_cmd[mux_cmd.index("-frames:v") + 1] == "6"

    fake_bpy = _make_fake_bpy((5, 0, 0), use_v3_attr=True)
    subject_col = fake_bpy.data.collections.new("Subject_Assembly")
    cam_data = fake_bpy.data.cameras.new("Rig_Camera")
    cam_data.lens = 50.0
    cam = fake_bpy.data.objects.new("Rig_Camera", cam_data)
    cam.location.x, cam.location.y, cam.location.z = (0.0, -0.45, 0.04)
    fake_bpy.context.scene.camera = cam
    fake_bpy.data.objects.new("Cutaway_Cutter")
    part_obj = fake_bpy.data.objects.new("Part_A")
    part_obj.rotation_euler = (0.0, 0.0, 0.0)

    (tmp_path / "models").mkdir()
    asset_a = tmp_path / "models" / "a.glb"
    asset_b = tmp_path / "models" / "b.glb"
    asset_a.write_bytes(b"glTF-a")
    asset_b.write_bytes(b"glTF-b")

    def _fake_gltf_import(*, filepath: str) -> None:
        stem = Path(filepath).stem
        fake_bpy.data.objects.new(f"Imported_{stem}")

    fake_bpy.ops.import_scene = SimpleNamespace(gltf=_fake_gltf_import)

    # Pre-seed stale frame in s2_frames to verify cleanup before rendering shorter shot.
    out_dir = tmp_path / "renders"
    stale_dir = out_dir / "s2_frames"
    stale_dir.mkdir(parents=True)
    stale_png = stale_dir / "frame_00099.png"
    stale_png.write_bytes(b"STALE")

    manifest_path = tmp_path / "shot_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "subject_id": "iso_demo",
                "fps": 30,
                "resolution": [1080, 1920],
                "shots": [
                    {
                        "id": "s1",
                        "duration_s": 0.1,
                        "asset_path": "models/a.glb",
                        "cutaway_plane_pct": 80.0,
                        "camera_track": {"fov_mm": 35.0, "dx_pct": 10.0, "dy_pct": -5.0},
                        "part_transforms": [
                            {
                                "object_name": "Part_A",
                                "rotation_start": [0.0, 0.0, 0.0],
                                "rotation_end": [0.0, 0.0, 1.5],
                            }
                        ],
                    },
                    {
                        "id": "s2",
                        "duration_s": 0.1,
                        "asset_path": "models/b.glb",
                        "cutaway_plane_pct": 20.0,
                        "camera_track": {},
                        "part_transforms": [],
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    summary = render_manifest(
        fake_bpy, manifest_path, output_dir=out_dir, run_ffmpeg=False
    )
    assert [s["frame_count"] for s in summary["shots"]] == [3, 3]
    assert not stale_png.exists()

    # Both imported meshes linked into Subject_Assembly for Line Art
    assert "Imported_a" in subject_col.objects
    assert "Imported_b" in subject_col.objects
    # On shot 2, asset_a is hidden while asset_b is visible
    assert fake_bpy.data.objects["Imported_a"].hide_render is True
    assert fake_bpy.data.objects["Imported_a"].hide_viewport is True
    assert fake_bpy.data.objects["Imported_b"].hide_render is False
    assert fake_bpy.data.objects["Imported_b"].hide_viewport is False
    # Shot 1 rotation and camera overrides were reset cleanly before shot 2
    assert part_obj.rotation_euler == (0.0, 0.0, 0.0)
    assert part_obj.animation_data_clears >= 1
    assert cam.animation_data_clears >= 1
    assert math.isclose(cam.data.lens, 50.0)
    assert math.isclose(cam.location.x, 0.0, abs_tol=1e-6)
