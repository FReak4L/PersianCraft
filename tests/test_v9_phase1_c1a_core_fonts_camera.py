"""Phase 1 (PR C1a): OFL Font Vault, 7 Caption Styles, Unified Camera & 17 Shots,
24 Transitions, Dual-Clock J/L-Cut, EntityRigInterface v1, 5-Stage Choreography,
and 3-Tier Progressive Pipeline F2P + P2P tests.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from persiancraft.core.domain import BeatSpec, TransitionInKind
from persiancraft.core.settings import Settings
from persiancraft.core.themes import ALLOWED_FONT_FAMILIES, _validate_font_stack
from persiancraft.providers.render.cdp_ffmpeg import (
    RENDER_TIERS,
    Chrome158CdpFfmpegBackend,
    validate_render_tier,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"
RENDERER_DIR = REPO_ROOT / "renderer"
ENGINE_DIR = RENDERER_DIR / "engine"
SCENES_DIR = RENDERER_DIR / "scenes"
TEMPLATES_DIR = RENDERER_DIR / "templates"
FONTS_DIR = RENDERER_DIR / "fonts"


def _run_node_esm_json(script: str, *, timeout: int = 30) -> dict[str, Any]:
    node_bin = shutil.which("node")
    assert node_bin, "Node 22 executable not found on PATH"
    proc = subprocess.run(  # noqa: S603
        [node_bin, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    assert proc.returncode == 0, f"Node ESM failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert lines, f"Node ESM produced empty output. STDERR:\n{proc.stderr}"
    return json.loads(lines[-1])


def test_c1a_bundled_ofl_font_vault_manifest_sha256_and_http_serving() -> None:
    manifest_path = FONTS_DIR / "manifest.json"
    assert manifest_path.is_file(), "Missing renderer/fonts/manifest.json"
    assert (FONTS_DIR / "OFL-NOTICE.txt").is_file()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == "1.0"
    families = manifest["families"]
    assert len(families) >= 12

    for fam in families:
        assert fam["tier"] == "bundled_ofl"
        assert fam["license"] == "OFL-1.1"
        assert fam["family"].lower() in ALLOWED_FONT_FAMILIES
        assert len(fam["faces"]) >= 1
        for face in fam["faces"]:
            fp = FONTS_DIR / face["file"]
            assert fp.is_file(), f"Missing bundled font file: {fp}"
            raw = fp.read_bytes()
            assert raw[:4] == b"wOF2", f"{fp.name} must be valid WOFF2"
            assert len(raw) == face["bytes"]
            assert hashlib.sha256(raw).hexdigest() == face["sha256"]

    # BYOF commercial fonts declared as fallback slots only (zero commercial binaries committed)
    byof_slots = manifest.get("byof_slots", [])
    assert len(byof_slots) >= 7
    for slot in byof_slots:
        assert not any(slot["id"] in p.name.lower() for p in FONTS_DIR.glob("*.woff2"))

    # Theme allowlist accepts new OFL families while strictly rejecting untrusted fonts
    assert "Gulzar" in _validate_font_stack("Gulzar, Amiri, Vazirmatn, serif", "font_headline")
    assert "Marhey" in _validate_font_stack("Marhey, Vazirmatn, sans-serif", "font_headline")
    with pytest.raises(ValueError, match="Disallowed font family"):
        _validate_font_stack("Comic Sans MS, sans-serif", "font_caption")

    # Verify cdp_pipe HTTP server serves /fonts/* cleanly and blocks traversal
    cdp_url = (ENGINE_DIR / "cdp_pipe.mjs").as_uri()
    res = _run_node_esm_json(
        f"""
import {{ createStageServer }} from {json.dumps(cdp_url)};
const srv = await createStageServer(new Map(), 0);
try {{
  const ok = await fetch(`http://127.0.0.1:${{srv.port}}/fonts/Vazirmatn-VF.woff2`);
  const gulzar = await fetch(`http://127.0.0.1:${{srv.port}}/fonts/Gulzar-Regular.woff2`);
  const trav = await fetch(`http://127.0.0.1:${{srv.port}}/fonts/%2e%2e/package.json`);
  console.log(JSON.stringify({{
    okStatus: ok.status,
    okType: ok.headers.get("content-type"),
    okCache: ok.headers.get("cache-control"),
    gulzarStatus: gulzar.status,
    travStatus: trav.status,
  }}));
}} finally {{
  await srv.close();
}}
"""
    )
    assert res["okStatus"] == 200
    assert res["okType"] == "font/woff2"
    assert "immutable" in res["okCache"]
    assert res["gulzarStatus"] == 200
    assert res["travStatus"] in (403, 404)


def test_c1a_all_7_caption_styles_wired_in_overlays_and_css() -> None:
    ov_url = (TEMPLATES_DIR / "overlays.js").as_uri()
    res = _run_node_esm_json(
        f"""
import {{
  SUPPORTED_CAPTION_STYLES,
  invalidateOverlayRenderCache,
  renderCompositionLayers,
}} from {json.dumps(ov_url)};

class MockEl {{
  constructor(tag) {{
    this.tagName = tag;
    this.className = "";
    this.attrs = {{}};
    this.style = {{}};
    this.children = [];
    this.textContent = "";
    this.ownerDocument = null;
  }}
  setAttribute(k, v) {{ this.attrs[k] = String(v); }}
  appendChild(c) {{ this.children.push(c); return c; }}
  replaceChildren() {{ this.children = []; }}
}}
const doc = {{
  createElement(tag) {{ const e = new MockEl(tag); e.ownerDocument = doc; return e; }},
  createTextNode(t) {{ return {{ nodeType: 3, textContent: t }}; }},
}};

const seen = {{}};
for (const styleName of SUPPORTED_CAPTION_STYLES) {{
  const root = doc.createElement("div");
  invalidateOverlayRenderCache(root);
  const graph = {{
    width: 1080,
    height: 1920,
    total_duration_ms: 2000,
    layers: [{{
      id: "system_rtl_captions",
      layer_type: "rtl_captions",
      enabled: true,
      z_index: 90,
      rect: {{ x: 60, y: 1150, width: 840, height: 220 }},
      props: {{ text: "سلام پرشین‌کرفت" }},
    }}],
  }};
  renderCompositionLayers(root, graph, 500, null, {{ captionStyle: styleName }});
  const capEl = root.children[0];
  seen[styleName] = {{
    attr: capEl.attrs["data-caption-style"],
    hasClass: capEl.className.includes(`sc-caption-style--${{styleName}}`),
  }};
}}
console.log(JSON.stringify({{ count: SUPPORTED_CAPTION_STYLES.length, seen }}));
"""
    )
    assert res["count"] == 7
    for style_name, info in res["seen"].items():
        assert info["attr"] == style_name
        assert info["hasClass"] is True

    css = (TEMPLATES_DIR / "captions_rtl.css").read_text(encoding="utf-8")
    for style_name in (
        "bold_outline",
        "gold_bar",
        "ticker_badge",
        "comic_burst",
        "swiss_underline",
        "terminal_cursor",
    ):
        assert f".sc-caption-style--{style_name}" in css
    for family in ("Vazirmatn", "Lalezar", "Estedad", "Gulzar", "Amiri", "Marhey", "Handjet"):
        assert f'font-family: "{family}"' in css
    assert css.count("unicode-range: U+200C;") >= 4


def test_c1a_all_style_pack_camera_presets_17_cinema_shots_and_dolly_zoom() -> None:
    pack_cams: set[str] = set()
    pack_trans: set[str] = set()
    for pack_file in sorted((CONFIG_DIR / "style_packs").glob("*.json")):
        pack = json.loads(pack_file.read_text(encoding="utf-8"))
        motion = pack.get("motion") or {}
        pack_cams.update(motion.get("camera_presets") or [])
        if motion.get("default_transition"):
            pack_trans.add(str(motion["default_transition"]))

    cam_url = (ENGINE_DIR / "stage_camera.mjs").as_uri()
    reg_url = (SCENES_DIR / "registry.mjs").as_uri()
    res = _run_node_esm_json(
        f"""
import {{
  CAMERA_PRESET_KEYFRAMES,
  CINEMA_SHOT_SPECS,
  SUPPORTED_CAMERA_PRESETS,
  SUPPORTED_CINEMA_SHOTS,
  applyInternalCanvasCamera,
  computeDollyZoomPlaneScale,
  computeSubjectFraming,
  evaluateStageCamera,
}} from {json.dumps(cam_url)};
import {{ SUPPORTED_TRANSITIONS }} from {json.dumps(reg_url)};

const packCams = {json.dumps(sorted(pack_cams))};
const missingCams = packCams.filter((c) => !Object.hasOwn(CAMERA_PRESET_KEYFRAMES, c));
const packTrans = {json.dumps(sorted(pack_trans))};
const missingTrans = packTrans.filter((t) => !SUPPORTED_TRANSITIONS.includes(t));

const shotChecks = {{}};
for (const shot of SUPPORTED_CINEMA_SHOTS) {{
  shotChecks[shot] = evaluateStageCamera({{
    beat: {{ shot, props: {{}} }},
    localTimeMs: 1200,
    durationMs: 2400,
    width: 1080,
    height: 1920,
    fps: 30,
  }});
}}

const orbit2D = evaluateStageCamera({{
  beat: {{
    props: {{
      camera_keyframes: [
        {{ t_ms: 0, orbit_deg: 120 }},
        {{ t_ms: 1000, orbit_deg: 120 }},
      ],
    }},
  }},
  localTimeMs: 500, durationMs: 1000, width: 1080, height: 1920,
}});
const orbit3D = evaluateStageCamera({{
  beat: {{
    props: {{
      rig_mode: "stickman_3d",
      camera_keyframes: [
        {{ t_ms: 0, orbit_deg: 120 }},
        {{ t_ms: 1000, orbit_deg: 120 }},
      ],
    }},
  }},
  localTimeMs: 500, durationMs: 1000, width: 1080, height: 1920,
}});

const framing = computeSubjectFraming(
  {{ x: 540, y: 780, headRadius: 85 }},
  {{ width: 1080, height: 1920 }},
  {{ x: 60, y: 250, width: 840, height: 1120 }},
  "mcu",
);
const dollyMid = computeDollyZoomPlaneScale(0, 0.42);
const dollyBg = computeDollyZoomPlaneScale(-180, 0.42);
const dollyFg = computeDollyZoomPlaneScale(80, 0.42);

let txCalls = 0;
let nanFound = false;
const mockCtx = {{
  translate(x, y) {{
    txCalls += 1;
    if (!Number.isFinite(x) || !Number.isFinite(y)) nanFound = true;
  }},
  rotate(r) {{ if (!Number.isFinite(r)) nanFound = true; }},
  scale(sx, sy) {{ if (!Number.isFinite(sx) || !Number.isFinite(sy)) nanFound = true; }},
}};
applyInternalCanvasCamera(mockCtx, shotChecks.dolly_zoom, -180, 1080, 1920);

console.log(JSON.stringify({{
  missingCams,
  missingTrans,
  presetCount: SUPPORTED_CAMERA_PRESETS.length,
  shotCount: Object.keys(CINEMA_SHOT_SPECS).length,
  dutchZoom: shotChecks.dutch.zoom,
  dollyStrength: shotChecks.dolly_zoom.dollyStrength,
  orbit2D: orbit2D.orbitDeg,
  orbit3D: orbit3D.orbitDeg,
  framing,
  dollyMid,
  dollyBg,
  dollyFg,
  txCalls,
  nanFound,
}}));
"""
    )
    assert res["missingCams"] == [], f"Dead style-pack camera presets: {res['missingCams']}"
    assert res["missingTrans"] == [], f"Dead style-pack transitions: {res['missingTrans']}"
    assert res["presetCount"] >= 50
    assert res["shotCount"] == 17
    assert res["dutchZoom"] > 1.2
    assert res["dollyStrength"] > 0.1
    assert abs(res["orbit2D"]) <= 22.0
    assert abs(res["orbit3D"] - 120.0) < 0.01
    assert 0.65 <= res["framing"]["zoom"] <= 2.4
    assert res["framing"]["targetY"] < 1150.0
    assert abs(res["dollyMid"] - 1.0) < 1e-4
    assert res["dollyBg"] > 1.0
    assert res["dollyFg"] < 1.0
    assert res["txCalls"] == 2
    assert res["nanFound"] is False


def test_c1a_24_transitions_and_dual_clock_jl_cut_speaker_lock() -> None:
    from typing import get_args

    py_transitions = set(get_args(TransitionInKind))
    assert len(py_transitions) == 24
    # Verify Pydantic BeatSpec accepts new C1a transitions
    for kind in ("blueprint_wipe", "paper_snap", "warm_dissolve", "smash_cut", "paper_rip_wipe"):
        beat = BeatSpec(
            id="b_tr",
            index=0,
            display_text="سلام",
            tts_text="سلام",
            transition_in=kind,  # type: ignore[arg-type]
        )
        assert beat.transition_in == kind

    reg_url = (SCENES_DIR / "registry.mjs").as_uri()
    bp_url = (SCENES_DIR / "blueprint_puppet.mjs").as_uri()
    res = _run_node_esm_json(
        f"""
import {{
  SUPPORTED_TRANSITIONS,
  computeTransitionAlpha,
  resolveActiveBeat,
}} from {json.dumps(reg_url)};
import {{ renderScene }} from {json.dumps(bp_url)};

const midStates = {{}};
for (const kind of SUPPORTED_TRANSITIONS) {{
  const a = computeTransitionAlpha(160, kind, 350, {{ fps: 30 }});
  const b = computeTransitionAlpha(160, kind, 350, {{ fps: 30 }});
  const end = computeTransitionAlpha(350, kind, 350, {{ fps: 30 }});
  midStates[kind] = {{
    det: JSON.stringify(a) === JSON.stringify(b),
    settledEnd: end.settled,
    clip: a.incomingClipPath,
    tf: a.incomingTransform,
  }};
}}
const focalIris = computeTransitionAlpha(175, "iris_reveal", 350, {{ irisX: 30, irisY: 35 }});

// Dual-clock J/L-cut: beat b enters early (-300ms -> 1700ms) while audio stays on sp_a
const beats = [
  {{ id: "a", scene_type: "blueprint_puppet", speaker_id: "sp_a", start_ms: 0, end_ms: 2000 }},
  {{
    id: "b", scene_type: "blueprint_puppet", speaker_id: "sp_b",
    start_ms: 2000, end_ms: 4000, visual_offset_ms: -300,
    props: {{
      rig_mode: "stickman",
      actors: [
        {{ id: "act_a", speaker_id: "sp_a", x: 0.35 }},
        {{ id: "act_b", speaker_id: "sp_b", x: 0.65 }},
      ],
    }},
  }},
];
const resolved = resolveActiveBeat(beats, 1850, 4000);

const noopCtx = {{
  direction: "rtl",
  save() {{}}, restore() {{}}, translate() {{}}, rotate() {{}}, scale() {{}}, clip() {{}},
  beginPath() {{}}, closePath() {{}}, moveTo() {{}}, lineTo() {{}}, quadraticCurveTo() {{}},
  stroke() {{}}, fill() {{}}, arc() {{}}, ellipse() {{}},
  roundRect() {{}}, rect() {{}}, fillRect() {{}},
  createLinearGradient() {{ return {{ addColorStop() {{}} }}; }},
  createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
  measureText(s) {{ return {{ width: String(s).length * 10 }}; }},
  fillText() {{}},
}};

const sceneRes = renderScene(noopCtx, null, {{
  width: 540, height: 960, fps: 30,
  timeMs: 1850, localTimeMs: resolved.localTimeMs, durationMs: resolved.durationMs,
  activeAudioSpeakerId: resolved.activeAudioSpeakerId,
  isJlCutOverlap: resolved.isJlCutOverlap,
  visemeTimebase: "bundle",
  visemeTracks: {{
    sp_a: [{{ start_ms: 0, end_ms: 2000, viseme: "D" }}],
    sp_b: [{{ start_ms: 0, end_ms: 4000, viseme: "F" }}],
  }},
  beat: resolved.beat,
}});

console.log(JSON.stringify({{
  transitions: SUPPORTED_TRANSITIONS,
  midStates,
  focalIrisClip: focalIris.incomingClipPath,
  resolvedBeatId: resolved.beat.id,
  audioBeatId: resolved.audioBeat.id,
  audioStartMs: resolved.beat.audio_start_ms,
  visualStartMs: resolved.beat.visual_start_ms,
  isJlCutOverlap: resolved.isJlCutOverlap,
  activeAudioSpeakerId: resolved.activeAudioSpeakerId,
  actorVisemes: sceneRes.actors.map((a) => ({{ id: a.id, viseme: a.viseme }})),
}}));
"""
    )
    assert set(res["transitions"]) == py_transitions
    for kind, info in res["midStates"].items():
        assert info["det"] is True, f"Non-deterministic transition: {kind}"
        assert info["settledEnd"] is True, f"Unsettled transition at end: {kind}"
    assert "at 30.00% 35.00%" in res["focalIrisClip"]
    assert res["midStates"]["paper_rip_wipe"]["clip"].startswith("polygon(")
    assert res["midStates"]["gutter_zoom"]["clip"].startswith("inset(")
    assert res["resolvedBeatId"] == "b"
    assert res["audioBeatId"] == "a"
    assert res["audioStartMs"] == 2000
    assert res["visualStartMs"] == 1700
    assert res["isJlCutOverlap"] is True
    assert res["activeAudioSpeakerId"] == "sp_a"
    # Non-speaking actor sp_b MUST stay muted ("X") during J/L-cut overlap while sp_a speaks ("D")
    assert res["actorVisemes"] == [
        {"id": "act_a", "viseme": "D"},
        {"id": "act_b", "viseme": "X"},
    ]


def test_c1a_entity_rig_interface_choreography_and_internal_camera() -> None:
    er_url = (ENGINE_DIR / "entity_registry.mjs").as_uri()
    ch_url = (ENGINE_DIR / "choreography_timeline.mjs").as_uri()
    bp_url = (SCENES_DIR / "blueprint_puppet.mjs").as_uri()
    res = _run_node_esm_json(
        f"""
import {{
  REQUIRED_RIG_METHODS,
  STANDARD_ENTITY_ANCHORS,
  SUPPORTED_ENTITY_TYPES,
  createEntityRig,
  listRegisteredEntityRigs,
  registerEntityRig,
  validateEntityRigAdapter,
}} from {json.dumps(er_url)};
import {{
  CHOREOGRAPHY_MODES,
  evaluateStageChoreography,
  evaluateStaggeredItem,
}} from {json.dumps(ch_url)};
import {{ renderScene }} from {json.dumps(bp_url)};

const noopCtx = {{
  direction: "rtl",
  save() {{}}, restore() {{}}, translate() {{}}, rotate() {{}}, scale() {{}}, clip() {{}},
  beginPath() {{}}, closePath() {{}}, moveTo() {{}}, lineTo() {{}}, quadraticCurveTo() {{}},
  stroke() {{}}, fill() {{}}, arc() {{}}, ellipse() {{}},
  roundRect() {{}}, rect() {{}}, fillRect() {{}},
  createLinearGradient() {{ return {{ addColorStop() {{}} }}; }},
  createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
  measureText(s) {{ return {{ width: String(s).length * 10 }}; }},
  fillText() {{}},
}};

const builtInValid = [];
for (const et of SUPPORTED_ENTITY_TYPES) {{
  const rig = createEntityRig({{ id: `e_${{et}}`, entity_type: et, x: 0.5 }});
  const check = validateEntityRigAdapter(rig);
  rig.evaluateKeyframes(500, {{ width: 540, height: 960, floorY: 640 }});
  const bounds = rig.computeBounds();
  const anchorsOk = STANDARD_ENTITY_ANCHORS.every((a) => {{
    const pt = rig.getAnchor(a);
    return Number.isFinite(pt.x) && Number.isFinite(pt.y);
  }});
  builtInValid.push({{
    et,
    valid: check.valid,
    boundsOk: bounds.width > 0 && bounds.height > 0,
    anchorsOk,
  }});
}}

// Custom drop-in non-stickman rig registration
registerEntityRig("custom_robot_v1", (spec) => ({{
  entityType: "custom_robot_v1",
  id: spec.id || "bot",
  evaluateKeyframes() {{ return {{ ok: true }}; }},
  computeBounds() {{ return {{ x: 100, y: 100, width: 120, height: 240 }}; }},
  renderAuraBack() {{ return false; }},
  renderCore() {{
    return {{
      headCenter: {{ x: 160, y: 140 }},
      headRadius: 40,
      footY: 340,
      propAnchor: {{ x: 200, y: 200 }},
    }};
  }},
  renderAuraFront() {{ return false; }},
  getAnchor() {{ return {{ x: 160, y: 140 }}; }},
}}));

// 5-Stage Choreography progression & continuity bypass
const s0 = evaluateStageChoreography(20, {{ mode: "staged_5", durationMs: 2500 }});
const s2 = evaluateStageChoreography(300, {{ mode: "staged_5", durationMs: 2500 }});
const s4 = evaluateStageChoreography(1200, {{ mode: "staged_5", durationMs: 2500 }});
const cont = evaluateStageChoreography(
  20,
  {{ mode: "staged_5", durationMs: 2500, continuedFromPrev: true }},
);
const hookFast = evaluateStageChoreography(260, {{ mode: "hook_fast", durationMs: 2000 }});
const stag0 = evaluateStaggeredItem(200, 0, {{ mode: "staged_5" }});
const stag2 = evaluateStaggeredItem(200, 2, {{ mode: "staged_5" }});

// Mixed-entity beat + staged_5 choreography + internal multiplane Canvas2D camera
const mixedRes = renderScene(noopCtx, null, {{
  width: 540, height: 960, fps: 30, localTimeMs: 420, timeMs: 420, durationMs: 2500,
  camera: {{ x: 24, y: -10, zoom: 1.18, rotateDeg: 2, dollyStrength: 0.3 }},
  beat: {{
    id: "b_mix",
    props: {{
      rig_mode: "stickman",
      use_internal_camera: true,
      choreography_mode: "staged_5",
      actors: [
        {{ id: "stick", entity_type: "stickman_2d", x: 0.35 }},
        {{ id: "mascot", entity_type: "svg_mascot", x: 0.65, color: "#f59e0b" }},
      ],
    }},
  }},
}});

console.log(JSON.stringify({{
  methodsCount: REQUIRED_RIG_METHODS.length,
  anchorsCount: STANDARD_ENTITY_ANCHORS.length,
  builtInValid,
  hasCustomBot: listRegisteredEntityRigs().includes("custom_robot_v1"),
  choreoModes: CHOREOGRAPHY_MODES,
  s0, s2, s4, cont, hookFast,
  stag0, stag2,
  mixedRes,
}}));
"""
    )
    assert res["methodsCount"] == 6
    assert res["anchorsCount"] == 10
    assert len(res["builtInValid"]) == 8
    for entry in res["builtInValid"]:
        assert entry["valid"] is True
        assert entry["boundsOk"] is True
        assert entry["anchorsOk"] is True
    assert res["hasCustomBot"] is True
    assert res["s0"]["stageIndex"] == 0
    assert res["s2"]["stageIndex"] == 2
    assert res["s4"]["stageIndex"] == 4
    assert res["s0"]["textAlpha"] == 0
    assert res["s4"]["textAlpha"] == 1
    assert res["cont"]["skippedForContinuity"] is True
    assert res["cont"]["actorAlpha"] == 1
    assert res["hookFast"]["stageIndex"] >= 3
    assert res["stag0"]["alpha"] > res["stag2"]["alpha"]
    assert res["mixedRes"]["internalCameraApplied"] is True
    assert res["mixedRes"]["choreographyStage"] == 3
    assert [a["entityType"] for a in res["mixedRes"]["actors"]] == ["stickman_2d", "svg_mascot"]


def test_c1a_three_tier_progressive_pipeline_and_static_hygiene(tmp_path: Path) -> None:
    assert set(RENDER_TIERS) == {"draft_360p12", "preview_540p24", "studio_1080p30"}
    assert validate_render_tier("draft_360p12") == "draft_360p12"
    assert validate_render_tier(None) is None
    with pytest.raises(ValueError, match="Invalid render_tier"):
        validate_render_tier("ultra_8k")

    bundle = {
        "composition_graph": {
            "width": 1080,
            "height": 1920,
            "fps": 30,
            "total_duration_ms": 2000,
            "layers": [],
        },
        "beats": [{"id": "b1", "start_ms": 0, "end_ms": 2000, "scene_type": "kinetic_typo"}],
    }
    bundle_path = tmp_path / "tier_bundle.json"
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")
    out_mp4 = tmp_path / "out.mp4"

    backend = Chrome158CdpFfmpegBackend(Settings())
    cli_args = backend.build_cdp_pipe_cli_args(
        bundle_path,
        out_mp4,
        render_tier="draft_360p12",
        dry_run=True,
    )
    assert "--render-tier" in cli_args
    assert "draft_360p12" in cli_args

    node_bin = shutil.which("node")
    assert node_bin
    for tier, exp_w, exp_h, exp_fps in (
        ("draft_360p12", 360, 640, 12),
        ("preview_540p24", 540, 960, 24),
        ("studio_1080p30", 1080, 1920, 30),
    ):
        proc = subprocess.run(  # noqa: S603
            [
                node_bin,
                str(ENGINE_DIR / "cdp_pipe.mjs"),
                "--bundle",
                str(bundle_path),
                "--output",
                str(out_mp4),
                "--render-tier",
                tier,
                "--no-audio",
                "--dry-run",
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=20,
        )
        assert proc.returncode == 0, proc.stderr
        report = json.loads(proc.stdout)
        assert report["render_tier"] == tier
        assert report["width"] == exp_w
        assert report["height"] == exp_h
        assert report["logical_width"] == 1080
        assert report["logical_height"] == 1920
        assert report["fps"] == exp_fps
        assert report["frame_count"] == 2 * exp_fps

    # Static hygiene: zero Math.random / innerHTML / eval across new C1a ESM modules
    for path in (
        ENGINE_DIR / "entity_registry.mjs",
        ENGINE_DIR / "choreography_timeline.mjs",
        ENGINE_DIR / "stage_camera.mjs",
    ):
        src = path.read_text(encoding="utf-8")
        for forbidden in ("Math.random", "innerHTML", "outerHTML", "eval(", "new Function"):
            assert forbidden not in src, f"Forbidden token {forbidden!r} in {path.name}"
