"""Wave 4 (PR A): Keyframe Core, Cinema Camera, Flexible Cuts & 7 Health Fixes."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from persiancraft.core.capsules import RenderProfileSpec
from persiancraft.core.domain import BeatSpec, ProjectMeta, ProjectSpecV1, WordTimelineV1
from persiancraft.pipeline.preview_queue import compute_project_revision_digest
from persiancraft.pipeline.runner import _build_timed_render_beats
from persiancraft.providers.director.adapters import MarkdownVideoDirector

REPO_ROOT = Path(__file__).resolve().parents[1]
RENDERER_DIR = REPO_ROOT / "renderer"
ENGINE_DIR = RENDERER_DIR / "engine"
SCENES_DIR = RENDERER_DIR / "scenes"
TEMPLATES_DIR = RENDERER_DIR / "templates"


def _run_node_esm_json(script: str) -> dict[str, Any]:
    node_bin = shutil.which("node")
    assert node_bin, "Node 22 executable not found on PATH"
    proc = subprocess.run(  # noqa: S603
        [node_bin, "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, (
        f"Node ESM failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert lines, f"Node ESM produced empty output. STDERR:\n{proc.stderr}"
    return json.loads(lines[-1])


def test_motion_tokens_and_keyframes_determinism() -> None:
    mt_url = (ENGINE_DIR / "motion_tokens.mjs").as_uri()
    kf_url = (ENGINE_DIR / "keyframes.mjs").as_uri()
    script = f"""
import {{
  evaluateCubicBezier,
  evaluateEasing,
  resolveMotionProfileForTone,
}} from {json.dumps(mt_url)};
import {{
  evaluateDiscreteTrack,
  evaluateObjectTrack,
  evaluateScalarTrack,
  normalizeKeyframes,
}} from {json.dumps(kf_url)};

const bezMid = evaluateCubicBezier(0.5, 0.42, 0, 0.58, 1);
const holdVal = evaluateEasing("hold", 0.75);
const overMid = evaluateEasing("anticipate_overshoot", 0.85);
const steppedA = evaluateEasing("stepped_12fps", 0.21, {{ durationMs: 1000 }});
const steppedB = evaluateEasing("stepped_12fps", 0.22, {{ durationMs: 1000 }});
const toneFast = resolveMotionProfileForTone("fast_viral");

const scalarTrack = [
  {{ t_ms: 0, value: 10, ease: "hold" }},
  {{ t_ms: 500, value: 100, ease: "linear" }},
  {{ t_ms: 1000, value: 200, ease: "overshoot" }},
];
const sHold = evaluateScalarTrack(scalarTrack, 250, 0);
const sStart = evaluateScalarTrack(scalarTrack, 500, 0);
const sMid = evaluateScalarTrack(scalarTrack, 750, 0);
const sEnd = evaluateScalarTrack(scalarTrack, 1000, 0);
const sMidAgain = evaluateScalarTrack(scalarTrack, 750, 0);

const hugeTrack = Array.from({{ length: 200 }}, (_, i) => ({{ t_ms: i * 10, value: i }}));
const cappedLen = normalizeKeyframes(hugeTrack).length;

const poseTrack = [
  {{ t_ms: 0, value: "idle_confident", hold: true }},
  {{ t_ms: 400, value: "stamp_slam", ease: "spring_bouncy", transition_ms: 200 }},
  {{ t_ms: 1200, value: "point_up_eureka", hold: true }},
];
const p0 = evaluateDiscreteTrack(poseTrack, 200, "idle");
const p1Mid = evaluateDiscreteTrack(poseTrack, 500, "idle");
const p2 = evaluateDiscreteTrack(poseTrack, 1300, "idle");

const objTrack = [
  {{ at: 0, x: 0, zoom: 1.0, spotlight: 0, label: "year3", ease: "linear" }},
  {{ at: 1, x: 0.1, zoom: 1.5, spotlight: 0.8, label: "year5", ease: "linear" }},
];
const oMid = evaluateObjectTrack(
  objTrack,
  1000,
  {{ x: 0, zoom: 1, spotlight: 0, label: "year1" }},
  {{ durationMs: 2000, bounds: {{ zoom: [0.5, 2.0] }} }},
);

console.log(JSON.stringify({{
  bezMid, holdVal, overMid, steppedA, steppedB, toneFast,
  sHold, sStart, sMid, sEnd, sMidAgain, cappedLen,
  p0, p1Mid, p2, oMid,
}}));
"""
    res = _run_node_esm_json(script)
    assert abs(res["bezMid"] - 0.5) < 0.02
    assert res["holdVal"] == 0
    assert res["overMid"] > 1.0
    assert res["steppedA"] == res["steppedB"]
    assert res["toneFast"]["spring"] == "snappy"
    assert res["sHold"] == 10
    assert res["sStart"] == 100
    assert 100 < res["sMid"] <= 260
    assert res["sEnd"] == 200
    assert res["sMid"] == res["sMidAgain"]
    assert res["cappedLen"] == 64
    assert res["p0"]["value"] == "idle_confident"
    assert res["p1Mid"]["value"] == "stamp_slam"
    assert res["p1Mid"]["prevValue"] == "idle_confident"
    assert 0 < res["p1Mid"]["transitionProgress"] <= 1.25
    assert res["p2"]["value"] == "point_up_eureka"
    assert res["p2"]["transitionProgress"] == 1
    assert abs(res["oMid"]["x"] - 0.05) < 1e-4
    assert abs(res["oMid"]["zoom"] - 1.25) < 1e-4
    assert res["oMid"]["label"] == "year3"


def test_proj3d_parallax_and_projection_bounds() -> None:
    p3d_url = (ENGINE_DIR / "proj3d.mjs").as_uri()
    script = f"""
import {{
  DEPTH_PLANES,
  computeParallaxOffset,
  projectPoint3D,
  projectVertexList,
  sortFacesFarToNear,
}} from {json.dumps(p3d_url)};

const cam = {{ x: 100, y: -40, zoom: 1.2 }};
const bg = computeParallaxOffset(cam, DEPTH_PLANES.BACKGROUND);
const mid = computeParallaxOffset(cam, DEPTH_PLANES.MIDGROUND);
const fg = computeParallaxOffset(cam, DEPTH_PLANES.FOREGROUND);

const cam3 = {{ x: 0, y: 0, z: -900, yawDeg: 10, pitchDeg: -5, focalLength: 900 }};
const vp = {{ width: 1080, height: 1920 }};
const pt = projectPoint3D({{ x: 120, y: -60, z: 0 }}, cam3, vp);
const hugeVerts = Array.from({{ length: 800 }}, (_, i) => ({{ x: i, y: 0, z: i % 100 }}));
const projVerts = projectVertexList(hugeVerts, {{ x: 0, y: 0, z: -900, focalLength: 900 }}, vp);
const hugeFaces = Array.from({{ length: 400 }}, (_, i) => [0, 1, (i % 50) + 2]);
const sortedFaces = sortFacesFarToNear(hugeFaces, projVerts);
const ordered = sortedFaces[0].avgDepth >= sortedFaces[sortedFaces.length - 1].avgDepth;

console.log(JSON.stringify({{
  bg, mid, fg, pt,
  projLen: projVerts.length,
  faceLen: sortedFaces.length,
  ordered,
}}));
"""
    res = _run_node_esm_json(script)
    assert res["bg"]["parallaxFactor"] < res["mid"]["parallaxFactor"] < res["fg"]["parallaxFactor"]
    assert abs(res["bg"]["offsetX"]) < abs(res["mid"]["offsetX"]) < abs(res["fg"]["offsetX"])
    assert res["pt"]["visible"] is True
    assert res["projLen"] == 512
    assert res["faceLen"] == 256
    assert res["ordered"] is True


def test_stage_camera_presets_keyframes_and_continuous_handoff() -> None:
    cam_url = (ENGINE_DIR / "stage_camera.mjs").as_uri()
    script = f"""
import {{ SUPPORTED_CAMERA_PRESETS, evaluateStageCamera }} from {json.dumps(cam_url)};

const presetResults = {{}};
for (const preset of SUPPORTED_CAMERA_PRESETS) {{
  presetResults[preset] = evaluateStageCamera({{
    beat: {{ camera_preset: preset, props: {{}} }},
    localTimeMs: 1500,
    durationMs: 3000,
    width: 1080,
    height: 1920,
    fps: 30,
  }});
}}

const authored = evaluateStageCamera({{
  beat: {{
    props: {{
      camera_keyframes: [
        {{ t_ms: 0, x: 0, y: 0, zoom: 1.0, spotlight: 0.0, ease: "linear" }},
        {{ t_ms: 2000, x: -0.05, y: 0.04, zoom: 1.32, spotlight: 0.85, ease: "linear" }},
      ],
    }},
  }},
  localTimeMs: 1000,
  durationMs: 2000,
  width: 1080,
  height: 1920,
}});

const handoffStart = evaluateStageCamera({{
  beat: {{ camera_preset: "static", props: {{}} }},
  previousBeat: {{ camera_preset: "puppet_closeup", props: {{}} }},
  continuity: {{ continuedFromPrev: true, prevDurationMs: 2000 }},
  localTimeMs: 0,
  durationMs: 2000,
  width: 1080,
  height: 1920,
}});
const handoffLater = evaluateStageCamera({{
  beat: {{ camera_preset: "static", props: {{}} }},
  previousBeat: {{ camera_preset: "puppet_closeup", props: {{}} }},
  continuity: {{ continuedFromPrev: true, prevDurationMs: 2000 }},
  localTimeMs: 800,
  durationMs: 2000,
  width: 1080,
  height: 1920,
}});

console.log(JSON.stringify({{
  presetCount: SUPPORTED_CAMERA_PRESETS.length,
  staticIdentity: presetResults.static.isIdentity,
  zoomCalloutZoom: presetResults.zoom_callout.zoom,
  slowZoomInZoom: presetResults.slow_zoom_in.zoom,
  spotlightVal: presetResults.spotlight_dramatic.spotlight,
  authored,
  handoffStartZoom: handoffStart.zoom,
  handoffLaterZoom: handoffLater.zoom,
}}));
"""
    res = _run_node_esm_json(script)
    assert res["presetCount"] >= 15
    assert res["staticIdentity"] is True
    assert res["zoomCalloutZoom"] > 1.1
    assert res["slowZoomInZoom"] > 1.02
    assert res["spotlightVal"] > 0.5
    assert abs(res["authored"]["zoom"] - 1.16) < 0.01
    assert abs(res["authored"]["spotlight"] - 0.425) < 0.01
    assert res["handoffStartZoom"] > 1.25
    assert abs(res["handoffLaterZoom"] - 1.0) < 0.01


def test_cinema_transitions_continuity_and_jl_cut_offsets() -> None:
    reg_url = (SCENES_DIR / "registry.mjs").as_uri()
    bp_url = (SCENES_DIR / "blueprint_puppet.mjs").as_uri()
    script = f"""
import {{
  SUPPORTED_TRANSITIONS,
  computeTransitionAlpha,
  resolveActiveBeat,
}} from {json.dumps(reg_url)};
import {{ renderScene as renderPuppet }} from {json.dumps(bp_url)};

const transAudit = {{}};
for (const kind of SUPPORTED_TRANSITIONS) {{
  transAudit[kind] = computeTransitionAlpha(175, kind, 350, {{ fps: 30 }});
}}

const beatsFlow = [
  {{
    id: "b1", scene_type: "blueprint_puppet", start_ms: 0, end_ms: 2000,
    world_id: "office", camera_preset: "two_shot",
  }},
  {{
    id: "b2", scene_type: "blueprint_puppet", start_ms: 2000, end_ms: 4000,
    world_id: "office", transition_in: "camera_flow", camera_preset: "puppet_closeup",
  }},
];
const resolvedFlow = resolveActiveBeat(beatsFlow, 2100, 4000);

const beatsJL = [
  {{ id: "a", scene_type: "blueprint_puppet", start_ms: 0, end_ms: 2000 }},
  {{ id: "b", scene_type: "data_kpi_chart", start_ms: 2000, end_ms: 4000, visual_offset_ms: -300 }},
  {{
    id: "c", scene_type: "whiteboard_stroke",
    start_ms: 4000, end_ms: 6000, visual_offset_ms: 250,
  }},
];
const jlAt1800 = resolveActiveBeat(beatsJL, 1800, 6000).beat;
const jlAt4100 = resolveActiveBeat(beatsJL, 4100, 6000).beat;
const jlAt4300 = resolveActiveBeat(beatsJL, 4300, 6000).beat;

function makeSpyCtx() {{
  const calls = [];
  return {{
    calls,
    save() {{}}, restore() {{}}, translate() {{}}, rotate() {{}}, scale() {{}},
    beginPath() {{}}, closePath() {{}}, moveTo() {{}}, lineTo() {{}}, stroke() {{}}, fill() {{}},
    arc(x, y, r) {{ calls.push({{ op: "arc", x, y, r }}); }},
    ellipse() {{}}, roundRect() {{}}, fillRect() {{}},
    quadraticCurveTo(cx, cy, x, y) {{ calls.push({{ op: "quad", cx, cy, x, y }}); }},
    createLinearGradient() {{ return {{ addColorStop() {{}} }}; }},
    createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
  }};
}}
const spyFresh = makeSpyCtx();
renderPuppet(spyFresh, null, {{
  width: 1080, height: 1920, fps: 30, localTimeMs: 0, timeMs: 0,
  beat: {{ id: "b1", props: {{ puppet: {{ emotion: "excited" }} }} }},
  continuity: {{ continuedFromPrev: false }},
}});
const spyCont = makeSpyCtx();
renderPuppet(spyCont, null, {{
  width: 1080, height: 1920, fps: 30, localTimeMs: 0, timeMs: 2000,
  beat: {{ id: "b2", props: {{ puppet: {{ emotion: "excited" }} }} }},
  continuity: {{ continuedFromPrev: true }},
}});

const headFreshY = spyFresh.calls.find((c) => c.op === "arc" && Math.abs(c.r - 108) < 2)?.y;
const headContY = spyCont.calls.find((c) => c.op === "arc" && Math.abs(c.r - 108) < 2)?.y;
const quadCount = spyCont.calls.filter((c) => c.op === "quad").length;

console.log(JSON.stringify({{
  transitions: SUPPORTED_TRANSITIONS,
  whipTransform: transAudit.whip_pan_rtl.incomingTransform,
  irisClip: transAudit.iris_reveal.incomingClipPath,
  inkClip: transAudit.ink_wipe.incomingClipPath,
  matchScale: transAudit.match_morph.incomingScale,
  flowContinued: resolvedFlow.continuity.continuedFromPrev,
  flowInTransition: resolvedFlow.inTransition,
  flowChainStart: resolvedFlow.continuity.chainStartMs,
  jlCheck: [jlAt1800.id, jlAt4100.id, jlAt4300.id, jlAt1800.start_ms, jlAt4300.start_ms],
  headFreshY,
  headContY,
  quadCount,
}}));
"""
    res = _run_node_esm_json(script)
    expected_transitions = (
        "camera_flow",
        "whip_pan_rtl",
        "whip_pan_ltr",
        "match_morph",
        "ink_wipe",
        "iris_reveal",
    )
    for kind in expected_transitions:
        assert kind in res["transitions"]
    assert "scaleX(" in res["whipTransform"]
    assert res["irisClip"].startswith("circle(")
    assert res["inkClip"].startswith("polygon(")
    assert 0.94 <= res["matchScale"] <= 1.0
    assert res["flowContinued"] is True
    assert res["flowInTransition"] is False
    assert res["flowChainStart"] == 0
    assert res["jlCheck"] == ["b", "b", "c", 1700, 4250]
    assert res["headFreshY"] - res["headContY"] > 120
    assert res["quadCount"] >= 2


def test_bug1_eye_fsm_happy_excited_arch_not_sad() -> None:
    eye_url = (ENGINE_DIR / "eye_fsm.mjs").as_uri()
    script = f"""
import {{ evaluateEyeState }} from {json.dumps(eye_url)};
const out = {{}};
for (const emo of ["neutral", "happy", "excited", "surprised", "angry", "sad"]) {{
  out[emo] = evaluateEyeState({{ timeMs: 0, emotion: emo, seed: 42 }});
}}
console.log(JSON.stringify(out));
"""
    res = _run_node_esm_json(script)
    for emo in ("happy", "excited", "surprised"):
        assert abs(res[emo]["browTiltDeg"]) < 1.5
        assert res[emo]["browArchPx"] >= 8
    assert res["angry"]["browTiltDeg"] > res["surprised"]["browTiltDeg"]
    assert res["sad"]["browTiltDeg"] < -8


def test_bug2_overlays_no_cross_beat_speaker_or_sentence_caption_bleed() -> None:
    ov_url = (TEMPLATES_DIR / "overlays.js").as_uri()
    script = f"""
import {{ computeCaptionChunks, getActiveCaptionChunkText }} from {json.dumps(ov_url)};

const words = [
  {{ word: "سلام", display_word: "سلام", start_ms: 0, end_ms: 300, beat_id: "b1" }},
  {{ word: "دنیا", display_word: "دنیا", start_ms: 300, end_ms: 600, beat_id: "b1" }},
  {{ word: "انیمیشن", display_word: "انیمیشن", start_ms: 600, end_ms: 900, beat_id: "b1" }},
  {{ word: "فارسی", display_word: "فارسی", start_ms: 900, end_ms: 1180, beat_id: "b1" }},
  {{ word: "رشد", display_word: "رشد", start_ms: 1200, end_ms: 1500, beat_id: "b2" }},
  {{ word: "سرعت", display_word: "سرعت", start_ms: 1500, end_ms: 1800, beat_id: "b2" }},
  {{ word: "رندر", display_word: "رندر", start_ms: 1800, end_ms: 2100, beat_id: "b2" }},
];
const beatChunks = computeCaptionChunks(words, 3).map((c) =>
  words.slice(c.start, c.end).map((w) => w.display_word),
);
const activeAtB2 = getActiveCaptionChunkText({{ words }}, 1640, 3);

const multiWords = [
  {{ word: "عدد", display_word: "عدد", start_ms: 0, end_ms: 200, speaker_id: "a" }},
  {{ word: "3.14", display_word: "3.14", start_ms: 200, end_ms: 400, speaker_id: "a" }},
  {{ word: "است.", display_word: "است.", start_ms: 400, end_ms: 600, speaker_id: "a" }},
  {{ word: "حالا", display_word: "حالا", start_ms: 650, end_ms: 900, speaker_id: "a" }},
  {{ word: "بله", display_word: "بله", start_ms: 920, end_ms: 1100, speaker_id: "b" }},
  {{ word: "بعدش", display_word: "بعدش", start_ms: 1800, end_ms: 2000, speaker_id: "b" }},
];
const multiChunks = computeCaptionChunks(multiWords, 3).map((c) =>
  multiWords.slice(c.start, c.end).map((w) => w.display_word),
);

console.log(JSON.stringify({{ beatChunks, activeAtB2, multiChunks }}));
"""
    res = _run_node_esm_json(script)
    assert res["beatChunks"] == [
        ["سلام", "دنیا", "انیمیشن"],
        ["فارسی"],
        ["رشد", "سرعت", "رندر"],
    ]
    assert res["activeAtB2"] == "رشد سرعت رندر"
    assert "فارسی" not in res["activeAtB2"]
    assert res["multiChunks"] == [["عدد", "3.14", "است."], ["حالا"], ["بله"], ["بعدش"]]


def test_bug3_whiteboard_safe_zone_and_bug6_all_10_scenes_use_safe_props() -> None:
    scene_files = sorted(p for p in SCENES_DIR.glob("*.mjs") if p.name != "registry.mjs")
    assert len(scene_files) == 10
    for sf in scene_files:
        text = sf.read_text(encoding="utf-8")
        assert "safe_props.mjs" in text, f"{sf.name} missing safe_props.mjs"

    wb_url = (SCENES_DIR / "whiteboard_stroke.mjs").as_uri()
    kpi_url = (SCENES_DIR / "data_kpi_chart.mjs").as_uri()
    script = f"""
import {{ renderScene as renderWB }} from {json.dumps(wb_url)};
import {{ renderScene as renderKPI }} from {json.dumps(kpi_url)};

class MockEl {{
  constructor(tag) {{
    this.tagName = tag;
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
function makeDoc() {{
  const doc = {{
    createElement(tag) {{ const e = new MockEl(tag); e.ownerDocument = doc; return e; }},
    createElementNS(_ns, tag) {{ const e = new MockEl(tag); e.ownerDocument = doc; return e; }},
  }};
  return doc;
}}
const doc = makeDoc();
const wbHost = doc.createElement("div");
const steps = [{{ label: "۱" }}, {{ label: "۲" }}, {{ label: "۳" }}];
renderWB(null, wbHost, {{
  width: 540, height: 960, fps: 30, localTimeMs: 3000, durationMs: 3000,
  theme: {{ palette: {{ bg: "red; url(evil)", accent: "#2563eb" }} }},
  beat: {{ props: {{ title: "معماری", steps }} }},
}});
const svg = wbHost.children.find((c) => c.tagName === "svg");
const rects = svg.children.filter((c) => c.tagName === "rect");
const bottoms = rects.map((r) => (Number(r.attrs.y) + Number(r.attrs.height)) / 960);
const maxBottomRatio = Math.max(...bottoms);

const kpiHost = doc.createElement("div");
const hugeBars = Array.from({{ length: 200 }}, (_, i) => ({{ label: "b" + i, value: i + 1 }}));
renderKPI(null, kpiHost, {{
  width: 1080, height: 1920, fps: 30, localTimeMs: 1500, durationMs: 3000,
  theme: {{ palette: {{ bg: "javascript:alert(1)" }} }},
  beat: {{ props: {{ mode: "bar_stagger", bars: hugeBars }} }},
}});
const kpiChildren = kpiHost.children.length;

console.log(JSON.stringify({{ rectCount: rects.length, maxBottomRatio, kpiChildren }}));
"""
    res = _run_node_esm_json(script)
    assert res["rectCount"] == 3
    assert res["maxBottomRatio"] <= 0.705
    assert res["kpiChildren"] <= 80


def test_python_domain_runner_videomd_and_preview_digest_wiring() -> None:
    b1 = BeatSpec(
        id="beat_1",
        index=0,
        display_text="شروع داستان.",
        tts_text="شروع داستان.",
        camera_preset="two_shot",
        world_id="office_main",
        transition_in="cut",
    )
    b2 = BeatSpec(
        id="beat_2",
        index=1,
        display_text="ادامه بدون کات.",
        tts_text="ادامه بدون کات.",
        camera_preset="puppet_closeup",
        world_id="office_main",
        transition_in="camera_flow",
        visual_offset_ms=-250,
    )
    b3 = BeatSpec(
        id="beat_3",
        index=2,
        display_text="ویپ‌پن به نمودار.",
        tts_text="ویپ‌پن به نمودار.",
        scene_type="data_kpi_chart",
        transition_in="whip_pan_rtl",
        transition_ms=300,
        visual_offset_ms=200,
    )
    with pytest.raises(ValidationError):
        BeatSpec(
            id="bad_offset",
            index=0,
            display_text="تست",
            tts_text="تست",
            visual_offset_ms=900,
        )

    # VIDEO.md round-trip preserves camera_preset, visual_offset_ms, world_id & new transitions
    director = MarkdownVideoDirector()
    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="wave4_cinema", title="Wave 4 Cinema"),
        beats=[b1, b2, b3],
    )
    md_text = director.dump_video_md(spec)
    assert "- world_id: office_main" in md_text
    assert "- visual_offset_ms: -250" in md_text
    assert "- transition_in: camera_flow" in md_text
    parsed = director.parse_video_md(md_text)
    assert parsed.beats[1].camera_preset == "puppet_closeup"
    assert parsed.beats[1].world_id == "office_main"
    assert parsed.beats[1].visual_offset_ms == -250
    assert parsed.beats[1].transition_in == "camera_flow"
    assert parsed.beats[2].transition_in == "whip_pan_rtl"
    assert parsed.beats[2].visual_offset_ms == 200

    # runner._build_timed_render_beats serializes camera_preset, visual_offset_ms, world_id
    enriched = _build_timed_render_beats(
        spec,
        word_timeline=WordTimelineV1(
            source_aligner="wave4_test",
            total_duration_ms=6000,
            words=[],
        ),
        total_duration_ms=6000,
        assets_map={},
        render_profile=RenderProfileSpec(),
    )
    assert enriched[0]["camera_preset"] == "two_shot"
    assert enriched[0]["world_id"] == "office_main"
    assert enriched[1]["camera_preset"] == "puppet_closeup"
    assert enriched[1]["visual_offset_ms"] == -250
    assert enriched[1]["transition_in"] == "camera_flow"

    # preview_queue digest invalidates on visual_offset_ms / world_id changes
    d_base = compute_project_revision_digest(spec)
    spec_changed = spec.model_copy(
        update={
            "beats": [
                b1,
                b2.model_copy(update={"visual_offset_ms": 150}),
                b3,
            ]
        }
    )
    assert compute_project_revision_digest(spec_changed) != d_base
