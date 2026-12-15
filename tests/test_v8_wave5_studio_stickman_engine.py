"""Wave 5 (PR B): Studio Keyframed Stickman Character Engine & 3-Plane Environments."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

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
    assert proc.returncode == 0, f"Node ESM failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert lines, f"Node ESM produced empty output. STDERR:\n{proc.stderr}"
    return json.loads(lines[-1])


def test_ink_stroke_coherent_boil_invariance_and_capsule_math() -> None:
    ink_url = (ENGINE_DIR / "ink_stroke.mjs").as_uri()
    script = f"""
import {{
  coherentStrokeNoise,
  computeBoilTick,
  drawArticulatedLimb,
  drawCelShadedOval,
  traceTaperedCapsule,
}} from {json.dumps(ink_url)};

const nA = coherentStrokeNoise(11, 3, 5);
const nB = coherentStrokeNoise(11, 3, 5);
const nDiffTick = coherentStrokeNoise(11, 3, 6);
const tickA = computeBoilTick(500, 6);
const tickB = computeBoilTick(540, 6);
const tickOff = computeBoilTick(500, 0);

let ops = 0;
let nanFound = false;
const guardNum = (...nums) => {{
  for (const v of nums) {{
    if (typeof v === "number" && !Number.isFinite(v)) nanFound = true;
  }}
  ops += 1;
}};
const ctx = {{
  save() {{}}, restore() {{}}, clip() {{}}, beginPath() {{}}, closePath() {{}},
  stroke() {{ ops += 1; }}, fill() {{ ops += 1; }},
  moveTo(x, y) {{ guardNum(x, y); }},
  lineTo(x, y) {{ guardNum(x, y); }},
  quadraticCurveTo(a, b, c, d) {{ guardNum(a, b, c, d); }},
  arc(x, y, r, s, e) {{ guardNum(x, y, r, s, e); }},
  ellipse(x, y, rx, ry, rot, s, e) {{ guardNum(x, y, rx, ry, rot, s, e); }},
}};

traceTaperedCapsule(ctx, 10, 20, 90, 140, 18, 12);
traceTaperedCapsule(ctx, 10, 20, 10, 20, 18, 12);
drawArticulatedLimb(ctx, {{ x: 0, y: 0 }}, {{ x: 30, y: 40 }}, {{ x: 75, y: 65 }}, {{
  innerWidth: 10, outlineWidth: 3, curved: false, wobblePx: 1.5, strokeId: 7, boilTick: 2,
}});
drawArticulatedLimb(ctx, {{ x: 0, y: 0 }}, {{ x: 30, y: 40 }}, {{ x: 75, y: 65 }}, {{
  innerWidth: 10, curved: true,
}});
drawCelShadedOval(ctx, 100, 100, 48, 44, {{
  fill: "#f2cfa9", shadow: "rgba(0,0,0,0.2)", highlight: "rgba(255,255,255,0.4)", stroke: "#18181b",
}});

console.log(JSON.stringify({{ nA, nB, nDiffTick, tickA, tickB, tickOff, ops, nanFound }}));
"""
    res = _run_node_esm_json(script)
    assert res["nA"] == res["nB"]
    assert -1.0 <= res["nA"] <= 1.0
    assert res["nA"] != res["nDiffTick"]
    assert res["tickA"] == res["tickB"]
    assert res["tickOff"] == 0
    assert res["ops"] > 10
    assert res["nanFound"] is False


def test_char_keyframes_25_poses_aliases_tracks_and_zero_skate_walk() -> None:
    ck_url = (ENGINE_DIR / "char_keyframes.mjs").as_uri()
    script = f"""
import {{
  KEY_POSES,
  SUPPORTED_KEY_POSES,
  computeFootfallPlantsMs,
  evaluateActorKeyframes,
  evaluatePathStep,
  locomotionRamp,
  mixKeyPoses,
}} from {json.dumps(ck_url)};

const rampVals = [0, 250, 500, 750, 1000].map((t) => locomotionRamp(t, 0, 1000));
const rampMonotonic = rampVals.every((v, i) => i === 0 || v >= rampVals[i - 1]);

// Stance foot invariant: stanceU MUST remain constant within a single step -> 0.000px foot skate
const stepSamples = [0.02, 0.08, 0.14, 0.22].map((u) => evaluatePathStep(u, 4));
const stanceLocked = stepSamples.every((s) => s.stanceU === stepSamples[0].stanceU);
const swingAdvances = stepSamples[3].swingU > stepSamples[0].swingU;

const plants = computeFootfallPlantsMs(0, 2000, 6, 30);
const plantsStrictlyInc = plants.every((t, i) => i === 0 || t > plants[i - 1]);

const mixed = mixKeyPoses(KEY_POSES.idle_confident, KEY_POSES.celebrate_arms_up, 0.5);

// Test BOTH flat pose_keyframes AND nested keyframes shorthand + `t` ms + path locomotion + aliases
const actorNested = {{
  x: 0.2,
  facing: "left",
  path: {{ from_x: 0.2, to_x: 0.8, start_ms: 0, end_ms: 1000 }},
  keyframes: {{
    pose: [
      {{ t: 0, value: "shrug" }},
      {{ t: 500, value: "celebrate_both_up", transition_ms: 150 }},
    ],
    emotion: [
      {{ t: 0, value: "neutral" }},
      {{ t: 500, value: "happy" }},
    ],
    eye_style: [
      {{ t: 500, value: "happy_arc" }},
    ],
    vfx: [
      {{ t: 0, value: "question" }},
      {{ t: 500, value: "" }},
    ],
    prop: [
      {{ t: 0, value: "stamp", hand: "left", label: "LOSS" }},
    ],
  }},
}};

const tEarly = {{ localTimeMs: 200, bundleClockMs: 200, durationMs: 1200, fps: 30, seed: 7 }};
const tLate = {{ localTimeMs: 800, bundleClockMs: 800, durationMs: 1200, fps: 30, seed: 7 }};
const eEarly = evaluateActorKeyframes(actorNested, tEarly);
const eLate1 = evaluateActorKeyframes(actorNested, tLate);
const eEarlyAgain = evaluateActorKeyframes(actorNested, tEarly);
const eLate2 = evaluateActorKeyframes(actorNested, tLate);

const actorFlat = {{
  pose_keyframes: [
    {{ t_ms: 0, value: "desk_lean_forward" }},
    {{ t_ms: 400, value: "stamp_slam", transition_ms: 120 }},
  ],
  face_keyframes: [
    {{ t_ms: 0, emotion: "neutral", vfx: "sweat" }},
    {{ t_ms: 400, emotion: "angry", vfx: "anger_vein" }},
  ],
  prop_keyframes: [
    {{ t_ms: 400, prop: "gavel", hand: "right" }},
  ],
}};
const flatLate = evaluateActorKeyframes(
  actorFlat,
  {{ localTimeMs: 700, bundleClockMs: 700, durationMs: 1200 }},
);

const sameEarly = JSON.stringify(eEarly) === JSON.stringify(eEarlyAgain);
const sameLate = JSON.stringify(eLate1) === JSON.stringify(eLate2);

console.log(JSON.stringify({{
  poseCount: SUPPORTED_KEY_POSES.length,
  rampStart: rampVals[0],
  rampEnd: rampVals[4],
  rampMonotonic,
  stanceLocked,
  swingAdvances,
  plantCount: plants.length,
  plantsStrictlyInc,
  mixedArm: mixed.rArm[0],
  eEarly,
  eLate1,
  deterministicSeek: sameEarly && sameLate,
  flatLate,
}}));
"""
    res = _run_node_esm_json(script)
    assert res["poseCount"] >= 25
    assert res["rampStart"] == 0
    assert res["rampEnd"] == 1
    assert res["rampMonotonic"] is True
    assert res["stanceLocked"] is True
    assert res["swingAdvances"] is True
    assert res["plantCount"] >= 4
    assert res["plantsStrictlyInc"] is True
    assert abs(res["mixedArm"]) > 0.5
    assert res["eEarly"]["poseName"] == "shrug"
    assert res["eEarly"]["emotion"] == "neutral"
    assert res["eEarly"]["vfx"] == "question"
    assert res["eEarly"]["prop"] == "stamp"
    assert res["eEarly"]["propHand"] == "left"
    assert res["eLate1"]["poseName"] == "celebrate_both_up"
    assert res["eLate1"]["emotion"] == "happy"
    assert res["eLate1"]["eyeStyle"] == "happy_arc"
    assert res["eLate1"]["vfx"] == ""
    assert res["eLate1"]["xNorm"] > res["eEarly"]["xNorm"] + 0.3
    assert res["deterministicSeek"] is True
    assert res["flatLate"]["poseName"] == "stamp_slam"
    assert res["flatLate"]["emotion"] == "angry"
    assert res["flatLate"]["vfx"] == "anger_vein"
    assert res["flatLate"]["prop"] == "gavel"


def test_scene_environments_7_sets_bidi_and_plate_allowlist_security() -> None:
    env_url = (ENGINE_DIR / "scene_environments.mjs").as_uri()
    script = f"""
import {{
  SUPPORTED_ENVIRONMENTS,
  renderEnvironmentBackground,
  renderEnvironmentForeground,
  sanitizePlateAssetUrl,
}} from {json.dumps(env_url)};

const textDraws = [];
function makeCtx() {{
  const c = {{
    direction: "rtl",
    save() {{}}, restore() {{}}, translate() {{}}, rotate() {{}}, scale() {{}}, clip() {{}},
    beginPath() {{}}, closePath() {{}}, moveTo() {{}}, lineTo() {{}}, stroke() {{}}, fill() {{}},
    arc() {{}}, ellipse() {{}}, roundRect() {{}}, rect() {{}}, fillRect() {{}},
    createLinearGradient() {{ return {{ addColorStop() {{}} }}; }},
    createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
    measureText(s) {{ return {{ width: String(s).length * 10 }}; }},
    fillText(text) {{ textDraws.push({{ text, dir: c.direction }}); }},
  }};
  return c;
}}

const ctx = makeCtx();
for (const envType of SUPPORTED_ENVIRONMENTS) {{
  const envCfg = {{
    kpi_boards: envType === "office_desk" ? [{{ label: "NET LOSS", value: "-$420M" }}] : [],
    calendar: envType === "office_desk" ? {{ header: "YEAR", label: "5" }} : undefined,
    desk_stamp: envType === "office_desk" ? {{ text: "LOSS" }} : undefined,
    callout_pills: [{{ text: "۱۵ سال استهلاک", x: 0.5, y: 0.14 }}],
    bg_plate: "office_bg.png",
    fg_plate: "desk_fg.png",
  }};
  renderEnvironmentBackground(ctx, {{
    envType,
    envCfg,
    bundleAssets: {{ "office_bg.png": true, "desk_fg.png": true }},
    width: 540,
    height: 960,
    floorY: 643,
    scale: 0.5,
    camera: {{ x: 10, y: -5, zoom: 1.05 }},
    localTimeMs: 500,
    durationMs: 2000,
  }});
  renderEnvironmentForeground(ctx, {{
    envType,
    envCfg,
    bundleAssets: {{ "office_bg.png": true, "desk_fg.png": true }},
    width: 540,
    height: 960,
    floorY: 643,
    scale: 0.5,
    localTimeMs: 500,
    durationMs: 2000,
  }});
}}

const allowMap = {{ "plates/studio_bg.png": "/abs/disk/path" }};
const sec = {{
  allowed: sanitizePlateAssetUrl("plates/studio_bg.png", allowMap),
  allowedPrefixed: sanitizePlateAssetUrl("/assets/plates/studio_bg.png", allowMap),
  undeclared: sanitizePlateAssetUrl("plates/other.png", allowMap),
  traversal: sanitizePlateAssetUrl("/assets/../etc/passwd", allowMap),
  encodedTraversal: sanitizePlateAssetUrl("/assets/%2e%2e/secret.env", allowMap),
  fileScheme: sanitizePlateAssetUrl("file:///etc/passwd", allowMap),
  httpScheme: sanitizePlateAssetUrl("https://evil.example/a.png", allowMap),
  dataScheme: sanitizePlateAssetUrl("data:image/png;base64,AAAA", allowMap),
  jsScheme: sanitizePlateAssetUrl("javascript:alert(1)", allowMap),
  backslash: sanitizePlateAssetUrl("plates\\\\studio_bg.png", allowMap),
}};

const kpiDir = textDraws.find((d) => d.text === "-$420M")?.dir;
const persianDir = textDraws.find((d) => d.text === "۱۵ سال استهلاک")?.dir;

console.log(JSON.stringify({{
  envCount: SUPPORTED_ENVIRONMENTS.length,
  kpiDir,
  persianDir,
  sec,
}}));
"""
    res = _run_node_esm_json(script)
    assert res["envCount"] == 18
    assert res["kpiDir"] == "ltr"
    assert res["persianDir"] == "rtl"
    assert res["sec"]["allowed"] == "/assets/plates/studio_bg.png"
    assert res["sec"]["allowedPrefixed"] == "/assets/plates/studio_bg.png"
    for blocked in (
        "undeclared",
        "traversal",
        "encodedTraversal",
        "fileScheme",
        "httpScheme",
        "dataScheme",
        "jsScheme",
        "backslash",
    ):
        assert res["sec"][blocked] is None, f"Security bypass on {blocked}"


def test_char_anatomy_3_archetypes_8_outfits_8_hands_left_mirror_and_grounding() -> None:
    ca_url = (ENGINE_DIR / "char_anatomy.mjs").as_uri()
    ck_url = (ENGINE_DIR / "char_keyframes.mjs").as_uri()
    script = f"""
import {{
  SUPPORTED_CHARACTER_STYLES,
  SUPPORTED_HAND_POSES,
  SUPPORTED_OUTFITS,
  renderSpeechBalloonsDom,
  renderStudioActor,
}} from {json.dumps(ca_url)};
import {{ SUPPORTED_KEY_POSES, evaluateActorKeyframes }} from {json.dumps(ck_url)};

function makeMockCtx() {{
  return {{
    direction: "rtl",
    save() {{}}, restore() {{}}, translate() {{}}, rotate() {{}}, scale() {{}}, clip() {{}},
    beginPath() {{}}, closePath() {{}}, moveTo() {{}}, lineTo() {{}}, quadraticCurveTo() {{}},
    stroke() {{}}, fill() {{}}, arc() {{}}, ellipse() {{}},
    roundRect() {{}}, rect() {{}}, fillRect() {{}},
    fillText() {{}},
  }};
}}

const ctx = makeMockCtx();
const floorY = 640;
let maxFootOverrun = -1e9;
for (const style of SUPPORTED_CHARACTER_STYLES) {{
  for (const outfit of SUPPORTED_OUTFITS) {{
    const ep = evaluateActorKeyframes({{ pose: "stamp_slam", prop: "stamp" }}, {{
      localTimeMs: 400, bundleClockMs: 400, durationMs: 2000,
    }});
    const m = renderStudioActor(ctx, {{
      actorCfg: {{
        character_style: style,
        outfit,
        hair: "short",
        accessory: "glasses_round",
        jersey_number: "23",
      }},
      evalPose: ep,
      width: 540,
      height: 960,
      floorY,
      scale: 0.5,
      mouthPose: {{ viseme: "D", jawOpen: 0.65, width: 0.8, roundness: 0.2, teethTop: 0.5 }},
      acting: {{ lidScale: 1, leftBrowLiftPx: 2, rightBrowLiftPx: 2, headTiltDeg: 3 }},
      bundleClockMs: 400,
      seed: 42,
      isDarkBg: style === "kinetic_silhouette",
    }});
    maxFootOverrun = Math.max(maxFootOverrun, m.footY - floorY);
  }}
}}

// Check grounding across ALL 25+ poses
for (const poseName of SUPPORTED_KEY_POSES) {{
  const ep = evaluateActorKeyframes(
    {{ pose: poseName }},
    {{ localTimeMs: 300, bundleClockMs: 300, durationMs: 2000 }},
  );
  const m = renderStudioActor(ctx, {{
    actorCfg: {{ character_style: "studio_cel", outfit: "suit_tie" }},
    evalPose: ep,
    width: 540, height: 960, floorY, scale: 0.5,
    mouthPose: {{ viseme: "X", jawOpen: 0, width: 0.6, roundness: 0 }},
    acting: {{ lidScale: 1, leftBrowLiftPx: 0, rightBrowLiftPx: 0 }},
    bundleClockMs: 300, seed: 1,
  }});
  maxFootOverrun = Math.max(maxFootOverrun, m.footY - floorY);
}}

// Verify left/right arm mirroring on `explain_point_right`
const mirrorTiming = {{ localTimeMs: 500, bundleClockMs: 500, durationMs: 2000 }};
const calmAct = {{ lidScale: 1, leftBrowLiftPx: 0, rightBrowLiftPx: 0 }};
const rightEp = evaluateActorKeyframes(
  {{ facing: "right", pose: "explain_point_right", prop: "pointer_stick" }},
  mirrorTiming,
);
const rightM = renderStudioActor(ctx, {{
  actorCfg: {{ facing: "right" }}, evalPose: rightEp, width: 540, height: 960, floorY, scale: 0.5,
  mouthPose: {{ viseme: "X", jawOpen: 0 }}, acting: calmAct,
  bundleClockMs: 500, seed: 1,
}});
const leftEp = evaluateActorKeyframes(
  {{ facing: "left", pose: "explain_point_right", prop: "pointer_stick" }},
  mirrorTiming,
);
const leftM = renderStudioActor(ctx, {{
  actorCfg: {{ facing: "left" }}, evalPose: leftEp, width: 540, height: 960, floorY, scale: 0.5,
  mouthPose: {{ viseme: "X", jawOpen: 0 }}, acting: calmAct,
  bundleClockMs: 500, seed: 1,
}});

// Speech balloons DOM safety & cap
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
}}
const doc = {{
  createElement(tag) {{ const e = new MockEl(tag); e.ownerDocument = doc; return e; }},
  createTextNode(t) {{ return {{ nodeType: 3, textContent: t }}; }},
}};
const host = doc.createElement("div");
const manyBalloons = Array.from({{ length: 20 }}, (_, i) => ({{
  actor_id: "a0", text: `مبلغ $420M #${{i}}`,
}}));
renderSpeechBalloonsDom(host, manyBalloons, {{ a0: rightM, __default: rightM }}, 540, 960);
const hasBdi = host.children[0].children.some((c) => c.tagName === "bdi" && c.attrs.dir === "ltr");

console.log(JSON.stringify({{
  stylesCount: SUPPORTED_CHARACTER_STYLES.length,
  outfitsCount: SUPPORTED_OUTFITS.length,
  handsCount: SUPPORTED_HAND_POSES.length,
  maxFootOverrun,
  rightPointsRight: rightM.propAnchor.x > rightM.headCenter.x + 15,
  leftPointsLeft: leftM.propAnchor.x < leftM.headCenter.x - 15,
  balloonCount: host.children.length,
  hasBdi,
  balloonCentered: host.children[0].style.transform === "translateX(-50%)",
}}));
"""
    res = _run_node_esm_json(script)
    assert res["stylesCount"] == 3
    assert res["outfitsCount"] == 8
    assert res["handsCount"] == 24
    assert res["maxFootOverrun"] <= 0.5
    assert res["rightPointsRight"] is True
    assert res["leftPointsLeft"] is True
    assert res["balloonCount"] == 8
    assert res["hasBdi"] is True
    assert res["balloonCentered"] is True


def test_blueprint_puppet_opt_in_stickman_multi_actor_and_legacy_parity() -> None:
    bp_url = (SCENES_DIR / "blueprint_puppet.mjs").as_uri()
    reg_url = (SCENES_DIR / "registry.mjs").as_uri()
    script = f"""
import {{ renderScene }} from {json.dumps(bp_url)};
import {{ SCENE_TYPES }} from {json.dumps(reg_url)};

function makeCtx() {{
  return {{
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
}}

// 1. Legacy path (rig_mode omitted) remains 100% backward compatible
const legacyRes = renderScene(makeCtx(), null, {{
  width: 1080, height: 1920, fps: 30, localTimeMs: 500, timeMs: 500,
  beat: {{ id: "b_leg", props: {{ puppet: {{ emotion: "happy" }} }} }},
}});

// 2. Opt-in stickman multi-actor with DoS cap (>4 actors capped to 4) & per-speaker lip-sync
const actors = Array.from({{ length: 7 }}, (_, i) => ({{
  id: `a_${{i}}`,
  speaker_id: i === 0 ? "sp_a" : "sp_b",
  character_style: i % 2 === 0 ? "studio_cel" : "comic_paper",
  outfit: "suit_tie",
  x: 0.2 + i * 0.15,
}}));
const stickRes = renderScene(makeCtx(), null, {{
  width: 540, height: 960, fps: 30, localTimeMs: 400, timeMs: 400, durationMs: 2000,
  bundleAssets: {{ "bg.png": true }},
  visemeTimebase: "bundle",
  visemeTracks: {{
    sp_a: [{{ start_ms: 0, end_ms: 1000, viseme: "D" }}],
    sp_b: [{{ start_ms: 0, end_ms: 1000, viseme: "F" }}],
  }},
  beat: {{
    id: "b_stick",
    props: {{
      rig_mode: "stickman",
      environment: "office_desk",
      environment_props: {{ bg_plate: "bg.png", fg_plate: "https://evil.test/x.png" }},
      actors,
    }},
  }},
}});

console.log(JSON.stringify({{
  sceneTypesLen: SCENE_TYPES.length,
  legacyRes,
  stickRes,
}}));
"""
    res = _run_node_esm_json(script)
    assert res["sceneTypesLen"] == 10
    assert res["legacyRes"]["sceneType"] == "blueprint_puppet"
    assert res["legacyRes"]["puppetEnabled"] is True
    assert "rigMode" not in res["legacyRes"]
    assert res["stickRes"]["rigMode"] == "stickman"
    assert res["stickRes"]["actorCount"] == 4
    assert res["stickRes"]["actors"][0]["viseme"] == "D"
    assert res["stickRes"]["actors"][1]["viseme"] == "F"
    assert res["stickRes"]["bgPlateUrl"] == "/assets/bg.png"
    assert res["stickRes"]["fgPlateUrl"] is None

    # Verify stage.html places sc-camera-atmosphere strictly below #sc-overlay-root (z-index: 10)
    stage_html = (TEMPLATES_DIR / "stage.html").read_text(encoding="utf-8")
    m = re.search(r'id="sc-camera-atmosphere"[^>]*z-index:\s*(\d+)', stage_html)
    assert m is not None
    assert int(m.group(1)) < 10


def test_zero_math_random_and_zero_innerhtml_across_wave5_modules() -> None:
    targets = [
        ENGINE_DIR / "ink_stroke.mjs",
        ENGINE_DIR / "char_keyframes.mjs",
        ENGINE_DIR / "scene_environments.mjs",
        ENGINE_DIR / "char_anatomy.mjs",
        SCENES_DIR / "blueprint_puppet.mjs",
    ]
    forbidden = ("Math.random", "innerHTML", "outerHTML", "eval(", "new Function")
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"Forbidden token {token!r} found in {path.name}"


# ---------------------------------------------------------------------------
# Phase 0 (PR B.1) Hardening F2P + P2P Regression Tests
# ---------------------------------------------------------------------------


def test_phase0_relative_parallax_fixes_inverted_double_motion() -> None:
    p3d_url = (ENGINE_DIR / "proj3d.mjs").as_uri()
    script = f"""
import {{
  DEPTH_PLANES,
  computeParallaxOffset,
  computeRelativeParallaxShift,
}} from {json.dumps(p3d_url)};

const cam = {{ x: 100, y: -50, zoom: 1.15 }};
const sky = computeRelativeParallaxShift(cam, DEPTH_PLANES.SKY);
const bg = computeRelativeParallaxShift(cam, DEPTH_PLANES.BACKGROUND);
const mid = computeRelativeParallaxShift(cam, DEPTH_PLANES.MIDGROUND);
const fg = computeRelativeParallaxShift(cam, DEPTH_PLANES.FOREGROUND);
const ots = computeRelativeParallaxShift(cam, DEPTH_PLANES.FOREGROUND_OTS);
const deepFar = computeParallaxOffset(cam, -800, 200);

console.log(JSON.stringify({{
  planes: DEPTH_PLANES,
  sky,
  bg,
  mid,
  fg,
  ots,
  deepFarFactor: deepFar.parallaxFactor,
  netSkyX: cam.x + sky.offsetX,
  netBgX: cam.x + bg.offsetX,
  netMidX: cam.x + mid.offsetX,
  netFgX: cam.x + fg.offsetX,
  netOtsX: cam.x + ots.offsetX,
}}));
"""
    res = _run_node_esm_json(script)
    assert res["planes"]["SKY"] < res["planes"]["BACKGROUND"] < res["planes"]["MID_BG"]
    assert res["planes"]["MID_BG"] < res["planes"]["MIDGROUND"] < res["planes"]["FOREGROUND"]
    assert res["planes"]["FOREGROUND"] < res["planes"]["FOREGROUND_OTS"]
    # Lowered clamp allows deep parallax < 0.35 (was previously clamped at 0.35)
    assert res["deepFarFactor"] < 0.25
    # Net screen motion inside CSS-camera-transformed .sc-scene-slot MUST satisfy:
    # SKY < BACKGROUND < MIDGROUND (100px) < FOREGROUND < FOREGROUND_OTS
    assert res["bg"]["offsetX"] < 0, "BG must counter-shift negatively (no 1.833x double motion)"
    assert res["mid"]["offsetX"] == 0
    assert res["fg"]["offsetX"] > 0
    assert res["netSkyX"] < res["netBgX"] < res["netMidX"] < res["netFgX"] < res["netOtsX"]
    assert abs(res["netMidX"] - 100.0) < 1e-3


def test_phase0_live_lipsync_round_teeth_shadow_isolation_and_z_sort() -> None:
    ca_url = (ENGINE_DIR / "char_anatomy.mjs").as_uri()
    ck_url = (ENGINE_DIR / "char_keyframes.mjs").as_uri()
    bp_url = (SCENES_DIR / "blueprint_puppet.mjs").as_uri()
    script = f"""
import {{ renderStudioActor }} from {json.dumps(ca_url)};
import {{ evaluateActorKeyframes }} from {json.dumps(ck_url)};
import {{ renderScene }} from {json.dumps(bp_url)};

function makeInspectCtx() {{
  const events = [];
  const c = {{
    direction: "rtl",
    fillStyle: "",
    strokeStyle: "",
    shadowColor: "transparent",
    shadowBlur: 0,
    maxShadowBlurSeen: 0,
    vfxShadowBlur: null,
    ellipseCount: 0,
    whiteTeethRects: 0,
    save() {{}}, restore() {{}}, translate() {{}}, rotate() {{}}, scale() {{}}, clip() {{}},
    beginPath() {{}}, closePath() {{}}, moveTo() {{}}, lineTo() {{}}, quadraticCurveTo() {{}},
    stroke() {{
      if (c.shadowBlur > c.maxShadowBlurSeen) c.maxShadowBlurSeen = c.shadowBlur;
      if (["#38bdf8", "#ef4444", "#facc15"].includes(c.strokeStyle)) {{
        c.vfxShadowBlur = c.shadowBlur;
      }}
    }},
    fill() {{
      if (c.shadowBlur > c.maxShadowBlurSeen) c.maxShadowBlurSeen = c.shadowBlur;
    }},
    arc() {{}},
    ellipse() {{ c.ellipseCount += 1; }},
    roundRect() {{}}, rect() {{}},
    fillRect() {{
      if (String(c.fillStyle).toLowerCase() === "#ffffff") c.whiteTeethRects += 1;
    }},
    createLinearGradient() {{ return {{ addColorStop() {{}} }}; }},
    createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
    measureText(s) {{ return {{ width: String(s).length * 10 }}; }},
    fillText() {{}},
    events,
  }};
  return c;
}}

const baseTiming = {{ localTimeMs: 400, bundleClockMs: 400, durationMs: 2000 }};
const calmAct = {{ lidScale: 1, leftBrowLiftPx: 0, rightBrowLiftPx: 0 }};

// 1. Live mouth_acting.mjs schema: `.round` triggers O-vowel ellipse
const ctxRound = makeInspectCtx();
const epIdle = evaluateActorKeyframes({{ pose: "idle_confident" }}, baseTiming);
renderStudioActor(ctxRound, {{
  actorCfg: {{ character_style: "studio_cel", outfit: "suit_tie" }},
  evalPose: epIdle, width: 540, height: 960, floorY: 640, scale: 0.5,
  mouthPose: {{ viseme: "F", jawOpen: 0.55, width: 0.48, round: 0.9, teeth: 0 }},
  acting: calmAct, bundleClockMs: 400, seed: 1,
}});
const ctxClosed = makeInspectCtx();
renderStudioActor(ctxClosed, {{
  actorCfg: {{ character_style: "studio_cel", outfit: "suit_tie" }},
  evalPose: epIdle, width: 540, height: 960, floorY: 640, scale: 0.5,
  mouthPose: {{ viseme: "X", jawOpen: 0.0, width: 0.6, round: 0.0, teeth: 0 }},
  acting: calmAct, bundleClockMs: 400, seed: 1,
}});

// 2. Live mouth_acting.mjs schema: `.teeth` triggers white upper teeth bar
const ctxTeeth = makeInspectCtx();
renderStudioActor(ctxTeeth, {{
  actorCfg: {{ character_style: "studio_cel", outfit: "suit_tie" }},
  evalPose: epIdle, width: 540, height: 960, floorY: 640, scale: 0.5,
  mouthPose: {{ viseme: "B", jawOpen: 0.5, width: 0.72, round: 0.1, teeth: 0.75 }},
  acting: calmAct, bundleClockMs: 400, seed: 1,
}});

// 3. Silhouette glow capped <= 10px AND reset to 0 before drawEmotionVfx
const ctxSil = makeInspectCtx();
const epVfx = evaluateActorKeyframes({{ pose: "idle_confident", vfx: "anger_vein" }}, baseTiming);
renderStudioActor(ctxSil, {{
  actorCfg: {{ character_style: "kinetic_silhouette", color: "#f97316" }},
  evalPose: epVfx, width: 1080, height: 1920, floorY: 1280, scale: 1.0,
  mouthPose: {{ viseme: "X", jawOpen: 0 }}, acting: calmAct,
  bundleClockMs: 400, seed: 1, isDarkBg: true,
}});

// 4. Explicit `y` positions actor vertically; omitted `y` preserves floorY
const epElevated = evaluateActorKeyframes({{ pose: "idle_confident", y: 0.5 }}, baseTiming);
const mElevated = renderStudioActor(makeInspectCtx(), {{
  actorCfg: {{ y: 0.5 }}, evalPose: epElevated, width: 540, height: 960, floorY: 640, scale: 0.5,
  mouthPose: {{ viseme: "X", jawOpen: 0 }}, acting: calmAct, bundleClockMs: 400, seed: 1,
}});

// 5. Multi-actor Z-depth painter sorting (back-to-front)
const zRes = renderScene(makeInspectCtx(), null, {{
  width: 540, height: 960, fps: 30, localTimeMs: 400, timeMs: 400, durationMs: 2000,
  beat: {{
    id: "b_zsort",
    props: {{
      rig_mode: "stickman",
      actors: [
        {{ id: "front_actor", x: 0.5, z_depth: 10 }},
        {{ id: "back_actor", x: 0.3, z_depth: -5 }},
        {{ id: "mid_actor", x: 0.7, z_depth: 2 }},
      ],
    }},
  }},
}});

console.log(JSON.stringify({{
  roundExtraEllipses: ctxRound.ellipseCount - ctxClosed.ellipseCount,
  teethWhiteRects: ctxTeeth.whiteTeethRects,
  silMaxBlur: ctxSil.maxShadowBlurSeen,
  silVfxBlur: ctxSil.vfxShadowBlur,
  elevatedFootY: mElevated.footY,
  drawOrder: zRes.drawOrder,
  reportIds: zRes.actors.map((a) => a.id),
}}));
"""
    res = _run_node_esm_json(script)
    assert res["roundExtraEllipses"] >= 1, "Live mouthPose.round must draw rounded O-vowel mouth"
    assert res["teethWhiteRects"] >= 1, "Live mouthPose.teeth must draw upper teeth bar"
    assert 0 < res["silMaxBlur"] <= 10.0, "Silhouette shadowBlur must be capped <= 10px"
    assert res["silVfxBlur"] == 0, "ctx.shadowBlur must be reset to 0 before drawEmotionVfx"
    assert 472.0 <= res["elevatedFootY"] <= 480.5, "Explicit y=0.5 must ground actor near 0.5*h"
    assert res["drawOrder"] == ["back_actor", "mid_actor", "front_actor"]
    assert res["reportIds"] == ["front_actor", "back_actor", "mid_actor"]


def test_phase0_stage_camera_dutch_overscan_and_complete_handoff() -> None:
    cam_url = (ENGINE_DIR / "stage_camera.mjs").as_uri()
    script = f"""
import {{ evaluateStageCamera }} from {json.dumps(cam_url)};

const dutch = evaluateStageCamera({{
  beat: {{
    props: {{
      camera_keyframes: [
        {{ t_ms: 0, x: 0, y: 0, zoom: 1.0, rotate_deg: 10 }},
        {{ t_ms: 1000, x: 0, y: 0, zoom: 1.0, rotate_deg: 10 }},
      ],
    }},
  }},
  localTimeMs: 500, durationMs: 1000, width: 1080, height: 1920,
}});

const flat = evaluateStageCamera({{
  beat: {{ camera_preset: "static", props: {{}} }},
  localTimeMs: 500, durationMs: 1000, width: 1080, height: 1920,
}});

const handoff = evaluateStageCamera({{
  beat: {{
    props: {{
      camera_keyframes: [
        {{
          t_ms: 0, spotlight: 0.2,
          spotlight_x: 0.5, spotlight_y: 0.5, spotlight_radius: 0.4, shake: 0,
        }},
        {{
          t_ms: 2000, spotlight: 0.2,
          spotlight_x: 0.5, spotlight_y: 0.5, spotlight_radius: 0.4, shake: 0,
        }},
      ],
    }},
  }},
  previousBeat: {{
    props: {{
      camera_keyframes: [
        {{
          t_ms: 0, spotlight: 0.8,
          spotlight_x: 0.2, spotlight_y: 0.25, spotlight_radius: 0.2, shake: 12,
        }},
        {{
          t_ms: 1000, spotlight: 0.8,
          spotlight_x: 0.2, spotlight_y: 0.25, spotlight_radius: 0.2, shake: 12,
        }},
      ],
    }},
  }},
  continuity: {{ continuedFromPrev: true, prevDurationMs: 1000 }},
  localTimeMs: 0, durationMs: 2000, width: 1080, height: 1920,
}});

console.log(JSON.stringify({{
  dutchZoom: dutch.zoom,
  expectedMinZoom: Math.cos((10 * Math.PI) / 180) + (1920 / 1080) * Math.sin((10 * Math.PI) / 180),
  flatIdentity: flat.isIdentity,
  handoffSpotX: handoff.spotlightX,
  handoffSpotY: handoff.spotlightY,
  handoffSpotR: handoff.spotlightRadius,
}}));
"""
    res = _run_node_esm_json(script)
    assert res["dutchZoom"] >= res["expectedMinZoom"] - 1e-4
    assert res["flatIdentity"] is True
    assert abs(res["handoffSpotX"] - 0.2) < 1e-3
    assert abs(res["handoffSpotY"] - 0.25) < 1e-3
    assert abs(res["handoffSpotR"] - 0.2) < 1e-3


def test_phase0_runner_nested_plate_allowlist_and_editorial_default_cut() -> None:
    from persiancraft.core.domain import BeatSpec, ProjectMeta, ProjectSpecV1, WordTimelineV1
    from persiancraft.pipeline.runner import _build_timed_render_beats, _sanitize_beat_scene_props

    assets_map = {
        "plates/bg.png": "plates/bg.png",
        "plates/fg.png": "plates/fg.png",
        "photos/hero.jpg": "photos/hero.jpg",
        "panels/p1.png": "panels/p1.png",
    }
    raw_props = {
        "background_url": "photos/hero.jpg",
        "bg_url": "https://evil.example/x.png",
        "product_url": "../secret.png",
        "environment_props": {
            "bg_plate": "plates/bg.png",
            "fg_plate": "plates/fg.png",
            "mid_plate": "plates/undeclared.png",
            "time_of_day": "night",
        },
        "panels": [
            {"image_url": "panels/p1.png", "caption": "فریم ۱"},
            {"image_url": "file:///etc/passwd", "caption": "فریم ۲"},
        ],
    }
    cleaned = _sanitize_beat_scene_props(raw_props, assets_map)
    assert cleaned["background_url"] == "/assets/photos/hero.jpg"
    assert "bg_url" not in cleaned
    assert "product_url" not in cleaned
    assert cleaned["environment_props"]["bg_plate"] == "/assets/plates/bg.png"
    assert cleaned["environment_props"]["fg_plate"] == "/assets/plates/fg.png"
    assert "mid_plate" not in cleaned["environment_props"]
    assert cleaned["environment_props"]["time_of_day"] == "night"
    assert cleaned["panels"][0]["image_url"] == "/assets/panels/p1.png"
    assert "image_url" not in cleaned["panels"][1]

    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="proj_p0_cut", title="Phase 0 Cut Defaults"),
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                display_text="بیت اول",
                tts_text="بیت اول",
                world_id="office",
            ),
            BeatSpec(
                id="b2",
                index=1,
                display_text="بیت دوم",
                tts_text="بیت دوم",
                world_id="office",
            ),
            BeatSpec(
                id="b3",
                index=2,
                display_text="بیت سوم",
                tts_text="بیت سوم",
                world_id="street",
            ),
            BeatSpec(
                id="b4",
                index=3,
                display_text="بیت چهارم",
                tts_text="بیت چهارم",
                transition_in="crossfade",
                transition_ms=250,
            ),
        ],
    )
    enriched = _build_timed_render_beats(
        spec,
        WordTimelineV1(source_aligner="none", total_duration_ms=4000, words=[]),
        total_duration_ms=4000,
    )
    assert enriched[0]["transition_in"] == "none"
    assert enriched[1]["transition_in"] == "camera_flow"
    assert enriched[1]["transition_ms"] == 0
    assert enriched[2]["transition_in"] == "cut"
    assert enriched[2]["transition_ms"] == 0
    assert enriched[3]["transition_in"] == "crossfade"
    assert enriched[3]["transition_ms"] == 250


def test_phase0_cdp_pipe_pixel_bomb_413_frame_cap_and_timeout_scaling(tmp_path: Path) -> None:
    import struct
    import zlib

    from persiancraft.providers.render.cdp_ffmpeg import _compute_render_timeout

    def _make_png(w: int, h: int, *, fake_ihdr_only: bool = False) -> bytes:
        def _chunk(tag: bytes, payload: bytes) -> bytes:
            crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
            return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)
        raw_pixels = (
            b"\x00\x00\x00\x00\xff" if fake_ihdr_only else (b"\x00" + b"\x11\x22\x33\xff" * w) * h
        )
        idat = zlib.compress(raw_pixels)
        return (
            b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", ihdr)
            + _chunk(b"IDAT", idat)
            + _chunk(b"IEND", b"")
        )

    ok_png = tmp_path / "ok.png"
    bomb_png = tmp_path / "bomb.png"
    ok_png.write_bytes(_make_png(64, 64))
    bomb_png.write_bytes(_make_png(5000, 5000, fake_ihdr_only=True))

    cdp_url = (ENGINE_DIR / "cdp_pipe.mjs").as_uri()
    script = f"""
import {{
  MAX_FRAME_COUNT,
  createStageServer,
  readImageDimensionsSync,
  validateBundle,
}} from {json.dumps(cdp_url)};

const okDims = readImageDimensionsSync({json.dumps(str(ok_png))});
const bombDims = readImageDimensionsSync({json.dumps(str(bomb_png))});
const allow = new Map([
  ["ok.png", {json.dumps(str(ok_png))}],
  ["bomb.png", {json.dumps(str(bomb_png))}],
]);
const srv = await createStageServer(allow, 0);
let okStatus = 0;
let bombStatus = 0;
try {{
  const r1 = await fetch(`http://127.0.0.1:${{srv.port}}/assets/ok.png`);
  okStatus = r1.status;
  const r2 = await fetch(`http://127.0.0.1:${{srv.port}}/assets/bomb.png`);
  bombStatus = r2.status;
}} finally {{
  await srv.close();
}}

let frameCapError = "";
try {{
  validateBundle({{
    composition_graph: {{ width: 1080, height: 1920, fps: 120, total_duration_ms: 1_500_000 }},
  }});
}} catch (e) {{
  frameCapError = String(e.message || e);
}}

console.log(JSON.stringify({{
  okDims,
  bombDims,
  okStatus,
  bombStatus,
  maxFrameCount: MAX_FRAME_COUNT,
  frameCapError,
}}));
"""
    res = _run_node_esm_json(script)
    assert res["okDims"] == {"width": 64, "height": 64, "format": "png"}
    assert res["bombDims"] == {"width": 5000, "height": 5000, "format": "png"}
    assert res["okStatus"] == 200
    assert res["bombStatus"] == 413
    assert res["maxFrameCount"] == 108_000
    assert "frameCount" in res["frameCapError"]

    # Frame-scaled timeout checks
    short_t = _compute_render_timeout(
        {"composition_graph": {"total_duration_ms": 5_000, "fps": 30}},
        None,
    )
    one_min_30fps_t = _compute_render_timeout(
        {"composition_graph": {"total_duration_ms": 60_000, "fps": 30}},
        None,
    )
    explicit_t = _compute_render_timeout(
        {"composition_graph": {"total_duration_ms": 60_000, "fps": 30}},
        45.0,
    )
    assert short_t == 300.0
    assert one_min_30fps_t == 930.0
    assert explicit_t == 45.0


def test_phase0_lru_plate_cache_font_guard_overlay_presets_and_depth_cutout() -> None:
    env_url = (ENGINE_DIR / "scene_environments.mjs").as_uri()
    script = f"""
import {{
  MAX_PLATE_CACHE_BYTES,
  MAX_PLATE_CACHE_ENTRIES,
  getPlateCacheStats,
  invalidatePlateImageCache,
  preloadBundlePlates,
}} from {json.dumps(env_url)};

const clearedSrcs = [];
class FakeImage {{
  constructor() {{
    this._src = "";
    this.complete = false;
    this.naturalWidth = 0;
    this.naturalHeight = 0;
  }}
  get src() {{ return this._src; }}
  set src(v) {{
    if (v === "" && this._src) clearedSrcs.push(this._src);
    this._src = v;
    if (v.includes("oversized")) {{
      this.naturalWidth = 5000;
      this.naturalHeight = 5000;
      this.complete = true;
    }} else if (v) {{
      // 3000x3000 RGBA = 36 MiB each -> 3 entries = 108 MiB > 96 MiB budget -> evicts oldest!
      this.naturalWidth = 3000;
      this.naturalHeight = 3000;
      this.complete = true;
    }}
  }}
  async decode() {{ return undefined; }}
}}
globalThis.Image = FakeImage;

invalidatePlateImageCache();
const preloadRes = await preloadBundlePlates(
  {{
    assets: {{ "p1.png": true, "p2.png": true, "p3.png": true, "oversized.png": true }},
    beats: [
      {{
        props: {{
          environment_props: {{
            bg_plate: "p1.png",
            mid_plate: "p2.png",
            fg_plate: "p3.png",
          }},
        }},
      }},
      {{ props: {{ environment_props: {{ bg_plate: "oversized.png" }} }} }},
    ],
  }},
);
const statsAfter = getPlateCacheStats();
invalidatePlateImageCache();
const statsCleared = getPlateCacheStats();

console.log(JSON.stringify({{
  maxEntries: MAX_PLATE_CACHE_ENTRIES,
  maxBytes: MAX_PLATE_CACHE_BYTES,
  preloadRes,
  statsAfter,
  clearedSrcs,
  statsCleared,
}}));
"""
    res = _run_node_esm_json(script)
    assert res["maxEntries"] == 8
    assert res["maxBytes"] == 96 * 1024 * 1024
    assert res["preloadRes"]["preloaded"] == 3
    assert res["preloadRes"]["rejectedOversized"] == 1
    assert res["statsAfter"]["totalBytes"] <= res["maxBytes"]
    assert res["statsAfter"]["entries"] == 2
    assert "/assets/p1.png" in res["clearedSrcs"]
    assert res["statsCleared"]["entries"] == 0
    assert res["statsCleared"]["totalBytes"] == 0

    # Verify stage.html strict font guard & wait-ready hook
    stage_html = (TEMPLATES_DIR / "stage.html").read_text(encoding="utf-8")
    assert "ALLOWED_FONT_FAMILIES" in stage_html
    assert "sanitizeFontFamilyStack" in stage_html
    assert "window.__PERSIANCRAFT_WAIT_READY__" in stage_html
    assert "invalidatePlateImageCache()" in stage_html

    # Verify overlay presets clear RTL captions (y=1150..1370) and top-left watermark
    presets_path = REPO_ROOT / "config" / "overlay_presets.json"
    presets = json.loads(presets_path.read_text(encoding="utf-8"))["presets"]
    sponsor_rect = presets["sponsor_lower_third"]["rect"]
    assert sponsor_rect["y"] + sponsor_rect["height"] <= 1150
    qr_rect = presets["qr_promo_corner"]["rect"]
    wm_tl = presets["channel_watermark_tl"]
    wm_right = wm_tl["margin_x"] + wm_tl["props"]["max_width_px"]
    assert qr_rect["x"] >= wm_right

    # Verify depth_cutout avoids unconditional CPU blur/shadow & captions_rtl has ZWNJ fix
    depth_src = (SCENES_DIR / "depth_cutout.mjs").read_text(encoding="utf-8")
    assert "drop-shadow(" not in depth_src
    assert "props.allow_cpu_blur === true" in depth_src
    css_src = (TEMPLATES_DIR / "captions_rtl.css").read_text(encoding="utf-8")
    assert "unicode-range: U+200C;" in css_src
