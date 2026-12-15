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
    assert res["envCount"] == 7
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
    assert res["handsCount"] == 8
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
