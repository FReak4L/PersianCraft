"""Verification suite for the Node 22 diskless Chrome CDP renderer and RTL overlay stage."""

from __future__ import annotations

import json
import math
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
RENDERER_DIR = REPO_ROOT / "renderer"
ENGINE_DIR = RENDERER_DIR / "engine"
TEMPLATES_DIR = RENDERER_DIR / "templates"
NODE_BIN = shutil.which("node") or "/usr/bin/node"

JS_MODULE_FILES = [
    ENGINE_DIR / "spring.mjs",
    ENGINE_DIR / "ik2bone.mjs",
    ENGINE_DIR / "eye_fsm.mjs",
    TEMPLATES_DIR / "overlays.js",
    ENGINE_DIR / "cdp_pipe.mjs",
]

ALL_11_LAYER_TYPES = [
    "watermark",
    "sponsor_banner",
    "midroll_ad",
    "preroll_ad",
    "cta_endcard",
    "qr_promo",
    "lower_third",
    "progress_bar",
    "rtl_captions",
    "safe_zone_mask",
    "custom_html",
]


def _run_node(args: list[str], *, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [NODE_BIN, *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
        shell=False,
        timeout=20,
    )


def _run_node_esm_json(script: str) -> Any:
    proc = _run_node(["--input-type=module", "-e", script])
    assert proc.returncode == 0, f"Node ESM failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    return json.loads(proc.stdout)


def test_package_json_zero_deps_esm() -> None:
    pkg_path = RENDERER_DIR / "package.json"
    assert pkg_path.is_file()
    pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
    assert pkg["name"] == "persiancraft-renderer"
    assert pkg["version"] == "0.1.0"
    assert pkg["type"] == "module"
    assert pkg.get("dependencies", {}) == {}
    assert pkg.get("devDependencies", {}) == {}


@pytest.mark.parametrize("js_path", JS_MODULE_FILES, ids=lambda p: p.name)
def test_node_syntax_check_all_modules(js_path: Path) -> None:
    assert js_path.is_file(), f"Missing JS/MJS file: {js_path}"
    proc = _run_node(["--check", str(js_path)])
    assert proc.returncode == 0, f"node --check failed for {js_path.name}: {proc.stderr}"


def test_spring_convergence_and_quantize_on_twos() -> None:
    spring_url = (ENGINE_DIR / "spring.mjs").as_uri()
    script = f"""
import {{
  stepSpring,
  evaluateSpringAt,
  quantizeOnTwos,
  criticalDamping,
}} from {json.dumps(spring_url)};

const critC = criticalDamping(220, 1);
const t0 = evaluateSpringAt({{
  from: 0, to: 100, timeSec: 0, stiffness: 220, damping: critC, fps: 60,
}});
const tMid = evaluateSpringAt({{
  from: 0, to: 100, timeSec: 0.25, stiffness: 220, damping: critC, fps: 60,
}});
const tEnd = evaluateSpringAt({{
  from: 0, to: 100, timeSec: 2.0, stiffness: 220, damping: critC, fps: 60,
}});

// Under-damped spring should overshoot target slightly before settling
let underPeak = 0;
for (let i = 0; i <= 90; i++) {{
  const s = evaluateSpringAt({{
    from: 0, to: 100, timeSec: i / 60, stiffness: 260, damping: 10, fps: 60,
  }});
  if (s.value > underPeak) underPeak = s.value;
}}
const underEnd = evaluateSpringAt({{
  from: 0, to: 100, timeSec: 3.0, stiffness: 260, damping: 10, fps: 60,
}});

// Step determinism check
const stepArgs = {{ value: 10, velocity: 5, target: 50, stiffness: 200, damping: 20, dt: 1 / 60 }};
const stepA = stepSpring(stepArgs);
const stepB = stepSpring(stepArgs);

// quantizeOnTwos at 30 FPS -> 15 unique poses in [0, 1)
const poses = new Set();
for (let f = 0; f < 30; f++) {{
  poses.add(quantizeOnTwos(f / 30, 30).toFixed(6));
}}

console.log(JSON.stringify({{
  t0,
  tMid,
  tEnd,
  underPeak,
  underEnd,
  stepEqual: stepA.value === stepB.value && stepA.velocity === stepB.velocity,
  q0: quantizeOnTwos(0, 30),
  q1: quantizeOnTwos(1 / 30, 30),
  q2: quantizeOnTwos(2 / 30, 30),
  q3: quantizeOnTwos(3 / 30, 30),
  uniquePosesPerSec: poses.size,
}}));
"""
    res = _run_node_esm_json(script)
    assert res["t0"]["value"] == 0
    assert 10.0 < res["tMid"]["value"] < 100.0
    assert math.isclose(res["tEnd"]["value"], 100.0, abs_tol=1e-3)
    assert res["tEnd"]["settled"] is True
    assert res["underPeak"] > 100.0
    assert math.isclose(res["underEnd"]["value"], 100.0, abs_tol=1e-2)
    assert res["stepEqual"] is True
    assert res["q0"] == 0
    assert res["q1"] == 0
    assert math.isclose(res["q2"], 2 / 30, abs_tol=1e-9)
    assert math.isclose(res["q3"], 2 / 30, abs_tol=1e-9)
    assert res["uniquePosesPerSec"] == 15


def test_ik2bone_reachability_clamping_and_bend_direction() -> None:
    ik_url = (ENGINE_DIR / "ik2bone.mjs").as_uri()
    script = f"""
import {{ solveTwoBoneIK }} from {json.dumps(ik_url)};

const reach = solveTwoBoneIK({{
  root: {{ x: 10, y: 20 }},
  target: {{ x: 15, y: 20 }},
  len1: 3,
  len2: 4,
  bendDir: 1,
}});
const reachNeg = solveTwoBoneIK({{
  root: {{ x: 10, y: 20 }},
  target: {{ x: 15, y: 20 }},
  len1: 3,
  len2: 4,
  bendDir: -1,
}});
const farClamp = solveTwoBoneIK({{
  root: {{ x: 0, y: 0 }},
  target: {{ x: 100, y: 0 }},
  len1: 6,
  len2: 4,
  bendDir: 1,
}});
const nearClamp = solveTwoBoneIK({{
  root: {{ x: 0, y: 0 }},
  target: {{ x: 0.5, y: 0 }},
  len1: 8,
  len2: 3,
  bendDir: 1,
}});

const dist = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
console.log(JSON.stringify({{
  reach,
  reachNeg,
  reachLen1: dist({{ x: 10, y: 20 }}, reach.elbow),
  reachLen2: dist(reach.elbow, reach.end),
  farClamp,
  farDist: dist({{ x: 0, y: 0 }}, farClamp.end),
  nearClamp,
  nearDist: dist({{ x: 0, y: 0 }}, nearClamp.end),
}}));
"""
    res = _run_node_esm_json(script)
    assert res["reach"]["clamped"] is False
    assert math.isclose(res["reach"]["end"]["x"], 15.0, abs_tol=1e-6)
    assert math.isclose(res["reach"]["end"]["y"], 20.0, abs_tol=1e-6)
    assert math.isclose(res["reachLen1"], 3.0, abs_tol=1e-6)
    assert math.isclose(res["reachLen2"], 4.0, abs_tol=1e-6)
    # Opposite bendDir mirrors elbow across the root->target axis
    assert res["reach"]["elbow"]["y"] > 20.0
    assert res["reachNeg"]["elbow"]["y"] < 20.0

    # Far target clamps to len1 + len2 = 10
    assert res["farClamp"]["clamped"] is True
    assert math.isclose(res["farDist"], 10.0, abs_tol=1e-6)

    # Inner target clamps to |len1 - len2| = 5
    assert res["nearClamp"]["clamped"] is True
    assert math.isclose(res["nearDist"], 5.0, abs_tol=1e-6)


def test_eye_fsm_determinism_no_math_random_and_blink_cycle() -> None:
    eye_src = (ENGINE_DIR / "eye_fsm.mjs").read_text(encoding="utf-8")
    assert "Math.random" not in eye_src

    eye_url = (ENGINE_DIR / "eye_fsm.mjs").as_uri()
    script = f"""
import {{ evaluateEyeState }} from {json.dumps(eye_url)};

const q = {{ timeMs: 1234, emotion: "focused", targetGazeX: 0.4, targetGazeY: -0.2, seed: 99 }};
const a1 = evaluateEyeState(q);
const a2 = evaluateEyeState(q);
const angry = evaluateEyeState({{ timeMs: 500, emotion: "angry", seed: 42 }});
const surprised = evaluateEyeState({{ timeMs: 500, emotion: "surprised", seed: 42 }});

let minOpenness = 1;
let sawBlinkingState = false;
let boundsOk = true;
for (let t = 0; t <= 6000; t += 15) {{
  const s = evaluateEyeState({{
    timeMs: t, emotion: "neutral", targetGazeX: 0.9, targetGazeY: -0.9, seed: 42,
  }});
  if (s.openness < minOpenness) minOpenness = s.openness;
  if (s.state === "blinking") sawBlinkingState = true;
  if (
    s.openness < 0 || s.openness > 1 ||
    s.pupilX < -1 || s.pupilX > 1 ||
    s.pupilY < -1 || s.pupilY > 1
  ) {{
    boundsOk = false;
  }}
}}

console.log(JSON.stringify({{
  a1, a2, angry, surprised, minOpenness, sawBlinkingState, boundsOk,
}}));
"""
    res = _run_node_esm_json(script)
    assert res["a1"] == res["a2"]
    assert res["boundsOk"] is True
    assert res["sawBlinkingState"] is True
    assert res["minOpenness"] < 0.2
    assert res["angry"]["browTiltDeg"] > res["surprised"]["browTiltDeg"]


def test_overlays_visibility_all_11_types_and_xss_safety() -> None:
    overlays_src = (TEMPLATES_DIR / "overlays.js").read_text(encoding="utf-8")
    assert "innerHTML" not in overlays_src
    assert "textContent" in overlays_src

    overlays_url = (TEMPLATES_DIR / "overlays.js").as_uri()
    script = f"""
import {{
  isLayerVisibleAt,
  renderCompositionLayers,
  SUPPORTED_LAYER_TYPES,
}} from {json.dumps(overlays_url)};

// Minimal pure-JS DOM stub verifying DOM API usage without innerHTML
function makeMockDoc() {{
  class MockNode {{
    constructor(nodeType, tagName = "") {{
      this.nodeType = nodeType;
      this.tagName = tagName;
      this.children = [];
      this.attributes = {{}};
      this.style = {{}};
      this.className = "";
      this._text = "";
      this.srcdoc = "";
      this.ownerDocument = doc;
    }}
    get firstChild() {{ return this.children[0] || null; }}
    set textContent(v) {{ this._text = String(v); this.children = []; }}
    get textContent() {{
      if (this.children.length === 0) return this._text;
      return this.children.map((c) => c.textContent).join("");
    }}
    setAttribute(k, v) {{ this.attributes[k] = String(v); }}
    getAttribute(k) {{ return this.attributes[k] ?? null; }}
    appendChild(child) {{ this.children.push(child); return child; }}
    removeChild(child) {{
      const idx = this.children.indexOf(child);
      if (idx >= 0) this.children.splice(idx, 1);
      return child;
    }}
    replaceChildren() {{ this.children = []; }}
  }}
  const doc = {{
    createElement(tag) {{ return new MockNode(1, tag.toLowerCase()); }},
    createTextNode(text) {{
      const n = new MockNode(3, "#text");
      n._text = String(text);
      return n;
    }},
  }};
  return doc;
}}

const visChecks = {{
  beforeStart: isLayerVisibleAt({{ time_window: {{ start_ms: 1000, end_ms: 3000 }} }}, 999),
  atStart: isLayerVisibleAt({{ time_window: {{ start_ms: 1000, end_ms: 3000 }} }}, 1000),
  midWindow: isLayerVisibleAt({{ time_window: {{ start_ms: 1000, end_ms: 3000 }} }}, 2000),
  atEndHalfOpen: isLayerVisibleAt({{ time_window: {{ start_ms: 1000, end_ms: 3000 }} }}, 3000),
  openEnded: isLayerVisibleAt({{ time_window: {{ start_ms: 500, end_ms: null }} }}, 99999),
  disabledLayer: isLayerVisibleAt(
    {{ enabled: false, time_window: {{ start_ms: 0, end_ms: 5000 }} }},
    100,
  ),
}};

const doc = makeMockDoc();
const root = doc.createElement("div");
const xssPayload = "<script>alert('xss')</script> سلام";

const allTypes = {json.dumps(ALL_11_LAYER_TYPES)};
const graph = {{
  project_id: "p1",
  width: 1080,
  height: 1920,
  fps: 60,
  total_duration_ms: 10000,
  safe_zone_profile: "universal",
  safe_area: {{ x: 60, y: 220, width: 840, height: 1300 }},
  layers: allTypes.map((lt, idx) => ({{
    id: "layer_" + lt,
    layer_type: lt,
    source: "project",
    z_index: 10 + idx,
    opacity: 0.95,
    rect: {{ x: 60, y: 240, width: 800, height: 140 }},
    time_window: {{ start_ms: 0, end_ms: 10000 }},
    is_paid_promotion: lt === "sponsor_banner",
    props: {{
      label: xssPayload,
      sponsor_name: xssPayload,
      headline: "آفر ویژه",
      cta_text: "کد تخفیف CRAFT10",
      promo_code: "CRAFT10",
      title: "عنوان",
      subtitle: "زیرعنوان",
      qr_target_url: "https://persiancraft.example/promo",
      html: "<div>safe card</div><script>alert(1)</script>",
    }},
  }})),
}};

const timeline = {{
  version: "1.0",
  source_aligner: "test",
  total_duration_ms: 10000,
  words: [
    {{ word: "سلام", display_word: "سلام", start_ms: 0, end_ms: 1500 }},
    {{ word: "دنیا", display_word: "دنیا", start_ms: 1500, end_ms: 3500 }},
    {{ word: "Shorts", display_word: "Shorts", start_ms: 3500, end_ms: 5000 }},
  ],
}};

const renderRes = renderCompositionLayers(root, graph, 2500, timeline);

function walk(node, fn) {{
  fn(node);
  for (const c of node.children || []) walk(c, fn);
}}

let progressWidth = null;
let activeWordText = null;
let customIframeSandbox = null;
let customIframeSrcdoc = null;
let watermarkText = null;

walk(root, (n) => {{
  if (n.className.includes("sc-progress-fill")) progressWidth = n.style.width;
  if (n.attributes["data-active"] === "true") activeWordText = n.textContent;
  if (n.tagName === "iframe") {{
    customIframeSandbox = n.attributes["sandbox"];
    customIframeSrcdoc = n.srcdoc;
  }}
  if (n.attributes["data-layer-type"] === "watermark") watermarkText = n.textContent;
}});

console.log(JSON.stringify({{
  supportedCount: SUPPORTED_LAYER_TYPES.length,
  visChecks,
  renderedCount: renderRes.count,
  progressWidth,
  activeWordText,
  customIframeSandbox,
  customIframeSrcdoc,
  watermarkText,
}}));
"""
    res = _run_node_esm_json(script)
    assert res["supportedCount"] == 11
    assert res["visChecks"] == {
        "beforeStart": False,
        "atStart": True,
        "midWindow": True,
        "atEndHalfOpen": False,
        "openEnded": True,
        "disabledLayer": False,
    }
    assert res["renderedCount"] == 11
    assert res["progressWidth"] == "25.000%"
    assert res["activeWordText"] == "دنیا"
    assert res["customIframeSandbox"] == ""
    assert "<script>" not in res["customIframeSrcdoc"]
    assert "<div>safe card</div>" in res["customIframeSrcdoc"]
    assert "<script>alert('xss')</script>" in res["watermarkText"]


def test_cdp_pipe_dry_run_flags_and_ffmpeg_args(tmp_path: Path) -> None:
    bundle_path = tmp_path / "bundle.json"
    output_mp4 = tmp_path / "render_out.mp4"
    bundle = {
        "composition_graph": {
            "schema_version": "1.0",
            "project_id": "dry-run-demo",
            "width": 1080,
            "height": 1920,
            "fps": 60,
            "total_duration_ms": 4000,
            "safe_zone_profile": "universal",
            "safe_area": {"x": 60, "y": 220, "width": 840, "height": 1300},
            "layers": [],
        },
        "word_timeline": {
            "version": "1.0",
            "source_aligner": "test",
            "total_duration_ms": 4000,
            "words": [],
        },
    }
    bundle_path.write_text(json.dumps(bundle), encoding="utf-8")

    proc = _run_node(
        [
            str(ENGINE_DIR / "cdp_pipe.mjs"),
            "--bundle",
            str(bundle_path),
            "--output",
            str(output_mp4),
            "--dry-run",
            "--port",
            "19234",
        ]
    )
    assert proc.returncode == 0, f"cdp_pipe --dry-run failed: {proc.stderr}"
    payload = json.loads(proc.stdout)

    assert payload["dry_run"] is True
    assert payload["diskless"] is True
    assert payload["render_host"] == "127.0.0.1"
    assert payload["render_port"] == 19234
    assert payload["frame_count"] == 240

    chrome_flags: list[str] = payload["chrome_flags"]
    assert "--headless=new" in chrome_flags
    assert "--enable-begin-frame-control" in chrome_flags
    assert "--disable-dev-shm-usage" in chrome_flags
    assert "--renderer-process-limit=1" in chrome_flags
    assert "--proxy-server=http://127.0.0.1:0" in chrome_flags
    assert "--proxy-bypass-list=127.0.0.1:19234" in chrome_flags
    assert "--window-size=1080,1920" in chrome_flags

    ffmpeg_args: list[str] = payload["ffmpeg_args"]
    assert "-ar" in ffmpeg_args
    assert ffmpeg_args[ffmpeg_args.index("-ar") + 1] == "48000"
    assert "-af" in ffmpeg_args
    assert "aresample=async=1:first_pts=0" in ffmpeg_args[ffmpeg_args.index("-af") + 1]
    assert "-use_editlist" not in ffmpeg_args
    assert "-use_editlist 0" not in " ".join(ffmpeg_args)
    assert "pipe:0" in ffmpeg_args
    assert not output_mp4.exists()


def test_cdp_pipe_blocks_path_traversal_and_file_scheme(tmp_path: Path) -> None:
    bad_bundle = tmp_path / "bad_bundle.json"
    bad_bundle.write_text(
        json.dumps(
            {
                "composition_graph": {
                    "width": 1080,
                    "height": 1920,
                    "fps": 60,
                    "total_duration_ms": 2000,
                    "layers": [
                        {
                            "id": "evil",
                            "layer_type": "watermark",
                            "asset_ref": "file:///etc/passwd",
                        }
                    ],
                }
            }
        ),
        encoding="utf-8",
    )

    proc = _run_node(
        [
            str(ENGINE_DIR / "cdp_pipe.mjs"),
            "--bundle",
            str(bad_bundle),
            "--output",
            str(tmp_path / "out.mp4"),
            "--dry-run",
        ]
    )
    assert proc.returncode != 0
    assert "Blocked unsafe" in proc.stderr

    cdp_url = (ENGINE_DIR / "cdp_pipe.mjs").as_uri()
    script = f"""
import {{ resolveSafeSubpath, createStageServer }} from {json.dumps(cdp_url)};

const escaped = resolveSafeSubpath("/tmp/templates", "../../etc/passwd");
const srv = await createStageServer(new Map(), 0);
try {{
  const okResp = await fetch(`http://127.0.0.1:${{srv.port}}/templates/stage.html`);
  const travResp = await fetch(`http://127.0.0.1:${{srv.port}}/templates/%2e%2e/package.json`);
  console.log(JSON.stringify({{
    escaped,
    okStatus: okResp.status,
    travStatus: travResp.status,
  }}));
}} finally {{
  await srv.close();
}}
"""
    res = _run_node_esm_json(script)
    assert res["escaped"] is None
    assert res["okStatus"] == 200
    assert res["travStatus"] in (403, 404)


def test_stage_html_and_rtl_css_contracts() -> None:
    stage_html = (TEMPLATES_DIR / "stage.html").read_text(encoding="utf-8")
    assert "feMorphology" in stage_html
    assert 'operator="dilate"' in stage_html
    assert 'dir="rtl"' in stage_html
    assert "window.__PERSIANCRAFT_LOAD__" in stage_html
    assert "window.__PERSIANCRAFT_SEEK__" in stage_html
    assert 'id="sc-canvas"' in stage_html
    assert 'id="sc-overlay-root"' in stage_html

    css_text = (TEMPLATES_DIR / "captions_rtl.css").read_text(encoding="utf-8")
    assert "1080px" in css_text and "1920px" in css_text
    assert "direction: rtl" in css_text
    assert "text-wrap: balance" in css_text
    assert "word-break: keep-all" in css_text
    assert '[dir="rtl"] bdi[dir="ltr"]' in css_text
    assert "unicode-bidi: isolate" in css_text
    assert "url(#fa-outline)" in css_text
    for cls in (
        ".sc-layer-watermark",
        ".sc-layer-sponsor_banner",
        ".sc-layer-midroll_ad",
        ".sc-layer-qr_promo",
        ".sc-layer-cta_endcard",
        ".sc-layer-lower_third",
        ".sc-layer-progress_bar",
        ".sc-layer-safe_zone_mask",
    ):
        assert cls in css_text, f"Missing CSS class {cls}"
