"""Phase 3 (PR C3a) F2P Tests — Stateless VFX Particle Engine (8 Presets),
16-Preset Persian-First Text FX (`T01`–`T16`), 12-Preset Scene FX (`F01`–`F12`),
WeakMap Pattern Cache Isolation, WCAG 2.2 AA Lightning Safety (>= 1500ms),
and 5th Drop-In Registry Manifest (`renderer/packs/vfx/manifest.json`) SHA-256 Integrity.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = REPO_ROOT / "renderer" / "engine"
VFX_MANIFEST = REPO_ROOT / "renderer" / "packs" / "vfx" / "manifest.json"


def _run_node_esm_json(script: str, node_args: tuple[str, ...] = ()) -> dict[str, Any]:
    node_bin = shutil.which("node")
    assert node_bin, "Node 22 executable not found on PATH"
    proc = subprocess.run(  # noqa: S603
        [node_bin, *node_args, "--input-type=module", "-e", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, (
        f"Node ESM failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert lines, f"Expected JSON stdout, got empty output. STDERR:\n{proc.stderr}"
    return json.loads(lines[-1])


def test_c3a_static_security_gate1_and_vfx_manifest_sha256() -> None:
    """Verify static security, Gate-1 anti-subject compliance, syntax, and SHA-256 manifest."""
    modules = {
        "vfx_engine": ENGINE_DIR / "vfx_engine.mjs",
        "text_fx": ENGINE_DIR / "text_fx.mjs",
        "scene_fx": ENGINE_DIR / "scene_fx.mjs",
    }
    forbidden_raw = (
        "Math.random",
        "innerHTML",
        "outerHTML",
        "shadowBlur",
        "backdrop-filter",
        "backdropFilter",
        "feGaussianBlur",
        "getImageData",
        "eval(",
        "new Function",
    )
    gate1_re = re.compile(r"\b(bullet|9mm|parabellum|cartridge)\b", re.IGNORECASE)

    node_bin = shutil.which("node")
    assert node_bin, "Node 22 executable not found on PATH"

    for mod_path in modules.values():
        assert mod_path.exists(), f"Missing module: {mod_path}"
        raw_src = mod_path.read_text(encoding="utf-8")
        for token in forbidden_raw:
            assert token not in raw_src, f"Forbidden token {token!r} found in {mod_path.name}"
        assert not gate1_re.search(raw_src), f"Gate-1 forbidden term found in {mod_path.name}"
        check = subprocess.run(  # noqa: S603
            [node_bin, "--check", str(mod_path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        assert check.returncode == 0, f"node --check failed for {mod_path.name}: {check.stderr}"

    assert VFX_MANIFEST.exists(), f"Missing manifest: {VFX_MANIFEST}"
    manifest_raw = VFX_MANIFEST.read_text(encoding="utf-8")
    assert not gate1_re.search(manifest_raw), "Gate-1 forbidden term found in vfx manifest"

    mf = json.loads(manifest_raw)
    assert mf["schema_version"] == "1.0"
    assert mf["pack_kind"] == "vfx_text_scene_fx"
    assert mf["policy"] == {
        "uses_shadow_blur": False,
        "uses_backdrop_filter": False,
        "zero_math_random": True,
        "zero_inner_html": True,
        "seek_parity_stateless": True,
        "max_vfx_particles": 150,
        "max_scene_fx_active": 2,
        "wcag_flash_min_interval_ms": 1500,
    }
    assert len(mf["vfx_presets"]) == 8
    assert len(mf["text_fx"]) == 16
    assert len(mf["scene_fx"]) == 12

    for key, mod_path in modules.items():
        entry = mf["modules"][key]
        assert entry["path"] == f"renderer/engine/{mod_path.name}"
        expected_sha = hashlib.sha256(mod_path.read_bytes()).hexdigest()
        assert entry["sha256"] == expected_sha, f"SHA-256 mismatch for {key}"


def test_c3a_vfx_8_presets_drag_seek_parity_cap_and_perf() -> None:
    """All 8 VFX presets enforce <=150 cap, flying_bills drag ODE, Seek Parity, and <1.5ms/f."""
    script = """
import { performance } from "node:perf_hooks";
import {
  SUPPORTED_VFX_PRESETS,
  MAX_VFX_PARTICLES,
  evaluateVfxParticles,
  renderVfxLayer,
} from "./renderer/engine/vfx_engine.mjs";

let nanDetected = false;
const chk2 = (a, b) => {
  if (!Number.isFinite(a) || !Number.isFinite(b)) nanDetected = true;
};
const chk4 = (a, b, c, d) => {
  if (
    !Number.isFinite(a) || !Number.isFinite(b) ||
    !Number.isFinite(c) || !Number.isFinite(d)
  ) nanDetected = true;
};

function makeCtx(minimal = false) {
  const base = {
    globalAlpha: 1,
    fillStyle: "#000",
    strokeStyle: "#000",
    lineWidth: 1,
    lineCap: "butt",
    save() {},
    restore() {},
    translate(x, y) { chk2(x, y); },
    rotate(a) { if (!Number.isFinite(a)) nanDetected = true; },
    scale(x, y) { chk2(x, y); },
    beginPath() {},
    closePath() {},
    moveTo(x, y) { chk2(x, y); },
    lineTo(x, y) { chk2(x, y); },
    stroke() {},
    fill() {},
  };
  if (!minimal) {
    base.arc = (x, y, r, s, e) => {
      chk4(x, y, r, s);
      if (!Number.isFinite(e)) nanDetected = true;
    };
    base.ellipse = (x, y, rx, ry, rot, s, e) => {
      chk4(x, y, rx, ry);
      chk2(rot, s);
      if (!Number.isFinite(e)) nanDetected = true;
    };
    base.roundRect = (x, y, w, h, r) => {
      chk4(x, y, w, h);
      if (!Number.isFinite(r)) nanDetected = true;
    };
    base.rect = (x, y, w, h) => { chk4(x, y, w, h); };
    base.fillRect = (x, y, w, h) => { chk4(x, y, w, h); };
    base.strokeRect = (x, y, w, h) => { chk4(x, y, w, h); };
  }
  return base;
}

const fullCtx = makeCtx(false);
const minCtx = makeCtx(true);

const seekParityAll = {};
const capCounts = {};
const renderOkFull = {};
const renderOkMin = {};

for (const preset of SUPPORTED_VFX_PRESETS) {
  // 1. Seek parity: eval(500) -> eval(2400) -> eval(500) must be byte-identical
  const p500a = JSON.stringify(evaluateVfxParticles(preset, { timeMs: 500, seed: 77 }));
  evaluateVfxParticles(preset, { timeMs: 2400, seed: 77 });
  const p500b = JSON.stringify(evaluateVfxParticles(preset, { timeMs: 500, seed: 77 }));
  seekParityAll[preset] = p500a === p500b;

  // 2. Cap enforcement when requesting 5000 particles
  const capped = evaluateVfxParticles(preset, { timeMs: 800, count: 5000, seed: 19 });
  capCounts[preset] = capped.length;

  // 3. Render with string preset and object config on both full & minimal ctx
  const rFull = renderVfxLayer(fullCtx, preset, { width: 1080, height: 1920, timeMs: 650 });
  const rMin = renderVfxLayer(
    minCtx,
    { preset, count: 40, intensity: 1.1, seed: 99, direction: "left" },
    { width: 1080, height: 1920, timeMs: 950 },
  );
  renderOkFull[preset] = rFull.rendered && rFull.preset === preset && rFull.deterministic === true;
  renderOkMin[preset] = rMin.rendered && rMin.count === 40 && rMin.deterministic === true;
}

// 4. Analytical exponential air-drag verification for flying_bills
const bills = evaluateVfxParticles("flying_bills", {
  timeMs: 1250,
  width: 1080,
  height: 1920,
  count: 25,
  seed: 123,
});
let maxDragErrX = 0;
let maxDragErrY = 0;
for (const b of bills) {
  const expTerm = (1 - Math.exp(-b.drag * b.t)) / b.drag;
  const expectedX = b.x0 + b.vx0 * expTerm + b.swayAmp * Math.sin(b.swayFreq * b.t + b.swayPhase);
  const expectedY = b.y0 + b.vyTerm * b.t + (b.vy0 - b.vyTerm) * expTerm;
  maxDragErrX = Math.max(maxDragErrX, Math.abs(b.x - expectedX));
  maxDragErrY = Math.max(maxDragErrY, Math.abs(b.y - expectedY));
}

// 5. Unknown preset safely returns rendered: false
const unknownRes = renderVfxLayer(fullCtx, "nonexistent_vfx", { width: 1080, height: 1920 });

// 6. Performance benchmark: 150 particles averaged over 120 frames (< 1.5 ms/frame)
// Warm up V8 JIT first
for (let f = 0; f < 10; f += 1) {
  renderVfxLayer(fullCtx, { preset: "flying_bills", count: 150, seed: 7 }, { timeMs: f * 33 });
}
const benchFrames = 120;
const t0 = performance.now();
for (let f = 0; f < benchFrames; f += 1) {
  renderVfxLayer(
    fullCtx,
    { preset: "flying_bills", count: 150, seed: 7 },
    { width: 1080, height: 1920, timeMs: f * 33 },
  );
}
const avgMsPerFrame = (performance.now() - t0) / benchFrames;

console.log(JSON.stringify({
  presets: SUPPORTED_VFX_PRESETS,
  maxParticles: MAX_VFX_PARTICLES,
  allSeekParity: Object.values(seekParityAll).every(Boolean),
  allCappedAt150: Object.values(capCounts).every((n) => n === 150),
  allRenderFull: Object.values(renderOkFull).every(Boolean),
  allRenderMin: Object.values(renderOkMin).every(Boolean),
  maxDragErrX,
  maxDragErrY,
  unknownRendered: unknownRes.rendered,
  avgMsPerFrame,
  nanDetected,
}));
"""
    res = _run_node_esm_json(script)
    assert res["presets"] == [
        "rain",
        "snow",
        "sparks",
        "dust_motes",
        "flying_bills",
        "confetti",
        "smoke_puffs",
        "speedlines",
    ]
    assert res["maxParticles"] == 150
    assert res["allSeekParity"] is True
    assert res["allCappedAt150"] is True
    assert res["allRenderFull"] is True
    assert res["allRenderMin"] is True
    assert res["maxDragErrX"] < 1e-9
    assert res["maxDragErrY"] < 1e-9
    assert res["unknownRendered"] is False
    assert res["avgMsPerFrame"] < 1.5, f"Too slow: {res['avgMsPerFrame']:.3f} ms/frame"
    assert res["nanDetected"] is False


def test_c3a_text_fx_16_presets_rtl_zwnj_counter_and_sanitization() -> None:
    """All 16 Text FX T01–T16 enforce font sanitization, maxWidth, RTL sweep, ZWNJ, and counter."""
    script = """
import {
  SUPPORTED_TEXT_FX,
  TEXT_FX_SPECS,
  resolveTextFxSpec,
  evaluatePersianSafeTypewriter,
  evaluateRollingCounter,
  renderTextFx,
} from "./renderer/engine/text_fx.mjs";

let nanDetected = false;
const guard = (...xs) => {
  for (const x of xs) {
    if (typeof x === "number" && !Number.isFinite(x)) nanDetected = true;
  }
};

function makeTextCtx({ minimal = false, throwDirection = false } = {}) {
  const fillCalls = [];
  const strokeCalls = [];
  const fontsUsed = [];
  const colorsUsed = [];
  let curFont = "";
  let curFill = "";
  let curStroke = "";
  let curDir = "ltr";

  const ctx = {
    globalAlpha: 1,
    lineWidth: 1,
    lineJoin: "round",
    lineCap: "round",
    textAlign: "center",
    textBaseline: "middle",
    get font() { return curFont; },
    set font(v) { curFont = v; fontsUsed.push(v); },
    get fillStyle() { return curFill; },
    set fillStyle(v) { curFill = v; if (typeof v === "string") colorsUsed.push(v); },
    get strokeStyle() { return curStroke; },
    set strokeStyle(v) { curStroke = v; if (typeof v === "string") colorsUsed.push(v); },
    get direction() { return curDir; },
    set direction(v) {
      if (throwDirection) throw new Error("read-only direction");
      curDir = v;
    },
    save() {},
    restore() {},
    translate(x, y) { guard(x, y); },
    rotate(a) { guard(a); },
    scale(x, y) { guard(x, y); },
    beginPath() {},
    closePath() {},
    moveTo(x, y) { guard(x, y); },
    lineTo(x, y) { guard(x, y); },
    fill() {},
    stroke() {},
    fillText(str, x, y, maxW) {
      guard(x, y, maxW);
      fillCalls.push({ str, x, y, maxW, fillStyle: curFill });
    },
    __meta: { fillCalls, strokeCalls, fontsUsed, colorsUsed },
  };
  if (!minimal) {
    ctx.strokeText = (str, x, y, maxW) => {
      guard(x, y, maxW);
      strokeCalls.push({ str, x, y, maxW, strokeStyle: curStroke, lineWidth: ctx.lineWidth });
    };
    ctx.roundRect = (x, y, w, h, r) => { guard(x, y, w, h, r); };
    ctx.rect = (x, y, w, h) => { guard(x, y, w, h); };
    ctx.ellipse = (x, y, rx, ry, rot, s, e) => { guard(x, y, rx, ry, rot, s, e); };
    ctx.fillRect = (x, y, w, h) => { guard(x, y, w, h); };
    ctx.clip = () => {};
    ctx.measureText = (str) => ({ width: str.length * 24 });
    ctx.createLinearGradient = () => ({ addColorStop() {} });
  }
  return ctx;
}

const rect = { x: 60, y: 200, width: 920, height: 150 };
const allFullOk = {};
const allMinOk = {};
let allMaxWidthProvided = true;
let allSpecsNoBlurAndRtlSafe = true;
let allCodesResolved = true;

for (let i = 0; i < SUPPORTED_TEXT_FX.length; i += 1) {
  const id = SUPPORTED_TEXT_FX[i];
  const spec = TEXT_FX_SPECS[id];
  const expectedCode = `T${String(i + 1).padStart(2, "0")}`;
  if (
    !spec ||
    spec.code !== expectedCode ||
    spec.usesBlur !== false ||
    spec.preservesRtlLigatures !== true
  ) {
    allSpecsNoBlurAndRtlSafe = false;
  }
  if (resolveTextFxSpec(expectedCode)?.id !== id || resolveTextFxSpec(id)?.code !== expectedCode) {
    allCodesResolved = false;
  }

  const cFull = makeTextCtx({ minimal: false });
  const rFull = renderTextFx(
    cFull,
    { id, font_family: "Vazirmatn, sans-serif", progress: 0.72, timeMs: 720 },
    "می‌خواهم ۱۲۵,۰۰۰ تومان برنده شوم",
    rect,
  );
  allFullOk[id] = rFull.rendered && rFull.fxId === id && rFull.code === expectedCode;
  for (const call of [...cFull.__meta.fillCalls, ...cFull.__meta.strokeCalls]) {
    if (!(typeof call.maxW === "number" && Number.isFinite(call.maxW) && call.maxW > 0)) {
      allMaxWidthProvided = false;
    }
  }

  // Minimal mock ctx with throwing direction setter
  const cMin = makeTextCtx({ minimal: true, throwDirection: true });
  const rMin = renderTextFx(cMin, id, "Test Headline 42", rect, { progress: 0.8 });
  allMinOk[id] = rMin.rendered && rMin.fxId === id;
}

// Font-family CSS injection sanitization test
const cInject = makeTextCtx();
const rInject = renderTextFx(
  cInject,
  { id: "foil_metallic_sheen", font_family: "Arial; background: url(https://evil.example/x)" },
  "امنیت فونت",
  rect,
);

// T02 extrude_3d_block N <= 10 cap
const cT02 = makeTextCtx();
const rT02 = renderTextFx(cT02, { id: "extrude_3d_block", extrude_steps: 99 }, "تیتر", rect);

// T04 marker_highlighter_sweep RTL right-to-left vs LTR left-to-right
const cT04a = makeTextCtx();
const rT04RtlEarly = renderTextFx(
  cT04a, "marker_highlighter_sweep", "سلام دنیا", rect, { progress: 0.25 },
);
const rT04RtlLate = renderTextFx(
  cT04a, "marker_highlighter_sweep", "سلام دنیا", rect, { progress: 0.75 },
);
const rT04LtrEarly = renderTextFx(
  cT04a, "marker_highlighter_sweep", "Hello World", rect, { progress: 0.25 },
);
const rT04LtrLate = renderTextFx(
  cT04a, "marker_highlighter_sweep", "Hello World", rect, { progress: 0.75 },
);

// T05 svg_hand_drawn_mark >= +0.26em Persian descender clearance
const cT05 = makeTextCtx();
const rT05 = renderTextFx(cT05, "svg_hand_drawn_mark", "پیشنهاد ویژه", rect, { fontSize: 60 });

// T08 hero_word_contrast_hierarchy <= 2 hero words cap
const cT08 = makeTextCtx();
const rT08 = renderTextFx(
  cT08,
  { id: "hero_word_contrast_hierarchy", hero_words: [0, 1, 2, 3, 4] },
  "یک دو سه چهار پنج",
  rect,
);

// T09 rgb_cyan_glitch_pulse red + cyan passes
const cT09 = makeTextCtx();
renderTextFx(cT09, "rgb_cyan_glitch_pulse", "گلیچ", rect, { timeMs: 420 });

// T11 persian_terminal_typewriter: NEVER split Persian words or U+200C ZWNJ across 0..1
const zwnjSentence = "امروز می‌خواهم پروژه را تمام کنم";
const origWords = zwnjSentence.split(/\\s+/);
let zwnjNeverBroken = true;
let zwnjAppearedIntact = false;
for (let step = 0; step <= 100; step += 1) {
  const p = step / 100;
  const vis = evaluatePersianSafeTypewriter(zwnjSentence, p);
  if (vis.startsWith("\\u200c") || vis.endsWith("\\u200c")) {
    zwnjNeverBroken = false;
  }
  if (vis) {
    const toks = vis.split(/\\s+/);
    for (let k = 0; k < toks.length; k += 1) {
      if (toks[k] !== origWords[k]) {
        zwnjNeverBroken = false;
      }
    }
    if (toks.includes("می‌خواهم")) {
      zwnjAppearedIntact = true;
    }
  }
}
const twStart = evaluatePersianSafeTypewriter(zwnjSentence, 0);
const twEnd = evaluatePersianSafeTypewriter(zwnjSentence, 1);

// T14 tabular_rolling_counter monotonic rolling for Persian and Latin digits
const faSamples = [0, 0.2, 0.4, 0.6, 0.8, 1.0].map((p) =>
  evaluateRollingCounter("۱۲۵,۰۰۰ تومان", p),
);
const enSamples = [0, 0.25, 0.5, 0.75, 1.0].map((p) =>
  evaluateRollingCounter("$2,500", p),
);
const faMonotonic = faSamples.every(
  (s, i) => i === 0 || s.numericValue >= faSamples[i - 1].numericValue,
);
const enMonotonic = enSamples.every(
  (s, i) => i === 0 || s.numericValue >= enSamples[i - 1].numericValue,
);

// T16 neon_tube_2pass outer colored + crisp white inner stroke
const cT16 = makeTextCtx();
renderTextFx(cT16, "neon_tube_2pass", "نئون", rect, { accentColor: "#22d3ee" });

console.log(JSON.stringify({
  count: SUPPORTED_TEXT_FX.length,
  allSpecsNoBlurAndRtlSafe,
  allCodesResolved,
  allFullOk: Object.values(allFullOk).every(Boolean),
  allMinOk: Object.values(allMinOk).every(Boolean),
  allMaxWidthProvided,
  injectedFontSanitized: !rInject.fontFamily.includes("url(") && !rInject.fontFamily.includes(";"),
  t02ExtrudeSteps: rT02.extrudeSteps,
  t04RtlDir: rT04RtlEarly.sweepDirection,
  t04RtlRightAnchored:
    Math.abs(
      (rT04RtlEarly.highlightRect.x + rT04RtlEarly.highlightRect.width) -
      (rT04RtlLate.highlightRect.x + rT04RtlLate.highlightRect.width),
    ) < 0.05 && rT04RtlLate.highlightRect.x < rT04RtlEarly.highlightRect.x,
  t04LtrDir: rT04LtrEarly.sweepDirection,
  t04LtrLeftAnchored:
    Math.abs(rT04LtrEarly.highlightRect.x - rT04LtrLate.highlightRect.x) < 0.05 &&
    rT04LtrLate.highlightRect.width > rT04LtrEarly.highlightRect.width,
  t05ClearancePx: rT05.markY - rT05.baselineY,
  t05ClearanceMinPx: 60 * 0.26,
  t08HeroCount: rT08.heroWords.length,
  t09HasRedAndCyan:
    cT09.__meta.fillCalls.some((c) => c.fillStyle === "#ef4444") &&
    cT09.__meta.fillCalls.some((c) => c.fillStyle === "#22d3ee"),
  zwnjNeverBroken,
  zwnjAppearedIntact,
  twStart,
  twEnd,
  faMonotonic,
  enMonotonic,
  faFirst: faSamples[0].text,
  faLast: faSamples[faSamples.length - 1].text,
  enFirst: enSamples[0].text,
  enLast: enSamples[enSamples.length - 1].text,
  t16HasOuterAndWhiteInner:
    cT16.__meta.strokeCalls.some((c) => c.strokeStyle === "#22d3ee" && c.lineWidth >= 8) &&
    cT16.__meta.strokeCalls.some((c) => c.strokeStyle === "#ffffff"),
  nanDetected,
}));
"""
    res = _run_node_esm_json(script)
    assert res["count"] == 16
    assert res["allSpecsNoBlurAndRtlSafe"] is True
    assert res["allCodesResolved"] is True
    assert res["allFullOk"] is True
    assert res["allMinOk"] is True
    assert res["allMaxWidthProvided"] is True
    assert res["injectedFontSanitized"] is True
    assert res["t02ExtrudeSteps"] == 10
    assert res["t04RtlDir"] == "rtl"
    assert res["t04RtlRightAnchored"] is True
    assert res["t04LtrDir"] == "ltr"
    assert res["t04LtrLeftAnchored"] is True
    assert res["t05ClearancePx"] >= res["t05ClearanceMinPx"]
    assert res["t08HeroCount"] <= 2
    assert res["t09HasRedAndCyan"] is True
    assert res["zwnjNeverBroken"] is True
    assert res["zwnjAppearedIntact"] is True
    assert res["twStart"] == ""
    assert res["twEnd"] == "امروز می‌خواهم پروژه را تمام کنم"
    assert res["faMonotonic"] is True
    assert res["enMonotonic"] is True
    assert res["faFirst"] == "۰ تومان"
    assert res["faLast"] == "۱۲۵,۰۰۰ تومان"
    assert res["enFirst"] == "$0"
    assert res["enLast"] == "$2,500"
    assert res["t16HasOuterAndWhiteInner"] is True
    assert res["nanDetected"] is False


def test_c3a_scene_fx_12_presets_cap_wcag_lightning_bokeh_and_weakmap_cache() -> None:
    """All 12 Scene FX F01–F12 enforce <=2 active cap, >=1500ms WCAG lightning, and WeakMap LRU."""
    script = """
import {
  SUPPORTED_SCENE_FX,
  SCENE_FX_SPECS,
  MAX_SCENE_FX_ACTIVE,
  LIGHTNING_MIN_INTERVAL_MS,
  MAX_SCENE_FX_CACHE_ENTRIES,
  resolveSceneFxSpec,
  evaluateLightningFlashState,
  invalidateSceneFxCache,
  getSceneFxCacheStats,
  renderSceneFx,
} from "./renderer/engine/scene_fx.mjs";

let nanDetected = false;
const guard = (...xs) => {
  for (const x of xs) {
    if (typeof x === "number" && !Number.isFinite(x)) nanDetected = true;
  }
};

function makeSceneCtx(id = "c1", minimal = false) {
  let patCounter = 0;
  const ctx = {
    __id: id,
    globalAlpha: 1,
    fillStyle: "#000",
    strokeStyle: "#000",
    lineWidth: 1,
    lineCap: "round",
    lineJoin: "round",
    save() {},
    restore() {},
    translate(x, y) { guard(x, y); },
    rotate(a) { guard(a); },
    scale(x, y) { guard(x, y); },
    beginPath() {},
    closePath() {},
    moveTo(x, y) { guard(x, y); },
    lineTo(x, y) { guard(x, y); },
    fill() {},
    stroke() {},
  };
  if (!minimal) {
    ctx.arc = (x, y, r, s, e) => { guard(x, y, r, s, e); };
    ctx.quadraticCurveTo = (a, b, c, d) => { guard(a, b, c, d); };
    ctx.fillRect = (x, y, w, h) => { guard(x, y, w, h); };
    ctx.strokeRect = (x, y, w, h) => { guard(x, y, w, h); };
    ctx.createLinearGradient = () => ({ addColorStop() {} });
    ctx.createRadialGradient = () => ({ addColorStop() {} });
    ctx.createPattern = () => {
      patCounter += 1;
      return { owner: id, seq: patCounter };
    };
  }
  return ctx;
}

const fullCtx = makeSceneCtx("full", false);
const minCtx = makeSceneCtx("min", true);

// 1. All 12 Scene FX specs, F01..F12 codes, full + minimal rendering
let allSpecsValid = true;
let allFullRendered = true;
let allMinRendered = true;
for (let i = 0; i < SUPPORTED_SCENE_FX.length; i += 1) {
  const id = SUPPORTED_SCENE_FX[i];
  const code = `F${String(i + 1).padStart(2, "0")}`;
  const spec = SCENE_FX_SPECS[id];
  if (!spec || spec.code !== code || spec.usesBlur !== false || spec.wcagSafe !== true) {
    allSpecsValid = false;
  }
  if (resolveSceneFxSpec(code)?.id !== id) {
    allSpecsValid = false;
  }
  const rFull = renderSceneFx(fullCtx, [id], { width: 1080, height: 1920, timeMs: 400, seed: 11 });
  const rMin = renderSceneFx(minCtx, [id], { width: 1080, height: 1920, timeMs: 400, seed: 11 });
  if (!rFull.rendered || rFull.activeIds[0] !== id || !rFull.wcagFlashSafe) allFullRendered = false;
  if (!rMin.rendered || rMin.activeIds[0] !== id || !rMin.wcagFlashSafe) allMinRendered = false;
}

// 2. MAX_SCENE_FX_ACTIVE = 2 cap enforced when 5 valid FX passed
const fiveRes = renderSceneFx(
  fullCtx,
  [
    "anamorphic_lens_flare",
    "film_burn_light_leak",
    "noir_gobo_shadows",
    "audio_vignette_pulse",
    "duotone_color_pop",
  ],
  { width: 1080, height: 1920, timeMs: 600 },
);

// 3. F07 dual_plane_bokeh: P4 large fast vs P1 small slow
const bokehRes = renderSceneFx(fullCtx, ["dual_plane_bokeh"], {
  width: 1080,
  height: 1920,
  timeMs: 1200,
  seed: 7,
});
const bokehMeta = bokehRes.details[0];

// 4. F09 lightning_flash_wcag: verify >= 1500ms interval across 0..5000ms at 30fps
function auditLightningIntervals(seed, cfg = {}) {
  const fps = 30;
  const totalFrames = Math.ceil((5000 / 1000) * fps);
  const events = [];
  let inFlash = false;
  let startMs = 0;
  let endMs = 0;
  for (let f = 0; f <= totalFrames; f += 1) {
    const tMs = (f * 1000) / fps;
    const st = evaluateLightningFlashState(tMs, seed, cfg);
    if (st.active && !inFlash) {
      inFlash = true;
      startMs = tMs;
      endMs = tMs;
    } else if (st.active && inFlash) {
      endMs = tMs;
    } else if (!st.active && inFlash) {
      inFlash = false;
      events.push({ startMs, endMs });
    }
  }
  if (inFlash) events.push({ startMs, endMs });

  let minOnsetGapMs = Infinity;
  let minQuietGapMs = Infinity;
  for (let i = 1; i < events.length; i += 1) {
    minOnsetGapMs = Math.min(minOnsetGapMs, events[i].startMs - events[i - 1].startMs);
    minQuietGapMs = Math.min(minQuietGapMs, events[i].startMs - events[i - 1].endMs);
  }
  return { count: events.length, minOnsetGapMs, minQuietGapMs };
}

const lightningDefault = auditLightningIntervals(42);
// Hostile seizure attempt (interval_ms: 100) must still be clamped >= 1500ms!
const lightningHostile = auditLightningIntervals(99, { interval_ms: 100 });

// Seek parity on F09 lightning state
const l500a = JSON.stringify(evaluateLightningFlashState(500, 42));
evaluateLightningFlashState(2700, 42);
const l500b = JSON.stringify(evaluateLightningFlashState(500, 42));

// 5. F05 WeakMap pattern cache isolation + bounded LRU <= 24 + invalidateSceneFxCache()
globalThis.OffscreenCanvas = class {
  constructor(w, h) { this.width = w; this.height = h; }
  getContext() { return makeSceneCtx("tile", false); }
};
invalidateSceneFxCache();
const ctxA = makeSceneCtx("ctxA", false);
const ctxB = makeSceneCtx("ctxB", false);

let patA = null;
let patB = null;
const origFillA = ctxA.fillRect.bind(ctxA);
ctxA.fillRect = (...a) => { patA = ctxA.fillStyle; return origFillA(...a); };
const origFillB = ctxB.fillRect.bind(ctxB);
ctxB.fillRect = (...a) => { patB = ctxB.fillStyle; return origFillB(...a); };

const crtItem = [{ id: "crt_scanlines_halftone", color: "#111111" }];
const crtDims = { width: 400, height: 400 };
renderSceneFx(ctxA, crtItem, crtDims);
const statsAfterFirstA = getSceneFxCacheStats(ctxA);
renderSceneFx(ctxA, crtItem, crtDims);
const statsAfterHitA = getSceneFxCacheStats(ctxA);
renderSceneFx(ctxB, crtItem, crtDims);

// Exceed MAX_SCENE_FX_CACHE_ENTRIES (24) with 32 distinct colors on ctxA
for (let i = 0; i < 32; i += 1) {
  const hex = "#" + String(100000 + i).slice(0, 6);
  renderSceneFx(ctxA, [{ id: "crt_scanlines_halftone", color: hex }], { width: 400, height: 400 });
}
const statsAtCapA = getSceneFxCacheStats(ctxA);
invalidateSceneFxCache();
const statsAfterInvalidate = getSceneFxCacheStats(ctxA);
delete globalThis.OffscreenCanvas;

console.log(JSON.stringify({
  count: SUPPORTED_SCENE_FX.length,
  maxActive: MAX_SCENE_FX_ACTIVE,
  minLightningIntervalMs: LIGHTNING_MIN_INTERVAL_MS,
  maxCacheEntries: MAX_SCENE_FX_CACHE_ENTRIES,
  allSpecsValid,
  allFullRendered,
  allMinRendered,
  fiveActiveIds: fiveRes.activeIds,
  fiveSkippedCount: fiveRes.skippedCount,
  fiveWcagSafe: fiveRes.wcagFlashSafe,
  bokehP4LargerAndFaster:
    bokehMeta.p4AvgRadius > bokehMeta.p1AvgRadius && bokehMeta.p4AvgSpeed > bokehMeta.p1AvgSpeed,
  lightningDefault,
  lightningHostile,
  lightningSeekParity: l500a === l500b,
  weakMapIsolated:
    patA !== patB && patA?.owner === "ctxA" && patB?.owner === "ctxB",
  cacheHitIncremented: statsAfterHitA.hits === statsAfterFirstA.hits + 1,
  cacheCappedAt24: statsAtCapA.entries === 24,
  cacheClearedOnInvalidate: statsAfterInvalidate.entries === 0,
  nanDetected,
}));
"""
    res = _run_node_esm_json(script)
    assert res["count"] == 12
    assert res["maxActive"] == 2
    assert res["minLightningIntervalMs"] == 1500
    assert res["maxCacheEntries"] == 24
    assert res["allSpecsValid"] is True
    assert res["allFullRendered"] is True
    assert res["allMinRendered"] is True
    assert res["fiveActiveIds"] == ["anamorphic_lens_flare", "film_burn_light_leak"]
    assert res["fiveSkippedCount"] == 3
    assert res["fiveWcagSafe"] is True
    assert res["bokehP4LargerAndFaster"] is True
    assert res["lightningDefault"]["count"] >= 2
    assert res["lightningDefault"]["minOnsetGapMs"] >= 1500
    assert res["lightningDefault"]["minQuietGapMs"] >= 1500
    assert res["lightningHostile"]["count"] >= 2
    assert res["lightningHostile"]["minOnsetGapMs"] >= 1500
    assert res["lightningHostile"]["minQuietGapMs"] >= 1500
    assert res["lightningSeekParity"] is True
    assert res["weakMapIsolated"] is True
    assert res["cacheHitIncremented"] is True
    assert res["cacheCappedAt24"] is True
    assert res["cacheClearedOnInvalidate"] is True
    assert res["nanDetected"] is False


# ---------------------------------------------------------------------------
# PR #65 review regressions (B-01 ... B-13 + P3 hardening). Each test reproduces the
# review report repro and asserts the fixed behavior.
# ---------------------------------------------------------------------------

_REC_CTX_JS = r"""
const CTX_METHODS = [
  "save", "restore", "translate", "rotate", "scale", "beginPath", "closePath",
  "moveTo", "lineTo", "arc", "ellipse", "roundRect", "rect", "fill", "stroke",
  "fillRect", "strokeRect", "fillText", "strokeText", "clip", "quadraticCurveTo",
  "bezierCurveTo", "measureText", "createLinearGradient", "createRadialGradient",
  "createPattern", "setLineDash",
];
function makeRec(opts = {}) {
  const omit = new Set(opts.omit || []);
  const record = opts.record !== false;
  const rec = { calls: [], nonFinite: 0, nonFiniteCalls: [] };
  const t = {
    globalAlpha: 1, fillStyle: "#000", strokeStyle: "#000", lineWidth: 1,
    font: "10px sans-serif", direction: "ltr", textAlign: "left", textBaseline: "alphabetic",
  };
  for (const m of CTX_METHODS) {
    if (omit.has(m)) continue;
    t[m] = (...args) => {
      for (const a of args) {
        if (typeof a === "number" && !Number.isFinite(a)) {
          rec.nonFinite += 1;
          if (rec.nonFiniteCalls.length < 5) rec.nonFiniteCalls.push({ m, args: String(args) });
        }
      }
      if (record) rec.calls.push({ m, args, fillStyle: t.fillStyle, font: t.font });
      if (m === "measureText") return { width: String(args[0]).length * 10 };
      if (m === "createLinearGradient" || m === "createRadialGradient") {
        return { addColorStop() {} };
      }
      if (m === "createPattern") return { pattern: true };
      return undefined;
    };
  }
  t.__rec = rec;
  return t;
}
"""


def test_b01_t14_prefix_suffix_sanitized_and_capped() -> None:
    """B-01: T14 prefix/suffix strip BiDi overrides, cap at 64 chars, total <= MAX_TEXT_LEN."""
    script = _REC_CTX_JS + r"""
import { evaluateRollingCounter, renderTextFx } from "./renderer/engine/text_fx.mjs";
const rlo = "\u202e";
const longPre = "A".repeat(5004) + rlo;
const longSuf = rlo + "B".repeat(5000);
const ev = evaluateRollingCounter("250", 1, { prefix: longPre, suffix: longSuf });
const ctx = makeRec();
const r = renderTextFx(ctx, { id: "T14", prefix: longPre, suffix: longSuf }, "250", {});
const drawn = ctx.__rec.calls.filter((c) => c.m === "fillText").map((c) => String(c.args[0]));
console.log(JSON.stringify({
  text: ev.text,
  renderedText: r.text,
  drawnMaxLen: Math.max(...drawn.map((d) => d.length)),
  anyRlo: [ev.text, r.text, ...drawn].some((d) => d.includes(rlo)),
}));
"""
    res = _run_node_esm_json(script)
    assert res["text"] == "A" * 64 + "250" + "B" * 64
    assert res["renderedText"] == res["text"]
    assert res["drawnMaxLen"] <= 240
    assert res["anyRlo"] is False


def test_b02_vfx_no_non_finite_canvas_args_dense_sweep() -> None:
    """B-02: all 8 presets pass 0 non-finite args to arc/moveTo/lineTo/ellipse; u in [0, 1)."""
    script = _REC_CTX_JS + r"""
import {
  SUPPORTED_VFX_PRESETS,
  evaluateVfxParticles,
  renderVfxLayer,
} from "./renderer/engine/vfx_engine.mjs";
const ctx = makeRec({ record: false });
const times = [219793.31916515547];
for (let t = 0; t <= 300000; t += 1997.3) times.push(t);
for (let k = -200; k <= 200; k += 1) times.push(219793.31916515547 + k * 0.37);
let badParticles = 0;
let uOutOfRange = 0;
for (const preset of SUPPORTED_VFX_PRESETS) {
  // seed 1 + count 150 + timeMs 219793.31916515547 is the review repro (u = -8.9e-15).
  for (const seed of [1, 42, 7]) {
    for (const timeMs of times) {
      renderVfxLayer(ctx, { preset, count: 150, seed }, { timeMs });
    }
    const pts = evaluateVfxParticles(preset, { timeMs: times[0], count: 150, seed });
    for (const p of pts) {
      if (!(p.u >= 0 && p.u < 1)) uOutOfRange += 1;
      for (const v of Object.values(p)) {
        if (typeof v === "number" && !Number.isFinite(v)) badParticles += 1;
      }
    }
  }
}
console.log(JSON.stringify({
  nonFinite: ctx.__rec.nonFinite,
  sample: ctx.__rec.nonFiniteCalls,
  badParticles,
  uOutOfRange,
}));
"""
    res = _run_node_esm_json(script)
    assert res["nonFinite"] == 0, res["sample"]
    assert res["badParticles"] == 0
    assert res["uOutOfRange"] == 0


def test_b03_scene_fx_cache_invalidate_releases_tiles_and_weakmap() -> None:
    """B-03: invalidate swaps in a fresh WeakMap, zeroes tracked tiles; stats stay accurate."""
    src = (ENGINE_DIR / "scene_fx.mjs").read_text(encoding="utf-8")
    assert re.search(r"\blet _sceneFxPatternCacheByCtx = new WeakMap\(\)", src)
    inval = src.split("export function invalidateSceneFxCache()", 1)[1].split("\n}\n", 1)[0]
    assert "_sceneFxPatternCacheByCtx = new WeakMap()" in inval
    script = _REC_CTX_JS + r"""
const tiles = [];
globalThis.OffscreenCanvas = class {
  constructor(w, h) { this.width = w; this.height = h; tiles.push(this); }
  getContext() { return makeRec({ record: false }); }
};
const {
  renderSceneFx,
  invalidateSceneFxCache,
  getSceneFxCacheStats,
} = await import("./renderer/engine/scene_fx.mjs");
invalidateSceneFxCache();
const ctxA = makeRec({ record: false });
for (let i = 0; i < 30; i += 1) {
  const hex = "#" + String(100000 + i).slice(0, 6);
  renderSceneFx(ctxA, [{ id: "F05", color: hex }], { width: 400, height: 400 });
}
const before = getSceneFxCacheStats(ctxA);
const tilesBefore = tiles.length;
const zeroedByLru = tiles.filter((t) => t.width === 0 && t.height === 0).length;
invalidateSceneFxCache();
const after = getSceneFxCacheStats(ctxA);
const allZeroed = tiles.every((t) => t.width === 0 && t.height === 0);
renderSceneFx(ctxA, [{ id: "F05", color: "#123456" }], { width: 400, height: 400 });
const reuse = getSceneFxCacheStats(ctxA);
console.log(JSON.stringify({
  tiles: tilesBefore,
  beforeEntries: before.entries,
  beforeTracked: before.trackedTiles,
  zeroedByLru,
  afterEntries: after.entries,
  afterTracked: after.trackedTiles,
  allZeroed,
  reuseEntries: reuse.entries,
  reuseMisses: reuse.misses,
}));
"""
    res = _run_node_esm_json(script)
    assert res["tiles"] == 30
    assert res["beforeEntries"] == 24
    assert res["beforeTracked"] == 24
    assert res["zeroedByLru"] == 6
    assert res["afterEntries"] == 0
    assert res["afterTracked"] == 0
    assert res["allZeroed"] is True
    assert res["reuseEntries"] == 1
    assert res["reuseMisses"] == 1


def test_b04_sanitize_text_truncation_and_object_coercion() -> None:
    """B-04 + P3: no lone surrogate/dangling ZWNJ after truncation; objects never coerced."""
    script = r"""
import { sanitizeText } from "./renderer/engine/safe_props.mjs";
import { evaluatePersianSafeTypewriter } from "./renderer/engine/text_fx.mjs";
const emoji = sanitizeText("a".repeat(239) + "\u{1F600}", 240);
const zwnj = sanitizeText("x".repeat(239) + "\u200c\u0628", 240);
const zwj = sanitizeText("y".repeat(238) + "\u200d\u200c\u0628", 240);
const word = "\u0645\u06cc\u200c";
const tw = evaluatePersianSafeTypewriter(word.repeat(90), 1);
let nullProto = "throw";
try { nullProto = sanitizeText(Object.create(null)); } catch { nullProto = "throw"; }
const lastCode = (s) => (s.length ? s.charCodeAt(s.length - 1) : 0);
console.log(JSON.stringify({
  emojiLen: emoji.length,
  emojiLoneHigh: lastCode(emoji) >= 0xd800 && lastCode(emoji) <= 0xdbff,
  zwnjTail: /[\u200c\u200d]$/.test(zwnj),
  zwjTail: /[\u200c\u200d]$/.test(zwj),
  zwjLen: zwj.length,
  twTail: /[\u200c\u200d]$/.test(tw),
  twLen: tw.length,
  nullProto,
  objToString: sanitizeText({ toString() { return "evil"; } }),
  arr: sanitizeText(["a"]),
  num: sanitizeText(12),
  bool: sanitizeText(true),
  str: sanitizeText("  \u0633\u0644\u0627\u0645  "),
}));
"""
    res = _run_node_esm_json(script)
    assert res["emojiLen"] == 239
    assert res["emojiLoneHigh"] is False
    assert res["zwnjTail"] is False
    assert res["zwjTail"] is False
    assert res["zwjLen"] == 238
    assert res["twTail"] is False
    assert 0 < res["twLen"] <= 240
    assert res["nullProto"] == ""
    assert res["objToString"] == ""
    assert res["arr"] == ""
    assert res["num"] == "12"
    assert res["bool"] == "true"
    assert res["str"] == "\u0633\u0644\u0627\u0645"


def test_b05_t08_font_size_never_below_8px() -> None:
    """B-05: T08 with a narrow rect and many words keeps every word font >= 8px."""
    script = _REC_CTX_JS + r"""
import { renderTextFx } from "./renderer/engine/text_fx.mjs";
const ctx = makeRec();
const text = Array.from({ length: 40 }, (_, i) => "w" + i).join(" ");
const r = renderTextFx(
  ctx,
  { id: "T08", font_size: 14 },
  text,
  { x: 0, y: 0, width: 32, height: 40 },
);
const sizes = ctx.__rec.calls
  .filter((c) => c.m === "fillText")
  .map((c) => Number((/(\d+(?:\.\d+)?)px/.exec(c.font) || [0, 0])[1]));
console.log(JSON.stringify({ rendered: r.rendered, minSize: Math.min(...sizes), n: sizes.length }));
"""
    res = _run_node_esm_json(script)
    assert res["rendered"] is True
    assert res["n"] == 40
    assert res["minSize"] >= 8


def test_b06_f12_speedline_cadence_at_most_3hz_and_truthful_metadata() -> None:
    """B-06: F12 changes state at >= 334ms intervals (<= 3 Hz); maxFlashHz matches manifest."""
    script = _REC_CTX_JS + r"""
import { SCENE_FX_SPECS, renderSceneFx } from "./renderer/engine/scene_fx.mjs";
let prev = null;
const changes = [];
for (let t = 0; t <= 6000; t += 1) {
  const ctx = makeRec();
  renderSceneFx(ctx, ["F12"], { width: 640, height: 640, timeMs: t, seed: 9 });
  const sig = JSON.stringify(ctx.__rec.calls.filter((c) => c.m === "moveTo").map((c) => c.args));
  if (prev !== null && sig !== prev) changes.push(t);
  prev = sig;
}
let minGap = Infinity;
for (let i = 1; i < changes.length; i += 1) minGap = Math.min(minGap, changes[i] - changes[i - 1]);
let maxPerSecond = 0;
for (let s = 0; s < 6; s += 1) {
  maxPerSecond = Math.max(
    maxPerSecond,
    changes.filter((t) => t >= s * 1000 && t < (s + 1) * 1000).length,
  );
}
console.log(JSON.stringify({
  changes: changes.length,
  minGap,
  maxPerSecond,
  maxFlashHz: SCENE_FX_SPECS.comic_speedline_frame.maxFlashHz,
}));
"""
    res = _run_node_esm_json(script)
    assert res["changes"] >= 10
    assert res["minGap"] >= 334
    assert res["maxPerSecond"] <= 3
    assert 0 < res["maxFlashHz"] <= 3
    mf = json.loads(VFX_MANIFEST.read_text(encoding="utf-8"))
    f12 = next(item for item in mf["scene_fx"] if item["code"] == "F12")
    assert f12["max_flash_hz"] == res["maxFlashHz"]


def test_b07_t14_parsing_keeps_sign_separators_and_never_invents_target() -> None:
    """B-07: trailing comma kept, leading '+' kept, Persian separators kept, no invented 100."""
    script = r"""
import { evaluateRollingCounter as ev } from "./renderer/engine/text_fx.mjs";
console.log(JSON.stringify({
  trailingComma: ev("1,250, items", 1).text,
  plus: ev("+15%", 1).text,
  plusMid: ev("+15%", 0.5).text.startsWith("+"),
  faGroup: ev("\u06f1\u06f2\u06f5\u066c\u06f0\u06f0\u06f0 \u062a\u0648\u0645\u0627\u0646", 1).text,
  faDecimal: ev("\u06f3\u066b\u06f5 \u062f\u0631\u0635\u062f", 1).text,
  faAsciiComma: ev("\u06f1\u06f2\u06f5,\u06f0\u06f0\u06f0 \u062a\u0648\u0645\u0627\u0646", 1).text,
  latin: ev("$2,500", 1).text,
  noNumber: ev("no digits here", 1),
  noNumberTo: ev("score", 1, { to: 50 }).text,
}));
"""
    res = _run_node_esm_json(script)
    assert res["trailingComma"] == "1,250, items"
    assert res["plus"] == "+15%"
    assert res["plusMid"] is True
    toman = "\u062a\u0648\u0645\u0627\u0646"
    assert res["faGroup"] == "\u06f1\u06f2\u06f5\u066c\u06f0\u06f0\u06f0 " + toman
    assert res["faDecimal"] == "\u06f3\u066b\u06f5 \u062f\u0631\u0635\u062f"
    assert res["faAsciiComma"] == "\u06f1\u06f2\u06f5,\u06f0\u06f0\u06f0 " + toman
    assert res["latin"] == "$2,500"
    assert res["noNumber"]["text"] == "no digits here"
    assert res["noNumber"]["numericValue"] is None
    assert res["noNumberTo"] == "50 score"


def test_b08_rolling_counter_tolerates_null_and_null_proto_cfg() -> None:
    """B-08: evaluateRollingCounter(..., null) and null-prototype cfg never throw."""
    script = r"""
import { evaluateRollingCounter } from "./renderer/engine/text_fx.mjs";
const out = {};
const safeRun = (fn) => { try { return fn(); } catch { return "throw"; } };
out.nullCfg = safeRun(() => evaluateRollingCounter("42", 1, null).text);
const np = Object.create(null);
np.prefix = "#";
out.nullProto = safeRun(() => evaluateRollingCounter("42", 1, np).text);
out.arrCfg = safeRun(() => evaluateRollingCounter("7", 1, [1, 2]).text);
console.log(JSON.stringify(out));
"""
    res = _run_node_esm_json(script)
    assert res == {"nullCfg": "42", "nullProto": "#42", "arrCfg": "7"}


def test_b09_renderers_guard_missing_save_restore_and_bounded_scan() -> None:
    """B-09: no save/restore -> rendered:false (no throw); renderSceneFx scan is bounded."""
    script = _REC_CTX_JS + r"""
import { performance } from "node:perf_hooks";
import { renderVfxLayer } from "./renderer/engine/vfx_engine.mjs";
import { renderTextFx } from "./renderer/engine/text_fx.mjs";
import { renderSceneFx, MAX_SCENE_FX_SCAN_ITEMS } from "./renderer/engine/scene_fx.mjs";
const out = {};
for (const omit of [["save"], ["restore"], ["save", "restore"]]) {
  const ctx = makeRec({ omit });
  const key = omit.join("+");
  try {
    out[key] = [
      renderVfxLayer(ctx, "rain", { timeMs: 100 }).rendered,
      renderTextFx(ctx, "T01", "hello", {}).rendered,
      renderSceneFx(ctx, ["F01"], { timeMs: 100 }).rendered,
    ];
  } catch (e) {
    out[key] = "throw";
  }
}
const junk = Array.from({ length: 100000 }, (_, i) => ({ id: "nope_" + i }));
const late = junk.slice();
late[70] = "F01";
const okCtx = makeRec({ record: false });
const t0 = performance.now();
const lateRes = renderSceneFx(okCtx, late, { timeMs: 10 });
const elapsedMs = performance.now() - t0;
const front = ["F01", "F02", "F03", ...junk];
const frontRes = renderSceneFx(okCtx, front, { timeMs: 10 });
out.scanCap = MAX_SCENE_FX_SCAN_ITEMS;
out.lateRendered = lateRes.rendered;
out.elapsedMs = elapsedMs;
out.frontActive = frontRes.activeIds;
out.frontSkipped = frontRes.skippedCount;
console.log(JSON.stringify(out));
"""
    res = _run_node_esm_json(script)
    for key in ("save", "restore", "save+restore"):
        assert res[key] == [False, False, False], key
    assert res["scanCap"] == 64
    assert res["lateRendered"] is False
    assert res["elapsedMs"] < 25
    assert res["frontActive"] == ["anamorphic_lens_flare", "film_burn_light_leak"]
    assert res["frontSkipped"] == 1


def test_b10_stage_wait_ready_preloads_text_fx_font_family() -> None:
    """B-10: __PERSIANCRAFT_WAIT_READY__ pushes text_fx.font_family/fontFamily onto stacks."""
    html = (REPO_ROOT / "renderer" / "templates" / "stage.html").read_text(encoding="utf-8")
    body = html.split("window.__PERSIANCRAFT_WAIT_READY__ = async function", 1)[1]
    body = body.split("const probeLoads", 1)[0]
    assert "bp.text_fx" in body
    assert re.search(r'\[\s*"font_family",\s*"fontFamily"\s*\]', body)
    assert "activeStacks.push(tfx[fk])" in body


def test_b11_flying_bills_finite_difference_ode() -> None:
    """B-11: flying_bills satisfies y'' = drag * (vyTerm - y') via central finite differences."""
    script = r"""
import { evaluateVfxParticles } from "./renderer/engine/vfx_engine.mjs";
const dtMs = 2;
const dt = dtMs / 1000;
let checked = 0;
let maxRelErrY = 0;
let maxRelErrX = 0;
for (const tMs of [1250, 3333.3, 7777, 12001]) {
  const opts = { width: 1080, height: 1920, count: 60, seed: 123 };
  const a = evaluateVfxParticles("flying_bills", { ...opts, timeMs: tMs - dtMs });
  const b = evaluateVfxParticles("flying_bills", { ...opts, timeMs: tMs });
  const c = evaluateVfxParticles("flying_bills", { ...opts, timeMs: tMs + dtMs });
  for (let i = 0; i < b.length; i += 1) {
    if (a[i].cycle !== b[i].cycle || c[i].cycle !== b[i].cycle) continue;
    const vy = (c[i].y - a[i].y) / (2 * dt);
    const ay = (c[i].y - 2 * b[i].y + a[i].y) / (dt * dt);
    const ayOde = b[i].drag * (b[i].vyTerm - vy);
    maxRelErrY = Math.max(maxRelErrY, Math.abs(ay - ayOde) / Math.max(1, Math.abs(ayOde)));
    const sway = (p, t) => p.swayAmp * Math.sin(p.swayFreq * t + p.swayPhase);
    const xa = a[i].x - sway(b[i], a[i].t);
    const xb = b[i].x - sway(b[i], b[i].t);
    const xc = c[i].x - sway(b[i], c[i].t);
    const vx = (xc - xa) / (2 * dt);
    const ax = (xc - 2 * xb + xa) / (dt * dt);
    const axOde = -b[i].drag * vx;
    maxRelErrX = Math.max(maxRelErrX, Math.abs(ax - axOde) / Math.max(1, Math.abs(axOde)));
    checked += 1;
  }
}
console.log(JSON.stringify({ checked, maxRelErrY, maxRelErrX }));
"""
    res = _run_node_esm_json(script)
    assert res["checked"] >= 100
    assert res["maxRelErrY"] < 0.02
    assert res["maxRelErrX"] < 0.02


def test_b11_all_8_presets_perf_under_1_5ms_at_150_particles() -> None:
    """B-11: every VFX preset averages < 1.5 ms/frame at 150 particles."""
    script = _REC_CTX_JS + r"""
import { performance } from "node:perf_hooks";
import { SUPPORTED_VFX_PRESETS, renderVfxLayer } from "./renderer/engine/vfx_engine.mjs";
// Lightweight no-op Canvas2D mock so the benchmark measures engine cost, not mock overhead.
const ctx = { globalAlpha: 1, fillStyle: "#000", strokeStyle: "#000", lineWidth: 1 };
for (const m of CTX_METHODS) ctx[m] = () => undefined;
const avg = {};
for (const preset of SUPPORTED_VFX_PRESETS) {
  for (let f = 0; f < 15; f += 1) {
    renderVfxLayer(ctx, { preset, count: 150, seed: 7 }, { timeMs: f * 33 });
  }
  const frames = 120;
  const t0 = performance.now();
  for (let f = 0; f < frames; f += 1) {
    const dims = { width: 1080, height: 1920, timeMs: f * 33 };
    renderVfxLayer(ctx, { preset, count: 150, seed: 7 }, dims);
  }
  avg[preset] = (performance.now() - t0) / frames;
}
console.log(JSON.stringify(avg));
"""
    res = _run_node_esm_json(script)
    assert len(res) == 8
    for preset, ms in res.items():
        assert ms < 1.5, f"{preset} too slow: {ms:.3f} ms/frame"


def test_b11_static_no_ctx_filter_assignment() -> None:
    """B-11: no `ctx.filter` / `.filter =` assignment anywhere in the 3 FX modules."""
    filter_assign = re.compile(r"\.filter\s*=(?!=)")
    for name in ("vfx_engine.mjs", "text_fx.mjs", "scene_fx.mjs"):
        src = (ENGINE_DIR / name).read_text(encoding="utf-8")
        assert not filter_assign.search(src), f"ctx.filter assignment found in {name}"
        assert "ctx.filter" not in src, f"ctx.filter reference found in {name}"


def test_b11_scene_fx_cache_releases_patterns_after_invalidate_gc() -> None:
    """B-11/B-03: after invalidate, cached patterns of a live ctx become collectable."""
    script = _REC_CTX_JS + r"""
if (typeof globalThis.gc !== "function") {
  console.log(JSON.stringify({ skipped: true }));
} else {
  globalThis.OffscreenCanvas = class {
    constructor(w, h) { this.width = w; this.height = h; }
    getContext() { return makeRec({ record: false }); }
  };
  const { renderSceneFx, invalidateSceneFxCache } = await import(
    "./renderer/engine/scene_fx.mjs"
  );
  const ctx = makeRec({ record: false });
  const refs = [];
  ctx.createPattern = () => {
    const pat = { big: new Array(1024).fill(1) };
    refs.push(new WeakRef(pat));
    return pat;
  };
  for (let i = 0; i < 8; i += 1) {
    const hex = "#" + String(200000 + i).slice(0, 6);
    renderSceneFx(ctx, [{ id: "F05", color: hex }], { width: 300, height: 300 });
  }
  ctx.fillStyle = "#000";
  const aliveBefore = refs.filter((r) => r.deref() !== undefined).length;
  invalidateSceneFxCache();
  for (let k = 0; k < 4; k += 1) {
    await new Promise((resolve) => setTimeout(resolve, 0));
    globalThis.gc();
  }
  const aliveAfter = refs.filter((r) => r.deref() !== undefined).length;
  console.log(JSON.stringify({ skipped: false, created: refs.length, aliveBefore, aliveAfter }));
}
"""
    res = _run_node_esm_json(script, node_args=("--expose-gc",))
    if res.get("skipped"):
        pytest.skip("node --expose-gc not available")
    assert res["created"] == 8
    assert res["aliveBefore"] == 8
    assert res["aliveAfter"] == 0


def test_b12_speedlines_direction_mirrors_output() -> None:
    """B-12: speedlines `left` is the exact mirror of `right` about x = width / 2."""
    script = r"""
import { evaluateVfxParticles } from "./renderer/engine/vfx_engine.mjs";
const base = { timeMs: 1234, width: 1080, height: 1920, count: 48, seed: 5 };
const right = evaluateVfxParticles("speedlines", { ...base, direction: "right" });
const left = evaluateVfxParticles("speedlines", { ...base, direction: "left" });
let maxMirrorErr = 0;
let maxDiff = 0;
for (let i = 0; i < right.length; i += 1) {
  maxMirrorErr = Math.max(
    maxMirrorErr,
    Math.abs(left[i].x - (1080 - right[i].x)),
    Math.abs(left[i].y - right[i].y),
    Math.abs(left[i].cx - (1080 - right[i].cx)),
  );
  maxDiff = Math.max(maxDiff, Math.abs(left[i].x - right[i].x));
}
console.log(JSON.stringify({ n: right.length, maxMirrorErr, maxDiff }));
"""
    res = _run_node_esm_json(script)
    assert res["n"] == 48
    assert res["maxMirrorErr"] < 1e-6
    assert res["maxDiff"] > 50


def test_b13_t02_rgb_accent_uses_smooth_oklab_shading() -> None:
    """B-13: T02 with an rgb()/rgba() accent shades in Oklab (no hard 2-color step)."""
    script = _REC_CTX_JS + r"""
import { renderTextFx } from "./renderer/engine/text_fx.mjs";
const styles = (accent) => {
  const ctx = makeRec();
  renderTextFx(ctx, { id: "T02", accent_color: accent, extrude_steps: 8 }, "TITLE", {});
  return ctx.__rec.calls.filter((c) => c.m === "fillText").slice(0, 8).map((c) => c.fillStyle);
};
const hex = styles("#f59e0b");
const rgb = styles("rgb(245, 158, 11)");
const rgba = styles("rgba(245, 158, 11, 0.5)");
console.log(JSON.stringify({
  hex,
  rgb,
  rgbaDistinct: new Set(rgba).size,
  rgbaAllRgba: rgba.every((s) => s.startsWith("rgba(")),
}));
"""
    res = _run_node_esm_json(script)
    assert len(res["hex"]) == 8
    assert res["rgb"] == res["hex"]
    assert len(set(res["rgb"])) == 8
    assert res["rgbaDistinct"] == 8
    assert res["rgbaAllRgba"] is True


def test_p3_safe_plain_object_drops_non_finite_keys_for_fallbacks() -> None:
    """P3: NaN/Infinity object keys are dropped (fallbacks apply); arrays keep 0 placeholders."""
    script = r"""
import { safePlainObject } from "./renderer/engine/safe_props.mjs";
import { evaluateVfxParticles } from "./renderer/engine/vfx_engine.mjs";
const o = safePlainObject({ a: NaN, b: Infinity, c: 1, arr: [NaN, 2], nested: { d: -Infinity } });
const nanSeed = JSON.stringify(evaluateVfxParticles("rain", { timeMs: 500, seed: NaN }));
const defSeed = JSON.stringify(evaluateVfxParticles("rain", { timeMs: 500 }));
console.log(JSON.stringify({
  keys: Object.keys(o).sort(),
  c: o.c,
  arr: o.arr,
  nestedKeys: Object.keys(o.nested),
  nanSeedUsesFallback: nanSeed === defSeed,
}));
"""
    res = _run_node_esm_json(script)
    assert res["keys"] == ["arr", "c", "nested"]
    assert res["c"] == 1
    assert res["arr"] == [0, 2]
    assert res["nestedKeys"] == []
    assert res["nanSeedUsesFallback"] is True


def test_p3_empty_string_keys_fall_through_to_next_candidate() -> None:
    """P3: `{ id: "", code: "F01" }` style configs resolve via the next non-empty key."""
    script = _REC_CTX_JS + r"""
import { renderVfxLayer } from "./renderer/engine/vfx_engine.mjs";
import { renderTextFx } from "./renderer/engine/text_fx.mjs";
import { renderSceneFx } from "./renderer/engine/scene_fx.mjs";
const ctx = makeRec({ record: false });
console.log(JSON.stringify({
  scene: renderSceneFx(ctx, [{ id: "", code: "F01" }], { timeMs: 5 }).activeIds,
  text: renderTextFx(ctx, { id: "  ", code: "T03" }, "hi", {}).fxId,
  vfx: renderVfxLayer(ctx, { preset: "", id: "rain" }, { timeMs: 5 }).preset,
}));
"""
    res = _run_node_esm_json(script)
    assert res == {
        "scene": ["anamorphic_lens_flare"],
        "text": "double_outline_sticker",
        "vfx": "rain",
    }


def test_p3_t05_draws_no_mark_at_progress_zero() -> None:
    """P3: T05 strokes nothing at progress = 0 (underline and oval) but strokes at 1."""
    script = _REC_CTX_JS + r"""
import { renderTextFx } from "./renderer/engine/text_fx.mjs";
const strokes = (markStyle, progress, omit = []) => {
  const ctx = makeRec({ omit });
  renderTextFx(ctx, { id: "T05", mark_style: markStyle, progress }, "\u0633\u0644\u0627\u0645", {});
  return ctx.__rec.calls.filter((c) => c.m === "stroke").length;
};
console.log(JSON.stringify({
  underline0: strokes("underline", 0),
  oval0: strokes("oval", 0),
  ovalNoEllipse0: strokes("oval", 0, ["ellipse"]),
  underline1: strokes("underline", 1),
  oval1: strokes("oval", 1),
}));
"""
    res = _run_node_esm_json(script)
    assert res["underline0"] == 0
    assert res["oval0"] == 0
    assert res["ovalNoEllipse0"] == 0
    assert res["underline1"] >= 1
    assert res["oval1"] >= 1
