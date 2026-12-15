"""Phase 1b (PR C1b): 18 Modular Environments, Oklab Lighting Rig, Cached Textures,
CPU-Safe D6/D5 DoF (smooth="low"), 6 Real-Photo Mixed-Media Modes + Harmony,
Overlays Per-Layer Dirty Diffing (O02), Governor T0..T3 (O04), and Preview Queue Backpressure (O06).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from persiancraft.core.container import build_container
from persiancraft.core.db import Database
from persiancraft.core.governor import (
    DegradationTier,
    InsufficientResourcesError,
    ResourceGovernor,
    ResourceSnapshot,
    classify_resource_pressure,
)
from persiancraft.core.settings import Settings
from persiancraft.pipeline.preview_queue import (
    DEFAULT_PROCESSING_STALE_SECONDS,
    FileQueuePreviewDispatcher,
    PreviewQueueOverloadedError,
    PreviewQueueWorker,
    purge_stale_files,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
RENDERER_DIR = REPO_ROOT / "renderer"
ENGINE_DIR = RENDERER_DIR / "engine"
SCENES_DIR = RENDERER_DIR / "scenes"
TEMPLATES_DIR = RENDERER_DIR / "templates"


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


def test_c1b_18_environments_oklab_lighting_beer_lambert_and_textures() -> None:
    env_url = (ENGINE_DIR / "scene_environments.mjs").as_uri()
    ext_url = (ENGINE_DIR / "scene_environments_ext.mjs").as_uri()
    light_url = (ENGINE_DIR / "lighting_rig.mjs").as_uri()
    tex_url = (ENGINE_DIR / "textures.mjs").as_uri()

    res = _run_node_esm_json(
        f"""
import {{
  SUPPORTED_ENVIRONMENTS,
  renderEnvironmentBackground,
  renderEnvironmentForeground,
}} from {json.dumps(env_url)};
import {{ EXTENDED_ENVIRONMENTS }} from {json.dumps(ext_url)};
import {{
  SUPPORTED_LIGHTING_PRESETS,
  computeBeerLambertHaze,
  computeCastShadowParams,
  evaluateLightingRig,
  mixOklabHex,
}} from {json.dumps(light_url)};
import {{
  MAX_TEXTURE_CACHE_ENTRIES,
  SUPPORTED_TEXTURE_PATTERNS,
  evaluateInfiniteScrollCells,
  getTextureCacheStats,
  hash32Unit,
  invalidateTextureCache,
}} from {json.dumps(tex_url)};

function makeMockCtx() {{
  let drawOps = 0;
  return {{
    get ops() {{ return drawOps; }},
    save() {{}}, restore() {{}}, translate() {{}}, rotate() {{}}, scale() {{}}, clip() {{}},
    beginPath() {{}}, closePath() {{}}, moveTo() {{}}, lineTo() {{}},
    stroke() {{ drawOps += 1; }}, fill() {{ drawOps += 1; }},
    arc() {{}}, ellipse() {{}}, roundRect() {{}}, rect() {{}},
    fillRect() {{ drawOps += 1; }}, strokeRect() {{ drawOps += 1; }},
    setLineDash() {{}},
    createLinearGradient() {{ return {{ addColorStop() {{}} }}; }},
    createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
    measureText(s) {{ return {{ width: String(s).length * 10 }}; }},
    fillText() {{ drawOps += 1; }},
  }};
}}

const envOps = {{}};
for (const envType of SUPPORTED_ENVIRONMENTS) {{
  const ctx = makeMockCtx();
  const bg = renderEnvironmentBackground(ctx, {{
    envType,
    envCfg: {{ lighting: {{ from: "day", to: "sunset" }} }},
    width: 540, height: 960, floorY: 643, scale: 0.5,
    camera: {{ x: 12, y: -4, zoom: 1.05 }},
    localTimeMs: 750, durationMs: 2000, accentColor: "#38bdf8",
  }});
  renderEnvironmentForeground(ctx, {{
    envType,
    envCfg: {{}},
    width: 540, height: 960, floorY: 643, scale: 0.5,
    camera: {{ x: 12, y: -4, zoom: 1.05 }},
    localTimeMs: 750, durationMs: 2000, accentColor: "#38bdf8",
  }});
  envOps[envType] = {{ ops: ctx.ops, lightingPreset: bg.lightingPreset }};
}}

const oklabMid = mixOklabHex("#fb923c", "#38bdf8", 0.5);
const rigStart = evaluateLightingRig({{ from: "day", to: "night" }}, 0, 2000);
const rigMid = evaluateLightingRig({{ from: "day", to: "night" }}, 1000, 2000);
const rigKf = evaluateLightingRig(
  {{
    keyframes: [
      {{ t_ms: 0, preset: "day" }},
      {{ t_ms: 1000, preset: "cyber" }},
      {{ t_ms: 2000, preset: "noir" }},
    ],
  }},
  1000,
  2000,
);
const haze0 = computeBeerLambertHaze(0, 0.002);
const hazeMid = computeBeerLambertHaze(-180, 0.002);
const hazeFar = computeBeerLambertHaze(-400, 0.002);
const shadowGround = computeCastShadowParams(rigStart, 0);
const shadowJump = computeCastShadowParams(rigStart, 140);

const h1 = hash32Unit(12345);
const h2 = hash32Unit(12345);
const cells = evaluateInfiniteScrollCells(540, 1080, 360);
invalidateTextureCache();

console.log(JSON.stringify({{
  envCount: SUPPORTED_ENVIRONMENTS.length,
  extCount: EXTENDED_ENVIRONMENTS.length,
  envOps,
  lightingPresets: SUPPORTED_LIGHTING_PRESETS,
  oklabMid,
  rigStartKey: rigStart.keyHex,
  rigMidKey: rigMid.keyHex,
  rigKfId: rigKf.id,
  haze: [haze0, hazeMid, hazeFar],
  shadowGroundAlpha: shadowGround.contactAlpha,
  shadowJumpAlpha: shadowJump.contactAlpha,
  texturePatterns: SUPPORTED_TEXTURE_PATTERNS,
  maxTexCache: MAX_TEXTURE_CACHE_ENTRIES,
  texStats: getTextureCacheStats(),
  hashDet: h1 === h2 && h1 >= 0 && h1 < 1,
  cellsCount: cells.length,
}}));
"""
    )

    assert res["envCount"] == 18
    assert res["extCount"] == 11
    for env_name, info in res["envOps"].items():
        assert info["ops"] > 0, f"Environment {env_name} rendered 0 draw operations"
        assert info["lightingPreset"] in ("day", "sunset")
    assert len(res["lightingPresets"]) == 6
    assert res["oklabMid"].startswith("#") and len(res["oklabMid"]) == 7
    assert res["rigMidKey"] != res["rigStartKey"]
    assert res["rigKfId"] == "cyber"
    assert res["haze"][0] == 0
    assert res["haze"][0] < res["haze"][1] < res["haze"][2]
    assert res["shadowJumpAlpha"] < res["shadowGroundAlpha"]
    assert len(res["texturePatterns"]) == 5
    assert res["maxTexCache"] == 16
    assert res["hashDet"] is True
    assert res["cellsCount"] >= 5


def test_c1b_cpu_safe_dof_low_smoothing_and_6_real_photo_modes() -> None:
    env_url = (ENGINE_DIR / "scene_environments.mjs").as_uri()
    photo_url = (ENGINE_DIR / "photo_harmony.mjs").as_uri()
    bp_url = (SCENES_DIR / "blueprint_puppet.mjs").as_uri()

    res = _run_node_esm_json(
        f"""
import {{
  MAX_OFFSCREEN_CANVASES,
  MAX_OFFSCREEN_TOTAL_PIXELS,
  applyCpuSafeDofPass,
  collectBundlePlateUrls,
  computeThinLensCoC,
}} from {json.dumps(env_url)};
import {{
  SUPPORTED_PHOTO_MODES,
  computeDeltaE76,
  computeHarmonyFromRgb,
  renderPhotoMediaMode,
}} from {json.dumps(photo_url)};
import {{ renderScene }} from {json.dumps(bp_url)};

const cocFocus = computeThinLensCoC(0, 0);
const cocNear = computeThinLensCoC(-70, 0);
const cocFar = computeThinLensCoC(-180, 0);

// Mock OffscreenCanvas to verify D6 (1/8) & D5 (1/4) sizes & imageSmoothingQuality === "low"
const observedQualities = [];
function makeCtx() {{
  return {{
    _iq: "unset",
    set imageSmoothingQuality(v) {{ this._iq = v; observedQualities.push(v); }},
    get imageSmoothingQuality() {{ return this._iq; }},
    setTransform() {{}}, clearRect() {{}},
    save() {{}}, restore() {{}}, translate() {{}}, rotate() {{}}, scale() {{}}, clip() {{}},
    beginPath() {{}}, closePath() {{}}, moveTo() {{}}, lineTo() {{}}, quadraticCurveTo() {{}},
    stroke() {{}}, fill() {{}}, arc() {{}}, ellipse() {{}}, roundRect() {{}}, rect() {{}},
    fillRect() {{}}, strokeRect() {{}}, setLineDash() {{}}, drawImage() {{}},
    createLinearGradient() {{ return {{ addColorStop() {{}} }}; }},
    createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
    measureText(s) {{ return {{ width: String(s).length * 10 }}; }},
    fillText() {{}},
  }};
}}
class FakeOffscreen {{
  constructor(w, h) {{ this.width = w; this.height = h; }}
  getContext() {{ return makeCtx(); }}
}}
globalThis.OffscreenCanvas = FakeOffscreen;

const ctx = makeCtx();
const d6 = applyCpuSafeDofPass(ctx, () => {{}}, 1080, 1920, {{ tier: "d6" }});
const d5 = applyCpuSafeDofPass(ctx, () => {{}}, 1080, 1920, {{ tier: "d5" }});

const warm = computeHarmonyFromRgb([0.85, 0.45, 0.18], "#18181b");
const cool = computeHarmonyFromRgb([0.14, 0.35, 0.72], "#18181b");
const darkLowContrast = computeHarmonyFromRgb([0.1, 0.1, 0.12], "#18181b");
const deltaHigh = computeDeltaE76("#ffffff", "#0f172a");

const allowAssets = {{ "photos/city.jpg": "/abs/city.jpg" }};
const modeResults = {{}};
for (const mode of SUPPORTED_PHOTO_MODES) {{
  const r = renderPhotoMediaMode(
    ctx,
    {{ mode, image_url: "photos/city.jpg", label: "تست عکس واقعی" }},
    {{
      width: 540, height: 960, scale: 0.5,
      localTimeMs: 800, durationMs: 2000, bundleAssets: allowAssets,
    }},
  );
  modeResults[mode] = {{ mode: r.mode, safeUrl: r.safeUrl, temp: r.harmony.temperature }};
}}

const collected = collectBundlePlateUrls(
  {{
    assets: allowAssets,
    beats: [
      {{
        props: {{
          photo_media: [
            {{ mode: "pinboard_polaroid", image_url: "photos/city.jpg" }},
            {{ mode: "pinboard_polaroid", image_url: "https://evil.example/x.jpg" }},
            {{ mode: "pinboard_polaroid", image_url: "../etc/passwd" }},
          ],
        }},
      }},
    ],
  }},
  allowAssets,
);

const bpRes = renderScene(ctx, null, {{
  width: 540, height: 960, fps: 30, localTimeMs: 700, timeMs: 700, durationMs: 2000,
  bundleAssets: allowAssets,
  beat: {{
    id: "b_photo",
    props: {{
      rig_mode: "stickman",
      environment: "podcast_studio",
      environment_props: {{ dof: "d6", lighting: "sunset" }},
      photo_media: [
        {{ mode: "dof_blurred_photo_bg", image_url: "photos/city.jpg" }},
        {{ mode: "pinboard_polaroid", image_url: "photos/city.jpg", label: "پادکست" }},
      ],
      actors: [{{ id: "a1", x: 0.5 }}],
    }},
  }},
}});

console.log(JSON.stringify({{
  coc: [cocFocus, cocNear, cocFar],
  maxOffscreen: [MAX_OFFSCREEN_CANVASES, MAX_OFFSCREEN_TOTAL_PIXELS],
  d6, d5,
  observedQualities,
  warm, cool, darkLowContrast, deltaHigh,
  photoModesCount: SUPPORTED_PHOTO_MODES.length,
  modeResults,
  collected,
  bpRes: {{
    dofApplied: bpRes.dofApplied,
    lightingPreset: bpRes.lightingPreset,
    photoModesRendered: bpRes.photoModesRendered,
  }},
}}));
"""
    )

    assert res["coc"][0] == 0
    assert res["coc"][0] < res["coc"][1] < res["coc"][2]
    assert res["maxOffscreen"] == [3, 1_048_576]
    assert res["d6"]["applied"] is True
    assert (res["d6"]["offscreenW"], res["d6"]["offscreenH"]) == (135, 240)
    assert res["d5"]["applied"] is True
    assert (res["d5"]["offscreenW"], res["d5"]["offscreenH"]) == (270, 480)
    assert len(res["observedQualities"]) >= 2
    assert all(q == "low" for q in res["observedQualities"]), res["observedQualities"]
    assert res["warm"]["temperature"] == "warm"
    assert res["cool"]["temperature"] == "cool"
    assert res["darkLowContrast"]["needsStickerBorder"] is True
    assert res["deltaHigh"] > 60
    assert res["photoModesCount"] == 6
    for mode, info in res["modeResults"].items():
        assert info["mode"] == mode
        assert info["safeUrl"] == "/assets/photos/city.jpg"
    assert res["collected"] == ["/assets/photos/city.jpg"]
    assert res["bpRes"]["dofApplied"] is True
    assert res["bpRes"]["lightingPreset"] == "sunset"
    assert res["bpRes"]["photoModesRendered"] == ["dof_blurred_photo_bg", "pinboard_polaroid"]


def test_c1b_overlays_per_layer_dirty_diffing_preserves_watermark_and_iframe() -> None:
    overlays_url = (TEMPLATES_DIR / "overlays.js").as_uri()
    res = _run_node_esm_json(
        f"""
import {{ renderCompositionLayers }} from {json.dumps(overlays_url)};

let rootClears = 0;
let layerClears = 0;
class MockNode {{
  constructor(tag) {{
    this.tagName = tag;
    this.children = [];
    this.attributes = {{}};
    this.style = {{}};
    this.className = "";
    this._text = "";
    this.ownerDocument = doc;
  }}
  get firstChild() {{ return this.children[0] || null; }}
  get childNodes() {{ return this.children; }}
  set textContent(v) {{ this._text = String(v); this.children = []; }}
  get textContent() {{
    if (this.children.length === 0) return this._text;
    return this.children.map((c) => c.textContent).join("");
  }}
  setAttribute(k, v) {{ this.attributes[k] = String(v); }}
  getAttribute(k) {{ return this.attributes[k] ?? null; }}
  appendChild(c) {{ this.children.push(c); return c; }}
  removeChild(c) {{
    const i = this.children.indexOf(c);
    if (i >= 0) this.children.splice(i, 1);
    return c;
  }}
  replaceChildren() {{
    if (this === rootEl) rootClears += 1;
    else layerClears += 1;
    this.children = [];
  }}
}}
const doc = {{
  createElement(tag) {{ return new MockNode(tag.toLowerCase()); }},
  createTextNode(text) {{ const n = new MockNode("#text"); n._text = String(text); return n; }},
}};
const rootEl = new MockNode("div");
const graph = {{
  width: 1080, height: 1920, total_duration_ms: 4000,
  layers: [
    {{
      id: "wm", layer_type: "watermark", z_index: 40, opacity: 0.9,
      rect: {{ x: 60, y: 260, width: 180, height: 60 }},
      time_window: {{ start_ms: 0, end_ms: 4000 }},
      props: {{ label: "PersianCraft" }},
    }},
    {{
      id: "hud_card", layer_type: "custom_html", z_index: 50, opacity: 1,
      rect: {{ x: 60, y: 340, width: 320, height: 120 }},
      time_window: {{ start_ms: 0, end_ms: 4000 }},
      props: {{ html: "<div>KPI</div>" }},
    }},
    {{
      id: "system_rtl_captions", layer_type: "rtl_captions", z_index: 90, opacity: 1,
      rect: {{ x: 60, y: 1150, width: 840, height: 180 }},
      time_window: {{ start_ms: 0, end_ms: 4000 }},
      props: {{ max_words_per_chunk: 3 }},
    }},
  ],
}};
const timeline = {{
  words: [
    {{ word: "سلام", display_word: "سلام", start_ms: 0, end_ms: 500 }},
    {{ word: "دنیا", display_word: "دنیا", start_ms: 500, end_ms: 1000 }},
  ],
}};

const f1 = renderCompositionLayers(rootEl, graph, 100, timeline);
const wmNodeF1 = rootEl.children[0];
const hudNodeF1 = rootEl.children[1];
const capNodeF1 = rootEl.children[2];

// Advance to second word: ONLY caption layer is dirty; wm & hud_card stay 100% untouched!
const f2 = renderCompositionLayers(rootEl, graph, 650, timeline);
const wmPreserved = rootEl.children[0] === wmNodeF1;
const hudPreserved = rootEl.children[1] === hudNodeF1;
const capContainerPreserved = rootEl.children[2] === capNodeF1;

console.log(JSON.stringify({{
  f1, f2, rootClears, layerClears, wmPreserved, hudPreserved, capContainerPreserved,
}}));
"""
    )

    assert res["f1"]["cacheHit"] is False
    assert res["f2"]["cacheHit"] is False
    assert res["f2"]["dirtyPatchedLayers"] == 1
    assert res["rootClears"] == 1, "Dirty caption word must NOT wipe rootEl"
    assert res["layerClears"] == 1, "Only the single dirty caption layer should clear"
    assert res["wmPreserved"] is True
    assert res["hudPreserved"] is True
    assert res["capContainerPreserved"] is True


@pytest.mark.asyncio
async def test_c1b_governor_4_tier_degradation_ladder_t0_to_t3(tmp_path: Path) -> None:
    def _snap(**overrides: Any) -> ResourceSnapshot:
        base: dict[str, Any] = {
            "total_ram_mib": 6144.0,
            "free_ram_mib": 3200.0,
            "free_ram_gib": 3.125,
            "total_disk_gib": 50.0,
            "free_disk_gib": 20.0,
            "probed_path": str(tmp_path),
            "captured_at": datetime.now(UTC).isoformat(),
            "load_1m": 0.8,
            "cpu_count": 4,
            "psi_cpu_some_avg10": 5.0,
            "psi_memory_some_avg10": 2.0,
            "psi_io_some_avg10": 3.0,
            "cgroup_swap_current_mib": 0.0,
            "cgroup_oom_kill_count": 0,
        }
        base.update(overrides)
        return ResourceSnapshot(**base)

    d0 = classify_resource_pressure(_snap(), runtime_profile="6gb_studio")
    assert d0.tier is DegradationTier.T0_NOMINAL
    assert d0.eco_stage is False
    assert d0.to_dict()["tier"] == "T0_NOMINAL"

    d1_cpu = classify_resource_pressure(
        _snap(psi_cpu_some_avg10=42.0), runtime_profile="6gb_studio"
    )
    assert d1_cpu.tier is DegradationTier.T1_ELEVATED
    assert d1_cpu.effective_profile == "4gb_safe"

    d1_load = classify_resource_pressure(
        _snap(load_1m=7.0, cpu_count=4), runtime_profile="6gb_studio"
    )
    assert d1_load.tier is DegradationTier.T1_ELEVATED

    d2_ewma = classify_resource_pressure(_snap(), frame_ewma_ms=285.0)
    assert d2_ewma.tier is DegradationTier.T2_PRESSURE
    assert d2_ewma.eco_stage is True
    assert d2_ewma.force_cut_transitions is True
    assert d2_ewma.disable_ambient_particles is True

    d2_swap = classify_resource_pressure(_snap(cgroup_swap_current_mib=640.0))
    assert d2_swap.tier is DegradationTier.T2_PRESSURE

    d3_oom = classify_resource_pressure(_snap(cgroup_oom_kill_count=1))
    assert d3_oom.tier is DegradationTier.T3_CRITICAL
    assert d3_oom.retry_after_seconds == 15

    settings = Settings(
        data_dir=tmp_path / "data",
        runtime_profile="6gb_studio",
        min_free_ram_mib=256,
        min_free_disk_gib=1.0,
    )
    db = Database(settings.resolved_db_path())
    gov = ResourceGovernor(settings, db, snapshot_provider=lambda _p: _snap())
    evaluated = gov.evaluate_degradation(_snap(psi_cpu_some_avg10=38.0))
    assert evaluated.tier is DegradationTier.T1_ELEVATED
    assert gov.profile_limits["degradation_tier"] == "T1_ELEVATED"

    with pytest.raises(InsufficientResourcesError, match="T3_CRITICAL"):
        async with gov.acquire_heavy_lock(
            "render",
            snapshot_provider=lambda _p: _snap(cgroup_oom_kill_count=2),
            enforce_t3_circuit_breaker=True,
        ):
            pass


@pytest.mark.asyncio
async def test_c1b_preview_queue_backpressure_429_expiry_and_processing_stale_cleanup(
    tmp_path: Path,
) -> None:
    queue_dir = tmp_path / "preview_queue"
    dispatcher = FileQueuePreviewDispatcher(
        queue_dir,
        timeout_seconds=5.0,
        poll_interval_seconds=0.02,
        max_queue_depth=2,
        retry_after_seconds=7,
    )
    # Seed 2 pending requests so queue reaches max_queue_depth=2
    req_dir = queue_dir / "requests"
    (req_dir / "pq_existing_01.json").write_text('{"job_id":"pq_existing_01"}', encoding="utf-8")
    (req_dir / "pq_existing_02.json").write_text('{"job_id":"pq_existing_02"}', encoding="utf-8")

    with pytest.raises(PreviewQueueOverloadedError) as exc_info:
        await dispatcher(
            bundle_payload={"project_id": "proj_bp"},
            preview_frames=[0],
        )
    assert exc_info.value.status_code == 429
    assert exc_info.value.code == "preview_queue_overloaded"
    assert exc_info.value.details["retry_after_seconds"] == 7

    # Clear pending requests and test zombie-render prevention on expired request
    for f in req_dir.glob("*.json"):
        f.unlink()
    expired_iso = (datetime.now(UTC) - timedelta(seconds=30)).isoformat()
    (req_dir / "pq_expired_01.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "job_id": "pq_expired_01",
                "attempt_id": "att_exp_01",
                "kind": "frame",
                "project_id": "proj_exp",
                "expires_at_utc": expired_iso,
                "params": {"preview_frames": [0], "frame_format": "jpeg", "jpeg_quality": 85},
            }
        ),
        encoding="utf-8",
    )

    settings = Settings(data_dir=tmp_path / "data", split_render_worker=False)
    container = build_container(settings)
    worker = PreviewQueueWorker(container, queue_dir=queue_dir)
    did_work = await worker.process_once()
    assert did_work is True

    resp_file = queue_dir / "responses" / "pq_expired_01.json"
    assert resp_file.is_file()
    resp = json.loads(resp_file.read_text(encoding="utf-8"))
    assert resp["ok"] is False
    assert resp["error"]["code"] == "preview_request_expired"
    assert resp["error"]["status_code"] == 408

    # Stale processing crash recovery (330s) vs requests retention (3600s)
    now = time.time()
    proc_file = queue_dir / "processing" / "pq_crashed_01.json"
    req_keep = queue_dir / "requests" / "pq_recent_01.json"
    proc_file.write_text("{}", encoding="utf-8")
    req_keep.write_text("{}", encoding="utf-8")
    os.utime(proc_file, (now - 400.0, now - 400.0))
    os.utime(req_keep, (now - 400.0, now - 400.0))

    counts = purge_stale_files(
        queue_dir,
        max_age_seconds=3600.0,
        processing_max_age_seconds=DEFAULT_PROCESSING_STALE_SECONDS,
        now=now,
    )
    assert counts["processing"] == 1
    assert counts["requests"] == 0
    assert not proc_file.exists()
    assert req_keep.exists()


def test_c1b_static_hygiene_zero_forbidden_apis() -> None:
    forbidden = (
        "Math.random",
        "innerHTML",
        "outerHTML",
        "eval(",
        "new Function",
        'imageSmoothingQuality = "high"',
        "imageSmoothingQuality = 'high'",
        "backdrop-filter",
    )
    for path in (
        ENGINE_DIR / "lighting_rig.mjs",
        ENGINE_DIR / "textures.mjs",
        ENGINE_DIR / "scene_environments_ext.mjs",
        ENGINE_DIR / "scene_environments.mjs",
        ENGINE_DIR / "photo_harmony.mjs",
    ):
        src = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in src, f"Forbidden token {token!r} found in {path.name}"
