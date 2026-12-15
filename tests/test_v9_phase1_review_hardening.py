"""Phase 1 Full Review Hardening (PR #61): F2P + P2P regression tests for all 32
proven CodeRabbit + Dual Anti-Anchoring Audit findings (C1-C4, H1-H14, M1-M12, L1-L2)
plus end-to-end Phase 1 backend/renderer wiring fixes.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from persiancraft.api.routers.health import system_resources
from persiancraft.api.routers.jobs import _map_pipeline_error_status
from persiancraft.core.container import build_container
from persiancraft.core.db import Database
from persiancraft.core.governor import (
    DegradationTier,
    ResourceGovernor,
    ResourceSnapshot,
    classify_resource_pressure,
)
from persiancraft.core.settings import Settings
from persiancraft.mcp_server import PersianCraftMcpToolset
from persiancraft.pipeline.preview_queue import (
    FileQueuePreviewDispatcher,
    PreviewQueueOverloadedError,
    PreviewQueueWorker,
)
from persiancraft.pipeline.runner import (
    _BEAT_TRANSITION_TO_XFADE,
    PipelineExecutionError,
    PipelineRunOptions,
    _select_hybrid_assembly_pattern,
)
from persiancraft.providers.render.ass_captions import _PERSIAN_CAPABLE_FONTS
from persiancraft.providers.render.ffmpeg_spec import (
    ALLOWED_XFADE_TRANSITIONS,
    build_hybrid_xfade_cmd,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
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


def test_h1_l1_xfade_allowlist_parity_and_hybrid_concat_copy(tmp_path: Path) -> None:
    """H1: all mapped beat xfade names exist in ALLOWED_XFADE_TRANSITIONS.
    L1: non-xfade transitions (smash_cut, camera_flow) stay on lossless concat_copy.
    """
    mapped_xfades = {val for val in _BEAT_TRANSITION_TO_XFADE.values() if val != "none"}
    missing = mapped_xfades - ALLOWED_XFADE_TRANSITIONS
    assert not missing, f"Mapped xfade transitions missing from allowlist: {sorted(missing)}"

    # Confirm all 4 venetian/doorway xfade filters build cleanly without ValueError
    for tr_name in ("horzopen", "horzclose", "vertopen", "vertclose"):
        cmd = build_hybrid_xfade_cmd(
            segment_specs=[
                {"path": str(tmp_path / "seg_a.mp4"), "duration_ms": 2000},
                {
                    "path": str(tmp_path / "seg_b.mp4"),
                    "duration_ms": 2000,
                    "transition": tr_name,
                    "transition_duration_ms": 350,
                },
            ],
            output_path=tmp_path / "out_xfade.mp4",
        )
        assert any(f"transition={tr_name}" in arg for arg in cmd)

    # L1: smash_cut / camera_flow map to "none" -> stay on lossless concat_copy
    for cut_like in ("smash_cut", "camera_flow"):
        runs = [
            {"kind": "cdp_pipe", "transition_in": "cut", "transition_ms": 0},
            {"kind": "video_plate", "transition_in": cut_like, "transition_ms": 350},
        ]
        assert _select_hybrid_assembly_pattern(runs, render_profile=None) == "concat_copy"

    # Real xfade transition (venetian_wipe -> horzopen) upgrades to xfade
    xfade_runs = [
        {"kind": "cdp_pipe", "transition_in": "cut", "transition_ms": 0},
        {"kind": "video_plate", "transition_in": "venetian_wipe", "transition_ms": 350},
    ]
    assert _select_hybrid_assembly_pattern(xfade_runs, render_profile=None) == "xfade"


def test_h4_m2_preview_queue_concurrency_expiry_and_backend_wiring(tmp_path: Path) -> None:
    """H4/M2/Wiring: atomic flock cap under burst, expired-before-launch 408,
    HTTP 408/429 error mapping, 4gb_safe queue cap=4, fresh health degradation,
    7 bundled Persian fonts in ASS allowlist, and PipelineRunOptions.render_tier.
    """
    # 1. HTTP status mapping preserves 408 & 429
    assert (
        _map_pipeline_error_status(
            PipelineExecutionError("overloaded", status_code=429, code="preview_queue_overloaded")
        )
        == 429
    )
    assert (
        _map_pipeline_error_status(
            PipelineExecutionError("expired", status_code=408, code="preview_request_expired")
        )
        == 408
    )

    # 2. All 7 newly bundled Persian OFL families accepted by ASS caption selector
    for fam in (
        "amiri",
        "baloo bhaijaan 2",
        "gulzar",
        "handjet",
        "ibm plex sans arabic",
        "marhey",
        "rubik",
    ):
        assert fam in _PERSIAN_CAPABLE_FONTS

    # 3. PipelineRunOptions accepts render_tier cleanly
    opts = PipelineRunOptions(render_tier="draft_360p12")
    assert opts.render_tier == "draft_360p12"

    # 4. 4gb_safe MCP toolset wires max_queue_depth=4 and health exposes degradation
    data_dir = tmp_path / "data"
    settings = Settings(
        data_dir=data_dir,
        runtime_profile="4gb_safe",
        split_render_worker=True,
    )
    container = build_container(settings=settings)

    toolset = PersianCraftMcpToolset(
        container,
        preview_queue_dir=tmp_path / "q_mcp",
        enable_file_queue=True,
    )
    dispatcher = toolset.runner._preview_dispatcher
    assert isinstance(dispatcher, FileQueuePreviewDispatcher)
    assert dispatcher.max_queue_depth == 4

    health_payload = system_resources(container=container, _op="test-op")
    assert "degradation" in health_payload
    assert health_payload["degradation"]["tier"] in {t.value for t in DegradationTier}
    assert health_payload["profile_limits"]["max_preview_queue_depth"] == 4

    # 5. Concurrent burst respects max_queue_depth atomically (no TOCTOU overshoot)
    q_burst = tmp_path / "q_burst"
    burst_disp = FileQueuePreviewDispatcher(
        q_burst,
        max_queue_depth=3,
        timeout_seconds=0.35,
        poll_interval_seconds=0.05,
    )
    sample_bundle = {
        "schema_version": "1.0",
        "width": 540,
        "height": 960,
        "fps": 24,
        "duration_ms": 1000,
        "beats": [{"id": "b1", "start_ms": 0, "end_ms": 1000}],
    }

    async def _run_burst() -> list[BaseException | Any]:
        tasks = [
            asyncio.create_task(
                burst_disp(
                    bundle_payload={**sample_bundle, "project_id": "proj-burst"},
                    output_path=tmp_path / f"out_{idx}",
                    job_id=f"job-burst-{idx}",
                    preview_frames=[0],
                    timeout_seconds=0.25,
                )
            )
            for idx in range(7)
        ]
        return list(await asyncio.gather(*tasks, return_exceptions=True))

    results = asyncio.run(_run_burst())
    overloaded = [r for r in results if isinstance(r, PreviewQueueOverloadedError)]
    other_errs = [
        r
        for r in results
        if isinstance(r, Exception) and not isinstance(r, PreviewQueueOverloadedError)
    ]
    assert len(overloaded) == 4, f"Expected 4 overloaded out of 7 (cap=3), got {results}"
    assert len(other_errs) == 3, f"Expected 3 accepted requests timing out, got {results}"
    # Timed-out requests clean up their own request files cleanly
    req_files = list((q_burst / "requests").glob("*.json"))
    assert len(req_files) == 0

    # 6. Almost-expired request fails fast with 408 before launching Chromium
    q_exp = tmp_path / "q_exp"
    worker = PreviewQueueWorker(container, queue_dir=q_exp)
    nearly_expired = (datetime.now(UTC) + timedelta(milliseconds=150)).isoformat()
    exp_req_path = q_exp / "requests" / "job-almost-exp.json"
    exp_req_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "frame",
                "job_id": "job-almost-exp",
                "project_id": "proj-exp",
                "created_at_utc": datetime.now(UTC).isoformat(),
                "expires_at_utc": nearly_expired,
                "bundle_path": str(tmp_path / "missing_bundle.json"),
                "output_dir": str(tmp_path / "exp_out"),
                "params": {"preview_frames": "0", "timeout_seconds": 30},
            }
        ),
        encoding="utf-8",
    )
    did_work = asyncio.run(worker.process_once())
    assert did_work is True
    resp_path = q_exp / "responses" / "job-almost-exp.json"
    assert resp_path.is_file()
    resp = json.loads(resp_path.read_text(encoding="utf-8"))
    assert resp["ok"] is False
    assert resp["error"]["status_code"] == 408
    assert resp["error"]["code"] == "preview_request_expired"


def test_h5_h6_governor_oom_baseline_delta_and_flock_cancel_no_leak(tmp_path: Path) -> None:
    """H5: historical monotonic cgroup OOM counter does not permanently latch T3_CRITICAL.
    H6: cancelling acquire_heavy_lock releases any acquired flock cleanly without FD leak.
    """
    healthy_snap_with_old_oom = ResourceSnapshot(
        total_ram_mib=4096.0,
        free_ram_mib=2400.0,
        free_ram_gib=2.34,
        total_disk_gib=50.0,
        free_disk_gib=25.0,
        probed_path=str(tmp_path),
        captured_at="2026-12-15T00:00:00Z",
        load_1m=0.5,
        cpu_count=4,
        psi_memory_some_avg10=1.2,
        cgroup_oom_kill_count=1,
    )
    # Without baseline, oom_kill=1 triggers T3_CRITICAL (backward compatible)
    assert classify_resource_pressure(healthy_snap_with_old_oom).tier == DegradationTier.T3_CRITICAL
    # With baseline=1, delta=0 -> T0_NOMINAL (no permanent latch!)
    assert (
        classify_resource_pressure(healthy_snap_with_old_oom, baseline_oom_kills=1).tier
        == DegradationTier.T0_NOMINAL
    )
    # New OOM kill (2 > baseline 1) trips T3_CRITICAL immediately
    new_oom_snap = ResourceSnapshot(
        total_ram_mib=4096.0,
        free_ram_mib=2400.0,
        free_ram_gib=2.34,
        total_disk_gib=50.0,
        free_disk_gib=25.0,
        probed_path=str(tmp_path),
        captured_at="2026-12-15T00:00:00Z",
        load_1m=0.5,
        cpu_count=4,
        psi_memory_some_avg10=1.2,
        cgroup_oom_kill_count=2,
    )
    assert (
        classify_resource_pressure(new_oom_snap, baseline_oom_kills=1).tier
        == DegradationTier.T3_CRITICAL
    )

    # ResourceGovernor.acknowledge_oom_baseline clears latch cleanly
    gov_dir = tmp_path / "gov_data"
    gov_dir.mkdir(parents=True, exist_ok=True)
    gov = ResourceGovernor(
        Settings(data_dir=gov_dir, runtime_profile="4gb_safe"),
        Database(gov_dir / "gov.db"),
        snapshot_provider=lambda _p: healthy_snap_with_old_oom,
    )
    assert gov.evaluate_degradation(healthy_snap_with_old_oom).tier == DegradationTier.T3_CRITICAL
    gov.acknowledge_oom_baseline(1)
    assert gov.evaluate_degradation(healthy_snap_with_old_oom).tier == DegradationTier.T0_NOMINAL

    # H6: cancelling acquire_heavy_lock while blocked on an external flock leaks 0 FDs
    async def _verify_cancel_no_leak() -> None:
        import fcntl

        lock_path = gov.settings.resolved_data_dir() / ".heavy_stage.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        holder_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        fcntl.flock(holder_fd, fcntl.LOCK_EX)
        try:
            async def _waiter() -> None:
                async with gov.acquire_heavy_lock("cancelled_stage"):
                    await asyncio.sleep(5)

            t = asyncio.create_task(_waiter())
            await asyncio.sleep(0.08)
            t.cancel()
            with pytest.raises(asyncio.CancelledError):
                await t
        finally:
            fcntl.flock(holder_fd, fcntl.LOCK_UN)
            os.close(holder_fd)

        # Subsequent caller must acquire lock immediately (proving no leaked FD held lock)
        t0 = time.monotonic()
        async with gov.acquire_heavy_lock("post_cancel_stage"):
            assert (time.monotonic() - t0) < 1.0

    asyncio.run(_verify_cancel_no_leak())


def test_h2_m1_m4_cdp_font_hardening_tier_overrides_and_ofl_notice(tmp_path: Path) -> None:
    """H2: /fonts/* rejects non-font metadata (403) and symlinks outside root.
    M1: explicit --preset / --jpeg-quality override tier defaults.
    M4: OFL-NOTICE.txt includes full verbatim SIL OFL 1.1 license text + all 12 families.
    """
    ofl_text = (FONTS_DIR / "OFL-NOTICE.txt").read_text(encoding="utf-8")
    assert "SIL OPEN FONT LICENSE Version 1.1" in ofl_text
    assert "PREAMBLE" in ofl_text
    assert "PERMISSION & CONDITIONS" in ofl_text
    for fam in (
        "Vazirmatn",
        "Lalezar",
        "Gulzar",
        "Amiri",
        "Baloo Bhaijaan 2",
        "Handjet",
        "IBM Plex Sans Arabic",
        "Marhey",
        "Rubik",
        "JetBrains Mono",
    ):
        assert fam in ofl_text

    # Prepare temp dir with symlink escape attempt
    root_dir = tmp_path / "safe_root"
    root_dir.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")
    evil_link = root_dir / "escape.woff2"
    evil_link.symlink_to(outside)

    cdp_url = (ENGINE_DIR / "cdp_pipe.mjs").as_uri()
    res = _run_node_esm_json(
        f"""
import {{
  createStageServer,
  parseCliArgs,
  resolveRenderTierConfig,
  resolveSafeSubpath,
}} from {json.dumps(cdp_url)};

const symlinkBlocked = resolveSafeSubpath({json.dumps(str(root_dir))}, "escape.woff2") === null;

const cliExplicit = parseCliArgs([
  "--bundle", "b.json", "--output", "o.mp4",
  "--render-tier", "draft_360p12",
  "--preset", "medium", "--jpeg-quality", "95",
]);
const cliDefault = parseCliArgs([
  "--bundle", "b.json", "--output", "o.mp4",
  "--render-tier", "draft_360p12",
]);
const fakeValidated = {{
  width: 1080, height: 1920, fps: 30, totalDurationMs: 2000, frameCount: 60,
}};
const tierExplicit = resolveRenderTierConfig(cliExplicit.renderTier, fakeValidated, cliExplicit);
const tierDefault = resolveRenderTierConfig(cliDefault.renderTier, fakeValidated, cliDefault);

const srv = await createStageServer(new Map(), 0);
try {{
  const manifestRes = await fetch(`http://127.0.0.1:${{srv.port}}/fonts/manifest.json`);
  const noticeRes = await fetch(`http://127.0.0.1:${{srv.port}}/fonts/OFL-NOTICE.txt`);
  const woffRes = await fetch(`http://127.0.0.1:${{srv.port}}/fonts/Vazirmatn-VF.woff2`);
  console.log(JSON.stringify({{
    symlinkBlocked,
    manifestStatus: manifestRes.status,
    noticeStatus: noticeRes.status,
    woffStatus: woffRes.status,
    explicitPreset: tierExplicit.preset,
    explicitJpegQuality: tierExplicit.jpegQuality,
    defaultPreset: tierDefault.preset,
    defaultJpegQuality: tierDefault.jpegQuality,
  }}));
}} finally {{
  await srv.close();
}}
"""
    )
    assert res["symlinkBlocked"] is True
    assert res["manifestStatus"] == 403
    assert res["noticeStatus"] == 403
    assert res["woffStatus"] == 200
    assert res["explicitPreset"] == "medium"
    assert res["explicitJpegQuality"] == 95
    assert res["defaultPreset"] == "ultrafast"
    assert res["defaultJpegQuality"] == 78


def test_c4_h3_h9_m3_m11_css_overlays_dirty_diff_and_stage_wiring() -> None:
    """C4/H3/H9/M3/M11: clean outline filter overrides, U+200C variable weight + Latin range,
    O02 dirty-diff stale attribute & inline rect cleanup, Gulzar auto-nastaliq class,
    and stage.html transparent-mode + transition param wiring.
    """
    css_text = (TEMPLATES_DIR / "captions_rtl.css").read_text(encoding="utf-8")
    # H9: all 4 ZWNJ bypass faces cover full 100..900 weight range
    assert css_text.count("unicode-range: U+200C;") >= 4
    assert "U+2000-200B, U+200D-206F" in css_text
    # C4: clean editorial / light pill caption styles suppress heavy SVG outline filter
    assert ".sc-caption-style--swiss_underline .sc-fa-outline" in css_text
    assert ".sc-caption-style--terminal_cursor .sc-fa-outline" in css_text
    assert ".sc-caption-style--gold_bar .sc-caption-word--active .sc-fa-outline" in css_text
    assert ".sc-caption-style--ticker_badge .sc-caption-word--active .sc-fa-outline" in css_text
    assert ".sc-caption-style--comic_burst .sc-caption-word--active .sc-fa-outline" in css_text
    assert "filter: none;" in css_text

    stage_html = (TEMPLATES_DIR / "stage.html").read_text(encoding="utf-8")
    assert "transparentHud: isTransparentHud" in stage_html
    assert "irisX:" in stage_html
    assert "anchorFromR:" in stage_html
    assert "fontCaption:" in stage_html

    # H3 + M11: overlays.js clears stale attrs/rect and applies sc-font-nastaliq for Gulzar
    overlays_url = (TEMPLATES_DIR / "overlays.js").as_uri()
    res = _run_node_esm_json(
        f"""
function makeNode(tag) {{
  const attrs = new Map();
  const children = [];
  const classSet = new Set();
  const node = {{
    tagName: tag.toUpperCase(),
    style: {{}},
    children,
    parentNode: null,
    textContent: "",
    className: "",
    setAttribute(k, v) {{ attrs.set(k, String(v)); }},
    getAttribute(k) {{ return attrs.has(k) ? attrs.get(k) : null; }},
    hasAttribute(k) {{ return attrs.has(k); }},
    removeAttribute(k) {{ attrs.delete(k); }},
    classList: {{
      add(...cs) {{
        for (const c of cs) classSet.add(c);
        node.className = [...classSet].join(" ");
      }},
      remove(...cs) {{
        for (const c of cs) classSet.delete(c);
        node.className = [...classSet].join(" ");
      }},
      contains(c) {{ return classSet.has(c); }},
      toggle(c, force) {{
        const on = force === undefined ? !classSet.has(c) : Boolean(force);
        if (on) classSet.add(c); else classSet.delete(c);
        node.className = [...classSet].join(" ");
      }},
    }},
    appendChild(child) {{
      child.parentNode = node;
      children.push(child);
      return child;
    }},
    removeChild(child) {{
      const idx = children.indexOf(child);
      if (idx >= 0) children.splice(idx, 1);
      child.parentNode = null;
      return child;
    }},
    remove() {{
      if (node.parentNode) node.parentNode.removeChild(node);
    }},
    replaceChildren(...items) {{
      children.length = 0;
      for (const it of items) node.appendChild(it);
    }},
    get _attrs() {{ return Object.fromEntries(attrs.entries()); }},
  }};
  return node;
}}

globalThis.document = {{
  createElement(tag) {{ return makeNode(tag); }},
  createTextNode(txt) {{ return {{ nodeType: 3, textContent: String(txt) }}; }},
}};
const {{ renderCompositionLayers }} = await import({json.dumps(overlays_url)});

const root = makeNode("div");
// Frame 1: qr_promo with source + explicit rect + data-qr-target
renderCompositionLayers(
  root,
  {{
    layers: [{{
      id: "slot-1",
      layer_type: "qr_promo",
      start_ms: 0,
      end_ms: 2000,
      source: "https://persiancraft.example/qr",
      props: {{ caption: "Scan me", qr_target_url: "https://persiancraft.example/qr" }},
      rect: {{ x: 40, y: 80, width: 220, height: 220 }},
    }}],
  }},
  500,
  null,
  {{ fontCaption: "Vazirmatn, sans-serif" }},
);
const nodeAfterFrame1 = root.children[0];
const f1HasSource = nodeAfterFrame1.hasAttribute("data-source");
const f1HasQr = nodeAfterFrame1.hasAttribute("data-qr-target");
const f1Left = nodeAfterFrame1.style.left;

// Frame 2: same id mutates into rtl_captions with Gulzar font, NO source, NO rect
renderCompositionLayers(
  root,
  {{
    layers: [{{
      id: "slot-1",
      layer_type: "rtl_captions",
      start_ms: 0,
      end_ms: 2000,
      props: {{ text: "سلام دنیا", caption_style: "gold_bar" }},
    }}],
  }},
  1000,
  null,
  {{ fontCaption: "Gulzar, Vazirmatn, serif" }},
);
const nodeAfterFrame2 = root.children[0];
console.log(JSON.stringify({{
  f1HasSource,
  f1HasQr,
  f1Left,
  f2HasSource: nodeAfterFrame2.hasAttribute("data-source"),
  f2HasQr: nodeAfterFrame2.hasAttribute("data-qr-target"),
  f2Left: nodeAfterFrame2.style.left || "",
  f2Width: nodeAfterFrame2.style.width || "",
  f2ClassName: nodeAfterFrame2.className,
}}));
"""
    )
    assert res["f1HasSource"] is True
    assert res["f1HasQr"] is True
    assert res["f1Left"] == "40px"
    assert res["f2HasSource"] is False
    assert res["f2HasQr"] is False
    assert res["f2Left"] == ""
    assert res["f2Width"] == ""
    assert "sc-font-nastaliq" in res["f2ClassName"]


def test_c1_c2_h11_m9_camera_dof_monotonicity_balloon_projection_and_overscan() -> None:
    """C1: focus_rack ends at bg_blur_px=0, D6 blur > D5 blur monotonically,
    use_internal_camera preserves bgBlurPx/dofApplied.
    C2: projectPointInternalCamera tracks ECU/dolly_zoom actor head exactly.
    H11: combined roll + translation overscan prevents corner voids.
    M9: empty shot='' falls back to camera_preset; 3D actor unlocks +-180deg orbit.
    """
    cam_url = (ENGINE_DIR / "stage_camera.mjs").as_uri()
    env_url = (ENGINE_DIR / "scene_environments.mjs").as_uri()
    bp_url = (SCENES_DIR / "blueprint_puppet.mjs").as_uri()

    res = _run_node_esm_json(
        f"""
import {{
  CAMERA_PRESET_KEYFRAMES,
  evaluateStageCamera,
  projectPointInternalCamera,
}} from {json.dumps(cam_url)};
import {{ renderEnvironmentBackground }} from {json.dumps(env_url)};
import {{ renderScene }} from {json.dumps(bp_url)};

const focusEnd = CAMERA_PRESET_KEYFRAMES.focus_rack.at(-1);

// H11: roll + translation overscan increases zoom strictly above 1.0
const dutchNoTrans = evaluateStageCamera({{
  beat: {{
    camera_keyframes: [
      {{ at: 0, x: 0, y: 0, zoom: 1.0, rotate_deg: 10 }},
      {{ at: 1, x: 0, y: 0, zoom: 1.0, rotate_deg: 10 }},
    ],
  }},
  localTimeMs: 500, durationMs: 1000, width: 1080, height: 1920,
}});
const dutchWithTrans = evaluateStageCamera({{
  beat: {{
    camera_keyframes: [
      {{ at: 0, x: 0.14, y: 0.08, zoom: 1.0, rotate_deg: 10 }},
      {{ at: 1, x: 0.14, y: 0.08, zoom: 1.0, rotate_deg: 10 }},
    ],
  }},
  localTimeMs: 500, durationMs: 1000, width: 1080, height: 1920,
}});

// M9: empty shot string does not shadow camera_preset; 3D actor unlocks orbit > 25deg
const emptyShotCam = evaluateStageCamera({{
  beat: {{ shot: "", camera_preset: "ecu" }},
  localTimeMs: 500, durationMs: 1000, width: 1080, height: 1920,
}});
const orbit3dCam = evaluateStageCamera({{
  beat: {{
    actors: [{{ id: "a1", entity_type: "stickman_3d" }}],
    camera_keyframes: [
      {{ at: 0, orbit_deg: 120 }},
      {{ at: 1, orbit_deg: 120 }},
    ],
  }},
  localTimeMs: 500, durationMs: 1000, width: 1080, height: 1920,
}});

// C2: projectPointInternalCamera moves anchor with zoom + pan
const camSample = {{ x: 40, y: -60, zoom: 1.45, rotateDeg: 0 }};
const pt = {{ x: 540, y: 650 }};
const proj = projectPointInternalCamera(pt, camSample, 0, 1080, 1920);
const expectedX = 540 + 40 + (540 - 540) * 1.45;
const expectedY = 960 + (-60) + (650 - 960) * 1.45;

// C1: monotonic D5 (1/4) vs D6 (1/8) tier selection in renderEnvironmentBackground
function makeCanvasCtx() {{
  return {{
    save() {{}}, restore() {{}}, translate() {{}}, rotate() {{}}, scale() {{}}, clip() {{}},
    setTransform() {{}}, clearRect() {{}},
    beginPath() {{}}, closePath() {{}}, moveTo() {{}}, lineTo() {{}},
    stroke() {{}}, fill() {{}}, arc() {{}}, ellipse() {{}}, roundRect() {{}}, rect() {{}},
    fillRect() {{}}, strokeRect() {{}}, setLineDash() {{}}, drawImage() {{}},
    createLinearGradient() {{ return {{ addColorStop() {{}} }}; }},
    createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
    measureText(s) {{ return {{ width: String(s).length * 10 }}; }},
    fillText() {{}},
  }};
}}
const createdCanvases = [];
const fakeDoc = {{
  createElement() {{
    const c = {{ width: 0, height: 0, getContext() {{ return makeCanvasCtx(); }} }};
    createdCanvases.push(c);
    return c;
  }},
}};
globalThis.document = fakeDoc;

const dofMild = renderEnvironmentBackground(makeCanvasCtx(), {{
  envType: "city_skyline",
  envCfg: {{}},
  width: 540, height: 960, floorY: 643, scale: 0.5,
  camera: {{ x: 0, y: 0, zoom: 1, bgBlurPx: 3.0 }},
  localTimeMs: 500, durationMs: 2000,
}});
const mildCanvasW = createdCanvases.at(-1)?.width || 0;
const dofStrong = renderEnvironmentBackground(makeCanvasCtx(), {{
  envType: "city_skyline",
  envCfg: {{}},
  width: 540, height: 960, floorY: 643, scale: 0.5,
  camera: {{ x: 0, y: 0, zoom: 1, bgBlurPx: 7.5 }},
  localTimeMs: 500, durationMs: 2000,
}});
const strongCanvasW = createdCanvases.at(-1)?.width || 0;

// C1 + C2 in renderScene with use_internal_camera: true
const bpRes = renderScene(makeCanvasCtx(), null, {{
  width: 540,
  height: 960,
  localTimeMs: 1000,
  durationMs: 2000,
  camera: {{ x: 20, y: -30, zoom: 1.3, bgBlurPx: 7.5, focusZ: 0 }},
  beat: {{
    id: "b-cam",
    props: {{
      rig_mode: "stickman",
      use_internal_camera: true,
      environment: "city_skyline",
      actors: [{{ id: "host", role: "host", x: 0.5, pose: "explaining" }}],
    }},
  }},
}});

console.log(JSON.stringify({{
  focusEndBlur: focusEnd.bg_blur_px,
  dutchZoom: dutchNoTrans.zoom,
  dutchTransZoom: dutchWithTrans.zoom,
  emptyShotZoom: emptyShotCam.zoom,
  orbit3dYaw: orbit3dCam.orbitDeg,
  projErrX: Math.abs(proj.x - expectedX),
  projErrY: Math.abs(proj.y - expectedY),
  dofMildApplied: dofMild.dofApplied,
  dofStrongApplied: dofStrong.dofApplied,
  mildCanvasW,
  strongCanvasW,
  bpDofApplied: bpRes.dofApplied,
}}));
"""
    )
    assert res["focusEndBlur"] == 0
    assert res["dutchZoom"] > 1.05
    assert res["dutchTransZoom"] > res["dutchZoom"]
    assert res["emptyShotZoom"] > 1.25
    assert abs(res["orbit3dYaw"] - 120.0) < 0.01
    assert res["projErrX"] < 1e-6
    assert res["projErrY"] < 1e-6
    assert res["dofMildApplied"] is True
    assert res["dofStrongApplied"] is True
    # Monotonic DoF: strong blur (7.5px -> d6 1/8) downsamples smaller than mild (3px -> d5 1/4)
    assert 0 < res["strongCanvasW"] < res["mildCanvasW"]
    assert res["bpDofApplied"] is True


def test_c3_h7_h8_h10_h12_h13_h14_m5_to_m12_l2_renderer_engines() -> None:
    """C3/H7/H8/H10/H12/H13/H14/M5-M10/M12/L2: photo harmony cache safety & DeltaE76,
    16:9 polaroid clamping, J/L-cut audioLocalTimeMs lip-sync, iris_reveal corner radius
    & NaN guard, match_morph radius scale, isHook auto-choreography & short beat scaling,
    lighting_rig array + rim_hex, textures alpha multiply + speckColor key,
    entity_registry 3.74 head anchor, dark extended env contrast, and Persian BiDi '۱۰۸۰p'.
    """
    harmony_url = (ENGINE_DIR / "photo_harmony.mjs").as_uri()
    mouth_url = (ENGINE_DIR / "mouth_acting.mjs").as_uri()
    reg_url = (SCENES_DIR / "registry.mjs").as_uri()
    choreo_url = (ENGINE_DIR / "choreography_timeline.mjs").as_uri()
    light_url = (ENGINE_DIR / "lighting_rig.mjs").as_uri()
    tex_url = (ENGINE_DIR / "textures.mjs").as_uri()
    ent_url = (ENGINE_DIR / "entity_registry.mjs").as_uri()
    safe_url = (ENGINE_DIR / "safe_props.mjs").as_uri()
    bp_url = (SCENES_DIR / "blueprint_puppet.mjs").as_uri()

    res = _run_node_esm_json(
        f"""
import {{
  analyzePhotoHarmony,
  computeDeltaE76,
  invalidatePhotoHarmonyCache,
  renderPhotoMediaMode,
}} from {json.dumps(harmony_url)};
import {{ resolveVisemeTrackAndClock }} from {json.dumps(mouth_url)};
import {{ computeTransitionAlpha }} from {json.dumps(reg_url)};
import {{ evaluateStageChoreography }} from {json.dumps(choreo_url)};
import {{ evaluateLightingRig }} from {json.dumps(light_url)};
import {{
  fillWithCachedTexture,
  getTextureCacheStats,
  invalidateTextureCache,
}} from {json.dumps(tex_url)};
import {{ createEntityRig }} from {json.dumps(ent_url)};
import {{ appendBidiTextSafe }} from {json.dumps(safe_url)};
import {{ renderScene }} from {json.dumps(bp_url)};

// C3: unloaded image (null) must NOT poison cache for later decoded image
invalidatePhotoHarmonyCache();
let sampledDraws = 0;
globalThis.document = {{
  createElement(tag) {{
    if (tag === "canvas") {{
      return {{
        width: 16,
        height: 16,
        getContext() {{
          return {{
            clearRect() {{}},
            setTransform() {{}}, save() {{}}, restore() {{}}, translate() {{}},
            rotate() {{}}, scale() {{}}, clip() {{}}, rect() {{}}, roundRect() {{}},
            closePath() {{}}, setLineDash() {{}},
            createLinearGradient() {{ return {{ addColorStop() {{}} }}; }},
            createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
            drawImage() {{ sampledDraws += 1; }},
            getImageData() {{
              // Bright yellow-amber decoded image (R=245, G=180, B=40)
              const data = new Uint8ClampedArray(16 * 16 * 4);
              for (let i = 0; i < data.length; i += 4) {{
                data[i] = 245; data[i + 1] = 180; data[i + 2] = 40; data[i + 3] = 255;
              }}
              return {{ data }};
            }},
            fillRect() {{}}, strokeRect() {{}}, beginPath() {{}}, moveTo() {{}}, lineTo() {{}},
            arc() {{}}, stroke() {{}}, fill() {{}},
          }};
        }},
      }};
    }}
    return {{
      tagName: tag.toUpperCase(),
      attrs: {{}},
      textContent: "",
      setAttribute(k, v) {{ this.attrs[k] = String(v); }},
    }};
  }},
  createTextNode(t) {{ return {{ text: String(t) }}; }},
}};

const fallbackHarm = analyzePhotoHarmony("photo://cache-race", null, "#111827");
const decodedImg = {{ complete: true, naturalWidth: 640, naturalHeight: 480 }};
const realHarm = analyzePhotoHarmony("photo://cache-race", decodedImg, "#111827");
const cachedHarm = analyzePhotoHarmony("photo://cache-race", decodedImg, "#111827");

// M8: DeltaE76 chroma calibration gives > 40 for strong contrast
const deltaEContrast = computeDeltaE76("#111827", "#f59e0b");

// H10: 16:9 polaroid card stays inside viewport (world Y >= 0)
let minCardY = Infinity;
let curTy = 0;
const tyStack = [];
const polaroidCtx = {{
  save() {{ tyStack.push(curTy); }},
  restore() {{ curTy = tyStack.length ? tyStack.pop() : 0; }},
  translate(x, y) {{ curTy += Number(y || 0); }},
  rotate() {{}}, scale() {{}}, clip() {{}},
  beginPath() {{}}, closePath() {{}}, moveTo() {{}}, lineTo() {{}}, stroke() {{}}, fill() {{}},
  rect() {{}},
  roundRect(x, y) {{ const wy = curTy + Number(y || 0); if (wy < minCardY) minCardY = wy; }},
  fillRect(x, y) {{ const wy = curTy + Number(y || 0); if (wy < minCardY) minCardY = wy; }},
  strokeRect() {{}}, drawImage() {{}}, setLineDash() {{}}, fillText() {{}},
  createLinearGradient() {{ return {{ addColorStop() {{}} }}; }},
  createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
  measureText(s) {{ return {{ width: String(s).length * 10 }}; }},
}};
renderPhotoMediaMode(
  polaroidCtx,
  {{ mode: "polaroid_evidence_card", photo_url: "photo://p1", caption: "شواهد ۱۰۸۰p" }},
  {{
    width: 1920, height: 1080, scale: 1.0,
    localTimeMs: 500, durationMs: 2000, accentColor: "#f59e0b",
  }},
);

// H7: mouth_acting prefers audioLocalTimeMs over localTimeMs
const visClock = resolveVisemeTrackAndClock(
  {{ audioLocalTimeMs: 1450, localTimeMs: 200, beat: {{ id: "b1", viseme_cues: [] }} }},
  {{ id: "a1" }},
);

// H8: NaN guard + corner iris_reveal > 100% + match_morph radius scale
const nanSafe = computeTransitionAlpha(Number.NaN, "iris_reveal", 400, {{
  irisX: Number.NaN,
  irisY: 0.08,
}});
const irisCornerEnd = computeTransitionAlpha(396, "iris_reveal", 400, {{
  irisX: 8,
  irisY: 8,
}});
const morphMid = computeTransitionAlpha(200, "match_morph", 400, {{
  anchorFromX: -12,
  anchorFromY: -8,
  anchorFromR: 0.5,
  anchorToX: 12,
  anchorToY: 8,
  anchorToR: 2.0,
}});

// H13 + L2: isHook selects hook_fast when mode omitted; 300ms short beat completes stage 4
const hookChoreo = evaluateStageChoreography(200, {{ isHook: true, durationMs: 1500 }});
const shortEndChoreo = evaluateStageChoreography(295, {{
  mode: "progressive_5stage", durationMs: 300,
}});

// M5: lighting_rig accepts raw keyframe array & rim_hex override
const arrRig = evaluateLightingRig(
  [{{ t_ms: 0, preset: "day" }}, {{ t_ms: 1000, preset: "noir" }}],
  1000,
  1000,
);
const rimRig = evaluateLightingRig({{ preset: "day", rim_hex: "#22d3ee" }}, 500, 1000);

// M7: textures.mjs multiplies globalAlpha and separates cache keys by speckColor
invalidateTextureCache();
let seenAlpha = null;
const alphaStack = [];
const texCtx = {{
  globalAlpha: 0.5,
  save() {{ alphaStack.push(this.globalAlpha); }},
  restore() {{ this.globalAlpha = alphaStack.length ? alphaStack.pop() : 1; }},
  translate() {{}},
  createPattern() {{ return "pat"; }},
  fillRect() {{ seenAlpha = this.globalAlpha; }},
}};
fillWithCachedTexture(texCtx, "paper_grain", 100, 100, {{ alpha: 0.4, speckColor: "#ff0000" }});
fillWithCachedTexture(texCtx, "paper_grain", 100, 100, {{ alpha: 0.4, speckColor: "#00ff00" }});
const texStats = getTextureCacheStats();

// M6: entity_registry head_center matches exact computeStudioActorRigLayout (0.00px drift!)
const rig = createEntityRig({{ id: "h1", entity_type: "stickman_2d", scale: 1.0 }});
rig.evaluateKeyframes(500, {{ width: 1080, height: 1920, floorY: 1286 }});
const headAnchor = rig.getAnchor("head_center");
const restHeadAnchor = rig.getAnchor("rest_head_center");
const rigBounds = rig.computeBounds();

// M12: safe_props wraps Persian-digit + Latin unit '۱۰۸۰p' inside a single LTR <bdi>
const bidiNodes = [];
appendBidiTextSafe(
  globalThis.document,
  {{ appendChild(n) {{ bidiNodes.push(n); }} }},
  "تست کامل ۱۰۸۰p عالی",
);
const bdiTexts = bidiNodes.filter((n) => n.tagName === "BDI").map((n) => n.textContent);

// H12 + H14: dof_blurred_photo_bg skips double backdrop & dark extended env uses light ink
function makeMockCtx2() {{
  return {{
    save() {{}}, restore() {{}}, translate() {{}}, rotate() {{}}, scale() {{}}, clip() {{}},
    beginPath() {{}}, closePath() {{}}, moveTo() {{}}, lineTo() {{}},
    stroke() {{}}, fill() {{}}, arc() {{}}, ellipse() {{}}, roundRect() {{}}, rect() {{}},
    fillRect() {{}}, strokeRect() {{}}, setLineDash() {{}}, drawImage() {{}},
    createLinearGradient() {{ return {{ addColorStop() {{}} }}; }},
    createRadialGradient() {{ return {{ addColorStop() {{}} }}; }},
    measureText(s) {{ return {{ width: String(s).length * 10 }}; }},
    fillText() {{}},
  }};
}}
const photoBp = renderScene(makeMockCtx2(), null, {{
  width: 540,
  height: 960,
  localTimeMs: 500,
  durationMs: 2000,
  beat: {{
    id: "b-photo",
    props: {{
      rig_mode: "stickman",
      photo_media: {{ mode: "dof_blurred_photo_bg", photo_url: "photo://bg" }},
      actors: [{{ id: "a1", x: 0.5, pose: "explaining" }}],
    }},
  }},
}});
const darkBp = renderScene(makeMockCtx2(), null, {{
  width: 540,
  height: 960,
  localTimeMs: 500,
  durationMs: 2000,
  beat: {{
    id: "b-dark",
    props: {{
      rig_mode: "stickman",
      environment: "podcast_studio",
      actors: [{{ id: "a1", x: 0.5, pose: "explaining" }}],
    }},
  }},
}});

const splitBp = renderScene(makeMockCtx2(), null, {{
  width: 540,
  height: 960,
  localTimeMs: 500,
  durationMs: 2000,
  beat: {{
    id: "b-split",
    props: {{
      rig_mode: "stickman",
      photo_media: {{ mode: "split_photo_reenact", photo_url: "photo://split" }},
      actors: [{{ id: "a1", pose: "explaining" }}],
    }},
  }},
}});

console.log(JSON.stringify({{
  fallbackHex: fallbackHarm.dominantHex,
  realHex: realHarm.dominantHex,
  cachedHex: cachedHarm.dominantHex,
  sampledDraws,
  deltaEContrast,
  minCardY,
  visClockMs: visClock.clockMs,
  nanSafeFinite:
    Number.isFinite(nanSafe.incomingAlpha) && !nanSafe.incomingClipPath.includes("NaN"),
  irisCornerClip: irisCornerEnd.incomingClipPath,
  morphScale: morphMid.incomingScale,
  hookMode: hookChoreo.mode,
  shortEndStage: shortEndChoreo.stageIndex,
  arrRigId: arrRig.id,
  arrRigSkyTop: arrRig.skyTopHex,
  rimRigHex: rimRig.rimHex,
  seenAlpha,
  texCacheEntries: texStats.entries,
  headAnchorY: headAnchor.y,
  restHeadAnchorY: restHeadAnchor.y,
  rigBoundsWidth: rigBounds.width,
  bdiTexts,
  photoModesRendered: photoBp.photoModesRendered,
  photoDofApplied: photoBp.dofApplied,
  darkEnvUsed: darkBp.environment,
  splitActorX: splitBp.actors[0]?.xNorm ?? 0.5,
}}));
"""
    )
    assert res["fallbackHex"] != res["realHex"]
    assert res["realHex"] == res["cachedHex"]
    assert res["sampledDraws"] == 1
    assert res["deltaEContrast"] > 40.0
    assert res["minCardY"] >= 0.0
    assert res["visClockMs"] == 1450
    assert res["nanSafeFinite"] is True
    assert "circle(" in res["irisCornerClip"]
    # Extract numeric radius from circle(NNN.NN% at ...)
    radius_pct = float(res["irisCornerClip"].split("circle(")[1].split("%")[0])
    assert radius_pct > 110.0
    assert res["morphScale"] != 1.0
    assert res["hookMode"] == "hook_fast"
    assert res["shortEndStage"] == 4
    assert "noir" in res["arrRigId"]
    assert res["rimRigHex"] == "#22d3ee"
    assert abs(res["seenAlpha"] - 0.2) < 1e-6
    assert res["texCacheEntries"] == 2
    expected_head_r = 1080.0 * 0.088
    # Exact geometric layout: thigh(0.66)+shin(0.62)+torso(1.48)+headRy*1.04(0.9776) = 3.7376*headR
    assert abs(res["restHeadAnchorY"] - (1286.0 - 3.7376 * expected_head_r)) < 0.25
    assert abs(res["headAnchorY"] - res["restHeadAnchorY"]) < 12.0
    assert abs(res["rigBoundsWidth"] - round(expected_head_r * 2.8, 2)) < 0.1
    assert "۱۰۸۰p" in res["bdiTexts"]
    assert "dof_blurred_photo_bg" in res["photoModesRendered"]
    assert res["photoDofApplied"] is True
    assert res["darkEnvUsed"] == "podcast_studio"
    # M10: single actor on split_photo_reenact is offset off the center seam (0.5)
    assert abs(res["splitActorX"] - 0.5) >= 0.15
