"""PersianCraft v2.0 Wave 4 Track A tests: 3 Niche Pure-ESM Scene Plugins
(`code_walkthrough.mjs`, `comic_drama.mjs`, `product_showcase.mjs`), 10-scene Registry &
Genre Capsules sync, deterministic Node ESM DOM/Canvas verification, and live headless Chrome CDP.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import zlib
from pathlib import Path
from typing import Any

import pytest

from persiancraft.core.capsules import (
    REGISTERED_SCENE_TYPES,
    load_genre_capsule,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "config"
RENDERER_DIR = REPO_ROOT / "renderer"
ENGINE_DIR = RENDERER_DIR / "engine"
SCENES_DIR = RENDERER_DIR / "scenes"
CDP_PIPE_MJS = ENGINE_DIR / "cdp_pipe.mjs"
NODE_BIN = shutil.which("node") or "/usr/bin/node"
OXLINT_BIN = shutil.which("oxlint")

WAVE4_SCENE_IDS = ("code_walkthrough", "comic_drama", "product_showcase")
WAVE4_SCENE_FILES = [SCENES_DIR / f"{sid}.mjs" for sid in WAVE4_SCENE_IDS]

EXPECTED_10_SCENES = frozenset(
    {
        "blueprint_puppet",
        "kinetic_typo",
        "photo_kenburns",
        "split_compare",
        "data_kpi_chart",
        "whiteboard_stroke",
        "depth_cutout",
        "code_walkthrough",
        "comic_drama",
        "product_showcase",
    }
)


def _run_node(
    args: list[str],
    *,
    timeout: int = 30,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        [NODE_BIN, *args],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        shell=False,
        timeout=timeout,
        env=env,
    )


def _run_node_esm_json(script: str, *, timeout: int = 30) -> Any:
    proc = _run_node(["--input-type=module", "-e", script], timeout=timeout)
    assert proc.returncode == 0, f"Node ESM failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"
    return json.loads(proc.stdout)


def _discover_live_chrome() -> str | None:
    res = _run_node_esm_json(
        f"""
import fs from "node:fs";
import {{ resolveChromeExecutable }} from {json.dumps(CDP_PIPE_MJS.as_uri())};
const bin = resolveChromeExecutable();
console.log(JSON.stringify({{ bin, exists: fs.existsSync(bin) }}));
"""
    )
    if res["exists"]:
        return str(res["bin"])
    return shutil.which(str(res["bin"]))


def _make_png_bytes(width: int, height: int, *, rgba: tuple[int, int, int, int]) -> bytes:
    """Build a valid minimal RGBA PNG image using stdlib zlib (zero external deps)."""
    r, g, b, a = rgba
    row = b"\x00" + bytes([r, g, b, a]) * width
    raw = row * height

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, level=6))
        + _chunk(b"IEND", b"")
    )


# ---------------------------------------------------------------------------
# 1. Static Hygiene, Syntax, Oxlint & 10-Scene Registry / Capsules Sync
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scene_path", [*WAVE4_SCENE_FILES, SCENES_DIR / "registry.mjs"])
def test_wave4_scenes_syntax_and_static_hygiene(scene_path: Path) -> None:
    assert scene_path.is_file(), f"Missing scene file: {scene_path}"
    proc = _run_node(["--check", str(scene_path)])
    assert proc.returncode == 0, f"node --check failed on {scene_path.name}: {proc.stderr}"

    src = scene_path.read_text(encoding="utf-8")
    for forbidden in (
        "innerHTML",
        "Math.random",
        "requestAnimationFrame",
        "setTimeout",
        "letterSpacing",
        "letter-spacing",
    ):
        assert forbidden not in src, f"Forbidden pattern {forbidden!r} found in {scene_path.name}"


def test_wave4_oxlint_and_zero_npm_deps() -> None:
    pkg = json.loads((RENDERER_DIR / "package.json").read_text(encoding="utf-8"))
    assert pkg.get("dependencies", {}) == {}
    assert pkg.get("devDependencies", {}) == {}

    if OXLINT_BIN is None:
        pytest.skip("oxlint binary not installed")
    proc = subprocess.run(  # noqa: S603
        [OXLINT_BIN, "renderer/scenes/"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"oxlint failed:\n{proc.stdout}\n{proc.stderr}"


def test_ten_scenes_registered_identically_in_registry_and_capsules() -> None:
    assert REGISTERED_SCENE_TYPES == EXPECTED_10_SCENES
    assert len(REGISTERED_SCENE_TYPES) == 10

    registry_url = (SCENES_DIR / "registry.mjs").as_uri()
    res = _run_node_esm_json(
        f"""
import {{ SCENE_TYPES, SCENE_REGISTRY }} from {json.dumps(registry_url)};
console.log(JSON.stringify({{
  sceneTypes: SCENE_TYPES,
  registryKeys: Object.keys(SCENE_REGISTRY),
}}));
"""
    )
    assert len(res["sceneTypes"]) == 10
    assert frozenset(res["sceneTypes"]) == REGISTERED_SCENE_TYPES
    assert frozenset(res["registryKeys"]) == REGISTERED_SCENE_TYPES

    comic_capsule = load_genre_capsule("comic_story", CONFIG_DIR)
    assert comic_capsule.default_scene_type == "comic_drama"
    assert comic_capsule.recommended_scene_types == [
        "comic_drama",
        "kinetic_typo",
        "photo_kenburns",
        "whiteboard_stroke",
    ]

    product_capsule = load_genre_capsule("product_showcase", CONFIG_DIR)
    assert product_capsule.default_scene_type == "product_showcase"
    assert product_capsule.recommended_scene_types == [
        "product_showcase",
        "split_compare",
        "photo_kenburns",
        "data_kpi_chart",
        "kinetic_typo",
    ]


# ---------------------------------------------------------------------------
# 2. Deterministic Node ESM DOM/Canvas Verification Across 9:16, 16:9, 1:1, 4:5
# ---------------------------------------------------------------------------


def test_code_walkthrough_ltr_editor_rtl_callout_and_spotlight_determinism() -> None:
    registry_url = (SCENES_DIR / "registry.mjs").as_uri()
    scene_url = (SCENES_DIR / "code_walkthrough.mjs").as_uri()
    script = f"""
import {{ getSceneRenderer, normalizeTheme }} from {json.dumps(registry_url)};
import {{ SCENE_ID, renderScene, tokenizeCodeLine }} from {json.dumps(scene_url)};

function makeMockCtx() {{
  const calls = [];
  const noopGrad = {{ addColorStop() {{}} }};
  return {{
    calls,
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    globalAlpha: 1,
    createLinearGradient() {{ return noopGrad; }},
    createRadialGradient() {{ return noopGrad; }},
    fillRect(...a) {{ calls.push(["fillRect", ...a]); }},
    strokeRect(...a) {{ calls.push(["strokeRect", ...a]); }},
    beginPath() {{}},
    moveTo() {{}},
    lineTo() {{}},
    stroke() {{ calls.push(["stroke"]); }},
    save() {{}},
    restore() {{}},
  }};
}}

function makeMockDoc() {{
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
    set textContent(v) {{ this._text = String(v); this.children = []; }}
    get textContent() {{
      return this.children.length === 0
        ? this._text
        : this.children.map((c) => c.textContent).join("");
    }}
    setAttribute(k, v) {{ this.attributes[k] = String(v); }}
    getAttribute(k) {{ return this.attributes[k] ?? null; }}
    appendChild(child) {{ this.children.push(child); return child; }}
    removeChild(child) {{
      const i = this.children.indexOf(child);
      if (i >= 0) this.children.splice(i, 1);
      return child;
    }}
    replaceChildren() {{ this.children = []; }}
  }}
  const doc = {{ createElement(tag) {{ return new MockNode(tag.toLowerCase()); }} }};
  return doc;
}}

function inspectTree(root) {{
  let editor = null;
  let callout = null;
  let calloutSpans = 0;
  const lines = [];
  const tokenTypes = new Set();
  const walk = (n, insideCallout = false) => {{
    const isCallout = n.getAttribute("data-role") === "callout";
    const nowCallout = insideCallout || isCallout;
    if (isCallout) {{
      callout = {{ dir: n.getAttribute("dir"), lang: n.getAttribute("lang"), text: n.textContent }};
    }}
    if (nowCallout && n.tagName === "span") calloutSpans += 1;
    if (n.getAttribute("data-role") === "code-editor") {{
      editor = {{
        dir: n.getAttribute("dir"),
        unicodeBidi: n.style.unicodeBidi,
        activeLine: Number(n.getAttribute("data-active-line")),
      }};
    }}
    if (n.className && n.className.includes("sc-code-line")) {{
      lines.push({{
        num: Number(n.getAttribute("data-line-number")),
        highlighted: n.getAttribute("data-highlighted") === "true",
        active: n.getAttribute("data-active") === "true",
      }});
    }}
    if (n.className && n.className.includes("sc-code-tok--")) {{
      const m = n.className.match(/sc-code-tok--(\\w+)/);
      if (m) tokenTypes.add(m[1]);
    }}
    for (const c of n.children || []) walk(c, nowCallout);
  }};
  walk(root);
  return {{ editor, callout, calloutSpans, lines, tokenTypes: Array.from(tokenTypes).sort() }};
}}

const doc = makeMockDoc();
const theme = normalizeTheme({{ id: "fintech_terminal" }}, null);
const sampleCode = [
  "# ساخت صحنه کدنویسی",
  "async def render_frame(progress: float) -> str:",
  '    label = "persiancraft"',
  "    return f'{{label}}:{{progress}}'",
].join("\\n");

// 1. Portrait 9:16 sweep at localProgress=0.1 vs 0.8 + identical determinism
const runCase = (width, height, localProgress, extraProps = {{}}) => {{
  const host = doc.createElement("div");
  const ctx = makeMockCtx();
  const out = renderScene(ctx, host, {{
    width,
    height,
    fps: 30,
    durationMs: 4000,
    localProgress,
    theme,
    beat: {{
      id: "cw_1",
      scene_type: "code_walkthrough",
      props: {{
        filename: "engine.py",
        language: "python",
        title: "نحوه کار رندر قطعی",
        callout: "خط فعال همگام با زمان صحنه جابه‌جا می‌شود.",
        code: sampleCode,
        ...extraProps,
      }},
    }},
  }});
  return {{ out, drawCalls: ctx.calls.length, tree: inspectTree(host) }};
}};

const pEarlyA = runCase(1080, 1920, 0.1);
const pEarlyB = runCase(1080, 1920, 0.1);
const pLate = runCase(1080, 1920, 0.8);
const landExplicit = runCase(1920, 1080, 0.6, {{ highlight_lines: [2, 4] }});
const capped = runCase(1080, 1080, 0.5, {{
  lines: Array.from({{ length: 26 }}, (_, i) => `x_${{i}} = ${{i}}`),
}});

console.log(JSON.stringify({{
  sceneId: SCENE_ID,
  registeredSame: getSceneRenderer("code_walkthrough") === renderScene,
  deterministic: JSON.stringify(pEarlyA) === JSON.stringify(pEarlyB),
  pEarly: pEarlyA,
  pLate,
  landExplicit,
  cappedLineCount: capped.out.lineCount,
  tokensSample: tokenizeCodeLine("return 'ok' # done 42", "python"),
}}));
"""
    res = _run_node_esm_json(script)
    assert res["sceneId"] == "code_walkthrough"
    assert res["registeredSame"] is True
    assert res["deterministic"] is True
    assert res["pEarly"]["drawCalls"] > 0

    # LTR code block + RTL Persian callout with zero per-char spans
    editor = res["pEarly"]["tree"]["editor"]
    callout = res["pEarly"]["tree"]["callout"]
    assert editor["dir"] == "ltr"
    assert editor["unicodeBidi"] == "isolate"
    assert callout["dir"] == "rtl"
    assert callout["lang"] == "fa"
    assert "نحوه کار رندر قطعی" in callout["text"]
    assert res["pEarly"]["tree"]["calloutSpans"] == 0

    # Safe token coloring produced comments, strings, keywords
    assert {"comment", "keyword", "string"} <= set(res["pEarly"]["tree"]["tokenTypes"])

    # Progressive spotlight advances deterministically with localProgress
    assert res["pEarly"]["out"]["activeLine"] == 1
    assert res["pLate"]["out"]["activeLine"] == 4
    assert res["pEarly"]["out"]["aspectMode"] == "portrait_9x16"

    # Explicit highlight_lines on 16:9 landscape
    assert res["landExplicit"]["out"]["aspectMode"] == "landscape"
    assert res["landExplicit"]["out"]["highlightedLines"] == [2, 4]
    assert res["landExplicit"]["out"]["activeLine"] == 4

    # 18-line safety cap
    assert res["cappedLineCount"] == 18


def test_comic_drama_stagger_panels_rtl_bubbles_and_allowlist_security() -> None:
    registry_url = (SCENES_DIR / "registry.mjs").as_uri()
    scene_url = (SCENES_DIR / "comic_drama.mjs").as_uri()
    script = f"""
import {{ getSceneRenderer, normalizeTheme }} from {json.dumps(registry_url)};
import {{ SCENE_ID, renderScene }} from {json.dumps(scene_url)};

function makeMockCtx() {{
  const calls = [];
  const noopGrad = {{ addColorStop() {{}} }};
  return {{
    calls,
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    globalAlpha: 1,
    createLinearGradient() {{ return noopGrad; }},
    createRadialGradient() {{ return noopGrad; }},
    fillRect(...a) {{ calls.push(["fillRect", ...a]); }},
    strokeRect(...a) {{ calls.push(["strokeRect", ...a]); }},
    beginPath() {{}},
    arc() {{}},
    fill() {{ calls.push(["fill"]); }},
    save() {{}},
    restore() {{}},
  }};
}}

function makeMockDoc() {{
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
    set textContent(v) {{ this._text = String(v); this.children = []; }}
    get textContent() {{
      return this.children.length === 0
        ? this._text
        : this.children.map((c) => c.textContent).join("");
    }}
    setAttribute(k, v) {{ this.attributes[k] = String(v); }}
    getAttribute(k) {{ return this.attributes[k] ?? null; }}
    appendChild(child) {{ this.children.push(child); return child; }}
    removeChild(child) {{
      const i = this.children.indexOf(child);
      if (i >= 0) this.children.splice(i, 1);
      return child;
    }}
    replaceChildren() {{ this.children = []; }}
  }}
  const doc = {{ createElement(tag) {{ return new MockNode(tag.toLowerCase()); }} }};
  return doc;
}}

function inspectComic(root) {{
  const imgs = [];
  const bubbles = [];
  const sfx = [];
  let bubbleSpans = 0;
  const walk = (n, inBubble = false) => {{
    const isBub = n.className && n.className.includes("sc-comic-speech-bubble");
    const nowBub = inBubble || isBub;
    if (isBub) {{
      bubbles.push({{
        dir: n.getAttribute("dir"),
        lang: n.getAttribute("lang"),
        text: n.textContent,
      }});
    }}
    if (nowBub && n.tagName === "span") bubbleSpans += 1;
    if (n.className && n.className.includes("sc-comic-sfx-stamp")) sfx.push(n.textContent);
    if (n.tagName === "img") imgs.push(n.getAttribute("src"));
    for (const c of n.children || []) walk(c, nowBub);
  }};
  walk(root);
  return {{ imgs, bubbles, sfx, bubbleSpans }};
}}

const doc = makeMockDoc();
const theme = normalizeTheme({{ id: "manhwa_ink_comic" }}, null);
const assets = {{ "panels/p1.png": "/tmp/p1.png" }};

const runCase = (width, height, localProgress, panels, extraState = {{}}) => {{
  const host = doc.createElement("div");
  const ctx = makeMockCtx();
  const out = renderScene(ctx, host, {{
    width,
    height,
    fps: 30,
    durationMs: 3000,
    localProgress,
    theme,
    beat: {{
      id: "cd_1",
      scene_type: "comic_drama",
      props: {{ panels, sfx_text: "بوم!" }},
    }},
    ...extraState,
  }});
  return {{ out, drawCalls: ctx.calls.length, dom: inspectComic(host) }};
}};

const validPanels = [
  {{ image_url: "panels/p1.png", speaker: "آرش", caption: "در باز شد و همه ساکت شدند!" }},
  {{ image_url: "../etc/passwd", speaker: "سارا", caption: "این غیرممکن است!" }},
  {{ image_url: "https://evil.example/x.png", caption: "راز بزرگ فاش شد." }},
];

const early9x16 = runCase(1080, 1920, 0.05, validPanels, {{ assets }});
const late9x16A = runCase(1080, 1920, 0.9, validPanels, {{ assets }});
const late9x16B = runCase(1080, 1920, 0.9, validPanels, {{ assets }});
const land16x9 = runCase(1920, 1080, 0.9, validPanels, {{ bundleAssets: assets }});
const sq1x1 = runCase(1080, 1080, 0.9, validPanels, {{ bundle: {{ assets }} }});
const noAllowlist = runCase(1080, 1350, 0.9, [
  {{ image_url: "/assets/panels/p1.png", caption: "بدون مجوز باندل" }},
  {{ image_url: "file:///etc/shadow", caption: "مسدودشده" }},
]);

console.log(JSON.stringify({{
  sceneId: SCENE_ID,
  registeredSame: getSceneRenderer("comic_drama") === renderScene,
  deterministic: JSON.stringify(late9x16A) === JSON.stringify(late9x16B),
  early9x16,
  late9x16: late9x16A,
  land16x9,
  sq1x1,
  noAllowlist,
}}));
"""
    res = _run_node_esm_json(script)
    assert res["sceneId"] == "comic_drama"
    assert res["registeredSame"] is True
    assert res["deterministic"] is True
    assert res["late9x16"]["drawCalls"] > 10  # halftone dots + backdrop

    # Responsive layout modes
    assert res["late9x16"]["out"]["layout"] == "vertical_stack"
    assert res["land16x9"]["out"]["layout"] == "horizontal_triptych"
    assert res["sq1x1"]["out"]["layout"] == "square_grid"

    # Sequential staggered reveal tied to localProgress
    assert res["early9x16"]["out"]["panelReveals"][0]["opacity"] > 0.0
    assert res["early9x16"]["out"]["panelReveals"][2]["opacity"] == 0.0
    assert all(p["opacity"] >= 0.95 for p in res["late9x16"]["out"]["panelReveals"])

    # Allowlist: panel 0 loaded, panels 1 (traversal) & 2 (https) rejected -> ONLY 1 <img>!
    assert res["late9x16"]["dom"]["imgs"] == ["/assets/panels/p1.png"]
    assert res["late9x16"]["out"]["loadedImageCount"] == 1
    assert res["late9x16"]["out"]["rejectedImageCount"] == 2
    assert res["noAllowlist"]["dom"]["imgs"] == []
    assert res["noAllowlist"]["out"]["loadedImageCount"] == 0

    # Persian RTL speech bubbles intact (zero per-char spans) + SFX stamp
    assert len(res["late9x16"]["dom"]["bubbles"]) == 3
    assert all(b["dir"] == "rtl" and b["lang"] == "fa" for b in res["late9x16"]["dom"]["bubbles"])
    assert res["late9x16"]["dom"]["bubbleSpans"] == 0
    assert "بوم!" in res["late9x16"]["dom"]["sfx"]


def test_product_showcase_pedestal_specs_price_cta_and_allowlist_security() -> None:
    registry_url = (SCENES_DIR / "registry.mjs").as_uri()
    scene_url = (SCENES_DIR / "product_showcase.mjs").as_uri()
    script = f"""
import {{ getSceneRenderer, normalizeTheme }} from {json.dumps(registry_url)};
import {{ SCENE_ID, renderScene }} from {json.dumps(scene_url)};

function makeMockCtx() {{
  const calls = [];
  const noopGrad = {{ addColorStop() {{}} }};
  return {{
    calls,
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    globalAlpha: 1,
    createLinearGradient() {{ return noopGrad; }},
    createRadialGradient() {{ return noopGrad; }},
    fillRect(...a) {{ calls.push(["fillRect", ...a]); }},
    beginPath() {{}},
    ellipse(...a) {{ calls.push(["ellipse", ...a]); }},
    fill() {{ calls.push(["fill"]); }},
    stroke() {{ calls.push(["stroke"]); }},
    save() {{}},
    restore() {{}},
  }};
}}

function makeMockDoc() {{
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
    set textContent(v) {{ this._text = String(v); this.children = []; }}
    get textContent() {{
      return this.children.length === 0
        ? this._text
        : this.children.map((c) => c.textContent).join("");
    }}
    setAttribute(k, v) {{ this.attributes[k] = String(v); }}
    getAttribute(k) {{ return this.attributes[k] ?? null; }}
    appendChild(child) {{ this.children.push(child); return child; }}
    removeChild(child) {{
      const i = this.children.indexOf(child);
      if (i >= 0) this.children.splice(i, 1);
      return child;
    }}
    replaceChildren() {{ this.children = []; }}
  }}
  const doc = {{ createElement(tag) {{ return new MockNode(tag.toLowerCase()); }} }};
  return doc;
}}

function inspectProduct(root) {{
  const imgs = [];
  const specs = [];
  let price = null;
  let badge = null;
  let cta = null;
  let hasFallback = false;
  let spanCount = 0;
  const walk = (n) => {{
    if (n.tagName === "img") imgs.push(n.getAttribute("src"));
    if (n.tagName === "span") spanCount += 1;
    if (n.getAttribute("data-product-fallback") === "true") hasFallback = true;
    if (n.className && n.className.includes("sc-product-spec-pill")) {{
      specs.push({{
        dir: n.getAttribute("dir"),
        lang: n.getAttribute("lang"),
        text: n.textContent,
      }});
    }}
    if (n.className && n.className.includes("sc-product-price-badge")) price = n.textContent;
    if (n.className && n.className.includes("sc-product-discount-badge")) badge = n.textContent;
    if (n.className && n.className.includes("sc-product-cta-ribbon")) cta = n.textContent;
    for (const c of n.children || []) walk(c);
  }};
  walk(root);
  return {{ imgs, specs, price, badge, cta, hasFallback, spanCount }};
}}

const doc = makeMockDoc();
const theme = normalizeTheme({{ id: "swiss_minimal_paper" }}, null);
const assets = {{ "products/watch.png": "/tmp/watch.png" }};

const runCase = (width, height, localProgress, props, extraState = {{}}) => {{
  const host = doc.createElement("div");
  const ctx = makeMockCtx();
  const out = renderScene(ctx, host, {{
    width,
    height,
    fps: 30,
    durationMs: 3000,
    localProgress,
    theme,
    beat: {{ id: "ps_1", scene_type: "product_showcase", props }},
    ...extraState,
  }});
  return {{ out, drawCalls: ctx.calls.length, dom: inspectProduct(host) }};
}};

const baseProps = {{
  headline: "ساعت هوشمند پرشین پرو",
  product_url: "products/watch.png",
  price: "۸,۹۰۰,۰۰۰ تومان",
  badge: "۲۵٪ تخفیف",
  cta: "سفارش آنلاین امروز",
  specs: [
    {{ label: "باتری", value: "۱۴ روز" }},
    {{ label: "ضدآب", value: "۵۰ متر" }},
    "صفحه AMOLED",
    "گارانتی ۲۴ ماهه",
    "آیتم پنجم باید حذف شود",
  ],
}};

const portEarly = runCase(1080, 1920, 0.25, baseProps, {{ assets }});
const portMidA = runCase(1080, 1920, 0.75, baseProps, {{ assets }});
const portMidB = runCase(1080, 1920, 0.75, baseProps, {{ assets }});
const land16x9 = runCase(1920, 1080, 0.75, baseProps, {{ bundleAssets: assets }});
const blockedUndeclared = runCase(
  1080,
  1350,
  0.75,
  {{ ...baseProps, product_url: "products/unlisted.png" }},
  {{ assets }},
);
const blockedTraversal = runCase(
  1080,
  1350,
  0.75,
  {{ ...baseProps, product_url: "../secret.png" }},
  {{ assets }},
);

console.log(JSON.stringify({{
  sceneId: SCENE_ID,
  registeredSame: getSceneRenderer("product_showcase") === renderScene,
  deterministic: JSON.stringify(portMidA) === JSON.stringify(portMidB),
  portEarly,
  portMid: portMidA,
  land16x9,
  blockedUndeclared,
  blockedTraversal,
}}));
"""
    res = _run_node_esm_json(script)
    assert res["sceneId"] == "product_showcase"
    assert res["registeredSame"] is True
    assert res["deterministic"] is True
    assert res["portMid"]["drawCalls"] > 0

    # Floating wave varies deterministically with progress
    assert res["portEarly"]["out"]["floatY"] != res["portMid"]["out"]["floatY"]

    # Responsive layouts
    assert res["portMid"]["out"]["layout"] == "vertical_pedestal"
    assert res["land16x9"]["out"]["layout"] == "split_studio"

    # Allowlisted product image + specs capped at 4 + price/badge/CTA + zero per-char spans
    assert res["portMid"]["out"]["hasProductImage"] is True
    assert res["portMid"]["dom"]["imgs"] == ["/assets/products/watch.png"]
    assert len(res["portMid"]["dom"]["specs"]) == 4
    assert all(s["dir"] == "rtl" and s["lang"] == "fa" for s in res["portMid"]["dom"]["specs"])
    assert res["portMid"]["dom"]["price"] == "۸,۹۰۰,۰۰۰ تومان"
    assert res["portMid"]["dom"]["badge"] == "۲۵٪ تخفیف"
    assert res["portMid"]["dom"]["cta"] == "سفارش آنلاین امروز"
    assert res["portMid"]["dom"]["spanCount"] == 0

    # Undeclared / traversal URLs -> sleek monolith fallback with ZERO <img> tags
    for blocked_key in ("blockedUndeclared", "blockedTraversal"):
        blk = res[blocked_key]
        assert blk["out"]["hasProductImage"] is False
        assert blk["out"]["rejectedProductImage"] is True
        assert blk["dom"]["imgs"] == []
        assert blk["dom"]["hasFallback"] is True


# ---------------------------------------------------------------------------
# 3. Live Headless Chrome CDP Verification (All 3 Scenes in stage.html + Pixels)
# ---------------------------------------------------------------------------


def test_wave4_niche_scenes_live_headless_chrome_cdp_dom_and_pixels(tmp_path: Path) -> None:
    chrome_bin = _discover_live_chrome()
    if chrome_bin is None:
        pytest.skip("Headless Chrome not installed on host")

    assets_dir = tmp_path / "assets"
    (assets_dir / "panels").mkdir(parents=True)
    (assets_dir / "products").mkdir(parents=True)
    panel_png = assets_dir / "panels" / "hero_panel.png"
    product_png = assets_dir / "products" / "hero_watch.png"
    panel_png.write_bytes(_make_png_bytes(160, 160, rgba=(244, 63, 94, 255)))
    product_png.write_bytes(_make_png_bytes(180, 180, rgba=(56, 189, 248, 255)))

    bundle: dict[str, Any] = {
        "composition_graph": {
            "schema_version": "1.0",
            "project_id": "v20-w4a-niche-live",
            "width": 540,
            "height": 960,
            "fps": 30,
            "total_duration_ms": 3000,
            "safe_zone_profile": "universal",
            "safe_area": {"x": 30, "y": 125, "width": 420, "height": 560},
            "layers": [],
        },
        "assets": {
            "panels/hero_panel.png": str(panel_png),
            "products/hero_watch.png": str(product_png),
        },
        "beats": [
            {
                "id": "beat_code",
                "scene_type": "code_walkthrough",
                "start_ms": 0,
                "end_ms": 1000,
                "transition_in": "cut",
                "props": {
                    "filename": "studio.py",
                    "language": "python",
                    "title": "آموزش سریع کدنویسی",
                    "callout": "هایلایت مرحله‌به‌مرحله خطوط کد",
                    "lines": [
                        "# شروع رندر",
                        "def build_video(name: str) -> str:",
                        '    return f"ready:{name}"',
                    ],
                },
            },
            {
                "id": "beat_comic",
                "scene_type": "comic_drama",
                "start_ms": 1000,
                "end_ms": 2000,
                "transition_in": "cut",
                "props": {
                    "sfx_text": "بوم!",
                    "panels": [
                        {
                            "image_url": "panels/hero_panel.png",
                            "speaker": "قهرمان",
                            "caption": "لحظه حساس داستان رسید!",
                        },
                        {
                            "image_url": "panels/undeclared_blocked.png",
                            "caption": "پنل دوم با پس‌زمینه خطوط سرعت",
                        },
                    ],
                },
            },
            {
                "id": "beat_product",
                "scene_type": "product_showcase",
                "start_ms": 2000,
                "end_ms": 3000,
                "transition_in": "cut",
                "props": {
                    "headline": "ساعت هوشمند پرشین",
                    "product_url": "products/hero_watch.png",
                    "price": "۷,۵۰۰,۰۰۰ تومان",
                    "badge": "پیشنهاد ویژه",
                    "cta": "همین حالا سفارش دهید",
                    "specs": [
                        {"label": "باتری", "value": "۱۴ روز"},
                        {"label": "وزن", "value": "۳۸ گرم"},
                    ],
                },
            },
        ],
    }

    inspect_script = f"""
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import {{ spawn }} from "node:child_process";
import {{ setTimeout as delay }} from "node:timers/promises";
import {{
  allocateEphemeralPort,
  buildChromeFlags,
  createStageServer,
  resolveChromeExecutable,
  terminateChildProcess,
}} from {json.dumps(CDP_PIPE_MJS.as_uri())};

const bundle = {json.dumps(bundle, ensure_ascii=False)};
const allowlist = new Map([
  ["panels/hero_panel.png", {json.dumps(str(panel_png))}],
  ["products/hero_watch.png", {json.dumps(str(product_png))}],
]);

async function waitForWsUrl(port, proc, getStderr, timeoutMs = 25000) {{
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {{
    if (proc && (proc.exitCode !== null || proc.signalCode !== null)) {{
      throw new Error(
        `Chrome exited early (code=${{proc.exitCode}}, sig=${{proc.signalCode}}): ${{getStderr()}}`,
      );
    }}
    try {{
      const resp = await fetch(`http://127.0.0.1:${{port}}/json/list`, {{
        signal: AbortSignal.timeout(2000),
      }});
      if (resp.ok) {{
        const pages = await resp.json();
        const page = pages.find((p) => p.type === "page" && p.webSocketDebuggerUrl);
        if (page) return page.webSocketDebuggerUrl;
      }}
    }} catch {{
      // retry until Chrome DevTools opens
    }}
    await delay(100);
  }}
  throw new Error(`Timed out waiting for Chrome DevTools target: ${{getStderr()}}`);
}}

const stageServer = await createStageServer(allowlist, 0);
const debugPort = await allocateEphemeralPort();
const userDataDir = fs.mkdtempSync(path.join(os.tmpdir(), "pc-w4a-cdp-"));
const autoNoSandbox =
  process.env.PERSIANCRAFT_CHROME_NO_SANDBOX === "1" ||
  (process.env.PERSIANCRAFT_CHROME_NO_SANDBOX !== "0" &&
    ((typeof process.getuid === "function" && process.getuid() === 0) ||
      process.env.CI === "true" ||
      process.env.GITHUB_ACTIONS === "true"));
const flags = buildChromeFlags(stageServer.port, {{
  width: 540,
  height: 960,
  remoteDebuggingPort: debugPort,
  userDataDir,
  noSandbox: autoNoSandbox,
}});
const chromeBin = resolveChromeExecutable();
const stageUrl = `http://127.0.0.1:${{stageServer.port}}/templates/stage.html`;

let chromeProc = null;
let ws = null;
let chromeStderr = "";
try {{
  chromeProc = spawn(chromeBin, [...flags, stageUrl], {{
    shell: false,
    detached: true,
    stdio: ["ignore", "ignore", "pipe"],
  }});
  if (chromeProc.stderr) {{
    chromeProc.stderr.on("data", (chunk) => {{
      chromeStderr = (chromeStderr + String(chunk)).slice(-16384);
    }});
  }}

  const wsUrl = await waitForWsUrl(debugPort, chromeProc, () => chromeStderr.trim(), 25000);
  ws = new WebSocket(wsUrl);
  await new Promise((resolve, reject) => {{
    ws.addEventListener("open", () => resolve(), {{ once: true }});
    ws.addEventListener("error", (e) => reject(e), {{ once: true }});
  }});

  let nextId = 1;
  const pending = new Map();
  ws.addEventListener("message", (evt) => {{
    const msg = JSON.parse(String(evt.data));
    if (msg.id && pending.has(msg.id)) {{
      const {{ resolve, reject }} = pending.get(msg.id);
      pending.delete(msg.id);
      if (msg.error) reject(new Error(msg.error.message || JSON.stringify(msg.error)));
      else resolve(msg.result);
    }}
  }});
  const send = (method, params = {{}}) => new Promise((resolve, reject) => {{
    const id = nextId++;
    pending.set(id, {{ resolve, reject }});
    ws.send(JSON.stringify({{ id, method, params }}));
  }});

  await send("Runtime.enable");
  const evalVal = async (expression) => {{
    const r = await send("Runtime.evaluate", {{
      expression,
      returnByValue: true,
      awaitPromise: true,
    }});
    if (r.exceptionDetails) {{
      throw new Error(r.exceptionDetails.text || JSON.stringify(r.exceptionDetails));
    }}
    return r.result?.value;
  }};

  const readyDeadline = Date.now() + 10000;
  while (Date.now() < readyDeadline) {{
    if (await evalVal("Boolean(window.__PERSIANCRAFT_READY__)")) break;
    await delay(50);
  }}

  await evalVal(`window.__PERSIANCRAFT_LOAD__(${{JSON.stringify(bundle)}})`);

  const inspectAt = async (ms) => evalVal(`(async () => {{
    window.__PERSIANCRAFT_SEEK__(${{ms}});
    const imgs = Array.from(document.querySelectorAll("#sc-scene-root img"));
    await Promise.all(imgs.map((img) => img.complete ? Promise.resolve() : new Promise((r) => {{
      img.addEventListener("load", r, {{ once: true }});
      img.addEventListener("error", r, {{ once: true }});
    }})));
    const root = document.getElementById("sc-scene-root");
    const stageEl = root.querySelector("[data-scene-type]");
    const canvas = document.getElementById("sc-canvas");
    const c2d = canvas.getContext("2d");
    const px = Array.from(c2d.getImageData(0, 0, 64, 64).data);
    let nonZeroAlpha = 0;
    for (let i = 3; i < px.length; i += 4) {{
      if (px[i] > 0) nonZeroAlpha += 1;
    }}
    const rect = stageEl ? stageEl.getBoundingClientRect() : null;
    return {{
      sceneType: stageEl ? stageEl.getAttribute("data-scene-type") : null,
      stageWidth: rect ? Math.round(rect.width) : 0,
      stageHeight: rect ? Math.round(rect.height) : 0,
      nonZeroAlpha,
      imgCount: imgs.length,
      loadedImgWidths: imgs.map((img) => img.complete ? img.naturalWidth : 0),
      editorDir: root.querySelector(".sc-code-editor")?.getAttribute("dir") || null,
      calloutDir: root.querySelector(".sc-code-callout")?.getAttribute("dir") || null,
      comicPanels: root.querySelectorAll(".sc-comic-panel").length,
      comicBubbles: root.querySelectorAll(".sc-comic-speech-bubble").length,
      productSpecs: root.querySelectorAll(".sc-product-spec-pill").length,
      hasProductCta: Boolean(root.querySelector(".sc-product-cta-ribbon")),
    }};
  }})()`);

  const codeSnap = await inspectAt(500);
  const comicSnap = await inspectAt(1750);
  const productSnap = await inspectAt(2750);

  console.log(JSON.stringify({{ codeSnap, comicSnap, productSnap }}));
}} finally {{
  if (ws) ws.close();
  if (chromeProc) await terminateChildProcess(chromeProc, {{ processGroup: true }});
  await stageServer.close();
  try {{
    fs.rmSync(userDataDir, {{ recursive: true, force: true, maxRetries: 5, retryDelay: 100 }});
  }} catch {{}}
}}
"""
    live = _run_node_esm_json(inspect_script, timeout=60)

    # 1. code_walkthrough live DOM + painted canvas pixels
    assert live["codeSnap"]["sceneType"] == "code_walkthrough"
    assert live["codeSnap"]["stageWidth"] == 540
    assert live["codeSnap"]["stageHeight"] == 960
    assert live["codeSnap"]["nonZeroAlpha"] == 64 * 64
    assert live["codeSnap"]["editorDir"] == "ltr"
    assert live["codeSnap"]["calloutDir"] == "rtl"

    # 2. comic_drama live DOM + 1 loaded allowlisted panel PNG + 1 blocked panel -> 1 <img>
    assert live["comicSnap"]["sceneType"] == "comic_drama"
    assert live["comicSnap"]["stageWidth"] == 540
    assert live["comicSnap"]["stageHeight"] == 960
    assert live["comicSnap"]["nonZeroAlpha"] == 64 * 64
    assert live["comicSnap"]["comicPanels"] == 2
    assert live["comicSnap"]["comicBubbles"] == 2
    assert live["comicSnap"]["imgCount"] == 1
    assert live["comicSnap"]["loadedImgWidths"] == [160]

    # 3. product_showcase live DOM + loaded allowlisted hero PNG + spec pills + CTA
    assert live["productSnap"]["sceneType"] == "product_showcase"
    assert live["productSnap"]["stageWidth"] == 540
    assert live["productSnap"]["stageHeight"] == 960
    assert live["productSnap"]["nonZeroAlpha"] == 64 * 64
    assert live["productSnap"]["imgCount"] == 1
    assert live["productSnap"]["loadedImgWidths"] == [180]
    assert live["productSnap"]["productSpecs"] == 2
    assert live["productSnap"]["hasProductCta"] is True

    # 4. Real pixel JPEG frames via cdp_pipe.mjs --preview-frames across all 3 beats
    bundle_path = tmp_path / "wave4_niche_bundle.json"
    bundle_path.write_text(json.dumps(bundle, ensure_ascii=False), encoding="utf-8")
    out_preview = tmp_path / "niche_preview.jpg"
    env = dict(os.environ)
    env["PERSIANCRAFT_ASSETS_ROOT"] = str(assets_dir)
    if (hasattr(os, "getuid") and os.getuid() == 0) or env.get("CI") == "true":
        env["PERSIANCRAFT_CHROME_NO_SANDBOX"] = "1"
    proc = _run_node(
        [
            str(CDP_PIPE_MJS),
            "--bundle",
            str(bundle_path),
            "--output",
            str(out_preview),
            "--preview-frames",
            "500,1750,2750",
        ],
        timeout=60,
        env=env,
    )
    assert proc.returncode == 0, f"cdp_pipe preview-frames failed:\n{proc.stderr}"
    report = json.loads(proc.stdout)
    assert report["mode"] == "preview_frames"
    assert report["frame_count"] == 3
    frames = [Path(p).read_bytes() for p in report["output_paths"]]
    assert all(len(f) > 2_000 for f in frames)
    assert len({f for f in frames}) == 3, "All 3 niche scenes must render visually distinct frames"
