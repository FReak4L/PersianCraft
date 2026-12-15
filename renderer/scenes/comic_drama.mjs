/**
 * Comic Drama Scene — Manhwa / ink comic-drama 2-to-4 panel staggered layout with bold ink borders,
 * deterministic halftone dot pattern painted on Canvas2D, allowlisted panel imagery (with stylized
 * ink speed-line fallback rendering zero `<img>` tags), expressive Persian RTL speech bubbles,
 * and optional comic SFX stamp.
 *
 * Zero external dependencies — pure ESM, 100% deterministic for arbitrary random-access seeking.
 */

import { evaluateSpringAt } from "../engine/spring.mjs";
import { sanitizeCssColor } from "../engine/safe_props.mjs";

export const SCENE_ID = "comic_drama";

const MAX_PANELS = 4;

const DEFAULT_PALETTE = Object.freeze({
  bg: "#12131a",
  bg_end: "#1f2230",
  surface: "#181a24",
  elevated: "#242838",
  primary: "#f43f5e",
  accent: "#facc15",
  text: "#ffffff",
  text_muted: "#cbd5e1",
  active_ink: "#0b0d14",
  border: "#0b0d14",
});

const CSS_GRADIENT_RE = /^(?:repeating-)?(?:linear|radial|conic)-gradient\s*\(/i;

/**
 * Clamp a scalar to [min, max].
 * @param {number} v
 * @param {number} min
 * @param {number} max
 */
function clamp(v, min, max) {
  return Math.min(Math.max(v, min), max);
}

/**
 * Clear a DOM container safely without raw HTML injection.
 * @param {HTMLElement | null | undefined} el
 */
function clearHost(el) {
  if (!el) {
    return;
  }
  if (typeof el.replaceChildren === "function") {
    el.replaceChildren();
    return;
  }
  while (el.firstChild) {
    el.removeChild(el.firstChild);
  }
}

/**
 * Check whether a CSS color string is safe as a Canvas2D solid stop.
 * @param {unknown} val
 * @returns {val is string}
 */
function isSolidColor(val) {
  return sanitizeCssColor(val, null) !== null && !CSS_GRADIENT_RE.test(String(val));
}

/**
 * Read normalized theme palette supporting ThemePackV2 and flat CSS tokens.
 * @param {object | null | undefined} theme
 */
function readPalette(theme) {
  const p = theme?.palette && typeof theme.palette === "object" ? theme.palette : {};
  const cv =
    theme?.css_vars && typeof theme.css_vars === "object"
      ? theme.css_vars
      : theme?.cssVars && typeof theme.cssVars === "object"
        ? theme.cssVars
        : {};
  const pick = (candidates, fallback) => {
    for (const c of candidates) {
      if (isSolidColor(c)) {
        return c.trim();
      }
    }
    return fallback;
  };
  return {
    bg: pick([p.bg, p.background, cv["--sc-bg"]], DEFAULT_PALETTE.bg),
    bg_end: pick([p.bg_end, p.background_end, cv["--sc-bg-end"]], DEFAULT_PALETTE.bg_end),
    surface: pick([p.surface, cv["--sc-surface"]], DEFAULT_PALETTE.surface),
    elevated: pick([p.elevated, cv["--sc-elevated"]], DEFAULT_PALETTE.elevated),
    primary: pick([p.primary, cv["--sc-primary"]], DEFAULT_PALETTE.primary),
    accent: pick([p.accent, cv["--sc-accent"]], DEFAULT_PALETTE.accent),
    text: pick([p.text, p.text_primary, cv["--sc-text-color"]], DEFAULT_PALETTE.text),
    text_muted: pick([p.text_muted, cv["--sc-text-muted"]], DEFAULT_PALETTE.text_muted),
    active_ink: pick([p.active_ink, cv["--sc-active-ink"]], DEFAULT_PALETTE.active_ink),
    border: pick([p.border, cv["--sc-border"]], DEFAULT_PALETTE.border),
  };
}

/**
 * Resolve the strict bundle `assets` allowlist key set from `state.assets`, `state.bundleAssets`,
 * or `state.bundle.assets`. Always fails closed (empty Set) if no allowlist is present.
 *
 * @param {object | null | undefined} state
 * @returns {Set<string>}
 */
function resolveAllowedAssetKeys(state) {
  let rawAssets = undefined;
  if (state && Object.prototype.hasOwnProperty.call(state, "assets")) {
    rawAssets = state.assets;
  } else if (state && Object.prototype.hasOwnProperty.call(state, "bundleAssets")) {
    rawAssets = state.bundleAssets;
  } else if (
    state?.bundle &&
    typeof state.bundle === "object" &&
    Object.prototype.hasOwnProperty.call(state.bundle, "assets")
  ) {
    rawAssets = state.bundle.assets;
  }

  /** @type {Set<string>} */
  const keys = new Set();
  if (rawAssets === undefined || rawAssets === null) {
    return keys;
  }

  const addKey = (rawKey) => {
    if (typeof rawKey !== "string") {
      return;
    }
    const stripped = rawKey.trim().replace(/^\/+/, "");
    if (!stripped) {
      return;
    }
    const withoutAssetsPrefix = stripped.startsWith("assets/")
      ? stripped.slice("assets/".length).replace(/^\/+/, "")
      : stripped;
    if (withoutAssetsPrefix) {
      keys.add(withoutAssetsPrefix);
      try {
        keys.add(decodeURIComponent(withoutAssetsPrefix).replace(/^\/+/, ""));
      } catch {
        // Ignore malformed URI sequences in allowlist normalization
      }
    }
  };

  if (rawAssets instanceof Map) {
    for (const key of rawAssets.keys()) {
      addKey(key);
    }
  } else if (rawAssets instanceof Set || Array.isArray(rawAssets)) {
    for (const key of rawAssets) {
      addKey(key);
    }
  } else if (typeof rawAssets === "object") {
    for (const key of Object.keys(rawAssets)) {
      addKey(key);
    }
  }

  return keys;
}

/**
 * Strictly resolve a local comic panel image URL against the bundle `assets` allowlist.
 * Rejects `file://`, `http://`, `https://`, `data:`, `javascript:`, `blob:`, traversal (`..`),
 * backslashes, NUL bytes, and undeclared asset keys.
 *
 * @param {unknown} rawRef
 * @param {Set<string>} allowedAssetKeys
 * @returns {string | null}
 */
export function resolveAllowlistedComicAssetUrl(rawRef, allowedAssetKeys) {
  if (typeof rawRef !== "string" || !(allowedAssetKeys instanceof Set) || allowedAssetKeys.size === 0) {
    return null;
  }
  const trimmed = rawRef.trim();
  if (!trimmed || trimmed.includes("\0") || trimmed.includes("\\")) {
    return null;
  }
  const lower = trimmed.toLowerCase();
  if (
    lower.startsWith("file:") ||
    lower.startsWith("javascript:") ||
    lower.startsWith("data:") ||
    lower.startsWith("http:") ||
    lower.startsWith("https:") ||
    lower.startsWith("blob:")
  ) {
    return null;
  }
  let decoded;
  try {
    decoded = decodeURIComponent(trimmed);
  } catch {
    return null;
  }
  if (decoded.includes("..") || decoded.includes("\\") || decoded.includes("\0")) {
    return null;
  }

  let normalizedUrl = null;
  if (trimmed.startsWith("/assets/")) {
    normalizedUrl = trimmed;
  } else if (trimmed.startsWith("/")) {
    return null;
  } else {
    normalizedUrl = `/assets/${trimmed}`;
  }

  const rawKey = normalizedUrl.slice("/assets/".length).replace(/^\/+/, "");
  if (!rawKey) {
    return null;
  }
  let decodedKey;
  try {
    decodedKey = decodeURIComponent(rawKey).replace(/^\/+/, "");
  } catch {
    return null;
  }

  if (!allowedAssetKeys.has(decodedKey) && !allowedAssetKeys.has(rawKey)) {
    return null;
  }
  return normalizedUrl;
}

/**
 * Extract normalized `[x0, y0, x1, y1]` box from panel `bbox` or `rect`, or `null` if absent.
 * @param {object} panel
 * @returns {{ x0: number, y0: number, x1: number, y1: number } | null}
 */
function extractPanelBox(panel) {
  const raw = panel && typeof panel === "object" ? (panel.bbox ?? panel.rect) : null;
  if (!raw) {
    return null;
  }
  if (Array.isArray(raw) && raw.length >= 4) {
    const [x, y, w, h] = raw.map(Number);
    if ([x, y, w, h].every(Number.isFinite) && w > 0 && h > 0) {
      return { x0: x, y0: y, x1: x + w, y1: y + h };
    }
    return null;
  }
  if (typeof raw === "object") {
    const x0 = Number(raw.x0 ?? raw.x ?? raw.left);
    const y0 = Number(raw.y0 ?? raw.y ?? raw.top);
    const x1 = Number(raw.x1 ?? raw.right ?? (Number.isFinite(raw.w ?? raw.width) ? x0 + Number(raw.w ?? raw.width) : NaN));
    const y1 = Number(raw.y1 ?? raw.bottom ?? (Number.isFinite(raw.h ?? raw.height) ? y0 + Number(raw.h ?? raw.height) : NaN));
    if ([x0, y0, x1, y1].every(Number.isFinite) && x1 > x0 && y1 > y0) {
      return { x0, y0, x1, y1 };
    }
  }
  return null;
}

/**
 * Recursive XY-cut RTL comic panel reading-order estimator (manga109/panel-order-estimator).
 * Orders horizontal rows top-to-bottom and vertical columns right-to-left for Persian/RTL comics.
 * Panels without `bbox`/`rect` coordinates preserve their original order untouched.
 *
 * @template T
 * @param {T[]} panels
 * @returns {T[]}
 */
export function orderComicPanelsRtl(panels) {
  if (!Array.isArray(panels) || panels.length <= 1) {
    return Array.isArray(panels) ? [...panels] : [];
  }
  const items = panels.map((panel, idx) => ({ panel, idx, box: extractPanelBox(panel) }));
  if (items.some((item) => item.box === null)) {
    return [...panels];
  }

  const tol = 2;

  /** @param {typeof items} group @returns {typeof items} */
  function xyCut(group) {
    if (group.length <= 1) {
      return group;
    }

    // 1. Try horizontal gutter cuts (top-to-bottom row bands)
    const byTop = [...group].sort((a, b) => a.box.y0 - b.box.y0 || b.box.x1 - a.box.x1);
    let maxY1 = byTop[0].box.y1;
    const hBands = [];
    let bandStart = 0;
    for (let i = 1; i < byTop.length; i += 1) {
      if (byTop[i].box.y0 >= maxY1 - tol) {
        hBands.push(byTop.slice(bandStart, i));
        bandStart = i;
        maxY1 = byTop[i].box.y1;
      } else {
        maxY1 = Math.max(maxY1, byTop[i].box.y1);
      }
    }
    hBands.push(byTop.slice(bandStart));
    if (hBands.length > 1) {
      return hBands.flatMap((band) => xyCut(band));
    }

    // 2. Try vertical gutter cuts (right-to-left columns for Persian/RTL comics)
    const byRightDesc = [...group].sort((a, b) => b.box.x1 - a.box.x1 || a.box.y0 - b.box.y0);
    let minX0 = byRightDesc[0].box.x0;
    const vCols = [];
    let colStart = 0;
    for (let i = 1; i < byRightDesc.length; i += 1) {
      if (byRightDesc[i].box.x1 <= minX0 + tol) {
        vCols.push(byRightDesc.slice(colStart, i));
        colStart = i;
        minX0 = byRightDesc[i].box.x0;
      } else {
        minX0 = Math.min(minX0, byRightDesc[i].box.x0);
      }
    }
    vCols.push(byRightDesc.slice(colStart));
    if (vCols.length > 1) {
      return vCols.flatMap((col) => xyCut(col));
    }

    // 3. Fallback for overlapping inset panels: top-to-bottom, then right-to-left
    return [...group].sort((a, b) => {
      const cyA = 0.5 * (a.box.y0 + a.box.y1);
      const cyB = 0.5 * (b.box.y0 + b.box.y1);
      if (Math.abs(cyA - cyB) > tol) {
        return cyA - cyB;
      }
      const cxA = 0.5 * (a.box.x0 + a.box.x1);
      const cxB = 0.5 * (b.box.x0 + b.box.x1);
      return cxB - cxA || a.idx - b.idx;
    });
  }

  return xyCut(items).map((item) => item.panel);
}

/**
 * Normalize comic panel descriptors from `props.panels` or synthesize 2 dramatic default panels.
 * @param {object} props
 */
function resolvePanels(props) {
  const headline = String(props.headline || props.title || "لحظه سرنوشت‌ساز داستان").trim();
  const caption = String(props.caption || props.subtitle || "همه‌چیز از یک تصمیم غیرمنتظره شروع شد!").trim();
  const defaultSpeaker = String(props.speaker || "").trim();
  const defaultSfx = String(props.sfx_text || "").trim();

  if (Array.isArray(props.panels) && props.panels.length > 0) {
    const rawSlice = props.panels.slice(0, MAX_PANELS);
    const orderedRaw = props.auto_order_rtl !== false ? orderComicPanelsRtl(rawSlice) : rawSlice;
    return orderedRaw.map((raw, idx) => {
      const p = raw && typeof raw === "object" ? raw : {};
      return {
        image_url: typeof p.image_url === "string" ? p.image_url : "",
        caption: String(p.caption || p.dialogue || p.text || "").trim(),
        speaker: String(p.speaker || "").trim(),
        sfx_text: String(p.sfx_text || "").trim(),
        tone: String(p.tone || (idx % 2 === 0 ? "dramatic" : "twist")).trim().toLowerCase(),
      };
    });
  }

  return [
    {
      image_url: typeof props.image_url === "string" ? props.image_url : "",
      caption: headline,
      speaker: defaultSpeaker || "راوی",
      sfx_text: defaultSfx || "بوم!",
      tone: "dramatic",
    },
    {
      image_url: "",
      caption,
      speaker: defaultSpeaker,
      sfx_text: "",
      tone: "twist",
    },
  ];
}

/**
 * Paint deterministic comic halftone dot screen + ink frame onto Canvas2D.
 * @param {CanvasRenderingContext2D} ctx
 * @param {number} width
 * @param {number} height
 * @param {object} palette
 * @param {number} progress
 */
function paintHalftoneBackdrop(ctx, width, height, palette, progress) {
  const grad = ctx.createLinearGradient(0, 0, width, height);
  grad.addColorStop(0, palette.bg);
  grad.addColorStop(1, palette.bg_end);
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, width, height);

  // Dramatic diagonal radial glow
  ctx.save();
  const r = Math.max(width, height) * 0.6;
  const glow = ctx.createRadialGradient(
    width * (0.28 + 0.44 * progress),
    height * 0.35,
    12,
    width * 0.5,
    height * 0.5,
    r,
  );
  glow.addColorStop(0, palette.primary);
  glow.addColorStop(1, "rgba(0, 0, 0, 0)");
  ctx.globalAlpha = 0.22;
  ctx.fillStyle = glow;
  ctx.fillRect(0, 0, width, height);
  ctx.restore();

  // Deterministic halftone dot matrix (bounded grid for fast Canvas2D + light unit-test calls)
  ctx.save();
  ctx.fillStyle = palette.text;
  ctx.globalAlpha = 0.1;
  const cols = 18;
  const rows = 22;
  const stepX = width / cols;
  const stepY = height / rows;
  const maxDotR = Math.max(1.8, Math.min(stepX, stepY) * 0.16);
  const cx = width * 0.5;
  const cy = height * 0.5;
  const maxDist = Math.hypot(cx, cy) || 1;

  for (let row = 0; row < rows; row += 1) {
    const y = (row + 0.5) * stepY;
    const xShift = row % 2 === 1 ? stepX * 0.5 : 0;
    for (let col = 0; col < cols; col += 1) {
      const x = (col + 0.25) * stepX + xShift;
      if (x > width) {
        continue;
      }
      const distNorm = Math.hypot(x - cx, y - cy) / maxDist;
      const dotR = maxDotR * (0.35 + 0.65 * distNorm);
      ctx.beginPath();
      ctx.arc(x, y, dotR, 0, Math.PI * 2);
      ctx.fill();
    }
  }
  ctx.restore();

  // Outer comic page ink border
  ctx.save();
  ctx.strokeStyle = palette.accent;
  ctx.globalAlpha = 0.32;
  ctx.lineWidth = Math.max(3, Math.round(Math.min(width, height) * 0.004));
  const margin = Math.round(Math.min(width, height) * 0.025);
  ctx.strokeRect(margin, margin, width - margin * 2, height - margin * 2);
  ctx.restore();
}

/**
 * Render the Comic Drama (Manhwa ink) scene deterministically onto Canvas2D + DOM host.
 *
 * @param {CanvasRenderingContext2D | null} ctx
 * @param {HTMLElement | null} sceneHostEl
 * @param {object} state
 */
export function renderScene(ctx, sceneHostEl, state) {
  clearHost(sceneHostEl);

  const width = Number(state?.width || 1080);
  const height = Number(state?.height || 1920);
  const fps = Math.max(1, Number(state?.fps || 60));
  const durationMs = Math.max(1, Number(state?.durationMs || 4000));
  const hasExplicitProgress = state?.localProgress !== undefined || state?.progress !== undefined;
  const rawProgress =
    state?.localProgress ?? state?.progress ?? Number(state?.localTimeMs ?? state?.timeMs ?? 0) / durationMs;
  const progress = clamp(Number.isFinite(Number(rawProgress)) ? Number(rawProgress) : 0, 0, 1);
  const localTimeMs =
    state?.localTimeMs !== undefined
      ? Math.max(0, Number(state.localTimeMs))
      : hasExplicitProgress
        ? progress * durationMs
        : Math.max(0, Number(state?.timeMs ?? 0));

  const palette = readPalette(state?.theme);
  const props = state?.beat?.props && typeof state.beat.props === "object" ? state.beat.props : {};
  const allowedAssetKeys = resolveAllowedAssetKeys(state);

  const panels = resolvePanels(props);
  const sceneSfx = String(props.sfx_text || "").trim();

  const aspect = width / Math.max(1, height);
  const layoutMode =
    aspect > 1.15 ? "horizontal_triptych" : aspect >= 0.92 ? "square_grid" : "vertical_stack";

  if (ctx) {
    paintHalftoneBackdrop(ctx, width, height, palette, progress);
  }

  let loadedImageCount = 0;
  let rejectedImageCount = 0;
  let hasAnySfx = Boolean(sceneSfx);
  const panelReveals = [];

  if (sceneHostEl && sceneHostEl.ownerDocument) {
    const doc = sceneHostEl.ownerDocument;
    const minDim = Math.min(width, height);
    const isTall = aspect < 0.72;
    const isLandscape = layoutMode === "horizontal_triptych";
    const isSquare = layoutMode === "square_grid";

    const stage = doc.createElement("div");
    stage.className = "sc-comic-stage";
    stage.setAttribute("dir", "rtl");
    stage.setAttribute("data-scene-type", SCENE_ID);
    stage.setAttribute("data-comic-layout", layoutMode);
    stage.style.position = "absolute";
    stage.style.inset = "0";
    stage.style.display = "grid";
    stage.style.paddingTop = `${Math.round(height * (isTall ? 0.08 : 0.05))}px`;
    stage.style.paddingBottom = `${Math.round(height * (isTall ? 0.16 : 0.06))}px`;
    stage.style.paddingLeft = `${Math.round(width * 0.045)}px`;
    stage.style.paddingRight = `${Math.round(width * 0.045)}px`;
    stage.style.gap = `${Math.round(minDim * 0.024)}px`;

    if (isLandscape) {
      stage.style.gridTemplateColumns = `repeat(${panels.length}, minmax(0, 1fr))`;
      stage.style.gridTemplateRows = "1fr";
    } else if (isSquare) {
      stage.style.gridTemplateColumns = "repeat(2, minmax(0, 1fr))";
      stage.style.gridTemplateRows =
        panels.length > 2 ? "repeat(2, minmax(0, 1fr))" : "1fr";
    } else {
      stage.style.gridTemplateColumns = "1fr";
      stage.style.gridTemplateRows = `repeat(${panels.length}, minmax(0, 1fr))`;
    }

    const panelBgTones = [
      `linear-gradient(145deg, ${palette.surface} 0%, ${palette.bg_end} 100%)`,
      `linear-gradient(155deg, ${palette.elevated} 0%, ${palette.bg} 100%)`,
    ];

    for (let i = 0; i < panels.length; i += 1) {
      const panel = panels[i];
      const staggerFraction = (i / Math.max(1, panels.length)) * 0.48;
      const delayMs = staggerFraction * durationMs;
      const panelElapsedMs = Math.max(0, localTimeMs - delayMs);

      const spring = evaluateSpringAt({
        from: 0,
        to: 1,
        timeSec: panelElapsedMs / 1000,
        stiffness: 250,
        damping: 22,
        mass: 1,
        fps: Math.min(60, fps),
      });
      const sp = clamp(spring.value, 0, 1.06);
      const panelOpacity = panelElapsedMs <= 0 && i > 0 ? 0 : clamp(sp * 1.15, 0, 1);
      const panelScale = 0.88 + 0.12 * clamp(sp, 0, 1);
      const slideSign = i % 2 === 0 ? 1 : -1;
      const dx = (1 - clamp(sp, 0, 1)) * (isLandscape ? 0 : slideSign * 34);
      const dy = (1 - clamp(sp, 0, 1)) * (isLandscape ? 32 : 20);

      const rawImgRef = panel.image_url.trim();
      const safeImgUrl = resolveAllowlistedComicAssetUrl(rawImgRef, allowedAssetKeys);
      if (safeImgUrl) {
        loadedImageCount += 1;
      } else if (rawImgRef) {
        rejectedImageCount += 1;
      }

      panelReveals.push({
        index: i,
        opacity: Number(panelOpacity.toFixed(4)),
        scale: Number(panelScale.toFixed(4)),
        hasImage: Boolean(safeImgUrl),
      });

      const panelEl = doc.createElement("div");
      panelEl.className = "sc-comic-panel";
      panelEl.setAttribute("dir", "rtl");
      panelEl.setAttribute("data-panel-index", String(i));
      panelEl.setAttribute("data-has-image", safeImgUrl ? "true" : "false");
      panelEl.style.position = "relative";
      panelEl.style.overflow = "hidden";
      panelEl.style.border = "3px solid #0b0d14";
      panelEl.style.outline = `2px solid ${palette.text}`;
      panelEl.style.borderRadius = `${Math.round(clamp(minDim * 0.012, 6, 14))}px`;
      panelEl.style.boxShadow = "6px 6px 0 rgba(0, 0, 0, 0.72)";
      panelEl.style.background = panelBgTones[i % panelBgTones.length];
      panelEl.style.opacity = panelOpacity.toFixed(4);
      panelEl.style.transform = `translate3d(${dx.toFixed(2)}px, ${dy.toFixed(2)}px, 0) scale(${panelScale.toFixed(4)})`;
      panelEl.style.display = "flex";
      panelEl.style.flexDirection = "column";
      panelEl.style.justifyContent = "flex-end";
      panelEl.style.padding = `${Math.round(clamp(minDim * 0.022, 12, 26))}px`;

      if (safeImgUrl) {
        const img = doc.createElement("img");
        img.className = "sc-comic-panel-img";
        img.setAttribute("src", safeImgUrl);
        img.setAttribute("alt", panel.caption || `comic panel ${i + 1}`);
        img.style.position = "absolute";
        img.style.inset = "0";
        img.style.width = "100%";
        img.style.height = "100%";
        img.style.objectFit = "cover";
        img.style.display = "block";
        img.style.transformOrigin = "center center";
        const zoom = 1.03 + 0.05 * progress;
        img.style.transform = `scale(${zoom.toFixed(4)})`;
        panelEl.appendChild(img);

        const shade = doc.createElement("div");
        shade.className = "sc-comic-panel-shade";
        shade.style.position = "absolute";
        shade.style.inset = "0";
        shade.style.background =
          "linear-gradient(180deg, rgba(11, 13, 20, 0.08) 0%, rgba(11, 13, 20, 0.56) 100%)";
        panelEl.appendChild(shade);
      } else {
        // Stylized ink speed-line comic panel fallback (ZERO <img> tags!)
        const speedLines = doc.createElement("div");
        speedLines.className = "sc-comic-speedlines";
        speedLines.setAttribute("data-comic-fallback", "true");
        speedLines.style.position = "absolute";
        speedLines.style.inset = "0";
        speedLines.style.opacity = "0.28";
        speedLines.style.background =
          i % 2 === 0
            ? `repeating-linear-gradient(-28deg, ${palette.primary} 0px, ${palette.primary} 3px, transparent 3px, transparent 22px)`
            : `repeating-linear-gradient(24deg, ${palette.accent} 0px, ${palette.accent} 3px, transparent 3px, transparent 24px)`;
        panelEl.appendChild(speedLines);

        const panelNumTag = doc.createElement("div");
        panelNumTag.className = "sc-comic-panel-index";
        panelNumTag.setAttribute("dir", "ltr");
        panelNumTag.textContent = `0${i + 1}`;
        panelNumTag.style.position = "absolute";
        panelNumTag.style.top = "10px";
        panelNumTag.style.left = "12px";
        panelNumTag.style.fontFamily = "var(--sc-font-mono)";
        panelNumTag.style.fontSize = `${Math.round(clamp(minDim * 0.022, 14, 24))}px`;
        panelNumTag.style.fontWeight = "800";
        panelNumTag.style.color = palette.accent;
        panelNumTag.style.opacity = "0.75";
        panelEl.appendChild(panelNumTag);
      }

      const panelSfx = panel.sfx_text || (i === 0 ? sceneSfx : "");
      if (panelSfx) {
        hasAnySfx = true;
        const sfxEl = doc.createElement("div");
        sfxEl.className = "sc-comic-sfx-stamp sc-scene-rtl";
        sfxEl.setAttribute("dir", "rtl");
        sfxEl.setAttribute("lang", "fa");
        sfxEl.textContent = panelSfx;
        sfxEl.style.position = "absolute";
        sfxEl.style.top = `${Math.round(clamp(minDim * 0.018, 10, 20))}px`;
        sfxEl.style.insetInlineEnd = `${Math.round(clamp(minDim * 0.02, 10, 22))}px`;
        sfxEl.style.zIndex = "3";
        sfxEl.style.padding = `${Math.round(clamp(minDim * 0.008, 4, 10))}px ${Math.round(clamp(minDim * 0.018, 12, 22))}px`;
        sfxEl.style.background = palette.accent;
        sfxEl.style.color = "#0b0d14";
        sfxEl.style.border = "3px solid #0b0d14";
        sfxEl.style.borderRadius = "10px";
        sfxEl.style.boxShadow = "4px 4px 0 #0b0d14";
        sfxEl.style.fontFamily = "var(--sc-font-headline)";
        sfxEl.style.fontSize = `${Math.round(clamp(minDim * 0.032, 18, 36))}px`;
        sfxEl.style.fontWeight = "900";
        sfxEl.style.transform = `rotate(${i % 2 === 0 ? -6 : 5}deg)`;
        panelEl.appendChild(sfxEl);
      }

      if (panel.caption || panel.speaker) {
        const bubble = doc.createElement("div");
        bubble.className = "sc-comic-speech-bubble sc-scene-rtl";
        bubble.setAttribute("dir", "rtl");
        bubble.setAttribute("lang", "fa");
        bubble.style.position = "relative";
        bubble.style.zIndex = "2";
        bubble.style.alignSelf = i % 2 === 0 ? "flex-start" : "flex-end";
        bubble.style.maxWidth = "92%";
        bubble.style.padding = `${Math.round(clamp(minDim * 0.016, 10, 20))}px ${Math.round(clamp(minDim * 0.024, 14, 28))}px`;
        bubble.style.background = "#ffffff";
        bubble.style.color = "#0b0d14";
        bubble.style.border = "3px solid #0b0d14";
        bubble.style.borderRadius = "18px";
        bubble.style.boxShadow = "5px 5px 0 #0b0d14";
        bubble.style.display = "flex";
        bubble.style.flexDirection = "column";
        bubble.style.gap = "6px";

        if (panel.speaker) {
          const speakerTag = doc.createElement("div");
          speakerTag.className = "sc-comic-speaker";
          speakerTag.setAttribute("dir", "rtl");
          speakerTag.setAttribute("lang", "fa");
          speakerTag.textContent = panel.speaker;
          speakerTag.style.alignSelf = "flex-start";
          speakerTag.style.padding = "2px 10px";
          speakerTag.style.borderRadius = "6px";
          speakerTag.style.background = palette.primary;
          speakerTag.style.color = "#ffffff";
          speakerTag.style.fontSize = `${Math.round(clamp(minDim * 0.022, 13, 24))}px`;
          speakerTag.style.fontWeight = "800";
          bubble.appendChild(speakerTag);
        }

        if (panel.caption) {
          const capEl = doc.createElement("div");
          capEl.className = "sc-comic-caption";
          capEl.setAttribute("dir", "rtl");
          capEl.setAttribute("lang", "fa");
          capEl.textContent = panel.caption;
          capEl.style.fontFamily = "var(--sc-font-caption)";
          capEl.style.fontSize = `${Math.round(clamp(minDim * (panels.length >= 3 ? 0.03 : 0.036), 17, 38))}px`;
          capEl.style.fontWeight = "800";
          capEl.style.lineHeight = "1.36";
          capEl.style.color = "#0b0d14";
          bubble.appendChild(capEl);
        }

        panelEl.appendChild(bubble);
      }

      stage.appendChild(panelEl);
    }

    sceneHostEl.appendChild(stage);
  } else {
    for (let i = 0; i < panels.length; i += 1) {
      const rawImgRef = panels[i].image_url.trim();
      const safeImgUrl = resolveAllowlistedComicAssetUrl(rawImgRef, allowedAssetKeys);
      if (safeImgUrl) {
        loadedImageCount += 1;
      } else if (rawImgRef) {
        rejectedImageCount += 1;
      }
      if (panels[i].sfx_text) {
        hasAnySfx = true;
      }
      panelReveals.push({
        index: i,
        opacity: 1,
        scale: 1,
        hasImage: Boolean(safeImgUrl),
      });
    }
  }

  return {
    sceneType: SCENE_ID,
    layout: layoutMode,
    panelCount: panels.length,
    loadedImageCount,
    rejectedImageCount,
    hasSfx: hasAnySfx,
    panelReveals,
  };
}
