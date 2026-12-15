/**
 * Depth Cutout Scene — 3-layer deterministic text-behind-speaker composition.
 *
 * Layer 1 (z-index: 1, `.sc-depth-bg`): theme backdrop + optional allowlisted blurred background
 *         plate with subtle Ken Burns drift (scale 1.04 -> 1.10).
 * Layer 2 (z-index: 2, `.sc-depth-text`): giant Persian RTL headline (`dir="rtl"`, `lang="fa"`)
 *         animated strictly by whole-line transform & opacity (ZERO per-character spans so
 *         Persian cursive ligatures & ZWNJ never break!).
 * Layer 3 (z-index: 3, `.sc-depth-subject`): foreground transparent PNG cutout (`cutout_url`,
 *         strictly resolved via bundle `assets` allowlist!) with breathing parallax (1.00 -> 1.04)
 *         and soft studio drop-shadow stacked ABOVE the headline.
 *
 * Zero external dependencies — pure ESM, 100% deterministic for arbitrary random-access seeking.
 */

import { evaluateSpringAt } from "../engine/spring.mjs";
import { sanitizeCssColor } from "../engine/safe_props.mjs";

export const SCENE_ID = "depth_cutout";

const DEFAULT_PALETTE = Object.freeze({
  bg: "#090f1d",
  bg_end: "#152238",
  surface: "rgba(15, 23, 42, 0.86)",
  elevated: "rgba(30, 41, 59, 0.92)",
  primary: "#38bdf8",
  accent: "#facc15",
  text: "#ffffff",
  text_muted: "#cbd5e1",
  active_ink: "#090f1d",
  border: "rgba(148, 163, 184, 0.35)",
});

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
 * Read normalized theme palette with editorial defaults.
 * @param {object | null | undefined} theme
 */
function readPalette(theme) {
  const p = theme?.palette && typeof theme.palette === "object" ? theme.palette : {};
  return {
    bg: sanitizeCssColor(p.bg, DEFAULT_PALETTE.bg),
    bg_end: sanitizeCssColor(p.bg_end, DEFAULT_PALETTE.bg_end),
    surface: sanitizeCssColor(p.surface, DEFAULT_PALETTE.surface),
    elevated: sanitizeCssColor(p.elevated, DEFAULT_PALETTE.elevated),
    primary: sanitizeCssColor(p.primary, DEFAULT_PALETTE.primary),
    accent: sanitizeCssColor(p.accent, DEFAULT_PALETTE.accent),
    text: sanitizeCssColor(p.text, DEFAULT_PALETTE.text),
    text_muted: sanitizeCssColor(p.text_muted, DEFAULT_PALETTE.text_muted),
    active_ink: sanitizeCssColor(p.active_ink, DEFAULT_PALETTE.active_ink),
    border: sanitizeCssColor(p.border, DEFAULT_PALETTE.border),
  };
}

/**
 * Resolve the strict bundle `assets` allowlist key set from `state.assets`, `state.bundleAssets`,
 * or `state.bundle.assets`. Always returns a `Set<string>` (empty if no allowlist is present)
 * so undeclared URLs can NEVER bypass allowlist enforcement.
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
 * Strictly resolve a local asset URL against the bundle `assets` allowlist.
 * Rejects `file://`, `http://`, `https://`, `data:`, `javascript:`, traversal (`..`),
 * backslashes, NUL bytes, and any asset key not declared in `allowedAssetKeys`.
 *
 * @param {unknown} rawRef
 * @param {Set<string>} allowedAssetKeys
 * @returns {string | null}
 */
export function resolveAllowlistedDepthAssetUrl(rawRef, allowedAssetKeys) {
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
 * Smooth deterministic cubic ease-in-out curve over [0, 1].
 * @param {number} progress
 * @returns {number}
 */
function easeInOut(progress) {
  const p = clamp(Number(progress || 0), 0, 1);
  return p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2;
}

/**
 * Render the 3-layer Depth Cutout (Text-Behind-Speaker) scene.
 *
 * @param {CanvasRenderingContext2D | null} ctx
 * @param {HTMLElement | null} sceneHostEl
 * @param {object} state
 * @returns {{
 *   sceneType: string,
 *   hasCutout: boolean,
 *   hasBackground: boolean,
 *   layerZIndices: { bg: number, text: number, subject: number },
 *   bgScale: number,
 *   subjectScale: number,
 *   headline: string,
 * }}
 */
export function renderScene(ctx, sceneHostEl, state) {
  clearHost(sceneHostEl);

  const width = Number(state?.width || 1080);
  const height = Number(state?.height || 1920);
  const fps = Math.max(1, Number(state?.fps || 60));
  const localTimeMs = Math.max(0, Number(state?.localTimeMs ?? state?.timeMs ?? 0));
  const durationMs = Math.max(1, Number(state?.durationMs || 4000));
  const progress = clamp(state?.progress ?? localTimeMs / durationMs, 0, 1);
  const eased = easeInOut(progress);
  const palette = readPalette(state?.theme);
  const props = state?.beat?.props && typeof state.beat.props === "object" ? state.beat.props : {};

  const allowedAssetKeys = resolveAllowedAssetKeys(state);
  const safeCutoutUrl = resolveAllowlistedDepthAssetUrl(
    props.cutout_url || props.subject_url || "",
    allowedAssetKeys,
  );
  const safeBackgroundUrl = resolveAllowlistedDepthAssetUrl(
    props.background_url || props.bg_url || "",
    allowedAssetKeys,
  );

  const headline = String(props.headline || props.title || "عمق تصویر پرشین‌کرفت").trim();
  const kicker = String(props.kicker || props.badge || props.subtitle || "").trim();
  const bgScale = 1.04 + 0.06 * eased;
  const bgShiftXPct = -1.2 + 2.4 * eased;
  const subjectScale = 1.0 + 0.04 * eased;

  // Canvas2D studio gradient plate underneath DOM depth layers (ensures seamless stage backing)
  if (ctx) {
    const grad = ctx.createLinearGradient(0, 0, width, height);
    grad.addColorStop(0, palette.bg);
    grad.addColorStop(1, palette.bg_end);
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, width, height);

    ctx.save();
    const haloRadius = Math.max(width, height) * 0.52;
    const halo = ctx.createRadialGradient(
      width * 0.5,
      height * 0.44,
      12,
      width * 0.5,
      height * 0.44,
      haloRadius,
    );
    halo.addColorStop(0, palette.primary);
    halo.addColorStop(1, "rgba(0, 0, 0, 0)");
    ctx.globalAlpha = 0.2;
    ctx.fillStyle = halo;
    ctx.fillRect(0, 0, width, height);
    ctx.restore();
  }

  if (sceneHostEl && sceneHostEl.ownerDocument) {
    const doc = sceneHostEl.ownerDocument;
    const minDim = Math.min(width, height);
    const isLandscape = width >= height;

    const stage = doc.createElement("div");
    stage.className = "sc-depth-stage";
    stage.setAttribute("dir", "rtl");
    stage.setAttribute("data-scene-type", SCENE_ID);
    stage.style.position = "absolute";
    stage.style.inset = "0";
    stage.style.overflow = "hidden";
    stage.style.isolation = "isolate";

    // Layer 1 (z-index: 1): Background plate + optional allowlisted blurred background image
    const bgLayer = doc.createElement("div");
    bgLayer.className = "sc-depth-bg";
    bgLayer.setAttribute("data-depth-layer", "bg");
    bgLayer.style.position = "absolute";
    bgLayer.style.inset = "0";
    bgLayer.style.zIndex = "1";
    bgLayer.style.overflow = "hidden";
    bgLayer.style.background = `linear-gradient(155deg, ${palette.bg} 0%, ${palette.bg_end} 100%)`;

    if (safeBackgroundUrl && safeCutoutUrl) {
      const bgImg = doc.createElement("img");
      bgImg.className = "sc-depth-bg-img";
      bgImg.setAttribute("src", safeBackgroundUrl);
      bgImg.setAttribute("alt", "background plate");
      bgImg.style.width = "100%";
      bgImg.style.height = "100%";
      bgImg.style.objectFit = "cover";
      bgImg.style.display = "block";
      // Avoid expensive full-resolution CPU CSS blur() by default (use fast opacity + scrim)
      bgImg.style.opacity = "0.78";
      if (props.allow_cpu_blur === true) {
        bgImg.style.filter = "blur(6px) brightness(0.78)";
      }
      bgImg.style.transformOrigin = "center center";
      bgImg.style.transform = `translate3d(${bgShiftXPct.toFixed(3)}%, 0, 0) scale(${bgScale.toFixed(4)})`;
      bgLayer.appendChild(bgImg);
    }

    const bgGlow = doc.createElement("div");
    bgGlow.className = "sc-depth-bg-glow";
    bgGlow.style.position = "absolute";
    bgGlow.style.inset = "0";
    bgGlow.style.opacity = "0.24";
    bgGlow.style.background = `radial-gradient(circle at 50% 42%, ${palette.primary} 0%, rgba(2, 6, 23, 0) 72%)`;
    bgLayer.appendChild(bgGlow);
    stage.appendChild(bgLayer);

    // Layer 2 (z-index: 2): Giant Persian RTL headline sitting BEHIND the foreground subject cutout
    const textSpring = evaluateSpringAt({
      from: 0,
      to: 1,
      timeSec: localTimeMs / 1000,
      stiffness: 210,
      damping: 25,
      mass: 1,
      fps: Math.min(60, fps),
    });
    const textP = clamp(textSpring.value, 0, 1.04);
    const textOpacity = clamp(textP * 1.15, 0, 1);
    const textScale = 0.92 + 0.08 * textP;
    const textYOffset = (1 - textP) * (minDim * 0.055);

    const textLayer = doc.createElement("div");
    textLayer.className = "sc-depth-text sc-scene-rtl";
    textLayer.setAttribute("data-depth-layer", "text");
    textLayer.setAttribute("dir", "rtl");
    textLayer.setAttribute("lang", "fa");
    textLayer.style.position = "absolute";
    textLayer.style.inset = "0";
    textLayer.style.zIndex = "2";
    textLayer.style.display = "flex";
    textLayer.style.flexDirection = "column";
    textLayer.style.alignItems = "center";
    textLayer.style.justifyContent = safeCutoutUrl
      ? isLandscape
        ? "center"
        : "flex-start"
      : "center";
    textLayer.style.textAlign = "center";
    textLayer.style.padding = safeCutoutUrl
      ? `${Math.round(height * (isLandscape ? 0.1 : 0.17))}px ${Math.round(width * 0.06)}px ${Math.round(height * 0.18)}px`
      : `${Math.round(height * 0.12)}px ${Math.round(width * 0.08)}px`;
    textLayer.style.gap = `${Math.round(minDim * 0.024)}px`;

    const textContainer = safeCutoutUrl ? textLayer : doc.createElement("div");
    if (!safeCutoutUrl) {
      textContainer.className = "sc-depth-fallback-card sc-scene-card sc-scene-rtl";
      textContainer.setAttribute("dir", "rtl");
      textContainer.setAttribute("lang", "fa");
      textContainer.setAttribute("data-depth-fallback", "true");
      textContainer.style.display = "flex";
      textContainer.style.flexDirection = "column";
      textContainer.style.alignItems = "center";
      textContainer.style.justifyContent = "center";
      textContainer.style.textAlign = "center";
      textContainer.style.maxWidth = isLandscape ? "78%" : "90%";
      textContainer.style.padding = `${Math.round(minDim * 0.055)}px ${Math.round(minDim * 0.065)}px`;
      textContainer.style.gap = `${Math.round(minDim * 0.024)}px`;
      textContainer.style.background = palette.surface;
      textContainer.style.borderTop = `${Math.max(6, Math.round(minDim * 0.009))}px solid ${palette.accent}`;
      textContainer.style.opacity = textOpacity.toFixed(4);
      textContainer.style.transform = `translate3d(0, ${textYOffset.toFixed(2)}px, 0) scale(${textScale.toFixed(4)})`;
      textLayer.appendChild(textContainer);
    }

    if (kicker) {
      const kickerEl = doc.createElement("div");
      kickerEl.className = "sc-depth-kicker sc-scene-badge";
      kickerEl.setAttribute("dir", "rtl");
      kickerEl.setAttribute("lang", "fa");
      kickerEl.textContent = kicker;
      kickerEl.style.fontSize = `${Math.round(clamp(minDim * 0.032, 20, 38))}px`;
      kickerEl.style.background = palette.accent;
      kickerEl.style.color = palette.active_ink;
      kickerEl.style.opacity = textOpacity.toFixed(4);
      kickerEl.style.transform = `translate3d(0, ${(textYOffset * 0.6).toFixed(2)}px, 0)`;
      textContainer.appendChild(kickerEl);
    }

    const lines = headline
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter(Boolean);
    const displayLines = lines.length > 0 ? lines : ["عمق تصویر پرشین‌کرفت"];
    const headlineSizePx = safeCutoutUrl
      ? isLandscape
        ? clamp(Math.round(minDim * 0.145), 68, 168)
        : clamp(Math.round(minDim * 0.132), 62, 148)
      : isLandscape
        ? clamp(Math.round(minDim * 0.095), 48, 108)
        : clamp(Math.round(minDim * 0.092), 46, 104);

    const headlineEl = doc.createElement("h1");
    headlineEl.className = "sc-depth-headline sc-scene-rtl";
    headlineEl.setAttribute("dir", "rtl");
    headlineEl.setAttribute("lang", "fa");
    headlineEl.style.margin = "0";
    headlineEl.style.maxWidth = "96%";
    headlineEl.style.fontFamily = "var(--sc-font-headline)";
    headlineEl.style.fontSize = `${headlineSizePx}px`;
    headlineEl.style.fontWeight = "900";
    headlineEl.style.lineHeight = "1.18";
    headlineEl.style.color = palette.text;
    headlineEl.style.textAlign = "center";
    headlineEl.style.textShadow = `0 12px 38px rgba(2, 6, 23, 0.65)`;
    headlineEl.style.isolation = "isolate";

    if (displayLines.length === 1) {
      // Single intact whole-line text node — NEVER split Persian strings into per-character spans!
      headlineEl.textContent = displayLines[0];
      headlineEl.style.opacity = textOpacity.toFixed(4);
      headlineEl.style.transform = `translate3d(0, ${textYOffset.toFixed(2)}px, 0) scale(${textScale.toFixed(4)})`;
    } else {
      for (let i = 0; i < displayLines.length; i += 1) {
        const lineSpring = evaluateSpringAt({
          from: 0,
          to: 1,
          timeSec: Math.max(0, (localTimeMs - i * 90) / 1000),
          stiffness: 210,
          damping: 25,
          mass: 1,
          fps: Math.min(60, fps),
        });
        const lp = clamp(lineSpring.value, 0, 1.04);
        const lineEl = doc.createElement("div");
        lineEl.className = "sc-depth-headline-line";
        lineEl.setAttribute("dir", "rtl");
        lineEl.setAttribute("lang", "fa");
        lineEl.textContent = displayLines[i];
        lineEl.style.display = "block";
        lineEl.style.isolation = "isolate";
        lineEl.style.opacity = clamp(lp * 1.15, 0, 1).toFixed(4);
        lineEl.style.transform = `translate3d(0, ${((1 - lp) * (minDim * 0.045)).toFixed(2)}px, 0) scale(${(0.92 + 0.08 * lp).toFixed(4)})`;
        headlineEl.appendChild(lineEl);
      }
    }
    textContainer.appendChild(headlineEl);
    stage.appendChild(textLayer);

    // Layer 3 (z-index: 3): Foreground subject cutout PNG sitting ABOVE the giant headline
    const subjectLayer = doc.createElement("div");
    subjectLayer.className = "sc-depth-subject";
    subjectLayer.setAttribute("data-depth-layer", "subject");
    subjectLayer.style.position = "absolute";
    subjectLayer.style.inset = "0";
    subjectLayer.style.zIndex = "3";
    subjectLayer.style.display = "flex";
    subjectLayer.style.alignItems = "flex-end";
    subjectLayer.style.justifyContent = "center";
    subjectLayer.style.pointerEvents = "none";
    subjectLayer.style.overflow = "hidden";

    if (safeCutoutUrl) {
      const subjectSpring = evaluateSpringAt({
        from: 0,
        to: 1,
        timeSec: localTimeMs / 1000,
        stiffness: 180,
        damping: 24,
        mass: 1,
        fps: Math.min(60, fps),
      });
      const sp = clamp(subjectSpring.value, 0, 1);
      const liftY = (1 - sp) * 28 - 6 * Math.sin(progress * Math.PI);

      const cutoutImg = doc.createElement("img");
      cutoutImg.className = "sc-depth-cutout-img";
      cutoutImg.setAttribute("src", safeCutoutUrl);
      cutoutImg.setAttribute("alt", headline || "speaker cutout");
      cutoutImg.style.position = "relative";
      cutoutImg.style.zIndex = "1";
      cutoutImg.style.display = "block";
      cutoutImg.style.maxWidth = isLandscape ? "68%" : "94%";
      cutoutImg.style.maxHeight = isLandscape ? "92%" : "82%";
      cutoutImg.style.width = "auto";
      cutoutImg.style.height = "auto";
      cutoutImg.style.objectFit = "contain";
      cutoutImg.style.objectPosition = "bottom center";
      cutoutImg.style.transformOrigin = "bottom center";
      cutoutImg.style.transform = `translate3d(0, ${liftY.toFixed(2)}px, 0) scale(${subjectScale.toFixed(4)})`;
      // Avoid CPU-heavy full-stage CSS filter shadows; use fast grounded floor scrim instead
      const contactScrim = doc.createElement("div");
      contactScrim.className = "sc-depth-contact-scrim";
      contactScrim.style.position = "absolute";
      contactScrim.style.left = "15%";
      contactScrim.style.right = "15%";
      contactScrim.style.bottom = "0";
      contactScrim.style.height = "12%";
      contactScrim.style.pointerEvents = "none";
      contactScrim.style.background =
        "radial-gradient(ellipse at 50% 95%, rgba(2, 6, 23, 0.52) 0%, rgba(2, 6, 23, 0) 72%)";
      subjectLayer.appendChild(contactScrim);
      subjectLayer.appendChild(cutoutImg);
    }

    stage.appendChild(subjectLayer);
    sceneHostEl.appendChild(stage);
  }

  return {
    sceneType: SCENE_ID,
    hasCutout: Boolean(safeCutoutUrl),
    hasBackground: Boolean(safeBackgroundUrl && safeCutoutUrl),
    layerZIndices: { bg: 1, text: 2, subject: 3 },
    bgScale: Number(bgScale.toFixed(4)),
    subjectScale: Number(subjectScale.toFixed(4)),
    headline,
  };
}
