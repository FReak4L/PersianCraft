/**
 * Photo Ken Burns Scene — deterministic pan/zoom over whitelisted media or rich procedural backdrop,
 * paired with optional editorial vignette and RTL Persian lower-third card.
 */

import { evaluateSpringAt } from "../engine/spring.mjs";
import { sanitizeCssColor } from "../engine/safe_props.mjs";

const DEFAULT_PALETTE = Object.freeze({
  bg: "#0b1220",
  bg_end: "#162033",
  surface: "rgba(15, 23, 42, 0.84)",
  primary: "#38bdf8",
  accent: "#facc15",
  text: "#ffffff",
  text_muted: "#cbd5e1",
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
 * Clear a DOM element safely without raw HTML injection.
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
 * Resolve the normalized declared asset key set from `state.bundleAssets` or `state.bundle.assets`.
 * Returns `null` only when no bundle assets allowlist was supplied (standalone unit tests).
 *
 * @param {object | null | undefined} state
 * @returns {Set<string> | null}
 */
function resolveDeclaredAssetKeys(state) {
  let rawAssets = undefined;
  if (state && Object.prototype.hasOwnProperty.call(state, "bundleAssets")) {
    rawAssets = state.bundleAssets;
  } else if (
    state?.bundle &&
    typeof state.bundle === "object" &&
    Object.prototype.hasOwnProperty.call(state.bundle, "assets")
  ) {
    rawAssets = state.bundle.assets;
  }

  if (rawAssets === undefined || rawAssets === null) {
    return null;
  }

  /** @type {Set<string>} */
  const keys = new Set();
  const addKey = (rawKey) => {
    if (typeof rawKey !== "string") {
      return;
    }
    const stripped = rawKey.trim().replace(/^\/+/, "");
    if (!stripped) {
      return;
    }
    keys.add(stripped);
    try {
      keys.add(decodeURIComponent(stripped).replace(/^\/+/, ""));
    } catch {
      // Ignore malformed URI sequences in allowlist key normalization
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
 * Strictly sanitize local asset URLs to `/assets/...` (reject traversal, `file://`, `javascript:`)
 * and verify key membership against `declaredAssetKeys` when a bundle asset allowlist is present.
 * @param {unknown} rawRef
 * @param {Set<string> | null} [declaredAssetKeys=null]
 * @returns {string | null}
 */
export function sanitizeSceneAssetUrl(rawRef, declaredAssetKeys = null) {
  if (typeof rawRef !== "string") {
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
    lower.startsWith("https:")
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

  if (declaredAssetKeys !== null) {
    if (!declaredAssetKeys.has(decodedKey) && !declaredAssetKeys.has(rawKey)) {
      return null;
    }
  } else if (!trimmed.startsWith("/assets/")) {
    return null;
  }

  return normalizedUrl;
}

/**
 * Compute deterministic Ken Burns camera transform for a motion preset at progress `p` in [0, 1].
 *
 * @param {string} motionPreset
 * @param {number} progress
 * @returns {{ scale: number, translateXPct: number, translateYPct: number }}
 */
export function evaluateKenBurnsTransform(motionPreset, progress) {
  const p = clamp(Number(progress || 0), 0, 1);
  // Gentle cubic ease-in-out curve for cinematic drift
  const eased = p < 0.5 ? 2 * p * p : 1 - Math.pow(-2 * p + 2, 2) / 2;

  switch (String(motionPreset || "ken_burns_in").toLowerCase()) {
    case "ken_burns_out":
      return {
        scale: 1.16 - 0.14 * eased,
        translateXPct: 2.0 - 4.0 * eased,
        translateYPct: -1.5 + 3.0 * eased,
      };
    case "pan_rtl":
      return {
        scale: 1.12,
        translateXPct: -4.5 + 9.0 * eased,
        translateYPct: 0,
      };
    case "slow_push":
      return {
        scale: 1.0 + 0.08 * eased,
        translateXPct: 0,
        translateYPct: 1.5 - 3.0 * eased,
      };
    case "ken_burns_in":
    default:
      return {
        scale: 1.02 + 0.14 * eased,
        translateXPct: -2.0 + 4.0 * eased,
        translateYPct: 1.5 - 3.0 * eased,
      };
  }
}

/**
 * Read normalized theme palette.
 * @param {object | null | undefined} theme
 */
function readPalette(theme) {
  const p = theme?.palette && typeof theme.palette === "object" ? theme.palette : {};
  return {
    bg: sanitizeCssColor(p.bg, DEFAULT_PALETTE.bg),
    bg_end: sanitizeCssColor(p.bg_end, DEFAULT_PALETTE.bg_end),
    surface: sanitizeCssColor(p.surface, DEFAULT_PALETTE.surface),
    primary: sanitizeCssColor(p.primary, DEFAULT_PALETTE.primary),
    accent: sanitizeCssColor(p.accent, DEFAULT_PALETTE.accent),
    text: sanitizeCssColor(p.text, DEFAULT_PALETTE.text),
    text_muted: sanitizeCssColor(p.text_muted, DEFAULT_PALETTE.text_muted),
    border: sanitizeCssColor(p.border, DEFAULT_PALETTE.border),
  };
}

/**
 * Render the deterministic Photo Ken Burns scene.
 *
 * @param {CanvasRenderingContext2D | null} ctx
 * @param {HTMLElement | null} sceneHostEl
 * @param {object} state
 * @returns {{ sceneType: string, motion: string, hasImage: boolean, camera: object }}
 */
export function renderScene(ctx, sceneHostEl, state) {
  clearHost(sceneHostEl);

  const width = Number(state?.width || 1080);
  const height = Number(state?.height || 1920);
  const fps = Math.max(1, Number(state?.fps || 60));
  const localTimeMs = Math.max(0, Number(state?.localTimeMs ?? state?.timeMs ?? 0));
  const durationMs = Math.max(1, Number(state?.durationMs || 4000));
  const progress = clamp(state?.progress ?? localTimeMs / durationMs, 0, 1);
  const palette = readPalette(state?.theme);
  const props = state?.beat?.props && typeof state.beat.props === "object" ? state.beat.props : {};

  const motion = String(props.motion || props.camera_motion || "ken_burns_in");
  const camera = evaluateKenBurnsTransform(motion, progress);
  const declaredAssetKeys = resolveDeclaredAssetKeys(state);
  const safeImageUrl = sanitizeSceneAssetUrl(
    props.image_url || props.asset_ref || "",
    declaredAssetKeys,
  );
  const showVignette = props.vignette !== false;
  const title = String(props.title || props.headline || "");
  const subtitle = String(props.subtitle || props.caption || "");
  const credit = String(props.source_credit || props.credit || "");

  // 1. Rich procedural themed backdrop on Canvas2D (visible when no image is supplied or while framing)
  if (ctx) {
    ctx.save();
    ctx.translate(width * 0.5, height * 0.5);
    ctx.scale(camera.scale, camera.scale);
    ctx.translate(
      -width * 0.5 + (camera.translateXPct / 100) * width,
      -height * 0.5 + (camera.translateYPct / 100) * height,
    );

    const bgGrad = ctx.createLinearGradient(0, 0, width, height);
    bgGrad.addColorStop(0, palette.bg);
    bgGrad.addColorStop(0.55, palette.bg_end);
    bgGrad.addColorStop(1, palette.bg);
    ctx.fillStyle = bgGrad;
    ctx.fillRect(-width * 0.2, -height * 0.2, width * 1.4, height * 1.4);

    // Procedural studio lighting orbs for editorial depth when image_url is absent
    const orbs = [
      { x: width * 0.25, y: height * 0.3, r: Math.min(width, height) * 0.42, color: palette.primary, alpha: 0.22 },
      { x: width * 0.78, y: height * 0.62, r: Math.min(width, height) * 0.36, color: palette.accent, alpha: 0.16 },
      { x: width * 0.52, y: height * 0.48, r: Math.min(width, height) * 0.28, color: palette.primary, alpha: 0.12 },
    ];
    for (const orb of orbs) {
      const rg = ctx.createRadialGradient(orb.x, orb.y, 8, orb.x, orb.y, orb.r);
      rg.addColorStop(0, orb.color);
      rg.addColorStop(1, "rgba(0, 0, 0, 0)");
      ctx.save();
      ctx.globalAlpha = orb.alpha;
      ctx.fillStyle = rg;
      ctx.beginPath();
      ctx.arc(orb.x, orb.y, orb.r, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();
    }

    // Subtle geometric horizon frame lines
    ctx.save();
    ctx.strokeStyle = palette.text;
    ctx.globalAlpha = 0.08;
    ctx.lineWidth = Math.max(1.5, Math.min(width, height) * 0.002);
    const pad = Math.min(width, height) * 0.08;
    ctx.strokeRect(pad, pad, width - pad * 2, height - pad * 2);
    ctx.restore();

    ctx.restore();

    if (showVignette) {
      const vig = ctx.createRadialGradient(
        width * 0.5,
        height * 0.5,
        Math.min(width, height) * 0.25,
        width * 0.5,
        height * 0.5,
        Math.max(width, height) * 0.72,
      );
      vig.addColorStop(0, "rgba(0, 0, 0, 0)");
      vig.addColorStop(1, "rgba(2, 6, 23, 0.58)");
      ctx.fillStyle = vig;
      ctx.fillRect(0, 0, width, height);
    }
  }

  // 2. DOM media container (when safeImageUrl exists) + optional vignette + RTL editorial lower-third
  if (sceneHostEl && sceneHostEl.ownerDocument) {
    const doc = sceneHostEl.ownerDocument;
    const minDim = Math.min(width, height);

    if (safeImageUrl) {
      const mediaWrap = doc.createElement("div");
      mediaWrap.style.position = "absolute";
      mediaWrap.style.inset = "0";
      mediaWrap.style.overflow = "hidden";

      const img = doc.createElement("img");
      img.setAttribute("src", safeImageUrl);
      img.setAttribute("alt", title || "scene media");
      img.style.width = "100%";
      img.style.height = "100%";
      img.style.objectFit = "cover";
      img.style.display = "block";
      img.style.transformOrigin = "center center";
      img.style.transform = `translate3d(${camera.translateXPct.toFixed(3)}%, ${camera.translateYPct.toFixed(3)}%, 0) scale(${camera.scale.toFixed(4)})`;

      mediaWrap.appendChild(img);
      sceneHostEl.appendChild(mediaWrap);

      if (showVignette) {
        const vigEl = doc.createElement("div");
        vigEl.className = "sc-scene-vignette";
        sceneHostEl.appendChild(vigEl);
      }
    }

    if (title || subtitle || credit) {
      const ltSpring = evaluateSpringAt({
        from: 0,
        to: 1,
        timeSec: Math.max(0, (localTimeMs - 120) / 1000),
        stiffness: 200,
        damping: 26,
        fps: Math.min(60, fps),
      });
      const p = clamp(ltSpring.value, 0, 1);

      const card = doc.createElement("div");
      card.className = "sc-scene-card sc-scene-rtl";
      card.setAttribute("dir", "rtl");
      card.setAttribute("data-scene-type", "photo_kenburns");
      card.style.position = "absolute";
      card.style.insetInlineStart = `${Math.round(width * 0.06)}px`;
      card.style.insetInlineEnd = `${Math.round(width * 0.06)}px`;
      card.style.bottom = `${Math.round(height * (width >= height ? 0.1 : 0.16))}px`;
      card.style.padding = `${Math.round(minDim * 0.026)}px ${Math.round(minDim * 0.036)}px`;
      card.style.borderInlineStart = `${Math.max(5, Math.round(minDim * 0.008))}px solid ${palette.accent}`;
      card.style.background = palette.surface;
      card.style.opacity = p.toFixed(4);
      card.style.transform = `translate3d(${((1 - p) * 36).toFixed(2)}px, 0, 0)`;

      if (title) {
        const titleEl = doc.createElement("div");
        titleEl.textContent = title;
        titleEl.style.fontFamily = "var(--sc-font-headline)";
        titleEl.style.fontSize = `${Math.round(clamp(minDim * 0.048, 28, 56))}px`;
        titleEl.style.fontWeight = "800";
        titleEl.style.lineHeight = "1.28";
        titleEl.style.color = palette.text;
        card.appendChild(titleEl);
      }

      if (subtitle) {
        const subEl = doc.createElement("div");
        subEl.textContent = subtitle;
        subEl.style.marginTop = `${Math.round(minDim * 0.01)}px`;
        subEl.style.fontSize = `${Math.round(clamp(minDim * 0.03, 20, 34))}px`;
        subEl.style.lineHeight = "1.4";
        subEl.style.color = palette.text_muted;
        card.appendChild(subEl);
      }

      if (credit) {
        const creditEl = doc.createElement("div");
        creditEl.textContent = credit;
        creditEl.style.marginTop = `${Math.round(minDim * 0.008)}px`;
        creditEl.style.fontSize = `${Math.round(clamp(minDim * 0.022, 14, 24))}px`;
        creditEl.style.color = palette.primary;
        card.appendChild(creditEl);
      }

      sceneHostEl.appendChild(card);
    }
  }

  return {
    sceneType: "photo_kenburns",
    motion,
    hasImage: Boolean(safeImageUrl),
    camera,
  };
}
