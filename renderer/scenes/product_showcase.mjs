/**
 * Product Showcase Scene — Clean studio hero product showcase with Canvas2D radial spotlight pedestal,
 * deterministic floating motion, strict bundle `assets` allowlist image loading (falling back to a
 * sleek typographic monolith card with zero `<img>` tags), staggered Persian RTL feature spec pills,
 * price/discount badge, product headline, and CTA ribbon.
 *
 * Zero external dependencies — pure ESM, 100% deterministic for arbitrary random-access seeking.
 */

import { evaluateSpringAt } from "../engine/spring.mjs";

export const SCENE_ID = "product_showcase";

const MAX_SPECS = 4;

const DEFAULT_PALETTE = Object.freeze({
  bg: "#f7f4ee",
  bg_end: "#ebe5d8",
  surface: "rgba(255, 255, 255, 0.92)",
  elevated: "rgba(241, 237, 229, 0.96)",
  primary: "#e11d48",
  accent: "#0f172a",
  text: "#111111",
  text_muted: "#475569",
  active_ink: "#ffffff",
  border: "rgba(15, 23, 42, 0.16)",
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
  if (typeof val !== "string") {
    return false;
  }
  const trimmed = val.trim();
  return Boolean(trimmed) && !CSS_GRADIENT_RE.test(trimmed);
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
 * or `state.bundle.assets`. Always fails closed (empty Set) when no allowlist is present.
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
 * Strictly resolve a local product image URL against the bundle `assets` allowlist.
 * Rejects `file://`, `http://`, `https://`, `data:`, `javascript:`, `blob:`, traversal (`..`),
 * backslashes, NUL bytes, and undeclared asset keys.
 *
 * @param {unknown} rawRef
 * @param {Set<string>} allowedAssetKeys
 * @returns {string | null}
 */
export function resolveAllowlistedProductAssetUrl(rawRef, allowedAssetKeys) {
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
 * Normalize up to 4 feature specification pills from `props.specs` or `props.features`.
 * @param {object} props
 * @returns {Array<{ label: string, value: string }>}
 */
function resolveSpecs(props) {
  const rawList = Array.isArray(props.specs)
    ? props.specs
    : Array.isArray(props.features)
      ? props.features
      : [];

  /** @type {Array<{ label: string, value: string }>} */
  const out = [];
  for (const item of rawList.slice(0, MAX_SPECS)) {
    if (typeof item === "string") {
      const text = item.trim();
      if (text) {
        out.push({ label: text, value: "" });
      }
    } else if (item && typeof item === "object") {
      const label = String(item.label || item.title || item.name || "").trim();
      const value = String(item.value || item.detail || "").trim();
      if (label || value) {
        out.push({ label: label || value, value: label ? value : "" });
      }
    }
  }
  return out;
}

/**
 * Paint studio radial spotlight pedestal and floating floor shadow onto Canvas2D.
 * @param {CanvasRenderingContext2D} ctx
 * @param {number} width
 * @param {number} height
 * @param {object} palette
 * @param {boolean} isLandscape
 * @param {number} floatPhase
 */
function paintStudioPedestal(ctx, width, height, palette, isLandscape, floatPhase) {
  const bgGrad = ctx.createLinearGradient(0, 0, width, height);
  bgGrad.addColorStop(0, palette.bg);
  bgGrad.addColorStop(1, palette.bg_end);
  ctx.fillStyle = bgGrad;
  ctx.fillRect(0, 0, width, height);

  const pedX = isLandscape ? width * 0.3 : width * 0.5;
  const pedY = isLandscape ? height * 0.54 : height * 0.44;
  const minDim = Math.min(width, height);

  // Radial studio spotlight cone
  ctx.save();
  const spotR = Math.max(width, height) * 0.48;
  const spot = ctx.createRadialGradient(pedX, pedY * 0.85, 16, pedX, pedY, spotR);
  spot.addColorStop(0, palette.primary);
  spot.addColorStop(1, "rgba(0, 0, 0, 0)");
  ctx.globalAlpha = 0.2;
  ctx.fillStyle = spot;
  ctx.fillRect(0, 0, width, height);
  ctx.restore();

  // Studio pedestal ring & responsive floor shadow
  const shadowScale = 1 - 0.08 * floatPhase;
  const ringRx = minDim * (isLandscape ? 0.24 : 0.31);
  const ringRy = minDim * (isLandscape ? 0.055 : 0.068);
  const floorY = isLandscape ? height * 0.74 : height * 0.56;

  ctx.save();
  ctx.fillStyle = "rgba(2, 6, 23, 0.22)";
  ctx.beginPath();
  ctx.ellipse(pedX, floorY, ringRx * 0.74 * shadowScale, ringRy * 0.65 * shadowScale, 0, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  ctx.save();
  ctx.strokeStyle = palette.primary;
  ctx.globalAlpha = 0.38;
  ctx.lineWidth = Math.max(2, Math.round(minDim * 0.004));
  ctx.beginPath();
  ctx.ellipse(pedX, floorY, ringRx, ringRy, 0, 0, Math.PI * 2);
  ctx.stroke();

  ctx.strokeStyle = palette.accent;
  ctx.globalAlpha = 0.24;
  ctx.lineWidth = Math.max(1.5, Math.round(minDim * 0.0025));
  ctx.beginPath();
  ctx.ellipse(pedX, floorY + ringRy * 0.22, ringRx * 1.14, ringRy * 1.12, 0, 0, Math.PI * 2);
  ctx.stroke();
  ctx.restore();
}

/**
 * Render the Product Showcase scene deterministically onto Canvas2D + DOM host.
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

  const rawProductRef = String(props.product_url || props.image_url || "").trim();
  const safeProductUrl = resolveAllowlistedProductAssetUrl(rawProductRef, allowedAssetKeys);
  const headline = String(props.headline || props.title || "معرفی محصول ویژه").trim();
  const subtitle = String(props.subtitle || props.tagline || "").trim();
  const price = String(props.price || "").trim();
  const badge = String(props.badge || props.discount_badge || "").trim();
  const cta = String(props.cta || "").trim();
  const specs = resolveSpecs(props);

  const aspect = width / Math.max(1, height);
  const isLandscape = aspect > 1.15;
  const isTall = aspect < 0.72;
  const minDim = Math.min(width, height);

  const heroSpring = evaluateSpringAt({
    from: 0,
    to: 1,
    timeSec: localTimeMs / 1000,
    stiffness: 195,
    damping: 23,
    mass: 1,
    fps: Math.min(60, fps),
  });
  const heroP = clamp(heroSpring.value, 0, 1.04);
  const floatWave = Math.sin(progress * Math.PI * 2);
  const floatY = (1 - clamp(heroP, 0, 1)) * 28 - floatWave * (minDim * 0.012);
  const heroScale = 0.94 + 0.06 * clamp(heroP, 0, 1) + 0.018 * Math.sin(progress * Math.PI);

  if (ctx) {
    paintStudioPedestal(ctx, width, height, palette, isLandscape, floatWave);
  }

  if (sceneHostEl && sceneHostEl.ownerDocument) {
    const doc = sceneHostEl.ownerDocument;

    const stage = doc.createElement("div");
    stage.className = "sc-product-stage sc-scene-rtl";
    stage.setAttribute("dir", "rtl");
    stage.setAttribute("lang", "fa");
    stage.setAttribute("data-scene-type", SCENE_ID);
    stage.setAttribute("data-product-layout", isLandscape ? "split_studio" : "vertical_pedestal");
    stage.style.position = "absolute";
    stage.style.inset = "0";
    stage.style.display = "flex";
    stage.style.flexDirection = isLandscape ? "row-reverse" : "column";
    stage.style.alignItems = "center";
    stage.style.justifyContent = isLandscape ? "space-between" : "space-between";
    stage.style.paddingTop = `${Math.round(height * (isTall ? 0.09 : 0.06))}px`;
    stage.style.paddingBottom = `${Math.round(height * (isTall ? 0.16 : 0.07))}px`;
    stage.style.paddingLeft = `${Math.round(width * 0.06)}px`;
    stage.style.paddingRight = `${Math.round(width * 0.06)}px`;
    stage.style.gap = `${Math.round(minDim * 0.03)}px`;

    // Hero visual showcase pedestal container
    const heroBox = doc.createElement("div");
    heroBox.className = "sc-product-hero-box";
    heroBox.setAttribute("data-has-product-image", safeProductUrl ? "true" : "false");
    heroBox.style.flex = isLandscape ? "0 0 46%" : "1 1 auto";
    heroBox.style.width = isLandscape ? "46%" : "100%";
    heroBox.style.maxHeight = isLandscape ? "82%" : "46%";
    heroBox.style.display = "flex";
    heroBox.style.alignItems = "center";
    heroBox.style.justifyContent = "center";
    heroBox.style.position = "relative";

    if (safeProductUrl) {
      const img = doc.createElement("img");
      img.className = "sc-product-hero-img";
      img.setAttribute("src", safeProductUrl);
      img.setAttribute("alt", headline || "product showcase");
      img.style.display = "block";
      img.style.maxWidth = "92%";
      img.style.maxHeight = "92%";
      img.style.width = "auto";
      img.style.height = "auto";
      img.style.objectFit = "contain";
      img.style.transformOrigin = "center center";
      img.style.transform = `translate3d(0, ${floatY.toFixed(2)}px, 0) scale(${heroScale.toFixed(4)})`;
      img.style.filter = "drop-shadow(0 24px 44px rgba(2, 6, 23, 0.36))";
      heroBox.appendChild(img);
    } else {
      // Sleek typographic monolith card fallback (ZERO <img> tags!)
      const monolith = doc.createElement("div");
      monolith.className = "sc-product-monolith sc-scene-card sc-scene-rtl";
      monolith.setAttribute("dir", "rtl");
      monolith.setAttribute("lang", "fa");
      monolith.setAttribute("data-product-fallback", "true");
      monolith.style.width = isLandscape ? "88%" : "82%";
      monolith.style.maxWidth = `${Math.round(minDim * 0.72)}px`;
      monolith.style.padding = `${Math.round(minDim * 0.048)}px ${Math.round(minDim * 0.044)}px`;
      monolith.style.background = palette.surface;
      monolith.style.border = `2px solid ${palette.border}`;
      monolith.style.borderTop = `${Math.max(6, Math.round(minDim * 0.01))}px solid ${palette.primary}`;
      monolith.style.borderRadius = `${Math.round(clamp(minDim * 0.028, 16, 30))}px`;
      monolith.style.display = "flex";
      monolith.style.flexDirection = "column";
      monolith.style.alignItems = "center";
      monolith.style.justifyContent = "center";
      monolith.style.textAlign = "center";
      monolith.style.gap = `${Math.round(minDim * 0.016)}px`;
      monolith.style.transform = `translate3d(0, ${floatY.toFixed(2)}px, 0) scale(${heroScale.toFixed(4)})`;

      if (badge) {
        const monoAccent = doc.createElement("div");
        monoAccent.className = "sc-product-monolith-kicker";
        monoAccent.setAttribute("dir", "rtl");
        monoAccent.setAttribute("lang", "fa");
        monoAccent.textContent = badge;
        monoAccent.style.padding = "4px 16px";
        monoAccent.style.borderRadius = "999px";
        monoAccent.style.background = palette.primary;
        monoAccent.style.color = "#ffffff";
        monoAccent.style.fontSize = `${Math.round(clamp(minDim * 0.024, 14, 26))}px`;
        monoAccent.style.fontWeight = "800";
        monolith.appendChild(monoAccent);
      }

      const monoTitle = doc.createElement("div");
      monoTitle.className = "sc-product-monolith-title";
      monoTitle.setAttribute("dir", "rtl");
      monoTitle.setAttribute("lang", "fa");
      monoTitle.textContent = headline;
      monoTitle.style.fontFamily = "var(--sc-font-headline)";
      monoTitle.style.fontSize = `${Math.round(clamp(minDim * 0.056, 28, 62))}px`;
      monoTitle.style.fontWeight = "900";
      monoTitle.style.lineHeight = "1.22";
      monoTitle.style.color = palette.text;
      monolith.appendChild(monoTitle);

      if (subtitle) {
        const monoSub = doc.createElement("div");
        monoSub.className = "sc-product-monolith-sub";
        monoSub.setAttribute("dir", "rtl");
        monoSub.setAttribute("lang", "fa");
        monoSub.textContent = subtitle;
        monoSub.style.fontSize = `${Math.round(clamp(minDim * 0.028, 16, 30))}px`;
        monoSub.style.color = palette.text_muted;
        monoSub.style.lineHeight = "1.4";
        monolith.appendChild(monoSub);
      }

      heroBox.appendChild(monolith);
    }

    // Details column (RTL badge + price + headline + staggered spec pills + CTA ribbon)
    const infoCol = doc.createElement("div");
    infoCol.className = "sc-product-info sc-scene-rtl";
    infoCol.setAttribute("dir", "rtl");
    infoCol.setAttribute("lang", "fa");
    infoCol.style.flex = isLandscape ? "0 0 50%" : "0 0 auto";
    infoCol.style.width = isLandscape ? "50%" : "100%";
    infoCol.style.display = "flex";
    infoCol.style.flexDirection = "column";
    infoCol.style.alignItems = isLandscape ? "flex-start" : "center";
    infoCol.style.textAlign = isLandscape ? "right" : "center";
    infoCol.style.gap = `${Math.round(minDim * 0.02)}px`;

    // Top badge & price row
    if (badge || price) {
      const badgeRow = doc.createElement("div");
      badgeRow.className = "sc-product-price-row";
      badgeRow.setAttribute("dir", "rtl");
      badgeRow.style.display = "flex";
      badgeRow.style.flexWrap = "wrap";
      badgeRow.style.alignItems = "center";
      badgeRow.style.justifyContent = isLandscape ? "flex-start" : "center";
      badgeRow.style.gap = `${Math.round(clamp(minDim * 0.015, 8, 18))}px`;

      if (badge) {
        const badgeEl = doc.createElement("div");
        badgeEl.className = "sc-product-discount-badge sc-scene-badge";
        badgeEl.setAttribute("dir", "rtl");
        badgeEl.setAttribute("lang", "fa");
        badgeEl.textContent = badge;
        badgeEl.style.background = palette.primary;
        badgeEl.style.color = "#ffffff";
        badgeEl.style.fontSize = `${Math.round(clamp(minDim * 0.026, 15, 28))}px`;
        badgeRow.appendChild(badgeEl);
      }

      if (price) {
        const priceEl = doc.createElement("div");
        priceEl.className = "sc-product-price-badge";
        priceEl.setAttribute("dir", "rtl");
        priceEl.setAttribute("lang", "fa");
        priceEl.textContent = price;
        priceEl.style.padding = "8px 20px";
        priceEl.style.borderRadius = "999px";
        priceEl.style.background = palette.surface;
        priceEl.style.border = `2px solid ${palette.primary}`;
        priceEl.style.color = palette.text;
        priceEl.style.fontFamily = "var(--sc-font-headline)";
        priceEl.style.fontSize = `${Math.round(clamp(minDim * 0.032, 18, 36))}px`;
        priceEl.style.fontWeight = "800";
        badgeRow.appendChild(priceEl);
      }

      infoCol.appendChild(badgeRow);
    }

    // Main product headline (shown in infoCol whenever product image exists or landscape)
    if (safeProductUrl || isLandscape) {
      const titleEl = doc.createElement("h1");
      titleEl.className = "sc-product-headline sc-scene-rtl";
      titleEl.setAttribute("dir", "rtl");
      titleEl.setAttribute("lang", "fa");
      titleEl.textContent = headline;
      titleEl.style.margin = "0";
      titleEl.style.fontFamily = "var(--sc-font-headline)";
      titleEl.style.fontSize = `${Math.round(clamp(minDim * (isLandscape ? 0.062 : 0.058), 28, 66))}px`;
      titleEl.style.fontWeight = "900";
      titleEl.style.lineHeight = "1.22";
      titleEl.style.color = palette.text;
      infoCol.appendChild(titleEl);
    }

    // Staggered Persian RTL feature spec pills (up to 4)
    if (specs.length > 0) {
      const specsGrid = doc.createElement("div");
      specsGrid.className = "sc-product-specs";
      specsGrid.setAttribute("dir", "rtl");
      specsGrid.setAttribute("lang", "fa");
      specsGrid.style.width = "100%";
      specsGrid.style.display = "grid";
      specsGrid.style.gridTemplateColumns =
        specs.length >= 2 ? "repeat(2, minmax(0, 1fr))" : "1fr";
      specsGrid.style.gap = `${Math.round(clamp(minDim * 0.016, 10, 20))}px`;

      for (let i = 0; i < specs.length; i += 1) {
        const spec = specs[i];
        const delayMs = ((i + 1) / (specs.length + 2)) * durationMs * 0.55;
        const specElapsed = Math.max(0, localTimeMs - delayMs);
        const sp = evaluateSpringAt({
          from: 0,
          to: 1,
          timeSec: specElapsed / 1000,
          stiffness: 230,
          damping: 24,
          mass: 1,
          fps: Math.min(60, fps),
        });
        const pillP = clamp(sp.value, 0, 1);

        const pill = doc.createElement("div");
        pill.className = "sc-product-spec-pill sc-scene-card sc-scene-rtl";
        pill.setAttribute("dir", "rtl");
        pill.setAttribute("lang", "fa");
        pill.setAttribute("data-spec-index", String(i));
        pill.style.padding = `${Math.round(clamp(minDim * 0.015, 10, 18))}px ${Math.round(clamp(minDim * 0.02, 12, 24))}px`;
        pill.style.background = palette.surface;
        pill.style.border = `1.5px solid ${palette.border}`;
        pill.style.borderInlineStart = `5px solid ${palette.primary}`;
        pill.style.display = "flex";
        pill.style.flexDirection = "column";
        pill.style.gap = "4px";
        pill.style.opacity = clamp(pillP * 1.15, 0, 1).toFixed(4);
        pill.style.transform = `translate3d(${((1 - pillP) * 24).toFixed(2)}px, 0, 0)`;

        const labelEl = doc.createElement("div");
        labelEl.className = "sc-product-spec-label";
        labelEl.setAttribute("dir", "rtl");
        labelEl.setAttribute("lang", "fa");
        labelEl.textContent = spec.label;
        labelEl.style.fontSize = `${Math.round(clamp(minDim * 0.027, 15, 30))}px`;
        labelEl.style.fontWeight = "800";
        labelEl.style.color = palette.text;
        labelEl.style.lineHeight = "1.32";
        pill.appendChild(labelEl);

        if (spec.value) {
          const valEl = doc.createElement("div");
          valEl.className = "sc-product-spec-value";
          valEl.setAttribute("dir", "rtl");
          valEl.setAttribute("lang", "fa");
          valEl.textContent = spec.value;
          valEl.style.fontSize = `${Math.round(clamp(minDim * 0.023, 13, 24))}px`;
          valEl.style.color = palette.text_muted;
          valEl.style.lineHeight = "1.3";
          pill.appendChild(valEl);
        }

        specsGrid.appendChild(pill);
      }

      infoCol.appendChild(specsGrid);
    }

    // CTA Ribbon
    if (cta) {
      const ctaSpring = evaluateSpringAt({
        from: 0,
        to: 1,
        timeSec: Math.max(0, (localTimeMs - durationMs * 0.22) / 1000),
        stiffness: 210,
        damping: 22,
        mass: 1,
        fps: Math.min(60, fps),
      });
      const ctaP = clamp(ctaSpring.value, 0, 1);

      const ctaEl = doc.createElement("div");
      ctaEl.className = "sc-product-cta-ribbon sc-scene-rtl";
      ctaEl.setAttribute("dir", "rtl");
      ctaEl.setAttribute("lang", "fa");
      ctaEl.textContent = cta;
      ctaEl.style.display = "inline-flex";
      ctaEl.style.alignItems = "center";
      ctaEl.style.justifyContent = "center";
      ctaEl.style.padding = `${Math.round(clamp(minDim * 0.016, 10, 20))}px ${Math.round(clamp(minDim * 0.04, 24, 48))}px`;
      ctaEl.style.borderRadius = "999px";
      ctaEl.style.background = palette.primary;
      ctaEl.style.color = "#ffffff";
      ctaEl.style.fontFamily = "var(--sc-font-headline)";
      ctaEl.style.fontSize = `${Math.round(clamp(minDim * 0.032, 18, 36))}px`;
      ctaEl.style.fontWeight = "800";
      ctaEl.style.boxShadow = "0 14px 32px rgba(2, 6, 23, 0.28)";
      ctaEl.style.opacity = clamp(ctaP * 1.15, 0, 1).toFixed(4);
      ctaEl.style.transform = `translate3d(0, ${((1 - ctaP) * 18).toFixed(2)}px, 0) scale(${(0.95 + 0.05 * ctaP).toFixed(4)})`;
      infoCol.appendChild(ctaEl);
    }

    stage.appendChild(heroBox);
    stage.appendChild(infoCol);
    sceneHostEl.appendChild(stage);
  }

  return {
    sceneType: SCENE_ID,
    layout: isLandscape ? "split_studio" : "vertical_pedestal",
    hasProductImage: Boolean(safeProductUrl),
    rejectedProductImage: Boolean(rawProductRef && !safeProductUrl),
    specCount: specs.length,
    hasPrice: Boolean(price),
    hasBadge: Boolean(badge),
    hasCta: Boolean(cta),
    floatY: Number(floatY.toFixed(3)),
    heroScale: Number(heroScale.toFixed(4)),
    headline,
  };
}
