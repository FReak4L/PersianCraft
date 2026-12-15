/**
 * Split Compare Scene — responsive dual comparison (top/bottom on portrait, left/right on landscape/square),
 * glowing accent divider, centered VS badge, and deterministic active-slot focus highlight.
 */

import { evaluateSpringAt } from "../engine/spring.mjs";
import { sanitizeCssColor } from "../engine/safe_props.mjs";

const DEFAULT_PALETTE = Object.freeze({
  bg: "#090f1f",
  bg_end: "#111b33",
  surface: "rgba(15, 23, 42, 0.88)",
  elevated: "rgba(30, 41, 59, 0.94)",
  primary: "#38bdf8",
  accent: "#facc15",
  text: "#ffffff",
  text_muted: "#cbd5e1",
  active_ink: "#0f172a",
  border: "rgba(148, 163, 184, 0.35)",
});

/**
 * Clamp a number to [min, max].
 * @param {number} v
 * @param {number} min
 * @param {number} max
 */
function clamp(v, min, max) {
  return Math.min(Math.max(v, min), max);
}

/**
 * Clear a DOM element without raw HTML injection.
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
 * Read normalized theme palette.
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
 * Build a single comparison slot card strictly via `textContent`.
 * @param {Document} doc
 * @param {object} slotData
 * @param {object} opts
 */
function buildSlotCard(doc, slotData, opts) {
  const {
    slotId,
    isActive,
    entranceProgress,
    minDim,
    palette,
    accentColor,
  } = opts;

  const card = doc.createElement("section");
  card.className = "sc-scene-card sc-scene-rtl";
  card.setAttribute("dir", "rtl");
  card.setAttribute("data-slot", slotId);
  card.setAttribute("data-active", isActive ? "true" : "false");
  card.style.flex = "1 1 0";
  card.style.display = "flex";
  card.style.flexDirection = "column";
  card.style.justifyContent = "center";
  card.style.gap = `${Math.round(minDim * 0.022)}px`;
  card.style.padding = `${Math.round(minDim * 0.04)}px`;
  card.style.borderRadius = `${Math.round(minDim * 0.03)}px`;
  card.style.background = isActive ? palette.elevated : palette.surface;
  card.style.border = isActive
    ? `3px solid ${accentColor}`
    : `1.5px solid ${palette.border}`;
  card.style.boxShadow = isActive
    ? `0 20px 56px rgba(2, 6, 23, 0.56), 0 0 28px ${accentColor}33`
    : "0 12px 32px rgba(2, 6, 23, 0.36)";

  const focusScale = isActive ? 1.02 : 0.96;
  const focusOpacity = isActive ? 1.0 : 0.78;
  const slidePx = (1 - entranceProgress) * (slotId === "a" ? 28 : -28);
  card.style.opacity = (clamp(entranceProgress, 0, 1) * focusOpacity).toFixed(4);
  card.style.transform = `translate3d(0, ${slidePx.toFixed(2)}px, 0) scale(${(focusScale * (0.94 + 0.06 * clamp(entranceProgress, 0, 1))).toFixed(4)})`;

  if (slotData.badge) {
    const badge = doc.createElement("span");
    badge.className = "sc-scene-badge";
    badge.textContent = String(slotData.badge);
    badge.style.alignSelf = "flex-start";
    badge.style.fontSize = `${Math.round(clamp(minDim * 0.024, 16, 28))}px`;
    badge.style.background = accentColor;
    badge.style.color = palette.active_ink;
    card.appendChild(badge);
  }

  const title = doc.createElement("h2");
  title.textContent = String(slotData.title || slotData.label || (slotId === "a" ? "گزینه اول" : "گزینه دوم"));
  title.style.margin = "0";
  title.style.fontFamily = "var(--sc-font-headline)";
  title.style.fontSize = `${Math.round(clamp(minDim * 0.056, 30, 62))}px`;
  title.style.lineHeight = "1.26";
  title.style.color = palette.text;
  card.appendChild(title);

  if (slotData.metric || slotData.value) {
    const metric = doc.createElement("div");
    metric.textContent = String(slotData.metric || slotData.value);
    metric.style.fontSize = `${Math.round(clamp(minDim * 0.064, 34, 72))}px`;
    metric.style.fontWeight = "800";
    metric.style.color = accentColor;
    metric.style.lineHeight = "1.15";
    card.appendChild(metric);
  }

  const points = Array.isArray(slotData.points)
    ? slotData.points
    : Array.isArray(slotData.bullets)
      ? slotData.bullets
      : slotData.description
        ? [slotData.description]
        : [];

  if (points.length > 0) {
    const list = doc.createElement("ul");
    list.style.margin = "0";
    list.style.padding = "0";
    list.style.listStyle = "none";
    list.style.display = "flex";
    list.style.flexDirection = "column";
    list.style.gap = `${Math.round(minDim * 0.014)}px`;

    for (const pt of points.slice(0, 4)) {
      const li = doc.createElement("li");
      li.textContent = `• ${String(pt)}`;
      li.style.fontSize = `${Math.round(clamp(minDim * 0.03, 18, 34))}px`;
      li.style.lineHeight = "1.42";
      li.style.color = palette.text_muted;
      list.appendChild(li);
    }
    card.appendChild(list);
  }

  return card;
}

/**
 * Render the deterministic responsive split comparison scene.
 *
 * @param {CanvasRenderingContext2D | null} ctx
 * @param {HTMLElement | null} sceneHostEl
 * @param {object} state
 * @returns {{ sceneType: string, layout: string, activeSlot: string }}
 */
export function renderScene(ctx, sceneHostEl, state) {
  clearHost(sceneHostEl);

  const width = Number(state?.width || 1080);
  const height = Number(state?.height || 1920);
  const fps = Math.max(1, Number(state?.fps || 60));
  const localTimeMs = Math.max(0, Number(state?.localTimeMs ?? state?.timeMs ?? 0));
  const durationMs = Math.max(1, Number(state?.durationMs || 3500));
  const progress = clamp(state?.progress ?? localTimeMs / durationMs, 0, 1);
  const palette = readPalette(state?.theme);
  const props = state?.beat?.props && typeof state.beat.props === "object" ? state.beat.props : {};

  // Responsive orientation: top_bottom on portrait (height > width), left_right on landscape/square
  const layout =
    props.layout === "top_bottom" || props.layout === "left_right"
      ? props.layout
      : height > width
        ? "top_bottom"
        : "left_right";

  const requestedFocus = String(props.active_slot || "auto").toLowerCase();
  const activeSlot =
    requestedFocus === "a" || requestedFocus === "b" || requestedFocus === "both"
      ? requestedFocus
      : progress < 0.5
        ? "a"
        : "b";

  const slotA = props.slot_a && typeof props.slot_a === "object"
    ? props.slot_a
    : { title: "روش سنتی", badge: "قبل", points: ["کند و زمان‌بر", "نیازمند ویرایش دستی"] };
  const slotB = props.slot_b && typeof props.slot_b === "object"
    ? props.slot_b
    : { title: "روش هوشمند", badge: "بعد", points: ["دقیق و سریع", "خروجی استاندارد"] };
  const dividerLabel = String(props.divider_label || "VS");

  // 1. Canvas2D split backdrop + glowing seam divider
  if (ctx) {
    const bg = ctx.createLinearGradient(0, 0, width, height);
    bg.addColorStop(0, palette.bg);
    bg.addColorStop(1, palette.bg_end);
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, width, height);

    const dividerSpring = evaluateSpringAt({
      from: 0,
      to: 1,
      timeSec: localTimeMs / 1000,
      stiffness: 190,
      damping: 26,
      fps: Math.min(60, fps),
    });
    const dp = clamp(dividerSpring.value, 0, 1);

    ctx.save();
    ctx.strokeStyle = palette.accent;
    ctx.lineWidth = Math.max(3, Math.min(width, height) * 0.004);
    ctx.globalAlpha = 0.72 * dp;
    ctx.beginPath();
    if (layout === "top_bottom") {
      const y = height * 0.5;
      const halfSpan = width * 0.44 * dp;
      ctx.moveTo(width * 0.5 - halfSpan, y);
      ctx.lineTo(width * 0.5 + halfSpan, y);
    } else {
      const x = width * 0.5;
      const halfSpan = height * 0.42 * dp;
      ctx.moveTo(x, height * 0.5 - halfSpan);
      ctx.lineTo(x, height * 0.5 + halfSpan);
    }
    ctx.stroke();
    ctx.restore();
  }

  // 2. DOM responsive split container + centered VS badge
  if (sceneHostEl && sceneHostEl.ownerDocument) {
    const doc = sceneHostEl.ownerDocument;
    const minDim = Math.min(width, height);

    const container = doc.createElement("div");
    container.className = "sc-scene-rtl sc-split-container";
    container.setAttribute("dir", "rtl");
    container.setAttribute("data-scene-type", "split_compare");
    container.setAttribute("data-layout", layout);
    container.style.position = "absolute";
    container.style.inset = "0";
    container.style.display = "flex";
    container.style.flexDirection = layout === "top_bottom" ? "column" : "row";
    container.style.alignItems = "stretch";
    container.style.justifyContent = "center";
    container.style.gap = `${Math.round(minDim * 0.055)}px`;
    container.style.padding = layout === "top_bottom"
      ? `${Math.round(height * 0.14)}px ${Math.round(width * 0.07)}px`
      : `${Math.round(height * 0.12)}px ${Math.round(width * 0.06)}px`;

    const springA = evaluateSpringAt({
      from: 0,
      to: 1,
      timeSec: localTimeMs / 1000,
      stiffness: 210,
      damping: 24,
      fps: Math.min(60, fps),
    });
    const springB = evaluateSpringAt({
      from: 0,
      to: 1,
      timeSec: Math.max(0, (localTimeMs - 110) / 1000),
      stiffness: 210,
      damping: 24,
      fps: Math.min(60, fps),
    });

    const cardA = buildSlotCard(doc, slotA, {
      slotId: "a",
      isActive: activeSlot === "a" || activeSlot === "both",
      entranceProgress: clamp(springA.value, 0, 1),
      minDim,
      palette,
      accentColor: palette.primary,
    });
    const cardB = buildSlotCard(doc, slotB, {
      slotId: "b",
      isActive: activeSlot === "b" || activeSlot === "both",
      entranceProgress: clamp(springB.value, 0, 1),
      minDim,
      palette,
      accentColor: palette.accent,
    });

    container.appendChild(cardA);
    container.appendChild(cardB);
    sceneHostEl.appendChild(container);

    // Centered VS badge on the split seam
    const vsSpring = evaluateSpringAt({
      from: 0,
      to: 1,
      timeSec: Math.max(0, (localTimeMs - 80) / 1000),
      stiffness: 260,
      damping: 20,
      fps: Math.min(60, fps),
    });
    const vsScale = clamp(vsSpring.value, 0, 1.15);
    const badgeSize = Math.round(clamp(minDim * 0.11, 64, 112));
    const vsBadge = doc.createElement("div");
    vsBadge.className = "sc-scene-vs";
    vsBadge.setAttribute("dir", "ltr");
    vsBadge.textContent = dividerLabel;
    vsBadge.style.position = "absolute";
    vsBadge.style.left = "50%";
    vsBadge.style.top = "50%";
    vsBadge.style.width = `${badgeSize}px`;
    vsBadge.style.height = `${badgeSize}px`;
    vsBadge.style.borderRadius = "999px";
    vsBadge.style.display = "flex";
    vsBadge.style.alignItems = "center";
    vsBadge.style.justifyContent = "center";
    vsBadge.style.background = palette.accent;
    vsBadge.style.color = palette.active_ink;
    vsBadge.style.fontFamily = "var(--sc-font-mono)";
    vsBadge.style.fontWeight = "900";
    vsBadge.style.fontSize = `${Math.round(badgeSize * 0.36)}px`;
    vsBadge.style.boxShadow = `0 12px 34px rgba(2, 6, 23, 0.55), 0 0 0 6px ${palette.bg}`;
    vsBadge.style.transform = `translate3d(-50%, -50%, 0) scale(${vsScale.toFixed(4)})`;
    sceneHostEl.appendChild(vsBadge);
  }

  return { sceneType: "split_compare", layout, activeSlot };
}
