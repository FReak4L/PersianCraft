/**
 * Kinetic Typography Scene — editorial hook-first Persian RTL word-level spring typography.
 * Uses Intl.Segmenter("fa", { granularity: "word" }) so Persian cursive ligatures are NEVER split.
 */

import { evaluateSpringAt } from "../engine/spring.mjs";
import { sanitizeCssColor } from "../engine/safe_props.mjs";

const DEFAULT_PALETTE = Object.freeze({
  bg: "#090b12",
  bg_end: "#151926",
  surface: "rgba(20, 24, 38, 0.86)",
  primary: "#e5b84b",
  accent: "#facc15",
  text: "#f8fafc",
  text_muted: "#cbd5e1",
  active_ink: "#090b12",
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
 * Clear a DOM container without raw HTML injection.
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
    primary: sanitizeCssColor(p.primary, DEFAULT_PALETTE.primary),
    accent: sanitizeCssColor(p.accent, DEFAULT_PALETTE.accent),
    text: sanitizeCssColor(p.text, DEFAULT_PALETTE.text),
    text_muted: sanitizeCssColor(p.text_muted, DEFAULT_PALETTE.text_muted),
    active_ink: sanitizeCssColor(p.active_ink, DEFAULT_PALETTE.active_ink),
  };
}

/**
 * Segment Persian/mixed text into word tokens using `Intl.Segmenter("fa", { granularity: "word" })`
 * without ever splitting inside a cursive Persian word.
 *
 * @param {string} text
 * @returns {string[]}
 */
export function segmentPersianWords(text) {
  const input = String(text || "").trim();
  if (!input) {
    return [];
  }
  if (typeof Intl !== "undefined" && typeof Intl.Segmenter === "function") {
    const segmenter = new Intl.Segmenter("fa", { granularity: "word" });
    /** @type {string[]} */
    const words = [];
    let current = "";
    for (const seg of segmenter.segment(input)) {
      if (seg.isWordLike) {
        current += seg.segment;
      } else if (/^\s+$/.test(seg.segment)) {
        if (current) {
          words.push(current);
          current = "";
        }
      } else {
        // Attach punctuation cleanly to the adjacent word so punctuation never orphans.
        if (current) {
          current += seg.segment;
        } else if (words.length > 0) {
          words[words.length - 1] += seg.segment;
        } else {
          current += seg.segment;
        }
      }
    }
    if (current) {
      words.push(current);
    }
    return words;
  }
  return input.split(/\s+/).filter(Boolean);
}

/**
 * Render the deterministic kinetic typography scene.
 *
 * @param {CanvasRenderingContext2D | null} ctx
 * @param {HTMLElement | null} sceneHostEl
 * @param {object} state
 * @returns {{ sceneType: string, wordCount: number }}
 */
export function renderScene(ctx, sceneHostEl, state) {
  clearHost(sceneHostEl);

  const width = Number(state?.width || 1080);
  const height = Number(state?.height || 1920);
  const fps = Math.max(1, Number(state?.fps || 60));
  const localTimeMs = Math.max(0, Number(state?.localTimeMs ?? state?.timeMs ?? 0));
  const durationMs = Math.max(1, Number(state?.durationMs || 3000));
  const progress = clamp(state?.progress ?? localTimeMs / durationMs, 0, 1);
  const palette = readPalette(state?.theme);
  const props = state?.beat?.props && typeof state.beat.props === "object" ? state.beat.props : {};

  const headline = String(props.headline || props.title || props.text || "تیتر کلیدی پرشین‌کرفت");
  const subtitle = String(props.subtitle || props.kicker || "");
  const badge = String(props.badge || props.eyebrow || "");
  const highlightSet = new Set(
    Array.isArray(props.highlight_words)
      ? props.highlight_words.map((w) => String(w).trim())
      : [],
  );
  const highlightIndices = new Set(
    Array.isArray(props.highlight_indices)
      ? props.highlight_indices.map((idx) => Number(idx))
      : [],
  );
  const words = segmentPersianWords(headline);
  const isTransparentHud = Boolean(
    state?.transparentHud ||
      (typeof globalThis !== "undefined" && globalThis.__SC_TRANSPARENT_HUD__ === true),
  );

  // 1. Canvas2D editorial gradient backdrop + geometric accent lines + progress bar
  if (ctx) {
    if (!isTransparentHud) {
      const grad = ctx.createLinearGradient(0, 0, width, height);
      grad.addColorStop(0, palette.bg);
      grad.addColorStop(1, palette.bg_end);
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, width, height);

      // Subtle radial ambient glow anchored to primary color
      ctx.save();
      const glowR = Math.max(width, height) * 0.58;
      const glowX = width * (0.28 + 0.14 * Math.sin(progress * Math.PI));
      const glowY = height * 0.34;
      const radial = ctx.createRadialGradient(glowX, glowY, 10, glowX, glowY, glowR);
      radial.addColorStop(0, palette.primary);
      radial.addColorStop(1, "rgba(0, 0, 0, 0)");
      ctx.globalAlpha = 0.16;
      ctx.fillStyle = radial;
      ctx.fillRect(0, 0, width, height);
      ctx.restore();
    }

    // Subtle diagonal editorial rule lines
    ctx.save();
    ctx.strokeStyle = palette.primary;
    ctx.globalAlpha = 0.08;
    ctx.lineWidth = Math.max(1, Math.min(width, height) * 0.0018);
    const step = Math.max(64, Math.round(Math.min(width, height) * 0.12));
    ctx.beginPath();
    for (let x = -height; x <= width + height; x += step) {
      ctx.moveTo(x, 0);
      ctx.lineTo(x + height * 0.45, height);
    }
    ctx.stroke();
    ctx.restore();

    // Spring-driven top/center accent bar
    const barSpring = evaluateSpringAt({
      from: 0,
      to: 1,
      timeSec: localTimeMs / 1000,
      stiffness: 200,
      damping: 26,
      fps: Math.min(60, fps),
    });
    const barFraction = clamp(barSpring.value, 0, 1);
    const isLandscape = width >= height;
    const barW = (isLandscape ? width * 0.32 : width * 0.42) * barFraction;
    const barH = Math.max(5, Math.round(Math.min(width, height) * 0.0075));
    const barX = (width - barW) * 0.5;
    const barY = isLandscape ? height * 0.22 : height * 0.28;

    ctx.fillStyle = palette.accent;
    ctx.beginPath();
    if (typeof ctx.roundRect === "function") {
      ctx.roundRect(barX, barY, Math.max(0, barW), barH, barH / 2);
    } else {
      ctx.rect(barX, barY, Math.max(0, barW), barH);
    }
    ctx.fill();
  }

  // 2. DOM RTL word-level spring typography layer (ZERO per-character spans, preserves cursive joining)
  if (sceneHostEl && sceneHostEl.ownerDocument) {
    const doc = sceneHostEl.ownerDocument;
    const minDim = Math.min(width, height);
    const isLandscape = width >= height;

    const wrapper = doc.createElement("div");
    wrapper.className = "sc-scene-rtl sc-kinetic-wrapper";
    wrapper.setAttribute("dir", "rtl");
    wrapper.setAttribute("data-scene-type", "kinetic_typo");
    wrapper.style.position = "absolute";
    wrapper.style.inset = "0";
    wrapper.style.display = "flex";
    wrapper.style.flexDirection = "column";
    wrapper.style.alignItems = "center";
    wrapper.style.justifyContent = "center";
    wrapper.style.textAlign = "center";
    wrapper.style.padding = `${Math.round(height * 0.12)}px ${Math.round(width * 0.08)}px`;
    wrapper.style.gap = `${Math.round(minDim * 0.032)}px`;

    // Optional badge / eyebrow
    if (badge) {
      const badgeSpring = evaluateSpringAt({
        from: 0,
        to: 1,
        timeSec: localTimeMs / 1000,
        stiffness: 240,
        damping: 24,
        fps: Math.min(60, fps),
      });
      const bp = clamp(badgeSpring.value, 0, 1.06);
      const badgeEl = doc.createElement("div");
      badgeEl.className = "sc-scene-badge";
      badgeEl.textContent = badge;
      badgeEl.style.fontSize = `${Math.round(clamp(minDim * 0.028, 18, 34))}px`;
      badgeEl.style.background = palette.accent;
      badgeEl.style.color = palette.active_ink;
      badgeEl.style.opacity = String(clamp(bp, 0, 1).toFixed(4));
      badgeEl.style.transform = `translate3d(0, ${((1 - bp) * 24).toFixed(2)}px, 0) scale(${(0.9 + 0.1 * bp).toFixed(4)})`;
      wrapper.appendChild(badgeEl);
    }

    // Headline container
    const heading = doc.createElement("h1");
    heading.className = "sc-scene-rtl sc-kinetic-headline";
    heading.setAttribute("dir", "rtl");
    heading.style.margin = "0";
    heading.style.maxWidth = isLandscape ? "82%" : "92%";
    heading.style.fontFamily = "var(--sc-font-headline)";
    const baseFontPx = isLandscape
      ? clamp(Math.round(minDim * 0.088), 44, 96)
      : clamp(Math.round(minDim * 0.095), 48, 108);
    heading.style.fontSize = `${baseFontPx}px`;
    heading.style.fontWeight = "800";
    heading.style.lineHeight = "1.34";
    heading.style.color = palette.text;
    heading.style.display = "flex";
    heading.style.flexWrap = "wrap";
    heading.style.justifyContent = "center";
    heading.style.alignItems = "baseline";
    heading.style.columnGap = `${Math.round(baseFontPx * 0.24)}px`;
    heading.style.rowGap = `${Math.round(baseFontPx * 0.12)}px`;

    const baseStaggerMs = Number.isFinite(props.stagger_ms)
      ? Math.max(0, Number(props.stagger_ms))
      : 75;
    const entranceMs = Math.min(220, Math.max(80, durationMs * 0.55));
    const effectiveStaggerMs =
      words.length > 1
        ? Math.min(baseStaggerMs, Math.max(0, (durationMs - entranceMs) / (words.length - 1)))
        : 0;
    for (let i = 0; i < words.length; i += 1) {
      const wordText = words[i];
      const wordTimeSec = Math.max(0, (localTimeMs - i * effectiveStaggerMs) / 1000);
      const sp = evaluateSpringAt({
        from: 0,
        to: 1,
        timeSec: wordTimeSec,
        stiffness: 230,
        damping: 22,
        mass: 1,
        fps: Math.min(60, fps),
      });
      const p = sp.value;
      const yOffset = (1 - p) * (baseFontPx * 0.55);
      const scale = 0.88 + 0.12 * clamp(p, 0, 1.08);
      const clipBottom = clamp((1 - p) * 100, 0, 100);
      const opacity = clamp(p * 1.25, 0, 1);

      const wordSpan = doc.createElement("span");
      wordSpan.className = "sc-kinetic-word";
      wordSpan.setAttribute("data-word-index", String(i));
      wordSpan.textContent = wordText;
      wordSpan.style.display = "inline-block";
      wordSpan.style.isolation = "isolate";
      wordSpan.style.unicodeBidi = "isolate";
      wordSpan.style.opacity = opacity.toFixed(4);
      wordSpan.style.transform = `translate3d(0, ${yOffset.toFixed(2)}px, 0) scale(${scale.toFixed(4)})`;
      wordSpan.style.clipPath = `inset(0 0 ${clipBottom.toFixed(1)}% 0)`;

      const isHighlighted = highlightSet.has(wordText) || highlightIndices.has(i);
      if (isHighlighted) {
        wordSpan.style.color = palette.accent;
        wordSpan.style.textShadow = `0 8px 28px ${palette.primary}`;
      }

      heading.appendChild(wordSpan);
    }
    wrapper.appendChild(heading);

    // Optional subtitle
    if (subtitle) {
      const subDelayMs = Math.min(
        Math.max(0, durationMs - entranceMs),
        Math.min(500, words.length * effectiveStaggerMs + 80),
      );
      const subSp = evaluateSpringAt({
        from: 0,
        to: 1,
        timeSec: Math.max(0, (localTimeMs - subDelayMs) / 1000),
        stiffness: 180,
        damping: 24,
        fps: Math.min(60, fps),
      });
      const subP = clamp(subSp.value, 0, 1);
      const subEl = doc.createElement("p");
      subEl.className = "sc-scene-rtl sc-kinetic-subtitle";
      subEl.setAttribute("dir", "rtl");
      subEl.textContent = subtitle;
      subEl.style.margin = "0";
      subEl.style.maxWidth = isLandscape ? "72%" : "86%";
      subEl.style.fontSize = `${Math.round(clamp(minDim * 0.034, 22, 42))}px`;
      subEl.style.lineHeight = "1.5";
      subEl.style.color = palette.text_muted;
      subEl.style.opacity = subP.toFixed(4);
      subEl.style.transform = `translate3d(0, ${((1 - subP) * 20).toFixed(2)}px, 0)`;
      wrapper.appendChild(subEl);
    }

    sceneHostEl.appendChild(wrapper);
  }

  return { sceneType: "kinetic_typo", wordCount: words.length };
}
