/**
 * Whiteboard Stroke Scene — pure SVG `stroke-dashoffset` progressive explainer diagram
 * paired with crisp RTL Persian DOM labels (0 OpenCV, 0 cursive breakage, 100% deterministic).
 */

import { evaluateSpringAt } from "../engine/spring.mjs";
import { LIMITS, finiteClamp, sanitizeCssColor, sanitizeText } from "../engine/safe_props.mjs";

const SVG_NS = "http://www.w3.org/2000/svg";

const DEFAULT_PALETTE = Object.freeze({
  bg: "#f8fafc",
  bg_end: "#e2e8f0",
  surface: "#ffffff",
  primary: "#0f172a",
  accent: "#2563eb",
  text: "#0f172a",
  text_muted: "#475569",
  border: "rgba(15, 23, 42, 0.22)",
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
 * Create an SVG element with fallback for lightweight mock DOMs in Node tests.
 * @param {Document} doc
 * @param {string} tag
 */
function createSvgEl(doc, tag) {
  if (typeof doc.createElementNS === "function") {
    return doc.createElementNS(SVG_NS, tag);
  }
  return doc.createElement(tag);
}

/**
 * Read whiteboard/chalkboard palette (supports light paper or dark theme surface).
 * @param {object | null | undefined} theme
 * @param {object} props
 */
function readPalette(theme, props) {
  if (props.paper_mode === "light") {
    return { ...DEFAULT_PALETTE };
  }
  const p = theme?.palette && typeof theme.palette === "object" ? theme.palette : {};
  if (!p.bg) {
    return { ...DEFAULT_PALETTE };
  }
  return {
    bg: sanitizeCssColor(p.bg, DEFAULT_PALETTE.bg),
    bg_end: sanitizeCssColor(p.bg_end || p.bg, DEFAULT_PALETTE.bg_end),
    surface: sanitizeCssColor(p.surface, DEFAULT_PALETTE.surface),
    primary: sanitizeCssColor(p.primary, DEFAULT_PALETTE.primary),
    accent: sanitizeCssColor(p.accent, DEFAULT_PALETTE.accent),
    text: sanitizeCssColor(p.text, DEFAULT_PALETTE.text),
    text_muted: sanitizeCssColor(p.text_muted, DEFAULT_PALETTE.text_muted),
    border: sanitizeCssColor(p.border, DEFAULT_PALETTE.border),
  };
}

/**
 * Render the deterministic Whiteboard Stroke scene.
 *
 * @param {CanvasRenderingContext2D | null} ctx
 * @param {HTMLElement | null} sceneHostEl
 * @param {object} state
 * @returns {{ sceneType: string, stepCount: number, strokeProgress: number }}
 */
export function renderScene(ctx, sceneHostEl, state) {
  clearHost(sceneHostEl);

  const width = Number(state?.width || 1080);
  const height = Number(state?.height || 1920);
  const fps = Math.max(1, Number(state?.fps || 60));
  const localTimeMs = Math.max(0, Number(state?.localTimeMs ?? state?.timeMs ?? 0));
  const durationMs = Math.max(1, Number(state?.durationMs || 4000));
  const strokeProgress = clamp(state?.progress ?? localTimeMs / durationMs, 0, 1);
  const props = state?.beat?.props && typeof state.beat.props === "object" ? state.beat.props : {};
  const palette = readPalette(state?.theme, props);

  const title = sanitizeText(props.title || props.headline, LIMITS.MAX_TEXT_LEN) || "نقشه مسیر توضیحی";
  const rawSteps = Array.isArray(props.steps) && props.steps.length > 0
    ? props.steps
    : [
        { label: "۱. ایده و قلاب", caption: "جلب توجه در ۲ ثانیه اول" },
        { label: "۲. ساختار بصری", caption: "چیدمان تمیز و قابل فهم" },
        { label: "۳. نتیجه‌گیری", caption: "دعوت به اقدام شفاف" },
      ];
  const steps = rawSteps.slice(0, LIMITS.MAX_WHITEBOARD_STEPS);
  const isLandscape = width >= height;
  const minDim = Math.min(width, height);

  // 1. Canvas2D drafting / whiteboard dot-grid surface
  if (ctx) {
    const grad = ctx.createLinearGradient(0, 0, width, height);
    grad.addColorStop(0, palette.bg);
    grad.addColorStop(1, palette.bg_end);
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, width, height);

    // Subtle whiteboard dot grid
    ctx.save();
    ctx.fillStyle = palette.primary;
    ctx.globalAlpha = 0.14;
    const dotStep = Math.max(28, Math.round(minDim * 0.045));
    const dotR = Math.max(1.2, minDim * 0.002);
    for (let x = dotStep; x < width; x += dotStep) {
      for (let y = dotStep; y < height; y += dotStep) {
        ctx.beginPath();
        ctx.arc(x, y, dotR, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    ctx.restore();
  }

  // 2. Progressive SVG stroke diagram + crisp RTL DOM step labels
  if (sceneHostEl && sceneHostEl.ownerDocument) {
    const doc = sceneHostEl.ownerDocument;

    const svg = createSvgEl(doc, "svg");
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    svg.setAttribute("width", String(width));
    svg.setAttribute("height", String(height));
    svg.setAttribute("data-scene-type", "whiteboard_stroke");
    svg.style.position = "absolute";
    svg.style.inset = "0";
    svg.style.width = "100%";
    svg.style.height = "100%";
    svg.style.overflow = "visible";

    // Title underline hand-drawn stroke
    const titleY = height * (isLandscape ? 0.14 : 0.125);
    const underlineLen = width * (isLandscape ? 0.36 : 0.52);
    const underlineP = clamp(strokeProgress * 3.5, 0, 1);
    const underlinePath = createSvgEl(doc, "path");
    const ux1 = width * 0.5 + underlineLen * 0.5;
    const ux2 = width * 0.5 - underlineLen * 0.5;
    const uy = titleY + Math.round(minDim * 0.065);
    underlinePath.setAttribute(
      "d",
      `M ${ux1.toFixed(1)} ${uy.toFixed(1)} Q ${(width * 0.5).toFixed(1)} ${(uy - 8).toFixed(1)} ${ux2.toFixed(1)} ${(uy + 2).toFixed(1)}`,
    );
    underlinePath.setAttribute("fill", "none");
    underlinePath.setAttribute("stroke", palette.accent);
    underlinePath.setAttribute("stroke-width", String(Math.max(4, Math.round(minDim * 0.007))));
    underlinePath.setAttribute("stroke-linecap", "round");
    underlinePath.setAttribute("stroke-dasharray", underlineLen.toFixed(1));
    underlinePath.setAttribute("stroke-dashoffset", (underlineLen * (1 - underlineP)).toFixed(1));
    svg.appendChild(underlinePath);

    // Compute responsive box positions for each explainer step (RTL flow in landscape, top-to-bottom in portrait)
    const count = steps.length;
    const boxes = [];
    if (isLandscape) {
      const marginX = width * 0.07;
      const gapX = width * 0.04;
      const boxW = (width - marginX * 2 - gapX * (count - 1)) / count;
      const boxH = height * 0.36;
      const boxY = height * 0.38;
      // Right-to-left step order for natural Persian reading flow
      for (let i = 0; i < count; i += 1) {
        const rtlIdx = count - 1 - i;
        boxes.push({
          x: marginX + rtlIdx * (boxW + gapX),
          y: boxY,
          w: boxW,
          h: boxH,
        });
      }
    } else {
      // Portrait 9:16 safe-zone layout: finish above bottom RTL captions (~70% height) & Shorts UI
      const boxW = width * 0.78;
      const boxX = (width - boxW) * 0.5;
      const safeBottomPx =
        state?.safeArea && Number.isFinite(Number(state.safeArea.y)) && Number.isFinite(Number(state.safeArea.height))
          ? Math.min(height * 0.7, Number(state.safeArea.y) + Number(state.safeArea.height) * 0.94)
          : height * 0.695;
      const startY = height * 0.215;
      const availH = Math.max(height * 0.34, finiteClamp(safeBottomPx - startY, height * 0.34, height * 0.485, height * 0.475));
      const gapY = height * (count >= 4 ? 0.022 : 0.028);
      const boxH = (availH - gapY * (count - 1)) / count;
      for (let i = 0; i < count; i += 1) {
        boxes.push({
          x: boxX,
          y: startY + i * (boxH + gapY),
          w: boxW,
          h: boxH,
        });
      }
    }

    // Render SVG progressive stroke boxes & connecting arrows
    const strokeW = Math.max(3, Math.round(minDim * 0.0055));
    const perStepSpan = 1 / Math.max(1, count);

    for (let i = 0; i < count; i += 1) {
      const box = boxes[i];
      const segStart = i * perStepSpan * 0.85;
      const segDuration = perStepSpan * 0.95;
      const localP = clamp((strokeProgress - segStart) / Math.max(0.05, segDuration), 0, 1);

      const perimeter = 2 * (box.w + box.h);
      const rectEl = createSvgEl(doc, "rect");
      rectEl.setAttribute("x", box.x.toFixed(1));
      rectEl.setAttribute("y", box.y.toFixed(1));
      rectEl.setAttribute("width", box.w.toFixed(1));
      rectEl.setAttribute("height", box.h.toFixed(1));
      rectEl.setAttribute("rx", String(Math.round(minDim * 0.024)));
      rectEl.setAttribute("fill", palette.surface);
      rectEl.setAttribute("fill-opacity", (0.85 * clamp(localP * 1.6, 0, 1)).toFixed(3));
      rectEl.setAttribute("stroke", i === count - 1 ? palette.accent : palette.primary);
      rectEl.setAttribute("stroke-width", String(strokeW));
      rectEl.setAttribute("stroke-linecap", "round");
      rectEl.setAttribute("stroke-linejoin", "round");
      rectEl.setAttribute("stroke-dasharray", perimeter.toFixed(1));
      rectEl.setAttribute("stroke-dashoffset", (perimeter * (1 - localP)).toFixed(1));
      svg.appendChild(rectEl);

      // Connecting arrow from box i -> box i+1
      if (i < count - 1) {
        const nextBox = boxes[i + 1];
        const arrowP = clamp((strokeProgress - (segStart + segDuration * 0.65)) / (perStepSpan * 0.45), 0, 1);
        let d = "";
        let arrowLen = 100;
        if (isLandscape) {
          // RTL arrow pointing left from box.x to nextBox.x + nextBox.w
          const x1 = box.x - 4;
          const y1 = box.y + box.h * 0.5;
          const x2 = nextBox.x + nextBox.w + 4;
          const y2 = y1;
          arrowLen = Math.abs(x1 - x2) + 32;
          d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} L ${x2.toFixed(1)} ${y2.toFixed(1)} M ${(x2 + 14).toFixed(1)} ${(y2 - 11).toFixed(1)} L ${x2.toFixed(1)} ${y2.toFixed(1)} L ${(x2 + 14).toFixed(1)} ${(y2 + 11).toFixed(1)}`;
        } else {
          // Portrait arrow pointing down from bottom of box i to top of box i+1
          const x1 = box.x + box.w * 0.5;
          const y1 = box.y + box.h + 4;
          const x2 = x1;
          const y2 = nextBox.y - 4;
          arrowLen = Math.abs(y2 - y1) + 32;
          d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} L ${x2.toFixed(1)} ${y2.toFixed(1)} M ${(x2 - 11).toFixed(1)} ${(y2 - 14).toFixed(1)} L ${x2.toFixed(1)} ${y2.toFixed(1)} L ${(x2 + 11).toFixed(1)} ${(y2 - 14).toFixed(1)}`;
        }
        const arrowPath = createSvgEl(doc, "path");
        arrowPath.setAttribute("d", d);
        arrowPath.setAttribute("fill", "none");
        arrowPath.setAttribute("stroke", palette.accent);
        arrowPath.setAttribute("stroke-width", String(strokeW));
        arrowPath.setAttribute("stroke-linecap", "round");
        arrowPath.setAttribute("stroke-linejoin", "round");
        arrowPath.setAttribute("stroke-dasharray", arrowLen.toFixed(1));
        arrowPath.setAttribute("stroke-dashoffset", (arrowLen * (1 - arrowP)).toFixed(1));
        svg.appendChild(arrowPath);
      }
    }

    sceneHostEl.appendChild(svg);

    // Crisp RTL DOM title (zero cursive breakage)
    const titleEl = doc.createElement("h2");
    titleEl.className = "sc-scene-rtl";
    titleEl.setAttribute("dir", "rtl");
    titleEl.textContent = title;
    titleEl.style.position = "absolute";
    titleEl.style.top = `${Math.round(titleY - minDim * 0.03)}px`;
    titleEl.style.left = "6%";
    titleEl.style.right = "6%";
    titleEl.style.margin = "0";
    titleEl.style.textAlign = "center";
    titleEl.style.fontFamily = "var(--sc-font-headline)";
    titleEl.style.fontSize = `${Math.round(clamp(minDim * 0.06, 32, 64))}px`;
    titleEl.style.color = palette.text;
    sceneHostEl.appendChild(titleEl);

    // Crisp RTL DOM step cards inside each SVG box
    for (let i = 0; i < count; i += 1) {
      const box = boxes[i];
      const step = typeof steps[i] === "object" && steps[i] ? steps[i] : { label: String(steps[i]) };
      const stepDelayMs = Math.round((i * perStepSpan * 0.85) * durationMs);
      const sp = evaluateSpringAt({
        from: 0,
        to: 1,
        timeSec: Math.max(0, (localTimeMs - stepDelayMs) / 1000),
        stiffness: 210,
        damping: 26,
        fps: Math.min(60, fps),
      });
      const labelP = clamp(sp.value, 0, 1);

      const labelCard = doc.createElement("div");
      labelCard.className = "sc-scene-rtl";
      labelCard.setAttribute("dir", "rtl");
      labelCard.setAttribute("data-step-index", String(i));
      labelCard.style.position = "absolute";
      labelCard.style.left = `${Math.round(box.x)}px`;
      labelCard.style.top = `${Math.round(box.y)}px`;
      labelCard.style.width = `${Math.round(box.w)}px`;
      labelCard.style.height = `${Math.round(box.h)}px`;
      labelCard.style.display = "flex";
      labelCard.style.flexDirection = "column";
      labelCard.style.alignItems = "center";
      labelCard.style.justifyContent = "center";
      labelCard.style.textAlign = "center";
      labelCard.style.padding = `${Math.round(minDim * 0.022)}px`;
      labelCard.style.gap = `${Math.round(minDim * 0.01)}px`;
      labelCard.style.opacity = labelP.toFixed(4);
      labelCard.style.transform = `translate3d(0, ${((1 - labelP) * 14).toFixed(2)}px, 0)`;

      const labelTitle = doc.createElement("div");
      labelTitle.textContent = String(step.label || step.title || `مرحله ${i + 1}`);
      labelTitle.style.fontFamily = "var(--sc-font-headline)";
      labelTitle.style.fontSize = `${Math.round(clamp(minDim * 0.042, 24, 46))}px`;
      labelTitle.style.fontWeight = "800";
      labelTitle.style.color = palette.text;
      labelCard.appendChild(labelTitle);

      if (step.caption || step.description) {
        const cap = doc.createElement("div");
        cap.textContent = String(step.caption || step.description);
        cap.style.fontSize = `${Math.round(clamp(minDim * 0.026, 16, 30))}px`;
        cap.style.lineHeight = "1.4";
        cap.style.color = palette.text_muted;
        labelCard.appendChild(cap);
      }

      sceneHostEl.appendChild(labelCard);
    }
  }

  return { sceneType: "whiteboard_stroke", stepCount: steps.length, strokeProgress };
}
