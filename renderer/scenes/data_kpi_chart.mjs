/**
 * Data KPI Chart Scene — pure Canvas2D + SVG/DOM deterministic data visualization:
 * supports `bar_stagger`, `sparkline`, and `kpi_counter` smoothly driven by `spring.mjs`.
 */

import { evaluateSpringAt } from "../engine/spring.mjs";
import { LIMITS, sanitizeCssColor } from "../engine/safe_props.mjs";

const DEFAULT_PALETTE = Object.freeze({
  bg: "#090b12",
  bg_end: "#141a2b",
  surface: "rgba(18, 24, 38, 0.88)",
  primary: "#38bdf8",
  accent: "#facc15",
  text: "#f8fafc",
  text_muted: "#cbd5e1",
  border: "rgba(148, 163, 184, 0.3)",
});

const PERSIAN_DIGITS = ["۰", "۱", "۲", "۳", "۴", "۵", "۶", "۷", "۸", "۹"];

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
 * Format a numeric value with Persian or Latin digits.
 * @param {number} value
 * @param {object} [opts]
 * @param {"persian" | "latin"} [opts.numerals="persian"]
 * @param {number} [opts.decimals=0]
 * @param {string} [opts.prefix=""]
 * @param {string} [opts.suffix=""]
 * @returns {string}
 */
export function formatChartNumber(
  value,
  { numerals = "persian", decimals = 0, prefix = "", suffix = "" } = {},
) {
  const safeVal = Number.isFinite(value) ? value : 0;
  const fixed = decimals > 0 ? safeVal.toFixed(decimals) : String(Math.round(safeVal));
  const parts = fixed.split(".");
  parts[0] = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, ",");
  let formatted = parts.join(".");
  if (numerals !== "latin") {
    formatted = formatted.replace(/\d/g, (d) => PERSIAN_DIGITS[Number(d)]);
  }
  return `${prefix}${formatted}${suffix}`;
}

/**
 * Read normalized palette.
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
 * Render the deterministic Data KPI Chart scene.
 *
 * @param {CanvasRenderingContext2D | null} ctx
 * @param {HTMLElement | null} sceneHostEl
 * @param {object} state
 * @returns {{ sceneType: string, mode: string, interpolatedValue: number }}
 */
export function renderScene(ctx, sceneHostEl, state) {
  clearHost(sceneHostEl);

  const width = Number(state?.width || 1080);
  const height = Number(state?.height || 1920);
  const fps = Math.max(1, Number(state?.fps || 60));
  const localTimeMs = Math.max(0, Number(state?.localTimeMs ?? state?.timeMs ?? 0));
  const durationMs = Math.max(1, Number(state?.durationMs || 3500));
  const palette = readPalette(state?.theme);
  const props = state?.beat?.props && typeof state.beat.props === "object" ? state.beat.props : {};

  const mode = String(props.chart_type || props.mode || "bar_stagger").toLowerCase();
  const title = String(props.title || props.headline || "شاخص کلیدی عملکرد");
  const subtitle = String(props.subtitle || "");
  const numerals = props.numerals === "latin" ? "latin" : "persian";
  const suffix = String(props.suffix || props.unit || "");
  const prefix = String(props.prefix || "");
  const decimals = Number.isInteger(props.decimals) ? clamp(props.decimals, 0, 3) : 0;

  const rawBars = (Array.isArray(props.bars) && props.bars.length > 0
    ? props.bars
    : Array.isArray(props.series) && props.series.length > 0
      ? props.series
      : [
          { label: "فصل ۱", value: 38 },
          { label: "فصل ۲", value: 64 },
          { label: "فصل ۳", value: 82 },
          { label: "فصل ۴", value: 96, highlight: true },
        ]
  ).slice(0, LIMITS.MAX_CHART_POINTS);

  const isLandscape = width >= height;
  const minDim = Math.min(width, height);
  const chartBox = {
    x: width * (isLandscape ? 0.1 : 0.08),
    y: height * (isLandscape ? 0.3 : 0.25),
    w: width * (isLandscape ? 0.8 : 0.84),
    h: height * (isLandscape ? 0.54 : 0.4),
  };

  // Smooth overdamped spring (damping=200 per spec) with high stiffness so it converges cleanly within ~1s
  const mainSpring = evaluateSpringAt({
    from: 0,
    to: 1,
    timeSec: localTimeMs / 1000,
    stiffness: 900,
    damping: 200,
    mass: 1,
    fps: Math.min(60, fps),
  });
  const mainProgress = clamp(mainSpring.value, 0, 1);

  let interpolatedValue = mainProgress;

  // 1. Canvas2D backdrop + chart body
  if (ctx) {
    const bg = ctx.createLinearGradient(0, 0, 0, height);
    bg.addColorStop(0, palette.bg);
    bg.addColorStop(1, palette.bg_end);
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, width, height);

    // Chart surface card on canvas
    ctx.save();
    ctx.fillStyle = palette.surface;
    ctx.strokeStyle = palette.border;
    ctx.lineWidth = Math.max(1.5, minDim * 0.002);
    ctx.beginPath();
    if (typeof ctx.roundRect === "function") {
      ctx.roundRect(chartBox.x, chartBox.y, chartBox.w, chartBox.h, Math.round(minDim * 0.026));
    } else {
      ctx.rect(chartBox.x, chartBox.y, chartBox.w, chartBox.h);
    }
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    // Subtle horizontal grid lines inside chart card
    const innerPadX = chartBox.w * 0.08;
    const innerPadTop = chartBox.h * 0.14;
    const innerPadBottom = chartBox.h * 0.18;
    const plotX = chartBox.x + innerPadX;
    const plotY = chartBox.y + innerPadTop;
    const plotW = chartBox.w - innerPadX * 2;
    const plotH = chartBox.h - innerPadTop - innerPadBottom;

    ctx.save();
    ctx.strokeStyle = palette.border;
    ctx.globalAlpha = 0.4;
    ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g += 1) {
      const gy = plotY + (plotH * g) / 4;
      ctx.beginPath();
      ctx.moveTo(plotX, gy);
      ctx.lineTo(plotX + plotW, gy);
      ctx.stroke();
    }
    ctx.restore();

    if (mode === "sparkline") {
      const points = rawBars.map((item) =>
        typeof item === "number" ? item : Number(item?.value ?? 0),
      );
      const minVal = Math.min(...points);
      const maxVal = Math.max(...points, minVal + 1);
      const span = maxVal - minVal || 1;
      const revealP = clamp(
        mainProgress > 0 ? mainProgress : localTimeMs / Math.max(1, durationMs * 0.8),
        0,
        1,
      );
      interpolatedValue = minVal + span * revealP;

      const coords = points.map((val, idx) => ({
        x: plotX + (points.length <= 1 ? plotW * 0.5 : (plotW * idx) / (points.length - 1)),
        y: plotY + plotH - ((val - minVal) / span) * plotH * 0.88,
      }));

      if (coords.length >= 2) {
        const totalSegs = coords.length - 1;
        const scaled = revealP * totalSegs;
        const fullSegs = Math.floor(scaled);
        const frac = scaled - fullSegs;

        /** @type {{ x: number, y: number }[]} */
        const drawn = [coords[0]];
        for (let i = 1; i <= Math.min(fullSegs, totalSegs); i += 1) {
          drawn.push(coords[i]);
        }
        if (fullSegs < totalSegs && frac > 0) {
          const a = coords[fullSegs];
          const b = coords[fullSegs + 1];
          drawn.push({
            x: a.x + (b.x - a.x) * frac,
            y: a.y + (b.y - a.y) * frac,
          });
        }

        // Gradient fill under sparkline
        const areaGrad = ctx.createLinearGradient(0, plotY, 0, plotY + plotH);
        areaGrad.addColorStop(0, palette.primary);
        areaGrad.addColorStop(1, "rgba(0, 0, 0, 0)");
        ctx.save();
        ctx.globalAlpha = 0.25;
        ctx.fillStyle = areaGrad;
        ctx.beginPath();
        ctx.moveTo(drawn[0].x, plotY + plotH);
        for (const pt of drawn) {
          ctx.lineTo(pt.x, pt.y);
        }
        ctx.lineTo(drawn[drawn.length - 1].x, plotY + plotH);
        ctx.closePath();
        ctx.fill();
        ctx.restore();

        // Sparkline stroke
        ctx.save();
        ctx.strokeStyle = palette.accent;
        ctx.lineWidth = Math.max(4, minDim * 0.006);
        ctx.lineCap = "round";
        ctx.lineJoin = "round";
        ctx.beginPath();
        ctx.moveTo(drawn[0].x, drawn[0].y);
        for (let i = 1; i < drawn.length; i += 1) {
          ctx.lineTo(drawn[i].x, drawn[i].y);
        }
        ctx.stroke();

        // Active glowing head dot
        const head = drawn[drawn.length - 1];
        ctx.fillStyle = palette.accent;
        ctx.beginPath();
        ctx.arc(head.x, head.y, Math.max(7, minDim * 0.011), 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
    } else if (mode === "kpi_counter") {
      const fromVal = Number(props.from ?? 0);
      const targetVal = Number(props.target ?? props.value ?? 1280);
      interpolatedValue = fromVal + (targetVal - fromVal) * mainProgress;

      // Clean radial gauge arc behind KPI counter
      const cx = chartBox.x + chartBox.w * 0.5;
      const cy = chartBox.y + chartBox.h * 0.52;
      const radius = Math.min(chartBox.w, chartBox.h) * 0.34;
      ctx.save();
      ctx.lineWidth = Math.max(10, minDim * 0.016);
      ctx.lineCap = "round";
      ctx.strokeStyle = palette.border;
      ctx.beginPath();
      ctx.arc(cx, cy, radius, Math.PI * 0.8, Math.PI * 2.2);
      ctx.stroke();

      ctx.strokeStyle = palette.accent;
      ctx.beginPath();
      ctx.arc(cx, cy, radius, Math.PI * 0.8, Math.PI * (0.8 + 1.4 * mainProgress));
      ctx.stroke();
      ctx.restore();
    } else {
      // bar_stagger (default)
      const values = rawBars.map((b) => (typeof b === "number" ? b : Number(b?.value ?? 0)));
      const maxVal = Math.max(...values, 1);
      const count = rawBars.length;
      const slotW = plotW / Math.max(1, count);
      const barW = Math.min(slotW * 0.56, minDim * 0.14);

      for (let i = 0; i < count; i += 1) {
        const item = typeof rawBars[i] === "object" && rawBars[i] ? rawBars[i] : { value: values[i] };
        const val = Number(item.value ?? 0);
        const barSpring = evaluateSpringAt({
          from: 0,
          to: 1,
          timeSec: Math.max(0, (localTimeMs - i * 90) / 1000),
          stiffness: 900,
          damping: 200,
          mass: 1,
          fps: Math.min(60, fps),
        });
        const bp = clamp(barSpring.value, 0, 1);
        const barH = Math.max(4, (val / maxVal) * plotH * 0.88 * bp);
        const bx = plotX + slotW * i + (slotW - barW) * 0.5;
        const by = plotY + plotH - barH;
        const isHighlight = Boolean(item.highlight) || val === maxVal;

        ctx.fillStyle = isHighlight ? palette.accent : palette.primary;
        ctx.beginPath();
        const r = Math.min(barW * 0.25, 14);
        if (typeof ctx.roundRect === "function") {
          ctx.roundRect(bx, by, barW, barH, [r, r, 4, 4]);
        } else {
          ctx.rect(bx, by, barW, barH);
        }
        ctx.fill();

        if (i === count - 1) {
          interpolatedValue = val * bp;
        }
      }
    }
  } else if (mode === "kpi_counter") {
    const fromVal = Number(props.from ?? 0);
    const targetVal = Number(props.target ?? props.value ?? 1280);
    interpolatedValue = fromVal + (targetVal - fromVal) * mainProgress;
  }

  // 2. Crisp RTL DOM header + bar/KPI labels (HarfBuzz Persian shaping!)
  if (sceneHostEl && sceneHostEl.ownerDocument) {
    const doc = sceneHostEl.ownerDocument;

    // Header
    const header = doc.createElement("header");
    header.className = "sc-scene-rtl";
    header.setAttribute("dir", "rtl");
    header.setAttribute("data-scene-type", "data_kpi_chart");
    header.setAttribute("data-chart-mode", mode);
    header.style.position = "absolute";
    header.style.top = `${Math.round(height * (isLandscape ? 0.08 : 0.14))}px`;
    header.style.insetInlineStart = `${Math.round(chartBox.x)}px`;
    header.style.insetInlineEnd = `${Math.round(width - (chartBox.x + chartBox.w))}px`;
    header.style.textAlign = "center";

    const h2 = doc.createElement("h2");
    h2.textContent = title;
    h2.style.margin = "0";
    h2.style.fontFamily = "var(--sc-font-headline)";
    h2.style.fontSize = `${Math.round(clamp(minDim * 0.06, 32, 66))}px`;
    h2.style.color = palette.text;
    h2.style.lineHeight = "1.25";
    header.appendChild(h2);

    if (subtitle) {
      const sub = doc.createElement("p");
      sub.textContent = subtitle;
      sub.style.margin = `${Math.round(minDim * 0.012)}px 0 0`;
      sub.style.fontSize = `${Math.round(clamp(minDim * 0.03, 18, 34))}px`;
      sub.style.color = palette.text_muted;
      header.appendChild(sub);
    }
    sceneHostEl.appendChild(header);

    if (mode === "kpi_counter") {
      const kpiWrap = doc.createElement("div");
      kpiWrap.style.position = "absolute";
      kpiWrap.style.left = `${Math.round(chartBox.x)}px`;
      kpiWrap.style.top = `${Math.round(chartBox.y)}px`;
      kpiWrap.style.width = `${Math.round(chartBox.w)}px`;
      kpiWrap.style.height = `${Math.round(chartBox.h)}px`;
      kpiWrap.style.display = "flex";
      kpiWrap.style.flexDirection = "column";
      kpiWrap.style.alignItems = "center";
      kpiWrap.style.justifyContent = "center";
      kpiWrap.style.gap = `${Math.round(minDim * 0.018)}px`;

      const numEl = doc.createElement("div");
      numEl.setAttribute("data-kpi-value", String(Math.round(interpolatedValue)));
      numEl.textContent = formatChartNumber(interpolatedValue, {
        numerals,
        decimals,
        prefix,
        suffix,
      });
      numEl.style.fontSize = `${Math.round(clamp(minDim * 0.11, 56, 128))}px`;
      numEl.style.fontWeight = "900";
      numEl.style.color = palette.accent;
      numEl.style.fontVariantNumeric = "tabular-nums";
      kpiWrap.appendChild(numEl);

      if (props.delta) {
        const deltaEl = doc.createElement("span");
        deltaEl.className = "sc-scene-badge";
        deltaEl.textContent = String(props.delta);
        deltaEl.style.fontSize = `${Math.round(clamp(minDim * 0.028, 18, 32))}px`;
        kpiWrap.appendChild(deltaEl);
      }

      sceneHostEl.appendChild(kpiWrap);
    } else if (mode === "bar_stagger") {
      const labelsRow = doc.createElement("div");
      labelsRow.setAttribute("dir", "ltr");
      labelsRow.style.position = "absolute";
      labelsRow.style.left = `${Math.round(chartBox.x + chartBox.w * 0.08)}px`;
      labelsRow.style.width = `${Math.round(chartBox.w * 0.84)}px`;
      labelsRow.style.top = `${Math.round(chartBox.y + chartBox.h * 0.84)}px`;
      labelsRow.style.display = "flex";
      labelsRow.style.justifyContent = "space-around";
      labelsRow.style.alignItems = "center";

      for (let i = 0; i < rawBars.length; i += 1) {
        const item = typeof rawBars[i] === "object" && rawBars[i] ? rawBars[i] : { label: String(i + 1), value: rawBars[i] };
        const cell = doc.createElement("div");
        cell.className = "sc-scene-rtl";
        cell.setAttribute("dir", "rtl");
        cell.style.textAlign = "center";
        cell.style.flex = "1 1 0";
        cell.style.fontSize = `${Math.round(clamp(minDim * 0.025, 16, 28))}px`;
        cell.style.fontWeight = "700";
        cell.style.color = palette.text;
        cell.textContent = `${String(item.label || "")} (${formatChartNumber(Number(item.value ?? 0), { numerals, suffix })})`;
        labelsRow.appendChild(cell);
      }
      sceneHostEl.appendChild(labelsRow);
    }
  }

  return { sceneType: "data_kpi_chart", mode, interpolatedValue };
}
