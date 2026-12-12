/**
 * Code Walkthrough Scene — Studio IDE / terminal code editor card (`dir="ltr"`, `unicode-bidi: isolate`)
 * with progressive deterministic line spotlight, safe token coloring via `textContent`,
 * and an accompanying Persian RTL callout banner (`dir="rtl"`, `lang="fa"`).
 *
 * Zero external dependencies — pure ESM, 100% deterministic for arbitrary random-access seeking.
 */

import { evaluateSpringAt } from "../engine/spring.mjs";

export const SCENE_ID = "code_walkthrough";

const MAX_CODE_LINES = 18;

const DEFAULT_PALETTE = Object.freeze({
  bg: "#090f1d",
  bg_end: "#111b2e",
  surface: "rgba(15, 23, 42, 0.92)",
  elevated: "rgba(30, 41, 59, 0.96)",
  primary: "#38bdf8",
  accent: "#facc15",
  text: "#f8fafc",
  text_muted: "#94a3b8",
  active_ink: "#090f1d",
  border: "rgba(148, 163, 184, 0.32)",
});

const CSS_GRADIENT_RE = /^(?:repeating-)?(?:linear|radial|conic)-gradient\s*\(/i;

const CODE_KEYWORDS = new Set([
  "async",
  "await",
  "break",
  "case",
  "catch",
  "class",
  "const",
  "continue",
  "def",
  "default",
  "elif",
  "else",
  "enum",
  "except",
  "export",
  "false",
  "False",
  "finally",
  "fn",
  "for",
  "from",
  "function",
  "if",
  "impl",
  "import",
  "in",
  "interface",
  "is",
  "let",
  "match",
  "new",
  "None",
  "not",
  "null",
  "or",
  "and",
  "pass",
  "pub",
  "raise",
  "return",
  "self",
  "struct",
  "switch",
  "throw",
  "true",
  "True",
  "try",
  "type",
  "undefined",
  "var",
  "while",
  "with",
  "yield",
]);

const DEFAULT_SNIPPET = Object.freeze([
  "# PersianCraft deterministic frame render",
  "def render_beat(beat_id: str, progress: float) -> dict:",
  '    scene = resolve_scene("code_walkthrough")',
  "    frame = scene.evaluate(progress=progress)",
  '    return {"beat": beat_id, "ok": True, "frame": frame}',
]);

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
 * Parse and cap code lines safely from `props.lines` or `props.code`.
 * @param {object} props
 * @returns {string[]}
 */
function resolveCodeLines(props) {
  if (Array.isArray(props.lines) && props.lines.length > 0) {
    return props.lines.slice(0, MAX_CODE_LINES).map((line) => String(line ?? ""));
  }
  if (typeof props.code === "string" && props.code.trim().length > 0) {
    const split = props.code.replace(/\r\n?/g, "\n").split("\n");
    return split.slice(0, MAX_CODE_LINES);
  }
  return [...DEFAULT_SNIPPET];
}

/**
 * Lightweight, zero-dependency, single-pass code line tokenizer producing safe text tokens
 * for comments, strings, keywords, numbers, and plain text.
 *
 * @param {string} line
 * @param {string} language
 * @returns {Array<{ type: "comment" | "string" | "keyword" | "number" | "plain", text: string }>}
 */
export function tokenizeCodeLine(line, language = "python") {
  const src = String(line ?? "");
  if (!src) {
    return [{ type: "plain", text: " " }];
  }

  const lowerLang = String(language || "python").trim().toLowerCase();
  const hashComments =
    lowerLang === "python" ||
    lowerLang === "py" ||
    lowerLang === "bash" ||
    lowerLang === "sh" ||
    lowerLang === "shell" ||
    lowerLang === "yaml" ||
    lowerLang === "yml" ||
    lowerLang === "toml" ||
    lowerLang === "ruby";

  /** @type {Array<{ type: "comment" | "string" | "keyword" | "number" | "plain", text: string }>} */
  const tokens = [];
  let i = 0;
  const len = src.length;

  const pushToken = (type, text) => {
    if (!text) {
      return;
    }
    const prev = tokens[tokens.length - 1];
    if (prev && prev.type === type) {
      prev.text += text;
    } else {
      tokens.push({ type, text });
    }
  };

  while (i < len) {
    const ch = src[i];
    const next = i + 1 < len ? src[i + 1] : "";

    // Line comments (`#` for hash languages, `//` for C-family/JS/TS/Rust/Go)
    if ((hashComments && ch === "#") || (ch === "/" && next === "/")) {
      pushToken("comment", src.slice(i));
      break;
    }

    // Quoted strings (single, double, or template backtick)
    if (ch === '"' || ch === "'" || ch === "`") {
      const quote = ch;
      let j = i + 1;
      while (j < len) {
        if (src[j] === "\\" && j + 1 < len) {
          j += 2;
          continue;
        }
        if (src[j] === quote) {
          j += 1;
          break;
        }
        j += 1;
      }
      pushToken("string", src.slice(i, j));
      i = j;
      continue;
    }

    // Identifiers and keywords
    if ((ch >= "a" && ch <= "z") || (ch >= "A" && ch <= "Z") || ch === "_") {
      let j = i + 1;
      while (
        j < len &&
        ((src[j] >= "a" && src[j] <= "z") ||
          (src[j] >= "A" && src[j] <= "Z") ||
          (src[j] >= "0" && src[j] <= "9") ||
          src[j] === "_")
      ) {
        j += 1;
      }
      const word = src.slice(i, j);
      pushToken(CODE_KEYWORDS.has(word) ? "keyword" : "plain", word);
      i = j;
      continue;
    }

    // Numeric literals
    if (ch >= "0" && ch <= "9") {
      let j = i + 1;
      while (j < len && ((src[j] >= "0" && src[j] <= "9") || src[j] === "." || src[j] === "_")) {
        j += 1;
      }
      pushToken("number", src.slice(i, j));
      i = j;
      continue;
    }

    pushToken("plain", ch);
    i += 1;
  }

  return tokens;
}

/**
 * Determine highlighted 1-based line set and active spotlight line deterministically.
 * @param {number} lineCount
 * @param {unknown} rawHighlightLines
 * @param {number} progress
 * @returns {{ highlightedSet: Set<number>, activeLine: number }}
 */
function resolveLineSpotlight(lineCount, rawHighlightLines, progress) {
  const safeCount = Math.max(1, lineCount);
  const p = clamp(progress, 0, 1);

  if (Array.isArray(rawHighlightLines) && rawHighlightLines.length > 0) {
    const valid = [];
    const seen = new Set();
    for (const item of rawHighlightLines) {
      const n = Math.trunc(Number(item));
      if (Number.isFinite(n) && n >= 1 && n <= safeCount && !seen.has(n)) {
        seen.add(n);
        valid.push(n);
      }
    }
    if (valid.length > 0) {
      valid.sort((a, b) => a - b);
      const focusIdx = Math.min(valid.length - 1, Math.floor(p * valid.length));
      return {
        highlightedSet: new Set(valid),
        activeLine: valid[focusIdx],
      };
    }
  }

  const sweepLine = Math.min(safeCount, Math.floor(p * safeCount) + 1);
  return {
    highlightedSet: new Set([sweepLine]),
    activeLine: sweepLine,
  };
}

/**
 * Render the Code Walkthrough scene deterministically onto Canvas2D + DOM host.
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
  const rawProgress = state?.localProgress ?? state?.progress ?? (Number(state?.localTimeMs ?? state?.timeMs ?? 0) / durationMs);
  const progress = clamp(Number.isFinite(Number(rawProgress)) ? Number(rawProgress) : 0, 0, 1);
  const localTimeMs =
    state?.localTimeMs !== undefined
      ? Math.max(0, Number(state.localTimeMs))
      : hasExplicitProgress
        ? progress * durationMs
        : Math.max(0, Number(state?.timeMs ?? 0));

  const palette = readPalette(state?.theme);
  const props = state?.beat?.props && typeof state.beat.props === "object" ? state.beat.props : {};

  const filename = String(props.filename || props.file || "main.py").trim() || "main.py";
  const language = String(props.language || props.lang || "python").trim() || "python";
  const title = String(props.title || props.headline || "").trim();
  const callout = String(props.callout || props.caption || props.subtitle || "").trim();
  const badge = String(props.badge || props.kicker || "").trim();

  const codeLines = resolveCodeLines(props);
  const { highlightedSet, activeLine } = resolveLineSpotlight(
    codeLines.length,
    props.highlight_lines,
    progress,
  );

  const aspect = width / Math.max(1, height);
  const aspectMode =
    aspect > 1.15 ? "landscape" : aspect >= 0.92 ? "square" : aspect >= 0.72 ? "portrait_4x5" : "portrait_9x16";

  // 1. Canvas2D studio IDE backdrop + deterministic glow & grid lines
  if (ctx) {
    const bgGrad = ctx.createLinearGradient(0, 0, width, height);
    bgGrad.addColorStop(0, palette.bg);
    bgGrad.addColorStop(1, palette.bg_end);
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, width, height);

    ctx.save();
    const glowR = Math.max(width, height) * 0.52;
    const glowY = height * (0.36 + 0.14 * progress);
    const radial = ctx.createRadialGradient(width * 0.5, glowY, 16, width * 0.5, glowY, glowR);
    radial.addColorStop(0, palette.primary);
    radial.addColorStop(1, "rgba(0, 0, 0, 0)");
    ctx.globalAlpha = 0.2;
    ctx.fillStyle = radial;
    ctx.fillRect(0, 0, width, height);
    ctx.restore();

    // Subtle terminal blueprint grid
    ctx.save();
    ctx.strokeStyle = palette.primary;
    ctx.globalAlpha = 0.07;
    ctx.lineWidth = 1;
    const step = Math.max(48, Math.round(Math.min(width, height) * 0.08));
    for (let x = step; x < width; x += step) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
      ctx.stroke();
    }
    for (let y = step; y < height; y += step) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }
    ctx.restore();
  }

  // 2. DOM Studio IDE Editor Card (LTR) + Persian RTL Callout Banner
  if (sceneHostEl && sceneHostEl.ownerDocument) {
    const doc = sceneHostEl.ownerDocument;
    const minDim = Math.min(width, height);
    const isLandscape = aspectMode === "landscape";
    const isTall = aspectMode === "portrait_9x16";

    const enterSpring = evaluateSpringAt({
      from: 0,
      to: 1,
      timeSec: localTimeMs / 1000,
      stiffness: 220,
      damping: 26,
      mass: 1,
      fps: Math.min(60, fps),
    });
    const enterP = clamp(enterSpring.value, 0, 1);

    const stage = doc.createElement("div");
    stage.className = "sc-code-stage";
    stage.setAttribute("data-scene-type", SCENE_ID);
    stage.setAttribute("data-aspect-mode", aspectMode);
    stage.style.position = "absolute";
    stage.style.inset = "0";
    stage.style.display = "flex";
    stage.style.flexDirection = "column";
    stage.style.alignItems = "center";
    stage.style.justifyContent = "center";
    stage.style.paddingTop = `${Math.round(height * (isTall ? 0.11 : 0.06))}px`;
    stage.style.paddingBottom = `${Math.round(height * (isTall ? 0.18 : 0.07))}px`;
    stage.style.paddingLeft = `${Math.round(width * (isLandscape ? 0.06 : 0.05))}px`;
    stage.style.paddingRight = `${Math.round(width * (isLandscape ? 0.06 : 0.05))}px`;
    stage.style.gap = `${Math.round(minDim * (isLandscape ? 0.024 : 0.028))}px`;

    const hasCallout = Boolean(title || callout || badge);
    const calloutPosition = String(props.callout_position || (isLandscape ? "bottom" : "top")).toLowerCase();

    const buildCalloutEl = () => {
      const banner = doc.createElement("div");
      banner.className = "sc-code-callout sc-scene-card sc-scene-rtl";
      banner.setAttribute("dir", "rtl");
      banner.setAttribute("lang", "fa");
      banner.setAttribute("data-role", "callout");
      banner.style.width = isLandscape ? "92%" : "100%";
      banner.style.maxWidth = `${Math.round(width * 0.92)}px`;
      banner.style.padding = `${Math.round(minDim * 0.022)}px ${Math.round(minDim * 0.032)}px`;
      banner.style.background = palette.surface;
      banner.style.borderInlineStart = `${Math.max(5, Math.round(minDim * 0.008))}px solid ${palette.accent}`;
      banner.style.display = "flex";
      banner.style.flexDirection = "column";
      banner.style.gap = `${Math.round(minDim * 0.009)}px`;
      banner.style.opacity = clamp(enterP * 1.15, 0, 1).toFixed(4);
      banner.style.transform = `translate3d(0, ${((1 - enterP) * 20).toFixed(2)}px, 0)`;

      if (badge) {
        const badgeEl = doc.createElement("div");
        badgeEl.className = "sc-code-callout-badge sc-scene-badge";
        badgeEl.setAttribute("dir", "rtl");
        badgeEl.setAttribute("lang", "fa");
        badgeEl.textContent = badge;
        badgeEl.style.alignSelf = "flex-start";
        badgeEl.style.fontSize = `${Math.round(clamp(minDim * 0.024, 14, 28))}px`;
        badgeEl.style.background = palette.accent;
        badgeEl.style.color = palette.active_ink;
        banner.appendChild(badgeEl);
      }

      if (title) {
        const titleEl = doc.createElement("div");
        titleEl.className = "sc-code-callout-title";
        titleEl.setAttribute("dir", "rtl");
        titleEl.setAttribute("lang", "fa");
        titleEl.textContent = title;
        titleEl.style.fontFamily = "var(--sc-font-headline)";
        titleEl.style.fontSize = `${Math.round(clamp(minDim * (isLandscape ? 0.042 : 0.044), 22, 48))}px`;
        titleEl.style.fontWeight = "800";
        titleEl.style.lineHeight = "1.28";
        titleEl.style.color = palette.text;
        banner.appendChild(titleEl);
      }

      if (callout) {
        const bodyEl = doc.createElement("div");
        bodyEl.className = "sc-code-callout-body";
        bodyEl.setAttribute("dir", "rtl");
        bodyEl.setAttribute("lang", "fa");
        bodyEl.textContent = callout;
        bodyEl.style.fontFamily = "var(--sc-font-caption)";
        bodyEl.style.fontSize = `${Math.round(clamp(minDim * (isLandscape ? 0.027 : 0.03), 16, 32))}px`;
        bodyEl.style.lineHeight = "1.42";
        bodyEl.style.color = palette.text_muted;
        banner.appendChild(bodyEl);
      }

      return banner;
    };

    if (hasCallout && calloutPosition === "top") {
      stage.appendChild(buildCalloutEl());
    }

    // Studio IDE Code Editor Card (strictly LTR + unicode-bidi: isolate)
    const editorCard = doc.createElement("div");
    editorCard.className = "sc-code-editor";
    editorCard.setAttribute("dir", "ltr");
    editorCard.setAttribute("data-role", "code-editor");
    editorCard.setAttribute("data-active-line", String(activeLine));
    editorCard.style.direction = "ltr";
    editorCard.style.unicodeBidi = "isolate";
    editorCard.style.width = isLandscape ? "92%" : "100%";
    editorCard.style.maxWidth = `${Math.round(width * 0.92)}px`;
    editorCard.style.borderRadius = `${Math.round(clamp(minDim * 0.022, 12, 24))}px`;
    editorCard.style.background = "rgba(10, 15, 28, 0.96)";
    editorCard.style.border = `2px solid ${palette.border}`;
    editorCard.style.boxShadow = "0 24px 64px rgba(2, 6, 23, 0.65)";
    editorCard.style.overflow = "hidden";
    editorCard.style.fontFamily = "var(--sc-font-mono)";
    editorCard.style.opacity = clamp(enterP * 1.1, 0, 1).toFixed(4);
    editorCard.style.transform = `translate3d(0, ${((1 - enterP) * 28).toFixed(2)}px, 0) scale(${(0.96 + 0.04 * enterP).toFixed(4)})`;

    // macOS / terminal header bar
    const headerBar = doc.createElement("div");
    headerBar.className = "sc-code-header";
    headerBar.setAttribute("dir", "ltr");
    headerBar.style.display = "flex";
    headerBar.style.alignItems = "center";
    headerBar.style.justifyContent = "space-between";
    headerBar.style.padding = `${Math.round(clamp(minDim * 0.015, 10, 18))}px ${Math.round(clamp(minDim * 0.022, 14, 26))}px`;
    headerBar.style.background = palette.elevated;
    headerBar.style.borderBottom = `1px solid ${palette.border}`;

    const dotsWrap = doc.createElement("div");
    dotsWrap.className = "sc-code-dots";
    dotsWrap.style.display = "flex";
    dotsWrap.style.alignItems = "center";
    dotsWrap.style.gap = `${Math.round(clamp(minDim * 0.01, 6, 12))}px`;
    const dotSize = `${Math.round(clamp(minDim * 0.014, 9, 15))}px`;
    for (const dotColor of ["#ff5f56", "#ffbd2e", "#27c93f"]) {
      const dot = doc.createElement("span");
      dot.className = "sc-code-dot";
      dot.style.display = "inline-block";
      dot.style.width = dotSize;
      dot.style.height = dotSize;
      dot.style.borderRadius = "999px";
      dot.style.background = dotColor;
      dotsWrap.appendChild(dot);
    }
    headerBar.appendChild(dotsWrap);

    const filenamePill = doc.createElement("div");
    filenamePill.className = "sc-code-filename";
    filenamePill.setAttribute("dir", "ltr");
    filenamePill.textContent = filename;
    filenamePill.style.padding = "4px 14px";
    filenamePill.style.borderRadius = "999px";
    filenamePill.style.background = "rgba(15, 23, 42, 0.85)";
    filenamePill.style.border = `1px solid ${palette.border}`;
    filenamePill.style.color = palette.text;
    filenamePill.style.fontSize = `${Math.round(clamp(minDim * 0.022, 13, 24))}px`;
    filenamePill.style.fontWeight = "700";
    headerBar.appendChild(filenamePill);

    const langBadge = doc.createElement("div");
    langBadge.className = "sc-code-lang-badge";
    langBadge.setAttribute("dir", "ltr");
    langBadge.textContent = language.toUpperCase();
    langBadge.style.padding = "4px 12px";
    langBadge.style.borderRadius = "8px";
    langBadge.style.background = palette.primary;
    langBadge.style.color = palette.active_ink;
    langBadge.style.fontSize = `${Math.round(clamp(minDim * 0.019, 11, 20))}px`;
    langBadge.style.fontWeight = "800";
    headerBar.appendChild(langBadge);

    editorCard.appendChild(headerBar);

    // Code lines body
    const codeBody = doc.createElement("div");
    codeBody.className = "sc-code-body";
    codeBody.setAttribute("dir", "ltr");
    codeBody.style.direction = "ltr";
    codeBody.style.unicodeBidi = "isolate";
    codeBody.style.padding = `${Math.round(clamp(minDim * 0.018, 12, 22))}px 0`;
    codeBody.style.display = "flex";
    codeBody.style.flexDirection = "column";
    codeBody.style.gap = `${Math.round(clamp(minDim * 0.004, 2, 6))}px`;

    const denseFactor = codeLines.length > 12 ? 0.78 : codeLines.length > 8 ? 0.88 : 1.0;
    const codeFontSize = Math.round(
      clamp(minDim * (isLandscape ? 0.028 : 0.026) * denseFactor, 13, 30),
    );
    const tokenColors = {
      keyword: palette.primary,
      string: palette.accent,
      comment: "#64748b",
      number: "#34d399",
      plain: "#e2e8f0",
    };

    for (let idx = 0; idx < codeLines.length; idx += 1) {
      const lineNum = idx + 1;
      const isHighlighted = highlightedSet.has(lineNum);
      const isActive = lineNum === activeLine;

      const row = doc.createElement("div");
      row.className = isActive
        ? "sc-code-line sc-code-line--active"
        : isHighlighted
          ? "sc-code-line sc-code-line--highlighted"
          : "sc-code-line";
      row.setAttribute("dir", "ltr");
      row.setAttribute("data-line-number", String(lineNum));
      row.setAttribute("data-highlighted", isHighlighted ? "true" : "false");
      row.setAttribute("data-active", isActive ? "true" : "false");
      row.style.display = "flex";
      row.style.alignItems = "baseline";
      row.style.padding = `${Math.round(clamp(minDim * 0.006, 4, 8))}px ${Math.round(clamp(minDim * 0.02, 12, 24))}px`;
      row.style.fontSize = `${codeFontSize}px`;
      row.style.lineHeight = "1.45";
      row.style.borderLeft = isActive
        ? `4px solid ${palette.accent}`
        : isHighlighted
          ? `4px solid ${palette.primary}`
          : "4px solid transparent";
      row.style.background = isActive
        ? "rgba(56, 189, 248, 0.18)"
        : isHighlighted
          ? "rgba(56, 189, 248, 0.10)"
          : "transparent";
      row.style.opacity = isHighlighted ? "1" : "0.48";

      const gutter = doc.createElement("span");
      gutter.className = "sc-code-gutter";
      gutter.textContent = String(lineNum).padStart(2, " ");
      gutter.style.minWidth = `${Math.round(codeFontSize * 2.1)}px`;
      gutter.style.marginRight = `${Math.round(codeFontSize * 0.8)}px`;
      gutter.style.textAlign = "right";
      gutter.style.color = isActive ? palette.accent : "#64748b";
      gutter.style.fontWeight = isActive ? "800" : "500";
      gutter.style.userSelect = "none";
      row.appendChild(gutter);

      const lineContent = doc.createElement("div");
      lineContent.className = "sc-code-content";
      lineContent.setAttribute("dir", "ltr");
      lineContent.style.whiteSpace = "pre-wrap";
      lineContent.style.wordBreak = "break-word";
      lineContent.style.flex = "1";

      const tokens = tokenizeCodeLine(codeLines[idx], language);
      for (const tok of tokens) {
        const span = doc.createElement("span");
        span.className = `sc-code-tok sc-code-tok--${tok.type}`;
        span.textContent = tok.text;
        span.style.color = tokenColors[tok.type] || tokenColors.plain;
        if (tok.type === "keyword") {
          span.style.fontWeight = "700";
        } else if (tok.type === "comment") {
          span.style.fontStyle = "italic";
        }
        lineContent.appendChild(span);
      }

      row.appendChild(lineContent);
      codeBody.appendChild(row);
    }

    editorCard.appendChild(codeBody);
    stage.appendChild(editorCard);

    if (hasCallout && calloutPosition !== "top") {
      stage.appendChild(buildCalloutEl());
    }

    sceneHostEl.appendChild(stage);
  }

  return {
    sceneType: SCENE_ID,
    filename,
    language,
    lineCount: codeLines.length,
    highlightedLines: Array.from(highlightedSet).sort((a, b) => a - b),
    activeLine,
    hasCallout: Boolean(title || callout || badge),
    aspectMode,
  };
}
