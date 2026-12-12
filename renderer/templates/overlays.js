/**
 * Pure DOM/ESM modular overlay compositor engine for PersianCraft Studio.
 *
 * Security invariants:
 * - Strictly uses `textContent` for all text rendering (NEVER raw markup injection).
 * - Renders `custom_html` exclusively inside a locked `<iframe sandbox="" srcdoc="...">`.
 * - Rejects non-whitelisted asset URLs (no `file://`, `javascript:`, or `..` traversal).
 */

export const SUPPORTED_LAYER_TYPES = Object.freeze([
  "watermark",
  "sponsor_banner",
  "midroll_ad",
  "preroll_ad",
  "cta_endcard",
  "qr_promo",
  "lower_third",
  "progress_bar",
  "rtl_captions",
  "safe_zone_mask",
  "custom_html",
]);

const LTR_ATOM_SRC =
  "(?:[@$€£¥+#](?=[A-Za-z0-9])|[-+](?=[0-9]))?" +
  "[A-Za-z0-9]+" +
  "(?:[._:/\\-+][A-Za-z0-9]+)*" +
  "(?:%|\\+\\+|#)?";
const LTR_RUN_SRC = `${LTR_ATOM_SRC}(?:[ \\u00a0]+${LTR_ATOM_SRC})*`;
const RTL_CHAR_RE = /[\u0600-\u06ff]/;
const PURE_LTR_TOKEN_RE = new RegExp(`^${LTR_RUN_SRC}[.,!?:;…»)\\]]*$`);
const SAFE_CSS_COLOR_RE =
  /^(?:#[0-9a-fA-F]{3,8}|rgba?\(\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*\d{1,3}(?:\s*,\s*(?:0|1|0?\.\d+))?\s*\))$/;
const FORWARD_PERSIAN_PARTICLES = new Set(["در", "به", "از", "با", "تا", "که", "و", "یا", "بر", "بی"]);
const BACKWARD_PERSIAN_PARTICLES = new Set(["را"]);
const EDGE_PUNCT_CHARS = new Set(".,،؛!؟:…«»\"'()[]{}");
const SCRIPT_TAG_RE = /<\s*\/?\s*script[^>]*>/gi;
const EVENT_HANDLER_RE = /\bon[a-z]+\s*=/gi;
const JS_SCHEME_RE = /javascript\s*:/gi;

/**
 * Fallback universal safe area synchronized with `config/safe_zones.json`.
 */
export const DEFAULT_UNIVERSAL_SAFE_AREA = Object.freeze({
  x: 60,
  y: 250,
  width: 840,
  height: 1120,
});

/**
 * Clamp a number to [min, max].
 * @param {number} value
 * @param {number} min
 * @param {number} max
 * @returns {number}
 */
function clamp(value, min, max) {
  return Math.min(Math.max(value, min), max);
}

/**
 * Check whether an overlay layer is active at `timeMs`.
 * Uses half-open [start_ms, end_ms) intervals when `end_ms` is finite so
 * adjacent back-to-back layers never double-stack on exact boundary frames.
 *
 * @param {object} layer
 * @param {number} timeMs
 * @returns {boolean}
 */
export function isLayerVisibleAt(layer, timeMs) {
  if (!layer || layer.enabled === false) {
    return false;
  }
  const t = Number(timeMs);
  if (!Number.isFinite(t) || t < 0) {
    return false;
  }

  const win = layer.time_window || { start_ms: 0, end_ms: null };
  const startMs = Number(win.start_ms ?? 0);
  const rawEnd = win.end_ms;
  const endMs = rawEnd === null || rawEnd === undefined ? null : Number(rawEnd);

  if (!Number.isFinite(startMs) || t < startMs) {
    return false;
  }
  if (endMs !== null && Number.isFinite(endMs)) {
    return t < endMs;
  }
  return true;
}

/**
 * Find the active word index in a `WordTimelineV1` at `timeMs`.
 * Returns -1 when no word is currently active.
 *
 * @param {object | null | undefined} timeline
 * @param {number} timeMs
 * @returns {number}
 */
export function findActiveWordIndex(timeline, timeMs) {
  const words = Array.isArray(timeline?.words) ? timeline.words : [];
  if (words.length === 0) {
    return -1;
  }
  const t = Number(timeMs);
  for (let i = 0; i < words.length; i += 1) {
    const w = words[i];
    const start = Number(w.start_ms ?? 0);
    const end = Number(w.end_ms ?? start);
    const isLast = i === words.length - 1;
    if (t >= start && (t < end || (isLast && t <= end))) {
      return i;
    }
  }
  return -1;
}

/**
 * Validate a relative or `/assets/...` whitelisted local asset path served by the localhost render server.
 * Accepts clean relative refs like `"vault/logo.png"` and resolves them to `"/assets/vault/logo.png"`,
 * while preserving `"/assets/..."` refs and rejecting traversal, null bytes, backslashes, and URI schemes.
 * @param {unknown} ref
 * @returns {string | null}
 */
export function sanitizeAssetRef(ref) {
  if (typeof ref !== "string") {
    return null;
  }
  const trimmed = ref.trim();
  if (!trimmed) {
    return null;
  }

  let decoded;
  try {
    decoded = decodeURIComponent(trimmed);
  } catch {
    return null;
  }

  for (const candidate of [trimmed, decoded]) {
    if (
      candidate.includes("\0") ||
      candidate.includes("\\") ||
      candidate.includes("://") ||
      candidate.startsWith("//") ||
      /^[a-zA-Z][a-zA-Z0-9+.-]*:/.test(candidate)
    ) {
      return null;
    }
    if (candidate.split("/").some((seg) => seg === "..")) {
      return null;
    }
  }

  if (trimmed.startsWith("/assets/")) {
    const rest = trimmed.slice("/assets/".length);
    return rest && !rest.startsWith("/") ? trimmed : null;
  }
  if (trimmed.startsWith("/")) {
    return null;
  }
  return `/assets/${trimmed}`;
}

/**
 * Validate a CSS color against a strict hex/rgb/rgba allowlist to block CSS injection.
 * @param {unknown} value
 * @returns {string | null}
 */
export function sanitizeCssColor(value) {
  if (typeof value !== "string") {
    return null;
  }
  const trimmed = value.trim();
  return SAFE_CSS_COLOR_RE.test(trimmed) ? trimmed : null;
}

/**
 * Return true if a caption word is a pure LTR Latin/numeric token with no RTL letters.
 * @param {unknown} text
 * @returns {boolean}
 */
function isPureLtrToken(text) {
  const trimmed = String(text ?? "").trim();
  return Boolean(trimmed) && !RTL_CHAR_RE.test(trimmed) && PURE_LTR_TOKEN_RE.test(trimmed);
}

/**
 * Strip leading/trailing punctuation from a caption word object for particle checks.
 * @param {object} wordObj
 * @returns {string}
 */
function captionWordCore(wordObj) {
  const raw = String(wordObj?.display_word || wordObj?.word || "").trim();
  let start = 0;
  let end = raw.length;
  while (start < end && EDGE_PUNCT_CHARS.has(raw[start])) {
    start += 1;
  }
  while (end > start && EDGE_PUNCT_CHARS.has(raw[end - 1])) {
    end -= 1;
  }
  return raw.slice(start, end);
}

/**
 * Partition caption words into ergonomic chunks (default 3 words) without ending on
 * forward-binding Persian particles or starting a chunk on postposition "را".
 * @param {Array<object>} words
 * @param {number} [maxWordsPerChunk=3]
 * @returns {Array<{ start: number, end: number }>}
 */
export function computeCaptionChunks(words, maxWordsPerChunk = 3) {
  const chunkSize = Math.max(1, Number(maxWordsPerChunk || 3));
  const chunks = [];
  let start = 0;

  while (start < words.length) {
    let end = Math.min(words.length, start + chunkSize);
    if (end < words.length) {
      while (end > start + 1 && FORWARD_PERSIAN_PARTICLES.has(captionWordCore(words[end - 1]))) {
        end -= 1;
      }
      while (
        end < words.length &&
        FORWARD_PERSIAN_PARTICLES.has(captionWordCore(words[end - 1]))
      ) {
        end += 1;
      }
      if (end < words.length && BACKWARD_PERSIAN_PARTICLES.has(captionWordCore(words[end]))) {
        end += 1;
      }
    }
    chunks.push({ start, end });
    start = end;
  }

  return chunks;
}

/**
 * Defense-in-depth sanitizer for sandboxed iframe `srcdoc` content.
 * @param {unknown} rawHtml
 * @returns {string}
 */
function sanitizeSrcdocHtml(rawHtml) {
  const text = String(rawHtml ?? "");
  return text
    .replace(SCRIPT_TAG_RE, "")
    .replace(EVENT_HANDLER_RE, "data-blocked=")
    .replace(JS_SCHEME_RE, "blocked:");
}

/**
 * Append a text run safely via `textContent`, isolating multi-word Latin/numeric/currency runs
 * inside a single `<bdi dir="ltr">` matching `persiancraft/core/persian.py` for clean RTL BiDi rendering.
 *
 * @param {Document} doc
 * @param {Element} parent
 * @param {string} text
 */
export function appendBidiText(doc, parent, text) {
  const str = String(text ?? "");
  if (!str) {
    return;
  }
  const ltrRunRe = new RegExp(LTR_RUN_SRC, "g");
  let cursor = 0;
  let match;
  while ((match = ltrRunRe.exec(str)) !== null) {
    if (match.index > cursor) {
      parent.appendChild(doc.createTextNode(str.slice(cursor, match.index)));
    }
    const bdi = doc.createElement("bdi");
    bdi.setAttribute("dir", "ltr");
    bdi.textContent = match[0];
    parent.appendChild(bdi);
    cursor = ltrRunRe.lastIndex;
  }
  if (cursor < str.length) {
    parent.appendChild(doc.createTextNode(str.slice(cursor)));
  }
}

/**
 * Create a styled element with safe `textContent`.
 * @param {Document} doc
 * @param {string} tag
 * @param {string} className
 * @param {string} [text]
 * @returns {Element}
 */
function createEl(doc, tag, className, text) {
  const el = doc.createElement(tag);
  if (className) {
    el.className = className;
  }
  if (text !== undefined && text !== null) {
    el.textContent = String(text);
  }
  return el;
}

/**
 * Append paid-promotion disclosure badge when `layer.is_paid_promotion` is true.
 * @param {Document} doc
 * @param {Element} container
 * @param {object} layer
 */
function maybeAppendDisclosureBadge(doc, container, layer) {
  if (!layer.is_paid_promotion) {
    return;
  }
  const label = String(layer.props?.disclosure_label || "Paid Promotion");
  const badge = createEl(doc, "span", "sc-disclosure-badge", label);
  container.appendChild(badge);
}

/**
 * Deterministic 7x7 pseudo-QR visual matrix derived from target URL string.
 * @param {Document} doc
 * @param {string} targetUrl
 * @returns {Element}
 */
function buildDeterministicQrBox(doc, targetUrl) {
  const box = createEl(doc, "div", "sc-qr-box");
  let hash = 2166136261;
  for (let i = 0; i < targetUrl.length; i += 1) {
    hash ^= targetUrl.charCodeAt(i);
    hash = Math.imul(hash, 16777619) >>> 0;
  }

  for (let row = 0; row < 7; row += 1) {
    for (let col = 0; col < 7; col += 1) {
      const isCorner =
        (row < 2 && col < 2) ||
        (row < 2 && col > 4) ||
        (row > 4 && col < 2);
      const bitIndex = (row * 7 + col) % 31;
      const isDark = isCorner || (((hash >>> bitIndex) ^ (row + col)) & 1) === 1;
      const cell = createEl(doc, "span", isDark ? "sc-qr-cell sc-qr-cell--dark" : "sc-qr-cell");
      box.appendChild(cell);
    }
  }
  return box;
}

/**
 * Render an individual layer's inner DOM structure safely using `textContent`.
 *
 * @param {Document} doc
 * @param {Element} el
 * @param {object} layer
 * @param {object} graph
 * @param {number} timeMs
 * @param {object | null | undefined} timeline
 */
function populateLayerContent(doc, el, layer, graph, timeMs, timeline) {
  const props = layer.props && typeof layer.props === "object" ? layer.props : {};
  const lt = String(layer.layer_type || "");

  switch (lt) {
    case "watermark": {
      const safeAsset = sanitizeAssetRef(layer.asset_ref);
      if (safeAsset) {
        const img = createEl(doc, "img", "sc-watermark-img");
        img.setAttribute("src", safeAsset);
        img.setAttribute("alt", String(props.label || "Watermark"));
        el.appendChild(img);
      }
      const labelText = String(props.label || props.text || "");
      if (labelText) {
        const span = createEl(doc, "span", "sc-watermark-label");
        appendBidiText(doc, span, labelText);
        el.appendChild(span);
      }
      break;
    }

    case "sponsor_banner": {
      const header = createEl(doc, "div", "sc-sponsor-header");
      const nameEl = createEl(doc, "strong", "sc-sponsor-name");
      appendBidiText(doc, nameEl, String(props.sponsor_name || "Sponsor"));
      header.appendChild(nameEl);
      maybeAppendDisclosureBadge(doc, header, layer);
      el.appendChild(header);

      if (props.cta_text) {
        const ctaEl = createEl(doc, "span", "sc-sponsor-cta");
        appendBidiText(doc, ctaEl, String(props.cta_text));
        el.appendChild(ctaEl);
      }
      if (props.promo_code) {
        const codeEl = createEl(doc, "code", "sc-promo-code");
        const bdi = createEl(doc, "bdi", "", String(props.promo_code));
        bdi.setAttribute("dir", "ltr");
        codeEl.appendChild(bdi);
        el.appendChild(codeEl);
      }
      break;
    }

    case "midroll_ad":
    case "preroll_ad": {
      maybeAppendDisclosureBadge(doc, el, layer);
      const sponsor = createEl(doc, "span", "sc-sponsor-name");
      appendBidiText(doc, sponsor, String(props.sponsor_name || "Sponsor"));
      el.appendChild(sponsor);

      if (props.headline) {
        const headline = createEl(doc, "h2", "sc-ad-headline");
        appendBidiText(doc, headline, String(props.headline));
        el.appendChild(headline);
      }
      if (props.cta_text) {
        const cta = createEl(doc, "span", "sc-sponsor-cta");
        appendBidiText(doc, cta, String(props.cta_text));
        el.appendChild(cta);
      }
      if (props.promo_code) {
        const codeEl = createEl(doc, "code", "sc-promo-code");
        const bdi = createEl(doc, "bdi", "", String(props.promo_code));
        bdi.setAttribute("dir", "ltr");
        codeEl.appendChild(bdi);
        el.appendChild(codeEl);
      }
      break;
    }

    case "cta_endcard": {
      const headline = createEl(doc, "h2", "sc-cta-headline");
      appendBidiText(doc, headline, String(props.headline || "Subscribe"));
      el.appendChild(headline);

      if (props.subtitle) {
        const sub = createEl(doc, "span", "sc-cta-subtitle");
        appendBidiText(doc, sub, String(props.subtitle));
        el.appendChild(sub);
      }
      const btn = createEl(doc, "span", "sc-cta-button");
      appendBidiText(doc, btn, String(props.button_label || props.cta_text || "Follow"));
      el.appendChild(btn);
      break;
    }

    case "qr_promo": {
      const targetUrl = String(props.qr_target_url || "");
      el.setAttribute("data-qr-target", targetUrl);
      maybeAppendDisclosureBadge(doc, el, layer);
      el.appendChild(buildDeterministicQrBox(doc, targetUrl || layer.id || "qr"));
      const caption = createEl(doc, "span", "sc-qr-caption");
      appendBidiText(doc, caption, String(props.caption || "Scan QR"));
      el.appendChild(caption);
      break;
    }

    case "lower_third": {
      const title = createEl(doc, "strong", "sc-lower-title");
      appendBidiText(doc, title, String(props.title || props.headline || ""));
      el.appendChild(title);

      if (props.subtitle) {
        const subtitle = createEl(doc, "span", "sc-lower-subtitle");
        appendBidiText(doc, subtitle, String(props.subtitle));
        el.appendChild(subtitle);
      }
      break;
    }

    case "progress_bar": {
      const totalMs = Math.max(1, Number(graph?.total_duration_ms || 1));
      const ratio = clamp(Number(timeMs) / totalMs, 0, 1);
      const pct = `${(ratio * 100).toFixed(3)}%`;

      const track = createEl(doc, "div", "sc-progress-track");
      const safeTrackColor = sanitizeCssColor(props.track_color);
      if (safeTrackColor) {
        track.style.background = safeTrackColor;
      }
      const fill = createEl(doc, "div", "sc-progress-fill");
      fill.style.width = pct;
      fill.setAttribute("data-progress-ratio", ratio.toFixed(4));
      const safeFillColor = sanitizeCssColor(props.fill_color);
      if (safeFillColor) {
        fill.style.background = safeFillColor;
      }
      track.appendChild(fill);
      el.appendChild(track);
      break;
    }

    case "rtl_captions": {
      const isLtrCaption = props.lang === "en";
      el.setAttribute("dir", isLtrCaption ? "ltr" : "rtl");
      const line = createEl(doc, "div", "sc-caption-line");
      const words = Array.isArray(timeline?.words) ? timeline.words : [];

      if (words.length > 0) {
        const activeIdx = findActiveWordIndex(timeline, timeMs);
        const chunkSize = Math.max(1, Number(props.max_words_per_chunk || 3));

        let anchorIdx = activeIdx;
        if (anchorIdx < 0) {
          // Find the most recent spoken word so captions stay steady between brief pauses
          for (let i = words.length - 1; i >= 0; i -= 1) {
            if (Number(words[i].start_ms ?? 0) <= timeMs) {
              anchorIdx = i;
              break;
            }
          }
        }

        if (anchorIdx >= 0) {
          const chunks = computeCaptionChunks(words, chunkSize);
          const activeChunk =
            chunks.find((c) => anchorIdx >= c.start && anchorIdx < c.end) ||
            chunks[chunks.length - 1];

          const buildWordSpan = (wordIdx, insideLtrGroup) => {
            const w = words[wordIdx];
            const isActive = wordIdx === activeIdx;
            const isSpoken = !isActive && Number(w.end_ms ?? 0) <= timeMs;
            const tokenClass = isActive
              ? "sc-caption-word sc-caption-word--active"
              : isSpoken
                ? "sc-caption-word sc-caption-word--spoken"
                : "sc-caption-word";
            const wordSpan = createEl(doc, "span", tokenClass);
            if (isActive) {
              wordSpan.setAttribute("data-active", "true");
            }
            const displayWord = String(w.display_word || w.word || "");
            const textSpan = createEl(doc, "span", "sc-caption-word-text sc-fa-outline");
            if (insideLtrGroup) {
              textSpan.textContent = displayWord;
            } else {
              appendBidiText(doc, textSpan, displayWord);
            }
            wordSpan.appendChild(textSpan);
            return wordSpan;
          };

          let i = activeChunk.start;
          while (i < activeChunk.end) {
            if (i > activeChunk.start) {
              line.appendChild(doc.createTextNode(" "));
            }
            const curWord = String(words[i].display_word || words[i].word || "");
            if (!isLtrCaption && isPureLtrToken(curWord)) {
              let j = i + 1;
              while (
                j < activeChunk.end &&
                isPureLtrToken(words[j].display_word || words[j].word || "")
              ) {
                j += 1;
              }
              if (j - i >= 2) {
                const ltrGroup = createEl(doc, "bdi", "sc-ltr-group");
                ltrGroup.setAttribute("dir", "ltr");
                for (let k = i; k < j; k += 1) {
                  if (k > i) {
                    ltrGroup.appendChild(doc.createTextNode(" "));
                  }
                  ltrGroup.appendChild(buildWordSpan(k, true));
                }
                line.appendChild(ltrGroup);
                i = j;
                continue;
              }
            }
            line.appendChild(buildWordSpan(i, false));
            i += 1;
          }
        }
      } else if (props.text) {
        const fallbackSpan = createEl(doc, "span", "sc-caption-word");
        const fallbackText = createEl(doc, "span", "sc-caption-word-text sc-fa-outline");
        appendBidiText(doc, fallbackText, String(props.text));
        fallbackSpan.appendChild(fallbackText);
        line.appendChild(fallbackSpan);
      }

      el.appendChild(line);
      break;
    }

    case "safe_zone_mask": {
      const area = graph?.safe_area || DEFAULT_UNIVERSAL_SAFE_AREA;
      const box = createEl(doc, "div", "sc-safe-zone-box");
      box.style.left = `${Number(area.x)}px`;
      box.style.top = `${Number(area.y)}px`;
      box.style.width = `${Number(area.width)}px`;
      box.style.height = `${Number(area.height)}px`;

      const label = createEl(
        doc,
        "span",
        "sc-safe-zone-label",
        `SAFE ZONE: ${String(graph?.safe_zone_profile || "universal")}`,
      );
      box.appendChild(label);
      el.appendChild(box);
      break;
    }

    case "custom_html": {
      // Strictly isolated iframe with empty sandbox attribute (no scripts, no same-origin)
      const iframe = createEl(doc, "iframe", "sc-custom-html-frame");
      iframe.setAttribute("sandbox", "");
      iframe.setAttribute("referrerpolicy", "no-referrer");
      iframe.setAttribute("title", `Custom overlay ${String(layer.id || "")}`);
      iframe.srcdoc = sanitizeSrcdocHtml(props.html || "");
      el.appendChild(iframe);
      break;
    }

    default: {
      const fallback = createEl(doc, "span", "sc-layer-fallback");
      appendBidiText(doc, fallback, String(props.text || props.label || lt));
      el.appendChild(fallback);
      break;
    }
  }
}

/**
 * Clear all children from a DOM container safely without raw markup assignment.
 * @param {Element} rootEl
 */
function clearChildren(rootEl) {
  if (typeof rootEl.replaceChildren === "function") {
    rootEl.replaceChildren();
    return;
  }
  while (rootEl.firstChild) {
    rootEl.removeChild(rootEl.firstChild);
  }
}

/**
 * Render all active layers of `CompositionGraphV1` into `rootEl` at `timeMs`.
 *
 * @param {Element} rootEl
 * @param {object} graph
 * @param {number} timeMs
 * @param {object | null} [timeline=null]
 * @returns {{ renderedIds: string[], count: number }}
 */
export function renderCompositionLayers(rootEl, graph, timeMs, timeline = null) {
  if (!rootEl) {
    throw new TypeError("rootEl is required");
  }
  clearChildren(rootEl);

  const layers = Array.isArray(graph?.layers) ? graph.layers : [];
  const doc = rootEl.ownerDocument || (typeof document !== "undefined" ? document : null);
  if (!doc) {
    throw new Error("A DOM document (rootEl.ownerDocument or global document) is required");
  }

  const ordered = [...layers].sort((a, b) => {
    const zDiff = Number(a.z_index ?? 0) - Number(b.z_index ?? 0);
    if (zDiff !== 0) {
      return zDiff;
    }
    const startDiff =
      Number(a.time_window?.start_ms ?? 0) - Number(b.time_window?.start_ms ?? 0);
    if (startDiff !== 0) {
      return startDiff;
    }
    return String(a.id || "").localeCompare(String(b.id || ""));
  });

  const renderedIds = [];

  for (const layer of ordered) {
    if (!isLayerVisibleAt(layer, timeMs)) {
      continue;
    }

    const layerType = String(layer.layer_type || "unknown");
    const layerEl = createEl(doc, "div", `sc-layer sc-layer-${layerType}`);
    layerEl.setAttribute("data-layer-id", String(layer.id || ""));
    layerEl.setAttribute("data-layer-type", layerType);
    if (layer.source) {
      layerEl.setAttribute("data-source", String(layer.source));
    }

    const rect = layer.rect;
    if (rect && typeof rect === "object") {
      layerEl.style.left = `${Number(rect.x ?? 0)}px`;
      layerEl.style.top = `${Number(rect.y ?? 0)}px`;
      layerEl.style.width = `${Number(rect.width ?? 0)}px`;
      layerEl.style.height = `${Number(rect.height ?? 0)}px`;
    }

    layerEl.style.zIndex = String(Number(layer.z_index ?? 50));
    layerEl.style.opacity = String(clamp(Number(layer.opacity ?? 1), 0, 1));

    populateLayerContent(doc, layerEl, layer, graph, timeMs, timeline);
    rootEl.appendChild(layerEl);
    renderedIds.push(String(layer.id || ""));
  }

  return { renderedIds, count: renderedIds.length };
}
