/**
 * Shared Pure-ESM Defensive Sanitization, DoS Caps, and Safe DOM/BiDi Helpers.
 *
 * Zero external dependencies, deterministic PRNG-free, DOM-safe textContent only.
 * Shared across `mouth_acting.mjs`, `blueprint_puppet.mjs`, and future Pure-ESM
 * engine modules (Stickman, Whiteboard, Charts, 2.5D projection).
 */

export const LIMITS = Object.freeze({
  MAX_ACTORS: 4,
  MAX_ACTIONS_PER_ACTOR: 32,
  MAX_KEYFRAMES: 64,
  MAX_PROPS: 8,
  MAX_SPEECH_BUBBLES: 8,
  MAX_TEXT_LEN: 240,
  MAX_WHITEBOARD_STEPS: 4,
  MAX_STROKES_PER_STEP: 64,
  MAX_WOBBLE_SEGMENTS: 128,
  MAX_TOTAL_SEGMENTS: 1024,
  MAX_CHART_POINTS: 64,
  MAX_DONUT_SLICES: 12,
  MAX_MAP_REGIONS: 12,
  MAX_3D_VERTS: 512,
  MAX_3D_FACES: 256,
  MAX_4D_VERTS: 64,
  MAX_4D_EDGES: 128,
  MAX_4D_FACES: 64,
  MAX_PARTICLES: 150,
  MAX_SCENE_FX_ACTIVE: 2,
  MAX_ONION_ECHOES: 3,
  MAX_VISEME_CUES: 4096,
  MAX_OBJECT_DEPTH: 16,
});

export const FORBIDDEN_KEYS = Object.freeze(
  new Set(["__proto__", "constructor", "prototype"]),
);

const SAFE_HEX_COLOR_RE = /^#(?:[0-9a-fA-F]{3,4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$/;
const SAFE_RGB_COLOR_RE =
  /^rgba?\(\s*(\d{1,3})\s*,\s*(\d{1,3})\s*,\s*(\d{1,3})(?:\s*,\s*(0|1|0?\.\d+|1\.0+))?\s*\)$/;
const UNSAFE_TEXT_CTRL_RE = /[\u0000-\u0008\u000b\u000c\u000e-\u001f\u007f\u2028\u2029\u202a-\u202e\u2066-\u2069]/g;
const TRAILING_JOINER_RE = /[\u200c\u200d]+$/;
const LTR_ATOM_SRC =
  "(?:" +
  "(?<![A-Za-z0-9\\u06F0-\\u06F9\\u0660-\\u0669])(?:[-+]?[$€£¥]|[-+])(?=[0-9\\u06F0-\\u06F9\\u0660-\\u0669])[0-9\\u06F0-\\u06F9\\u0660-\\u0669]+[A-Za-z0-9]*" +
  "|(?:(?<![A-Za-z0-9\\u06F0-\\u06F9\\u0660-\\u0669])(?:[-+]?[$€£¥]|[@#]))?(?:[\\u06F0-\\u06F9\\u0660-\\u0669]+[A-Za-z][A-Za-z0-9]*|[A-Za-z0-9]+)" +
  ")" +
  "(?:[._:/\\-+][A-Za-z0-9\\u06F0-\\u06F9\\u0660-\\u0669]+)*" +
  "(?:%|\\+\\+|#)?";
const LTR_RUN_RE = new RegExp(`${LTR_ATOM_SRC}(?:[ \\u00a0]+${LTR_ATOM_SRC})*`, "g");

/**
 * Clamp a numeric value strictly inside `[min, max]`, rejecting booleans and non-finite inputs.
 *
 * @param {unknown} value
 * @param {number} min
 * @param {number} max
 * @param {number} [fallback=min]
 * @returns {number}
 */
export function finiteClamp(value, min, max, fallback = min) {
  let num;
  if (typeof value === "number") {
    num = value;
  } else if (typeof value === "string") {
    const trimmed = value.trim();
    if (!trimmed) {
      return fallback;
    }
    num = Number(trimmed);
  } else {
    return fallback;
  }
  if (!Number.isFinite(num)) {
    return fallback;
  }
  if (num < min) {
    return min;
  }
  if (num > max) {
    return max;
  }
  return num;
}

/**
 * Safely read a trimmed string config value without coercing null-prototype objects.
 *
 * @param {unknown} value
 * @param {string} [fallback=""]
 * @returns {string}
 */
export function safeString(value, fallback = "") {
  if (typeof value !== "string") {
    return fallback;
  }
  const trimmed = value.trim();
  return trimmed || fallback;
}

/**
 * Return the first argument that is a non-blank string, so empty-string config keys
 * (e.g. `{ id: "", code: "F01" }`) fall through to the next candidate instead of shadowing it.
 *
 * @param {...unknown} values
 * @returns {string | undefined}
 */
export function firstNonEmptyString(...values) {
  for (const v of values) {
    if (typeof v === "string" && v.trim()) {
      return v;
    }
  }
  return undefined;
}

/**
 * Validate a strict CSS solid/alpha color (`#hex`, `rgb()`, `rgba()`) safe for Canvas2D
 * `addColorStop` and style assignments (rejects `;`, `}`, `url(...)`, and out-of-range channels).
 *
 * @param {unknown} value
 * @param {string | null} [fallback=null]
 * @returns {string | null}
 */
export function sanitizeCssColor(value, fallback = null) {
  if (typeof value !== "string") {
    return fallback;
  }
  const trimmed = value.trim();
  if (!trimmed || trimmed.length > 64) {
    return fallback;
  }
  if (SAFE_HEX_COLOR_RE.test(trimmed)) {
    return trimmed;
  }
  const match = SAFE_RGB_COLOR_RE.exec(trimmed);
  if (!match) {
    return fallback;
  }
  const r = Number(match[1]);
  const g = Number(match[2]);
  const b = Number(match[3]);
  if (r > 255 || g > 255 || b > 255) {
    return fallback;
  }
  if (match[4] !== undefined) {
    const a = Number(match[4]);
    if (!Number.isFinite(a) || a < 0 || a > 1) {
      return fallback;
    }
    return `rgba(${r}, ${g}, ${b}, ${a})`;
  }
  return `rgb(${r}, ${g}, ${b})`;
}

/**
 * Strip NUL/control/UTS#55/BiDi-override characters and bound text length while preserving
 * Persian ZWNJ (`\u200c`) and ZWJ (`\u200d`). Only strings, numbers and booleans are coerced
 * (objects, including null-prototype objects, yield `""`). Truncation never leaves a lone
 * UTF-16 high surrogate or a dangling trailing ZWNJ/ZWJ.
 *
 * @param {unknown} value
 * @param {number} [maxLen=LIMITS.MAX_TEXT_LEN]
 * @returns {string}
 */
export function sanitizeText(value, maxLen = LIMITS.MAX_TEXT_LEN) {
  const kind = typeof value;
  if (kind !== "string" && kind !== "number" && kind !== "boolean") {
    return "";
  }
  const limit = Math.max(0, Math.trunc(finiteClamp(maxLen, 0, 4096, LIMITS.MAX_TEXT_LEN)));
  const cleaned = String(value).replace(UNSAFE_TEXT_CTRL_RE, "").trim();
  if (cleaned.length <= limit) {
    return cleaned;
  }
  let out = cleaned.slice(0, limit);
  const lastCode = out.length > 0 ? out.charCodeAt(out.length - 1) : 0;
  if (lastCode >= 0xd800 && lastCode <= 0xdbff) {
    out = out.slice(0, -1);
  }
  return out.replace(TRAILING_JOINER_RE, "");
}

/**
 * Recursively copy plain objects/arrays while stripping `__proto__`, `constructor`, and
 * `prototype` keys and bounding recursion depth to prevent prototype pollution and stack DoS.
 *
 * @param {unknown} raw
 * @param {number} [maxDepth=LIMITS.MAX_OBJECT_DEPTH]
 * @returns {Record<string, unknown>}
 */
export function safePlainObject(raw, maxDepth = LIMITS.MAX_OBJECT_DEPTH) {
  const NON_FINITE = Symbol("non_finite");
  const cap = Math.max(1, Math.trunc(finiteClamp(maxDepth, 1, 32, LIMITS.MAX_OBJECT_DEPTH)));

  function cloneValue(val, depth) {
    if (val === null || val === undefined) {
      return val;
    }
    const kind = typeof val;
    if (kind === "string" || kind === "boolean") {
      return val;
    }
    if (kind === "number") {
      return Number.isFinite(val) ? val : NON_FINITE;
    }
    if (depth >= cap) {
      return Array.isArray(val) ? [] : {};
    }
    if (Array.isArray(val)) {
      // Arrays keep positional semantics: non-finite numbers collapse to 0.
      return val.map((item) => {
        const cloned = cloneValue(item, depth + 1);
        return cloned === NON_FINITE ? 0 : cloned;
      });
    }
    if (kind === "object") {
      const out = Object.create(null);
      for (const [key, item] of Object.entries(val)) {
        if (FORBIDDEN_KEYS.has(key)) {
          continue;
        }
        const cloned = cloneValue(item, depth + 1);
        // Object keys holding NaN/±Infinity are dropped so `?? fallback` reads still apply.
        if (cloned !== NON_FINITE) {
          out[key] = cloned;
        }
      }
      return out;
    }
    return undefined;
  }

  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return Object.create(null);
  }
  return /** @type {Record<string, unknown>} */ (cloneValue(raw, 0));
}

/**
 * Append Persian/LTR mixed text safely via DOM textContent only, wrapping Latin/digit runs in
 * `<bdi dir="ltr">` and gracefully surviving minimal Node mock DOMs lacking `createTextNode`.
 *
 * @param {Document | null | undefined} doc
 * @param {HTMLElement | null | undefined} parent
 * @param {unknown} rawText
 * @param {number} [maxLen=LIMITS.MAX_TEXT_LEN]
 */
export function appendBidiTextSafe(doc, parent, rawText, maxLen = LIMITS.MAX_TEXT_LEN) {
  if (!doc || !parent) {
    return;
  }
  const text = sanitizeText(rawText, maxLen);
  if (!text) {
    return;
  }
  const hasCreateTextNode = typeof doc.createTextNode === "function";
  const hasCreateElement = typeof doc.createElement === "function";
  if (!hasCreateElement) {
    parent.textContent = text;
    return;
  }

  let lastIdx = 0;
  LTR_RUN_RE.lastIndex = 0;
  let match = LTR_RUN_RE.exec(text);
  if (!match) {
    if (hasCreateTextNode) {
      parent.appendChild(doc.createTextNode(text));
    } else {
      const span = doc.createElement("span");
      span.textContent = text;
      parent.appendChild(span);
    }
    return;
  }

  while (match) {
    if (match.index > lastIdx) {
      const chunk = text.slice(lastIdx, match.index);
      if (hasCreateTextNode) {
        parent.appendChild(doc.createTextNode(chunk));
      } else {
        const span = doc.createElement("span");
        span.textContent = chunk;
        parent.appendChild(span);
      }
    }
    const bdi = doc.createElement("bdi");
    if (typeof bdi.setAttribute === "function") {
      bdi.setAttribute("dir", "ltr");
    }
    bdi.textContent = match[0];
    parent.appendChild(bdi);
    lastIdx = match.index + match[0].length;
    match = LTR_RUN_RE.exec(text);
  }

  if (lastIdx < text.length) {
    const tail = text.slice(lastIdx);
    if (hasCreateTextNode) {
      parent.appendChild(doc.createTextNode(tail));
    } else {
      const span = doc.createElement("span");
      span.textContent = tail;
      parent.appendChild(span);
    }
  }
}

const ALLOWED_FONT_FAMILIES = new Set([
  "vazirmatn",
  "lalezar",
  "jetbrains mono",
  "ibm plex mono",
  "ibm plex sans arabic",
  "handjet",
  "montserrat",
  "inter",
  "playfair display",
  "noto sans arabic",
  "noto naskh arabic",
  "shabnam",
  "sahel",
  "estedad",
  "samim",
  "gulzar",
  "amiri",
  "marhey",
  "baloo bhaijaan 2",
  "rubik",
  "mikhak",
  "changa",
  "tahoma",
  "system-ui",
  "sans-serif",
  "serif",
  "monospace",
  "ui-monospace",
]);

const UNSAFE_FONT_RE = /[;{}<>\\]|url\s*\(|expression\s*\(|@import|javascript:|[\r\n\0]/i;

/**
 * Sanitize a CSS font-family stack against the strict PersianCraft allowlist
 * so malformed inputs never collapse Canvas2D `ctx.font` to `10px sans-serif`.
 */
export function sanitizeFontFamily(rawFont, fallback = "Lalezar, Vazirmatn, sans-serif") {
  if (typeof rawFont !== "string") return fallback;
  const trimmed = rawFont.trim();
  if (!trimmed || trimmed.length > 160 || UNSAFE_FONT_RE.test(trimmed)) return fallback;
  const parts = trimmed
    .split(",")
    .map((p) => p.trim())
    .filter(Boolean);
  if (parts.length === 0 || parts.length > 8) return fallback;
  const out = [];
  for (const token of parts) {
    const clean = token.replace(/^['"]|['"]$/g, "").trim();
    if (!clean || !ALLOWED_FONT_FAMILIES.has(clean.toLowerCase())) return fallback;
    out.push(clean.includes(" ") ? `"${clean}"` : clean);
  }
  return out.join(", ");
}
