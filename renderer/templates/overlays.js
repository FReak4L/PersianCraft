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

export const SUPPORTED_CAPTION_STYLES = Object.freeze([
  "pill_highlight",
  "bold_outline",
  "gold_bar",
  "ticker_badge",
  "comic_burst",
  "swiss_underline",
  "terminal_cursor",
]);

const CAPTION_STYLE_SET = new Set(SUPPORTED_CAPTION_STYLES);

function resolveSafeCaptionStyle(rawStyle) {
  const s = typeof rawStyle === "string" ? rawStyle.trim().toLowerCase() : "";
  return CAPTION_STYLE_SET.has(s) ? s : "pill_highlight";
}

const LTR_ATOM_SRC =
  "(?:" +
  "(?<![A-Za-z0-9\\u06F0-\\u06F9\\u0660-\\u0669])(?:[-+]?[$€£¥]|[-+])(?=[0-9\\u06F0-\\u06F9\\u0660-\\u0669])[0-9\\u06F0-\\u06F9\\u0660-\\u0669]+[A-Za-z0-9]*" +
  "|(?:(?<![A-Za-z0-9\\u06F0-\\u06F9\\u0660-\\u0669])(?:[-+]?[$€£¥]|[@#]))?(?:[\\u06F0-\\u06F9\\u0660-\\u0669]+[A-Za-z][A-Za-z0-9]*|[A-Za-z0-9]+)" +
  ")" +
  "(?:[._:/\\-+][A-Za-z0-9\\u06F0-\\u06F9\\u0660-\\u0669]+)*" +
  "(?:%|\\+\\+|#)?";
const LTR_RUN_SRC = `${LTR_ATOM_SRC}(?:[ \\u00a0]+${LTR_ATOM_SRC})*`;
const RTL_CHAR_RE = /[\u0600-\u06ff]/;
const PURE_LTR_TOKEN_RE = new RegExp(`^${LTR_RUN_SRC}[.,!?:;…»)\\]]*$`);
const SAFE_CSS_COLOR_RE =
  /^(?:#[0-9a-fA-F]{3,8}|rgba?\(\s*\d{1,3}\s*,\s*\d{1,3}\s*,\s*\d{1,3}(?:\s*,\s*(?:0|1|0?\.\d+))?\s*\))$/;
const FORWARD_PERSIAN_PARTICLES = new Set(["در", "به", "از", "با", "تا", "که", "و", "یا", "بر", "بی"]);
const BACKWARD_PERSIAN_PARTICLES = new Set(["را"]);
const EDGE_PUNCT_CHARS = new Set(".,،؛!؟:…«»\"'()[]{}");
const CAPTION_EDGE_PUNCT_CHARS = new Set(".,،؛!؟:…«»\"'()[]{}—–-?");
const CAPTION_STRONG_END_PUNCT = new Set([".", "؟", "!", "?", "؛", "—", ":", "…"]);
const CAPTION_COMMA_END_PUNCT = new Set(["،", ","]);
const CAPTION_CONTRASTIVE_CONJUNCTIONS = new Set([
  "اما",
  "ولی",
  "چون",
  "اگر",
  "اگه",
  "تا",
  "بلکه",
  "زیرا",
]);
const CAPTION_COORDINATING_CONJUNCTIONS = new Set(["و", "که", "یا", "پس"]);
const CAPTION_DANGLING_LINE_END = new Set([
  "در",
  "به",
  "از",
  "با",
  "بر",
  "بی",
  "تا",
  "و",
  "که",
  "یا",
  "اما",
  "ولی",
  "برای",
  "روی",
  "زیر",
  "بین",
  "پس",
  "این",
  "آن",
  "هر",
  "یک",
  "همه",
  "چند",
  "خیلی",
  "بسیار",
  "هم",
  "یه",
  "توی",
  "واسه",
  "اون",
  "چون",
  "اگر",
  "اگه",
  "بلکه",
  "درباره",
  "بدون",
]);
const CAPTION_LIGHT_VERB_PREFIXES = [
  "می\u200cکن",
  "کرد",
  "می\u200cشو",
  "شد",
  "می\u200cده",
  "داد",
  "می\u200cگیر",
  "گرفت",
  "می\u200cزن",
  "زد",
  "می\u200cدار",
  "داشت",
  "می\u200cخوا",
  "خواست",
  "می\u200cتوان",
  "توانست",
  "است",
  "هست",
  "بود",
  "باشد",
  "نمی\u200c",
  "می\u200c",
  "میکن",
  "میشو",
  "میده",
  "میگیر",
  "میزن",
  "میدار",
  "میخوا",
  "میتوان",
];
const PERSIAN_VERBAL_PREFIXES = ["می\u200c", "نمی\u200c"];
const PERSIAN_EZAFE_SUFFIXES = ["\u0650", "\u0647\u0654", "\u06c0", "\u0647\u200c\u06cc"];
const PERSIAN_FOLD_MAP = new Map([
  ["\u064a", "\u06cc"],
  ["\u0649", "\u06cc"],
  ["\u06d2", "\u06cc"],
  ["\u06ce", "\u06cc"],
  ["\u0643", "\u06a9"],
  ["\u06aa", "\u06a9"],
  ["\u06be", "\u0647"],
  ["\u06c1", "\u0647"],
  ["\u0629", "\u0647"],
  ["\u06c0", "\u0647\u0654"],
  ["\u0640", ""],
  ["\ufeff", ""],
  ["\u200b", ""],
  ["\u202a", ""],
  ["\u202b", ""],
  ["\u202c", ""],
  ["\u202d", ""],
  ["\u202e", ""],
  ["\u2066", ""],
  ["\u2067", ""],
  ["\u2068", ""],
  ["\u2069", ""],
  ["\u0085", "\n"],
  ["\u2028", "\n"],
  ["\u2029", "\n"],
]);
const PERSIAN_FOLD_RE =
  /[\u064a\u0649\u06d2\u06ce\u0643\u06aa\u06be\u06c1\u0629\u06c0\u0640\ufeff\u200b\u202a-\u202e\u2066-\u2069\u0085\u2028\u2029]/g;
const ARABIC_PRES_FORMS_RE = /[\ufb50-\ufdff\ufe70-\ufeff]+/g;
const ZALGO_COMBINING_RE = /([\u064b-\u065f\u0670\u0300-\u036f]{2})[\u064b-\u065f\u0670\u0300-\u036f]+/g;
const ZWNJ_OR_HORIZ_SPACE_RE = /[ \t\f\v\u200c]+/g;
const PHRASE_WS_RE = /[ \t\r\n\f\v\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]+/g;
const PHRASE_DP_WORK_CAP = 4096;
const CAPTION_SPLIT_CACHE_MAX = 256;
const CAPTION_SPLIT_CACHE_MAX_KEY_LEN = 2048;
const captionSplitCache = new Map();
const atomicUnitSplitCache = new Map();
const DIACRITICS_RE = /[\u064b-\u065f\u0670]/g;
const INVISIBLE_GLYPH_RE = /(?:\u200c|\u200d|[\u064b-\u065f\u0670])/g;
const NUM_ONLY_RE = /^[+-]?[0-9۰-۹٠-٩]+(?:[.,٬٫][0-9۰-۹٠-٩]+)*$/;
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

const SENTENCE_TERMINAL_RE = /[.؟!…]["'»”)\]]*$/;
const DECIMAL_TAIL_RE = /\d\.$/;
const CAPTION_PAUSE_BREAK_MS = 450;

/**
 * Return true when a hard caption chunk boundary must occur between `prevWord` and `curWord`
 * (beat transition, speaker switch, sentence-terminal punctuation, or silence gap > 450ms).
 * @param {object | null | undefined} prevWord
 * @param {object | null | undefined} curWord
 * @returns {boolean}
 */
function hasHardCaptionBoundary(prevWord, curWord) {
  if (!prevWord || !curWord) {
    return false;
  }
  const prevBeat = prevWord.beat_id != null ? String(prevWord.beat_id).trim() : "";
  const curBeat = curWord.beat_id != null ? String(curWord.beat_id).trim() : "";
  if (prevBeat && curBeat && prevBeat !== curBeat) {
    return true;
  }
  const prevSpeaker = prevWord.speaker_id != null ? String(prevWord.speaker_id).trim() : "";
  const curSpeaker = curWord.speaker_id != null ? String(curWord.speaker_id).trim() : "";
  if (prevSpeaker && curSpeaker && prevSpeaker !== curSpeaker) {
    return true;
  }
  const prevEnd = Number(prevWord.end_ms);
  const curStart = Number(curWord.start_ms);
  if (Number.isFinite(prevEnd) && Number.isFinite(curStart) && curStart - prevEnd > CAPTION_PAUSE_BREAK_MS) {
    return true;
  }
  const prevRaw = String(prevWord.display_word || prevWord.word || "").trim();
  if (prevRaw && SENTENCE_TERMINAL_RE.test(prevRaw) && !DECIMAL_TAIL_RE.test(prevRaw)) {
    return true;
  }
  return false;
}

/**
 * Partition caption words into ergonomic chunks (default 3 words) without crossing
 * beat/speaker/sentence/pause boundaries, ending on forward-binding Persian particles,
 * or starting a chunk on postposition "را".
 * @param {Array<object>} words
 * @param {number} [maxWordsPerChunk=3]
 * @returns {Array<{ start: number, end: number }>}
 */
export function computeCaptionChunks(words, maxWordsPerChunk = 3) {
  const chunkSize = Math.max(1, Number(maxWordsPerChunk || 3));
  const chunks = [];
  let segStart = 0;

  while (segStart < words.length) {
    let segEnd = segStart + 1;
    while (segEnd < words.length && !hasHardCaptionBoundary(words[segEnd - 1], words[segEnd])) {
      segEnd += 1;
    }

    let start = segStart;
    while (start < segEnd) {
      let end = Math.min(segEnd, start + chunkSize);
      if (end < segEnd) {
        while (end > start + 1 && FORWARD_PERSIAN_PARTICLES.has(captionWordCore(words[end - 1]))) {
          end -= 1;
        }
        while (
          end < segEnd &&
          FORWARD_PERSIAN_PARTICLES.has(captionWordCore(words[end - 1]))
        ) {
          end += 1;
        }
        if (end < segEnd && BACKWARD_PERSIAN_PARTICLES.has(captionWordCore(words[end]))) {
          end += 1;
        }
      }
      chunks.push({ start, end });
      start = end;
    }

    segStart = segEnd;
  }

  return chunks;
}

/**
 * Normalize Perso-Arabic variants & whitespace while strictly preserving intra-word ZWNJ.
 * Mirrors `persiancraft.core.persian.normalize_persian` for phrase-aware caption wrapping.
 * @param {unknown} rawText
 * @returns {string}
 */
function normalizePersianCaptionText(rawText) {
  const str = String(rawText ?? "");
  if (!str) {
    return "";
  }
  const nfkc = str.replace(ARABIC_PRES_FORMS_RE, (seg) => seg.normalize("NFKC"));
  const folded = nfkc.replace(PERSIAN_FOLD_RE, (ch) => PERSIAN_FOLD_MAP.get(ch) ?? ch);
  const capped = folded.replace(ZALGO_COMBINING_RE, "$1");
  // Linear O(n) single-pass collapse of horizontal ASCII whitespace & ZWNJ runs.
  const zwnjClean = capped.replace(ZWNJ_OR_HORIZ_SPACE_RE, (run) =>
    run.includes("\u200c") ? "\u200c" : " ",
  );
  return zwnjClean.replace(PHRASE_WS_RE, " ").replace(/^ | $/g, "");
}

/**
 * Visible Persian glyph count excluding ZWNJ/ZWJ joiners and combining diacritics.
 * @param {string} text
 * @returns {number}
 */
function visiblePersianLen(text) {
  if (!text) {
    return 0;
  }
  return Array.from(text.replace(INVISIBLE_GLYPH_RE, "")).length;
}

/**
 * Strip leading/trailing punctuation characters for caption boundary analysis.
 * @param {string} token
 * @returns {string}
 */
function stripCaptionEdgePunct(token) {
  let start = 0;
  let end = token.length;
  while (start < end && CAPTION_EDGE_PUNCT_CHARS.has(token[start])) {
    start += 1;
  }
  while (end > start && CAPTION_EDGE_PUNCT_CHARS.has(token[end - 1])) {
    end -= 1;
  }
  return token.slice(start, end);
}

/**
 * Check whether `str` ends with any suffix in `suffixes`.
 * @param {string} str
 * @param {Array<string>} suffixes
 * @returns {boolean}
 */
function endsWithAny(str, suffixes) {
  for (let i = 0; i < suffixes.length; i += 1) {
    if (str.endsWith(suffixes[i])) {
      return true;
    }
  }
  return false;
}

/**
 * Check whether `str` starts with any prefix in `prefixes`.
 * @param {string} str
 * @param {Array<string>} prefixes
 * @returns {boolean}
 */
function startsWithAny(str, prefixes) {
  for (let i = 0; i < prefixes.length; i += 1) {
    if (str.startsWith(prefixes[i])) {
      return true;
    }
  }
  return false;
}

/**
 * Score a Persian line break between `leftTok` and `rightTok` (lower is better).
 * Mirrors `persiancraft.core.persian._caption_boundary_cost`.
 * @param {string} leftTok
 * @param {string} rightTok
 * @returns {number}
 */
function captionBoundaryCost(leftTok, rightTok) {
  const lastSpace = leftTok.lastIndexOf(" ");
  const leftEdge = lastSpace >= 0 ? leftTok.slice(lastSpace + 1) : leftTok;
  const firstSpace = rightTok.indexOf(" ");
  const rightEdge = firstSpace >= 0 ? rightTok.slice(0, firstSpace) : rightTok;

  const lastChar = leftEdge.length > 0 ? leftEdge[leftEdge.length - 1] : "";
  const leftEndsStrong = CAPTION_STRONG_END_PUNCT.has(lastChar);
  const leftEndsComma = !leftEndsStrong && CAPTION_COMMA_END_PUNCT.has(lastChar);
  const leftEndsClause = leftEndsStrong || leftEndsComma;

  const leftNoPunct = stripCaptionEdgePunct(leftEdge);
  const leftCore = leftNoPunct.replace(DIACRITICS_RE, "");
  const rightNoPunct = stripCaptionEdgePunct(rightEdge);
  const rightCore = rightNoPunct.replace(DIACRITICS_RE, "");

  let cost = 0;

  if (leftEndsStrong) {
    cost -= 120;
  } else if (leftEndsComma) {
    cost -= 100;
  }

  if (CAPTION_CONTRASTIVE_CONJUNCTIONS.has(rightCore)) {
    cost -= 75;
  } else if (CAPTION_COORDINATING_CONJUNCTIONS.has(rightCore)) {
    cost -= 45;
  }

  if (leftEndsClause) {
    return cost;
  }

  if (CAPTION_DANGLING_LINE_END.has(leftCore)) {
    cost += 600;
  }

  if (BACKWARD_PERSIAN_PARTICLES.has(rightCore)) {
    cost += 600;
  }

  if (
    endsWithAny(leftEdge, PERSIAN_EZAFE_SUFFIXES) ||
    endsWithAny(leftNoPunct, PERSIAN_EZAFE_SUFFIXES)
  ) {
    cost += 500;
  }

  const leftIsConjunction =
    CAPTION_CONTRASTIVE_CONJUNCTIONS.has(leftCore) ||
    CAPTION_COORDINATING_CONJUNCTIONS.has(leftCore);
  if (
    rightCore &&
    startsWithAny(rightCore, CAPTION_LIGHT_VERB_PREFIXES) &&
    !startsWithAny(leftCore, PERSIAN_VERBAL_PREFIXES) &&
    !leftIsConjunction
  ) {
    cost += 450;
  }

  if (leftCore && NUM_ONLY_RE.test(leftCore)) {
    cost += 200;
  }

  return cost;
}

/**
 * Compute overflow, quadratic balance, and orphan-word cost for one caption line.
 * @param {number} length
 * @param {number} tokCount
 * @param {number} totalTokens
 * @param {number} maxCharsPerLine
 * @param {number} ideal
 * @param {number} lineIdx
 * @param {number} targetLines
 * @returns {number}
 */
function phraseLineCost(
  length,
  tokCount,
  totalTokens,
  maxCharsPerLine,
  ideal,
  lineIdx,
  targetLines,
) {
  let cost = 0;
  if (length > maxCharsPerLine) {
    const overflow = length - maxCharsPerLine;
    cost += 10000 + overflow * 2000 + overflow * overflow * 100;
  }
  const diff = length - ideal;
  cost += 2 * diff * diff;
  if (tokCount === 1 && totalTokens >= 4) {
    cost += 80;
  }
  cost += 0.001 * (targetLines - 1 - lineIdx) * length;
  return cost;
}

/**
 * Compute k-independent line cost algebraically equivalent to `phraseLineCost` for fixed k.
 * Allows evaluating all line counts 1..limitK from a single DP table without restarting.
 * @param {number} length
 * @param {number} tokCount
 * @param {number} totalTokens
 * @param {number} maxCharsPerLine
 * @param {number} lineIdx
 * @returns {number}
 */
function phraseLineCostKIndependent(length, tokCount, totalTokens, maxCharsPerLine, lineIdx) {
  let cost = 0;
  if (length > maxCharsPerLine) {
    const overflow = length - maxCharsPerLine;
    cost += 10000 + overflow * 2000 + overflow * overflow * 100;
  }
  cost += 2 * length * length;
  if (tokCount === 1 && totalTokens >= 4) {
    cost += 80;
  }
  cost -= 0.001 * lineIdx * length;
  return cost;
}

/**
 * Compute exact minimum lines needed to pack units[i..n) within `maxCharsPerLine` in O(n).
 * @param {Array<number>} prefix
 * @param {number} n
 * @param {number} maxCharsPerLine
 * @returns {Array<number>}
 */
function computeMinLinesFrom(prefix, n, maxCharsPerLine) {
  const minLines = Array.from({ length: n + 1 }, () => 0);
  let r = n;
  for (let i = n - 1; i >= 0; i -= 1) {
    while (r > i + 1 && prefix[r] - prefix[i] + (r - i - 1) > maxCharsPerLine) {
      r -= 1;
    }
    minLines[i] = 1 + minLines[r];
  }
  return minLines;
}

/**
 * Capacity-guarded O(k log n) greedy-local phrase splitter for large inputs.
 * @param {Array<number>} prefix
 * @param {Array<number>} boundaryCosts
 * @param {Array<number>} minLinesFrom
 * @param {number} n
 * @param {number} maxCharsPerLine
 * @param {number} targetLines
 * @returns {Array<[number, number]>}
 */
function solvePhraseSplitGreedyRanges(
  prefix,
  boundaryCosts,
  minLinesFrom,
  n,
  maxCharsPerLine,
  targetLines,
) {
  const spanLen = (i, j) => prefix[j] - prefix[i] + (j - i - 1);
  const ranges = [];
  let start = 0;

  for (let remLines = targetLines; remLines >= 1; remLines -= 1) {
    if (remLines === 1) {
      ranges.push([start, n]);
      break;
    }
    const maxEnd = n - (remLines - 1);
    const remIdeal = (spanLen(start, n) - (remLines - 1)) / remLines;

    let apLo = start + 1;
    let apHi = maxEnd;
    while (apLo < apHi) {
      const mid = (apLo + apHi + 1) >> 1;
      if (spanLen(start, mid) <= remIdeal) {
        apLo = mid;
      } else {
        apHi = mid - 1;
      }
    }
    let approx = apLo;
    if (
      approx < maxEnd &&
      spanLen(start, approx + 1) <= Math.max(remIdeal, maxCharsPerLine) &&
      Math.abs(spanLen(start, approx + 1) - remIdeal) <=
        Math.abs(spanLen(start, approx) - remIdeal)
    ) {
      approx += 1;
    }

    const lineIdx = targetLines - remLines;
    const remAfter = remLines - 1;
    let lo;
    let hi;
    if (minLinesFrom[start] <= remLines) {
      let maxFit;
      if (spanLen(start, start + 1) > maxCharsPerLine) {
        maxFit = start + 1;
      } else {
        let mfLo = start + 1;
        let mfHi = maxEnd;
        while (mfLo < mfHi) {
          const mid = (mfLo + mfHi + 1) >> 1;
          if (spanLen(start, mid) <= maxCharsPerLine) {
            mfLo = mid;
          } else {
            mfHi = mid - 1;
          }
        }
        maxFit = mfLo;
      }

      let bsLo = start + 1;
      let bsHi = maxFit;
      while (bsLo < bsHi) {
        const mid = (bsLo + bsHi) >> 1;
        if (minLinesFrom[mid] <= remAfter) {
          bsHi = mid;
        } else {
          bsLo = mid + 1;
        }
      }
      const earliestFeasible = bsLo;
      const center = Math.min(Math.max(approx, earliestFeasible), maxFit);
      lo = Math.max(earliestFeasible, center - 6);
      hi = Math.min(maxFit, center + 6);
    } else {
      lo = Math.max(start + 1, approx - 6);
      hi = Math.min(maxEnd, approx + 6);
    }

    let bestEnd = lo;
    let bestLocal = Number.POSITIVE_INFINITY;
    for (let candEnd = lo; candEnd <= hi; candEnd += 1) {
      const local =
        phraseLineCost(
          spanLen(start, candEnd),
          candEnd - start,
          n,
          maxCharsPerLine,
          remIdeal,
          lineIdx,
          targetLines,
        ) + boundaryCosts[candEnd];
      if (local < bestLocal) {
        bestLocal = local;
        bestEnd = candEnd;
      }
    }
    ranges.push([start, bestEnd]);
    start = bestEnd;
  }

  return ranges;
}

/**
 * Read from a bounded LRU Map cache, promoting hits to most-recently-used.
 * @template T
 * @param {Map<string, T>} cache
 * @param {string} key
 * @returns {T | undefined}
 */
function lruGet(cache, key) {
  const hit = cache.get(key);
  if (hit !== undefined) {
    cache.delete(key);
    cache.set(key, hit);
  }
  return hit;
}

/**
 * Insert into a bounded LRU Map cache, evicting oldest entry when full.
 * @template T
 * @param {Map<string, T>} cache
 * @param {string} key
 * @param {T} value
 */
function lruSet(cache, key, value) {
  if (cache.has(key)) {
    cache.delete(key);
  } else if (cache.size >= CAPTION_SPLIT_CACHE_MAX) {
    const oldestKey = cache.keys().next().value;
    if (oldestKey !== undefined) {
      cache.delete(oldestKey);
    }
  }
  cache.set(key, value);
}

/**
 * Split an array of atomic display units into `[startUnitIdx, endUnitIdx]` line ranges
 * using the Persian phrase-aware boundary scorer, single-table DP, and capacity-guarded
 * greedy fallback. Mirrors `persiancraft.core.persian._split_phrase_tokens_to_ranges`.
 *
 * @param {Array<string>} units
 * @param {number} maxCharsPerLine
 * @param {number} maxLines
 * @returns {Array<[number, number]>}
 */
function splitAtomicUnits(units, maxCharsPerLine, maxLines) {
  const n = units.length;
  if (n === 0) {
    return [];
  }

  const charCap = Math.max(1, Number(maxCharsPerLine || 28));
  const lineCap = Number(maxLines ?? 2);
  const effLineCap = Number.isFinite(lineCap) ? Math.floor(lineCap) : 0;

  let approxKeyLen = 0;
  for (let i = 0; i < n; i += 1) {
    approxKeyLen += units[i].length + 2;
  }
  const cacheKey =
    approxKeyLen <= CAPTION_SPLIT_CACHE_MAX_KEY_LEN
      ? `${charCap}:${effLineCap}:${JSON.stringify(units)}`
      : null;
  if (cacheKey !== null) {
    const cached = lruGet(atomicUnitSplitCache, cacheKey);
    if (cached !== undefined) {
      return cached.map(([s, e]) => [s, e]);
    }
  }

  const prefix = Array.from({ length: n + 1 }, () => 0);
  let anyUnitOverflows = false;
  for (let idx = 0; idx < n; idx += 1) {
    const uLen = visiblePersianLen(units[idx]);
    if (uLen > charCap) {
      anyUnitOverflows = true;
    }
    prefix[idx + 1] = prefix[idx] + uLen;
  }

  const spanLen = (i, j) => prefix[j] - prefix[i] + (j - i - 1);
  const totalVisible = spanLen(0, n);
  let result;

  if (effLineCap <= 1 || n <= 1 || totalVisible <= charCap) {
    result = [[0, n]];
  } else {
    const boundaryCosts = Array.from({ length: n }, () => 0);
    for (let cut = 1; cut < n; cut += 1) {
      boundaryCosts[cut] = captionBoundaryCost(units[cut - 1], units[cut]);
    }

    const limitK = Math.min(effLineCap, n);

    // Fast exact O(n) solver for the standard 2-line subtitle case.
    const ideal2 = (totalVisible - 1) / 2;
    let bestCut2 = 1;
    let bestCost2 = Number.POSITIVE_INFINITY;
    for (let cut = 1; cut < n; cut += 1) {
      const cand =
        phraseLineCost(spanLen(0, cut), cut, n, charCap, ideal2, 0, 2) +
        phraseLineCost(spanLen(cut, n), n - cut, n, charCap, ideal2, 1, 2) +
        boundaryCosts[cut];
      if (cand < bestCost2) {
        bestCost2 = cand;
        bestCut2 = cut;
      }
    }

    if (
      limitK === 2 ||
      (spanLen(0, bestCut2) <= charCap && spanLen(bestCut2, n) <= charCap)
    ) {
      result = [
        [0, bestCut2],
        [bestCut2, n],
      ];
    } else {
      const minLinesFrom = computeMinLinesFrom(prefix, n, charCap);
      const minK = minLinesFrom[0];

      if (n > 256 || n * limitK > PHRASE_DP_WORK_CAP) {
        const targetK = !anyUnitOverflows && minK <= limitK ? Math.max(2, minK) : limitK;
        result = solvePhraseSplitGreedyRanges(
          prefix,
          boundaryCosts,
          minLinesFrom,
          n,
          charCap,
          targetK,
        );
      } else {
        // Single-table exact DP evaluating k = 1..limitK in ONE pass.
        const inf = Number.POSITIVE_INFINITY;
        const dp = Array.from({ length: limitK + 1 }, () =>
          Array.from({ length: n + 1 }, () => inf),
        );
        const parent = Array.from({ length: limitK + 1 }, () =>
          Array.from({ length: n + 1 }, () => -1),
        );

        for (let end = 1; end <= n; end += 1) {
          dp[1][end] = phraseLineCostKIndependent(spanLen(0, end), end, n, charCap, 0);
          parent[1][end] = 0;
        }

        const reconstruct = (k) => {
          const out = [];
          let cur = n;
          for (let ln = k; ln >= 1; ln -= 1) {
            const st = parent[ln][cur];
            out.push([st, cur]);
            cur = st;
          }
          out.reverse();
          return out;
        };

        result = null;
        for (let lineNum = 2; lineNum <= limitK; lineNum += 1) {
          const lineIdx = lineNum - 1;
          const prevDp = dp[lineNum - 1];
          const curDp = dp[lineNum];
          const curParent = parent[lineNum];
          const endStart = lineNum === limitK ? n : lineNum;
          for (let end = endStart; end <= n; end += 1) {
            let bestVal = inf;
            let bestStart = -1;
            for (let start = lineNum - 1; start < end; start += 1) {
              const prevVal = prevDp[start];
              if (!Number.isFinite(prevVal)) {
                continue;
              }
              const candVal =
                prevVal +
                boundaryCosts[start] +
                phraseLineCostKIndependent(
                  spanLen(start, end),
                  end - start,
                  n,
                  charCap,
                  lineIdx,
                );
              if (candVal < bestVal) {
                bestVal = candVal;
                bestStart = start;
              }
            }
            curDp[end] = bestVal;
            curParent[end] = bestStart;
          }

          if (lineNum >= 3 && !anyUnitOverflows && lineNum >= minK) {
            const candRanges = reconstruct(lineNum);
            if (candRanges.every(([s, e]) => spanLen(s, e) <= charCap)) {
              result = candRanges;
              break;
            }
          }
        }

        if (result === null) {
          result = reconstruct(limitK);
        }
      }
    }
  }

  if (cacheKey !== null) {
    lruSet(
      atomicUnitSplitCache,
      cacheKey,
      result.map(([s, e]) => [s, e]),
    );
  }
  return result;
}

/**
 * Group raw timed caption entries in `[startIdx, endIdx)` into atomic display units.
 * Adjacent entries joined by trailing/leading ZWNJ (`\u200c`) are merged into one
 * atomic unit carrying all constituent `sourceIndices`; multi-word entries stay atomic.
 *
 * @param {Array<object>} words
 * @param {number} startIdx
 * @param {number} endIdx
 * @returns {{ units: Array<{ text: string, sourceIndices: Array<number> }>, mergedZwnjIndices: Set<number> }}
 */
function buildAtomicCaptionUnits(words, startIdx, endIdx) {
  const units = [];
  const mergedZwnjIndices = new Set();
  const leadingEmptyIndices = [];

  for (let idx = startIdx; idx < endIdx; idx += 1) {
    const raw = String(words[idx]?.display_word || words[idx]?.word || "");
    const norm = normalizePersianCaptionText(raw);
    if (!norm) {
      if (units.length > 0) {
        units[units.length - 1].sourceIndices.push(idx);
      } else {
        leadingEmptyIndices.push(idx);
      }
      continue;
    }

    if (
      units.length > 0 &&
      (units[units.length - 1].text.endsWith("\u200c") || norm.startsWith("\u200c"))
    ) {
      const prev = units[units.length - 1];
      prev.text =
        prev.text.endsWith("\u200c") && norm.startsWith("\u200c")
          ? `${prev.text}${norm.slice(1)}`
          : `${prev.text}${norm}`;
      prev.sourceIndices.push(idx);
      mergedZwnjIndices.add(idx);
    } else {
      const sourceIndices =
        leadingEmptyIndices.length > 0 ? [...leadingEmptyIndices, idx] : [idx];
      leadingEmptyIndices.length = 0;
      units.push({ text: norm, sourceIndices });
    }
  }

  return { units, mergedZwnjIndices };
}

/**
 * Split Persian caption text into balanced, linguistically clean subtitle lines.
 * Preserves intra-word ZWNJ, avoids dangling prepositions/Ezafe/compound-verb splits,
 * and prefers clause punctuation & conjunctions. Mirrors `persiancraft.core.persian.split_persian_caption_lines`.
 *
 * @param {unknown} text
 * @param {number} [maxCharsPerLine=28]
 * @param {number} [maxLines=2]
 * @returns {Array<string>}
 */
export function splitPersianCaptionLines(text, maxCharsPerLine = 28, maxLines = 2) {
  const charCap = Math.max(1, Number(maxCharsPerLine || 28));
  const lineCap = Number(maxLines ?? 2);
  const effLineCap = Number.isFinite(lineCap) ? Math.floor(lineCap) : 0;
  const rawStr = String(text ?? "");

  const cacheKey =
    rawStr.length <= CAPTION_SPLIT_CACHE_MAX_KEY_LEN
      ? `${charCap}:${effLineCap}:${rawStr}`
      : null;
  if (cacheKey !== null) {
    const cached = lruGet(captionSplitCache, cacheKey);
    if (cached !== undefined) {
      return [...cached];
    }
  }

  const flattened = normalizePersianCaptionText(rawStr);
  let result;
  if (!flattened) {
    result = [];
  } else {
    const tokens = flattened.split(" ");
    if (effLineCap <= 1 || tokens.length <= 1 || visiblePersianLen(flattened) <= charCap) {
      result = [flattened];
    } else {
      const ranges = splitAtomicUnits(tokens, charCap, effLineCap);
      result = ranges.map(([s, e]) => tokens.slice(s, e).join(" "));
    }
  }

  if (cacheKey !== null) {
    lruSet(captionSplitCache, cacheKey, [...result]);
  }
  return result;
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
  const makeTextNode = (chunk) => {
    if (typeof doc.createTextNode === "function") {
      return doc.createTextNode(chunk);
    }
    const span = doc.createElement("span");
    span.className = "sc-bidi-text";
    span.textContent = chunk;
    return span;
  };
  const ltrRunRe = new RegExp(LTR_RUN_SRC, "g");
  let cursor = 0;
  let match;
  while ((match = ltrRunRe.exec(str)) !== null) {
    if (match.index > cursor) {
      parent.appendChild(makeTextNode(str.slice(cursor, match.index)));
    }
    const bdi = doc.createElement("bdi");
    bdi.setAttribute("dir", "ltr");
    bdi.textContent = match[0];
    parent.appendChild(bdi);
    cursor = ltrRunRe.lastIndex;
  }
  if (cursor < str.length) {
    parent.appendChild(makeTextNode(str.slice(cursor)));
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
function populateLayerContent(doc, el, layer, graph, timeMs, timeline, options = {}) {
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
      const captionStyle = resolveSafeCaptionStyle(
        props.style || props.caption_style || options?.captionStyle || graph?.captions?.style,
      );
      el.setAttribute("data-caption-style", captionStyle);
      const existingClass = String(el.className || "");
      const styleClass = `sc-caption-style--${captionStyle}`;
      if (!existingClass.includes(styleClass)) {
        el.className = existingClass ? `${existingClass} ${styleClass}` : styleClass;
      }
      const capFont = String(props.font_family || options?.fontCaption || "").toLowerCase();
      if (
        (capFont.includes("gulzar") || capFont.includes("nastaliq")) &&
        !String(el.className || "").includes("sc-font-nastaliq")
      ) {
        el.className = `${el.className} sc-font-nastaliq`.trim();
      }
      const line = createEl(doc, "div", "sc-caption-line");
      const words = Array.isArray(timeline?.words) ? timeline.words : [];

      if (words.length > 0) {
        const chunkSize = Math.max(1, Number(props.max_words_per_chunk || 3));
        const { activeIdx, anchorIdx } = getActiveCaptionAnchorIdx(words, timeMs, timeline);

        if (anchorIdx >= 0) {
          const chunks = getCachedCaptionChunks(words, chunkSize);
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

          const chunkWordCount = activeChunk.end - activeChunk.start;
          const breakBeforeIndices = new Set();
          let mergedZwnjIndices = new Set();
          if (!isLtrCaption && chunkWordCount >= 2) {
            const built = buildAtomicCaptionUnits(words, activeChunk.start, activeChunk.end);
            mergedZwnjIndices = built.mergedZwnjIndices;
            const atomicUnits = built.units;
            const maxChars = Math.max(1, Number(props.max_chars_per_line || 28));
            const maxLines = Math.max(1, Number(props.max_lines || 2));
            if (maxLines > 1 && atomicUnits.length >= 2) {
              const unitTexts = atomicUnits.map((u) => u.text);
              const lineRanges = splitAtomicUnits(unitTexts, maxChars, maxLines);
              for (let li = 1; li < lineRanges.length; li += 1) {
                const firstUnitIdx = lineRanges[li][0];
                const firstSourceIdx = atomicUnits[firstUnitIdx]?.sourceIndices[0];
                if (
                  firstSourceIdx !== undefined &&
                  firstSourceIdx > activeChunk.start &&
                  firstSourceIdx < activeChunk.end
                ) {
                  breakBeforeIndices.add(firstSourceIdx);
                }
              }
            }
          }

          let i = activeChunk.start;
          while (i < activeChunk.end) {
            if (i > activeChunk.start) {
              if (breakBeforeIndices.has(i)) {
                line.appendChild(doc.createElement("br"));
              } else if (!mergedZwnjIndices.has(i)) {
                line.appendChild(doc.createTextNode(" "));
              }
            }
            const curWord = String(words[i].display_word || words[i].word || "");
            if (!isLtrCaption && isPureLtrToken(curWord)) {
              let j = i + 1;
              while (
                j < activeChunk.end &&
                !breakBeforeIndices.has(j) &&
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
        const rawText = String(props.text);
        const maxChars = Math.max(1, Number(props.max_chars_per_line || 28));
        const maxLines = Math.max(1, Number(props.max_lines || 2));
        const splitLines = isLtrCaption
          ? [rawText]
          : splitPersianCaptionLines(rawText, maxChars, maxLines);
        const linesToRender = splitLines.length > 0 ? splitLines : [rawText];
        for (let lineIdx = 0; lineIdx < linesToRender.length; lineIdx += 1) {
          if (lineIdx > 0) {
            line.appendChild(doc.createElement("br"));
          }
          const fallbackSpan = createEl(doc, "span", "sc-caption-word");
          const fallbackText = createEl(doc, "span", "sc-caption-word-text sc-fa-outline");
          appendBidiText(doc, fallbackText, linesToRender[lineIdx]);
          fallbackSpan.appendChild(fallbackText);
          line.appendChild(fallbackSpan);
        }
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

function getActiveCaptionAnchorIdx(words, timeMs, timeline) {
  const activeIdx = findActiveWordIndex(timeline, timeMs);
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
  return { activeIdx, anchorIdx };
}

/**
 * Return the space-joined display words of the active caption chunk at `timeMs`.
 *
 * @param {object | null | undefined} timeline
 * @param {number} timeMs
 * @param {number} [chunkSize=3]
 * @returns {string}
 */
export function getActiveCaptionChunkText(timeline, timeMs, chunkSize = 3) {
  const words = Array.isArray(timeline?.words) ? timeline.words : [];
  if (words.length === 0) {
    return "";
  }
  const { anchorIdx } = getActiveCaptionAnchorIdx(words, timeMs, timeline);
  if (anchorIdx < 0) {
    return "";
  }
  const chunks = getCachedCaptionChunks(words, Math.max(1, Number(chunkSize || 3)));
  const activeChunk =
    chunks.find((c) => anchorIdx >= c.start && anchorIdx < c.end) ||
    chunks[chunks.length - 1];
  const parts = [];
  for (let wi = activeChunk.start; wi < activeChunk.end; wi += 1) {
    const w = words[wi];
    const txt = String(w?.display_word || w?.word || "").trim();
    if (txt) {
      parts.push(txt);
    }
  }
  return parts.join(" ");
}

function normalizeCaptionCompareText(text) {
  return String(text || "")
    .replace(/\[[^\]]+\]/g, " ")
    .replace(/[\u064B-\u065F\u0670]/g, "")
    .replace(/[،؛؟.!,?:;«»"'()[\]{}]/g, " ")
    .replace(/\s+/g, " ")
    .trim();
}

const _overlayRenderCache = new WeakMap();
const _captionChunksCache = new WeakMap();

/**
 * Explicitly invalidate cached overlay DOM state for `rootEl` (e.g. on bundle reload).
 * @param {Element | null | undefined} rootEl
 */
export function invalidateOverlayRenderCache(rootEl) {
  if (rootEl && typeof rootEl === "object") {
    _overlayRenderCache.delete(rootEl);
  }
}

function fnv1aUpdateString(hash, str) {
  let h = hash >>> 0;
  for (let i = 0; i < str.length; i += 1) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h;
}

function getCachedCaptionChunks(words, chunkSize) {
  let bySize = _captionChunksCache.get(words);
  if (!bySize) {
    bySize = new Map();
    _captionChunksCache.set(words, bySize);
  }
  const len = words.length;
  let sigHash = 2166136261;
  for (let i = 0; i < len; i += 1) {
    const w = words[i];
    const txt = w ? String(w.display_word || w.word || "") : "";
    const bid = w && w.beat_id != null ? String(w.beat_id) : "";
    const spk = w && w.speaker_id != null ? String(w.speaker_id) : "";
    const gapFlag =
      i > 0 && w && words[i - 1] && Number(w.start_ms) - Number(words[i - 1].end_ms) > CAPTION_PAUSE_BREAK_MS
        ? "1"
        : "0";
    sigHash = fnv1aUpdateString(sigHash, `${txt}\u001e${bid}\u001e${spk}\u001e${gapFlag}\u001f`);
  }
  const key = `${len}:${chunkSize}:${sigHash.toString(16)}`;
  let chunks = bySize.get(key);
  if (!chunks) {
    if (bySize.size >= 8) {
      bySize.clear();
    }
    chunks = computeCaptionChunks(words, chunkSize);
    bySize.set(key, chunks);
  }
  return chunks;
}

function getRootChildCount(rootEl) {
  if (Array.isArray(rootEl.children)) {
    return rootEl.children.length;
  }
  if (rootEl.children && typeof rootEl.children.length === "number") {
    return rootEl.children.length;
  }
  if (rootEl.childNodes && typeof rootEl.childNodes.length === "number") {
    return rootEl.childNodes.length;
  }
  return -1;
}

function computeRtlCaptionStateKey(layer, timeMs, timeline) {
  const props = layer.props && typeof layer.props === "object" ? layer.props : {};
  const words = Array.isArray(timeline?.words) ? timeline.words : [];
  if (words.length === 0) {
    return `static:${String(props.lang || "")}:${String(props.max_chars_per_line || 28)}:${String(props.max_lines || 2)}:${String(props.text || "")}`;
  }
  const chunkSize = Math.max(1, Number(props.max_words_per_chunk || 3));
  const { activeIdx, anchorIdx } = getActiveCaptionAnchorIdx(words, timeMs, timeline);
  if (anchorIdx < 0) {
    return `empty:${words.length}:${chunkSize}:${String(props.lang || "")}`;
  }
  const chunks = getCachedCaptionChunks(words, chunkSize);
  const activeChunk =
    chunks.find((c) => anchorIdx >= c.start && anchorIdx < c.end) ||
    chunks[chunks.length - 1];
  let spokenBits = "";
  let chunkTextSig = "";
  for (let wi = activeChunk.start; wi < activeChunk.end; wi += 1) {
    const w = words[wi];
    const isActive = wi === activeIdx;
    const isSpoken = !isActive && Number(w?.end_ms ?? 0) <= timeMs;
    spokenBits += isActive ? "2" : isSpoken ? "1" : "0";
    chunkTextSig += `${String(w?.display_word || w?.word || "")}\u001f`;
  }
  return `w:${activeChunk.start}-${activeChunk.end}:${activeIdx}:${spokenBits}:${String(props.lang || "")}:${String(props.max_chars_per_line || 28)}:${String(props.max_lines || 2)}:${chunkTextSig}`;
}

function computeLayerStructuralKey(layer, graph) {
  const rect = layer.rect && typeof layer.rect === "object" ? layer.rect : null;
  const rectSig = rect
    ? `${Number(rect.x ?? 0)},${Number(rect.y ?? 0)},${Number(rect.width ?? 0)},${Number(rect.height ?? 0)}`
    : "";
  const safeArea =
    layer.layer_type === "safe_zone_mask"
      ? `${String(graph?.safe_zone_profile || "")}:${JSON.stringify(graph?.safe_area || null)}`
      : "";
  let propsSig = "";
  try {
    propsSig = JSON.stringify(layer.props || null);
  } catch {
    propsSig = String(layer.props || "");
  }
  return [
    String(layer.id || ""),
    String(layer.layer_type || "unknown"),
    String(layer.source || ""),
    String(Number(layer.z_index ?? 50)),
    String(clamp(Number(layer.opacity ?? 1), 0, 1)),
    String(layer.asset_ref || ""),
    layer.is_paid_promotion ? "1" : "0",
    rectSig,
    safeArea,
    propsSig,
  ].join("|");
}

function computeProgressBarRatio(graph, timeMs) {
  const totalMs = Math.max(1, Number(graph?.total_duration_ms || 1));
  return clamp(Number(timeMs) / totalMs, 0, 1);
}

/**
 * Render all active layers of `CompositionGraphV1` into `rootEl` at `timeMs`.
 * Caches active overlay & caption render keys per `rootEl` so identical consecutive
 * 60fps frames skip full DOM rebuilds.
 *
 * @param {Element} rootEl
 * @param {object} graph
 * @param {number} timeMs
 * @param {object | null} [timeline=null]
 * @param {object} [options]
 * @param {boolean} [options.suppressSystemCaptions=false]
 * @param {string} [options.suppressCaptionText=""]
 * @returns {{ renderedIds: string[], count: number, cacheHit: boolean }}
 */
export function renderCompositionLayers(rootEl, graph, timeMs, timeline = null, options = {}) {
  if (!rootEl) {
    throw new TypeError("rootEl is required");
  }

  const suppressSystemCaptions = Boolean(options?.suppressSystemCaptions);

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

  const visibleLayers = [];
  const renderedIds = [];
  const nonProgressKeyParts = [];
  const fullKeyParts = [];
  const structKeyParts = [];
  /** @type {Array<{ idx: number, ratio: number }>} */
  const progressUpdates = [];
  /** @type {Map<number, number>} */
  const progressRatioByIdx = new Map();

  for (const layer of ordered) {
    if (!isLayerVisibleAt(layer, timeMs)) {
      continue;
    }
    let shouldSkipSystemCaptions = false;
    if (
      suppressSystemCaptions &&
      String(layer.id || "") === "system_rtl_captions" &&
      (!layer.source || layer.source === "system")
    ) {
      const chunkSize = Math.max(1, Number(layer.props?.max_words_per_chunk || 3));
      const normHeadline = normalizeCaptionCompareText(options?.suppressCaptionText);
      const activeText =
        Array.isArray(timeline?.words) && timeline.words.length > 0 && normHeadline
          ? getActiveCaptionChunkText(timeline, timeMs, chunkSize)
          : "";
      const normActive = normalizeCaptionCompareText(activeText);
      if (!normHeadline || !normActive) {
        shouldSkipSystemCaptions = true;
      } else {
        const headlineWords = new Set(normHeadline.split(" ").filter(Boolean));
        const activeWords = normActive.split(" ").filter(Boolean);
        shouldSkipSystemCaptions =
          activeWords.length > 0 && activeWords.every((word) => headlineWords.has(word));
      }
    }
    if (shouldSkipSystemCaptions) {
      continue;
    }

    const layerType = String(layer.layer_type || "unknown");
    const structKey = computeLayerStructuralKey(layer, graph);
    let dynKey = "";
    if (layerType === "rtl_captions") {
      const cStyle = resolveSafeCaptionStyle(
        layer.props?.style || layer.props?.caption_style || options?.captionStyle || graph?.captions?.style,
      );
      const capFontKey = String(layer.props?.font_family || options?.fontCaption || "").toLowerCase();
      dynKey = `${cStyle}:${capFontKey}:${computeRtlCaptionStateKey(layer, timeMs, timeline)}`;
      nonProgressKeyParts.push(`${structKey}#${dynKey}`);
      fullKeyParts.push(`${structKey}#${dynKey}`);
    } else if (layerType === "progress_bar") {
      const ratio = computeProgressBarRatio(graph, timeMs);
      dynKey = `${(ratio * 100).toFixed(3)}%`;
      nonProgressKeyParts.push(structKey);
      fullKeyParts.push(`${structKey}#${dynKey}`);
      progressUpdates.push({ idx: visibleLayers.length, ratio });
      progressRatioByIdx.set(visibleLayers.length, ratio);
    } else {
      nonProgressKeyParts.push(structKey);
      fullKeyParts.push(structKey);
    }
    structKeyParts.push(structKey);
    visibleLayers.push(layer);
    renderedIds.push(String(layer.id || ""));
  }

  const fullRenderKey = fullKeyParts.join("\u001e");
  const nonProgressRenderKey = nonProgressKeyParts.join("\u001e");
  const cached = _overlayRenderCache.get(rootEl);
  const liveChildCount = getRootChildCount(rootEl);

  const sameLayerSequence =
    Boolean(cached) &&
    liveChildCount === cached.renderedIds.length &&
    cached.renderedIds.length === renderedIds.length &&
    Array.isArray(cached.layerEls) &&
    cached.layerEls.length === renderedIds.length &&
    renderedIds.every((id, i) => id === cached.renderedIds[i]);

  if (sameLayerSequence) {
    if (cached.fullRenderKey === fullRenderKey) {
      return {
        renderedIds: [...cached.renderedIds],
        count: cached.renderedIds.length,
        cacheHit: true,
        dirtyPatchedLayers: 0,
      };
    }
    if (
      progressUpdates.length > 0 &&
      cached.nonProgressRenderKey === nonProgressRenderKey &&
      Array.isArray(cached.progressFills) &&
      cached.progressFills.length === progressUpdates.length
    ) {
      for (let pi = 0; pi < progressUpdates.length; pi += 1) {
        const fillEl = cached.progressFills[pi];
        const { ratio } = progressUpdates[pi];
        if (fillEl) {
          fillEl.style.width = `${(ratio * 100).toFixed(3)}%`;
          fillEl.setAttribute("data-progress-ratio", ratio.toFixed(4));
        }
      }
      cached.fullRenderKey = fullRenderKey;
      cached.layerFullKeys = [...fullKeyParts];
      return {
        renderedIds: [...cached.renderedIds],
        count: cached.renderedIds.length,
        cacheHit: true,
        dirtyPatchedLayers: 0,
      };
    }

    // O02 Per-Layer In-Place Dirty Diffing: patch ONLY changed layers so unchanged
    // watermark <img> / <iframe srcdoc> / badge nodes are NEVER torn down or reloaded.
    let dirtyPatchedLayers = 0;
    const nextProgressFills = [];
    for (let i = 0; i < visibleLayers.length; i += 1) {
      const layer = visibleLayers[i];
      const layerType = String(layer.layer_type || "unknown");
      const layerEl = cached.layerEls[i];
      if (fullKeyParts[i] === cached.layerFullKeys[i]) {
        if (layerType === "progress_bar") {
          const trackEl = layerEl.firstChild;
          nextProgressFills.push(trackEl ? trackEl.firstChild || null : null);
        }
        continue;
      }
      if (layerType === "progress_bar" && structKeyParts[i] === cached.layerStructKeys[i]) {
        const trackEl = layerEl.firstChild;
        const fillEl = trackEl ? trackEl.firstChild : null;
        const ratio = progressRatioByIdx.get(i) ?? computeProgressBarRatio(graph, timeMs);
        if (fillEl) {
          fillEl.style.width = `${(ratio * 100).toFixed(3)}%`;
          fillEl.setAttribute("data-progress-ratio", ratio.toFixed(4));
        }
        nextProgressFills.push(fillEl || null);
        continue;
      }

      if (structKeyParts[i] !== cached.layerStructKeys[i]) {
        layerEl.className = `sc-layer sc-layer-${layerType}`;
        layerEl.setAttribute("data-layer-id", String(layer.id || ""));
        layerEl.setAttribute("data-layer-type", layerType);
        if (layer.source) {
          layerEl.setAttribute("data-source", String(layer.source));
        } else if (typeof layerEl.removeAttribute === "function") {
          layerEl.removeAttribute("data-source");
        }
        const rect = layer.rect;
        if (rect && typeof rect === "object") {
          layerEl.style.left = `${Number(rect.x ?? 0)}px`;
          layerEl.style.top = `${Number(rect.y ?? 0)}px`;
          layerEl.style.width = `${Number(rect.width ?? 0)}px`;
          layerEl.style.height = `${Number(rect.height ?? 0)}px`;
        } else {
          layerEl.style.left = "";
          layerEl.style.top = "";
          layerEl.style.width = "";
          layerEl.style.height = "";
        }
        layerEl.style.zIndex = String(Number(layer.z_index ?? 50));
        layerEl.style.opacity = String(clamp(Number(layer.opacity ?? 1), 0, 1));
      } else {
        layerEl.className = `sc-layer sc-layer-${layerType}`;
      }
      if (typeof layerEl.removeAttribute === "function") {
        layerEl.removeAttribute("dir");
        layerEl.removeAttribute("data-caption-style");
        layerEl.removeAttribute("data-qr-target");
      }
      clearChildren(layerEl);
      populateLayerContent(doc, layerEl, layer, graph, timeMs, timeline, options);
      if (layerType === "progress_bar") {
        const trackEl = layerEl.firstChild;
        nextProgressFills.push(trackEl ? trackEl.firstChild || null : null);
      }
      dirtyPatchedLayers += 1;
    }

    cached.fullRenderKey = fullRenderKey;
    cached.nonProgressRenderKey = nonProgressRenderKey;
    cached.layerFullKeys = [...fullKeyParts];
    cached.layerStructKeys = [...structKeyParts];
    cached.progressFills = nextProgressFills;
    return {
      renderedIds: [...renderedIds],
      count: renderedIds.length,
      cacheHit: false,
      dirtyPatchedLayers,
    };
  }

  clearChildren(rootEl);

  const layerEls = [];
  const progressFills = [];
  for (const layer of visibleLayers) {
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

    populateLayerContent(doc, layerEl, layer, graph, timeMs, timeline, options);
    if (layerType === "progress_bar") {
      const trackEl = layerEl.firstChild;
      const fillEl = trackEl ? trackEl.firstChild : null;
      progressFills.push(fillEl || null);
    }
    rootEl.appendChild(layerEl);
    layerEls.push(layerEl);
  }

  _overlayRenderCache.set(rootEl, {
    fullRenderKey,
    nonProgressRenderKey,
    renderedIds: [...renderedIds],
    layerFullKeys: [...fullKeyParts],
    layerStructKeys: [...structKeyParts],
    layerEls,
    progressFills,
  });

  return { renderedIds, count: renderedIds.length, cacheHit: false, dirtyPatchedLayers: 0 };
}
