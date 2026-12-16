/**
 * Universal Deterministic Hierarchical Keyframe Evaluator v2 (Pure ESM, 0 deps).
 *
 * Powers camera keyframes, character pose-to-pose keyframes, facial expression
 * keyframes, gaze & photo-overlay channels, acting macros, hand/prop trajectories,
 * and scene-level object tracks with 100% random-access seek determinism
 * (`f(timeMs)` with zero cross-frame mutation).
 *
 * Supported timeline anchor types (resolved in deterministic dependency order):
 *   1. `on_word` / `word_idx` (+ `offset_ms` anticipation lead-in, Persian ZWNJ & Yeh/Kaf aware)
 *   2. Absolute `t_ms` / `time_ms` / `t` or normalized `at` / `progress` in [0, 1]
 *   3. `after_id` relative DAG chaining (+ `after_prev_ms` / `delay_ms` / `offset_ms`, DFS cycle-safe)
 *   4. `after_prev_ms` sequential chaining relative to the preceding input entry
 */

import { evaluateEasing } from "./motion_tokens.mjs";
import { LIMITS, finiteClamp, safePlainObject, safeString } from "./safe_props.mjs";

const MAX_TIME_MS = 3_600_000;
const DIACRITICS_RE = /[\u064B-\u065F\u0670\u0640]/g;
const BIDI_CTRL_RE = /[\u200E\u200F\u202A-\u202E\u2066-\u2069\uFEFF]/g;
const PUNCT_RE = /[.,!?;:،؛؟«»"'`()[\]{}<>…–—/\\|]+/g;
const ZWNJ_MULTI_RE = /\u200C+/g;
const ZWNJ_SPACE_RE = /\s*\u200C\s*/g;
const ZWNJ_EDGE_RE = /^\u200C+|\u200C+$/g;

/**
 * Check whether an object field holds a finite numeric value (excluding booleans/blanks).
 *
 * @param {Record<string, unknown>} obj
 * @param {string} fieldName
 * @returns {boolean}
 */
function hasFiniteField(obj, fieldName) {
  const val = obj[fieldName];
  if (val === undefined || val === null || typeof val === "boolean") {
    return false;
  }
  if (typeof val === "number") {
    return Number.isFinite(val);
  }
  if (typeof val === "string") {
    const trimmed = val.trim();
    return trimmed.length > 0 && Number.isFinite(Number(trimmed));
  }
  return false;
}

/**
 * Normalize a Persian/Arabic/Latin word token for deterministic `on_word` matching.
 * Lowercases, strips Arabic/Persian diacritics (`\u064B-\u065F\u0670`), normalizes
 * Arabic Yeh (`\u064A`/`\u0649` -> `\u06CC`) and Kaf (`\u0643` -> `\u06A9`),
 * strips punctuation, and normalizes Persian ZWNJ (`\u200C`).
 *
 * @param {unknown} raw
 * @returns {string}
 */
export function normalizePersianWordToken(raw) {
  if (typeof raw !== "string") {
    return "";
  }
  return raw
    .toLowerCase()
    .replace(BIDI_CTRL_RE, "")
    .replace(DIACRITICS_RE, "")
    .replace(/[\u064A\u0649]/g, "\u06CC")
    .replace(/\u0643/g, "\u06A9")
    .replace(PUNCT_RE, " ")
    .replace(ZWNJ_MULTI_RE, "\u200C")
    .replace(ZWNJ_SPACE_RE, "\u200C")
    .replace(/\s+/g, " ")
    .trim()
    .replace(ZWNJ_EDGE_RE, "");
}

/**
 * Strip ZWNJ and internal whitespace for relaxed Persian compound-word matching
 * (e.g. `"میخواهم"` <-> `"می‌خواهم"` <-> `"می خواهم"`).
 *
 * @param {string} normToken
 * @returns {string}
 */
function stripZwnjToken(normToken) {
  return normToken.replace(/[\u200C\s]+/g, "");
}

/**
 * Extract the raw timestamp in milliseconds from a single word-timeline entry.
 * Supports `start_ms`, `t_ms`, `start` (seconds), and `end_ms` / `end` (when `edge === "end"`).
 *
 * @param {unknown} wordEntry
 * @param {string} edge
 * @returns {number | null}
 */
function readWordTimestampMs(wordEntry, edge) {
  if (!wordEntry || typeof wordEntry !== "object") {
    return null;
  }
  const w = /** @type {Record<string, unknown>} */ (wordEntry);
  if (edge === "end") {
    if (hasFiniteField(w, "end_ms")) {
      return finiteClamp(w.end_ms, 0, MAX_TIME_MS, 0);
    }
    if (hasFiniteField(w, "end")) {
      return finiteClamp(Number(w.end) * 1000, 0, MAX_TIME_MS, 0);
    }
  }
  if (hasFiniteField(w, "start_ms")) {
    return finiteClamp(w.start_ms, 0, MAX_TIME_MS, 0);
  }
  if (hasFiniteField(w, "t_ms")) {
    return finiteClamp(w.t_ms, 0, MAX_TIME_MS, 0);
  }
  if (hasFiniteField(w, "start")) {
    return finiteClamp(Number(w.start) * 1000, 0, MAX_TIME_MS, 0);
  }
  if (hasFiniteField(w, "end_ms")) {
    return finiteClamp(w.end_ms, 0, MAX_TIME_MS, 0);
  }
  return null;
}

/**
 * Extract the word list from an array or `{ words: [...] }` timeline container.
 *
 * @param {unknown} wordTimeline
 * @returns {unknown[] | null}
 */
function extractWordsArray(wordTimeline) {
  if (Array.isArray(wordTimeline)) {
    return wordTimeline;
  }
  if (wordTimeline && typeof wordTimeline === "object") {
    const words = /** @type {Record<string, unknown>} */ (wordTimeline).words;
    if (Array.isArray(words)) {
      return words;
    }
  }
  return null;
}

/**
 * Classify whether a `wordTimeline` uses `"beat_local"` or `"global"` (bundle-clock) timestamps.
 *
 * Explicit flags (`clockMode` / `clock_mode` / `local`) on the keyframe, options, or container
 * take highest precedence. Otherwise inspects the word timestamp range against `[beatStartMs, durationMs]`
 * so beat-local timelines (e.g. words in `[0, 4000]` with `beatStartMs = 2000`) are never misclassified
 * as global, while multi-beat global timelines never leak words from prior or subsequent beats.
 *
 * @param {unknown[]} words
 * @param {unknown} wordTimeline
 * @param {Record<string, unknown>} rawKf
 * @param {Record<string, unknown>} opts
 * @param {number} beatStartMs
 * @param {number | null} durationMs
 * @returns {"beat_local" | "global"}
 */
function detectWordClockMode(words, wordTimeline, rawKf, opts, beatStartMs, durationMs) {
  const container =
    wordTimeline && typeof wordTimeline === "object" && !Array.isArray(wordTimeline)
      ? /** @type {Record<string, unknown>} */ (wordTimeline)
      : null;

  const explicitMode = safeString(
    rawKf.clock_mode ??
      rawKf.clockMode ??
      opts.clockMode ??
      opts.clock_mode ??
      container?.clockMode ??
      container?.clock_mode,
    "",
  ).toLowerCase();
  if (explicitMode === "beat_local" || explicitMode === "local") {
    return "beat_local";
  }
  if (explicitMode === "global" || explicitMode === "bundle") {
    return "global";
  }

  if (rawKf.local === true || opts.local === true || container?.local === true) {
    return "beat_local";
  }
  if (rawKf.local === false || opts.local === false || container?.local === false) {
    return "global";
  }

  let minStart = Infinity;
  let maxStart = -Infinity;
  let maxEnd = -Infinity;
  let hasAny = false;
  for (let i = 0; i < words.length; i += 1) {
    const startTs = readWordTimestampMs(words[i], "start");
    if (startTs === null) {
      continue;
    }
    hasAny = true;
    if (startTs < minStart) minStart = startTs;
    if (startTs > maxStart) maxStart = startTs;
    const endTs = readWordTimestampMs(words[i], "end") ?? startTs;
    if (endTs > maxEnd) maxEnd = endTs;
  }
  if (!hasAny) {
    return "beat_local";
  }

  const hasDur = durationMs !== null && durationMs > 0;
  // Spans past a single beat's duration (or beat window) -> global bundle timeline
  if (hasDur && maxStart > durationMs) {
    return "global";
  }
  if (beatStartMs <= 0) {
    return hasDur && maxEnd > durationMs ? "global" : "beat_local";
  }

  // All words precede beatStartMs -> strictly beat-local
  if (maxStart < beatStartMs) {
    return "beat_local";
  }
  // All words lie at/after beatStartMs -> global beat slice
  if (minStart >= beatStartMs) {
    return "global";
  }
  // Mixed timestamps across beatStartMs: if all words fit cleanly inside [0, durationMs],
  // treat as beat-local (e.g. beat-local word at 2500ms with beatStartMs=2000, durationMs=4000).
  if (hasDur && maxEnd <= durationMs) {
    return "beat_local";
  }
  return "global";
}

/**
 * Resolve a word-anchored keyframe (`word_idx` or `on_word`) to a beat-local timestamp in ms.
 *
 * Clock-mode rules:
 *   - Supports explicit `clockMode` (`"beat_local"` vs `"global"`) or `local: boolean`, with
 *     robust automatic classification when omitted.
 *   - In `"global"` mode, matches are strictly bounded to `[beatStartMs, beatStartMs + durationMs]`
 *     (never leaking words from prior or subsequent beats) and converted via `rawMs - beatStartMs`.
 *   - In `"beat_local"` mode, timestamps are used directly without subtracting `beatStartMs`.
 *
 * Negative `offset_ms` (clamped to `[-5000, 5000]`) enables anticipation lead-in BEFORE the spoken
 * keyword (e.g. `offset_ms: -120`). Returns `null` when no word anchor is specified or unmatched.
 *
 * @param {unknown} kf
 * @param {unknown} wordTimeline
 * @param {{ beatStartMs?: number, durationMs?: number, clockMode?: "global" | "beat_local", clock_mode?: string, local?: boolean }} [opts]
 * @returns {number | null}
 */
export function resolveWordAnchorMs(kf, wordTimeline, opts = {}) {
  const words = extractWordsArray(wordTimeline);
  if (!words || words.length === 0) {
    return null;
  }
  const raw = safePlainObject(kf);
  const safeOpts = safePlainObject(opts);
  const beatStartMs = Math.max(0, finiteClamp(safeOpts.beatStartMs ?? 0, 0, MAX_TIME_MS, 0));
  const hasDur = hasFiniteField(safeOpts, "durationMs") && Number(safeOpts.durationMs) > 0;
  const durationMs = hasDur ? finiteClamp(safeOpts.durationMs, 1, MAX_TIME_MS, 3000) : null;
  const wordEdge = safeString(raw.word_edge, "start").toLowerCase();
  const clockMode = detectWordClockMode(words, wordTimeline, raw, safeOpts, beatStartMs, durationMs);
  const isGlobal = clockMode === "global";
  const beatEndMs = isGlobal && durationMs !== null ? beatStartMs + durationMs : null;

  const isInBeatWindow = (entry) => {
    if (!isGlobal) {
      return true;
    }
    const startTs = readWordTimestampMs(entry, "start");
    if (startTs === null || startTs < beatStartMs) {
      return false;
    }
    if (beatEndMs !== null && startTs > beatEndMs) {
      return false;
    }
    return true;
  };

  let matchedWord = null;

  if (hasFiniteField(raw, "word_idx")) {
    const idx = Math.round(finiteClamp(raw.word_idx, 0, words.length - 1, 0));
    const candidate = words[idx];
    matchedWord = candidate && isInBeatWindow(candidate) ? candidate : null;
  } else {
    const onWordRaw = safeString(raw.on_word, "");
    if (!onWordRaw) {
      return null;
    }
    const targetNorm = normalizePersianWordToken(onWordRaw);
    if (!targetNorm) {
      return null;
    }
    const targetNoZwnj = stripZwnjToken(targetNorm);
    const occurrence = Math.max(
      0,
      Math.round(finiteClamp(raw.word_occurrence ?? raw.match_occurrence ?? 0, 0, 10_000, 0)),
    );

    const exactMatches = [];
    const relaxedMatches = [];
    for (let i = 0; i < words.length; i += 1) {
      const entry = words[i];
      if (!entry || typeof entry !== "object") {
        continue;
      }
      const rec = /** @type {Record<string, unknown>} */ (entry);
      if (!isInBeatWindow(rec)) {
        continue;
      }
      const wordText = safeString(rec.word ?? rec.display_word ?? rec.text ?? rec.token, "");
      if (!wordText) {
        continue;
      }
      const normWord = normalizePersianWordToken(wordText);
      if (!normWord) {
        continue;
      }
      if (normWord === targetNorm) {
        exactMatches.push(rec);
        relaxedMatches.push(rec);
      } else if (stripZwnjToken(normWord) === targetNoZwnj) {
        relaxedMatches.push(rec);
      }
    }
    if (exactMatches.length > occurrence) {
      matchedWord = exactMatches[occurrence];
    } else if (relaxedMatches.length > occurrence) {
      matchedWord = relaxedMatches[occurrence];
    }
  }

  if (!matchedWord) {
    return null;
  }
  const rawMs = readWordTimestampMs(matchedWord, wordEdge);
  if (rawMs === null) {
    return null;
  }
  const localBaseMs = isGlobal ? Math.max(0, rawMs - beatStartMs) : rawMs;
  const offsetMs = finiteClamp(raw.offset_ms ?? 0, -5000, 5000, 0);
  return finiteClamp(localBaseMs + offsetMs, 0, MAX_TIME_MS, 0);
}

/**
 * Resolve explicit absolute (`t_ms`/`time_ms`/`t`) or normalized (`at`/`progress`) timestamp.
 *
 * @param {Record<string, unknown>} kf
 * @param {number} durationMs
 * @returns {{ tMs: number, anchorKind: string } | null}
 */
function resolveExplicitTimeMs(kf, durationMs) {
  if (hasFiniteField(kf, "t_ms")) {
    return { tMs: finiteClamp(kf.t_ms, 0, MAX_TIME_MS, 0), anchorKind: "t_ms" };
  }
  if (hasFiniteField(kf, "time_ms")) {
    return { tMs: finiteClamp(kf.time_ms, 0, MAX_TIME_MS, 0), anchorKind: "time_ms" };
  }
  if (hasFiniteField(kf, "t")) {
    return { tMs: finiteClamp(kf.t, 0, MAX_TIME_MS, 0), anchorKind: "t" };
  }
  if (hasFiniteField(kf, "at")) {
    return {
      tMs: finiteClamp(kf.at, 0, 1, 0) * Math.max(1, durationMs),
      anchorKind: "at",
    };
  }
  if (hasFiniteField(kf, "progress")) {
    return {
      tMs: finiteClamp(kf.progress, 0, 1, 0) * Math.max(1, durationMs),
      anchorKind: "progress",
    };
  }
  return null;
}

/**
 * Resolve an arbitrary hierarchical keyframe list (word anchors, absolute/normalized timestamps,
 * `after_id` DAG references with cycle detection, and `after_prev_ms` chains) into a bounded,
 * stably sorted timeline.
 *
 * @param {unknown} rawKeyframes
 * @param {{
 *   durationMs?: number,
 *   maxKeyframes?: number,
 *   wordTimeline?: unknown,
 *   words?: unknown,
 *   beatStartMs?: number,
 * }} [options]
 * @returns {Array<{
 *   id: string | null,
 *   t_ms: number,
 *   ease: string | number[],
 *   hold: boolean,
 *   value: unknown,
 *   data: Record<string, unknown>,
 *   anchorKind: string,
 *   cycleBroken: boolean,
 *   _order: number,
 * }>}
 */
export function resolveKeyframeTimeline(rawKeyframes, options = {}) {
  if (!Array.isArray(rawKeyframes) || rawKeyframes.length === 0) {
    return [];
  }
  const hasExplicitDuration = hasFiniteField(options, "durationMs");
  const durationMs = Math.max(1, finiteClamp(options.durationMs ?? 3000, 1, MAX_TIME_MS, 3000));
  const beatStartMs = Math.max(0, finiteClamp(options.beatStartMs ?? 0, 0, MAX_TIME_MS, 0));
  const wordTimeline = options.wordTimeline ?? options.words ?? null;
  const wordClockOpts = {
    beatStartMs,
    ...(hasExplicitDuration ? { durationMs } : {}),
    ...(options.clockMode !== undefined ? { clockMode: options.clockMode } : {}),
    ...(options.clock_mode !== undefined ? { clock_mode: options.clock_mode } : {}),
    ...(options.local !== undefined ? { local: options.local } : {}),
  };
  const maxKf = Math.min(
    LIMITS.MAX_KEYFRAMES,
    Math.max(
      1,
      Math.round(
        finiteClamp(
          options.maxKeyframes ?? LIMITS.MAX_KEYFRAMES,
          1,
          LIMITS.MAX_KEYFRAMES,
          LIMITS.MAX_KEYFRAMES,
        ),
      ),
    ),
  );
  const bounded = rawKeyframes.slice(0, maxKf);
  const count = bounded.length;

  /** @type {Array<Record<string, unknown>>} */
  const raws = Array.from({ length: count });
  /** @type {Array<string | null>} */
  const ids = Array.from({ length: count });
  /** @type {Record<string, number>} */
  const idToIndex = Object.create(null);

  for (let i = 0; i < count; i += 1) {
    const raw = safePlainObject(bounded[i]);
    raws[i] = raw;
    const entryId = safeString(raw.id, "");
    ids[i] = entryId || null;
    if (entryId && !Object.hasOwn(idToIndex, entryId)) {
      idToIndex[entryId] = i;
    }
  }

  // DFS state: 0 = unvisited, 1 = visiting (on active stack), 2 = resolved
  const visitState = new Uint8Array(count);
  const resolvedMs = new Float64Array(count);
  /** @type {string[]} */
  const anchorKinds = Array.from({ length: count }, () => "default");
  /** @type {boolean[]} */
  const inCycle = Array.from({ length: count }, () => false);
  /** @type {boolean[]} */
  const cycleBroken = Array.from({ length: count }, () => false);
  /** @type {number[]} */
  const stack = [];

  /**
   * @param {number} idx
   * @returns {number}
   */
  const resolveIndex = (idx) => {
    if (visitState[idx] === 2) {
      return resolvedMs[idx];
    }
    if (visitState[idx] === 1) {
      const cycleStart = stack.indexOf(idx);
      const fromPos = cycleStart >= 0 ? cycleStart : 0;
      for (let s = fromPos; s < stack.length; s += 1) {
        inCycle[stack[s]] = true;
        cycleBroken[stack[s]] = true;
      }
      inCycle[idx] = true;
      cycleBroken[idx] = true;
      return 0;
    }

    visitState[idx] = 1;
    stack.push(idx);

    const raw = raws[idx];
    let tMs = 0;
    let anchorKind = "default";

    // 1. Word anchor (`word_idx` / `on_word`) when wordTimeline is supplied
    const hasWordAnchor = hasFiniteField(raw, "word_idx") || safeString(raw.on_word, "").length > 0;
    let resolvedViaWord = false;
    if (hasWordAnchor && wordTimeline) {
      const wordMs = resolveWordAnchorMs(raw, wordTimeline, wordClockOpts);
      if (wordMs !== null) {
        tMs = wordMs;
        anchorKind = hasFiniteField(raw, "word_idx") ? "word_idx" : "on_word";
        resolvedViaWord = true;
      }
    }

    if (!resolvedViaWord) {
      // 2. Explicit absolute/normalized timestamp (`t_ms`, `time_ms`, `t`, `at`, `progress`)
      const explicit = resolveExplicitTimeMs(raw, durationMs);
      if (explicit !== null) {
        tMs = explicit.tMs;
        anchorKind = explicit.anchorKind;
      } else {
        // 3. Relative DAG reference (`after_id`)
        const afterId = safeString(raw.after_id, "");
        if (afterId) {
          const delta = finiteClamp(
            raw.after_prev_ms ?? raw.delay_ms ?? raw.offset_ms ?? 0,
            -MAX_TIME_MS,
            MAX_TIME_MS,
            0,
          );
          if (Object.hasOwn(idToIndex, afterId)) {
            const depIdx = idToIndex[afterId];
            const baseMs = resolveIndex(depIdx);
            if (inCycle[idx]) {
              tMs = 0;
              cycleBroken[idx] = true;
              anchorKind = "after_id_cycle";
            } else {
              tMs = finiteClamp(baseMs + delta, 0, MAX_TIME_MS, 0);
              anchorKind = "after_id";
            }
          } else {
            tMs = finiteClamp(delta, 0, MAX_TIME_MS, 0);
            anchorKind = "after_id_missing";
          }
        } else if (hasFiniteField(raw, "after_prev_ms")) {
          // 4. Sequential relative chaining (`after_prev_ms` without `after_id`)
          const delta = finiteClamp(raw.after_prev_ms, -MAX_TIME_MS, MAX_TIME_MS, 0);
          const baseMs = idx > 0 ? resolveIndex(idx - 1) : 0;
          if (inCycle[idx]) {
            tMs = 0;
            cycleBroken[idx] = true;
            anchorKind = "after_prev_cycle";
          } else {
            tMs = finiteClamp(baseMs + delta, 0, MAX_TIME_MS, 0);
            anchorKind = "after_prev_ms";
          }
        }
      }
    }

    stack.pop();
    visitState[idx] = 2;
    if (inCycle[idx]) {
      tMs = 0;
      cycleBroken[idx] = true;
    }
    resolvedMs[idx] = tMs;
    anchorKinds[idx] = anchorKind;
    return tMs;
  };

  const out = Array.from({ length: count });
  for (let i = 0; i < count; i += 1) {
    const tMs = resolveIndex(i);
    const raw = raws[i];
    const hold = raw.hold === true || safeString(raw.ease, "").toLowerCase() === "hold";
    let ease = "ease_in_out";
    if (hold) {
      ease = "hold";
    } else if (Array.isArray(raw.ease) && raw.ease.length === 4) {
      ease = raw.ease.map((n, idx) =>
        finiteClamp(n, idx % 2 === 0 ? 0 : -2, idx % 2 === 0 ? 1 : 3, 0.5),
      );
    } else {
      ease = safeString(raw.ease ?? raw.easing, "ease_in_out");
    }

    out[i] = {
      id: ids[i],
      t_ms: tMs,
      ease,
      hold,
      value: raw.value,
      data: raw,
      anchorKind: anchorKinds[i],
      cycleBroken: cycleBroken[i],
      _order: i,
    };
  }

  out.sort((a, b) => (a.t_ms !== b.t_ms ? a.t_ms - b.t_ms : a._order - b._order));
  return out;
}

/**
 * Normalize and defensively bound an arbitrary array of keyframes.
 * Caps count at `LIMITS.MAX_KEYFRAMES` (64), strips prototype-pollution keys,
 * resolves hierarchical anchors (word/DAG/relative), and sorts ascending by `t_ms` stably.
 *
 * @param {unknown} rawKeyframes
 * @param {{
 *   durationMs?: number,
 *   maxKeyframes?: number,
 *   wordTimeline?: unknown,
 *   words?: unknown,
 *   beatStartMs?: number,
 * }} [options]
 */
export function normalizeKeyframes(rawKeyframes, options = {}) {
  return resolveKeyframeTimeline(rawKeyframes, options);
}

/**
 * O(log N) upper-bound binary search returning the LAST index `i` with `kfs[i].t_ms <= t`,
 * or `0` when `t < kfs[0].t_ms`. Preserves exact duplicate-timestamp tie-breaking.
 *
 * @param {Array<{ t_ms: number }>} kfs
 * @param {number} t
 * @returns {number}
 */
function findLastIndexAtOrBefore(kfs, t) {
  if (t < kfs[0].t_ms) {
    return 0;
  }
  let lo = 0;
  let hi = kfs.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (kfs[mid].t_ms <= t) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return Math.max(0, lo - 1);
}

/**
 * Locate bracketing keyframes `(prev, next)` for `timeMs` in a sorted keyframe list via O(log N) binary search.
 *
 * @param {Array<{ t_ms: number }>} kfs
 * @param {number} timeMs
 */
function findBracket(kfs, timeMs) {
  const t = Math.max(0, finiteClamp(timeMs, 0, MAX_TIME_MS, 0));
  if (t < kfs[0].t_ms) {
    return { prev: kfs[0], next: kfs[0], index: 0 };
  }
  const lastIdx = kfs.length - 1;
  if (t >= kfs[lastIdx].t_ms) {
    return { prev: kfs[lastIdx], next: kfs[lastIdx], index: lastIdx };
  }
  const idx = findLastIndexAtOrBefore(kfs, t);
  if (t === kfs[idx].t_ms || idx >= lastIdx) {
    return { prev: kfs[idx], next: kfs[idx], index: idx };
  }
  return { prev: kfs[idx], next: kfs[idx + 1], index: idx };
}

/**
 * Evaluate a scalar numeric keyframe track deterministically at `timeMs`.
 *
 * @param {unknown} rawKeyframes
 * @param {number} timeMs
 * @param {number} defaultValue
 * @param {{ durationMs?: number, fps?: number, min?: number, max?: number, wordTimeline?: unknown, words?: unknown, beatStartMs?: number }} [options]
 * @returns {number}
 */
export function evaluateScalarTrack(rawKeyframes, timeMs, defaultValue, options = {}) {
  const minVal = options.min ?? -1e9;
  const maxVal = options.max ?? 1e9;
  const fallback = finiteClamp(defaultValue, minVal, maxVal, defaultValue);
  const kfs = normalizeKeyframes(rawKeyframes, options);
  if (kfs.length === 0) {
    return fallback;
  }

  const t = Math.max(0, finiteClamp(timeMs, 0, MAX_TIME_MS, 0));
  const { prev, next } = findBracket(kfs, t);
  const v0 = finiteClamp(prev.value, minVal, maxVal, fallback);
  if (prev === next || prev.hold || next.t_ms <= prev.t_ms) {
    return v0;
  }
  const v1 = finiteClamp(next.value, minVal, maxVal, v0);
  const segDurMs = Math.max(1, next.t_ms - prev.t_ms);
  const rawU = (t - prev.t_ms) / segDurMs;
  const eased = evaluateEasing(next.ease !== "ease_in_out" ? next.ease : prev.ease, rawU, {
    durationMs: segDurMs,
    fps: options.fps ?? 60,
  });
  return finiteClamp(v0 + (v1 - v0) * eased, minVal, maxVal, v0);
}

/**
 * Evaluate a discrete keyframe track (e.g. pose IDs, facial emotions, eye styles, prop names).
 * Uses O(log N) binary search with last-keyframe tie-breaking on duplicate timestamps.
 *
 * @param {unknown} rawKeyframes
 * @param {number} timeMs
 * @param {string} defaultValue
 * @param {{ durationMs?: number, fps?: number, transitionMs?: number, field?: string, wordTimeline?: unknown, words?: unknown, beatStartMs?: number }} [options]
 * @returns {{
 *   value: string,
 *   prevValue: string,
 *   changedAtMs: number,
 *   elapsedSinceChangeMs: number,
 *   transitionProgress: number,
 *   hold: boolean,
 *   keyframeIndex: number,
 *   activeData: Record<string, unknown>,
 * }}
 */
export function evaluateDiscreteTrack(rawKeyframes, timeMs, defaultValue, options = {}) {
  const fallback = safeString(defaultValue, "");
  const kfs = normalizeKeyframes(rawKeyframes, options);
  if (kfs.length === 0) {
    return {
      value: fallback,
      prevValue: fallback,
      changedAtMs: 0,
      elapsedSinceChangeMs: Math.max(0, finiteClamp(timeMs, 0, MAX_TIME_MS, 0)),
      transitionProgress: 1,
      hold: true,
      keyframeIndex: -1,
      activeData: Object.create(null),
    };
  }

  const t = Math.max(0, finiteClamp(timeMs, 0, MAX_TIME_MS, 0));
  const field = safeString(options.field, "");
  const readVal = (kf) => {
    const raw = field
      ? (kf.data[field] ?? kf.value)
      : (kf.value ?? kf.data.pose ?? kf.data.state ?? kf.data.emotion);
    return safeString(raw, fallback);
  };

  const activeIdx = findLastIndexAtOrBefore(kfs, t);
  const active = kfs[activeIdx];
  // Skip earlier overwritten duplicates sharing the exact same timestamp as `active`
  // so duplicate-timestamp holds (e.g. desk_slam_reveal at t=0 or author overrides) never
  // interpolate from an overridden entry.
  let prevIdx = activeIdx - 1;
  while (prevIdx >= 0 && kfs[prevIdx].t_ms === active.t_ms) {
    prevIdx -= 1;
  }
  const hasPrevDistinct = prevIdx >= 0;
  const prev = hasPrevDistinct ? kfs[prevIdx] : active;
  const value = readVal(active);
  const prevValue = readVal(prev);
  const elapsedMs = Math.max(0, t - active.t_ms);
  const blendMs = finiteClamp(
    active.data.transition_ms ?? options.transitionMs ?? 180,
    0,
    2000,
    180,
  );
  const isHold = active.hold || blendMs <= 0 || !hasPrevDistinct;
  const rawU = isHold ? 1 : finiteClamp(elapsedMs / blendMs, 0, 1, 1);
  const transitionProgress = isHold
    ? 1
    : evaluateEasing(active.ease, rawU, { durationMs: blendMs, fps: options.fps ?? 60 });

  return {
    value,
    prevValue,
    changedAtMs: active.t_ms,
    elapsedSinceChangeMs: elapsedMs,
    transitionProgress,
    hold: active.hold,
    keyframeIndex: activeIdx,
    activeData: active.data,
  };
}

/**
 * Evaluate a multi-channel object keyframe track (numeric channels interpolated,
 * string/boolean channels held cleanly). Used for camera rigs, lighting, and actor transforms.
 *
 * @param {unknown} rawKeyframes
 * @param {number} timeMs
 * @param {Record<string, number | string | boolean>} defaults
 * @param {{ durationMs?: number, fps?: number, bounds?: Record<string, [number, number]>, wordTimeline?: unknown, words?: unknown, beatStartMs?: number }} [options]
 * @returns {Record<string, number | string | boolean>}
 */
export function evaluateObjectTrack(rawKeyframes, timeMs, defaults, options = {}) {
  const safeDefaults = safePlainObject(defaults);
  const result = { ...safeDefaults };
  const kfs = normalizeKeyframes(rawKeyframes, options);
  if (kfs.length === 0) {
    return result;
  }

  const t = Math.max(0, finiteClamp(timeMs, 0, MAX_TIME_MS, 0));
  const bounds = safePlainObject(options.bounds);
  const { prev, next } = findBracket(kfs, t);
  const segDurMs = Math.max(1, next.t_ms - prev.t_ms);
  const isHold = prev === next || prev.hold || next.t_ms <= prev.t_ms;
  const rawU = isHold ? 0 : (t - prev.t_ms) / segDurMs;
  const eased = isHold
    ? 0
    : evaluateEasing(next.ease !== "ease_in_out" ? next.ease : prev.ease, rawU, {
        durationMs: segDurMs,
        fps: options.fps ?? 60,
      });

  const fieldNames = Object.keys(safeDefaults);
  for (let i = 0; i < fieldNames.length; i += 1) {
    const fieldName = fieldNames[i];
    const defVal = safeDefaults[fieldName];
    if (typeof defVal === "number") {
      const lim =
        Array.isArray(bounds[fieldName]) && bounds[fieldName].length === 2
          ? bounds[fieldName]
          : [-1e9, 1e9];
      const v0 = finiteClamp(prev.data[fieldName], lim[0], lim[1], defVal);
      if (isHold) {
        result[fieldName] = v0;
      } else {
        const v1 = finiteClamp(next.data[fieldName], lim[0], lim[1], v0);
        result[fieldName] = finiteClamp(v0 + (v1 - v0) * eased, lim[0], lim[1], v0);
      }
    } else if (typeof defVal === "boolean") {
      result[fieldName] = typeof prev.data[fieldName] === "boolean" ? prev.data[fieldName] : defVal;
    } else if (typeof defVal === "string") {
      result[fieldName] = safeString(prev.data[fieldName], defVal);
    }
  }

  return result;
}
