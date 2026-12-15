/**
 * Parametric Muscle/Body Archetypes, 7-Slot Modular Wardrobe (84 Pieces) & 8 Cached Fabric Patterns
 * (Pure ESM, 0 deps, 100% deterministic, zero CPU blur, D4b Trace-Closure compatible).
 *
 * Implements Master Plan v4.3 §22:
 *   - 8 parametric body/muscle archetypes + 6 clamped sliders (`shoulderWidth`, `waistTaper`,
 *     `chestBulk`, `armBulk`, `legBulk`, `heightScale`)
 *   - C1 Cubic Bezier contoured limbs & torso with dynamic bicep flex `B_flex(theta)` and active `spineCurve`
 *   - 7 independent modular clothing slots = 84 combinable pieces (+ 100% backward-compatible aliases
 *     for all 8 legacy `SUPPORTED_OUTFITS`)
 *   - 8 cached tileable `CanvasPattern` fabric weaves (bounded LRU cache, ~56 KB RAM)
 *   - Stateless secondary follow-through sway (`f(t - 45ms)`) for ties, scarves, capes, hoodie cords & hair
 */

import {
  finiteClamp,
  safePlainObject,
  safeString,
  sanitizeCssColor,
  sanitizeText,
} from "./safe_props.mjs";

export const SUPPORTED_BODY_ARCHETYPES = Object.freeze([
  "classic_stick",
  "slim_lean",
  "athletic_toned",
  "muscular_hero",
  "bodybuilder_buff",
  "stocky_heavy",
  "tall_lanky",
  "chibi_compact",
]);

export const BODY_SLIDER_BOUNDS = Object.freeze({
  shoulderWidth: Object.freeze([0.72, 1.58]),
  waistTaper: Object.freeze([0.55, 1.38]),
  chestBulk: Object.freeze([0.7, 1.55]),
  armBulk: Object.freeze([0.65, 2.2]),
  legBulk: Object.freeze([0.7, 1.95]),
  heightScale: Object.freeze([0.74, 1.24]),
});

export const BODY_ARCHETYPE_PRESETS = Object.freeze({
  classic_stick: Object.freeze({
    shoulderWidth: 1.0,
    waistTaper: 1.0,
    chestBulk: 1.0,
    armBulk: 1.0,
    legBulk: 1.0,
    heightScale: 1.0,
    contouredLimbs: false,
    headScale: 1.0,
  }),
  slim_lean: Object.freeze({
    shoulderWidth: 0.86,
    waistTaper: 0.82,
    chestBulk: 0.85,
    armBulk: 0.85,
    legBulk: 0.88,
    heightScale: 1.04,
    contouredLimbs: true,
    headScale: 0.98,
  }),
  athletic_toned: Object.freeze({
    shoulderWidth: 1.14,
    waistTaper: 0.84,
    chestBulk: 1.12,
    armBulk: 1.32,
    legBulk: 1.26,
    heightScale: 1.03,
    contouredLimbs: true,
    headScale: 0.97,
  }),
  muscular_hero: Object.freeze({
    shoulderWidth: 1.34,
    waistTaper: 0.76,
    chestBulk: 1.32,
    armBulk: 1.68,
    legBulk: 1.52,
    heightScale: 1.06,
    contouredLimbs: true,
    headScale: 0.94,
  }),
  bodybuilder_buff: Object.freeze({
    shoulderWidth: 1.52,
    waistTaper: 0.72,
    chestBulk: 1.48,
    armBulk: 2.05,
    legBulk: 1.82,
    heightScale: 1.05,
    contouredLimbs: true,
    headScale: 0.9,
  }),
  stocky_heavy: Object.freeze({
    shoulderWidth: 1.24,
    waistTaper: 1.28,
    chestBulk: 1.38,
    armBulk: 1.48,
    legBulk: 1.56,
    heightScale: 0.91,
    contouredLimbs: true,
    headScale: 1.02,
  }),
  tall_lanky: Object.freeze({
    shoulderWidth: 0.88,
    waistTaper: 0.84,
    chestBulk: 0.86,
    armBulk: 0.82,
    legBulk: 0.86,
    heightScale: 1.18,
    contouredLimbs: true,
    headScale: 0.92,
  }),
  chibi_compact: Object.freeze({
    shoulderWidth: 0.86,
    waistTaper: 1.08,
    chestBulk: 0.94,
    armBulk: 0.96,
    legBulk: 1.02,
    heightScale: 0.78,
    contouredLimbs: true,
    headScale: 1.22,
  }),
});

/**
 * 7 modular clothing slots totaling EXACTLY 84 combinable pieces (Plan v4.3 §22).
 */
export const WARDROBE_SLOTS = Object.freeze({
  top_base: Object.freeze([
    "none",
    "tshirt",
    "tank_top",
    "polo_shirt",
    "dress_shirt",
    "turtleneck",
    "cable_sweater",
    "striped_sweater",
    "hoodie_pullover",
    "sport_jersey",
    "henley",
    "crop_top",
  ]),
  outerwear: Object.freeze([
    "none",
    "suit_jacket",
    "blazer",
    "vest_waistcoat",
    "trench_coat",
    "leather_jacket",
    "denim_jacket",
    "bomber_jacket",
    "lab_coat",
    "cape_cloak",
    "tactical_vest",
    "apron",
  ]),
  neckwear: Object.freeze([
    "none",
    "necktie",
    "bowtie",
    "scarf",
    "gold_chain",
    "lanyard_badge",
    "stethoscope",
    "bandana",
    "medal_ribbon",
  ]),
  bottoms: Object.freeze([
    "none",
    "dress_trousers",
    "jeans",
    "shorts",
    "joggers",
    "overalls_bib",
    "cargo_pants",
    "pleated_skirt",
  ]),
  footwear: Object.freeze([
    "barefoot",
    "sneakers",
    "dress_oxfords",
    "combat_boots",
    "loafers",
    "sandals",
    "heels",
  ]),
  headwear_and_hair: Object.freeze([
    // 14 hairstyles
    "none",
    "short",
    "parted",
    "swoosh",
    "spiky",
    "curly_afro",
    "bun",
    "ponytail",
    "long_wavy",
    "bob_cut",
    "mohawk",
    "buzz_cut",
    "bald_sides",
    "pompadour",
    // 10 hats & headgear
    "cap",
    "visor",
    "beanie",
    "fedora",
    "beret",
    "hardhat",
    "chef_hat",
    "crown",
    "wizard_hat",
    "headband",
  ]),
  accessories: Object.freeze([
    "none",
    "glasses_round",
    "glasses_rect",
    "sunglasses",
    "aviator_shades",
    "headphones",
    "headset_mic",
    "wristwatch",
    "backpack",
    "bandaid_cheek",
    "monocle",
    "earpiece_comms",
  ]),
});

export const WARDROBE_TOTAL_PIECES = Object.values(WARDROBE_SLOTS).reduce(
  (acc, arr) => acc + arr.length,
  0,
);

export const SUPPORTED_FABRIC_PATTERNS = Object.freeze([
  "cable_knit",
  "ribbed_knit",
  "denim_twill",
  "pinstripe_suit",
  "plaid_tartan",
  "herringbone_tweed",
  "metallic_armor",
  "sport_mesh",
]);

/**
 * 100% backward-compatible alias mapping for all 8 legacy Wave 5 `SUPPORTED_OUTFITS`.
 */
export const LEGACY_OUTFIT_TO_WARDROBE = Object.freeze({
  suit_tie: Object.freeze({
    top_base: "dress_shirt",
    outerwear: "suit_jacket",
    neckwear: "necktie",
    bottoms: "dress_trousers",
    footwear: "dress_oxfords",
    fabric: "none",
  }),
  blazer: Object.freeze({
    top_base: "dress_shirt",
    outerwear: "blazer",
    neckwear: "none",
    bottoms: "dress_trousers",
    footwear: "loafers",
    fabric: "none",
  }),
  hoodie: Object.freeze({
    top_base: "hoodie_pullover",
    outerwear: "none",
    neckwear: "none",
    bottoms: "joggers",
    footwear: "sneakers",
    fabric: "none",
  }),
  tshirt: Object.freeze({
    top_base: "tshirt",
    outerwear: "none",
    neckwear: "none",
    bottoms: "jeans",
    footwear: "sneakers",
    fabric: "none",
  }),
  lab_coat: Object.freeze({
    top_base: "turtleneck",
    outerwear: "lab_coat",
    neckwear: "none",
    bottoms: "dress_trousers",
    footwear: "dress_oxfords",
    fabric: "none",
  }),
  jersey: Object.freeze({
    top_base: "sport_jersey",
    outerwear: "none",
    neckwear: "none",
    bottoms: "shorts",
    footwear: "sneakers",
    fabric: "sport_mesh",
  }),
  overalls: Object.freeze({
    top_base: "tshirt",
    outerwear: "none",
    neckwear: "none",
    bottoms: "overalls_bib",
    footwear: "combat_boots",
    fabric: "denim_twill",
  }),
  pure_stick: Object.freeze({
    top_base: "none",
    outerwear: "none",
    neckwear: "none",
    bottoms: "none",
    footwear: "barefoot",
    fabric: "none",
  }),
});

export const MAX_FABRIC_CACHE_ENTRIES = 64;

/** @type {WeakMap<object, { epoch: number, map: Map<string, CanvasPattern> }>} */
const _fabricPatternCacheByCtx = new WeakMap();
let _fabricCacheEpoch = 0;
let _fabricLastCtxEntries = 0;
let _fabricCacheHits = 0;
let _fabricCacheMisses = 0;

function createOffscreenTile(size) {
  if (typeof OffscreenCanvas === "function") {
    return new OffscreenCanvas(size, size);
  }
  if (typeof document !== "undefined" && typeof document.createElement === "function") {
    const c = document.createElement("canvas");
    c.width = size;
    c.height = size;
    return c;
  }
  return null;
}

function rRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  if (typeof ctx.roundRect === "function") {
    ctx.roundRect(x, y, w, h, r);
  } else {
    ctx.rect(x, y, w, h);
  }
}

function drawFabricTile(tctx, patternName, size, baseColor, accentColor) {
  tctx.fillStyle = baseColor;
  tctx.fillRect(0, 0, size, size);

  if (patternName === "cable_knit") {
    tctx.strokeStyle = "rgba(255, 255, 255, 0.22)";
    tctx.lineWidth = 2.0;
    for (let x = 4; x < size; x += 8) {
      tctx.beginPath();
      tctx.moveTo(x, 0);
      tctx.bezierCurveTo(x + 3.5, size * 0.33, x - 3.5, size * 0.67, x, size);
      tctx.stroke();
    }
    tctx.strokeStyle = "rgba(0, 0, 0, 0.20)";
    tctx.lineWidth = 1.4;
    for (let x = 8; x <= size; x += 8) {
      tctx.beginPath();
      tctx.moveTo(x, 0);
      tctx.lineTo(x, size);
      tctx.stroke();
    }
  } else if (patternName === "ribbed_knit") {
    for (let x = 0; x < size; x += 4) {
      tctx.fillStyle = x % 8 === 0 ? "rgba(255,255,255,0.14)" : "rgba(0,0,0,0.16)";
      tctx.fillRect(x, 0, 2, size);
    }
  } else if (patternName === "denim_twill") {
    tctx.strokeStyle = "rgba(255, 255, 255, 0.14)";
    tctx.lineWidth = 1.3;
    for (let i = -size; i < size * 2; i += 4) {
      tctx.beginPath();
      tctx.moveTo(i, 0);
      tctx.lineTo(i + size, size);
      tctx.stroke();
    }
    tctx.strokeStyle = "rgba(0, 0, 0, 0.14)";
    for (let y = 2; y < size; y += 6) {
      tctx.beginPath();
      tctx.moveTo(0, y);
      tctx.lineTo(size, y);
      tctx.stroke();
    }
  } else if (patternName === "pinstripe_suit") {
    tctx.fillStyle = "rgba(255, 255, 255, 0.24)";
    for (let x = 2; x < size; x += 8) {
      tctx.fillRect(x, 0, 1.2, size);
    }
    tctx.fillStyle = "rgba(0, 0, 0, 0.12)";
    for (let x = 6; x < size; x += 8) {
      tctx.fillRect(x, 0, 1, size);
    }
  } else if (patternName === "plaid_tartan") {
    tctx.fillStyle = "rgba(0, 0, 0, 0.22)";
    tctx.fillRect(0, 6, size, 6);
    tctx.fillRect(6, 0, 6, size);
    tctx.fillStyle = accentColor;
    tctx.globalAlpha = 0.48;
    tctx.fillRect(0, 18, size, 2.5);
    tctx.fillRect(18, 0, 2.5, size);
    tctx.globalAlpha = 1;
  } else if (patternName === "herringbone_tweed") {
    tctx.strokeStyle = "rgba(255, 255, 255, 0.19)";
    tctx.lineWidth = 1.6;
    for (let y = -8; y < size + 8; y += 6) {
      tctx.beginPath();
      tctx.moveTo(0, y);
      tctx.lineTo(size * 0.5, y + 5);
      tctx.lineTo(size, y);
      tctx.stroke();
    }
    tctx.strokeStyle = "rgba(0, 0, 0, 0.18)";
    tctx.lineWidth = 1.1;
    for (let y = -5; y < size + 8; y += 6) {
      tctx.beginPath();
      tctx.moveTo(0, y);
      tctx.lineTo(size * 0.5, y + 5);
      tctx.lineTo(size, y);
      tctx.stroke();
    }
  } else if (patternName === "metallic_armor") {
    const grad = typeof tctx.createLinearGradient === "function"
      ? tctx.createLinearGradient(0, 0, size, size)
      : null;
    if (grad) {
      grad.addColorStop(0, "rgba(255,255,255,0.34)");
      grad.addColorStop(0.5, "rgba(15,23,42,0.12)");
      grad.addColorStop(1, "rgba(255,255,255,0.22)");
      tctx.fillStyle = grad;
      tctx.fillRect(0, 0, size, size);
    }
    tctx.strokeStyle = "rgba(15, 23, 42, 0.28)";
    tctx.lineWidth = 1;
    tctx.strokeRect(1, 1, size - 2, size - 2);
  } else if (patternName === "sport_mesh") {
    tctx.fillStyle = "rgba(0, 0, 0, 0.22)";
    for (let y = 2; y < size; y += 6) {
      for (let x = (y % 12 === 2 ? 2 : 5); x < size; x += 6) {
        tctx.beginPath();
        tctx.arc(x, y, 1.25, 0, Math.PI * 2);
        tctx.fill();
      }
    }
  }
}

/**
 * Retrieve (or build & cache) one of the 8 tileable fabric `CanvasPattern`s.
 * Bounded LRU cache (~56 KB total RAM); falls back cleanly to `baseColor` on mock ctx.
 */
export function getFabricPattern(ctx, patternName, baseColor, accentColor = "#f59e0b") {
  const key = safeString(patternName, "none").toLowerCase();
  const safeBase = sanitizeCssColor(baseColor, "#1e3a5f");
  const safeAccent = sanitizeCssColor(accentColor, "#f59e0b");
  if (!key || key === "none" || !SUPPORTED_FABRIC_PATTERNS.includes(key)) {
    return safeBase;
  }
  if (!ctx || typeof ctx.createPattern !== "function") {
    return safeBase;
  }
  const cacheKey = `${key}|${safeBase}|${safeAccent}`;
  let bucket = _fabricPatternCacheByCtx.get(ctx);
  if (!bucket || bucket.epoch !== _fabricCacheEpoch) {
    bucket = { epoch: _fabricCacheEpoch, map: new Map() };
    _fabricPatternCacheByCtx.set(ctx, bucket);
  }
  const ctxMap = bucket.map;
  if (ctxMap.has(cacheKey)) {
    const hit = ctxMap.get(cacheKey);
    ctxMap.delete(cacheKey);
    ctxMap.set(cacheKey, hit);
    _fabricCacheHits += 1;
    _fabricLastCtxEntries = ctxMap.size;
    return hit;
  }
  const tile = createOffscreenTile(24);
  if (!tile || typeof tile.getContext !== "function") {
    return safeBase;
  }
  const tctx = tile.getContext("2d");
  if (!tctx) return safeBase;
  drawFabricTile(tctx, key, 24, safeBase, safeAccent);
  const pat = ctx.createPattern(tile, "repeat");
  if (!pat) return safeBase;
  _fabricCacheMisses += 1;
  if (ctxMap.size >= MAX_FABRIC_CACHE_ENTRIES) {
    const oldest = ctxMap.keys().next().value;
    if (oldest !== undefined) ctxMap.delete(oldest);
  }
  ctxMap.set(cacheKey, pat);
  _fabricLastCtxEntries = ctxMap.size;
  return pat;
}

export function getFabricCacheStats(ctx = null) {
  let entries = _fabricLastCtxEntries;
  if (ctx && typeof ctx === "object") {
    const bucket = _fabricPatternCacheByCtx.get(ctx);
    entries = bucket && bucket.epoch === _fabricCacheEpoch ? bucket.map.size : 0;
  }
  return {
    entries,
    maxEntries: MAX_FABRIC_CACHE_ENTRIES,
    hits: _fabricCacheHits,
    misses: _fabricCacheMisses,
    approxBytes: entries * 24 * 24 * 4,
  };
}

export function invalidateFabricCache() {
  _fabricCacheEpoch += 1;
  _fabricLastCtxEntries = 0;
  _fabricCacheHits = 0;
  _fabricCacheMisses = 0;
}

/**
 * Resolve parametric body & muscle archetype + 6 bounded sliders for an actor.
 * @param {object} actorCfg
 */
export function resolveBodyMorph(actorCfg) {
  const cfg = safePlainObject(actorCfg);
  const rawArchetype = safeString(
    cfg.body_archetype ?? cfg.muscle_type ?? cfg.body_type,
    "classic_stick",
  ).toLowerCase();
  const archetype = Object.hasOwn(BODY_ARCHETYPE_PRESETS, rawArchetype)
    ? rawArchetype
    : "classic_stick";
  const base = BODY_ARCHETYPE_PRESETS[archetype];
  const sl = safePlainObject(cfg.body_sliders ?? cfg.sliders);

  const pick = (camel, snake, defVal, bounds) => {
    const raw =
      sl[camel] !== undefined
        ? sl[camel]
        : sl[snake] !== undefined
          ? sl[snake]
          : cfg[camel] !== undefined
            ? cfg[camel]
            : cfg[snake];
    return raw !== undefined ? finiteClamp(raw, bounds[0], bounds[1], defVal) : defVal;
  };

  const shoulderWidth = pick("shoulderWidth", "shoulder_width", base.shoulderWidth, BODY_SLIDER_BOUNDS.shoulderWidth);
  const waistTaper = pick("waistTaper", "waist_taper", base.waistTaper, BODY_SLIDER_BOUNDS.waistTaper);
  const chestBulk = pick("chestBulk", "chest_bulk", base.chestBulk, BODY_SLIDER_BOUNDS.chestBulk);
  const armBulk = pick("armBulk", "arm_bulk", base.armBulk, BODY_SLIDER_BOUNDS.armBulk);
  const legBulk = pick("legBulk", "leg_bulk", base.legBulk, BODY_SLIDER_BOUNDS.legBulk);
  const heightScale = pick("heightScale", "height_scale", base.heightScale, BODY_SLIDER_BOUNDS.heightScale);

  const hasCustomSliders =
    archetype !== "classic_stick" ||
    Math.abs(armBulk - 1) > 0.05 ||
    Math.abs(legBulk - 1) > 0.05 ||
    Math.abs(shoulderWidth - 1) > 0.05 ||
    Math.abs(chestBulk - 1) > 0.05;

  return {
    archetype,
    shoulderWidth,
    waistTaper,
    chestBulk,
    armBulk,
    legBulk,
    heightScale,
    headScale: base.headScale,
    contouredLimbs: Boolean(base.contouredLimbs || hasCustomSliders),
  };
}

/**
 * Dynamic bicep flex equation `B_flex(theta)` (Plan v4.3 §22):
 * curling the elbow swells the upper-arm bicep contour smoothly and deterministically.
 *
 * @param {number} elbowBendRad
 * @param {number} armBulk
 * @returns {number}
 */
export function computeBicepFlexBulge(elbowBendRad, armBulk = 1.0) {
  const bend = Math.min(Math.PI, Math.abs(finiteClamp(elbowBendRad, -Math.PI * 2, Math.PI * 2, 0)));
  const bulk = finiteClamp(armBulk, 0.65, 2.2, 1.0);
  const flexSin = Math.sin(bend * 0.5);
  return Number((bulk * (0.14 + 0.42 * flexSin * flexSin)).toFixed(4));
}

function validSlotPiece(slotName, value, fallback = "none") {
  const list = WARDROBE_SLOTS[slotName];
  if (!list) return fallback;
  const key = safeString(value, "").toLowerCase();
  if (key && list.includes(key)) return key;
  return fallback;
}

/**
 * Resolve 7-slot modular wardrobe specification with 100% backward compatibility
 * for legacy Wave 5 `outfit`, `hair`, `accessory`, and `outfit_color` keys.
 *
 * @param {object} actorCfg
 */
export function resolveWardrobeSpec(actorCfg) {
  const cfg = safePlainObject(actorCfg);
  const bodyMorph = resolveBodyMorph(cfg);
  const legacyOutfit = safeString(cfg.outfit, "suit_tie").toLowerCase();
  const mappedLegacy = Object.hasOwn(LEGACY_OUTFIT_TO_WARDROBE, legacyOutfit)
    ? LEGACY_OUTFIT_TO_WARDROBE[legacyOutfit]
    : LEGACY_OUTFIT_TO_WARDROBE.suit_tie;

  const wCfg = safePlainObject(cfg.wardrobe);
  const hasExplicitWardrobe =
    Object.keys(wCfg).length > 0 ||
    cfg.top_base !== undefined ||
    cfg.outerwear !== undefined ||
    cfg.neckwear !== undefined ||
    cfg.bottoms !== undefined ||
    cfg.footwear !== undefined ||
    cfg.headwear_and_hair !== undefined ||
    cfg.fabric !== undefined ||
    cfg.fabric_pattern !== undefined;

  const topBase = validSlotPiece("top_base", wCfg.top_base ?? cfg.top_base, mappedLegacy.top_base);
  const outerwear = validSlotPiece("outerwear", wCfg.outerwear ?? cfg.outerwear, mappedLegacy.outerwear);
  const neckwear = validSlotPiece("neckwear", wCfg.neckwear ?? cfg.neckwear, mappedLegacy.neckwear);
  const bottoms = validSlotPiece("bottoms", wCfg.bottoms ?? cfg.bottoms, mappedLegacy.bottoms);
  const footwear = validSlotPiece("footwear", wCfg.footwear ?? cfg.footwear, mappedLegacy.footwear);
  const headwearAndHair = validSlotPiece(
    "headwear_and_hair",
    wCfg.headwear_and_hair ?? cfg.headwear_and_hair ?? cfg.hair,
    "none",
  );
  const accessories = validSlotPiece(
    "accessories",
    wCfg.accessories ?? wCfg.accessory ?? cfg.accessories ?? cfg.accessory,
    "none",
  );

  const rawFabric = safeString(
    wCfg.fabric ?? wCfg.fabric_pattern ?? cfg.fabric ?? cfg.fabric_pattern ?? mappedLegacy.fabric,
    "none",
  ).toLowerCase();
  const fabric = SUPPORTED_FABRIC_PATTERNS.includes(rawFabric) ? rawFabric : "none";

  const isPureStick =
    legacyOutfit === "pure_stick" &&
    topBase === "none" &&
    outerwear === "none" &&
    bottoms !== "overalls_bib" &&
    bottoms !== "pleated_skirt";

  return {
    bodyMorph,
    legacyOutfit,
    hasExplicitWardrobe,
    isPureStick,
    fabric,
    slots: {
      top_base: topBase,
      outerwear,
      neckwear,
      bottoms,
      footwear,
      headwear_and_hair: headwearAndHair,
      accessories,
    },
    colors: {
      primary: sanitizeCssColor(
        wCfg.primary_color ?? cfg.outfit_color,
        outerwear === "lab_coat" ? "#f8fafc" : "#1e3a5f",
      ),
      secondary: sanitizeCssColor(wCfg.secondary_color ?? cfg.top_color, "#f8fafc"),
      accent: sanitizeCssColor(wCfg.accent_color ?? cfg.accent_color, "#f59e0b"),
      bottoms: sanitizeCssColor(wCfg.bottoms_color ?? cfg.bottoms_color, "#1e293b"),
      footwear: sanitizeCssColor(wCfg.footwear_color ?? cfg.shoe_color, "#18181b"),
      hair: sanitizeCssColor(wCfg.hair_color ?? cfg.hair_color, "#1f2937"),
      hat: sanitizeCssColor(wCfg.hat_color ?? cfg.hat_color, "#1d4ed8"),
      ink: sanitizeCssColor(cfg.ink_color, "#18181b"),
    },
  };
}

/**
 * Trace a single-segment C1 Cubic Bezier contoured muscle/limb capsule (`D4b` Trace-Closure compatible).
 */
export function traceMuscleSegmentPath(ctx, p0, p1, rStart, rEnd, bulgeFactor = 0.2, bulgeSide = 1) {
  const dx = p1.x - p0.x;
  const dy = p1.y - p0.y;
  const len = Math.hypot(dx, dy);
  if (len < 1e-3) {
    ctx.beginPath();
    ctx.arc(p0.x, p0.y, Math.max(1.5, rStart), 0, Math.PI * 2);
    return;
  }
  const ux = dx / len;
  const uy = dy / len;
  const nx = -uy;
  const ny = ux;
  const bulgePx = Math.max(0, bulgeFactor) * Math.max(rStart, rEnd) * 0.65;
  const sideA = bulgeSide >= 0 ? bulgePx : bulgePx * 0.25;
  const sideB = bulgeSide >= 0 ? bulgePx * 0.25 : bulgePx;

  const sAx = p0.x + nx * rStart;
  const sAy = p0.y + ny * rStart;
  const eAx = p1.x + nx * rEnd;
  const eAy = p1.y + ny * rEnd;
  const sBx = p0.x - nx * rStart;
  const sBy = p0.y - ny * rStart;
  const eBx = p1.x - nx * rEnd;
  const eBy = p1.y - ny * rEnd;

  ctx.beginPath();
  ctx.moveTo(sAx, sAy);
  if (typeof ctx.bezierCurveTo === "function") {
    ctx.bezierCurveTo(
      p0.x + ux * (len * 0.32) + nx * (rStart * 1.15 + sideA),
      p0.y + uy * (len * 0.32) + ny * (rStart * 1.15 + sideA),
      p0.x + ux * (len * 0.68) + nx * (rEnd * 1.06 + sideA * 0.35),
      p0.y + uy * (len * 0.68) + ny * (rEnd * 1.06 + sideA * 0.35),
      eAx,
      eAy,
    );
    // Outer end-cap around p1 passes through +u (decreasing angle from +n to -n -> anticlockwise=true)
    ctx.arc(p1.x, p1.y, Math.max(1.2, rEnd), Math.atan2(ny, nx), Math.atan2(-ny, -nx), true);
    ctx.bezierCurveTo(
      p0.x + ux * (len * 0.68) - nx * (rEnd * 1.06 + sideB * 0.35),
      p0.y + uy * (len * 0.68) - ny * (rEnd * 1.06 + sideB * 0.35),
      p0.x + ux * (len * 0.32) - nx * (rStart * 1.15 + sideB),
      p0.y + uy * (len * 0.32) - ny * (rStart * 1.15 + sideB),
      sBx,
      sBy,
    );
    // Outer end-cap around p0 passes through -u (decreasing angle from -n to +n -> anticlockwise=true)
    ctx.arc(p0.x, p0.y, Math.max(1.2, rStart), Math.atan2(-ny, -nx), Math.atan2(ny, nx), true);
  } else {
    ctx.lineTo(eAx, eAy);
    ctx.lineTo(eBx, eBy);
    ctx.lineTo(sBx, sBy);
  }
  ctx.closePath();
}

function drawLocalMuscleSegment(ctx, a, b, rStart, rEnd, bulgeFactor, bulgeSide, fillStyle) {
  const dx = b.x - a.x;
  const dy = b.y - a.y;
  const len = Math.hypot(dx, dy);
  if (len < 1e-4) return;
  const ang = Math.atan2(dy, dx);
  ctx.save();
  ctx.translate(a.x, a.y);
  ctx.rotate(ang);
  ctx.fillStyle = fillStyle;
  traceMuscleSegmentPath(ctx, { x: 0, y: 0 }, { x: len, y: 0 }, rStart, rEnd, bulgeFactor, bulgeSide);
  ctx.fill();
  ctx.stroke();
  ctx.restore();
}

/**
 * Draw a contoured 2-segment arm with deltoid cap, dynamic `B_flex(theta)` bicep curve, and sleeve styling.
 */
export function drawContouredArm(ctx, arm, opts) {
  const { headR, bodyMorph, fillColor, sleeveColor, fabricPattern, inkColor, strokeW, elbowBendRad, dirSign } = opts;
  const baseR = Math.max(2.5, headR * 0.088 * bodyMorph.armBulk);
  const flex = computeBicepFlexBulge(elbowBendRad, bodyMorph.armBulk);
  const isSleeved = Boolean(sleeveColor && sleeveColor !== "none");
  const sleeveFill = isSleeved ? (fabricPattern || sleeveColor) : fillColor;

  ctx.save();
  ctx.strokeStyle = inkColor;
  ctx.lineWidth = Math.max(1.4, strokeW * 0.85);
  ctx.lineJoin = "round";

  // Upper arm (deltoid + bicep flex; drawn in segment-local space so sleeve fabrics move with arm!)
  drawLocalMuscleSegment(ctx, arm.sh, arm.elbow, baseR * 1.18, baseR * 0.84, flex, dirSign, sleeveFill);

  // Forearm (tapered wrist)
  const foreFill = isSleeved && opts.longSleeve ? sleeveFill : fillColor;
  drawLocalMuscleSegment(ctx, arm.elbow, arm.wrist, baseR * 0.84, baseR * 0.58, bodyMorph.armBulk * 0.14, dirSign, foreFill);
  ctx.restore();
}

/**
 * Draw a contoured 2-segment leg (quad + calf curve) with trousers/jeans/shorts/joggers styling.
 */
export function drawContouredLeg(ctx, leg, opts) {
  const { headR, bodyMorph, bottomsPiece, legColor, skinColor, inkColor, strokeW, fabricPattern, dirSign } = opts;
  const baseR = Math.max(2.8, headR * 0.095 * bodyMorph.legBulk);
  const isShorts = bottomsPiece === "shorts";
  const hasPants = bottomsPiece !== "none" && bottomsPiece !== "pleated_skirt";

  ctx.save();
  ctx.strokeStyle = inkColor;
  ctx.lineWidth = Math.max(1.5, strokeW * 0.85);
  ctx.lineJoin = "round";

  // Thigh (anatomical quadriceps bulge FORWARD = `-dirSign` in Y-down local normal; local transform anchors fabric!)
  const thighFill = hasPants ? (fabricPattern || legColor) : skinColor;
  drawLocalMuscleSegment(ctx, leg.hip, leg.knee, baseR * 1.24, baseR * 0.86, bodyMorph.legBulk * 0.24, -dirSign, thighFill);

  // Shin (anatomical calf bulge BACKWARD = `+dirSign` in Y-down local normal)
  const shinFill = hasPants && !isShorts ? (fabricPattern || legColor) : skinColor;
  drawLocalMuscleSegment(ctx, leg.knee, leg.foot, baseR * 0.88, baseR * 0.62, bodyMorph.legBulk * 0.2, dirSign, shinFill);

  // Cargo pocket detail
  if (bottomsPiece === "cargo_pants") {
    const mx = (leg.hip.x + leg.knee.x) * 0.5;
    const my = (leg.hip.y + leg.knee.y) * 0.5;
    ctx.fillStyle = "rgba(0,0,0,0.16)";
    rRect(ctx, mx - baseR * 0.6, my - baseR * 0.45, baseR * 1.2, baseR * 0.9, baseR * 0.2);
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();
}

/**
 * Trace C1 Cubic Bezier contoured torso path with active `spineCurve` bend (`G16` fix)
 * and parametric `shoulderWidth`/`waistTaper`/`chestBulk` (`D4b` Trace-Closure compatible).
 */
export function traceContouredTorsoPath(ctx, pelvis, chest, headR, bodyMorph, opts = {}) {
  const sideNarrow = Boolean(opts.sideNarrow);
  const spineCurve = finiteClamp(opts.spineCurve ?? 0, -0.35, 0.35, 0);
  const dirSign = opts.dirSign === -1 ? -1 : 1;
  const dx = chest.x - pelvis.x;
  const dy = chest.y - pelvis.y;
  const len = Math.max(headR * 0.85, Math.hypot(dx, dy));
  const wScale = sideNarrow ? 0.78 : 1.0;

  const topHalf = headR * 0.46 * bodyMorph.shoulderWidth * wScale;
  const midHalf = headR * 0.49 * bodyMorph.chestBulk * wScale;
  const botHalf = headR * 0.48 * bodyMorph.waistTaper * wScale;
  const topY = -len;
  const curveX = spineCurve * headR * 1.35 * dirSign;

  ctx.beginPath();
  ctx.moveTo(-topHalf, topY);
  if (typeof ctx.bezierCurveTo === "function") {
    // Collar/shoulder arch
    ctx.bezierCurveTo(-topHalf * 0.4, topY - headR * 0.09, topHalf * 0.4, topY - headR * 0.09, topHalf, topY);
    // Right flank (chest bulk -> waist taper with active spineCurve)
    ctx.bezierCurveTo(
      midHalf * 1.12 + curveX,
      topY + len * 0.32,
      botHalf * 1.06 + curveX * 0.5,
      topY + len * 0.72,
      botHalf,
      0,
    );
    // Hem arch
    ctx.bezierCurveTo(botHalf * 0.4, headR * 0.09, -botHalf * 0.4, headR * 0.09, -botHalf, 0);
    // Left flank
    ctx.bezierCurveTo(
      -botHalf * 1.06 + curveX * 0.5,
      topY + len * 0.72,
      -midHalf * 1.12 + curveX,
      topY + len * 0.32,
      -topHalf,
      topY,
    );
  } else if (typeof ctx.quadraticCurveTo === "function") {
    ctx.quadraticCurveTo(0, topY - headR * 0.08, topHalf, topY);
    ctx.quadraticCurveTo(midHalf + curveX, topY + len * 0.45, botHalf, 0);
    ctx.quadraticCurveTo(0, headR * 0.09, -botHalf, 0);
    ctx.quadraticCurveTo(-midHalf + curveX, topY + len * 0.45, -topHalf, topY);
  } else {
    ctx.rect(-botHalf, topY, botHalf * 2, len);
  }
  ctx.closePath();

  return { len, topHalf, botHalf, topY, curveX };
}

/**
 * Draw full layered 7-slot modular torso (`top_base` + `outerwear` + `neckwear` + `bottoms` waist + `fabric` pattern)
 * with stateless secondary follow-through sway (`f(t - 45ms)`).
 */
export function drawModularTorsoWardrobe(ctx, pelvis, chest, headR, spec, opts = {}) {
  const { bodyMorph, slots, colors, fabric } = spec;
  const strokeW = finiteClamp(opts.strokeW ?? 2.2, 1, 14, 2.2);
  const sideNarrow = Boolean(opts.sideNarrow);
  const spineCurve = finiteClamp(opts.spineCurve ?? 0, -0.35, 0.35, 0);
  const swayRad = finiteClamp(opts.followThroughSway ?? 0, -0.45, 0.45, 0);
  const dirSign = opts.dirSign === -1 ? -1 : 1;
  const dx = chest.x - pelvis.x;
  const dy = chest.y - pelvis.y;
  const angle = Math.atan2(dx, -dy);

  ctx.save();
  ctx.translate(pelvis.x, pelvis.y);
  ctx.rotate(angle);

  // Optional back cape (rendered behind torso with follow-through sway!)
  if (slots.outerwear === "cape_cloak") {
    const len = Math.max(headR * 0.9, Math.hypot(dx, dy));
    const swayPx = Math.sin(swayRad) * headR * 0.65;
    ctx.save();
    ctx.fillStyle = colors.accent;
    ctx.strokeStyle = colors.ink;
    ctx.lineWidth = Math.max(1.4, strokeW * 0.85);
    ctx.beginPath();
    ctx.moveTo(-headR * 0.48 * bodyMorph.shoulderWidth, -len);
    ctx.lineTo(headR * 0.48 * bodyMorph.shoulderWidth, -len);
    ctx.lineTo(headR * 0.86 + swayPx, headR * 0.35);
    ctx.lineTo(-headR * 0.86 + swayPx, headR * 0.35);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  // Optional backpack behind torso
  if (slots.accessories === "backpack") {
    const len = Math.max(headR * 0.9, Math.hypot(dx, dy));
    ctx.save();
    ctx.fillStyle = colors.accent;
    ctx.strokeStyle = colors.ink;
    ctx.lineWidth = Math.max(1.4, strokeW * 0.85);
    rRect(ctx, -headR * 0.68 * bodyMorph.shoulderWidth, -len * 0.88, headR * 1.36 * bodyMorph.shoulderWidth, len * 0.72, headR * 0.2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  }

  // Primary torso fill (with cached fabric pattern when specified!)
  const geom = traceContouredTorsoPath(ctx, pelvis, chest, headR, bodyMorph, {
    sideNarrow,
    spineCurve,
    dirSign,
  });
  const isBareTorso =
    slots.top_base === "none" && (slots.outerwear === "none" || slots.outerwear === "cape_cloak");
  const baseFillColor = isBareTorso
    ? sanitizeCssColor(opts.skinColor, "#fde68a")
    : slots.outerwear !== "none" && slots.outerwear !== "cape_cloak"
      ? colors.primary
      : slots.top_base === "dress_shirt"
        ? colors.secondary
        : colors.primary;
  const pat = isBareTorso ? baseFillColor : getFabricPattern(ctx, fabric, baseFillColor, colors.accent);
  ctx.fillStyle = pat;
  ctx.fill();

  const { len, topHalf, botHalf, topY } = geom;
  const maxHalf = Math.max(topHalf, botHalf);

  // Clipped layered garment details
  if (typeof ctx.clip === "function") {
    ctx.save();
    traceContouredTorsoPath(ctx, pelvis, chest, headR, bodyMorph, {
      sideNarrow,
      spineCurve,
      dirSign,
    });
    ctx.clip();

    // Cel right-side shadow band (sized to maxHalf so V-tapered chests stay shaded cleanly!)
    ctx.fillStyle = "rgba(0, 0, 0, 0.16)";
    ctx.fillRect(maxHalf * 0.24, topY - 12, maxHalf * 1.15, len + 28);

    // Top base interior details
    if (slots.top_base === "striped_sweater") {
      ctx.fillStyle = colors.accent;
      for (let sy = topY + len * 0.16; sy < 0; sy += len * 0.19) {
        ctx.fillRect(-maxHalf * 1.25, sy, maxHalf * 2.5, len * 0.08);
      }
    } else if (slots.top_base === "hoodie_pullover") {
      const cordSway = Math.sin(swayRad) * headR * 0.14;
      ctx.strokeStyle = "#f8fafc";
      ctx.lineWidth = Math.max(1.4, strokeW * 0.68);
      ctx.beginPath();
      ctx.moveTo(-topHalf * 0.24, topY + len * 0.08);
      ctx.lineTo(-topHalf * 0.28 + cordSway, topY + len * 0.38);
      ctx.moveTo(topHalf * 0.24, topY + len * 0.08);
      ctx.lineTo(topHalf * 0.28 + cordSway, topY + len * 0.38);
      ctx.stroke();
      ctx.fillStyle = "rgba(0,0,0,0.16)";
      rRect(ctx, -botHalf * 0.64, topY + len * 0.6, botHalf * 1.28, len * 0.3, headR * 0.12);
      ctx.fill();
    } else if (slots.top_base === "sport_jersey") {
      ctx.strokeStyle = colors.accent;
      ctx.lineWidth = Math.max(2, strokeW * 1.05);
      ctx.beginPath();
      ctx.arc(0, topY, topHalf * 0.52, 0.15, Math.PI - 0.15);
      ctx.stroke();
      if (typeof ctx.fillText === "function") {
        ctx.fillStyle = colors.accent;
        ctx.font = `900 ${Math.round(headR * 0.44)}px Vazirmatn, sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(sanitizeText(opts.jerseyNumber || "10", 4), 0, topY + len * 0.48);
      }
    } else if (slots.top_base === "polo_shirt" || slots.top_base === "henley") {
      ctx.strokeStyle = colors.ink;
      ctx.lineWidth = Math.max(1.2, strokeW * 0.6);
      ctx.beginPath();
      ctx.moveTo(0, topY);
      ctx.lineTo(0, topY + len * 0.34);
      ctx.stroke();
      ctx.fillStyle = "#f8fafc";
      ctx.beginPath();
      ctx.arc(0, topY + len * 0.15, Math.max(1.6, headR * 0.04), 0, Math.PI * 2);
      ctx.arc(0, topY + len * 0.27, Math.max(1.6, headR * 0.04), 0, Math.PI * 2);
      ctx.fill();
    } else if (slots.top_base === "turtleneck") {
      ctx.fillStyle = "rgba(0,0,0,0.18)";
      ctx.fillRect(-topHalf * 0.42, topY - headR * 0.08, topHalf * 0.84, headR * 0.22);
    } else if (slots.top_base === "crop_top") {
      ctx.fillStyle = opts.skinColor || "#f2cfa9";
      ctx.fillRect(-botHalf * 1.1, topY + len * 0.72, botHalf * 2.2, len * 0.34);
    }

    // Outerwear lapels / seams / zippers / pockets
    if (
      slots.outerwear === "suit_jacket" ||
      slots.outerwear === "blazer" ||
      slots.outerwear === "lab_coat" ||
      slots.outerwear === "trench_coat" ||
      slots.outerwear === "vest_waistcoat"
    ) {
      ctx.fillStyle = slots.outerwear === "lab_coat" ? "#334155" : colors.secondary;
      ctx.beginPath();
      ctx.moveTo(-topHalf * 0.45, topY - 2);
      ctx.lineTo(topHalf * 0.45, topY - 2);
      ctx.lineTo(0, topY + len * 0.52);
      ctx.closePath();
      ctx.fill();

      // Center coat seam & buttons
      ctx.strokeStyle = colors.ink;
      ctx.lineWidth = Math.max(1.2, strokeW * 0.65);
      ctx.beginPath();
      ctx.moveTo(0, topY + len * 0.52);
      ctx.lineTo(0, 2);
      ctx.stroke();
      ctx.fillStyle = colors.ink;
      ctx.beginPath();
      ctx.arc(topHalf * 0.2, topY + len * 0.66, Math.max(1.8, headR * 0.045), 0, Math.PI * 2);
      ctx.arc(topHalf * 0.2, topY + len * 0.82, Math.max(1.8, headR * 0.045), 0, Math.PI * 2);
      ctx.fill();
    } else if (slots.outerwear === "leather_jacket" || slots.outerwear === "bomber_jacket" || slots.outerwear === "denim_jacket") {
      // Zipper / placket
      ctx.strokeStyle = "#e2e8f0";
      ctx.lineWidth = Math.max(1.5, strokeW * 0.75);
      ctx.beginPath();
      ctx.moveTo(0, topY + len * 0.06);
      ctx.lineTo(0, 0);
      ctx.stroke();
      if (slots.outerwear === "bomber_jacket") {
        ctx.fillStyle = colors.accent;
        ctx.fillRect(-botHalf * 1.1, -len * 0.14, botHalf * 2.2, len * 0.16);
      }
    } else if (slots.outerwear === "tactical_vest") {
      ctx.fillStyle = "rgba(15, 23, 42, 0.32)";
      rRect(ctx, -botHalf * 0.66, topY + len * 0.18, botHalf * 0.56, len * 0.24, 3);
      ctx.fill();
      rRect(ctx, botHalf * 0.1, topY + len * 0.18, botHalf * 0.56, len * 0.24, 3);
      ctx.fill();
      rRect(ctx, -botHalf * 0.66, topY + len * 0.52, botHalf * 1.32, len * 0.22, 3);
      ctx.fill();
    } else if (slots.outerwear === "apron") {
      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(-botHalf * 0.78, topY + len * 0.26, botHalf * 1.56, len * 0.78);
      ctx.strokeStyle = colors.ink;
      ctx.strokeRect(-botHalf * 0.78, topY + len * 0.26, botHalf * 1.56, len * 0.78);
    }

    // Overalls bib overlay
    if (slots.bottoms === "overalls_bib") {
      const bibHalf = Math.max(botHalf * 1.04, maxHalf * 0.72);
      ctx.fillStyle = colors.accent;
      ctx.fillRect(-bibHalf, topY + len * 0.38, bibHalf * 2, len * 0.65);
      ctx.fillRect(-topHalf * 0.64, topY, topHalf * 0.28, len * 0.42);
      ctx.fillRect(topHalf * 0.36, topY, topHalf * 0.28, len * 0.42);
    }

    // Neckwear (with stateless secondary follow-through sway!)
    const swayX = Math.sin(swayRad) * headR * 0.22;
    if (slots.neckwear === "necktie") {
      ctx.fillStyle = colors.accent;
      ctx.beginPath();
      ctx.moveTo(-topHalf * 0.12, topY + len * 0.06);
      ctx.lineTo(topHalf * 0.12, topY + len * 0.06);
      ctx.lineTo(topHalf * 0.18 + swayX, topY + len * 0.44);
      ctx.lineTo(swayX, topY + len * 0.56);
      ctx.lineTo(-topHalf * 0.18 + swayX, topY + len * 0.44);
      ctx.closePath();
      ctx.fill();
    } else if (slots.neckwear === "bowtie") {
      ctx.fillStyle = colors.accent;
      ctx.beginPath();
      ctx.moveTo(0, topY + len * 0.1);
      ctx.lineTo(-topHalf * 0.34, topY + len * 0.02);
      ctx.lineTo(-topHalf * 0.34, topY + len * 0.18);
      ctx.closePath();
      ctx.moveTo(0, topY + len * 0.1);
      ctx.lineTo(topHalf * 0.34, topY + len * 0.02);
      ctx.lineTo(topHalf * 0.34, topY + len * 0.18);
      ctx.closePath();
      ctx.fill();
    } else if (slots.neckwear === "scarf") {
      ctx.fillStyle = colors.accent;
      rRect(ctx, -topHalf * 0.65, topY - headR * 0.04, topHalf * 1.3, headR * 0.24, headR * 0.1);
      ctx.fill();
      ctx.beginPath();
      ctx.moveTo(topHalf * 0.15, topY + headR * 0.16);
      ctx.lineTo(topHalf * 0.44, topY + headR * 0.16);
      ctx.lineTo(topHalf * 0.48 + swayX * 1.2, topY + len * 0.62);
      ctx.lineTo(topHalf * 0.16 + swayX * 1.2, topY + len * 0.62);
      ctx.closePath();
      ctx.fill();
    } else if (slots.neckwear === "gold_chain") {
      ctx.strokeStyle = "#facc15";
      ctx.lineWidth = Math.max(2, headR * 0.055);
      ctx.beginPath();
      ctx.arc(0, topY + len * 0.08, topHalf * 0.45, 0.2, Math.PI - 0.2);
      ctx.stroke();
    } else if (slots.neckwear === "lanyard_badge") {
      ctx.strokeStyle = colors.accent;
      ctx.lineWidth = Math.max(1.5, strokeW * 0.6);
      ctx.beginPath();
      ctx.moveTo(-topHalf * 0.22, topY);
      ctx.lineTo(swayX, topY + len * 0.46);
      ctx.lineTo(topHalf * 0.22, topY);
      ctx.stroke();
      ctx.fillStyle = "#f8fafc";
      rRect(ctx, -headR * 0.18 + swayX, topY + len * 0.46, headR * 0.36, headR * 0.24, 3);
      ctx.fill();
    } else if (slots.neckwear === "stethoscope") {
      ctx.strokeStyle = "#334155";
      ctx.lineWidth = Math.max(2, strokeW * 0.85);
      ctx.beginPath();
      ctx.arc(0, topY + len * 0.14, topHalf * 0.42, 0.1, Math.PI - 0.1);
      ctx.stroke();
      ctx.fillStyle = "#94a3b8";
      ctx.beginPath();
      ctx.arc(topHalf * 0.36, topY + len * 0.42, headR * 0.09, 0, Math.PI * 2);
      ctx.fill();
    } else if (slots.neckwear === "bandana") {
      ctx.fillStyle = colors.accent;
      ctx.beginPath();
      ctx.moveTo(-topHalf * 0.56, topY + len * 0.04);
      ctx.lineTo(topHalf * 0.56, topY + len * 0.04);
      ctx.lineTo(0, topY + len * 0.36);
      ctx.closePath();
      ctx.fill();
    } else if (slots.neckwear === "medal_ribbon") {
      ctx.strokeStyle = "#dc2626";
      ctx.lineWidth = Math.max(2, strokeW * 0.9);
      ctx.beginPath();
      ctx.moveTo(-topHalf * 0.26, topY);
      ctx.lineTo(0, topY + len * 0.38);
      ctx.lineTo(topHalf * 0.26, topY);
      ctx.stroke();
      ctx.fillStyle = "#facc15";
      ctx.beginPath();
      ctx.arc(0, topY + len * 0.44, headR * 0.14, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.restore();
  }

  // Crisp outer ink contour
  traceContouredTorsoPath(ctx, pelvis, chest, headR, bodyMorph, {
    sideNarrow,
    spineCurve,
    dirSign,
  });
  ctx.strokeStyle = colors.ink;
  ctx.lineWidth = strokeW;
  ctx.lineJoin = "round";
  ctx.stroke();

  // Optional pleated skirt flaring below pelvis
  if (slots.bottoms === "pleated_skirt") {
    ctx.fillStyle = colors.bottoms;
    ctx.strokeStyle = colors.ink;
    ctx.lineWidth = Math.max(1.5, strokeW * 0.85);
    ctx.beginPath();
    ctx.moveTo(-botHalf * 0.96, -2);
    ctx.lineTo(botHalf * 0.96, -2);
    ctx.lineTo(botHalf * 1.48, headR * 0.62);
    ctx.lineTo(-botHalf * 1.48, headR * 0.62);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }

  ctx.restore();
}

/**
 * Draw footwear piece from the 7-piece `footwear` slot.
 */
export function drawModularFootwear(ctx, x, y, dirSign, headR, footwearPiece, shoeColor, inkColor, strokeW) {
  if (footwearPiece === "barefoot") return;
  const facingDir = dirSign < 0 ? -1 : 1;
  ctx.save();
  ctx.translate(x + facingDir * headR * 0.14, y - headR * 0.09);
  ctx.scale(facingDir, 1);
  ctx.fillStyle = shoeColor;
  ctx.strokeStyle = inkColor;
  ctx.lineWidth = strokeW;
  ctx.lineJoin = "round";

  if (footwearPiece === "combat_boots") {
    rRect(ctx, -headR * 0.24, -headR * 0.24, headR * 0.48, headR * 0.34, headR * 0.08);
    ctx.fill();
    ctx.stroke();
  } else if (footwearPiece === "heels") {
    ctx.beginPath();
    ctx.moveTo(-headR * 0.22, -headR * 0.08);
    ctx.lineTo(headR * 0.28, headR * 0.08);
    ctx.lineTo(-headR * 0.14, headR * 0.08);
    ctx.lineTo(-headR * 0.22, headR * 0.12);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  } else if (footwearPiece === "sandals") {
    rRect(ctx, -headR * 0.24, 0, headR * 0.48, headR * 0.09, headR * 0.04);
    ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(-headR * 0.1, 0);
    ctx.lineTo(headR * 0.08, -headR * 0.1);
    ctx.stroke();
  } else {
    // sneakers, dress_oxfords, loafers
    ctx.beginPath();
    if (typeof ctx.ellipse === "function") {
      ctx.ellipse(0, 0, headR * 0.25, headR * 0.11, 0, 0, Math.PI * 2);
    } else {
      ctx.arc(0, 0, headR * 0.16, 0, Math.PI * 2);
    }
    ctx.fill();
    ctx.stroke();
    if (footwearPiece === "sneakers") {
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = Math.max(1.2, strokeW * 0.5);
      ctx.beginPath();
      ctx.moveTo(-headR * 0.18, headR * 0.05);
      ctx.lineTo(headR * 0.18, headR * 0.05);
      ctx.stroke();
    }
  }
  ctx.restore();
}

/**
 * Draw all 24 `headwear_and_hair` pieces and 12 `accessories` pieces cleanly around the head.
 */
export function drawModularHeadwearAndAccessories(ctx, hx, hy, rx, ry, dirSign, spec, opts = {}) {
  const { slots, colors } = spec;
  const hair = slots.headwear_and_hair;
  const acc = slots.accessories;
  const strokeW = finiteClamp(opts.strokeW ?? 2.2, 1, 14, 2.2);
  const swayPx = Math.sin(finiteClamp(opts.followThroughSway ?? 0, -0.45, 0.45, 0)) * rx * 0.25;

  ctx.save();
  ctx.strokeStyle = colors.ink;
  ctx.lineWidth = Math.max(1.5, strokeW * 0.85);
  ctx.lineJoin = "round";

  // 1. Hairstyles (14) & Hats (10)
  if (hair === "short" || hair === "parted" || hair === "buzz_cut") {
    ctx.fillStyle = colors.hair;
    ctx.beginPath();
    ctx.arc(hx, hy - ry * 0.14, rx * (hair === "buzz_cut" ? 1.0 : 1.03), Math.PI * 1.12, Math.PI * 1.88);
    if (typeof ctx.quadraticCurveTo === "function") {
      ctx.quadraticCurveTo(hx + rx * 0.28 * dirSign, hy - ry * 0.64, hx - rx * 0.94, hy - ry * 0.42);
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.save();
    ctx.strokeStyle = "rgba(255, 255, 255, 0.18)";
    ctx.lineWidth = Math.max(1.4, strokeW * 0.75);
    ctx.lineCap = "round";
    ctx.beginPath();
    ctx.arc(hx, hy - ry * 0.18, rx * 0.8, Math.PI * 1.24, Math.PI * 1.64);
    ctx.stroke();
    ctx.restore();
  } else if (hair === "swoosh" || hair === "pompadour") {
    const lift = hair === "pompadour" ? 1.24 : 0.95;
    ctx.fillStyle = colors.hair;
    ctx.beginPath();
    ctx.arc(hx, hy - ry * 0.1, rx * 1.04, Math.PI * 1.02, Math.PI * 1.95);
    if (typeof ctx.quadraticCurveTo === "function") {
      ctx.quadraticCurveTo(hx + rx * 0.58 * dirSign, hy - ry * lift, hx - rx * 0.95, hy - ry * 0.2);
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  } else if (hair === "spiky" || hair === "mohawk") {
    ctx.fillStyle = colors.hair;
    ctx.beginPath();
    const spikes = hair === "mohawk" ? 3 : 5;
    const span = hair === "mohawk" ? 0.35 : 0.88;
    ctx.moveTo(hx - rx * span, hy - ry * 0.5);
    for (let i = 0; i < spikes; i += 1) {
      const u0 = -span + (i / spikes) * (span * 2);
      const uMid = u0 + span / spikes;
      const u1 = u0 + (span * 2) / spikes;
      ctx.lineTo(hx + rx * uMid, hy - ry * (hair === "mohawk" ? 1.48 : 1.32));
      ctx.lineTo(hx + rx * u1, hy - ry * 0.52);
    }
    if (typeof ctx.quadraticCurveTo === "function") {
      ctx.quadraticCurveTo(hx, hy - ry * 0.64, hx - rx * span, hy - ry * 0.5);
    }
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  } else if (hair === "curly_afro") {
    ctx.fillStyle = colors.hair;
    for (let i = 0; i < 7; i += 1) {
      const a = Math.PI * 0.92 + (i / 6) * Math.PI * 1.16;
      ctx.beginPath();
      ctx.arc(hx + Math.cos(a) * rx * 0.88, hy + Math.sin(a) * ry * 0.88 - ry * 0.12, rx * 0.36, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  } else if (hair === "bald_sides") {
    ctx.fillStyle = colors.hair;
    ctx.beginPath();
    ctx.arc(hx - rx * 0.92, hy - ry * 0.08, rx * 0.22, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(hx + rx * 0.92, hy - ry * 0.08, rx * 0.22, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  } else if (hair === "bun" || hair === "ponytail") {
    ctx.fillStyle = colors.hair;
    if (hair === "bun") {
      ctx.beginPath();
      ctx.arc(hx, hy - ry * 1.06, rx * 0.34, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    } else {
      ctx.beginPath();
      ctx.moveTo(hx - dirSign * rx * 0.78, hy - ry * 0.42);
      ctx.lineTo(hx - dirSign * rx * 1.32 + swayPx, hy + ry * 0.38);
      ctx.lineTo(hx - dirSign * rx * 0.84 + swayPx, hy + ry * 0.42);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }
    ctx.beginPath();
    ctx.arc(hx, hy - ry * 0.08, rx * 1.02, Math.PI * 1.05, Math.PI * 1.95);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  } else if (hair === "long_wavy" || hair === "bob_cut") {
    const drop = hair === "long_wavy" ? ry * 1.12 : ry * 0.42;
    ctx.fillStyle = colors.hair;
    ctx.beginPath();
    ctx.arc(hx, hy - ry * 0.1, rx * 1.06, Math.PI * 0.96, Math.PI * 2.04);
    ctx.lineTo(hx + rx * 1.06 + swayPx, hy + drop);
    ctx.lineTo(hx + rx * 0.72 + swayPx, hy + drop * 0.92);
    ctx.lineTo(hx + rx * 0.88, hy - ry * 0.15);
    ctx.lineTo(hx - rx * 0.88, hy - ry * 0.15);
    ctx.lineTo(hx - rx * 0.72 + swayPx, hy + drop * 0.92);
    ctx.lineTo(hx - rx * 1.06 + swayPx, hy + drop);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  } else if (hair === "cap" || hair === "visor" || hair === "hardhat") {
    const capCol = hair === "hardhat" ? "#facc15" : colors.hat;
    ctx.fillStyle = capCol;
    ctx.beginPath();
    ctx.arc(hx, hy - ry * 0.24, rx * 1.02, Math.PI, Math.PI * 2);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    const brimW = rx * 1.15;
    const brimX = dirSign >= 0 ? hx + rx * 0.1 : hx - rx * 0.1 - brimW;
    rRect(ctx, brimX, hy - ry * 0.34, brimW, ry * 0.15, ry * 0.07);
    ctx.fill();
    ctx.stroke();
  } else if (hair === "beanie") {
    ctx.fillStyle = colors.hat;
    ctx.beginPath();
    ctx.arc(hx, hy - ry * 0.16, rx * 1.05, Math.PI * 1.04, Math.PI * 1.96);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    rRect(ctx, hx - rx * 1.04, hy - ry * 0.48, rx * 2.08, ry * 0.24, ry * 0.1);
    ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(hx, hy - ry * 1.24, rx * 0.2, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  } else if (hair === "fedora" || hair === "beret") {
    ctx.fillStyle = colors.hat;
    if (hair === "fedora") {
      rRect(ctx, hx - rx * 0.78, hy - ry * 1.26, rx * 1.56, ry * 0.64, rx * 0.14);
      ctx.fill();
      ctx.stroke();
      rRect(ctx, hx - rx * 1.24, hy - ry * 0.68, rx * 2.48, ry * 0.16, ry * 0.08);
      ctx.fill();
      ctx.stroke();
    } else {
      ctx.beginPath();
      if (typeof ctx.ellipse === "function") {
        ctx.ellipse(hx + dirSign * rx * 0.16, hy - ry * 0.88, rx * 1.08, ry * 0.36, dirSign * 0.16, 0, Math.PI * 2);
      } else {
        ctx.arc(hx, hy - ry * 0.88, rx * 0.7, 0, Math.PI * 2);
      }
      ctx.fill();
      ctx.stroke();
    }
  } else if (hair === "chef_hat") {
    ctx.fillStyle = "#f8fafc";
    rRect(ctx, hx - rx * 0.74, hy - ry * 1.02, rx * 1.48, ry * 0.46, rx * 0.1);
    ctx.fill();
    ctx.stroke();
    for (const ox of [-0.46, 0, 0.46]) {
      ctx.beginPath();
      ctx.arc(hx + ox * rx, hy - ry * 1.18, rx * 0.4, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }
  } else if (hair === "crown") {
    ctx.fillStyle = colors.accent;
    ctx.beginPath();
    ctx.moveTo(hx - rx * 0.55, hy - ry * 0.85);
    ctx.lineTo(hx - rx * 0.45, hy - ry * 1.38);
    ctx.lineTo(hx - rx * 0.15, hy - ry * 1.05);
    ctx.lineTo(hx, hy - ry * 1.48);
    ctx.lineTo(hx + rx * 0.15, hy - ry * 1.05);
    ctx.lineTo(hx + rx * 0.45, hy - ry * 1.38);
    ctx.lineTo(hx + rx * 0.55, hy - ry * 0.85);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  } else if (hair === "wizard_hat") {
    ctx.fillStyle = colors.hat;
    ctx.beginPath();
    ctx.moveTo(hx - rx * 0.84, hy - ry * 0.66);
    ctx.lineTo(hx + dirSign * rx * 0.25, hy - ry * 1.88);
    ctx.lineTo(hx + rx * 0.84, hy - ry * 0.66);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    rRect(ctx, hx - rx * 1.24, hy - ry * 0.72, rx * 2.48, ry * 0.16, ry * 0.08);
    ctx.fill();
    ctx.stroke();
  } else if (hair === "headband") {
    ctx.fillStyle = colors.accent;
    rRect(ctx, hx - rx * 0.96, hy - ry * 0.62, rx * 1.92, ry * 0.2, ry * 0.08);
    ctx.fill();
    ctx.stroke();
  }

  // 2. Accessories (12) — mirror cleanly across `dirSign` & `isSide`!
  const isSide = Boolean(opts.isSide);
  const eyeY = hy - ry * 0.06;
  const eyeCenterX = isSide ? hx + dirSign * rx * 0.23 : hx;
  const eyeOffset = isSide ? rx * 0.21 : rx * 0.32;
  if (
    acc === "glasses_round" ||
    acc === "glasses_rect" ||
    acc === "sunglasses" ||
    acc === "aviator_shades"
  ) {
    const isDark = acc === "sunglasses" || acc === "aviator_shades";
    const lensRx = isSide ? rx * 0.19 : rx * 0.24;
    const rectW = isSide ? rx * 0.4 : rx * 0.54;
    ctx.fillStyle = isDark ? "#09090b" : "rgba(255, 255, 255, 0.24)";
    ctx.strokeStyle = acc === "aviator_shades" ? "#eab308" : isDark ? "#18181b" : "#334155";
    ctx.lineWidth = Math.max(1.5, strokeW * 0.8);
    for (const s of [-1, 1]) {
      const gx = eyeCenterX + s * eyeOffset;
      if (acc === "glasses_round") {
        ctx.beginPath();
        ctx.arc(gx, eyeY, lensRx, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      } else {
        rRect(ctx, gx - rectW * 0.5, eyeY - ry * 0.18, rectW, ry * (acc === "aviator_shades" ? 0.42 : 0.35), rx * 0.12);
        ctx.fill();
        ctx.stroke();
      }
    }
    ctx.beginPath();
    ctx.moveTo(eyeCenterX - eyeOffset + lensRx, eyeY);
    ctx.lineTo(eyeCenterX + eyeOffset - lensRx, eyeY);
    ctx.stroke();
  } else if (acc === "monocle") {
    const monocleX = eyeCenterX + dirSign * eyeOffset;
    ctx.fillStyle = "rgba(255, 255, 255, 0.24)";
    ctx.strokeStyle = "#eab308";
    ctx.lineWidth = Math.max(1.6, strokeW * 0.85);
    ctx.beginPath();
    ctx.arc(monocleX, eyeY, rx * 0.24, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(monocleX + dirSign * rx * 0.2, eyeY + ry * 0.12);
    ctx.lineTo(monocleX + dirSign * rx * 0.26, hy + ry * 0.85);
    ctx.stroke();
  } else if (acc === "headphones" || acc === "headset_mic") {
    ctx.strokeStyle = "#334155";
    ctx.lineWidth = Math.max(2.5, strokeW * 1.4);
    ctx.beginPath();
    ctx.arc(hx, hy - ry * 0.05, rx * 1.12, Math.PI * 1.05, Math.PI * 1.95);
    ctx.stroke();
    ctx.fillStyle = colors.accent;
    ctx.strokeStyle = colors.ink;
    ctx.lineWidth = Math.max(1.5, strokeW * 0.8);
    rRect(ctx, hx - rx * 1.24, hy - ry * 0.28, rx * 0.24, ry * 0.56, rx * 0.1);
    ctx.fill();
    ctx.stroke();
    rRect(ctx, hx + rx * 1.0, hy - ry * 0.28, rx * 0.24, ry * 0.56, rx * 0.1);
    ctx.fill();
    ctx.stroke();
    if (acc === "headset_mic") {
      ctx.strokeStyle = "#18181b";
      ctx.lineWidth = Math.max(1.8, strokeW * 0.85);
      ctx.beginPath();
      ctx.moveTo(hx - dirSign * rx * 1.0, hy + ry * 0.16);
      ctx.lineTo(hx + dirSign * rx * 0.25, hy + ry * 0.42);
      ctx.stroke();
      ctx.fillStyle = "#18181b";
      ctx.beginPath();
      ctx.arc(hx + dirSign * rx * 0.22, hy + ry * 0.42, rx * 0.09, 0, Math.PI * 2);
      ctx.fill();
    }
  } else if (acc === "bandaid_cheek") {
    ctx.fillStyle = "#fcd34d";
    ctx.strokeStyle = "#92400e";
    ctx.lineWidth = Math.max(1.2, strokeW * 0.55);
    ctx.save();
    ctx.translate(hx + dirSign * rx * 0.44, hy + ry * 0.2);
    ctx.rotate(-0.25);
    rRect(ctx, -rx * 0.18, -ry * 0.07, rx * 0.36, ry * 0.14, ry * 0.04);
    ctx.fill();
    ctx.stroke();
    ctx.restore();
  } else if (acc === "earpiece_comms") {
    ctx.fillStyle = "#22d3ee";
    ctx.strokeStyle = colors.ink;
    ctx.beginPath();
    ctx.arc(hx + dirSign * rx * 0.96, hy + ry * 0.04, rx * 0.12, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  ctx.restore();
}
