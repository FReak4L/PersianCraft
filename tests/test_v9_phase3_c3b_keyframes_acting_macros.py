"""Phase 3 (PR C3b — Stream A) F2P + P2P Tests:
- `keyframes.mjs` v2: Persian word normalization (ZWNJ, Yeh/Kaf, diacritics),
  `resolveWordAnchorMs` (word_idx, on_word, negative offset_ms anticipation,
  global vs beat-local clock), `resolveKeyframeTimeline` (t_ms/at/on_word/
  after_prev_ms/after_id DAG + DFS cycle breaking), O(log N) binary search
  and exact duplicate-timestamp tie-breaking
- `acting_macros.mjs`: 5 load-time acting macros (`double_take`,
  `desk_slam_reveal`, `mic_drop`, `eureka_jump`, `nervous_glance`), WeakMap
  cache, `on_word` & DAG triggers, manifest-aligned `sfx_id`s
- `char_keyframes.mjs`: all 11 channels (`upper_pose`, `lower_stance`,
  `l_hand`, `r_hand`, `gaze`, `face`, `aura`, `vfx`, `prop`, `transform`,
  `photo_overlay`), macro merging with author-wins precedence
- `blueprint_puppet.mjs`: end-to-end `word_timeline` + `desk_slam_reveal` +
  `T04` word-anchored highlight + `gazeOverride` + SHA-256 Seek Parity
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
ENGINE_DIR = REPO_ROOT / "renderer" / "engine"
SCENES_DIR = REPO_ROOT / "renderer" / "scenes"
SFX_MANIFEST = REPO_ROOT / "config" / "sfx_manifest.json"


def _run_node_esm_json(script: str) -> dict[str, Any]:
    node_bin = shutil.which("node")
    assert node_bin, "Node 22 executable not found on PATH"
    proc = subprocess.run(  # noqa: S603
        [node_bin, "--input-type=module", "-e", script],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, (
        f"Node ESM failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert lines, f"Expected JSON stdout, got empty output. STDERR:\n{proc.stderr}"
    return json.loads(lines[-1])


def _load_manifest_sfx_ids() -> set[str]:
    data = json.loads(SFX_MANIFEST.read_text(encoding="utf-8"))
    items = data.get("items")
    assert isinstance(items, list) and len(items) > 0
    return {str(item["id"]) for item in items if isinstance(item, dict) and "id" in item}


def test_c3b_stream_a_static_security_and_gate1_clean() -> None:
    """Zero Math.random, innerHTML, shadowBlur, backdrop-filter, ctx.filter, or Gate-1 leaks."""
    modules = [
        ENGINE_DIR / "keyframes.mjs",
        ENGINE_DIR / "acting_macros.mjs",
        ENGINE_DIR / "char_keyframes.mjs",
        SCENES_DIR / "blueprint_puppet.mjs",
    ]
    forbidden_code_patterns = [
        re.compile(r"\bMath\.random\s*\("),
        re.compile(r"\binnerHTML\b"),
        re.compile(r"\bouterHTML\b"),
        re.compile(r"\bshadowBlur\b"),
        re.compile(r"backdrop-filter", re.IGNORECASE),
        re.compile(r"\bctx\.filter\b"),
    ]
    gate1_pattern = (
        r"\b(?:" + "bul" + "let|" + "9m" + "m|" + "para" + "bellum|" + "cart" + "ridge)\b"
    )
    gate1_re = re.compile(gate1_pattern, re.IGNORECASE)

    for mod in modules:
        assert mod.exists(), f"Missing module: {mod}"
        raw = mod.read_text(encoding="utf-8")
        assert not gate1_re.search(raw), f"Gate-1 forbidden standalone term in {mod}"
        stripped = re.sub(r"/\*.*?\*/", "", raw, flags=re.DOTALL)
        stripped = re.sub(r"//.*", "", stripped)
        for pat in forbidden_code_patterns:
            assert not pat.search(stripped), f"Forbidden pattern {pat.pattern} in {mod}"


def test_keyframes_v2_anchors_persian_zwnj_dag_and_cycle_breaking() -> None:
    """Verify all 4 anchor types, Persian ZWNJ/Yeh-Kaf normalization, DAG & cycle breaking."""
    script = r"""
import {
  normalizePersianWordToken,
  resolveWordAnchorMs,
  resolveKeyframeTimeline,
  normalizeKeyframes,
} from "./renderer/engine/keyframes.mjs";

const normExact = normalizePersianWordToken("می‌خواهم!");
const normArabic = normalizePersianWordToken("ميكَردَم؟");
const normExpectedKardam = normalizePersianWordToken("میکردم");

const wordsLocal = [
  { word: "سلام", start_ms: 100, end_ms: 350 },
  { word: "می‌خواهم", start_ms: 800, end_ms: 1200 },
  { word: "یک", start_ms: 1250, end_ms: 1400 },
  { word: "می‌خواهم", start_ms: 1900, end_ms: 2300 },
  { word: "بگویم", start: 2.5, end: 2.9 },
];

const wordsGlobal = [
  { word: "می‌خواهم", start_ms: 400, end_ms: 700 },
  { word: "می‌خواهم", start_ms: 3800, end_ms: 4200 },
  { word: "میکردم", start_ms: 4500, end_ms: 4900 },
];

const exactMs = resolveWordAnchorMs({ on_word: "می‌خواهم" }, wordsLocal);
const noZwnjMs = resolveWordAnchorMs({ on_word: "میخواهم" }, wordsLocal);
const leadInMs = resolveWordAnchorMs({ on_word: "می‌خواهم", offset_ms: -120 }, wordsLocal);
const clampZeroMs = resolveWordAnchorMs({ on_word: "سلام", offset_ms: -500 }, wordsLocal);
const secondOccMs = resolveWordAnchorMs(
  { on_word: "می‌خواهم", word_occurrence: 1 },
  wordsLocal,
);
const endEdgeMs = resolveWordAnchorMs(
  { on_word: "می‌خواهم", word_edge: "end" },
  wordsLocal,
);
const wordIdxSecMs = resolveWordAnchorMs({ word_idx: 4 }, wordsLocal);
const wordIdxClampMs = resolveWordAnchorMs({ word_idx: 999 }, wordsLocal);
const missingMs = resolveWordAnchorMs({ on_word: "ناموجود" }, wordsLocal);

const globalSubtractedMs = resolveWordAnchorMs(
  { on_word: "می‌خواهم", offset_ms: -100 },
  wordsGlobal,
  { beatStartMs: 3000 },
);
const arabicGlobalMs = resolveWordAnchorMs(
  { on_word: "ميكَردَم" },
  wordsGlobal,
  { beatStartMs: 3000 },
);
const localWithBeatStartMs = resolveWordAnchorMs(
  { on_word: "می‌خواهم" },
  wordsLocal,
  { beatStartMs: 3000 },
);

// Out-of-order after_id DAG + after_prev_ms chain + fallback on missing word
const dagTimeline = resolveKeyframeTimeline(
  [
    { id: "follow", after_id: "slam", offset_ms: 250, value: "after_slam" },
    { id: "chain_from_zero", after_prev_ms: 150, value: "chained" },
    { id: "slam", on_word: "می‌خواهم", offset_ms: -120, value: "slam_peak" },
    { id: "at_half", at: 0.5, value: "mid_beat" },
    { id: "missing_fb", on_word: "غایب", t_ms: 2100, value: "fallback_abs" },
    { id: "chain_after_fb", after_prev_ms: 300, value: "after_fb" },
  ],
  { durationMs: 4000, wordTimeline: wordsLocal },
);

const firstPrevOnly = resolveKeyframeTimeline(
  [
    { id: "p0", after_prev_ms: 120, value: "v0" },
    { id: "p1", after_prev_ms: 230, value: "v1" },
  ],
  { durationMs: 2000 },
);

// Cycle detection: self-cycle + 2-node cycle + non-cycle dependent
const cyclic = resolveKeyframeTimeline([
  { id: "self", after_id: "self", offset_ms: 100, value: "s" },
  { id: "a", after_id: "b", offset_ms: 50, value: "va" },
  { id: "b", after_id: "a", offset_ms: 80, value: "vb" },
  { id: "c", after_id: "a", offset_ms: 200, value: "vc" },
]);

// Prototype pollution defense
const protoRaw = JSON.parse('[{"t_ms": 100, "value": 1, "__proto__": {"polluted": true}}]');
const protoNorm = normalizeKeyframes(protoRaw);

console.log(JSON.stringify({
  normExact,
  normArabic,
  normExpectedKardam,
  exactMs,
  noZwnjMs,
  leadInMs,
  clampZeroMs,
  secondOccMs,
  endEdgeMs,
  wordIdxSecMs,
  wordIdxClampMs,
  missingMs,
  globalSubtractedMs,
  arabicGlobalMs,
  localWithBeatStartMs,
  dagById: Object.fromEntries(dagTimeline.map((e) => [e.id, { t: e.t_ms, kind: e.anchorKind }])),
  firstPrevById: Object.fromEntries(firstPrevOnly.map((e) => [e.id, e.t_ms])),
  cyclicById: Object.fromEntries(
    cyclic.map((e) => [e.id, { t: e.t_ms, broken: e.cycleBroken }]),
  ),
  polluted: Object.prototype.hasOwnProperty.call({}, "polluted"),
  protoLen: protoNorm.length,
}));
"""
    res = _run_node_esm_json(script)
    assert res["normExact"] == "می\u200cخواهم"
    assert res["normArabic"] == res["normExpectedKardam"]
    assert res["exactMs"] == 800
    assert res["noZwnjMs"] == 800
    assert res["leadInMs"] == 680
    assert res["clampZeroMs"] == 0
    assert res["secondOccMs"] == 1900
    assert res["endEdgeMs"] == 1200
    assert res["wordIdxSecMs"] == 2500
    assert res["wordIdxClampMs"] == 2500
    assert res["missingMs"] is None
    assert res["globalSubtractedMs"] == 700
    assert res["arabicGlobalMs"] == 1500
    assert res["localWithBeatStartMs"] == 800

    dag = res["dagById"]
    assert dag["slam"]["t"] == 680 and dag["slam"]["kind"] == "on_word"
    assert dag["follow"]["t"] == 930 and dag["follow"]["kind"] == "after_id"
    assert dag["chain_from_zero"]["t"] == 1080
    assert dag["at_half"]["t"] == 2000 and dag["at_half"]["kind"] == "at"
    assert dag["missing_fb"]["t"] == 2100 and dag["missing_fb"]["kind"] == "t_ms"
    assert dag["chain_after_fb"]["t"] == 2400

    assert res["firstPrevById"]["p0"] == 120
    assert res["firstPrevById"]["p1"] == 350

    cyc = res["cyclicById"]
    assert cyc["self"] == {"t": 0, "broken": True}
    assert cyc["a"] == {"t": 0, "broken": True}
    assert cyc["b"] == {"t": 0, "broken": True}
    assert cyc["c"] == {"t": 200, "broken": False}

    assert res["polluted"] is False
    assert res["protoLen"] == 1


def test_keyframes_v2_binary_search_64_entries_and_duplicate_tie_breaking() -> None:
    """Verify O(log N) binary search across 64 keyframes & last-wins duplicate tie-breaking."""
    script = r"""
import {
  normalizeKeyframes,
  evaluateScalarTrack,
  evaluateDiscreteTrack,
  evaluateObjectTrack,
} from "./renderer/engine/keyframes.mjs";

const track64 = Array.from({ length: 64 }, (_, i) => ({
  t_ms: i * 100,
  value: i * 10,
  pose: `pose_${i}`,
  x: Number((0.1 + (i / 63) * 0.8).toFixed(4)),
  ease: "linear",
}));

// Verify every exact node and every midpoint matches linear reference
let scalarMismatches = 0;
let discreteMismatches = 0;
let objectMismatches = 0;
for (let i = 0; i < 64; i += 1) {
  const t = i * 100;
  const s = evaluateScalarTrack(track64, t, -1);
  if (Math.abs(s - i * 10) > 1e-6) scalarMismatches += 1;
  const d = evaluateDiscreteTrack(track64, t, "none", { field: "pose", transitionMs: 0 });
  if (d.value !== `pose_${i}` || d.keyframeIndex !== i) discreteMismatches += 1;
  if (i < 63) {
    const mid = t + 50;
    const sMid = evaluateScalarTrack(track64, mid, -1);
    if (Math.abs(sMid - (i * 10 + 5)) > 1e-4) scalarMismatches += 1;
    const oMid = evaluateObjectTrack(track64, mid, { x: 0 });
    const expX = (track64[i].x + track64[i + 1].x) * 0.5;
    if (Math.abs(Number(oMid.x) - expX) > 1e-4) objectMismatches += 1;
  }
}

// Duplicate timestamps: MUST pick the LAST keyframe with kfs[i].t_ms <= t
const dupTrack = [
  { t_ms: 0, value: "zero_first", num: 1, hold: true },
  { t_ms: 0, value: "zero_last", num: 2, hold: true },
  { t_ms: 500, value: "mid_first", num: 10, ease: "linear" },
  { t_ms: 500, value: "mid_second", num: 20, ease: "linear" },
  { t_ms: 500, value: "mid_last", num: 30, ease: "linear" },
  { t_ms: 1000, value: "end_val", num: 100, ease: "linear" },
];
const dupScalar = [
  { t_ms: 0, value: 1, ease: "linear" },
  { t_ms: 0, value: 2, ease: "linear" },
  { t_ms: 500, value: 10, ease: "linear" },
  { t_ms: 500, value: 30, ease: "linear" },
  { t_ms: 1000, value: 100, ease: "linear" },
];

const dZero = evaluateDiscreteTrack(dupTrack, 0, "fb", { transitionMs: 0 });
const dMid = evaluateDiscreteTrack(dupTrack, 500, "fb", { transitionMs: 0 });
const dAfterMid = evaluateDiscreteTrack(dupTrack, 750, "fb", { transitionMs: 0 });
const sZero = evaluateScalarTrack(dupScalar, 0, -1);
const sMid = evaluateScalarTrack(dupScalar, 500, -1);
const sBetween = evaluateScalarTrack(dupScalar, 750, -1);
const oMid = evaluateObjectTrack(dupTrack, 500, { num: 0 });

const overCap = normalizeKeyframes(
  Array.from({ length: 120 }, (_, i) => ({ t_ms: i * 10, value: i })),
).length;

console.log(JSON.stringify({
  scalarMismatches,
  discreteMismatches,
  objectMismatches,
  dZeroVal: dZero.value,
  dZeroIdx: dZero.keyframeIndex,
  dMidVal: dMid.value,
  dMidIdx: dMid.keyframeIndex,
  dAfterMidVal: dAfterMid.value,
  sZero,
  sMid,
  sBetween,
  oMidNum: oMid.num,
  overCap,
}));
"""
    res = _run_node_esm_json(script)
    assert res["scalarMismatches"] == 0
    assert res["discreteMismatches"] == 0
    assert res["objectMismatches"] == 0
    assert res["dZeroVal"] == "zero_last"
    assert res["dZeroIdx"] == 1
    assert res["dMidVal"] == "mid_last"
    assert res["dMidIdx"] == 4
    assert res["dAfterMidVal"] == "mid_last"
    assert res["sZero"] == 2
    assert res["sMid"] == 30
    assert abs(res["sBetween"] - 65.0) < 1e-4
    assert res["oMidNum"] == 30
    assert res["overCap"] == 64


def test_acting_macros_all_five_expansion_caching_and_sfx_manifest_alignment() -> None:
    """Verify all 5 acting macros, WeakMap caching, on_word triggers, & real sfx_manifest IDs."""
    manifest_ids = _load_manifest_sfx_ids()
    script = r"""
import {
  SUPPORTED_ACTING_MACROS,
  ACTING_MACRO_SPECS,
  MAX_ACTING_MACROS_PER_ACTOR,
  compileActingMacro,
  compileActorMacros,
} from "./renderer/engine/acting_macros.mjs";
import { evaluateActorKeyframes } from "./renderer/engine/char_keyframes.mjs";

const words = [
  { word: "صبر", start_ms: 400, end_ms: 650 },
  { word: "می‌خواهم", start_ms: 1000, end_ms: 1350 },
];

const perMacro = {};
const allSfxIds = [];
for (const macroId of SUPPORTED_ACTING_MACROS) {
  const compiled = compileActingMacro(
    { macro: macroId, on_word: "می‌خواهم" },
    { durationMs: 3000, wordTimeline: words, actorX: 0.42 },
  );
  perMacro[macroId] = {
    startMs: compiled.startMs,
    durationMs: compiled.durationMs,
    activeChannels: Object.entries(compiled.tracks)
      .filter(([, arr]) => arr.length > 0)
      .map(([ch]) => ch),
    tactileKinds: compiled.tactileImpacts.map((imp) => imp.kind),
    foleySfx: compiled.foleyMarkers.map((m) => m.sfx_id),
    specSfx: [...ACTING_MACRO_SPECS[macroId].sfxIds],
  };
  for (const m of compiled.foleyMarkers) allSfxIds.push(m.sfx_id);
  for (const sid of ACTING_MACRO_SPECS[macroId].sfxIds) allSfxIds.push(sid);
}

// WeakMap cache identity & invalidation on context change
const actorObj = {
  id: "cached_actor",
  x: 0.5,
  acting_macros: [
    { id: "m1", macro: "double_take", on_word: "صبر" },
    { id: "m2", macro: "desk_slam_reveal", after_id: "m1", offset_ms: 700 },
  ],
};
const ctxA = { durationMs: 3000, wordTimeline: words, beatStartMs: 0 };
const c1 = compileActorMacros(actorObj, ctxA);
const c2 = compileActorMacros(actorObj, ctxA);
const cShallowClone = compileActorMacros({ ...actorObj }, ctxA);
const cDiffDur = compileActorMacros(actorObj, { ...ctxA, durationMs: 5000 });

// Cap at MAX_ACTING_MACROS_PER_ACTOR = 8 + unknown macro ignored
const overCapActor = {
  acting_macros: [
    ...Array.from({ length: 12 }, (_, i) => ({ macro: "mic_drop", t_ms: i * 100 })),
  ],
};
const cappedCompiled = compileActorMacros(overCapActor, { durationMs: 4000 });
const unknownRes = compileActingMacro({ macro: "nonexistent_macro", t_ms: 200 });

// Author explicit keyframe at identical t_ms MUST win over macro keyframe
const authorOverrideActor = {
  id: "override_test",
  acting_macros: [{ macro: "desk_slam_reveal", t_ms: 1000 }],
  face_keyframes: [{ t_ms: 1000, emotion: "money_eyes", hold: true }],
  character_fps: 30,
};
const evalAtSlam = evaluateActorKeyframes(authorOverrideActor, {
  localTimeMs: 1000,
  bundleClockMs: 1000,
  durationMs: 3000,
  fps: 30,
});
const evalBeforeSlam = evaluateActorKeyframes(authorOverrideActor, {
  localTimeMs: 200,
  bundleClockMs: 200,
  durationMs: 3000,
  fps: 30,
});

console.log(JSON.stringify({
  supported: [...SUPPORTED_ACTING_MACROS],
  maxPerActor: MAX_ACTING_MACROS_PER_ACTOR,
  perMacro,
  allSfxIds,
  cacheHitSameRef: c1 === c2,
  shallowCloneCacheHit: c1 === cShallowClone,
  diffDurRecompiled: c1 !== cDiffDur,
  chainedStartMs: c1.compiled.map((x) => x.startMs),
  cappedCount: cappedCompiled.appliedMacros.length,
  unknownIsNull: unknownRes === null,
  authorOverrideEmotion: evalAtSlam.emotion,
  authorOverrideAura: evalAtSlam.aura,
  beforeMacroEmotion: evalBeforeSlam.emotion,
  beforeMacroAura: evalBeforeSlam.aura,
}));
"""
    res = _run_node_esm_json(script)
    assert res["supported"] == [
        "double_take",
        "desk_slam_reveal",
        "mic_drop",
        "eureka_jump",
        "nervous_glance",
    ]
    assert res["maxPerActor"] == 8
    assert res["unknownIsNull"] is True
    assert res["cacheHitSameRef"] is True
    assert res["shallowCloneCacheHit"] is True
    assert res["diffDurRecompiled"] is True
    assert res["chainedStartMs"] == [400, 1100]
    assert res["cappedCount"] == 8
    assert res["authorOverrideEmotion"] == "money_eyes"
    assert res["authorOverrideAura"] == "eureka_gold"
    assert res["beforeMacroEmotion"] == "neutral"
    assert res["beforeMacroAura"] == "none"

    for sfx_id in res["allSfxIds"]:
        assert sfx_id in manifest_ids, f"Unregistered sfx_id '{sfx_id}' not in sfx_manifest.json"

    pm = res["perMacro"]
    assert pm["double_take"]["startMs"] == 1000
    assert "hit_stop" in pm["double_take"]["tactileKinds"]
    assert set(pm["double_take"]["foleySfx"]) == {"whoosh_whip", "comic_boing"}

    assert pm["desk_slam_reveal"]["startMs"] == 1000
    assert set(pm["desk_slam_reveal"]["tactileKinds"]) == {"hit_stop", "shockwave_ring"}
    assert set(pm["desk_slam_reveal"]["foleySfx"]) == {"slam_desk", "impact_boom"}

    assert set(pm["mic_drop"]["tactileKinds"]) == {"hit_stop", "shockwave_ring"}
    assert set(pm["mic_drop"]["foleySfx"]) == {"impact_sub_drop", "whoosh_fast"}

    assert "shockwave_ring" in pm["eureka_jump"]["tactileKinds"]
    assert "lower_stance" in pm["eureka_jump"]["activeChannels"]
    assert "whoosh_fast" in pm["eureka_jump"]["foleySfx"]

    assert pm["nervous_glance"]["tactileKinds"] == []
    assert "gaze" in pm["nervous_glance"]["activeChannels"]
    assert len(pm["nervous_glance"]["foleySfx"]) >= 1


def test_char_keyframes_all_11_channels_and_seek_parity() -> None:
    """Verify all 11 channels in evaluateActorKeyframes + hierarchical anchors + Seek Parity."""
    script = r"""
import { evaluateActorKeyframes } from "./renderer/engine/char_keyframes.mjs";

const words = [
  { word: "شروع", start_ms: 200, end_ms: 450 },
  { word: "می‌خواهم", start_ms: 1000, end_ms: 1400 },
  { word: "پایان", start_ms: 2000, end_ms: 2300 },
];

const actor11 = {
  id: "eleven_ch",
  character_fps: 30,
  keyframes: {
    upper_pose: [
      { t_ms: 0, upper_pose: "explain_open", hold: true },
      { on_word: "می‌خواهم", upper_pose: "point_up_eureka", hold: true },
    ],
    lower_stance: [
      { t_ms: 0, lower_stance: "stand_confident", hold: true },
      { on_word: "می‌خواهم", lower_stance: "jump_midair", hold: true },
    ],
    l_hand: [
      { t_ms: 0, l_hand: "open_palm", hold: true },
      { on_word: "می‌خواهم", l_hand: "peace_v", hold: true },
    ],
    r_hand: [
      { t_ms: 0, r_hand: "relaxed_mitten", hold: true },
      { on_word: "می‌خواهم", r_hand: "point_up", hold: true },
    ],
    gaze: [
      { t_ms: 0, value: -0.4, hold: true },
      { on_word: "می‌خواهم", value: 0.52, hold: true },
      { after_prev_ms: 600, value: 0.0, hold: true },
    ],
    face: [
      { t_ms: 0, emotion: "neutral", hold: true },
      { on_word: "می‌خواهم", emotion: "excited", hold: true },
    ],
    aura: [
      { t_ms: 0, aura: "none", hold: true },
      { on_word: "می‌خواهم", aura: "eureka_gold", hold: true },
    ],
    vfx: [
      { t_ms: 0, vfx: "", hold: true },
      { on_word: "می‌خواهم", vfx: "lightbulb", hold: true },
    ],
    prop: [
      { t_ms: 0, prop: "ledger", hand: "left", hold: true },
      { on_word: "می‌خواهم", prop: "megaphone", hand: "right", hold: true },
    ],
    transform: [
      { t_ms: 0, x: 0.25, y: 0.72, scale: 0.9, ease: "linear" },
      { t_ms: 2000, x: 0.75, y: 0.62, scale: 1.2, ease: "linear" },
    ],
    photo_overlay: [
      { t_ms: 0, photo_overlay: "", hold: true },
      { on_word: "می‌خواهم", photo_overlay: "chart_evidence_card", hold: true },
      { on_word: "پایان", photo_overlay: "", hold: true },
    ],
  },
};

const mkTiming = (t) => ({
  localTimeMs: t,
  bundleClockMs: t,
  durationMs: 3000,
  fps: 30,
  wordTimeline: words,
  beatStartMs: 0,
});

const early = evaluateActorKeyframes(actor11, mkTiming(200));
const peak1 = evaluateActorKeyframes(actor11, mkTiming(1000));
const late = evaluateActorKeyframes(actor11, mkTiming(2100));
const peak2 = evaluateActorKeyframes(actor11, mkTiming(1000));

const plainActor = { id: "plain", pose: "idle_confident" };
const plainEval = evaluateActorKeyframes(plainActor, mkTiming(500));

console.log(JSON.stringify({
  early: {
    upper: early.upperPose,
    lower: early.lowerStance,
    lHand: early.pose.lArm[2],
    rHand: early.pose.rArm[2],
    gaze: early.gazeOverride,
    face: early.emotion,
    aura: early.aura,
    vfx: early.vfx,
    prop: early.prop,
    x: Number(early.xNorm.toFixed(3)),
    photoOverlay: early.photoOverlay,
  },
  peak: {
    upper: peak1.upperPose,
    lower: peak1.lowerStance,
    lHand: peak1.pose.lArm[2],
    rHand: peak1.pose.rArm[2],
    gaze: peak1.gazeOverride,
    face: peak1.emotion,
    aura: peak1.aura,
    vfx: peak1.vfx,
    prop: peak1.prop,
    x: Number(peak1.xNorm.toFixed(3)),
    scale: Number(peak1.actorScale.toFixed(3)),
    photoOverlay: peak1.photoOverlay,
  },
  late: {
    gaze: late.gazeOverride,
    photoOverlay: late.photoOverlay,
  },
  seekParityExact: JSON.stringify(peak1) === JSON.stringify(peak2),
  plainGazeNull: plainEval.gazeOverride === null,
  plainPhotoNull: plainEval.photoOverlay === null,
}));
"""
    res = _run_node_esm_json(script)
    assert res["early"] == {
        "upper": "explain_open",
        "lower": "stand_confident",
        "lHand": "open_palm",
        "rHand": "relaxed_mitten",
        "gaze": -0.4,
        "face": "neutral",
        "aura": "none",
        "vfx": "",
        "prop": "ledger",
        "x": 0.3,
        "photoOverlay": None,
    }
    assert res["peak"] == {
        "upper": "point_up_eureka",
        "lower": "jump_midair",
        "lHand": "peace_v",
        "rHand": "point_up",
        "gaze": 0.52,
        "face": "excited",
        "aura": "eureka_gold",
        "vfx": "lightbulb",
        "prop": "megaphone",
        "x": 0.5,
        "scale": 1.05,
        "photoOverlay": "chart_evidence_card",
    }
    assert res["late"]["gaze"] == 0.0
    assert res["late"]["photoOverlay"] is None
    assert res["seekParityExact"] is True
    assert res["plainGazeNull"] is True
    assert res["plainPhotoNull"] is True


def test_blueprint_puppet_end_to_end_word_timeline_macro_textfx_gaze_and_seek_parity() -> None:
    """Verify end-to-end blueprint_puppet render with word_timeline, macro, T04 & Seek Parity."""
    manifest_ids = _load_manifest_sfx_ids()
    script = r"""
import crypto from "node:crypto";
import { renderScene } from "./renderer/scenes/blueprint_puppet.mjs";

function makeRecordingCtx() {
  const ops = [];
  const rec = (name) => (...args) => {
    ops.push([
      name,
      ...args.map((a) =>
        typeof a === "number" ? Number(a.toFixed(2)) : typeof a === "string" ? a : typeof a,
      ),
    ]);
  };
  const gradStub = { addColorStop() {} };
  const ctx = {
    globalAlpha: 1,
    fillStyle: "",
    strokeStyle: "",
    lineWidth: 1,
    lineCap: "butt",
    lineJoin: "miter",
    font: "",
    textAlign: "left",
    textBaseline: "alphabetic",
    direction: "ltr",
    save: rec("save"),
    restore: rec("restore"),
    beginPath: rec("beginPath"),
    closePath: rec("closePath"),
    moveTo: rec("moveTo"),
    lineTo: rec("lineTo"),
    quadraticCurveTo: rec("quadraticCurveTo"),
    bezierCurveTo: rec("bezierCurveTo"),
    arc: rec("arc"),
    ellipse: rec("ellipse"),
    rect: rec("rect"),
    roundRect: rec("roundRect"),
    fill: rec("fill"),
    stroke: rec("stroke"),
    fillRect: rec("fillRect"),
    strokeRect: rec("strokeRect"),
    fillText: rec("fillText"),
    strokeText: rec("strokeText"),
    translate: rec("translate"),
    rotate: rec("rotate"),
    scale: rec("scale"),
    clip: rec("clip"),
    setLineDash: rec("setLineDash"),
    measureText: (txt) => ({ width: String(txt || "").length * 24 }),
    createLinearGradient: () => gradStub,
    createRadialGradient: () => gradStub,
  };
  return { ctx, ops };
}

const wordTimeline = {
  words: [
    { word: "امروز", start_ms: 3200, end_ms: 3500 },
    { word: "می‌خواهم", start_ms: 4000, end_ms: 4450 },
    { word: "نتیجه", start_ms: 4600, end_ms: 5000 },
  ],
};

function makeState(localTimeMs, extraActorFields = {}) {
  return {
    width: 1080,
    height: 1920,
    fps: 30,
    seed: 77,
    localTimeMs,
    timeMs: 3000 + localTimeMs,
    durationMs: 3000,
    timeline: wordTimeline,
    bundle: { word_timeline: wordTimeline },
    beat: {
      id: "beat_2",
      start_ms: 3000,
      duration_ms: 3000,
      props: {
        rig_mode: "stickman",
        environment: "office_desk",
        actors: [
          {
            id: "host",
            speaker_id: "narrator",
            character_fps: 30,
            acting_macros: [{ macro: "desk_slam_reveal", on_word: "می‌خواهم" }],
            ...extraActorFields,
          },
        ],
        text_fx: {
          id: "T04",
          text: "می‌خواهم",
          on_word: "می‌خواهم",
          duration_ms: 600,
        },
      },
    },
  };
}

const runAt = (tMs, extraActorFields = {}) => {
  const { ctx, ops } = makeRecordingCtx();
  const report = renderScene(ctx, null, makeState(tMs, extraActorFields));
  const hash = crypto.createHash("sha256").update(JSON.stringify(ops)).digest("hex");
  return { report, hash, opCount: ops.length };
};

const atPeak1 = runAt(1020);
const atEarly = runAt(300);
const atAnticipation = runAt(910);
const atMidWord = runAt(1300);
const atReveal = runAt(1560);
const atPeak2 = runAt(1020);

// Double-take gazeOverride test (with & without explicit static gaze_target)
const gazeState = (gazeTarget) => ({
  width: 1080,
  height: 1920,
  fps: 30,
  seed: 19,
  localTimeMs: 600,
  timeMs: 600,
  durationMs: 2500,
  beat: {
    id: "beat_gaze",
    start_ms: 0,
    duration_ms: 2500,
    props: {
      rig_mode: "stickman",
      actors: [
        {
          id: "comic",
          character_fps: 30,
          ...(gazeTarget ? { gaze_target: gazeTarget } : {}),
          acting_macros: [{ macro: "double_take", t_ms: 600 }],
        },
      ],
    },
  },
});
const gazeAuto = renderScene(makeRecordingCtx().ctx, null, gazeState(null));
const gazeStatic = renderScene(makeRecordingCtx().ctx, null, gazeState("camera"));

console.log(JSON.stringify({
  early: {
    hitStopFrozen: atEarly.report.tactile4D.hitStopFrozen,
    activeRings: atEarly.report.tactile4D.activeRings,
    emotion: atEarly.report.actors[0].emotion,
    aura: atEarly.report.actors[0].aura,
    tfxProgress: atEarly.report.textFx.progress,
    tfxAnchorStartMs: atEarly.report.textFx.anchorStartMs,
  },
  anticipation: {
    emotion: atAnticipation.report.actors[0].emotion,
    pose: atAnticipation.report.actors[0].pose,
  },
  peak: {
    hitStopFrozen: atPeak1.report.tactile4D.hitStopFrozen,
    activeRings: atPeak1.report.tactile4D.activeRings,
    emotion: atPeak1.report.actors[0].emotion,
    aura: atPeak1.report.actors[0].aura,
    actingMacros: atPeak1.report.actors[0].actingMacros,
    foleySfxIds: atPeak1.report.tactileFoleyMarkers.map((m) => m.sfx_id),
    opCount: atPeak1.opCount,
  },
  midWord: {
    tfxRendered: atMidWord.report.textFx.rendered,
    tfxProgress: atMidWord.report.textFx.progress,
    highlightWidth: atMidWord.report.textFx.highlightRect?.width ?? 0,
  },
  reveal: {
    emotion: atReveal.report.actors[0].emotion,
    pose: atReveal.report.actors[0].pose,
  },
  seekParitySha256Equal: atPeak1.hash === atPeak2.hash,
  seekParityReportEqual: JSON.stringify(atPeak1.report) === JSON.stringify(atPeak2.report),
  gazeAutoX: gazeAuto.actors[0].targetGazeX,
  gazeStaticX: gazeStatic.actors[0].targetGazeX,
}));
"""
    res = _run_node_esm_json(script)
    assert res["early"]["hitStopFrozen"] is False
    assert res["early"]["activeRings"] == 0
    assert res["early"]["emotion"] == "neutral"
    assert res["early"]["aura"] == "none"
    assert res["early"]["tfxProgress"] == 0
    assert res["early"]["tfxAnchorStartMs"] == 1000

    assert res["anticipation"]["emotion"] == "determined_squint"
    assert "point_up_eureka" in res["anticipation"]["pose"]

    assert res["peak"]["hitStopFrozen"] is True
    assert res["peak"]["activeRings"] >= 1
    assert res["peak"]["emotion"] == "angry"
    assert res["peak"]["aura"] == "eureka_gold"
    assert res["peak"]["actingMacros"] == ["desk_slam_reveal"]
    assert set(res["peak"]["foleySfxIds"]) == {"slam_desk", "impact_boom"}
    for sfx_id in res["peak"]["foleySfxIds"]:
        assert sfx_id in manifest_ids
    assert res["peak"]["opCount"] > 20

    assert res["midWord"]["tfxRendered"] is True
    assert 0.4 <= res["midWord"]["tfxProgress"] <= 0.6
    assert res["midWord"]["highlightWidth"] > 0

    assert res["reveal"]["emotion"] == "confident"
    assert "explain_open" in res["reveal"]["pose"]

    assert res["seekParitySha256Equal"] is True
    assert res["seekParityReportEqual"] is True
    assert abs(res["gazeAutoX"] - 0.55) < 1e-3
    assert abs(res["gazeStaticX"]) < 0.12
