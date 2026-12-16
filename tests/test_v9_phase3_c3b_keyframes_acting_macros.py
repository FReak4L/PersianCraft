"""Phase 3 (PR C3b — Stream 2A) F2P + P2P Tests:
- `keyframes.mjs` v2: Persian word normalization (ZWNJ, Yeh/Kaf, diacritics),
  `resolveWordAnchorMs` (word_idx, on_word, negative offset_ms anticipation,
  global vs beat-local clock isolation, zero cross-beat leaks),
  `resolveKeyframeTimeline` (t_ms/at/on_word/after_prev_ms/after_id DAG + DFS
  cycle breaking), O(log N) binary search, duplicate-timestamp hold fix
- `acting_macros.mjs`: 16 data-driven load-time acting macros, WeakMap + LRU
  structural cache on cloned actors, overlap tail clipping, `gazeWindows`,
  `on_word` & DAG triggers, manifest-aligned `sfx_id`s
- `char_keyframes.mjs`: all 11 channels with unified discrete helper, explicit
  empty clearing, author-preserving 64-cap merge, 2D `{ x, y }` gaze + macro
  gaze window gating, pre-compiled macro pass-through
- `attention_director.mjs`: scientific Posner +180ms gaze-cueing, 9:16 mobile
  safe corridor, `on_word` attention keyframes, saccadic rhythm telemetry,
  zero-shadowBlur radial spotlight overlay, 100% Seek Parity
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
        ENGINE_DIR / "attention_director.mjs",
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


def test_acting_macros_all_sixteen_expansion_caching_and_sfx_manifest_alignment() -> None:
    """Verify all 16 macros, WeakMap/LRU cache, on_word triggers, & sfx_manifest IDs."""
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

// Cap at MAX_ACTING_MACROS_PER_ACTOR = 12 + unknown macro ignored
const overCapActor = {
  acting_macros: [
    ...Array.from({ length: 16 }, (_, i) => ({ macro: "mic_drop", t_ms: i * 100 })),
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
    expected_16 = [
        "double_take",
        "desk_slam_reveal",
        "mic_drop",
        "eureka_jump",
        "nervous_glance",
        "pointing_reveal",
        "whiteboard_explain",
        "confident_stance",
        "dramatic_turn",
        "shock_recoil",
        "slow_realization",
        "facepalm_sigh",
        "whisper_conspiracy",
        "triumph_celebrate",
        "sprint_entrance",
        "thinking_pace",
    ]
    assert res["supported"] == expected_16
    assert len(res["supported"]) == 16
    assert res["maxPerActor"] == 12
    assert res["unknownIsNull"] is True
    assert res["cacheHitSameRef"] is True
    assert res["shallowCloneCacheHit"] is True
    assert res["diffDurRecompiled"] is True
    assert res["chainedStartMs"] == [400, 1100]
    assert res["cappedCount"] == 12
    assert res["authorOverrideEmotion"] == "money_eyes"
    assert res["authorOverrideAura"] == "eureka_gold"
    assert res["beforeMacroEmotion"] == "neutral"
    assert res["beforeMacroAura"] == "none"

    for sfx_id in res["allSfxIds"]:
        assert sfx_id in manifest_ids, f"Unregistered sfx_id '{sfx_id}' not in sfx_manifest.json"

    pm = res["perMacro"]
    for macro_id in expected_16:
        assert pm[macro_id]["startMs"] == 1000
        assert pm[macro_id]["durationMs"] > 0
        assert len(pm[macro_id]["activeChannels"]) >= 2
        assert len(pm[macro_id]["foleySfx"]) >= 1
        assert set(pm[macro_id]["foleySfx"]).issubset(set(pm[macro_id]["specSfx"]))

    assert "hit_stop" in pm["double_take"]["tactileKinds"]
    assert set(pm["double_take"]["foleySfx"]) == {"whoosh_whip", "comic_boing"}

    assert set(pm["desk_slam_reveal"]["tactileKinds"]) == {"hit_stop", "shockwave_ring"}
    assert set(pm["desk_slam_reveal"]["foleySfx"]) == {"slam_desk", "impact_boom"}

    assert set(pm["mic_drop"]["tactileKinds"]) == {"hit_stop", "shockwave_ring"}
    assert set(pm["mic_drop"]["foleySfx"]) == {"impact_sub_drop", "whoosh_fast"}

    assert "shockwave_ring" in pm["eureka_jump"]["tactileKinds"]
    assert "lower_stance" in pm["eureka_jump"]["activeChannels"]
    assert "whoosh_fast" in pm["eureka_jump"]["foleySfx"]

    assert pm["nervous_glance"]["tactileKinds"] == []
    assert "gaze" in pm["nervous_glance"]["activeChannels"]

    assert set(pm["pointing_reveal"]["foleySfx"]) == {"whoosh_fast", "chart_up_chime"}
    assert set(pm["whiteboard_explain"]["foleySfx"]) == {"marker_draw", "pop_soft"}
    assert "impact_sub_drop" in pm["confident_stance"]["foleySfx"]
    assert "whoosh_whip" in pm["dramatic_turn"]["foleySfx"]
    assert "impact_boom" in pm["shock_recoil"]["foleySfx"]
    assert len(pm["shock_recoil"]["tactileKinds"]) >= 1
    assert "eureka_sparkle" in pm["slow_realization"]["foleySfx"]
    assert "pop_soft" in pm["facepalm_sigh"]["foleySfx"]
    assert "riser_tension" in pm["whisper_conspiracy"]["foleySfx"]
    assert "eureka_sparkle" in pm["triumph_celebrate"]["foleySfx"]
    assert len(pm["triumph_celebrate"]["tactileKinds"]) >= 1
    assert {"footstep_run", "whoosh_fast"}.issubset(set(pm["sprint_entrance"]["foleySfx"]))
    assert "footstep_wood" in pm["thinking_pace"]["foleySfx"]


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


def test_keyframes_v2_duplicate_timestamp_hold_and_word_clock_isolation() -> None:
    """Verify P1 duplicate-t_ms hold fix & strict global vs beat-local word isolation."""
    script = r"""
import { evaluateDiscreteTrack, resolveWordAnchorMs } from "./renderer/engine/keyframes.mjs";
import { evaluateActorKeyframes, UPPER_POSES } from "./renderer/engine/char_keyframes.mjs";

// 1. Duplicate t_ms=0: hold stamp_slam (prog===1), NOT blend from point_up_eureka
const dupZero = [
  { t_ms: 0, upper_pose: "point_up_eureka", transition_ms: 85 },
  { t_ms: 0, upper_pose: "stamp_slam", transition_ms: 60 },
  { t_ms: 480, upper_pose: "explain_open", transition_ms: 160 },
];
const atZero = evaluateDiscreteTrack(dupZero, 0, "explain_open", {
  field: "upper_pose",
  transitionMs: 180,
});
const at20 = evaluateDiscreteTrack(dupZero, 20, "explain_open", {
  field: "upper_pose",
  transitionMs: 180,
});

// Real desk_slam_reveal at t_ms=0 must render stamp_slam arm angles at t=0 and t=20
const slamAtZeroActor = {
  id: "slam0",
  character_fps: 30,
  breath_weight: 0,
  acting_macros: [{ macro: "desk_slam_reveal", t_ms: 0 }],
};
const evalSlam0 = evaluateActorKeyframes(slamAtZeroActor, {
  localTimeMs: 0,
  bundleClockMs: 0,
  durationMs: 2000,
  fps: 30,
});
const evalSlam20 = evaluateActorKeyframes(slamAtZeroActor, {
  localTimeMs: 20,
  bundleClockMs: 20,
  durationMs: 2000,
  fps: 30,
});

// 2. Author override at duplicate t_ms=1000 skips overridden macro pose for prevValue
const dupMid = [
  { t_ms: 0, upper_pose: "explain_open", hold: true },
  { t_ms: 1000, upper_pose: "stamp_slam", transition_ms: 100 },
  { t_ms: 1000, upper_pose: "arms_crossed", transition_ms: 100 },
];
const atMidDup = evaluateDiscreteTrack(dupMid, 1050, "explain_open", {
  field: "upper_pose",
  transitionMs: 100,
});

// 3. Beat-local word at 2500ms with beatStartMs=2000, durationMs=4000 stays 2500ms
const beatLocalWords = [
  { word: "شروع", start_ms: 200, end_ms: 500 },
  { word: "هدف", start_ms: 2500, end_ms: 2900 },
];
const localTargetMs = resolveWordAnchorMs(
  { on_word: "هدف" },
  beatLocalWords,
  { beatStartMs: 2000, durationMs: 4000 },
);
const explicitLocalSingleMs = resolveWordAnchorMs(
  { on_word: "تنها" },
  { local: true, words: [{ word: "تنها", start_ms: 2500, end_ms: 2800 }] },
  { beatStartMs: 2000, durationMs: 4000 },
);
const explicitClockLocalMs = resolveWordAnchorMs(
  { on_word: "تنها" },
  [{ word: "تنها", start_ms: 2500, end_ms: 2800 }],
  { beatStartMs: 2000, durationMs: 4000, clockMode: "beat_local" },
);

// 4. Global timeline bounded strictly to [beatStartMs, beatStartMs + durationMs]
const multiBeatGlobal = [
  { word: "قبلی", start_ms: 400, end_ms: 700 },
  { word: "فعلی", start_ms: 3500, end_ms: 3900 },
  { word: "بعدی", start_ms: 7200, end_ms: 7600 },
];
const priorLeak = resolveWordAnchorMs(
  { on_word: "قبلی" },
  multiBeatGlobal,
  { beatStartMs: 3000, durationMs: 3000 },
);
const inBeatMatch = resolveWordAnchorMs(
  { on_word: "فعلی" },
  multiBeatGlobal,
  { beatStartMs: 3000, durationMs: 3000 },
);
const nextLeak = resolveWordAnchorMs(
  { on_word: "بعدی" },
  multiBeatGlobal,
  { beatStartMs: 3000, durationMs: 3000 },
);
const beat0NextLeak = resolveWordAnchorMs(
  { on_word: "فعلی" },
  multiBeatGlobal,
  { beatStartMs: 0, durationMs: 3000 },
);
const explicitGlobalMs = resolveWordAnchorMs(
  { on_word: "هدف" },
  beatLocalWords,
  { beatStartMs: 2000, durationMs: 4000, clockMode: "global" },
);

console.log(JSON.stringify({
  atZero: { val: atZero.value, prev: atZero.prevValue, prog: atZero.transitionProgress },
  at20: { val: at20.value, prev: at20.prevValue, prog: at20.transitionProgress },
  slam0Upper: evalSlam0.upperPose,
  slam0RArm: Number(evalSlam0.pose.rArm[0].toFixed(3)),
  slam20RArm: Number(evalSlam20.pose.rArm[0].toFixed(3)),
  expectedSlamRArm: UPPER_POSES.stamp_slam.rArm[0],
  atMidDup: { val: atMidDup.value, prev: atMidDup.prevValue },
  localTargetMs,
  explicitLocalSingleMs,
  explicitClockLocalMs,
  priorLeak,
  inBeatMatch,
  nextLeak,
  beat0NextLeak,
  explicitGlobalMs,
}));
"""
    res = _run_node_esm_json(script)
    assert res["atZero"] == {"val": "stamp_slam", "prev": "stamp_slam", "prog": 1}
    assert res["at20"] == {"val": "stamp_slam", "prev": "stamp_slam", "prog": 1}
    assert res["slam0Upper"] == "stamp_slam"
    assert abs(res["slam0RArm"] - res["expectedSlamRArm"]) < 1e-3
    assert abs(res["slam20RArm"] - res["expectedSlamRArm"]) < 1e-3
    assert res["atMidDup"] == {"val": "arms_crossed", "prev": "explain_open"}

    assert res["localTargetMs"] == 2500
    assert res["explicitLocalSingleMs"] == 2500
    assert res["explicitClockLocalMs"] == 2500
    assert res["priorLeak"] is None
    assert res["inBeatMatch"] == 500
    assert res["nextLeak"] is None
    assert res["beat0NextLeak"] is None
    assert res["explicitGlobalMs"] == 500


def test_acting_macros_overlap_clipping_cloned_cache_author_cap_and_2d_gaze() -> None:
    """Verify overlap clipping, cloned LRU cache, >64 author preservation, & 2D gaze."""
    script = r"""
import { compileActorMacros } from "./renderer/engine/acting_macros.mjs";
import { evaluateActorKeyframes } from "./renderer/engine/char_keyframes.mjs";

// 1. Overlapping macro tail clipping: Macro A (desk_slam_reveal @ 1000, settle @ 1480)
//    overlapped by Macro B (double_take @ 1200) clips Macro A tail on upper_pose/face.
const overlapActor = {
  id: "overlap_test",
  character_fps: 30,
  acting_macros: [
    { macro: "desk_slam_reveal", t_ms: 1000 },
    { macro: "double_take", t_ms: 1200 },
  ],
};
const overlapCompiled = compileActorMacros(overlapActor, { durationMs: 3000 });
const evalAt1480 = evaluateActorKeyframes(overlapActor, {
  localTimeMs: 1480,
  bundleClockMs: 1480,
  durationMs: 3000,
  fps: 30,
  compiledMacros: overlapCompiled,
});
const evalWithoutPassThrough = evaluateActorKeyframes(overlapActor, {
  localTimeMs: 1480,
  bundleClockMs: 1480,
  durationMs: 3000,
  fps: 30,
});

// 2. Cloned-object structural LRU cache hit (survives structuredClone / safePlainObject!)
const clonedActor1 = structuredClone(overlapActor);
const clonedActor2 = structuredClone(overlapActor);
const cacheA = compileActorMacros(clonedActor1, { durationMs: 3000 });
const cacheB = compileActorMacros(clonedActor2, { durationMs: 3000 });

// 3. >64 merged keyframe cap preserves ALL author overrides!
const heavyMacrosActor = {
  id: "heavy_cap",
  character_fps: 30,
  acting_macros: Array.from({ length: 12 }, (_, i) => ({
    macro: "desk_slam_reveal",
    t_ms: 200 + i * 700,
  })),
  face_keyframes: Array.from({ length: 30 }, (_, i) => ({
    t_ms: 100 + i * 300,
    emotion: i === 29 ? "star_eyes" : "money_eyes",
    hold: true,
  })),
};
const evalLastAuthor = evaluateActorKeyframes(heavyMacrosActor, {
  localTimeMs: 100 + 29 * 300,
  bundleClockMs: 100 + 29 * 300,
  durationMs: 10000,
  fps: 30,
});

// 4. Macro-only gaze gated to gazeWindows (null before, active inside, null after)
const gazeWindowActor = {
  id: "gaze_win",
  character_fps: 30,
  acting_macros: [
    { macro: "double_take", t_ms: 500 },    // [500, 1020]
    { macro: "nervous_glance", t_ms: 2000 }, // [2000, 2560]
  ],
};
const gwCompiled = compileActorMacros(gazeWindowActor, { durationMs: 4000 });
const mkT = (t) => ({ localTimeMs: t, bundleClockMs: t, durationMs: 4000, fps: 30 });
const gwBefore = evaluateActorKeyframes(gazeWindowActor, mkT(300));
const gwDuring1 = evaluateActorKeyframes(gazeWindowActor, mkT(640));
const gwBetween = evaluateActorKeyframes(gazeWindowActor, mkT(1500));
const gwDuring2 = evaluateActorKeyframes(gazeWindowActor, mkT(2220));
const gwAfter = evaluateActorKeyframes(gazeWindowActor, mkT(2900));

// 5. 2D { x, y } gaze + shorthands + explicit-empty clearing on prop/vfx/aura/overlay
const gaze2dAndClearActor = {
  id: "gaze_2d",
  character_fps: 30,
  prop: "ledger",
  aura: "eureka_gold",
  vfx: "sweat",
  photo_overlay: "card_a",
  gaze_keyframes: [
    { t_ms: 0, value: "up_right", hold: true },
    { t_ms: 500, value: { x: -0.5, y: 0.35 }, hold: true },
    { t_ms: 1000, x: 0.99, y: -0.99, hold: true }, // clamped to [0.62, -0.45]
  ],
  prop_keyframes: [
    { t_ms: 0, prop: "ledger", hold: true },
    { t_ms: 600, prop: "", hold: true },
  ],
  aura_keyframes: [
    { t_ms: 0, aura: "eureka_gold", hold: true },
    { t_ms: 600, aura: "", hold: true },
  ],
  vfx_keyframes: [
    { t_ms: 0, vfx: "sweat", hold: true },
    { t_ms: 600, vfx: "", hold: true },
  ],
  photo_overlay_keyframes: [
    { t_ms: 0, photo_overlay: "card_a", hold: true },
    { t_ms: 600, photo_overlay: "", hold: true },
  ],
};
const g0 = evaluateActorKeyframes(gaze2dAndClearActor, mkT(100));
const g500 = evaluateActorKeyframes(gaze2dAndClearActor, mkT(600));
const g1000 = evaluateActorKeyframes(gaze2dAndClearActor, mkT(1100));

const pickGaze = (e) => ({ x: e.gazeOverride, y: e.gazeOverrideY, t: e.gazeTarget });
const pickAll = (e) => ({
  x: e.gazeOverride,
  y: e.gazeOverrideY,
  target: e.gazeTarget,
  prop: e.prop,
  aura: e.aura,
  vfx: e.vfx,
  po: e.photoOverlay,
});

console.log(JSON.stringify({
  overlapUpper1480: evalAt1480.upperPose,
  overlapEmotion1480: evalAt1480.emotion,
  overlapPassThroughExact: JSON.stringify(evalAt1480) === JSON.stringify(evalWithoutPassThrough),
  overlapClonedCacheHit: cacheA === cacheB,
  heavyAuthorSurvivedEmotion: evalLastAuthor.emotion,
  gazeWindows: gwCompiled.gazeWindows,
  gwBefore: pickGaze(gwBefore),
  gwDuring1: pickGaze(gwDuring1),
  gwBetween: pickGaze(gwBetween),
  gwDuring2: pickGaze(gwDuring2),
  gwAfter: pickGaze(gwAfter),
  g0: pickAll(g0),
  g500: pickAll(g500),
  g1000: { x: g1000.gazeOverride, y: g1000.gazeOverrideY, target: g1000.gazeTarget },
}));
"""
    res = _run_node_esm_json(script)
    assert res["overlapUpper1480"] == "hands_on_head"
    assert res["overlapEmotion1480"] == "panicked_wide"
    assert res["overlapPassThroughExact"] is True
    assert res["overlapClonedCacheHit"] is True
    assert res["heavyAuthorSurvivedEmotion"] == "star_eyes"

    assert res["gazeWindows"] == [
        {"startMs": 500, "endMs": 1020},
        {"startMs": 2000, "endMs": 2560},
    ]
    assert res["gwBefore"] == {"x": None, "y": None, "t": None}
    assert res["gwDuring1"]["x"] is not None and abs(res["gwDuring1"]["x"] - (-0.45)) < 1e-3
    assert res["gwBetween"] == {"x": None, "y": None, "t": None}
    assert res["gwDuring2"]["x"] is not None and abs(res["gwDuring2"]["x"] - (-0.58)) < 1e-3
    assert res["gwAfter"] == {"x": None, "y": None, "t": None}

    assert res["g0"]["x"] > 0.3 and res["g0"]["y"] < -0.15
    assert res["g0"]["target"] == {"x": res["g0"]["x"], "y": res["g0"]["y"]}
    assert res["g0"]["prop"] == "ledger"
    assert res["g0"]["aura"] == "eureka_gold"
    assert res["g0"]["vfx"] == "sweat"
    assert res["g0"]["po"] == "card_a"

    assert res["g500"]["x"] == -0.5 and res["g500"]["y"] == 0.35
    assert res["g500"]["prop"] == ""
    assert res["g500"]["aura"] == "none"
    assert res["g500"]["vfx"] == ""
    assert res["g500"]["po"] is None

    assert res["g1000"]["x"] == 0.62 and res["g1000"]["y"] == -0.45


def test_attention_director_posner_cue_safe_corridor_word_anchors_overlay_and_seek_parity() -> None:
    """Verify Posner +180ms cue, Safe Corridor, on_word, overlay & Seek Parity."""
    script = r"""
import crypto from "node:crypto";
import {
  MOBILE_SAFE_CORRIDOR,
  ATTENTION_ANCHOR_PRESETS,
  POSNER_CUE_LEAD_MS,
  evaluateAttentionDirector,
  renderAttentionOverlay,
} from "./renderer/engine/attention_director.mjs";

function makeOverlayCtx() {
  const ops = [];
  const stops = [];
  const grad = {
    addColorStop(offset, color) {
      stops.push([Number(offset.toFixed(3)), color]);
    },
  };
  let touchedShadowBlur = false;
  const ctx = {
    globalAlpha: 1,
    fillStyle: null,
    get shadowBlur() { return 0; },
    set shadowBlur(_v) { touchedShadowBlur = true; },
    save() { ops.push(["save"]); },
    restore() { ops.push(["restore"]); },
    createRadialGradient(x0, y0, r0, x1, y1, r1) {
      ops.push([
        "createRadialGradient",
        Number(x0.toFixed(1)),
        Number(y0.toFixed(1)),
        Number(r0.toFixed(1)),
        Number(x1.toFixed(1)),
        Number(y1.toFixed(1)),
        Number(r1.toFixed(1)),
      ]);
      return grad;
    },
    fillRect(x, y, w, h) {
      ops.push(["fillRect", x, y, w, h]);
    },
  };
  return { ctx, ops, stops, getTouchedShadowBlur: () => touchedShadowBlur };
}

// 1. Disabled by default (zero drift for existing scenes)
const disabledState = evaluateAttentionDirector({}, { localTimeMs: 500, durationMs: 3000 });
const disabledCtx = makeOverlayCtx();
const disabledRender = renderAttentionOverlay(disabledCtx.ctx, disabledState, {
  width: 1080,
  height: 1920,
  isDarkBg: true,
});

// 2. Safe corridor clamping vs allow_edge override
const clampedState = evaluateAttentionDirector(
  { attention_keyframes: [{ t_ms: 0, x: 0.99, y: 0.96, hold: true }] },
  { localTimeMs: 200, durationMs: 3000 },
);
const allowEdgeState = evaluateAttentionDirector(
  { attention_keyframes: [{ t_ms: 0, x: 0.92, y: 0.88, allow_edge: true, hold: true }] },
  { localTimeMs: 200, durationMs: 3000 },
);

// 3. Posner +180ms lead gaze-cueing + Persian on_word anchor
const words = [
  { word: "نگاه", start_ms: 3500, end_ms: 3900 },
  { word: "نمودار", start_ms: 4500, end_ms: 4950 },
];
const posnerBeat = {
  attention_keyframes: [
    { t_ms: 0, anchor: "speaker_eyes", hold: true },
    { on_word: "نمودار", x: 0.80, y: 0.58, hold: true }, // local t = 1500ms
  ],
};
const baseCtx = {
  durationMs: 4000,
  wordTimeline: words,
  beatStartMs: 3000,
  actorX: 0.50,
  actorHeadY: 0.40,
};
// 150ms BEFORE the 1500ms shift (within POSNER_CUE_LEAD_MS = 180ms):
// Spotlight stays at speaker_eyes (0.50, 0.40) while cueGaze points right-down!
const beforeLead = evaluateAttentionDirector(posnerBeat, { ...baseCtx, localTimeMs: 1100 });
const duringPosnerLead = evaluateAttentionDirector(posnerBeat, { ...baseCtx, localTimeMs: 1350 });
const afterShift = evaluateAttentionDirector(posnerBeat, { ...baseCtx, localTimeMs: 1520 });

// 4. Auto saccadic strategies (deterministic 1.4s-2.2s rhythm)
const autoEarly = evaluateAttentionDirector(
  { attention_strategy: "auto" },
  { localTimeMs: 200, durationMs: 5400, seed: 42, actorX: 0.5, actorHeadY: 0.4 },
);
const autoMid = evaluateAttentionDirector(
  { attention_strategy: "auto" },
  { localTimeMs: 2100, durationMs: 5400, seed: 42, actorX: 0.5, actorHeadY: 0.4 },
);
const auto3d = evaluateAttentionDirector(
  { attention_strategy: "eye_track_3d" },
  { localTimeMs: 2200, durationMs: 5400, seed: 99, actorX: 0.45, actorHeadY: 0.42 },
);

// 5. Render overlay + 100% Seek Parity
const r1 = makeOverlayCtx();
const dimsDark = { width: 1080, height: 1920, isDarkBg: true };
const res1 = renderAttentionOverlay(r1.ctx, duringPosnerLead, dimsDark);
const hashCtx = (rec) =>
  crypto
    .createHash("sha256")
    .update(JSON.stringify({ ops: rec.ops, stops: rec.stops }))
    .digest("hex");
const h1 = hashCtx(r1);

// Seek elsewhere and come back
renderAttentionOverlay(makeOverlayCtx().ctx, afterShift, { ...dimsDark, isDarkBg: false });
const seekBack = evaluateAttentionDirector(posnerBeat, { ...baseCtx, localTimeMs: 1350 });
const r2 = makeOverlayCtx();
const res2 = renderAttentionOverlay(r2.ctx, seekBack, dimsDark);
const h2 = hashCtx(r2);

console.log(JSON.stringify({
  corridor: MOBILE_SAFE_CORRIDOR,
  presetKeys: Object.keys(ATTENTION_ANCHOR_PRESETS),
  posnerLeadMs: POSNER_CUE_LEAD_MS,
  disabled: {
    active: disabledState.active,
    cueGaze: disabledState.cueGaze,
    rendered: disabledRender.rendered,
    opCount: disabledCtx.ops.length,
  },
  clamped: { x: clampedState.x, y: clampedState.y, inSafeCorridor: clampedState.inSafeCorridor },
  allowEdge: {
    x: allowEdgeState.x,
    y: allowEdgeState.y,
    inSafeCorridor: allowEdgeState.inSafeCorridor,
  },
  beforeLead: { x: beforeLead.x, y: beforeLead.y, cueGaze: beforeLead.cueGaze },
  duringPosnerLead: {
    x: duringPosnerLead.x,
    y: duringPosnerLead.y,
    futureX: duringPosnerLead.futureX,
    cueGaze: duringPosnerLead.cueGaze,
    cueLeadMs: duringPosnerLead.cueLeadMs,
  },
  afterShift: {
    x: afterShift.x,
    y: afterShift.y,
    cam: afterShift.cameraAimOffset,
    spotlight: afterShift.spotlight,
  },
  autoEarly: {
    anchor: autoEarly.activeAnchorId,
    interval: autoEarly.saccadeIntervalMs,
    zone: autoEarly.zone,
    inSafe: autoEarly.inSafeCorridor,
    cam: autoEarly.cameraAimOffset,
  },
  autoMid: {
    anchor: autoMid.activeAnchorId,
    interval: autoMid.saccadeIntervalMs,
    inSafe: autoMid.inSafeCorridor,
  },
  auto3d: {
    anchor: auto3d.activeAnchorId,
    interval: auto3d.saccadeIntervalMs,
    inSafe: auto3d.inSafeCorridor,
  },
  overlay: {
    rendered: res1.rendered,
    fillRectCount: r1.ops.filter((o) => o[0] === "fillRect").length,
    touchedShadowBlur: r1.getTouchedShadowBlur(),
    seekParityHashEqual: h1 === h2,
    seekParityStateEqual: JSON.stringify(duringPosnerLead) === JSON.stringify(seekBack),
    seekParityRenderEqual: JSON.stringify(res1) === JSON.stringify(res2),
  },
}));
"""
    res = _run_node_esm_json(script)
    assert res["corridor"] == {"minX": 0.14, "maxX": 0.84, "minY": 0.2, "maxY": 0.72}
    assert set(res["presetKeys"]) == {
        "golden_center",
        "thirds_tl",
        "thirds_tr",
        "thirds_bl",
        "thirds_br",
        "speaker_eyes",
        "prop_focus",
        "text_hook",
        "horizon_vp",
    }
    assert res["posnerLeadMs"] == 180

    assert res["disabled"] == {"active": False, "cueGaze": None, "rendered": False, "opCount": 0}
    assert res["clamped"] == {"x": 0.84, "y": 0.72, "inSafeCorridor": True}
    assert res["allowEdge"] == {"x": 0.92, "y": 0.88, "inSafeCorridor": False}

    assert res["beforeLead"]["x"] == 0.5 and abs(res["beforeLead"]["cueGaze"]["x"]) < 1e-4
    # During Posner lead: spotlight stays at 0.50 while eyes already cue toward (0.80, 0.58)
    assert res["duringPosnerLead"]["x"] == 0.5
    assert res["duringPosnerLead"]["futureX"] == 0.8
    assert res["duringPosnerLead"]["cueLeadMs"] == 180
    assert 0.25 <= res["duringPosnerLead"]["cueGaze"]["x"] <= 0.58
    assert 0.10 <= res["duringPosnerLead"]["cueGaze"]["y"] <= 0.36
    assert res["afterShift"]["x"] == 0.8 and res["afterShift"]["y"] == 0.58
    assert abs(res["afterShift"]["cam"]["x"]) <= 0.035
    assert abs(res["afterShift"]["cam"]["y"]) <= 0.035
    assert res["afterShift"]["spotlight"]["active"] is True

    assert 1400 <= res["autoEarly"]["interval"] <= 2200
    assert res["autoEarly"]["inSafe"] is True
    assert res["autoMid"]["inSafe"] is True
    assert res["autoMid"]["anchor"] != res["autoEarly"]["anchor"]
    assert 1400 <= res["auto3d"]["interval"] <= 2200
    assert res["auto3d"]["inSafe"] is True

    assert res["overlay"] == {
        "rendered": True,
        "fillRectCount": 1,
        "touchedShadowBlur": False,
        "seekParityHashEqual": True,
        "seekParityStateEqual": True,
        "seekParityRenderEqual": True,
    }
