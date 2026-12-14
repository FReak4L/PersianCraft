"""Zero-dependency 2D puppet lip-sync viseme timeline builder & acoustic fallback.

Combines:
- Rhubarb Lip Sync (``DanielSWolf/rhubarb-lip-sync``) Preston Blair 9-viseme set
  (``A, B, C, D, E, F, G, H, X``) and ``timingOptimization.cpp`` sub-70 ms flicker absorption
  plus post-merge identical-shape coalescing.
- ``uLipSync``-inspired 4-band Goertzel formant + RMS fallback for raw PCM16/float audio
  when no word timeline is supplied.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Mapping, Sequence
from typing import Any

VISEME_SHAPES: tuple[str, ...] = ("A", "B", "C", "D", "E", "F", "G", "H", "X")

__all__ = [
    "VISEME_SHAPES",
    "build_viseme_timeline_from_words",
    "extract_visemes_from_pcm16",
    "optimize_viseme_cues",
]

# Bilingual Persian + Latin grapheme/phoneme -> Rhubarb Preston Blair mouth shapes.
_CHAR_TO_VISEME: dict[str, str] = {
    # Bilabial closed lips (A)
    "ب": "A",
    "پ": "A",
    "م": "A",
    "b": "A",
    "p": "A",
    "m": "A",
    # Upper teeth on lower lip (G)
    "ف": "G",
    "f": "G",
    "v": "G",
    # Lateral tongue-to-teeth (H)
    "ل": "H",
    "l": "H",
    # Wide open vowels (D)
    "آ": "D",
    "ا": "D",
    "أ": "D",
    "إ": "D",
    "a": "D",
    "\u064e": "D",  # fatha
    # Mid open vowels (C)
    "ی": "C",
    "ي": "C",
    "ه": "C",
    "ۀ": "C",
    "e": "C",
    "i": "C",
    "y": "C",
    "\u0650": "C",  # kasra
    # Rounded mid vowel (E)
    "o": "E",
    "\u064f": "E",  # damma
    # Puckered rounded vowel (F)
    "و": "F",
    "u": "F",
    "w": "F",
    # Clenched consonants (B)
    "ت": "B",
    "ث": "B",
    "ج": "B",
    "چ": "B",
    "ح": "B",
    "خ": "B",
    "د": "B",
    "ذ": "B",
    "ر": "B",
    "ز": "B",
    "ژ": "B",
    "س": "B",
    "ش": "B",
    "ص": "B",
    "ض": "B",
    "ط": "B",
    "ظ": "B",
    "ع": "B",
    "غ": "B",
    "ق": "B",
    "ک": "B",
    "ك": "B",
    "گ": "B",
    "ن": "B",
    "k": "B",
    "g": "B",
    "t": "B",
    "d": "B",
    "s": "B",
    "z": "B",
    "n": "B",
    "r": "B",
    "c": "B",
    "j": "B",
    "q": "B",
    "x": "B",
    "h": "B",
}


def optimize_viseme_cues(
    raw_cues: Sequence[Mapping[str, Any] | tuple[int, int, str]],
    *,
    min_shape_ms: int = 70,
    coalesce_gap_ms: int = 20,
) -> list[dict[str, Any]]:
    """Apply Rhubarb ``timingOptimization.cpp`` flicker absorption + duplicate coalescing.

    1. Absorbs interior cues shorter than ``min_shape_ms`` into their predecessor.
    2. Absorbs a leading cue shorter than ``min_shape_ms`` into its successor.
    3. Coalesces adjacent cues with identical viseme shapes separated by ``<= coalesce_gap_ms``.
    """
    if isinstance(min_shape_ms, bool) or min_shape_ms < 0:
        raise ValueError("min_shape_ms must be non-negative")
    if isinstance(coalesce_gap_ms, bool) or coalesce_gap_ms < 0:
        raise ValueError("coalesce_gap_ms must be non-negative")

    normalized: list[tuple[int, int, str]] = []
    for cue in raw_cues:
        if isinstance(cue, Mapping):
            s = max(0, int(cue.get("start_ms", 0)))
            e = max(s, int(cue.get("end_ms", s)))
            sh = str(cue.get("viseme") or cue.get("value") or "X").strip().upper()
        else:
            s = max(0, int(cue[0]))
            e = max(s, int(cue[1]))
            sh = str(cue[2]).strip().upper()
        if sh not in VISEME_SHAPES:
            sh = "X"
        if e > s:
            normalized.append((s, e, sh))

    if not normalized:
        return []

    # 1. Pre-coalesce contiguous identical shapes (crucial for frame-by-frame acoustic streams).
    pre_merged: list[tuple[int, int, str]] = []
    for s, e, sh in normalized:
        if pre_merged and pre_merged[-1][2] == sh and (s - pre_merged[-1][1]) <= coalesce_gap_ms:
            pre_merged[-1] = (pre_merged[-1][0], max(pre_merged[-1][1], e), sh)
        else:
            pre_merged.append((s, e, sh))

    # 2. Partition into contiguous idle ('X') vs speech (!= 'X') runs so short speech cues are
    #    consolidated ONLY within their own speech run and NEVER swallowed into idle silence.
    runs: list[tuple[bool, list[tuple[int, int, str]]]] = []
    for item in pre_merged:
        is_idle = item[2] == "X"
        if runs and runs[-1][0] == is_idle:
            runs[-1][1].append(item)
        else:
            runs.append((is_idle, [item]))

    optimized: list[tuple[int, int, str]] = []
    for is_idle, run_cues in runs:
        if is_idle or len(run_cues) <= 1:
            optimized.extend(run_cues)
            continue

        # Absorb interior micro-cues within this speech run into predecessor.
        run_out: list[tuple[int, int, str]] = []
        for s, e, sh in run_cues:
            if (e - s) < min_shape_ms and run_out:
                ps, _pe, psh = run_out[-1]
                run_out[-1] = (ps, e, psh)
            else:
                run_out.append((s, e, sh))

        # Absorb leading micro-cue within this speech run into successor (never into idle).
        if len(run_out) >= 2 and (run_out[0][1] - run_out[0][0]) < min_shape_ms:
            run_out[1] = (run_out[0][0], run_out[1][1], run_out[1][2])
            run_out.pop(0)

        optimized.extend(run_out)

    # 3. Post-absorption coalesce for any adjacent identical shapes created in step 2.
    coalesced: list[tuple[int, int, str]] = []
    for s, e, sh in optimized:
        if coalesced and coalesced[-1][2] == sh and (s - coalesced[-1][1]) <= coalesce_gap_ms:
            coalesced[-1] = (coalesced[-1][0], max(coalesced[-1][1], e), sh)
        else:
            coalesced.append((s, e, sh))

    return [{"start_ms": s, "end_ms": e, "viseme": sh} for s, e, sh in coalesced]


def _word_to_viseme_sequence(word: str) -> list[str]:
    """Map a Persian or Latin word into a compact sequence of Rhubarb mouth shapes."""
    shapes: list[str] = []
    for ch in str(word or ""):
        mapped = _CHAR_TO_VISEME.get(ch) or _CHAR_TO_VISEME.get(ch.lower())
        if mapped is not None and (not shapes or shapes[-1] != mapped):
            shapes.append(mapped)
    return shapes or ["C"]


def _extract_word_entries(
    words_or_timeline: Any,
) -> tuple[list[dict[str, Any]], int]:
    """Normalize WordTimelineV1, dict timeline, or word-entry sequence into word dicts."""
    total_ms = 0
    if isinstance(words_or_timeline, Mapping):
        total_ms = max(0, int(words_or_timeline.get("total_duration_ms") or 0))
        raw_words = words_or_timeline.get("words") or []
    elif hasattr(words_or_timeline, "words"):
        total_ms = max(0, int(getattr(words_or_timeline, "total_duration_ms", 0) or 0))
        raw_words = getattr(words_or_timeline, "words", [])
    else:
        raw_words = words_or_timeline

    entries: list[dict[str, Any]] = []
    for item in raw_words:
        if isinstance(item, Mapping):
            w = str(item.get("word") or item.get("text") or "").strip()
            s = max(0, int(item.get("start_ms", 0)))
            e = max(s, int(item.get("end_ms", s)))
        else:
            w = str(getattr(item, "word", "") or "").strip()
            s = max(0, int(getattr(item, "start_ms", 0)))
            e = max(s, int(getattr(item, "end_ms", s)))
        if w and e > s:
            entries.append({"word": w, "start_ms": s, "end_ms": e})
            total_ms = max(total_ms, e)
    entries.sort(key=lambda x: (x["start_ms"], x["end_ms"]))
    return entries, total_ms


def build_viseme_timeline_from_words(
    words_or_timeline: Any,
    *,
    total_duration_ms: int | None = None,
    min_shape_ms: int = 70,
    idle_gap_ms: int = 120,
) -> list[dict[str, Any]]:
    """Build an optimized 2D puppet viseme timeline from word spans (Rhubarb algorithm)."""
    entries, inferred_total = _extract_word_entries(words_or_timeline)
    eff_total = (
        max(inferred_total, int(total_duration_ms))
        if total_duration_ms is not None
        else inferred_total
    )
    if not entries:
        return [{"start_ms": 0, "end_ms": eff_total, "viseme": "X"}] if eff_total > 0 else []

    raw_cues: list[tuple[int, int, str]] = []
    cursor = 0
    for item in entries:
        w_start = max(cursor, int(item["start_ms"]))
        w_end = max(w_start, int(item["end_ms"]))
        if w_start - cursor >= idle_gap_ms:
            raw_cues.append((cursor, w_start, "X"))
        shapes = _word_to_viseme_sequence(str(item["word"]))
        span = w_end - w_start
        if span <= 0:
            continue
        n_sh = len(shapes)
        for idx, sh in enumerate(shapes):
            c_start = w_start + round(span * idx / n_sh)
            c_end = w_end if idx == n_sh - 1 else w_start + round(span * (idx + 1) / n_sh)
            if c_end > c_start:
                raw_cues.append((c_start, c_end, sh))
        cursor = w_end

    if eff_total - cursor >= idle_gap_ms:
        raw_cues.append((cursor, eff_total, "X"))

    return optimize_viseme_cues(raw_cues, min_shape_ms=min_shape_ms)


def extract_visemes_from_pcm16(
    samples: Sequence[float] | bytes | bytearray,
    *,
    sample_rate: int = 16000,
    frame_ms: int = 20,
    silence_rms: float = 0.012,
    min_shape_ms: int = 70,
) -> list[dict[str, Any]]:
    """Acoustic 4-band formant + RMS viseme fallback (uLipSync-style, zero external deps)."""
    if isinstance(sample_rate, bool) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    if isinstance(frame_ms, bool) or frame_ms <= 0:
        raise ValueError("frame_ms must be a positive integer")
    if not math.isfinite(silence_rms) or silence_rms < 0.0:
        raise ValueError("silence_rms must be a finite non-negative float")

    if isinstance(samples, (bytes, bytearray)):
        if len(samples) % 2 != 0:
            raise ValueError("PCM16 buffer must have even byte length")
        n = len(samples) // 2
        ints = struct.unpack(f"<{n}h", samples)
        floats = [v / 32768.0 for v in ints]
    else:
        floats = [float(x) for x in samples]

    total_samples = len(floats)
    if total_samples == 0:
        return []

    hop = max(1, round(sample_rate * frame_ms / 1000.0))
    n_frames = total_samples // hop
    if n_frames == 0:
        return []

    # 4 vocal formant probes: F1-low (300Hz), F1-open (750Hz), F2 (1600Hz), fricative (3200Hz)
    nyquist = sample_rate * 0.5
    probe_freqs = (300.0, 750.0, 1600.0, 3200.0)
    coeffs = [
        2.0 * math.cos(2.0 * math.pi * min(f, nyquist * 0.92) / float(sample_rate))
        for f in probe_freqs
    ]

    raw_cues: list[tuple[int, int, str]] = []
    for f_idx in range(n_frames):
        seg = floats[f_idx * hop : (f_idx + 1) * hop]
        rms = math.sqrt(sum(x * x for x in seg) / len(seg))
        s_ms = round(f_idx * hop * 1000.0 / float(sample_rate))
        e_ms = round((f_idx + 1) * hop * 1000.0 / float(sample_rate))
        if e_ms <= s_ms:
            continue
        if rms < silence_rms:
            raw_cues.append((s_ms, e_ms, "X"))
            continue

        energies: list[float] = []
        for coeff in coeffs:
            s1 = 0.0
            s2 = 0.0
            for x in seg:
                s0 = x + coeff * s1 - s2
                s2 = s1
                s1 = s0
            energies.append(max(1e-12, s1 * s1 + s2 * s2 - coeff * s1 * s2))

        e_low, e_open, e_mid, e_high = energies
        dominant = max(range(4), key=lambda k: energies[k])
        if dominant == 3:
            shape = "B" if e_high > 2.0 * e_mid else "G"
        elif dominant == 1:
            shape = "D" if rms >= silence_rms * 3.5 else "C"
        elif dominant == 2:
            shape = "C"
        else:
            shape = "F" if e_low > 2.5 * e_open else "E"
        raw_cues.append((s_ms, e_ms, shape))

    return optimize_viseme_cues(raw_cues, min_shape_ms=min_shape_ms)
