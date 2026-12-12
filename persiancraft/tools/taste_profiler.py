"""Deterministic reference-video Style Pack extractor (CIELAB palette, rhythm, motion mask)."""

from __future__ import annotations

import math
import re
from statistics import median
from typing import Any

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# CIE 1976 D65 2-degree standard illuminant reference white and constants.
_D65_XN = 0.95047
_D65_YN = 1.00000
_D65_ZN = 1.08883
_CIE_EPSILON = 216.0 / 24389.0
_CIE_KAPPA = 24389.0 / 27.0


def _validate_channel(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 255:
        raise ValueError(f"sRGB channel '{name}' must be an integer in 0..255, got {value!r}")
    return value


_SRGB_LUT: tuple[float, ...] = tuple(
    (c / 255.0) / 12.92
    if (c / 255.0) <= 0.04045
    else float((((c / 255.0) + 0.055) / 1.055) ** 2.4)
    for c in range(256)
)


def _srgb_channel_to_linear(channel: int) -> float:
    return _SRGB_LUT[channel]


def _cie_lab_f(t: float) -> float:
    if t > _CIE_EPSILON:
        return float(t ** (1.0 / 3.0))
    return (_CIE_KAPPA * t + 16.0) / 116.0


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"


def _percentile(sorted_values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile on a non-empty pre-sorted list."""
    n = len(sorted_values)
    if n == 1:
        return sorted_values[0]
    rank = (pct / 100.0) * (n - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_values[lo]
    frac = rank - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def srgb_to_cielab(r: int, g: int, b: int) -> tuple[float, float, float]:
    """Convert 8-bit sRGB (0..255) to CIE L*a*b* via IEC 61966-2-1 sRGB -> XYZ D65."""
    rc = _validate_channel(r, "r")
    gc = _validate_channel(g, "g")
    bc = _validate_channel(b, "b")

    rl = _srgb_channel_to_linear(rc)
    gl = _srgb_channel_to_linear(gc)
    bl = _srgb_channel_to_linear(bc)

    # IEC 61966-2-1 sRGB to CIE XYZ (D65)
    x = 0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl
    y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl
    z = 0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl

    fx = _cie_lab_f(x / _D65_XN)
    fy = _cie_lab_f(y / _D65_YN)
    fz = _cie_lab_f(z / _D65_ZN)

    l_star = 116.0 * fy - 16.0
    a_star = 500.0 * (fx - fy)
    b_star = 200.0 * (fy - fz)
    return (l_star, a_star, b_star)


def compute_palette_median_mad(
    rgb_samples: list[tuple[int, int, int]],
) -> dict[str, Any]:
    """Compute per-channel CIELAB median & MAD plus deterministic representative hex colors."""
    if not rgb_samples:
        raise ValueError("rgb_samples must contain at least one (r, g, b) tuple")

    validated_rgb: list[tuple[int, int, int]] = []
    lab_points: list[tuple[float, float, float]] = []
    for sample in rgb_samples:
        if len(sample) != 3:
            raise ValueError(f"Expected 3-tuple (r, g, b), got {sample!r}")
        r, g, b = sample
        lab = srgb_to_cielab(r, g, b)
        validated_rgb.append((r, g, b))
        lab_points.append(lab)

    l_vals = [p[0] for p in lab_points]
    a_vals = [p[1] for p in lab_points]
    b_vals = [p[2] for p in lab_points]

    med_l = float(median(l_vals))
    med_a = float(median(a_vals))
    med_b = float(median(b_vals))

    mad_l = float(median([abs(v - med_l) for v in l_vals]))
    mad_a = float(median([abs(v - med_a) for v in a_vals]))
    mad_b = float(median([abs(v - med_b) for v in b_vals]))

    indexed = list(zip(validated_rgb, lab_points, strict=True))
    darkest_rgb = min(indexed, key=lambda item: (item[1][0], item[0]))[0]
    lightest_rgb = max(indexed, key=lambda item: (item[1][0], item[0]))[0]
    median_rgb = min(
        indexed,
        key=lambda item: (
            (item[1][0] - med_l) ** 2
            + (item[1][1] - med_a) ** 2
            + (item[1][2] - med_b) ** 2,
            item[0],
        ),
    )[0]
    accent_rgb = max(
        indexed,
        key=lambda item: (math.hypot(item[1][1], item[1][2]), item[0]),
    )[0]

    role_hex = {
        "background": _rgb_to_hex(darkest_rgb),
        "primary": _rgb_to_hex(median_rgb),
        "accent": _rgb_to_hex(accent_rgb),
        "text_primary": _rgb_to_hex(lightest_rgb),
    }

    representative_hex: list[str] = []
    for color in role_hex.values():
        if color not in representative_hex:
            representative_hex.append(color)

    return {
        "sample_count": len(validated_rgb),
        "cielab_median": {
            "L": round(med_l, 4),
            "a": round(med_a, 4),
            "b": round(med_b, 4),
        },
        "cielab_mad": {
            "L": round(mad_l, 4),
            "a": round(mad_a, 4),
            "b": round(mad_b, 4),
        },
        "representative_hex": representative_hex,
        "roles": role_hex,
    }


def analyze_cut_rhythm(
    cut_timestamps_ms: list[int],
    total_duration_ms: int,
) -> dict[str, Any]:
    """Analyze edit cut cadence and classify pacing as fast_viral or deep_explainer."""
    if (
        isinstance(total_duration_ms, bool)
        or not isinstance(total_duration_ms, int)
        or total_duration_ms <= 0
    ):
        raise ValueError("total_duration_ms must be a positive integer")

    cleaned_cuts: set[int] = set()
    for ts in cut_timestamps_ms:
        if isinstance(ts, bool) or not isinstance(ts, int):
            raise ValueError(f"Cut timestamp must be an integer, got {ts!r}")
        if ts < 0 or ts > total_duration_ms:
            raise ValueError(
                f"Cut timestamp {ts} out of bounds [0, {total_duration_ms}]"
            )
        if 0 < ts < total_duration_ms:
            cleaned_cuts.add(ts)

    sorted_cuts = sorted(cleaned_cuts)
    boundaries = [0, *sorted_cuts, total_duration_ms]
    beats_ms = sorted(
        float(boundaries[i + 1] - boundaries[i]) for i in range(len(boundaries) - 1)
    )

    cut_count = len(sorted_cuts)
    cuts_per_minute = round(cut_count / (total_duration_ms / 60000.0), 3)
    median_beat = round(_percentile(beats_ms, 50.0), 2)
    p10_beat = round(_percentile(beats_ms, 10.0), 2)
    p90_beat = round(_percentile(beats_ms, 90.0), 2)

    recommended_band = (
        "fast_viral" if (median_beat <= 3000.0 or cuts_per_minute >= 20.0) else "deep_explainer"
    )
    return {
        "cut_count": cut_count,
        "beat_count": len(beats_ms),
        "total_duration_ms": total_duration_ms,
        "cuts_per_minute": cuts_per_minute,
        "median_beat_ms": median_beat,
        "p10_beat_ms": p10_beat,
        "p90_beat_ms": p90_beat,
        "recommended_duration_band": recommended_band,
    }


def compute_temporal_variance_mask(
    frame_luma_grids: list[list[list[float]]],
) -> dict[str, Any]:
    """Compute per-cell temporal luma variance and pick the lowest-motion caption band."""
    if len(frame_luma_grids) < 2:
        raise ValueError("At least 2 frames are required to compute temporal variance")

    first = frame_luma_grids[0]
    if not first or not first[0]:
        raise ValueError("Frame luma grids must be non-empty 2D matrices")
    rows = len(first)
    cols = len(first[0])

    frame_count = len(frame_luma_grids)
    mean_grid: list[list[float]] = [[0.0] * cols for _ in range(rows)]
    m2_grid: list[list[float]] = [[0.0] * cols for _ in range(rows)]

    for f_idx, grid in enumerate(frame_luma_grids):
        if len(grid) != rows:
            raise ValueError(f"Frame {f_idx} row count {len(grid)} != expected {rows}")
        inv_n = 1.0 / (f_idx + 1)
        for r_idx, row in enumerate(grid):
            if len(row) != cols:
                raise ValueError(
                    f"Frame {f_idx} row {r_idx} col count {len(row)} != expected {cols}"
                )
            m_row = mean_grid[r_idx]
            m2_row = m2_grid[r_idx]
            for c_idx, val in enumerate(row):
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError(f"Non-numeric luma value at frame {f_idx}: {val!r}")
                fv = float(val)
                if not math.isfinite(fv):
                    raise ValueError(f"Non-finite luma value at frame {f_idx}: {val!r}")
                delta = fv - m_row[c_idx]
                new_mean = m_row[c_idx] + delta * inv_n
                m_row[c_idx] = new_mean
                m2_row[c_idx] += delta * (fv - new_mean)

    inv_frames = 1.0 / frame_count
    raw_variance_grid: list[list[float]] = [
        [max(0.0, m2 * inv_frames) for m2 in m2_row] for m2_row in m2_grid
    ]

    if rows >= 3:
        split1 = rows // 3
        split2 = (2 * rows) // 3
        band_rows = {
            "top": range(0, split1),
            "middle": range(split1, split2),
            "bottom": range(split2, rows),
        }
    elif rows == 2:
        band_rows = {
            "top": range(0, 1),
            "middle": range(0, 2),
            "bottom": range(1, 2),
        }
    else:
        band_rows = {
            "top": range(0, 1),
            "middle": range(0, 1),
            "bottom": range(0, 1),
        }

    raw_band_variance: dict[str, float] = {}
    for band_name, r_range in band_rows.items():
        cells = [raw_variance_grid[r][c] for r in r_range for c in range(cols)]
        raw_band_variance[band_name] = sum(cells) / len(cells)

    tie_priority = ("bottom", "top", "middle")
    recommended_band = min(
        ("top", "middle", "bottom"),
        key=lambda b: (raw_band_variance[b], tie_priority.index(b)),
    )
    variance_grid = [[round(v, 6) for v in row] for row in raw_variance_grid]
    band_variance = {k: round(v, 6) for k, v in raw_band_variance.items()}
    return {
        "frame_count": frame_count,
        "grid_shape": [rows, cols],
        "variance_grid": variance_grid,
        "band_variance": band_variance,
        "recommended_caption_band": recommended_band,
    }


def extract_style_pack(
    pack_id: str,
    name: str,
    *,
    rgb_samples: list[tuple[int, int, int]],
    cut_timestamps_ms: list[int],
    total_duration_ms: int,
    frame_luma_grids: list[list[list[float]]] | None = None,
) -> dict[str, Any]:
    """Deterministically extract a Style Pack JSON dict from reference video features (0 LLMs)."""
    if not isinstance(pack_id, str) or not _SAFE_ID_RE.fullmatch(pack_id):
        raise ValueError("pack_id must match ^[A-Za-z0-9_-]{1,64}$")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("name must be a non-empty string")

    palette = compute_palette_median_mad(rgb_samples)
    rhythm = analyze_cut_rhythm(cut_timestamps_ms, total_duration_ms)
    motion_mask = (
        compute_temporal_variance_mask(frame_luma_grids)
        if frame_luma_grids is not None
        else None
    )
    return {
        "schema_version": "1.0",
        "id": pack_id,
        "name": name.strip(),
        "extractor": "deterministic_taste_profiler_v1",
        "llm_calls": 0,
        "palette": palette,
        "rhythm": rhythm,
        "motion_mask": motion_mask,
    }
