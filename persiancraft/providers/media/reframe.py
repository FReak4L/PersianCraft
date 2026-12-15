"""Opt-in CPU active-speaker 16:9->9:16 reframing & face/caption collision QA.

Zero mandatory dependencies and 0 MiB RAM when unused:
- ``ReelsMaker-Pro`` 5-stage trajectory smoothing (median filter -> deadzone hysteresis ->
  velocity cap -> iterative Ramer-Douglas-Peucker -> single-pass FFmpeg ``clip()`` crop expr).
- ``opencv_zoo`` 230 KB YuNet ONNX CPU face + 5-landmark detector wrapper (lazy ``onnxruntime``
  with ``enable_cpu_mem_arena=False`` and ``intra_op_num_threads <= 2``).
- ``openshorts`` active-speaker selection (mouth-aperture delta + area + center continuity)
  and emphasis ``punch_in`` zoom keyframe planning.
- ``reels-montage`` chin-vs-caption collision audit & recommended RTL ``MarginV`` adjustment.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import importlib
import math
import statistics
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

__all__ = [
    "YUNET_DEFAULT_INPUT_SIZE",
    "YuNetFaceDetector",
    "apply_deadzone_hysteresis",
    "build_piecewise_ffmpeg_x_expr",
    "build_reframe_ffmpeg_args",
    "build_smooth_reframe_ffmpeg_filter",
    "cap_pan_velocity",
    "check_face_caption_collision",
    "compute_punch_in_keyframes",
    "plan_smooth_reframe_keyframes",
    "rdp_simplify_trajectory",
    "select_active_speaker_box",
    "smooth_trajectory_median",
]

YUNET_DEFAULT_INPUT_SIZE: tuple[int, int] = (320, 320)


def _trim_process_memory() -> bool:
    """Release freed heap arenas back to the OS on glibc Linux."""
    try:
        libc = ctypes.CDLL("libc.so.6")
        if hasattr(libc, "malloc_trim"):
            libc.malloc_trim(0)
            return True
    except OSError:
        return False
    return False


def _normalize_trajectory(points: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
    cleaned: list[tuple[float, float]] = []
    for pt in points:
        t_val = float(pt[0])
        x_val = float(pt[1])
        if not (math.isfinite(t_val) and math.isfinite(x_val)):
            raise ValueError(f"Non-finite trajectory point: {pt!r}")
        cleaned.append((t_val, x_val))
    cleaned.sort(key=lambda item: item[0])
    return cleaned


def smooth_trajectory_median(
    points: Sequence[tuple[float, float]],
    *,
    window: int = 5,
) -> list[tuple[float, float]]:
    """Stage 1: centered rolling median filter rejecting single-frame detector glitches."""
    if isinstance(window, bool) or window < 1:
        raise ValueError("window must be a positive integer")
    pts = _normalize_trajectory(points)
    n = len(pts)
    if n <= 2 or window == 1:
        return pts
    half = window // 2
    out: list[tuple[float, float]] = []
    for idx in range(n):
        lo = max(0, idx - half)
        hi = min(n, idx + half + 1)
        med_x = float(statistics.median(pts[j][1] for j in range(lo, hi)))
        out.append((pts[idx][0], med_x))
    return out


def apply_deadzone_hysteresis(
    points: Sequence[tuple[float, float]],
    *,
    deadzone_px: float = 18.0,
) -> list[tuple[float, float]]:
    """Stage 2: hold camera steady while subject stays within ``±deadzone_px``."""
    if not math.isfinite(deadzone_px) or deadzone_px < 0.0:
        raise ValueError("deadzone_px must be a finite non-negative float")
    pts = _normalize_trajectory(points)
    if len(pts) <= 1 or deadzone_px == 0.0:
        return pts
    anchor = pts[0][1]
    out: list[tuple[float, float]] = [(pts[0][0], anchor)]
    for t_val, x_val in pts[1:]:
        diff = x_val - anchor
        if abs(diff) > deadzone_px:
            anchor = x_val - math.copysign(deadzone_px, diff)
        out.append((t_val, anchor))
    return out


def cap_pan_velocity(
    points: Sequence[tuple[float, float]],
    *,
    max_px_per_s: float = 260.0,
) -> list[tuple[float, float]]:
    """Stage 3: limit horizontal pan speed to ``max_px_per_s`` to prevent whip-pans."""
    if not math.isfinite(max_px_per_s) or max_px_per_s <= 0.0:
        raise ValueError("max_px_per_s must be a positive finite float")
    pts = _normalize_trajectory(points)
    if len(pts) <= 1:
        return pts
    out: list[tuple[float, float]] = [pts[0]]
    for t_val, x_val in pts[1:]:
        prev_t, prev_x = out[-1]
        dt = max(0.0, t_val - prev_t)
        max_step = max_px_per_s * dt
        delta = x_val - prev_x
        clamped_x = prev_x + math.copysign(max_step, delta) if abs(delta) > max_step else x_val
        out.append((t_val, clamped_x))
    return out


def rdp_simplify_trajectory(
    points: Sequence[tuple[float, float]],
    *,
    eps: float = 12.0,
) -> list[tuple[float, float]]:
    """Stage 4: iterative (stack-safe) Ramer-Douglas-Peucker simplification (ReelsMaker-Pro)."""
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError("eps must be a finite non-negative float")
    pts = _normalize_trajectory(points)
    n = len(pts)
    if n <= 2:
        return pts
    keep = [False] * n
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]
    while stack:
        lo, hi = stack.pop()
        if hi - lo <= 1:
            continue
        t1, x1 = pts[lo]
        t2, x2 = pts[hi]
        dt = t2 - t1
        best_err = -1.0
        best_idx = -1
        for idx in range(lo + 1, hi):
            ti, xi = pts[idx]
            if dt > 1e-9:
                interp_x = x1 + (x2 - x1) * ((ti - t1) / dt)
                err = abs(xi - interp_x)
            else:
                err = abs(xi - x1)
            if err > best_err:
                best_err = err
                best_idx = idx
        if best_err > eps and best_idx != -1:
            keep[best_idx] = True
            stack.append((lo, best_idx))
            stack.append((best_idx, hi))
    return [pt for pt, k in zip(pts, keep, strict=True) if k]


def plan_smooth_reframe_keyframes(
    raw_center_x_points: Sequence[tuple[float, float]],
    *,
    src_width: int,
    crop_width: int,
    median_window: int = 5,
    deadzone_px: float = 18.0,
    max_px_per_s: float = 260.0,
    rdp_eps: float = 12.0,
) -> list[tuple[float, float]]:
    """Run all 4 ReelsMaker-Pro smoothing stages and convert face centers to clamped crop ``x``."""
    if isinstance(src_width, bool) or src_width <= 0:
        raise ValueError("src_width must be a positive integer")
    if isinstance(crop_width, bool) or crop_width <= 0 or crop_width > src_width:
        raise ValueError("crop_width must be in (0, src_width]")
    pts = _normalize_trajectory(raw_center_x_points)
    if not pts:
        return [(0.0, round(max(0.0, (src_width - crop_width) * 0.5), 1))]
    max_x = float(src_width - crop_width)
    crop_left = [
        (t_val, max(0.0, min(max_x, cx - crop_width * 0.5))) for t_val, cx in pts
    ]
    stage1 = smooth_trajectory_median(crop_left, window=median_window)
    stage2 = apply_deadzone_hysteresis(stage1, deadzone_px=deadzone_px)
    stage3 = cap_pan_velocity(stage2, max_px_per_s=max_px_per_s)
    stage4 = rdp_simplify_trajectory(stage3, eps=rdp_eps)
    return [(round(t_val, 3), round(max(0.0, min(max_x, x_val)), 1)) for t_val, x_val in stage4]


def build_piecewise_ffmpeg_x_expr(keyframes: Sequence[tuple[float, float]]) -> str:
    """Stage 5a: compile simplified ``(t_sec, x_px)`` keyframes into an FFmpeg expression."""
    kfs = _normalize_trajectory(keyframes)
    if not kfs:
        return "0.0"
    if len(kfs) == 1:
        return f"{kfs[0][1]:.1f}"
    expr = f"{kfs[-1][1]:.1f}"
    for idx in range(len(kfs) - 2, -1, -1):
        t0, x0 = kfs[idx]
        t1, x1 = kfs[idx + 1]
        dt = max(1e-3, t1 - t0)
        slope = (x1 - x0) / dt
        seg = f"({x0:.1f}+{slope:.3f}*(t-{t0:.3f}))"
        expr = f"if(lt(t,{t1:.3f}),{seg},{expr})"
    if kfs[0][0] > 0.0:
        expr = f"if(lt(t,{kfs[0][0]:.3f}),{kfs[0][1]:.1f},{expr})"
    return expr


def build_smooth_reframe_ffmpeg_filter(
    keyframes: Sequence[tuple[float, float]],
    *,
    src_width: int,
    src_height: int,
    out_width: int = 1080,
    out_height: int = 1920,
) -> str:
    """Stage 5b: build single-pass FFmpeg ``crop + scale`` filtergraph (zero raw-frame pipe)."""
    for name, val in (
        ("src_width", src_width),
        ("src_height", src_height),
        ("out_width", out_width),
        ("out_height", out_height),
    ):
        if isinstance(val, bool) or val <= 0:
            raise ValueError(f"{name} must be a positive integer")
    target_aspect = float(out_width) / float(out_height)
    crop_w = min(src_width, max(2, (round(src_height * target_aspect) // 2) * 2))
    crop_h = min(src_height, max(2, (src_height // 2) * 2))
    x_expr = build_piecewise_ffmpeg_x_expr(keyframes)
    return (
        f"crop=w={crop_w}:h={crop_h}:x='clip({x_expr},0,iw-ow)':y=0,"
        f"scale={out_width}:{out_height}:flags=lanczos"
    )


def build_reframe_ffmpeg_args(
    input_path: Path,
    output_path: Path,
    keyframes: Sequence[tuple[float, float]],
    *,
    src_width: int,
    src_height: int,
    out_width: int = 1080,
    out_height: int = 1920,
    preset: str = "faster",
    crf: int = 20,
    ffmpeg_bin: str = "ffmpeg",
) -> list[str]:
    """Build shell=False single-pass FFmpeg argv for smooth active-speaker 9:16 reframing."""
    vf = build_smooth_reframe_ffmpeg_filter(
        keyframes,
        src_width=src_width,
        src_height=src_height,
        out_width=out_width,
        out_height=out_height,
    )
    return [
        ffmpeg_bin,
        "-y",
        "-protocol_whitelist",
        "file,pipe",
        "-i",
        str(input_path),
        "-vf",
        vf,
        "-c:v",
        "libx264",
        "-preset",
        str(preset),
        "-crf",
        str(int(crf)),
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "copy",
        "-movflags",
        "+faststart",
        str(output_path),
    ]


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


class YuNetFaceDetector:
    """Opt-in 230 KB opencv_zoo YuNet ONNX CPU face + 5-landmark detector (0 MiB when off)."""

    def __init__(
        self,
        model_path: Path | str | None = None,
        *,
        input_size: tuple[int, int] = YUNET_DEFAULT_INPUT_SIZE,
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        ort_module: Any = None,
    ) -> None:
        if not math.isfinite(score_threshold) or not (0.0 < score_threshold <= 1.0):
            raise ValueError("score_threshold must be in (0.0, 1.0]")
        if not math.isfinite(nms_threshold) or not (0.0 <= nms_threshold <= 1.0):
            raise ValueError("nms_threshold must be in [0.0, 1.0]")
        if (
            len(input_size) != 2
            or isinstance(input_size[0], bool)
            or isinstance(input_size[1], bool)
            or int(input_size[0]) <= 0
            or int(input_size[1]) <= 0
        ):
            raise ValueError("input_size must be a pair of positive integers")
        self.model_path: Path | None = Path(model_path) if model_path is not None else None
        self.input_size: tuple[int, int] = (int(input_size[0]), int(input_size[1]))
        self.score_threshold: float = float(score_threshold)
        self.nms_threshold: float = float(nms_threshold)
        self._ort: Any = ort_module
        self._session: Any = None
        self._session_options: Any = None

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    @property
    def session_options(self) -> Any:
        return self._session_options

    def load(
        self,
        model_path: Path | str | None = None,
        *,
        ort_module: Any = None,
    ) -> bool:
        """Lazily create a CPU-bounded ONNX Runtime session (arena=False, <=2 threads)."""
        resolved = Path(model_path) if model_path is not None else self.model_path
        if resolved is None or not resolved.is_file():
            return False
        ort = ort_module if ort_module is not None else self._ort
        if ort is None:
            try:
                ort = importlib.import_module("onnxruntime")
            except ImportError:
                return False
        if hasattr(ort, "SessionOptions"):
            opts = ort.SessionOptions()
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
        else:
            opts = {
                "enable_cpu_mem_arena": False,
                "enable_mem_pattern": False,
                "intra_op_num_threads": 2,
                "inter_op_num_threads": 1,
            }
        self._session = ort.InferenceSession(
            str(resolved),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._session_options = opts
        self.model_path = resolved
        return True

    def close(self) -> None:
        """Evict ONNX session and return freed memory to OS (ResourceGovernor compatible)."""
        self._session = None
        gc.collect()
        _trim_process_memory()

    def detect_faces(
        self,
        image_tensor: Any,
        *,
        frame_width: int,
        frame_height: int,
    ) -> list[dict[str, Any]]:
        """Run YuNet ONNX inference and return NMS-filtered face + 5-landmark dicts.

        Accepts either pre-decoded ``[x, y, w, h, lm10..., score]`` rows returned by an ONNX
        session or 3-stride ``(cls, obj, bbox, kps)`` heads, scaled to ``frame_width x height``.
        """
        if self._session is None or not callable(getattr(self._session, "run", None)):
            return []
        if (
            isinstance(frame_width, bool)
            or isinstance(frame_height, bool)
            or frame_width <= 0
            or frame_height <= 0
        ):
            raise ValueError("frame_width and frame_height must be positive integers")

        input_name = "input"
        get_inputs = getattr(self._session, "get_inputs", None)
        if callable(get_inputs):
            with contextlib.suppress(Exception):
                meta = list(get_inputs())
                if meta and getattr(meta[0], "name", None):
                    input_name = str(meta[0].name)

        outputs = self._session.run(None, {input_name: image_tensor})
        if not outputs:
            return []

        raw_rows = outputs[0]
        if hasattr(raw_rows, "tolist"):
            raw_rows = raw_rows.tolist()
        if raw_rows and isinstance(raw_rows[0], list) and raw_rows[0] and isinstance(
            raw_rows[0][0], list
        ):
            raw_rows = raw_rows[0]

        sx = float(frame_width) / float(max(1, self.input_size[0]))
        sy = float(frame_height) / float(max(1, self.input_size[1]))

        candidates: list[dict[str, Any]] = []
        for row in raw_rows:
            if not isinstance(row, (list, tuple)) or len(row) < 5:
                continue
            score = float(row[-1])
            if not math.isfinite(score) or score < self.score_threshold:
                continue
            rx, ry, rw, rh = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
            if not all(math.isfinite(v) for v in (rx, ry, rw, rh)) or rw <= 0.0 or rh <= 0.0:
                continue
            x0 = max(0.0, min(float(frame_width), rx * sx))
            y0 = max(0.0, min(float(frame_height), ry * sy))
            x1 = max(x0, min(float(frame_width), (rx + rw) * sx))
            y1 = max(y0, min(float(frame_height), (ry + rh) * sy))

            landmarks: dict[str, tuple[float, float]] = {}
            if len(row) >= 15:
                lm_names = ("right_eye", "left_eye", "nose", "mouth_right", "mouth_left")
                for k, name in enumerate(lm_names):
                    lx = float(row[4 + 2 * k]) * sx
                    ly = float(row[5 + 2 * k]) * sy
                    if math.isfinite(lx) and math.isfinite(ly):
                        landmarks[name] = (round(lx, 2), round(ly, 2))
            candidates.append(
                {
                    "x0": round(x0, 2),
                    "y0": round(y0, 2),
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "center_x": round(0.5 * (x0 + x1), 2),
                    "center_y": round(0.5 * (y0 + y1), 2),
                    "score": round(score, 4),
                    "landmarks": landmarks,
                }
            )

        # Greedy NMS by confidence score
        candidates.sort(key=lambda item: float(item["score"]), reverse=True)
        kept: list[dict[str, Any]] = []
        for cand in candidates:
            c_box = (cand["x0"], cand["y0"], cand["x1"], cand["y1"])
            if any(
                _box_iou(c_box, (k["x0"], k["y0"], k["x1"], k["y1"])) > self.nms_threshold
                for k in kept
            ):
                continue
            kept.append(cand)
        return kept


def select_active_speaker_box(
    faces: Sequence[Mapping[str, Any]],
    *,
    prev_center_x: float | None = None,
    frame_width: int = 1920,
) -> dict[str, Any] | None:
    """Rank detected faces by mouth-motion score, face area & temporal continuity (openshorts)."""
    if not faces:
        return None
    best_face: dict[str, Any] | None = None
    best_score = float("-inf")
    norm_w = float(max(1, frame_width))
    for item in faces:
        x0 = float(item.get("x0", 0.0))
        y0 = float(item.get("y0", 0.0))
        x1 = float(item.get("x1", x0))
        y1 = float(item.get("y1", y0))
        w = max(0.0, x1 - x0)
        h = max(0.0, y1 - y0)
        area_norm = (w * h) / max(1.0, norm_w * norm_w)
        mouth_activity = float(item.get("mouth_motion", 0.0) or 0.0)
        conf = float(item.get("score", 1.0) or 1.0)
        cx = float(item.get("center_x", 0.5 * (x0 + x1)))
        continuity = 0.0
        if prev_center_x is not None and math.isfinite(prev_center_x):
            continuity = max(0.0, 1.0 - abs(cx - prev_center_x) / (norm_w * 0.5))
        score = (mouth_activity * 3.0) + (area_norm * 4.0) + (conf * 0.5) + (continuity * 0.6)
        if score > best_score:
            best_score = score
            best_face = dict(item)
            best_face.setdefault("center_x", round(cx, 2))
    return best_face


def compute_punch_in_keyframes(
    emphasis_windows_ms: Sequence[tuple[int, int]],
    *,
    zoom_factor: float = 1.12,
    ramp_ms: int = 180,
) -> list[dict[str, Any]]:
    """Build smooth emphasis zoom-in/out keyframe schedule (openshorts ``punch_in.py``)."""
    if not math.isfinite(zoom_factor) or not (1.0 <= zoom_factor <= 1.5):
        raise ValueError("zoom_factor must be in [1.0, 1.5]")
    if isinstance(ramp_ms, bool) or ramp_ms < 0:
        raise ValueError("ramp_ms must be non-negative")
    spans = sorted(
        (max(0, int(s)), max(0, int(e)))
        for s, e in emphasis_windows_ms
        if int(e) > int(s)
    )
    if not spans:
        return []
    # Merge overlapping or ramp-touching emphasis windows
    merged: list[list[int]] = [[spans[0][0], spans[0][1]]]
    for s, e in spans[1:]:
        if s <= merged[-1][1] + ramp_ms:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    keyframes: list[dict[str, Any]] = []
    for s, e in merged:
        eff_ramp = min(ramp_ms, max(0, (e - s) // 3))
        keyframes.append(
            {
                "start_ms": s,
                "peak_start_ms": s + eff_ramp,
                "peak_end_ms": max(s + eff_ramp, e - eff_ramp),
                "end_ms": e,
                "zoom": round(float(zoom_factor), 3),
            }
        )
    return keyframes


def _coerce_rect_xyxy(box: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
    if all(k in box for k in ("x0", "y0", "x1", "y1")):
        x0, y0, x1, y1 = (
            float(box["x0"]),
            float(box["y0"]),
            float(box["x1"]),
            float(box["y1"]),
        )
    elif all(k in box for k in ("x", "y", "width", "height")):
        x0 = float(box["x"])
        y0 = float(box["y"])
        x1 = x0 + float(box["width"])
        y1 = y0 + float(box["height"])
    elif all(k in box for k in ("x", "y", "w", "h")):
        x0 = float(box["x"])
        y0 = float(box["y"])
        x1 = x0 + float(box["w"])
        y1 = y0 + float(box["h"])
    else:
        return None
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)) or x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def check_face_caption_collision(
    face_bboxes: Sequence[Mapping[str, Any]],
    caption_bboxes: Sequence[Mapping[str, Any]],
    *,
    frame_height: int = 1920,
    min_chin_clearance_px: int = 24,
) -> dict[str, Any]:
    """Audit face/chin vs caption band overlap and suggest safe ``MarginV`` (reels-montage)."""
    if isinstance(frame_height, bool) or frame_height <= 0:
        raise ValueError("frame_height must be a positive integer")
    if isinstance(min_chin_clearance_px, bool) or min_chin_clearance_px < 0:
        raise ValueError("min_chin_clearance_px must be non-negative")

    collisions: list[dict[str, Any]] = []
    max_colliding_chin_y = 0.0
    for f_idx, f_box in enumerate(face_bboxes):
        f_rect = _coerce_rect_xyxy(f_box)
        if f_rect is None:
            continue
        fx0, fy0, fx1, fy1 = f_rect
        expanded_fy1 = fy1 + float(min_chin_clearance_px)
        for c_idx, c_box in enumerate(caption_bboxes):
            c_rect = _coerce_rect_xyxy(c_box)
            if c_rect is None:
                continue
            cx0, cy0, cx1, cy1 = c_rect
            ix = min(fx1, cx1) - max(fx0, cx0)
            iy = min(expanded_fy1, cy1) - max(fy0, cy0)
            if ix > 0.0 and iy > 0.0:
                max_colliding_chin_y = max(max_colliding_chin_y, fy1)
                collisions.append(
                    {
                        "face_id": str(f_box.get("id") or f"face_{f_idx}"),
                        "caption_id": str(c_box.get("id") or f"caption_{c_idx}"),
                        "chin_y_px": round(fy1, 2),
                        "caption_top_y_px": round(cy0, 2),
                        "overlap_px": round(iy, 2),
                    }
                )

    recommended_margin_v: int | None = None
    if collisions:
        # Place caption cleanly below lowest colliding chin (+ clearance), bounded inside frame.
        cap_heights = [
            rect[3] - rect[1]
            for c_box in caption_bboxes
            if (rect := _coerce_rect_xyxy(c_box)) is not None
        ]
        max_cap_h = max(cap_heights) if cap_heights else 140.0
        target_bottom_y = min(
            float(frame_height - 40),
            max_colliding_chin_y + float(min_chin_clearance_px) + max_cap_h,
        )
        recommended_margin_v = max(40, round(frame_height - target_bottom_y))

    return {
        "ok": len(collisions) == 0,
        "collisions": collisions,
        "recommended_margin_v_px": recommended_margin_v,
    }
