"""Modular 9-contract pipeline orchestrator with 2-phase credit safety, CAS resume, and SSE."""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import inspect
import re
import shutil
import subprocess
import uuid
from collections import OrderedDict, deque
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from persiancraft.compositor.graph import resolve_effective_spec
from persiancraft.core.cas import build_semantic_audio_blocks
from persiancraft.core.container import (
    MissingProjectReferenceError,
    ProjectNotFoundError,
    StudioContainer,
)
from persiancraft.core.db import utc_now_iso
from persiancraft.core.domain import (
    AdCampaignSpec,
    AnchorPosition,
    AudioBlockSpec,
    BrandKitSpec,
    CompositionGraphV1,
    JobStage,
    OverlayLayerSpec,
    OverlayLayerType,
    PluginKind,
    ProjectSpecV1,
    QAReportV1,
    ResolvedOverlayLayer,
    WordTimelineV1,
    WordTiming,
)
from persiancraft.core.governor import InsufficientResourcesError
from persiancraft.core.hooks import HookEvent
from persiancraft.core.ledger import CreditGovernorError, KillSwitchActiveError
from persiancraft.core.security import redact_secrets, redact_value
from persiancraft.providers.audio.master import (
    parse_loudnorm_pass1_json,
    resolve_effective_post_atempo,
)
from persiancraft.providers.voice.elevenlabs_rest import (
    hold_product_semaphore,
    supports_request_stitching,
)

_SAFE_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_SPONSOR_OVERLAY_TYPES: frozenset[OverlayLayerType] = frozenset(
    {
        OverlayLayerType.SPONSOR_BANNER,
        OverlayLayerType.MIDROLL_AD,
        OverlayLayerType.PREROLL_AD,
        OverlayLayerType.QR_PROMO,
    }
)

_ASPECT_DIMENSIONS: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
    "4:5": (1080, 1350),
}

_REAL_AUDIO_EXTS: frozenset[str] = frozenset(
    {".wav", ".mp3", ".m4a", ".aac", ".flac", ".ogg", ".opus"}
)

_DEFAULT_SCENE_TYPE_BY_VISUAL_MODE: dict[str, str] = {
    "hero_art": "hero_image",
    "real_photo": "photo_card",
    "vector_motion": "puppet_stage",
    "user_upload": "media_frame",
}


def _resolve_bundle_theme(
    effective_spec: ProjectSpecV1,
    *,
    config_dir: Path | None = None,
) -> tuple[str, dict[str, Any]]:
    """Resolve theme_pack id and theme_tokens lazily from persiancraft.core.themes."""
    raw_theme_pack = (
        getattr(effective_spec.project_meta, "theme_pack", None)
        or getattr(effective_spec.project_meta, "theme_pack_id", None)
        or effective_spec.extensions.get("theme_pack")
        or effective_spec.project_meta.style_pack_id
        or "blueprint_puppet"
    )
    theme_pack = str(raw_theme_pack).strip() or "blueprint_puppet"

    try:
        themes_mod = importlib.import_module("persiancraft.core.themes")
    except Exception:
        return theme_pack, {}

    resolver = getattr(themes_mod, "resolve_theme_tokens", None)
    if not callable(resolver):
        return theme_pack, {}

    try:
        sig = inspect.signature(resolver)
        params = list(sig.parameters.values())
        if not params:
            resolved = resolver()
        elif len(params) == 1 and params[0].kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            resolved = resolver(theme_pack)
        else:
            candidate_kwargs: dict[str, Any] = {
                "style_pack_id": theme_pack,
                "theme_pack": theme_pack,
                "theme_id": theme_pack,
                "theme_pack_id": theme_pack,
                "config_dir": config_dir,
                "typography_pack_id": effective_spec.project_meta.typography_pack_id,
                "lang": effective_spec.project_meta.lang,
            }
            if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params):
                resolved = resolver(theme_pack)
            else:
                matched = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
                resolved = resolver(**matched) if matched else resolver(theme_pack)
    except Exception:
        return theme_pack, {}

    if isinstance(resolved, BaseModel):
        return theme_pack, resolved.model_dump()
    if isinstance(resolved, dict):
        return theme_pack, dict(resolved)
    return theme_pack, {}


def _build_timed_render_beats(
    effective_spec: ProjectSpecV1,
    word_timeline: WordTimelineV1,
    total_duration_ms: int,
) -> list[dict[str, Any]]:
    """Build enriched per-beat timeline descriptors with exact start/end ms and scene metadata."""
    beats = effective_spec.beats
    if not beats:
        return []

    word_spans: dict[str, tuple[int, int]] = {}
    for word in word_timeline.words:
        if not word.beat_id:
            continue
        cur = word_spans.get(word.beat_id)
        if cur is None:
            word_spans[word.beat_id] = (word.start_ms, word.end_ms)
        else:
            word_spans[word.beat_id] = (min(cur[0], word.start_ms), max(cur[1], word.end_ms))

    effective_total = max(1, int(total_duration_ms), int(word_timeline.total_duration_ms))
    if word_spans:
        effective_total = max(
            effective_total,
            max(span_end for _, span_end in word_spans.values()),
        )

    n_beats = len(beats)
    timed_ranges: list[tuple[int, int] | None] = [None] * n_beats

    # First pass: anchor beats that have explicit word timings from alignment.
    for idx, beat in enumerate(beats):
        span = word_spans.get(beat.id)
        if span is not None:
            s_ms, e_ms = span
            timed_ranges[idx] = (max(0, int(s_ms)), max(int(s_ms) + 1, int(e_ms)))

    # Second pass: fill any untimed beat runs proportionally by target_duration_ms.
    idx = 0
    while idx < n_beats:
        if timed_ranges[idx] is not None:
            idx += 1
            continue
        run_start = idx
        while idx < n_beats and timed_ranges[idx] is None:
            idx += 1
        run_end = idx  # exclusive

        prev_anchor = timed_ranges[run_start - 1] if run_start > 0 else None
        next_anchor = timed_ranges[run_end] if run_end < n_beats else None
        span_start = prev_anchor[1] if prev_anchor is not None else 0
        span_end = next_anchor[0] if next_anchor is not None else effective_total
        if span_end <= span_start:
            span_end = span_start + sum(
                max(1, beats[j].target_duration_ms) for j in range(run_start, run_end)
            )

        run_span = span_end - span_start
        sum_target = sum(max(1, beats[j].target_duration_ms) for j in range(run_start, run_end))
        cum_target = 0
        cursor = span_start
        for j in range(run_start, run_end):
            cum_target += max(1, beats[j].target_duration_ms)
            if j == run_end - 1:
                b_end = max(cursor + 1, span_end)
            else:
                b_end = max(
                    cursor + 1,
                    span_start + int(round((cum_target / sum_target) * run_span)),
                )
            timed_ranges[j] = (cursor, b_end)
            cursor = b_end

    # Third pass: normalize into strictly contiguous, monotonic [0 .. final_end] intervals.
    enriched: list[dict[str, Any]] = []
    cursor = 0
    for idx, beat in enumerate(beats):
        raw_range = timed_ranges[idx] or (cursor, cursor + max(1, beat.target_duration_ms))
        start_ms = 0 if idx == 0 else cursor
        if idx == n_beats - 1:
            end_ms = max(start_ms + 1, raw_range[1], effective_total)
        else:
            end_ms = max(start_ms + 1, raw_range[1])
        cursor = end_ms

        beat_dict = beat.model_dump()
        raw_scene_type = (
            beat_dict.get("scene_type")
            or getattr(beat, "scene_type", None)
            or (
                beat.puppet_state.get("scene_type")
                if isinstance(beat.puppet_state, dict)
                else None
            )
        )
        scene_type = (
            str(raw_scene_type).strip()
            if isinstance(raw_scene_type, str) and raw_scene_type.strip()
            else _DEFAULT_SCENE_TYPE_BY_VISUAL_MODE.get(beat.visual_mode, "puppet_stage")
        )

        raw_scene_props = beat_dict.get("scene_props")
        scene_props = dict(raw_scene_props) if isinstance(raw_scene_props, dict) else {}

        raw_transition_in = beat_dict.get("transition_in")
        if isinstance(raw_transition_in, str) and raw_transition_in.strip():
            transition_in = raw_transition_in.strip()
        else:
            transition_in = "none" if idx == 0 else "crossfade"

        raw_transition_ms = beat_dict.get("transition_ms")
        if (
            isinstance(raw_transition_ms, int)
            and not isinstance(raw_transition_ms, bool)
            and raw_transition_ms >= 0
        ):
            transition_ms = raw_transition_ms
        else:
            transition_ms = 0 if transition_in == "none" else 300

        beat_dict.update(
            {
                "id": beat.id,
                "index": beat.index,
                "is_hook": beat.is_hook,
                "display_text": beat.display_text,
                "scene_type": scene_type,
                "scene_props": scene_props,
                "transition_in": transition_in,
                "transition_ms": transition_ms,
                "start_ms": start_ms,
                "end_ms": end_ms,
            }
        )
        enriched.append(beat_dict)

    return enriched


def _master_live_audio_for_render(
    spec: ProjectSpecV1,
    block_artifacts: list[dict[str, Any]],
    audio_master_plugin: Any,
    ad_duck_windows: list[dict[str, Any]],
    render_dir: Path,
    master_audio_path: Path,
) -> tuple[Path | None, bool]:
    """Master existing on-disk audio blocks for live rendering, or return (None, False) cleanly."""
    audio_files: list[Path] = []
    for artifact in block_artifacts:
        raw_path = artifact.get("audio_path")
        if not isinstance(raw_path, str) or not raw_path.strip():
            continue
        candidate = Path(raw_path)
        if (
            candidate.is_file()
            and candidate.stat().st_size > 0
            and candidate.suffix.lower() in _REAL_AUDIO_EXTS
        ):
            audio_files.append(candidate)

    if not audio_files:
        return None, False

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin is None:
        if len(audio_files) == 1 and audio_files[0].suffix.lower() in {".wav", ".mp3", ".m4a"}:
            return audio_files[0], False
        return None, False

    render_dir.mkdir(parents=True, exist_ok=True)
    voice_input = audio_files[0]
    if len(audio_files) > 1:
        concat_list = render_dir / "voice_blocks.concat.txt"
        lines = [
            "file '" + str(p.resolve()).replace("'", "'\\''") + "'"
            for p in audio_files
        ]
        concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")
        concat_wav = render_dir / "voice_concat.wav"
        concat_cmd = [
            ffmpeg_bin,
            "-y",
            "-protocol_whitelist",
            "file,pipe",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c:a",
            "pcm_s16le",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(concat_wav),
        ]
        concat_res = subprocess.run(  # noqa: S603
            concat_cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if concat_res.returncode != 0 or not concat_wav.is_file() or concat_wav.stat().st_size <= 0:
            return None, False
        voice_input = concat_wav

    build_pass1 = getattr(audio_master_plugin, "build_pass1_analysis_args", None)
    build_master = getattr(audio_master_plugin, "build_master_ffmpeg_args", None)
    if callable(build_master):
        measured: dict[str, float] | None = None
        if callable(build_pass1):
            pass1_args: list[str] = list(
                _call_with_supported_kwargs(
                    build_pass1,
                    voice_input,
                    spec,
                    ad_duck_windows=ad_duck_windows,
                )
            )
            if pass1_args and pass1_args[0] == "ffmpeg":
                pass1_args = [ffmpeg_bin, *pass1_args[1:]]
            pass1_res = subprocess.run(  # noqa: S603
                pass1_args,
                capture_output=True,
                text=True,
                check=False,
                timeout=120,
            )
            if pass1_res.returncode == 0:
                with contextlib.suppress(ValueError):
                    parsed_loudnorm = parse_loudnorm_pass1_json(pass1_res.stderr or "")
                    measured = {
                        k: float(v)
                        for k, v in parsed_loudnorm.items()
                        if k != "normalization_type"
                    }

        master_args: list[str] = list(
            _call_with_supported_kwargs(
                build_master,
                voice_input,
                master_audio_path,
                spec,
                measured_loudnorm=measured,
                ad_duck_windows=ad_duck_windows,
            )
        )
        if master_args and master_args[0] == "ffmpeg":
            master_args = [ffmpeg_bin, *master_args[1:]]
        master_res = subprocess.run(  # noqa: S603
            master_args,
            capture_output=True,
            text=True,
            check=False,
            timeout=120,
        )
        if (
            master_res.returncode == 0
            and master_audio_path.is_file()
            and master_audio_path.stat().st_size > 0
        ):
            return master_audio_path, True

    return None, False


def _rescale_word_timeline_for_atempo(
    timeline: WordTimelineV1,
    post_atempo: float,
) -> WordTimelineV1:
    """Rescale word timings by 1/effective_post_atempo so captions stay synced to mastered audio."""
    effective_atempo = resolve_effective_post_atempo(post_atempo)
    if effective_atempo is None:
        return timeline

    rescaled_words: list[WordTiming] = []
    prev_end = 0
    for word in timeline.words:
        start_ms = max(prev_end, max(0, int(round(word.start_ms / effective_atempo))))
        end_ms = max(start_ms, int(round(word.end_ms / effective_atempo)))
        prev_end = end_ms
        rescaled_words.append(
            word.model_copy(update={"start_ms": start_ms, "end_ms": end_ms})
        )

    scaled_total = max(0, int(round(timeline.total_duration_ms / effective_atempo)))
    if rescaled_words and scaled_total < rescaled_words[-1].end_ms:
        scaled_total = rescaled_words[-1].end_ms

    return timeline.model_copy(
        update={
            "total_duration_ms": scaled_total,
            "words": rescaled_words,
        }
    )


class PipelineExecutionError(RuntimeError):
    """Raised when a pipeline stage fails validation, budget guards, or synthesis."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 422,
        code: str = "pipeline_execution_error",
        details: dict[str, Any] | None = None,
    ) -> None:
        safe_message = redact_secrets(message)
        super().__init__(safe_message)
        self.status_code = status_code
        self.code = code
        self.details = redact_value(details) if details is not None else {}


class PipelineRunOptions(BaseModel):
    """Operator-supplied execution controls for a modular pipeline run."""

    dry_run: bool = True
    execute_render: bool = False
    aspect_ratio: Literal["9:16", "16:9", "1:1", "4:5"] | None = None
    expected_max_credits: int = Field(default=0, ge=0)
    promo_mult: float = Field(default=1.0, gt=0.0, le=2.0)
    job_id: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    include_clean_plate: bool = False
    include_hook_ab: bool = False
    stitch_prosody: bool = True


class PipelineRunResult(BaseModel):
    """Structured output returned upon completion of a modular pipeline run."""

    job_id: str
    project_id: str
    final_stage: JobStage
    dry_run: bool
    qa_passed: bool
    blocks_total: int
    blocks_cached: int
    blocks_synthesized: int
    credits_estimated: int
    credits_spent: int
    composition_graph: CompositionGraphV1
    render_bundle: dict[str, Any]
    export_manifest: dict[str, Any]
    hook_errors: list[dict[str, Any]]
    events: list[dict[str, Any]]


def _sanitize_cas_ext(raw_ext: str) -> str:
    cleaned = str(raw_ext or "flac").strip().lstrip(".").lower()
    if cleaned in {"flac", "wav", "mp3", "opus", "pcm"}:
        return cleaned
    for prefix in ("pcm", "opus", "mp3", "wav"):
        if cleaned.startswith(prefix):
            return prefix
    return "flac"


async def _await_uninterruptibly[T](task: asyncio.Task[T]) -> T:
    """Await a Task to completion even if repeated CancelledError arrives."""
    while True:
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            if task.done():
                return task.result()


async def _run_in_thread_uninterruptibly[T](
    func: Callable[..., T],
    /,
    *args: Any,
    **kwargs: Any,
) -> T:
    """Run a blocking callable in a worker thread and settle it even under cancellation."""
    task: asyncio.Task[T] = asyncio.create_task(asyncio.to_thread(func, *args, **kwargs))
    return await _await_uninterruptibly(task)


def _normalize_synthesis_output(
    raw: Any,
    *,
    default_credits: int,
    default_ext: str,
) -> tuple[bytes, dict[str, Any], int, str, dict[str, Any]]:
    """Normalize flexible synthesizer return types into (bytes, alignment, credits, ext, meta)."""
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw), {}, default_credits, default_ext, {}

    if isinstance(raw, tuple) and len(raw) >= 2:
        align = dict(raw[1]) if isinstance(raw[1], dict) else {}
        credits_val = int(raw[2]) if len(raw) >= 3 else default_credits
        return bytes(raw[0]), align, credits_val, default_ext, {}

    if isinstance(raw, dict):
        audio_b = raw.get("audio_bytes")
        if not isinstance(audio_b, (bytes, bytearray)) or not audio_b:
            raise PipelineExecutionError(
                "Synthesizer dict output missing non-empty 'audio_bytes'",
                status_code=400,
                code="invalid_synthesizer_output",
            )
        alignment = raw.get("alignment")
        alignment_dict = dict(alignment) if isinstance(alignment, dict) else {}
        raw_credits = raw.get("actual_credits")
        if raw_credits is None:
            raw_credits = raw.get("credits_spent")
        credits_val = default_credits if raw_credits is None else raw_credits
        raw_ext = raw.get("ext")
        if not raw_ext:
            raw_ext = raw.get("output_format") or default_ext
        ext_val = _sanitize_cas_ext(str(raw_ext))
        meta_val = raw.get("meta")
        meta_dict = dict(meta_val) if isinstance(meta_val, dict) else {}
        raw_req_id = raw.get("request_id")
        if isinstance(raw_req_id, str) and raw_req_id.strip():
            meta_dict.setdefault("request_id", raw_req_id.strip())
        return bytes(audio_b), alignment_dict, int(credits_val), ext_val, meta_dict

    raise PipelineExecutionError(
        f"Unsupported synthesizer return type: {type(raw).__name__}",
        status_code=400,
        code="invalid_synthesizer_output",
    )


def _resolved_layer_to_spec(layer: ResolvedOverlayLayer) -> OverlayLayerSpec:
    return OverlayLayerSpec(
        id=layer.id,
        layer_type=layer.layer_type,
        plugin_id=layer.plugin_id,
        enabled=True,
        z_index=layer.z_index,
        anchor=AnchorPosition.CUSTOM_RECT,
        rect=layer.rect,
        opacity=layer.opacity,
        time_window=layer.time_window,
        safe_zone_policy=layer.safe_zone_policy,
        is_paid_promotion=layer.is_paid_promotion,
        audio_duck_db=layer.audio_duck_db,
        asset_ref=layer.asset_ref,
        props=dict(layer.props),
    )


def _call_with_supported_kwargs(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke plugin helper passing only keyword arguments accepted by its signature."""
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return fn(*args, **kwargs)
    return fn(*args, **{k: v for k, v in kwargs.items() if k in sig.parameters})


async def _call_async_or_thread(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Invoke an async or blocking callable with supported kwargs without stalling the loop."""
    if inspect.iscoroutinefunction(fn):
        return await _call_with_supported_kwargs(fn, *args, **kwargs)
    res = await asyncio.to_thread(_call_with_supported_kwargs, fn, *args, **kwargs)
    return await res if inspect.isawaitable(res) else res


def _is_safe_asset_ref(raw_ref: str) -> bool:
    if not raw_ref or not raw_ref.strip():
        return False
    lower = raw_ref.lower()
    if "\x00" in raw_ref or "\\" in raw_ref or "file://" in lower or lower.startswith("file:"):
        return False
    if raw_ref.startswith("/"):
        return False
    return ".." not in raw_ref.split("/")


@dataclass
class _RunContext:
    job_id: str
    project_id: str
    opts: PipelineRunOptions
    render_dir: Path
    run_events: list[dict[str, Any]] = field(default_factory=list)
    hook_errors: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class _PreflightState:
    spec: ProjectSpecV1
    brand_kit: BrandKitSpec | None
    ad_campaign: AdCampaignSpec | None
    linter_report: QAReportV1
    stitching_eligible: bool
    blocks: list[AudioBlockSpec]
    cached_keys: set[str]
    uncached_credits: int
    media_plugins_used: list[str]
    media_validations: list[dict[str, Any]]


@dataclass
class _TtsPhaseState:
    voice_provider: Any
    block_artifacts: list[dict[str, Any]]
    blocks_cached: int
    blocks_synthesized: int
    credits_spent: int


class ModularPipelineRunner:
    """End-to-end 9-contract pipeline orchestrator with HookBus, CAS, and redacted SSE history."""

    def __init__(self, container: StudioContainer, *, max_jobs: int = 200) -> None:
        self.container = container
        self._max_jobs = max(1, max_jobs)
        self._job_events: OrderedDict[str, deque[dict[str, Any]]] = OrderedDict()
        self._cache_key_locks: OrderedDict[str, asyncio.Lock] = OrderedDict()

    def get_job_events(self, job_id: str) -> list[dict[str, Any]]:
        """Return a copy of all redacted events recorded for `job_id` for SSE replay."""
        events = self._job_events.get(job_id)
        if events is None:
            return []
        self._job_events.move_to_end(job_id)
        return [dict(ev) for ev in events]

    def _get_cache_key_lock(self, cache_key: str) -> asyncio.Lock:
        lock = self._cache_key_locks.get(cache_key)
        if lock is not None:
            self._cache_key_locks.move_to_end(cache_key)
            return lock
        lock = asyncio.Lock()
        self._cache_key_locks[cache_key] = lock
        if len(self._cache_key_locks) > 512:
            for old_key, old_lock in list(self._cache_key_locks.items()):
                if old_key != cache_key and not old_lock.locked():
                    self._cache_key_locks.pop(old_key, None)
                if len(self._cache_key_locks) <= 512:
                    break
        return lock

    def _record_event(
        self,
        job_id: str,
        event_type: str,
        *,
        stage: str,
        run_events: list[dict[str, Any]],
        **fields: Any,
    ) -> dict[str, Any]:
        raw_event: dict[str, Any] = {
            "job_id": job_id,
            "event": event_type,
            "stage": stage,
            "timestamp": utc_now_iso(),
            **fields,
        }
        safe_event = redact_value(raw_event)
        if job_id in self._job_events:
            self._job_events.move_to_end(job_id)
            self._job_events[job_id].append(safe_event)
        else:
            self._job_events[job_id] = deque([safe_event], maxlen=256)
            while len(self._job_events) > self._max_jobs:
                self._job_events.popitem(last=False)
        run_events.append(safe_event)
        return safe_event

    def _persist_step(
        self,
        job_id: str,
        step_key: str,
        stage: JobStage,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        safe_payload = redact_value(payload) if payload is not None else None
        idempotency_key = f"{job_id}:{step_key}"
        return self.container.db.upsert_job_step(
            job_id=job_id,
            step_key=step_key,
            stage=stage.value,
            idempotency_key=idempotency_key,
            payload=safe_payload,
        )

    async def _persist_step_async(
        self,
        job_id: str,
        step_key: str,
        stage: JobStage,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            self._persist_step,
            job_id,
            step_key,
            stage,
            payload,
        )

    async def _emit_hook(
        self,
        hook_event: HookEvent,
        payload: dict[str, Any],
        *,
        ctx: _RunContext,
        stage: JobStage,
    ) -> dict[str, Any]:
        out_payload, errs = await self.container.hooks.emit(
            hook_event,
            {"job_id": ctx.job_id, "project_id": ctx.project_id, **payload},
        )
        ctx.hook_errors.extend(redact_value(errs))
        self._record_event(
            ctx.job_id,
            f"hook.{hook_event.value}",
            stage=stage.value,
            run_events=ctx.run_events,
            hook_event=hook_event.value,
            payload=out_payload,
        )
        return out_payload

    async def _checkpoint_stage(
        self,
        ctx: _RunContext,
        step_key: str,
        stage: JobStage,
        event_type: str,
        payload: dict[str, Any],
        **extra_event_fields: Any,
    ) -> None:
        await self._persist_step_async(ctx.job_id, step_key, stage, payload)
        self._record_event(
            ctx.job_id,
            event_type,
            stage=stage.value,
            run_events=ctx.run_events,
            **{**payload, **extra_event_fields},
        )

    def _load_project_context(
        self, project_id: str
    ) -> tuple[ProjectSpecV1, BrandKitSpec | None, AdCampaignSpec | None]:
        try:
            spec, brand_kit, ad_campaign = self.container.load_project_context(project_id)
        except ProjectNotFoundError as exc:
            raise PipelineExecutionError(
                str(exc), status_code=404, code="project_not_found"
            ) from exc
        except MissingProjectReferenceError as exc:
            raise PipelineExecutionError(
                str(exc),
                status_code=422,
                code="missing_project_reference",
                details={"ref_kind": exc.ref_kind, "ref_id": exc.ref_id},
            ) from exc
        except ValidationError as exc:
            raise PipelineExecutionError(
                f"Invalid project specification for '{project_id}': {exc}",
                status_code=422,
                code="invalid_project_spec",
            ) from exc
        return resolve_effective_spec(spec, brand_kit), brand_kit, ad_campaign

    def _resolve_voice_provider(self, preferred_id: str | None) -> Any:
        return self.container.registry.resolve(
            PluginKind.VOICE,
            preferred_id=preferred_id or None,
            strict=True,
        )

    def _resolve_overlay_provider(self, layer: ResolvedOverlayLayer) -> Any:
        overlay_chain = self.container.registry.resolve_chain(PluginKind.OVERLAY)
        by_id = {p.manifest.id: p for p in overlay_chain}

        preferred_ids: list[str] = []
        if layer.plugin_id in by_id:
            preferred_ids.append(layer.plugin_id)
        if layer.plugin_id == "builtin_ad_campaign" or layer.layer_type in _SPONSOR_OVERLAY_TYPES:
            preferred_ids.append("sponsor_ad_overlay")

        for pid in preferred_ids:
            plugin = by_id.get(pid)
            supported_fn = getattr(plugin, "supported_layer_types", None)
            if (
                plugin is not None
                and callable(supported_fn)
                and layer.layer_type.value in supported_fn()
            ):
                return plugin

        for plugin in overlay_chain:
            supported_fn = getattr(plugin, "supported_layer_types", None)
            if callable(supported_fn) and layer.layer_type.value in supported_fn():
                return plugin

        return self.container.registry.resolve(PluginKind.OVERLAY)

    def _validate_media_assets(self, spec: ProjectSpecV1) -> tuple[list[str], list[dict[str, Any]]]:
        media_chain = self.container.registry.resolve_chain(PluginKind.MEDIA)
        by_id = {p.manifest.id: p for p in media_chain}
        mode_to_plugin = {
            "hero_art": "hero_art",
            "real_photo": "real_photo_tasl",
            "vector_motion": "vector_motion",
            "user_upload": "user_upload",
        }
        used_ids: set[str] = set()
        validations: list[dict[str, Any]] = []

        for beat in spec.beats:
            target_id = mode_to_plugin.get(beat.visual_mode)
            plugin = by_id.get(target_id) if target_id else None
            if plugin is None and media_chain:
                plugin = media_chain[0]
            if plugin is None:
                continue
            used_ids.add(plugin.manifest.id)
            for idx, asset_ref in enumerate(beat.asset_refs):
                meta: dict[str, Any] = {"beat_id": beat.id, "visual_mode": beat.visual_mode}
                if beat.visual_mode == "real_photo" and idx < len(beat.tasl_attributions):
                    meta["tasl"] = beat.tasl_attributions[idx].model_dump()
                elif beat.visual_mode == "real_photo" and beat.tasl_attributions:
                    meta["tasl"] = beat.tasl_attributions[0].model_dump()
                validate_fn = getattr(plugin, "validate_asset", None)
                result = validate_fn(asset_ref, meta) if callable(validate_fn) else None
                if isinstance(result, dict):
                    validations.append(result)
                else:
                    validations.append(
                        {
                            "valid": False,
                            "asset_ref": asset_ref,
                            "plugin_id": plugin.manifest.id,
                            "reason": (
                                "media_provider_invalid_validation_result"
                                if callable(validate_fn)
                                else "media_provider_missing_validate_asset"
                            ),
                        }
                    )

        return sorted(used_ids), validations

    def _resolve_render_dir(self, project_id: str, job_id: str) -> Path:
        renders_root = (self.container.settings.resolved_data_dir() / "renders").resolve()
        render_dir = (renders_root / project_id / job_id).resolve()
        if not render_dir.is_relative_to(renders_root):
            raise PipelineExecutionError(
                "Resolved render directory escapes renders root",
                status_code=422,
                code="invalid_render_path",
            )
        return render_dir

    def _build_assets_map(
        self,
        composition_graph: CompositionGraphV1,
        effective_spec: ProjectSpecV1,
    ) -> dict[str, str]:
        assets_root = self.container.settings.resolved_assets_dir().resolve()
        candidate_refs: list[str] = []
        for layer in composition_graph.layers:
            if layer.asset_ref:
                candidate_refs.append(layer.asset_ref)
        for beat in effective_spec.beats:
            candidate_refs.extend(beat.asset_refs)

        assets_map: dict[str, str] = {}
        for ref in candidate_refs:
            if not _is_safe_asset_ref(ref):
                continue
            normalized_key = ref.lstrip("/")
            resolved_path = (assets_root / normalized_key).resolve()
            if resolved_path.is_relative_to(assets_root):
                assets_map[normalized_key] = normalized_key
        return assets_map

    def _align_all_blocks(
        self,
        project_id: str,
        spec: ProjectSpecV1,
        block_artifacts: list[dict[str, Any]],
        aligner_plugin: Any,
    ) -> WordTimelineV1:
        """Align every audio block against its own beats' display_text and concatenate."""
        beats_by_id = {b.id: b for b in spec.beats}
        all_words: list[WordTiming] = []
        all_crosswalk: list[dict[str, Any]] = []
        offset_ms = 0
        display_offset = 0
        tts_offset = 0

        for artifact in block_artifacts:
            beat_ids = list(artifact.get("beat_ids") or [])
            block_beats = [beats_by_id[bid] for bid in beat_ids if bid in beats_by_id]
            block_display_text = " ".join(b.display_text for b in block_beats).strip()
            block_audio_path = (
                Path(artifact["audio_path"])
                if artifact.get("audio_path")
                else (
                    self.container.settings.resolved_cas_dir()
                    / f"{project_id}.block_{artifact['block_index']}.dry_run.flac"
                )
            )
            block_raw_alignment = artifact.get("alignment") or None

            block_timeline: WordTimelineV1 = aligner_plugin.align(
                block_audio_path,
                block_display_text,
                raw_alignment=block_raw_alignment,
            )

            default_beat_id = block_beats[0].id if len(block_beats) == 1 else None
            default_speaker = block_beats[0].speaker_id if block_beats else "narrator"

            max_word_end = 0
            for word in block_timeline.words:
                max_word_end = max(max_word_end, word.end_ms)
                all_words.append(
                    word.model_copy(
                        update={
                            "start_ms": word.start_ms + offset_ms,
                            "end_ms": word.end_ms + offset_ms,
                            "beat_id": word.beat_id or default_beat_id,
                            "speaker_id": word.speaker_id or default_speaker,
                        }
                    )
                )

            max_display_idx = -1
            max_tts_idx = -1
            for entry in block_timeline.token_crosswalk:
                item = dict(entry)
                raw_disp_idx = item.get("display_index")
                if isinstance(raw_disp_idx, int) and not isinstance(raw_disp_idx, bool):
                    item["display_index"] = raw_disp_idx + display_offset
                    max_display_idx = max(max_display_idx, raw_disp_idx)

                raw_tts_indices = item.get("tts_indices")
                if isinstance(raw_tts_indices, list):
                    shifted_tts: list[int] = []
                    for t_idx in raw_tts_indices:
                        if isinstance(t_idx, int) and not isinstance(t_idx, bool):
                            shifted_tts.append(t_idx + tts_offset)
                            max_tts_idx = max(max_tts_idx, t_idx)
                    item["tts_indices"] = shifted_tts
                else:
                    raw_tts_idx = item.get("tts_index")
                    if isinstance(raw_tts_idx, int) and not isinstance(raw_tts_idx, bool):
                        item["tts_index"] = raw_tts_idx + tts_offset
                        max_tts_idx = max(max_tts_idx, raw_tts_idx)

                item["block_index"] = artifact["block_index"]
                all_crosswalk.append(item)

            display_offset += max_display_idx + 1 if max_display_idx >= 0 else len(
                block_timeline.words
            )
            tts_offset += max_tts_idx + 1 if max_tts_idx >= 0 else len(block_timeline.words)

            block_duration_ms = max(block_timeline.total_duration_ms, max_word_end)
            if block_duration_ms <= 0:
                block_duration_ms = sum(b.target_duration_ms for b in block_beats)
            offset_ms += block_duration_ms

        return WordTimelineV1(
            source_aligner=aligner_plugin.manifest.id,
            total_duration_ms=offset_ms,
            words=all_words,
            token_crosswalk=all_crosswalk,
        )

    @asynccontextmanager
    async def _maybe_heavy_lock(self, *, dry_run: bool) -> AsyncGenerator[None]:
        if dry_run:
            yield
            return
        try:
            async with self.container.governor.acquire_heavy_lock("render_prepare"):
                yield
        except InsufficientResourcesError as exc:
            raise PipelineExecutionError(
                str(exc),
                status_code=503,
                code="insufficient_resources",
            ) from exc

    async def _invoke_synthesizer(
        self,
        block: AudioBlockSpec,
        spec: ProjectSpecV1,
        voice_provider: Any,
        synthesizer: Callable[..., Any] | None,
        *,
        previous_request_ids: list[str] | None = None,
    ) -> Any:
        if synthesizer is not None:
            return await _call_async_or_thread(
                synthesizer, block, previous_request_ids=previous_request_ids
            )
        synth_fn = getattr(voice_provider, "synthesize", None)
        if callable(synth_fn):
            return await _call_async_or_thread(
                synth_fn,
                block,
                audio_config=spec.audio_config,
                lang=spec.project_meta.lang,
                api_key=self.container.settings.get_elevenlabs_api_key(),
                previous_request_ids=previous_request_ids,
            )
        raise PipelineExecutionError(
            f"Active voice plugin '{voice_provider.manifest.id}' does not expose live synthesis "
            "and no synthesizer callable was provided",
            status_code=400,
            code="voice_synthesis_unavailable",
        )

    async def _process_audio_block(
        self,
        *,
        ctx: _RunContext,
        block: AudioBlockSpec,
        spec: ProjectSpecV1,
        voice_provider: Any,
        default_ext: str,
        synthesizer: Callable[..., Any] | None,
        previous_request_ids: list[str] | None = None,
    ) -> tuple[dict[str, Any], bool, int]:
        """Process one audio block under a per-cache_key lock to prevent concurrent double-spend."""
        step_key = f"audio_block_{block.block_index}"
        block_ref: dict[str, Any] = {
            "block_index": block.block_index,
            "cache_key": block.cache_key,
        }
        base_artifact: dict[str, Any] = {
            **block_ref,
            "is_hook_block": block.is_hook_block,
            "beat_ids": block.beat_ids,
        }

        async with self._get_cache_key_lock(block.cache_key):
            cas_entry = await asyncio.to_thread(self.container.cas.get_entry, block.cache_key)
            if cas_entry is not None and str(cas_entry.get("key", "")) == block.cache_key:
                if block.is_hook_block and not cas_entry.get("pinned"):
                    await asyncio.to_thread(self.container.cas.set_pinned, block.cache_key, True)
                audio_path_str = str(cas_entry["audio_path"])
                cached_meta = cas_entry.get("meta")
                cached_req_id = (
                    str(cached_meta.get("request_id") or "").strip()
                    if isinstance(cached_meta, dict)
                    else ""
                )
                await self._checkpoint_stage(
                    ctx,
                    step_key,
                    JobStage.CAS_HIT,
                    "audio_block_cas_hit",
                    {
                        **block_ref,
                        "is_hook_block": block.is_hook_block,
                        "credits_spent": 0,
                        "audio_path": audio_path_str,
                    },
                )
                hit_artifact: dict[str, Any] = {
                    **base_artifact,
                    "status": JobStage.CAS_HIT.value,
                    "credits_spent": 0,
                    "audio_path": audio_path_str,
                    "alignment": cas_entry["alignment"],
                }
                if cached_req_id:
                    hit_artifact["request_id"] = cached_req_id
                return hit_artifact, True, 0

            if ctx.opts.dry_run:
                await self._checkpoint_stage(
                    ctx,
                    step_key,
                    JobStage.PREVIEW_LOCAL,
                    "audio_block_dry_run",
                    {
                        **block_ref,
                        "is_hook_block": block.is_hook_block,
                        "dry_run": True,
                        "credits_spent": 0,
                    },
                )
                return (
                    {
                        **base_artifact,
                        "status": JobStage.PREVIEW_LOCAL.value,
                        "credits_spent": 0,
                        "audio_path": None,
                        "alignment": {},
                    },
                    False,
                    0,
                )

            # Enforce kill-switch and synthesizer availability BEFORE reserving any credits.
            if await asyncio.to_thread(self.container.ledger.is_kill_switch_active):
                exc = KillSwitchActiveError(
                    "Synthesis kill-switch is active; refusing to reserve credits"
                )
                await self._checkpoint_stage(
                    ctx,
                    step_key,
                    JobStage.FAILED,
                    "credit_governor_rejected",
                    {**block_ref, "error_type": type(exc).__name__, "error": str(exc)},
                )
                raise exc

            if synthesizer is None and not callable(getattr(voice_provider, "synthesize", None)):
                await self._checkpoint_stage(
                    ctx,
                    step_key,
                    JobStage.FAILED,
                    "audio_block_failed",
                    {**block_ref, "code": "voice_synthesis_unavailable"},
                )
                raise PipelineExecutionError(
                    f"Active voice plugin '{voice_provider.manifest.id}' does not expose live "
                    "synthesis and no synthesizer callable was provided",
                    status_code=400,
                    code="voice_synthesis_unavailable",
                )

            # Live synthesis with 2-phase reserve -> synthesize -> CAS put_atomic -> commit/release.
            block_est = self.container.ledger.estimate_tts_credits(
                block.combined_tts_text,
                block.model_id,
                promo_mult=ctx.opts.promo_mult,
            )
            reservation_id: str | None = None
            reserve_task: asyncio.Task[str] | None = None
            put_task: asyncio.Task[dict[str, Any]] | None = None
            commit_task: asyncio.Task[None] | None = None
            reserve_rejected = False
            cas_published = False
            committed = False
            actual_credits = block_est

            with contextlib.ExitStack() as active_stack:
                active_stack.enter_context(self.container.ledger.track_active_job(ctx.job_id))
                try:
                    reserve_task = asyncio.create_task(
                        asyncio.to_thread(
                            self.container.ledger.reserve,
                            project_id=ctx.project_id,
                            block_hash=block.cache_key,
                            provider=voice_provider.manifest.id,
                            model_id=block.model_id,
                            est_credits=block_est,
                            char_count=len(block.combined_tts_text),
                        )
                    )
                    try:
                        reservation_id = await asyncio.shield(reserve_task)
                    except CreditGovernorError as exc:
                        reserve_rejected = True
                        await self._checkpoint_stage(
                            ctx,
                            step_key,
                            JobStage.FAILED,
                            "credit_governor_rejected",
                            {**block_ref, "error_type": type(exc).__name__, "error": str(exc)},
                        )
                        raise

                    active_stack.enter_context(
                        self.container.ledger.track_active_job(reservation_id)
                    )
                    await self._checkpoint_stage(
                        ctx,
                        step_key,
                        JobStage.BUDGET_RESERVED,
                        "audio_block_budget_reserved",
                        {**block_ref, "reservation_id": reservation_id, "est_credits": block_est},
                    )
                    await self._checkpoint_stage(
                        ctx,
                        step_key,
                        JobStage.CALLING_CLOUD,
                        "audio_block_calling_cloud",
                        {
                            **block_ref,
                            "reservation_id": reservation_id,
                            "provider": voice_provider.manifest.id,
                        },
                    )

                    async with hold_product_semaphore("tts"):
                        raw_output = await self._invoke_synthesizer(
                            block,
                            spec,
                            voice_provider,
                            synthesizer,
                            previous_request_ids=previous_request_ids,
                        )
                    audio_bytes, alignment_dict, actual_credits, block_ext, extra_meta = (
                        _normalize_synthesis_output(
                            raw_output, default_credits=block_est, default_ext=default_ext
                        )
                    )

                    put_task = asyncio.create_task(
                        asyncio.to_thread(
                            self.container.cas.put_atomic,
                            key=block.cache_key,
                            audio_bytes=audio_bytes,
                            alignment_dict=alignment_dict,
                            meta_dict={
                                "project_id": ctx.project_id,
                                "job_id": ctx.job_id,
                                "block_index": block.block_index,
                                "is_hook_block": block.is_hook_block,
                                "beat_ids": block.beat_ids,
                                "provider": voice_provider.manifest.id,
                                "model_id": block.model_id,
                                "voice_id": block.voice_id,
                                **extra_meta,
                            },
                            ext=block_ext,
                            pinned=block.is_hook_block,
                        )
                    )
                    cas_entry = await asyncio.shield(put_task)
                    cas_published = True

                    commit_task = asyncio.create_task(
                        asyncio.to_thread(
                            self.container.ledger.commit, reservation_id, actual_credits
                        )
                    )
                    await asyncio.shield(commit_task)
                    committed = True
                except BaseException as exc:
                    if reserve_rejected:
                        raise
                    if reservation_id is None and reserve_task is not None:
                        with contextlib.suppress(BaseException):
                            reservation_id = await _await_uninterruptibly(reserve_task)
                    if not cas_published and put_task is not None:
                        with contextlib.suppress(BaseException):
                            await _await_uninterruptibly(put_task)
                            cas_published = True
                    if reservation_id is not None and not committed:
                        if cas_published:
                            with contextlib.suppress(CreditGovernorError):
                                if commit_task is not None:
                                    await _await_uninterruptibly(commit_task)
                                else:
                                    await _run_in_thread_uninterruptibly(
                                        self.container.ledger.commit,
                                        reservation_id,
                                        actual_credits,
                                    )
                                committed = True
                        else:
                            with contextlib.suppress(CreditGovernorError):
                                await _run_in_thread_uninterruptibly(
                                    self.container.ledger.release, reservation_id
                                )
                    if not isinstance(exc, Exception):
                        raise
                    await self._checkpoint_stage(
                        ctx,
                        step_key,
                        JobStage.FAILED,
                        "audio_block_failed",
                        {
                            **block_ref,
                            "reservation_id": reservation_id,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                    )
                    if isinstance(exc, (PipelineExecutionError, CreditGovernorError)):
                        raise
                    raise PipelineExecutionError(
                        f"Audio block {block.block_index} synthesis failed: {exc}",
                        status_code=422,
                        code="audio_synthesis_failed",
                        details={
                            "block_index": block.block_index,
                            "error_type": type(exc).__name__,
                        },
                    ) from exc

            audio_path_str = str(cas_entry["audio_path"])
            await self._checkpoint_stage(
                ctx,
                step_key,
                JobStage.CAS_COMMITTED,
                "audio_block_cas_committed",
                {
                    **block_ref,
                    "is_hook_block": block.is_hook_block,
                    "reservation_id": reservation_id,
                    "actual_credits": actual_credits,
                    "audio_path": audio_path_str,
                },
            )
            await self._emit_hook(
                HookEvent.AFTER_AUDIO_COMMIT,
                {
                    **block_ref,
                    "is_hook_block": block.is_hook_block,
                    "audio_path": audio_path_str,
                    "actual_credits": actual_credits,
                },
                ctx=ctx,
                stage=JobStage.CAS_COMMITTED,
            )

            committed_artifact: dict[str, Any] = {
                **base_artifact,
                "status": JobStage.CAS_COMMITTED.value,
                "credits_spent": actual_credits,
                "audio_path": audio_path_str,
                "alignment": alignment_dict,
            }
            req_id = str(extra_meta.get("request_id") or "").strip()
            if req_id:
                committed_artifact["request_id"] = req_id
            return committed_artifact, False, actual_credits

    async def _run_lint_and_preflight_phase(self, ctx: _RunContext) -> _PreflightState:
        """Phase 1: Load context, lint, build semantic blocks, enforce budget & media guards."""
        spec, brand_kit, ad_campaign = await asyncio.to_thread(
            self._load_project_context, ctx.project_id
        )
        self._record_event(
            ctx.job_id,
            "pipeline_started",
            stage=JobStage.DRAFT.value,
            run_events=ctx.run_events,
            project_id=ctx.project_id,
            dry_run=ctx.opts.dry_run,
            expected_max_credits=ctx.opts.expected_max_credits,
        )
        await self._emit_hook(
            HookEvent.BEFORE_SCRIPT_LOCK,
            {
                "dry_run": ctx.opts.dry_run,
                "beat_count": len(spec.beats),
                "title": spec.project_meta.title,
            },
            ctx=ctx,
            stage=JobStage.DRAFT,
        )

        linter_report = await asyncio.to_thread(
            _call_with_supported_kwargs,
            self.container.linter.lint,
            spec,
            brand_kit=brand_kit,
            ad_campaign=ad_campaign,
            safe_zones_path=self.container.safe_zones_path(),
            live_run=not ctx.opts.dry_run,
        )
        if not linter_report.passed:
            error_issues = [i for i in linter_report.issues if i.severity == "ERROR"]
            error_rules = [i.rule_id for i in error_issues]
            await self._checkpoint_stage(
                ctx,
                "script_lock",
                JobStage.FAILED,
                "script_lock_failed",
                {
                    "reason": "linter_failed",
                    "error_rules": error_rules,
                    "error_count": linter_report.error_count,
                },
            )
            raise PipelineExecutionError(
                f"Project linter failed before script lock: {', '.join(error_rules)}",
                status_code=422,
                code="linter_failed",
                details={
                    "error_rules": error_rules,
                    "issues": [i.model_dump() for i in error_issues],
                },
            )

        await self._checkpoint_stage(
            ctx,
            "script_lock",
            JobStage.SCRIPT_LOCKED,
            "script_locked",
            {
                "qa_passed": True,
                "warn_count": linter_report.warn_count,
                "rules_evaluated": linter_report.metrics.get("rules_evaluated", 16),
            },
        )

        await asyncio.to_thread(self.container.ledger.reconcile_stale_reservations)
        run_model_id = (spec.audio_config.model_id or "").strip()
        stitching_eligible = bool(
            ctx.opts.stitch_prosody and supports_request_stitching(run_model_id)
        )
        blocks = await asyncio.to_thread(
            build_semantic_audio_blocks, spec, stitch_body_context=stitching_eligible
        )
        cached_keys = await asyncio.to_thread(
            lambda: {b.cache_key for b in blocks if self.container.cas.has(b.cache_key)}
        )
        preflight = await asyncio.to_thread(
            self.container.ledger.estimate_project_preflight,
            blocks,
            cached_keys,
            promo_mult=ctx.opts.promo_mult,
            project_id=ctx.project_id,
        )
        uncached_credits = int(preflight["total_estimated_credits"])

        if not ctx.opts.dry_run and uncached_credits > ctx.opts.expected_max_credits:
            msg = (
                f"Estimated credits ({uncached_credits}) exceed operator "
                f"expected_max_credits ({ctx.opts.expected_max_credits})"
            )
            budget_details = {
                "credits_estimated": uncached_credits,
                "expected_max_credits": ctx.opts.expected_max_credits,
            }
            await self._checkpoint_stage(
                ctx,
                "budget_guard",
                JobStage.FAILED,
                "budget_guard_rejected",
                {"reason": "expected_max_credits_exceeded", **budget_details},
            )
            raise PipelineExecutionError(
                msg,
                status_code=409,
                code="expected_max_credits_exceeded",
                details=budget_details,
            )

        if not ctx.opts.dry_run and not preflight["can_proceed"]:
            reasons = list(preflight.get("reasons") or [])
            if preflight.get("kill_switch_active") and preflight.get("uncached_count", 0) > 0:
                exc_ks = KillSwitchActiveError(
                    "Synthesis kill-switch is active; refusing to reserve credits"
                )
                await self._checkpoint_stage(
                    ctx,
                    "preflight",
                    JobStage.FAILED,
                    "credit_governor_rejected",
                    {"reason": "kill_switch_active", "reasons": reasons},
                    error_type=type(exc_ks).__name__,
                    error=str(exc_ks),
                )
                raise exc_ks
            msg = f"Preflight rejected: {'; '.join(reasons) or 'quota cap exceeded'}"
            await self._checkpoint_stage(
                ctx,
                "preflight",
                JobStage.FAILED,
                "preflight_rejected",
                {"reason": "preflight_rejected", "reasons": reasons},
            )
            raise PipelineExecutionError(
                msg, status_code=409, code="preflight_rejected", details={"reasons": reasons}
            )

        # Contract 4 (pre-TTS): Validate media assets BEFORE paid cloud TTS.
        media_plugins_used, media_validations = await asyncio.to_thread(
            self._validate_media_assets, spec
        )
        invalid_media = [item for item in media_validations if item.get("valid") is False]
        if invalid_media:
            await self._checkpoint_stage(
                ctx,
                "media_ready",
                JobStage.FAILED,
                "media_validation_failed",
                {
                    "reason": "media_validation_failed",
                    "invalid_count": len(invalid_media),
                    "invalid_assets": invalid_media,
                },
            )
            raise PipelineExecutionError(
                f"Media asset validation failed for {len(invalid_media)} asset(s)",
                status_code=422,
                code="media_validation_failed",
                details={"invalid_assets": invalid_media},
            )

        await self._checkpoint_stage(
            ctx,
            "media_ready",
            JobStage.MEDIA_READY,
            "media_ready",
            {
                "media_plugins": media_plugins_used,
                "validated_assets": len(media_validations),
            },
        )

        return _PreflightState(
            spec=spec,
            brand_kit=brand_kit,
            ad_campaign=ad_campaign,
            linter_report=linter_report,
            stitching_eligible=stitching_eligible,
            blocks=blocks,
            cached_keys=cached_keys,
            uncached_credits=uncached_credits,
            media_plugins_used=media_plugins_used,
            media_validations=media_validations,
        )

    async def _run_tts_phase(
        self,
        ctx: _RunContext,
        preflight: _PreflightState,
        *,
        synthesizer: Callable[..., Any] | None,
    ) -> _TtsPhaseState:
        """Phase 2: Parallel or stitched TTS synthesis with CAS hit/commit accounting."""
        await self._emit_hook(
            HookEvent.BEFORE_TTS_SPEND,
            {
                "dry_run": ctx.opts.dry_run,
                "blocks_total": len(preflight.blocks),
                "blocks_cached": len(preflight.cached_keys),
                "credits_estimated": preflight.uncached_credits,
                "expected_max_credits": ctx.opts.expected_max_credits,
            },
            ctx=ctx,
            stage=JobStage.SCRIPT_LOCKED,
        )

        voice_provider = self._resolve_voice_provider(preflight.spec.audio_config.voice_provider)
        default_ext = _sanitize_cas_ext(
            str(preflight.spec.extensions.get("output_format", "flac"))
        )

        block_results: list[tuple[dict[str, Any], bool, int]] = []
        if (not ctx.opts.dry_run) and (not preflight.stitching_eligible):
            tasks = [
                asyncio.create_task(
                    self._process_audio_block(
                        ctx=ctx,
                        block=block,
                        spec=preflight.spec,
                        voice_provider=voice_provider,
                        default_ext=default_ext,
                        synthesizer=synthesizer,
                        previous_request_ids=None,
                    )
                )
                for block in preflight.blocks
            ]
            try:
                block_results = list(await asyncio.gather(*tasks))
            except BaseException:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise
        else:
            body_request_ids: list[str] = []
            for block in preflight.blocks:
                prev_ids: list[str] | None = (
                    list(body_request_ids[-3:])
                    if (
                        not ctx.opts.dry_run
                        and preflight.stitching_eligible
                        and not block.is_hook_block
                        and body_request_ids
                    )
                    else None
                )
                res = await self._process_audio_block(
                    ctx=ctx,
                    block=block,
                    spec=preflight.spec,
                    voice_provider=voice_provider,
                    default_ext=default_ext,
                    synthesizer=synthesizer,
                    previous_request_ids=prev_ids,
                )
                block_results.append(res)
                # Keep Hook block strictly isolated; chain Body request_ids only.
                if preflight.stitching_eligible and not block.is_hook_block:
                    block_req_id = str(res[0].get("request_id") or "").strip()
                    if block_req_id:
                        body_request_ids.append(block_req_id)

        block_artifacts: list[dict[str, Any]] = []
        blocks_cached = 0
        blocks_synthesized = 0
        credits_spent = 0
        for artifact, was_cached, block_spent in block_results:
            block_artifacts.append(artifact)
            if was_cached:
                blocks_cached += 1
            elif not ctx.opts.dry_run:
                blocks_synthesized += 1
                credits_spent += block_spent

        return _TtsPhaseState(
            voice_provider=voice_provider,
            block_artifacts=block_artifacts,
            blocks_cached=blocks_cached,
            blocks_synthesized=blocks_synthesized,
            credits_spent=credits_spent,
        )

    async def _run_compose_render_qa_export_phase(
        self,
        ctx: _RunContext,
        preflight: _PreflightState,
        tts_state: _TtsPhaseState,
    ) -> PipelineRunResult:
        """Phase 3: Compose layers, align, audio master, render plan, QA critic, and export."""
        before_compose_payload = await self._emit_hook(
            HookEvent.BEFORE_COMPOSE_LAYERS,
            {
                "brand_kit_id": preflight.spec.project_meta.brand_kit_id,
                "ad_campaign_id": preflight.spec.project_meta.ad_campaign_id,
                "extra_overlays": [],
            },
            ctx=ctx,
            stage=JobStage.MEDIA_READY,
        )

        raw_extra_overlays = before_compose_payload.get("extra_overlays") or []
        injected_overlays: list[OverlayLayerSpec] = []
        if isinstance(raw_extra_overlays, list):
            for item in raw_extra_overlays:
                if isinstance(item, OverlayLayerSpec):
                    injected_overlays.append(item)
                elif isinstance(item, dict):
                    injected_overlays.append(OverlayLayerSpec.model_validate(item))

        effective_spec = preflight.spec.model_copy(
            update={
                "custom_overlays": [*preflight.spec.custom_overlays, *injected_overlays],
                "project_meta": preflight.spec.project_meta.model_copy(
                    update={
                        "clean_plate_export": (
                            preflight.spec.project_meta.clean_plate_export
                            or ctx.opts.include_clean_plate
                        )
                    }
                ),
            }
        )

        composition_graph = await asyncio.to_thread(
            self.container.compositor.compile,
            effective_spec,
            brand_kit=preflight.brand_kit,
            ad_campaign=preflight.ad_campaign,
            safe_zones_path=self.container.safe_zones_path(),
        )
        await self._emit_hook(
            HookEvent.AFTER_COMPOSE_LAYERS,
            {
                "layer_count": len(composition_graph.layers),
                "auto_paid_placement_triggered": composition_graph.auto_paid_placement_triggered,
                "injected_overlay_count": len(injected_overlays),
            },
            ctx=ctx,
            stage=JobStage.MEDIA_READY,
        )

        director_plugin: Any = self.container.registry.resolve(PluginKind.DIRECTOR)
        director_handoff = await asyncio.to_thread(director_plugin.prepare_handoff, effective_spec)

        overlay_descriptors: list[dict[str, Any]] = []
        for resolved_layer in composition_graph.layers:
            overlay_plugin = self._resolve_overlay_provider(resolved_layer)
            descriptor = overlay_plugin.build_render_descriptor(
                _resolved_layer_to_spec(resolved_layer)
            )
            descriptor["source"] = resolved_layer.source
            descriptor["safe_zone_ok"] = resolved_layer.safe_zone_ok
            descriptor["safe_zone_violations"] = list(resolved_layer.safe_zone_violations)
            overlay_descriptors.append(descriptor)

        # Heavy alignment, audio mastering & render preparation serialized under heavy lock.
        async with self._maybe_heavy_lock(dry_run=ctx.opts.dry_run):
            aligner_plugin: Any = self.container.registry.resolve(PluginKind.ALIGNER)
            word_timeline = await asyncio.to_thread(
                self._align_all_blocks,
                ctx.project_id,
                preflight.spec,
                tts_state.block_artifacts,
                aligner_plugin,
            )
            await self._checkpoint_stage(
                ctx,
                "align",
                JobStage.ALIGNED,
                "aligned",
                {
                    "aligner_id": aligner_plugin.manifest.id,
                    "word_count": len(word_timeline.words),
                    "total_duration_ms": word_timeline.total_duration_ms,
                },
            )

            audio_master_plugin: Any = self.container.registry.resolve(PluginKind.AUDIO_MASTER)
            audio_filtergraph: list[str] = await asyncio.to_thread(
                _call_with_supported_kwargs,
                audio_master_plugin.build_master_filtergraph,
                effective_spec,
                ad_duck_windows=composition_graph.audio_duck_windows,
            )

            master_audio_path = ctx.render_dir / "master_audio.m4a"
            output_video_path = ctx.render_dir / f"{ctx.project_id}.mp4"

            render_plugin: Any = self.container.registry.resolve(PluginKind.RENDER)
            ffmpeg_args: list[str] = await asyncio.to_thread(
                _call_with_supported_kwargs,
                render_plugin.build_ffmpeg_args,
                composition_graph,
                master_audio_path,
                output_video_path,
                profile=self.container.settings.runtime_profile,
                audio_stream_copy=True,
            )
            if "-use_editlist" in ffmpeg_args:
                raise PipelineExecutionError(
                    "RenderBackend emitted forbidden -use_editlist flag",
                    status_code=422,
                    code="forbidden_ffmpeg_flag",
                )

            build_chrome_flags = getattr(render_plugin, "build_chrome_sandbox_flags", None)
            chrome_sandbox_flags = (
                list(build_chrome_flags(render_port=self.container.settings.port))
                if callable(build_chrome_flags)
                else []
            )

            hook_ab_plan: dict[str, Any] | None = None
            if ctx.opts.include_hook_ab:
                hook_mp4 = ctx.render_dir / "hook_variant.mp4"
                body_mp4 = ctx.render_dir / "body_shared.mp4"
                spliced_mp4 = ctx.render_dir / f"{ctx.project_id}.hook_ab.mp4"
                concat_path = ctx.render_dir / "hook_ab.concat.txt"
                splice_fn = getattr(render_plugin, "build_hook_ab_splice_args", None)
                manifest_fn = getattr(render_plugin, "format_concat_manifest", None)
                hook_ab_plan = {
                    "hook_path": str(hook_mp4),
                    "body_path": str(body_mp4),
                    "output_path": str(spliced_mp4),
                    "concat_manifest": (
                        manifest_fn(hook_mp4, body_mp4) if callable(manifest_fn) else None
                    ),
                    "ffmpeg_splice_args": (
                        splice_fn(
                            hook_mp4, body_mp4, spliced_mp4, concat_list_path=concat_path
                        )
                        if callable(splice_fn)
                        else []
                    ),
                }

            qa_plugin: Any = self.container.registry.resolve(PluginKind.QA_CRITIC)
            qa_critic_report = await asyncio.to_thread(
                qa_plugin.evaluate, effective_spec, composition_graph
            )
            qa_passed = bool(preflight.linter_report.passed and qa_critic_report.passed)

            export_plugin: Any = self.container.registry.resolve(PluginKind.EXPORT)
            export_manifest = await asyncio.to_thread(
                export_plugin.build_export_manifest, effective_spec, composition_graph
            )

            word_timeline = _rescale_word_timeline_for_atempo(
                word_timeline, effective_spec.audio_config.post_atempo
            )
            total_frames = max(
                1,
                round((composition_graph.total_duration_ms / 1000.0) * composition_graph.fps),
            )
            timeline_dump = word_timeline.model_dump()
            assets_map = await asyncio.to_thread(
                self._build_assets_map, composition_graph, effective_spec
            )
            theme_pack, theme_tokens = await asyncio.to_thread(
                _resolve_bundle_theme,
                effective_spec,
                config_dir=self.container.settings.resolved_config_dir(),
            )
            timed_beats = _build_timed_render_beats(
                effective_spec,
                word_timeline,
                composition_graph.total_duration_ms,
            )

            canvas_width = composition_graph.width
            canvas_height = composition_graph.height
            if ctx.opts.aspect_ratio and ctx.opts.aspect_ratio in _ASPECT_DIMENSIONS:
                canvas_width, canvas_height = _ASPECT_DIMENSIONS[ctx.opts.aspect_ratio]

            comp_graph_dump = composition_graph.model_dump()
            comp_graph_dump["width"] = canvas_width
            comp_graph_dump["height"] = canvas_height

            render_manifest: dict[str, Any] = {
                "executed": False,
                "render_plugin": render_plugin.manifest.id,
                "output_mp4": None,
                "output_bytes": 0,
            }

            render_bundle: dict[str, Any] = {
                "schema_version": "1.0",
                "job_id": ctx.job_id,
                "project_id": ctx.project_id,
                "dry_run": ctx.opts.dry_run,
                "composition_graph": comp_graph_dump,
                "timeline": timeline_dump,
                "word_timeline": timeline_dump,
                "audio_path": str(master_audio_path),
                "assets": assets_map,
                "canvas": {
                    "width": canvas_width,
                    "height": canvas_height,
                    "fps": composition_graph.fps,
                    "total_duration_ms": composition_graph.total_duration_ms,
                    "total_frames": total_frames,
                    "safe_zone_profile": composition_graph.safe_zone_profile,
                    "safe_area": composition_graph.safe_area.model_dump(),
                },
                "lang": effective_spec.project_meta.lang,
                "style_pack_id": effective_spec.project_meta.style_pack_id,
                "typography_pack_id": effective_spec.project_meta.typography_pack_id,
                "theme_pack": theme_pack,
                "theme_tokens": theme_tokens,
                "beats": timed_beats,
                "audio_blocks": tts_state.block_artifacts,
                "overlay_descriptors": overlay_descriptors,
                "audio_master_filtergraph": audio_filtergraph,
                "audio_duck_windows": composition_graph.audio_duck_windows,
                "ffmpeg_args": ffmpeg_args,
                "chrome_sandbox_flags": chrome_sandbox_flags,
                "output_paths": {
                    "audio_master": str(master_audio_path),
                    "video_mp4": str(output_video_path),
                    "clean_plate_mp4": (
                        str(ctx.render_dir / f"{ctx.project_id}.clean_plate.mp4")
                        if effective_spec.project_meta.clean_plate_export
                        else None
                    ),
                },
                "render_manifest": render_manifest,
                "hook_ab_plan": hook_ab_plan,
                "media_validations": preflight.media_validations,
                "director_handoff": director_handoff,
                "qa": {
                    "linter": preflight.linter_report.model_dump(),
                    "critic": qa_critic_report.model_dump(),
                },
                "plugins": {
                    "director": director_plugin.manifest.id,
                    "voice": tts_state.voice_provider.manifest.id,
                    "aligner": aligner_plugin.manifest.id,
                    "media": preflight.media_plugins_used,
                    "overlay": sorted({str(d["plugin_id"]) for d in overlay_descriptors}),
                    "audio_master": audio_master_plugin.manifest.id,
                    "render": render_plugin.manifest.id,
                    "qa_critic": qa_plugin.manifest.id,
                    "export": export_plugin.manifest.id,
                },
            }

            await self._emit_hook(
                HookEvent.BEFORE_RENDER,
                {
                    "dry_run": ctx.opts.dry_run,
                    "execute_render": ctx.opts.execute_render,
                    "total_frames": total_frames,
                    "overlay_count": len(overlay_descriptors),
                },
                ctx=ctx,
                stage=JobStage.MEDIA_READY,
            )

            if not ctx.opts.dry_run and ctx.opts.execute_render and qa_passed:
                await asyncio.to_thread(ctx.render_dir.mkdir, parents=True, exist_ok=True)
                effective_audio_path, audio_copy_verified = await asyncio.to_thread(
                    _master_live_audio_for_render,
                    effective_spec,
                    tts_state.block_artifacts,
                    audio_master_plugin,
                    composition_graph.audio_duck_windows,
                    ctx.render_dir,
                    master_audio_path,
                )
                render_bundle["audio_path"] = (
                    str(effective_audio_path) if effective_audio_path is not None else None
                )
                exec_render_fn = getattr(render_plugin, "execute_render_bundle", None)
                if not callable(exec_render_fn):
                    raise PipelineExecutionError(
                        f"Active render plugin '{render_plugin.manifest.id}' does not expose "
                        "live execute_render_bundle()",
                        status_code=400,
                        code="live_render_unavailable",
                    )
                try:
                    live_render_result = await asyncio.to_thread(
                        _call_with_supported_kwargs,
                        exec_render_fn,
                        render_bundle,
                        output_video_path,
                        bundle_path=ctx.render_dir / "render_bundle.json",
                        audio_path=effective_audio_path,
                        assets_root=self.container.settings.resolved_assets_dir(),
                        profile=self.container.settings.runtime_profile,
                        audio_stream_copy=audio_copy_verified,
                    )
                except Exception as exc:
                    await self._checkpoint_stage(
                        ctx,
                        "render",
                        JobStage.FAILED,
                        "render_failed",
                        {
                            "render_plugin": render_plugin.manifest.id,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                    )
                    if isinstance(exc, PipelineExecutionError):
                        raise
                    raise PipelineExecutionError(
                        f"Live render execution failed: {exc}",
                        status_code=500,
                        code="live_render_failed",
                        details={"error_type": type(exc).__name__},
                    ) from exc

                res_dict = live_render_result if isinstance(live_render_result, dict) else {}
                rendered_mp4 = str(res_dict.get("output_mp4") or output_video_path)
                rendered_bytes = int(res_dict.get("bytes") or 0)
                if rendered_bytes <= 0:
                    mp4_candidate = Path(rendered_mp4)
                    if mp4_candidate.is_file():
                        rendered_bytes = mp4_candidate.stat().st_size

                render_manifest.update(
                    {
                        "executed": True,
                        "output_mp4": rendered_mp4,
                        "output_bytes": rendered_bytes,
                        "elapsed_ms": res_dict.get("elapsed_ms"),
                        "chrome_path": res_dict.get("chrome_path"),
                        "audio_path": (
                            str(effective_audio_path) if effective_audio_path is not None else None
                        ),
                    }
                )
                export_manifest["output_mp4"] = rendered_mp4
                export_manifest["output_bytes"] = rendered_bytes

        await self._checkpoint_stage(
            ctx,
            "render",
            JobStage.RENDERED,
            "rendered",
            {
                "render_plugin": render_plugin.manifest.id,
                "total_frames": total_frames,
                "dry_run": ctx.opts.dry_run,
                "executed": render_manifest["executed"],
                "output_mp4": render_manifest["output_mp4"],
                "output_bytes": render_manifest["output_bytes"],
            },
        )
        await self._checkpoint_stage(
            ctx,
            "master",
            JobStage.MASTERED,
            "mastered",
            {
                "audio_master_plugin": audio_master_plugin.manifest.id,
                "filter_count": len(audio_filtergraph),
            },
        )
        await self._emit_hook(
            HookEvent.AFTER_RENDER,
            {"dry_run": ctx.opts.dry_run, "output_video": str(output_video_path)},
            ctx=ctx,
            stage=JobStage.MASTERED,
        )
        await self._emit_hook(
            HookEvent.BEFORE_EXPORT,
            {
                "dry_run": ctx.opts.dry_run,
                "clean_plate_export": effective_spec.project_meta.clean_plate_export,
                "export_plugin": export_plugin.manifest.id,
            },
            ctx=ctx,
            stage=JobStage.MASTERED,
        )

        if not qa_passed:
            final_stage = JobStage.FAILED
        elif ctx.opts.dry_run:
            final_stage = JobStage.QA_PASS
        else:
            final_stage = JobStage.EXPORTED

        # Persist write-only YouTube/C2PA/EU Art. 50 disclosure state atomically with finalize
        # step on live export only, recording c2pa_applied only when actual embedding succeeded.
        c2pa_applied = bool(export_manifest.get("c2pa_applied", False))
        disclosure_persisted = not ctx.opts.dry_run and qa_passed
        export_manifest["disclosure_persisted"] = disclosure_persisted
        finalize_payload: dict[str, Any] = {
            "dry_run": ctx.opts.dry_run,
            "qa_passed": qa_passed,
            "disclosure_persisted": disclosure_persisted,
            "blocks_total": len(preflight.blocks),
            "blocks_cached": tts_state.blocks_cached,
            "blocks_synthesized": tts_state.blocks_synthesized,
            "credits_estimated": preflight.uncached_credits,
            "credits_spent": tts_state.credits_spent,
        }
        if disclosure_persisted:
            safe_finalize_payload = redact_value(finalize_payload)
            finalize_task: asyncio.Task[tuple[dict[str, Any], dict[str, Any]]] = (
                asyncio.create_task(
                    asyncio.to_thread(
                        self.container.db.finalize_live_export_with_disclosure,
                        project_id=effective_spec.project_meta.id,
                        youtube_contains_synthetic_media=(
                            effective_spec.disclosure.requires_youtube_synthetic_label()
                        ),
                        c2pa_applied=c2pa_applied,
                        eu_ai_act_art50=bool(effective_spec.disclosure.eu_ai_act_art50_enabled),
                        job_id=ctx.job_id,
                        step_key="finalize",
                        stage=final_stage.value,
                        idempotency_key=f"{ctx.job_id}:finalize",
                        payload=safe_finalize_payload,
                    )
                )
            )
            try:
                await asyncio.shield(finalize_task)
            except asyncio.CancelledError:
                with contextlib.suppress(BaseException):
                    await _await_uninterruptibly(finalize_task)
                raise
            self._record_event(
                ctx.job_id,
                "pipeline_completed",
                stage=final_stage.value,
                run_events=ctx.run_events,
                **finalize_payload,
            )
        else:
            await self._checkpoint_stage(
                ctx,
                "finalize",
                final_stage,
                "pipeline_completed",
                finalize_payload,
            )
        await asyncio.to_thread(
            self.container.db.append_audit_log,
            "system",
            "pipeline_run",
            target=ctx.project_id,
            detail={
                "job_id": ctx.job_id,
                "final_stage": final_stage.value,
                "dry_run": ctx.opts.dry_run,
                "credits_spent": tts_state.credits_spent,
            },
        )

        if not qa_passed and not ctx.opts.dry_run:
            qa_errors = [i.model_dump() for i in qa_critic_report.issues if i.severity == "ERROR"]
            raise PipelineExecutionError(
                "QA critic failed; refusing live export",
                status_code=422,
                code="qa_critic_failed",
                details={"issues": qa_errors, "error_count": qa_critic_report.error_count},
            )

        return PipelineRunResult(
            job_id=ctx.job_id,
            project_id=ctx.project_id,
            final_stage=final_stage,
            dry_run=ctx.opts.dry_run,
            qa_passed=qa_passed,
            blocks_total=len(preflight.blocks),
            blocks_cached=tts_state.blocks_cached,
            blocks_synthesized=tts_state.blocks_synthesized,
            credits_estimated=preflight.uncached_credits,
            credits_spent=tts_state.credits_spent,
            composition_graph=composition_graph,
            render_bundle=render_bundle,
            export_manifest=export_manifest,
            hook_errors=ctx.hook_errors,
            events=ctx.run_events,
        )

    async def run(
        self,
        project_id: str,
        options: PipelineRunOptions | None = None,
        *,
        synthesizer: Callable[..., Any] | None = None,
    ) -> PipelineRunResult:
        """Execute the full 9-contract modular pipeline with budget safety and CAS resume."""
        opts = options or PipelineRunOptions()
        job_id = (opts.job_id or "").strip() or f"job_{uuid.uuid4().hex[:12]}"
        if not _SAFE_JOB_ID_RE.match(job_id):
            raise PipelineExecutionError(
                f"Invalid job_id '{job_id}': must match ^[A-Za-z0-9_-]{{1,64}}$",
                status_code=422,
                code="invalid_job_id",
            )
        ctx = _RunContext(
            job_id=job_id,
            project_id=project_id,
            opts=opts,
            render_dir=self._resolve_render_dir(project_id, job_id),
        )
        preflight = await self._run_lint_and_preflight_phase(ctx)
        tts_state = await self._run_tts_phase(ctx, preflight, synthesizer=synthesizer)
        return await self._run_compose_render_qa_export_phase(ctx, preflight, tts_state)
