"""Modular 9-contract pipeline orchestrator with 2-phase credit safety, CAS resume, and SSE."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import re
import uuid
from collections import OrderedDict, deque
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from persiancraft.compositor.graph import resolve_effective_spec
from persiancraft.core.cas import build_semantic_audio_blocks
from persiancraft.core.container import StudioContainer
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
    ResolvedOverlayLayer,
    WordTimelineV1,
    WordTiming,
)
from persiancraft.core.governor import InsufficientResourcesError
from persiancraft.core.hooks import HookEvent
from persiancraft.core.ledger import CreditGovernorError, KillSwitchActiveError
from persiancraft.core.security import redact_secrets, redact_value
from persiancraft.providers.audio.master import resolve_effective_post_atempo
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
    if cleaned.startswith("pcm"):
        return "pcm"
    if cleaned.startswith("opus"):
        return "opus"
    if cleaned.startswith("mp3"):
        return "mp3"
    if cleaned.startswith("wav"):
        return "wav"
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

    if isinstance(raw, tuple):
        if len(raw) == 2:
            audio_b, align = raw
            return (
                bytes(audio_b),
                dict(align) if isinstance(align, dict) else {},
                default_credits,
                default_ext,
                {},
            )
        if len(raw) >= 3:
            audio_b, align, credits = raw[0], raw[1], raw[2]
            return (
                bytes(audio_b),
                dict(align) if isinstance(align, dict) else {},
                int(credits),
                default_ext,
                {},
            )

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
    accepts_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_var_kw:
        return fn(*args, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return fn(*args, **filtered)


def _is_safe_asset_ref(raw_ref: str) -> bool:
    if not raw_ref or not raw_ref.strip():
        return False
    lower = raw_ref.lower()
    if "\x00" in raw_ref or "\\" in raw_ref or "file://" in lower or lower.startswith("file:"):
        return False
    if raw_ref.startswith("/"):
        return False
    return ".." not in raw_ref.split("/")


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

    def _load_project_context(
        self, project_id: str
    ) -> tuple[ProjectSpecV1, BrandKitSpec | None, AdCampaignSpec | None]:
        row = self.container.db.get_project(project_id)
        if row is None:
            raise PipelineExecutionError(
                f"Project '{project_id}' not found",
                status_code=404,
                code="project_not_found",
            )
        spec = ProjectSpecV1.model_validate_json(row["spec_json"])

        brand_kit: BrandKitSpec | None = None
        if spec.project_meta.brand_kit_id:
            bk_row = self.container.db.get_brand_kit(spec.project_meta.brand_kit_id)
            if bk_row is not None:
                brand_kit = BrandKitSpec.model_validate_json(bk_row["spec_json"])

        ad_campaign: AdCampaignSpec | None = None
        if spec.project_meta.ad_campaign_id:
            ad_row = self.container.db.get_ad_campaign(spec.project_meta.ad_campaign_id)
            if ad_row is not None:
                ad_campaign = AdCampaignSpec.model_validate_json(ad_row["spec_json"])

        spec = resolve_effective_spec(spec, brand_kit)

        return spec, brand_kit, ad_campaign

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
                if not callable(validate_fn):
                    validations.append(
                        {
                            "valid": False,
                            "asset_ref": asset_ref,
                            "plugin_id": plugin.manifest.id,
                            "reason": "media_provider_missing_validate_asset",
                        }
                    )
                    continue
                result = validate_fn(asset_ref, meta)
                if not isinstance(result, dict):
                    validations.append(
                        {
                            "valid": False,
                            "asset_ref": asset_ref,
                            "plugin_id": plugin.manifest.id,
                            "reason": "media_provider_invalid_validation_result",
                        }
                    )
                    continue
                validations.append(result)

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
            if inspect.iscoroutinefunction(synthesizer):
                return await _call_with_supported_kwargs(
                    synthesizer,
                    block,
                    previous_request_ids=previous_request_ids,
                )
            res = await asyncio.to_thread(
                _call_with_supported_kwargs,
                synthesizer,
                block,
                previous_request_ids=previous_request_ids,
            )
            if inspect.isawaitable(res):
                res = await res
            return res

        synth_fn = getattr(voice_provider, "synthesize", None)
        if callable(synth_fn):
            if inspect.iscoroutinefunction(synth_fn):
                return await _call_with_supported_kwargs(
                    synth_fn,
                    block,
                    audio_config=spec.audio_config,
                    lang=spec.project_meta.lang,
                    api_key=self.container.settings.get_elevenlabs_api_key(),
                    previous_request_ids=previous_request_ids,
                )
            res = await asyncio.to_thread(
                _call_with_supported_kwargs,
                synth_fn,
                block,
                audio_config=spec.audio_config,
                lang=spec.project_meta.lang,
                api_key=self.container.settings.get_elevenlabs_api_key(),
                previous_request_ids=previous_request_ids,
            )
            if inspect.isawaitable(res):
                res = await res
            return res

        raise PipelineExecutionError(
            f"Active voice plugin '{voice_provider.manifest.id}' does not expose live synthesis "
            "and no synthesizer callable was provided",
            status_code=400,
            code="voice_synthesis_unavailable",
        )

    async def _process_audio_block(
        self,
        *,
        job_id: str,
        project_id: str,
        block: AudioBlockSpec,
        spec: ProjectSpecV1,
        opts: PipelineRunOptions,
        voice_provider: Any,
        default_ext: str,
        synthesizer: Callable[..., Any] | None,
        run_events: list[dict[str, Any]],
        hook_errors: list[dict[str, Any]],
        previous_request_ids: list[str] | None = None,
    ) -> tuple[dict[str, Any], bool, int]:
        """Process one audio block under a per-cache_key lock to prevent concurrent double-spend."""
        step_key = f"audio_block_{block.block_index}"

        async with self._get_cache_key_lock(block.cache_key):
            cas_entry = await asyncio.to_thread(self.container.cas.get_entry, block.cache_key)
            is_cas_hit = (
                cas_entry is not None
                and str(cas_entry.get("key", "")) == block.cache_key
            )

            if is_cas_hit and cas_entry is not None:
                if block.is_hook_block and not cas_entry.get("pinned"):
                    await asyncio.to_thread(self.container.cas.set_pinned, block.cache_key, True)
                audio_path_str = str(cas_entry["audio_path"])
                alignment_data = cas_entry["alignment"]
                cached_meta = cas_entry.get("meta")
                cached_req_id = (
                    str(cached_meta.get("request_id") or "").strip()
                    if isinstance(cached_meta, dict)
                    else ""
                )

                await self._persist_step_async(
                    job_id,
                    step_key,
                    JobStage.CAS_HIT,
                    {
                        "block_index": block.block_index,
                        "is_hook_block": block.is_hook_block,
                        "cache_key": block.cache_key,
                        "credits_spent": 0,
                        "audio_path": audio_path_str,
                    },
                )
                self._record_event(
                    job_id,
                    "audio_block_cas_hit",
                    stage=JobStage.CAS_HIT.value,
                    run_events=run_events,
                    block_index=block.block_index,
                    cache_key=block.cache_key,
                    credits_spent=0,
                )
                hit_artifact: dict[str, Any] = {
                    "block_index": block.block_index,
                    "is_hook_block": block.is_hook_block,
                    "beat_ids": block.beat_ids,
                    "cache_key": block.cache_key,
                    "status": JobStage.CAS_HIT.value,
                    "credits_spent": 0,
                    "audio_path": audio_path_str,
                    "alignment": alignment_data,
                }
                if cached_req_id:
                    hit_artifact["request_id"] = cached_req_id
                return hit_artifact, True, 0

            if opts.dry_run:
                await self._persist_step_async(
                    job_id,
                    step_key,
                    JobStage.PREVIEW_LOCAL,
                    {
                        "block_index": block.block_index,
                        "is_hook_block": block.is_hook_block,
                        "cache_key": block.cache_key,
                        "dry_run": True,
                        "credits_spent": 0,
                    },
                )
                self._record_event(
                    job_id,
                    "audio_block_dry_run",
                    stage=JobStage.PREVIEW_LOCAL.value,
                    run_events=run_events,
                    block_index=block.block_index,
                    cache_key=block.cache_key,
                    credits_spent=0,
                )
                return (
                    {
                        "block_index": block.block_index,
                        "is_hook_block": block.is_hook_block,
                        "beat_ids": block.beat_ids,
                        "cache_key": block.cache_key,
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
                await self._persist_step_async(
                    job_id,
                    step_key,
                    JobStage.FAILED,
                    {
                        "block_index": block.block_index,
                        "cache_key": block.cache_key,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    },
                )
                self._record_event(
                    job_id,
                    "credit_governor_rejected",
                    stage=JobStage.FAILED.value,
                    run_events=run_events,
                    block_index=block.block_index,
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
                raise exc

            if synthesizer is None and not callable(getattr(voice_provider, "synthesize", None)):
                await self._persist_step_async(
                    job_id,
                    step_key,
                    JobStage.FAILED,
                    {
                        "block_index": block.block_index,
                        "cache_key": block.cache_key,
                        "code": "voice_synthesis_unavailable",
                    },
                )
                self._record_event(
                    job_id,
                    "audio_block_failed",
                    stage=JobStage.FAILED.value,
                    run_events=run_events,
                    block_index=block.block_index,
                    code="voice_synthesis_unavailable",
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
                promo_mult=opts.promo_mult,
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
                active_stack.enter_context(self.container.ledger.track_active_job(job_id))
                try:
                    reserve_task = asyncio.create_task(
                        asyncio.to_thread(
                            self.container.ledger.reserve,
                            project_id=project_id,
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
                        await self._persist_step_async(
                            job_id,
                            step_key,
                            JobStage.FAILED,
                            {
                                "block_index": block.block_index,
                                "cache_key": block.cache_key,
                                "error_type": type(exc).__name__,
                                "error": str(exc),
                            },
                        )
                        self._record_event(
                            job_id,
                            "credit_governor_rejected",
                            stage=JobStage.FAILED.value,
                            run_events=run_events,
                            block_index=block.block_index,
                            error_type=type(exc).__name__,
                            error=str(exc),
                        )
                        raise

                    active_stack.enter_context(
                        self.container.ledger.track_active_job(reservation_id)
                    )

                    await self._persist_step_async(
                        job_id,
                        step_key,
                        JobStage.BUDGET_RESERVED,
                        {
                            "block_index": block.block_index,
                            "cache_key": block.cache_key,
                            "reservation_id": reservation_id,
                            "est_credits": block_est,
                        },
                    )
                    self._record_event(
                        job_id,
                        "audio_block_budget_reserved",
                        stage=JobStage.BUDGET_RESERVED.value,
                        run_events=run_events,
                        block_index=block.block_index,
                        reservation_id=reservation_id,
                        est_credits=block_est,
                    )

                    await self._persist_step_async(
                        job_id,
                        step_key,
                        JobStage.CALLING_CLOUD,
                        {
                            "block_index": block.block_index,
                            "cache_key": block.cache_key,
                            "reservation_id": reservation_id,
                            "provider": voice_provider.manifest.id,
                        },
                    )
                    self._record_event(
                        job_id,
                        "audio_block_calling_cloud",
                        stage=JobStage.CALLING_CLOUD.value,
                        run_events=run_events,
                        block_index=block.block_index,
                        provider=voice_provider.manifest.id,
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
                            raw_output,
                            default_credits=block_est,
                            default_ext=default_ext,
                        )
                    )

                    put_task = asyncio.create_task(
                        asyncio.to_thread(
                            self.container.cas.put_atomic,
                            key=block.cache_key,
                            audio_bytes=audio_bytes,
                            alignment_dict=alignment_dict,
                            meta_dict={
                                "project_id": project_id,
                                "job_id": job_id,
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
                    await self._persist_step_async(
                        job_id,
                        step_key,
                        JobStage.FAILED,
                        {
                            "block_index": block.block_index,
                            "cache_key": block.cache_key,
                            "reservation_id": reservation_id,
                            "error_type": type(exc).__name__,
                            "error": str(exc),
                        },
                    )
                    self._record_event(
                        job_id,
                        "audio_block_failed",
                        stage=JobStage.FAILED.value,
                        run_events=run_events,
                        block_index=block.block_index,
                        reservation_id=reservation_id,
                        error_type=type(exc).__name__,
                        error=str(exc),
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
            await self._persist_step_async(
                job_id,
                step_key,
                JobStage.CAS_COMMITTED,
                {
                    "block_index": block.block_index,
                    "is_hook_block": block.is_hook_block,
                    "cache_key": block.cache_key,
                    "reservation_id": reservation_id,
                    "actual_credits": actual_credits,
                    "audio_path": audio_path_str,
                },
            )
            self._record_event(
                job_id,
                "audio_block_cas_committed",
                stage=JobStage.CAS_COMMITTED.value,
                run_events=run_events,
                block_index=block.block_index,
                cache_key=block.cache_key,
                actual_credits=actual_credits,
            )

            after_audio_payload, errs = await self.container.hooks.emit(
                HookEvent.AFTER_AUDIO_COMMIT,
                {
                    "job_id": job_id,
                    "project_id": project_id,
                    "block_index": block.block_index,
                    "is_hook_block": block.is_hook_block,
                    "cache_key": block.cache_key,
                    "audio_path": audio_path_str,
                    "actual_credits": actual_credits,
                },
            )
            hook_errors.extend(redact_value(errs))
            self._record_event(
                job_id,
                f"hook.{HookEvent.AFTER_AUDIO_COMMIT.value}",
                stage=JobStage.CAS_COMMITTED.value,
                run_events=run_events,
                hook_event=HookEvent.AFTER_AUDIO_COMMIT.value,
                payload=after_audio_payload,
            )

            committed_artifact: dict[str, Any] = {
                "block_index": block.block_index,
                "is_hook_block": block.is_hook_block,
                "beat_ids": block.beat_ids,
                "cache_key": block.cache_key,
                "status": JobStage.CAS_COMMITTED.value,
                "credits_spent": actual_credits,
                "audio_path": audio_path_str,
                "alignment": alignment_dict,
            }
            req_id = str(extra_meta.get("request_id") or "").strip()
            if req_id:
                committed_artifact["request_id"] = req_id
            return committed_artifact, False, actual_credits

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
        render_dir = self._resolve_render_dir(project_id, job_id)

        run_events: list[dict[str, Any]] = []
        hook_errors: list[dict[str, Any]] = []

        # 1. Load project + BrandKit + AdCampaign from SQLite WAL (with BrandKit defaults).
        spec, brand_kit, ad_campaign = await asyncio.to_thread(
            self._load_project_context, project_id
        )

        self._record_event(
            job_id,
            "pipeline_started",
            stage=JobStage.DRAFT.value,
            run_events=run_events,
            project_id=project_id,
            dry_run=opts.dry_run,
            expected_max_credits=opts.expected_max_credits,
        )

        # 2. Emit BEFORE_SCRIPT_LOCK -> run ProjectLinter.lint -> fail fast before any spend.
        before_lock_payload, errs = await self.container.hooks.emit(
            HookEvent.BEFORE_SCRIPT_LOCK,
            {
                "job_id": job_id,
                "project_id": project_id,
                "dry_run": opts.dry_run,
                "beat_count": len(spec.beats),
                "title": spec.project_meta.title,
            },
        )
        hook_errors.extend(redact_value(errs))
        self._record_event(
            job_id,
            f"hook.{HookEvent.BEFORE_SCRIPT_LOCK.value}",
            stage=JobStage.DRAFT.value,
            run_events=run_events,
            hook_event=HookEvent.BEFORE_SCRIPT_LOCK.value,
            payload=before_lock_payload,
        )

        linter_report = await asyncio.to_thread(
            self.container.linter.lint,
            spec,
            brand_kit=brand_kit,
            ad_campaign=ad_campaign,
            safe_zones_path=self.container.safe_zones_path(),
        )
        if not linter_report.passed:
            error_issues = [i for i in linter_report.issues if i.severity == "ERROR"]
            error_rules = [i.rule_id for i in error_issues]
            await self._persist_step_async(
                job_id,
                "script_lock",
                JobStage.FAILED,
                {
                    "reason": "linter_failed",
                    "error_rules": error_rules,
                    "error_count": linter_report.error_count,
                },
            )
            self._record_event(
                job_id,
                "script_lock_failed",
                stage=JobStage.FAILED.value,
                run_events=run_events,
                error_rules=error_rules,
                error_count=linter_report.error_count,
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

        await self._persist_step_async(
            job_id,
            "script_lock",
            JobStage.SCRIPT_LOCKED,
            {
                "qa_passed": True,
                "warn_count": linter_report.warn_count,
                "rules_evaluated": linter_report.metrics.get("rules_evaluated", 16),
            },
        )
        self._record_event(
            job_id,
            "script_locked",
            stage=JobStage.SCRIPT_LOCKED.value,
            run_events=run_events,
            warn_count=linter_report.warn_count,
        )

        # 3. Reconcile stale reservations -> build semantic audio blocks -> check CAS -> pre-flight.
        await asyncio.to_thread(self.container.ledger.reconcile_stale_reservations)
        run_model_id = (spec.audio_config.model_id or "").strip()
        stitching_eligible = bool(opts.stitch_prosody and supports_request_stitching(run_model_id))
        blocks = await asyncio.to_thread(
            build_semantic_audio_blocks,
            spec,
            stitch_body_context=stitching_eligible,
        )
        cached_keys = await asyncio.to_thread(
            lambda: {b.cache_key for b in blocks if self.container.cas.has(b.cache_key)}
        )
        preflight = await asyncio.to_thread(
            self.container.ledger.estimate_project_preflight,
            blocks,
            cached_keys,
            promo_mult=opts.promo_mult,
            project_id=project_id,
        )
        uncached_credits = int(preflight["total_estimated_credits"])

        # 4. Enforce Zero Autonomous Spend Guard & preflight feasibility BEFORE any spend.
        if not opts.dry_run and uncached_credits > opts.expected_max_credits:
            msg = (
                f"Estimated credits ({uncached_credits}) exceed operator "
                f"expected_max_credits ({opts.expected_max_credits})"
            )
            await self._persist_step_async(
                job_id,
                "budget_guard",
                JobStage.FAILED,
                {
                    "reason": "expected_max_credits_exceeded",
                    "credits_estimated": uncached_credits,
                    "expected_max_credits": opts.expected_max_credits,
                },
            )
            self._record_event(
                job_id,
                "budget_guard_rejected",
                stage=JobStage.FAILED.value,
                run_events=run_events,
                credits_estimated=uncached_credits,
                expected_max_credits=opts.expected_max_credits,
            )
            raise PipelineExecutionError(
                msg,
                status_code=409,
                code="expected_max_credits_exceeded",
                details={
                    "credits_estimated": uncached_credits,
                    "expected_max_credits": opts.expected_max_credits,
                },
            )

        if not opts.dry_run and not preflight["can_proceed"]:
            reasons = list(preflight.get("reasons") or [])
            if preflight.get("kill_switch_active") and preflight.get("uncached_count", 0) > 0:
                exc_ks = KillSwitchActiveError(
                    "Synthesis kill-switch is active; refusing to reserve credits"
                )
                await self._persist_step_async(
                    job_id,
                    "preflight",
                    JobStage.FAILED,
                    {
                        "reason": "kill_switch_active",
                        "reasons": reasons,
                    },
                )
                self._record_event(
                    job_id,
                    "credit_governor_rejected",
                    stage=JobStage.FAILED.value,
                    run_events=run_events,
                    error_type=type(exc_ks).__name__,
                    error=str(exc_ks),
                )
                raise exc_ks
            msg = f"Preflight rejected: {'; '.join(reasons) or 'quota cap exceeded'}"
            await self._persist_step_async(
                job_id,
                "preflight",
                JobStage.FAILED,
                {
                    "reason": "preflight_rejected",
                    "reasons": reasons,
                },
            )
            self._record_event(
                job_id,
                "preflight_rejected",
                stage=JobStage.FAILED.value,
                run_events=run_events,
                reasons=reasons,
            )
            raise PipelineExecutionError(
                msg,
                status_code=409,
                code="preflight_rejected",
                details={"reasons": reasons},
            )

        # Contract 4 (pre-TTS): Validate media assets BEFORE paid cloud TTS so invalid media
        # can never burn ElevenLabs credits.
        media_plugins_used, media_validations = await asyncio.to_thread(
            self._validate_media_assets, spec
        )
        invalid_media = [item for item in media_validations if item.get("valid") is False]
        if invalid_media:
            await self._persist_step_async(
                job_id,
                "media_ready",
                JobStage.FAILED,
                {
                    "reason": "media_validation_failed",
                    "invalid_count": len(invalid_media),
                    "invalid_assets": invalid_media,
                },
            )
            self._record_event(
                job_id,
                "media_validation_failed",
                stage=JobStage.FAILED.value,
                run_events=run_events,
                invalid_count=len(invalid_media),
            )
            raise PipelineExecutionError(
                f"Media asset validation failed for {len(invalid_media)} asset(s)",
                status_code=422,
                code="media_validation_failed",
                details={"invalid_assets": invalid_media},
            )

        await self._persist_step_async(
            job_id,
            "media_ready",
            JobStage.MEDIA_READY,
            {
                "media_plugins": media_plugins_used,
                "validated_assets": len(media_validations),
            },
        )
        self._record_event(
            job_id,
            "media_ready",
            stage=JobStage.MEDIA_READY.value,
            run_events=run_events,
            validated_assets=len(media_validations),
        )

        # 5. Emit BEFORE_TTS_SPEND hook and process every semantic audio block.
        before_tts_payload, errs = await self.container.hooks.emit(
            HookEvent.BEFORE_TTS_SPEND,
            {
                "job_id": job_id,
                "project_id": project_id,
                "dry_run": opts.dry_run,
                "blocks_total": len(blocks),
                "blocks_cached": len(cached_keys),
                "credits_estimated": uncached_credits,
                "expected_max_credits": opts.expected_max_credits,
            },
        )
        hook_errors.extend(redact_value(errs))
        self._record_event(
            job_id,
            f"hook.{HookEvent.BEFORE_TTS_SPEND.value}",
            stage=JobStage.SCRIPT_LOCKED.value,
            run_events=run_events,
            hook_event=HookEvent.BEFORE_TTS_SPEND.value,
            payload=before_tts_payload,
        )

        voice_provider = self._resolve_voice_provider(spec.audio_config.voice_provider)
        default_ext = _sanitize_cas_ext(str(spec.extensions.get("output_format", "flac")))

        blocks_cached = 0
        blocks_synthesized = 0
        credits_spent = 0
        block_artifacts: list[dict[str, Any]] = []

        use_parallel_tts = (not opts.dry_run) and (not stitching_eligible)

        if use_parallel_tts:
            tasks = [
                asyncio.create_task(
                    self._process_audio_block(
                        job_id=job_id,
                        project_id=project_id,
                        block=block,
                        spec=spec,
                        opts=opts,
                        voice_provider=voice_provider,
                        default_ext=default_ext,
                        synthesizer=synthesizer,
                        run_events=run_events,
                        hook_errors=hook_errors,
                        previous_request_ids=None,
                    )
                )
                for block in blocks
            ]
            try:
                parallel_results = await asyncio.gather(*tasks)
            except BaseException:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                raise

            for artifact, was_cached, block_spent in parallel_results:
                block_artifacts.append(artifact)
                if was_cached:
                    blocks_cached += 1
                elif not opts.dry_run:
                    blocks_synthesized += 1
                    credits_spent += block_spent
        else:
            body_request_ids: list[str] = []
            for block in blocks:
                if (
                    not opts.dry_run
                    and stitching_eligible
                    and not block.is_hook_block
                    and body_request_ids
                ):
                    prev_ids: list[str] | None = list(body_request_ids[-3:])
                else:
                    prev_ids = None

                artifact, was_cached, block_spent = await self._process_audio_block(
                    job_id=job_id,
                    project_id=project_id,
                    block=block,
                    spec=spec,
                    opts=opts,
                    voice_provider=voice_provider,
                    default_ext=default_ext,
                    synthesizer=synthesizer,
                    run_events=run_events,
                    hook_errors=hook_errors,
                    previous_request_ids=prev_ids,
                )
                block_artifacts.append(artifact)
                if was_cached:
                    blocks_cached += 1
                elif not opts.dry_run:
                    blocks_synthesized += 1
                    credits_spent += block_spent

                # Keep Hook block strictly isolated; chain Body request_ids only.
                if stitching_eligible and not block.is_hook_block:
                    block_req_id = str(artifact.get("request_id") or "").strip()
                    if block_req_id:
                        body_request_ids.append(block_req_id)

        # 6. Emit BEFORE_COMPOSE_LAYERS with dynamic extra_overlays -> compile -> AFTER
        # outside the single-heavy-stage lock so hooks never block heavy workers.
        before_compose_payload, errs = await self.container.hooks.emit(
            HookEvent.BEFORE_COMPOSE_LAYERS,
            {
                "job_id": job_id,
                "project_id": project_id,
                "brand_kit_id": spec.project_meta.brand_kit_id,
                "ad_campaign_id": spec.project_meta.ad_campaign_id,
                "extra_overlays": [],
            },
        )
        hook_errors.extend(redact_value(errs))
        self._record_event(
            job_id,
            f"hook.{HookEvent.BEFORE_COMPOSE_LAYERS.value}",
            stage=JobStage.MEDIA_READY.value,
            run_events=run_events,
            hook_event=HookEvent.BEFORE_COMPOSE_LAYERS.value,
            payload=before_compose_payload,
        )

        raw_extra_overlays = before_compose_payload.get("extra_overlays") or []
        injected_overlays: list[OverlayLayerSpec] = []
        if isinstance(raw_extra_overlays, list):
            for item in raw_extra_overlays:
                if isinstance(item, OverlayLayerSpec):
                    injected_overlays.append(item)
                elif isinstance(item, dict):
                    injected_overlays.append(OverlayLayerSpec.model_validate(item))

        effective_spec = spec.model_copy(
            update={
                "custom_overlays": [*spec.custom_overlays, *injected_overlays],
                "project_meta": spec.project_meta.model_copy(
                    update={
                        "clean_plate_export": (
                            spec.project_meta.clean_plate_export or opts.include_clean_plate
                        )
                    }
                ),
            }
        )

        composition_graph = await asyncio.to_thread(
            self.container.compositor.compile,
            effective_spec,
            brand_kit=brand_kit,
            ad_campaign=ad_campaign,
            safe_zones_path=self.container.safe_zones_path(),
        )

        after_compose_payload, errs = await self.container.hooks.emit(
            HookEvent.AFTER_COMPOSE_LAYERS,
            {
                "job_id": job_id,
                "project_id": project_id,
                "layer_count": len(composition_graph.layers),
                "auto_paid_placement_triggered": (
                    composition_graph.auto_paid_placement_triggered
                ),
                "injected_overlay_count": len(injected_overlays),
            },
        )
        hook_errors.extend(redact_value(errs))
        self._record_event(
            job_id,
            f"hook.{HookEvent.AFTER_COMPOSE_LAYERS.value}",
            stage=JobStage.MEDIA_READY.value,
            run_events=run_events,
            hook_event=HookEvent.AFTER_COMPOSE_LAYERS.value,
            payload=after_compose_payload,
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
        async with self._maybe_heavy_lock(dry_run=opts.dry_run):
            # Contract 3: Multi-block Alignment (WordTimelineV1 across EVERY block)
            aligner_plugin: Any = self.container.registry.resolve(PluginKind.ALIGNER)
            word_timeline = await asyncio.to_thread(
                self._align_all_blocks,
                project_id,
                spec,
                block_artifacts,
                aligner_plugin,
            )
            await self._persist_step_async(
                job_id,
                "align",
                JobStage.ALIGNED,
                {
                    "aligner_id": aligner_plugin.manifest.id,
                    "word_count": len(word_timeline.words),
                    "total_duration_ms": word_timeline.total_duration_ms,
                },
            )
            self._record_event(
                job_id,
                "aligned",
                stage=JobStage.ALIGNED.value,
                run_events=run_events,
                aligner_id=aligner_plugin.manifest.id,
                word_count=len(word_timeline.words),
            )

            # 7. Resolve AUDIO_MASTER, RENDER, QA_CRITIC & EXPORT plugins.
            audio_master_plugin: Any = self.container.registry.resolve(PluginKind.AUDIO_MASTER)
            audio_filtergraph: list[str] = await asyncio.to_thread(
                _call_with_supported_kwargs,
                audio_master_plugin.build_master_filtergraph,
                effective_spec,
                ad_duck_windows=composition_graph.audio_duck_windows,
            )

            master_audio_path = render_dir / "master_audio.m4a"
            output_video_path = render_dir / f"{project_id}.mp4"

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

            chrome_sandbox_flags: list[str] = []
            build_chrome_flags = getattr(render_plugin, "build_chrome_sandbox_flags", None)
            if callable(build_chrome_flags):
                chrome_sandbox_flags = list(
                    build_chrome_flags(render_port=self.container.settings.port)
                )

            hook_ab_plan: dict[str, Any] | None = None
            if opts.include_hook_ab:
                hook_mp4 = render_dir / "hook_variant.mp4"
                body_mp4 = render_dir / "body_shared.mp4"
                spliced_mp4 = render_dir / f"{project_id}.hook_ab.mp4"
                concat_path = render_dir / "hook_ab.concat.txt"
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
                            hook_mp4,
                            body_mp4,
                            spliced_mp4,
                            concat_list_path=concat_path,
                        )
                        if callable(splice_fn)
                        else []
                    ),
                }

            qa_plugin: Any = self.container.registry.resolve(PluginKind.QA_CRITIC)
            qa_critic_report = await asyncio.to_thread(
                qa_plugin.evaluate, effective_spec, composition_graph
            )
            qa_passed = bool(linter_report.passed and qa_critic_report.passed)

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

            render_bundle: dict[str, Any] = {
                "schema_version": "1.0",
                "job_id": job_id,
                "project_id": project_id,
                "dry_run": opts.dry_run,
                "composition_graph": composition_graph.model_dump(),
                "timeline": timeline_dump,
                "word_timeline": timeline_dump,
                "audio_path": str(master_audio_path),
                "assets": assets_map,
                "canvas": {
                    "width": composition_graph.width,
                    "height": composition_graph.height,
                    "fps": composition_graph.fps,
                    "total_duration_ms": composition_graph.total_duration_ms,
                    "total_frames": total_frames,
                    "safe_zone_profile": composition_graph.safe_zone_profile,
                    "safe_area": composition_graph.safe_area.model_dump(),
                },
                "lang": effective_spec.project_meta.lang,
                "style_pack_id": effective_spec.project_meta.style_pack_id,
                "typography_pack_id": effective_spec.project_meta.typography_pack_id,
                "beats": [b.model_dump() for b in effective_spec.beats],
                "audio_blocks": block_artifacts,
                "overlay_descriptors": overlay_descriptors,
                "audio_master_filtergraph": audio_filtergraph,
                "audio_duck_windows": composition_graph.audio_duck_windows,
                "ffmpeg_args": ffmpeg_args,
                "chrome_sandbox_flags": chrome_sandbox_flags,
                "output_paths": {
                    "audio_master": str(master_audio_path),
                    "video_mp4": str(output_video_path),
                    "clean_plate_mp4": (
                        str(render_dir / f"{project_id}.clean_plate.mp4")
                        if effective_spec.project_meta.clean_plate_export
                        else None
                    ),
                },
                "hook_ab_plan": hook_ab_plan,
                "media_validations": media_validations,
                "director_handoff": director_handoff,
                "qa": {
                    "linter": linter_report.model_dump(),
                    "critic": qa_critic_report.model_dump(),
                },
                "plugins": {
                    "director": director_plugin.manifest.id,
                    "voice": voice_provider.manifest.id,
                    "aligner": aligner_plugin.manifest.id,
                    "media": media_plugins_used,
                    "overlay": sorted({str(d["plugin_id"]) for d in overlay_descriptors}),
                    "audio_master": audio_master_plugin.manifest.id,
                    "render": render_plugin.manifest.id,
                    "qa_critic": qa_plugin.manifest.id,
                    "export": export_plugin.manifest.id,
                },
            }

        # 8. Emit BEFORE_RENDER, AFTER_RENDER, BEFORE_EXPORT hooks and finalize stage.
        before_render_payload, errs = await self.container.hooks.emit(
            HookEvent.BEFORE_RENDER,
            {
                "job_id": job_id,
                "project_id": project_id,
                "dry_run": opts.dry_run,
                "total_frames": total_frames,
                "overlay_count": len(overlay_descriptors),
            },
        )
        hook_errors.extend(redact_value(errs))
        self._record_event(
            job_id,
            f"hook.{HookEvent.BEFORE_RENDER.value}",
            stage=JobStage.MEDIA_READY.value,
            run_events=run_events,
            hook_event=HookEvent.BEFORE_RENDER.value,
            payload=before_render_payload,
        )

        await self._persist_step_async(
            job_id,
            "render",
            JobStage.RENDERED,
            {
                "render_plugin": render_plugin.manifest.id,
                "total_frames": total_frames,
                "dry_run": opts.dry_run,
            },
        )
        self._record_event(
            job_id,
            "rendered",
            stage=JobStage.RENDERED.value,
            run_events=run_events,
            render_plugin=render_plugin.manifest.id,
            total_frames=total_frames,
        )

        await self._persist_step_async(
            job_id,
            "master",
            JobStage.MASTERED,
            {
                "audio_master_plugin": audio_master_plugin.manifest.id,
                "filter_count": len(audio_filtergraph),
            },
        )
        self._record_event(
            job_id,
            "mastered",
            stage=JobStage.MASTERED.value,
            run_events=run_events,
            audio_master_plugin=audio_master_plugin.manifest.id,
        )

        after_render_payload, errs = await self.container.hooks.emit(
            HookEvent.AFTER_RENDER,
            {
                "job_id": job_id,
                "project_id": project_id,
                "dry_run": opts.dry_run,
                "output_video": str(output_video_path),
            },
        )
        hook_errors.extend(redact_value(errs))
        self._record_event(
            job_id,
            f"hook.{HookEvent.AFTER_RENDER.value}",
            stage=JobStage.MASTERED.value,
            run_events=run_events,
            hook_event=HookEvent.AFTER_RENDER.value,
            payload=after_render_payload,
        )

        before_export_payload, errs = await self.container.hooks.emit(
            HookEvent.BEFORE_EXPORT,
            {
                "job_id": job_id,
                "project_id": project_id,
                "dry_run": opts.dry_run,
                "clean_plate_export": effective_spec.project_meta.clean_plate_export,
                "export_plugin": export_plugin.manifest.id,
            },
        )
        hook_errors.extend(redact_value(errs))
        self._record_event(
            job_id,
            f"hook.{HookEvent.BEFORE_EXPORT.value}",
            stage=JobStage.MASTERED.value,
            run_events=run_events,
            hook_event=HookEvent.BEFORE_EXPORT.value,
            payload=before_export_payload,
        )

        if not qa_passed:
            final_stage = JobStage.FAILED
        elif opts.dry_run:
            final_stage = JobStage.QA_PASS
        else:
            final_stage = JobStage.EXPORTED

        await self._persist_step_async(
            job_id,
            "finalize",
            final_stage,
            {
                "dry_run": opts.dry_run,
                "qa_passed": qa_passed,
                "blocks_total": len(blocks),
                "blocks_cached": blocks_cached,
                "blocks_synthesized": blocks_synthesized,
                "credits_estimated": uncached_credits,
                "credits_spent": credits_spent,
            },
        )
        self._record_event(
            job_id,
            "pipeline_completed",
            stage=final_stage.value,
            run_events=run_events,
            qa_passed=qa_passed,
            blocks_total=len(blocks),
            blocks_cached=blocks_cached,
            blocks_synthesized=blocks_synthesized,
            credits_estimated=uncached_credits,
            credits_spent=credits_spent,
        )

        await asyncio.to_thread(
            self.container.db.append_audit_log,
            "system",
            "pipeline_run",
            target=project_id,
            detail={
                "job_id": job_id,
                "final_stage": final_stage.value,
                "dry_run": opts.dry_run,
                "credits_spent": credits_spent,
            },
        )

        if not qa_passed and not opts.dry_run:
            qa_errors = [i.model_dump() for i in qa_critic_report.issues if i.severity == "ERROR"]
            raise PipelineExecutionError(
                "QA critic failed; refusing live export",
                status_code=422,
                code="qa_critic_failed",
                details={"issues": qa_errors, "error_count": qa_critic_report.error_count},
            )

        return PipelineRunResult(
            job_id=job_id,
            project_id=project_id,
            final_stage=final_stage,
            dry_run=opts.dry_run,
            qa_passed=qa_passed,
            blocks_total=len(blocks),
            blocks_cached=blocks_cached,
            blocks_synthesized=blocks_synthesized,
            credits_estimated=uncached_credits,
            credits_spent=credits_spent,
            composition_graph=composition_graph,
            render_bundle=render_bundle,
            export_manifest=export_manifest,
            hook_errors=hook_errors,
            events=run_events,
        )
