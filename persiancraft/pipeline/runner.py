"""Modular 9-contract pipeline orchestrator with 2-phase credit safety, CAS resume, and SSE."""

from __future__ import annotations

import contextlib
import inspect
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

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
)
from persiancraft.core.hooks import HookEvent
from persiancraft.core.ledger import CreditGovernorError
from persiancraft.core.plugins import PluginNotFoundError
from persiancraft.core.security import redact_secrets

_SPONSOR_OVERLAY_TYPES: frozenset[OverlayLayerType] = frozenset(
    {
        OverlayLayerType.SPONSOR_BANNER,
        OverlayLayerType.MIDROLL_AD,
        OverlayLayerType.PREROLL_AD,
        OverlayLayerType.QR_PROMO,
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
    job_id: str | None = None
    include_clean_plate: bool = False
    include_hook_ab: bool = False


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


def redact_value(value: Any) -> Any:
    """Recursively scrub secrets from strings, lists, tuples, and dictionaries."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        return {redact_secrets(str(k)): redact_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_value(item) for item in value]
    if isinstance(value, Path):
        return redact_secrets(str(value))
    if isinstance(value, BaseModel):
        return redact_value(value.model_dump(mode="json"))
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact_secrets(str(value))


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
    return "flac"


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
        credits_val = raw.get("actual_credits", default_credits)
        ext_val = _sanitize_cas_ext(str(raw.get("ext", default_ext)))
        meta_val = raw.get("meta")
        meta_dict = dict(meta_val) if isinstance(meta_val, dict) else {}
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


class ModularPipelineRunner:
    """End-to-end 9-contract pipeline orchestrator with HookBus, CAS, and redacted SSE history."""

    def __init__(self, container: StudioContainer) -> None:
        self.container = container
        self._job_events: dict[str, list[dict[str, Any]]] = {}

    def get_job_events(self, job_id: str) -> list[dict[str, Any]]:
        """Return a copy of all redacted events recorded for `job_id` for SSE replay."""
        return [dict(ev) for ev in self._job_events.get(job_id, [])]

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
        self._job_events.setdefault(job_id, []).append(safe_event)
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

        return spec, brand_kit, ad_campaign

    def _resolve_voice_provider(self, preferred_id: str | None) -> Any:
        if preferred_id:
            try:
                return self.container.registry.resolve(PluginKind.VOICE, preferred_id=preferred_id)
            except (PluginNotFoundError, ValueError):
                pass
        return self.container.registry.resolve(PluginKind.VOICE)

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
            if plugin is not None and layer.layer_type.value in plugin.supported_layer_types():
                return plugin

        for plugin in overlay_chain:
            if layer.layer_type.value in plugin.supported_layer_types():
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
                validations.append(plugin.validate_asset(asset_ref, meta))

        return sorted(used_ids), validations

    async def _invoke_synthesizer(
        self,
        block: AudioBlockSpec,
        spec: ProjectSpecV1,
        voice_provider: Any,
        synthesizer: Callable[[AudioBlockSpec], Any] | None,
    ) -> Any:
        if synthesizer is not None:
            res = synthesizer(block)
            if inspect.isawaitable(res):
                res = await res
            return res

        synth_fn = getattr(voice_provider, "synthesize", None)
        if callable(synth_fn):
            res = _call_with_supported_kwargs(
                synth_fn,
                block,
                audio_config=spec.audio_config,
                lang=spec.project_meta.lang,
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

    async def run(
        self,
        project_id: str,
        options: PipelineRunOptions | None = None,
        *,
        synthesizer: Callable[[AudioBlockSpec], Any] | None = None,
    ) -> PipelineRunResult:
        """Execute the full 9-contract modular pipeline with budget safety and CAS resume."""
        opts = options or PipelineRunOptions()
        job_id = (opts.job_id or "").strip() or f"job_{uuid.uuid4().hex[:12]}"
        run_events: list[dict[str, Any]] = []
        hook_errors: list[dict[str, Any]] = []

        # 1. Load project + BrandKit + AdCampaign from SQLite WAL.
        spec, brand_kit, ad_campaign = self._load_project_context(project_id)
        existing_steps = {
            str(s["step_key"]): s for s in self.container.db.get_job_steps(job_id)
        }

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

        linter_report = self.container.linter.lint(
            spec,
            brand_kit=brand_kit,
            ad_campaign=ad_campaign,
            safe_zones_path=self.container.safe_zones_path(),
        )
        if not linter_report.passed:
            error_issues = [i for i in linter_report.issues if i.severity == "ERROR"]
            error_rules = [i.rule_id for i in error_issues]
            self._persist_step(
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

        self._persist_step(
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

        # 3. Build semantic audio blocks + check CAS + compute pre-flight estimate.
        blocks = build_semantic_audio_blocks(spec)
        cached_keys = {b.cache_key for b in blocks if self.container.cas.has(b.cache_key)}
        preflight = self.container.ledger.estimate_project_preflight(
            blocks,
            cached_keys,
            promo_mult=opts.promo_mult,
        )
        uncached_credits = int(preflight["total_estimated_credits"])

        # 4. Enforce Zero Autonomous Spend Guard.
        if not opts.dry_run and uncached_credits > opts.expected_max_credits:
            msg = (
                f"Estimated credits ({uncached_credits}) exceed operator "
                f"expected_max_credits ({opts.expected_max_credits})"
            )
            self._persist_step(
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

        for block in blocks:
            step_key = f"audio_block_{block.block_index}"
            prev_step = existing_steps.get(step_key)
            already_committed = (
                prev_step is not None
                and str(prev_step.get("stage")) == JobStage.CAS_COMMITTED.value
            )
            in_cas = self.container.cas.has(block.cache_key)

            if already_committed or in_cas:
                blocks_cached += 1
                cas_entry = self.container.cas.get_entry(block.cache_key) if in_cas else None
                audio_path_str = str(cas_entry["audio_path"]) if cas_entry else None
                alignment_data = cas_entry["alignment"] if cas_entry else {}

                self._persist_step(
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
                block_artifacts.append(
                    {
                        "block_index": block.block_index,
                        "is_hook_block": block.is_hook_block,
                        "beat_ids": block.beat_ids,
                        "cache_key": block.cache_key,
                        "status": JobStage.CAS_HIT.value,
                        "credits_spent": 0,
                        "audio_path": audio_path_str,
                        "alignment": alignment_data,
                    }
                )
                continue

            if opts.dry_run:
                self._persist_step(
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
                block_artifacts.append(
                    {
                        "block_index": block.block_index,
                        "is_hook_block": block.is_hook_block,
                        "beat_ids": block.beat_ids,
                        "cache_key": block.cache_key,
                        "status": JobStage.PREVIEW_LOCAL.value,
                        "credits_spent": 0,
                        "audio_path": None,
                        "alignment": {},
                    }
                )
                continue

            # Live synthesis with 2-phase reserve -> synthesize -> CAS put_atomic -> commit/release.
            block_est = self.container.ledger.estimate_tts_credits(
                block.combined_tts_text,
                block.model_id,
                promo_mult=opts.promo_mult,
            )
            try:
                reservation_id = self.container.ledger.reserve(
                    project_id=project_id,
                    block_hash=block.cache_key,
                    provider=voice_provider.manifest.id,
                    model_id=block.model_id,
                    est_credits=block_est,
                    char_count=len(block.combined_tts_text),
                )
            except CreditGovernorError as exc:
                self._persist_step(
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

            self._persist_step(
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

            committed = False
            try:
                self._persist_step(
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

                raw_output = await self._invoke_synthesizer(
                    block, spec, voice_provider, synthesizer
                )
                audio_bytes, alignment_dict, actual_credits, block_ext, extra_meta = (
                    _normalize_synthesis_output(
                        raw_output,
                        default_credits=block_est,
                        default_ext=default_ext,
                    )
                )

                cas_entry = self.container.cas.put_atomic(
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
                    pinned=True,
                )

                self.container.ledger.commit(reservation_id, actual_credits)
                committed = True
            except Exception as exc:
                if not committed:
                    with contextlib.suppress(CreditGovernorError):
                        self.container.ledger.release(reservation_id)
                self._persist_step(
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
                    details={"block_index": block.block_index, "error_type": type(exc).__name__},
                ) from exc

            blocks_synthesized += 1
            credits_spent += actual_credits
            audio_path_str = str(cas_entry["audio_path"])

            self._persist_step(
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

            block_artifacts.append(
                {
                    "block_index": block.block_index,
                    "is_hook_block": block.is_hook_block,
                    "beat_ids": block.beat_ids,
                    "cache_key": block.cache_key,
                    "status": JobStage.CAS_COMMITTED.value,
                    "credits_spent": actual_credits,
                    "audio_path": audio_path_str,
                    "alignment": alignment_dict,
                }
            )

        # Contract 3: Alignment (WordTimelineV1)
        aligner_plugin: Any = self.container.registry.resolve(PluginKind.ALIGNER)
        combined_display_text = " ".join(b.display_text for b in spec.beats)
        first_audio_path = next(
            (Path(item["audio_path"]) for item in block_artifacts if item.get("audio_path")),
            self.container.settings.resolved_cas_dir() / f"{project_id}.dry_run.flac",
        )
        first_raw_alignment = next(
            (item["alignment"] for item in block_artifacts if item.get("alignment")),
            None,
        )
        word_timeline: WordTimelineV1 = aligner_plugin.align(
            first_audio_path,
            combined_display_text,
            raw_alignment=first_raw_alignment,
        )
        self._persist_step(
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

        # Contract 4: Media validation
        media_plugins_used, media_validations = self._validate_media_assets(spec)
        self._persist_step(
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

        # 6. Emit BEFORE_COMPOSE_LAYERS with dynamic extra_overlays injection -> compile -> AFTER.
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

        composition_graph = self.container.compositor.compile(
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
                "auto_paid_placement_triggered": composition_graph.auto_paid_placement_triggered,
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

        # 7. Resolve OVERLAY, AUDIO_MASTER, RENDER, EXPORT (+ DIRECTOR & QA_CRITIC) plugins.
        director_plugin: Any = self.container.registry.resolve(PluginKind.DIRECTOR)
        director_handoff = director_plugin.prepare_handoff(effective_spec)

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

        audio_master_plugin: Any = self.container.registry.resolve(PluginKind.AUDIO_MASTER)
        audio_filtergraph: list[str] = _call_with_supported_kwargs(
            audio_master_plugin.build_master_filtergraph,
            effective_spec,
            ad_duck_windows=composition_graph.audio_duck_windows,
        )

        render_dir = (
            self.container.settings.resolved_data_dir() / "renders" / project_id / job_id
        )
        master_audio_path = render_dir / "master_audio.m4a"
        output_video_path = render_dir / f"{project_id}.mp4"

        render_plugin: Any = self.container.registry.resolve(PluginKind.RENDER)
        ffmpeg_args: list[str] = _call_with_supported_kwargs(
            render_plugin.build_ffmpeg_args,
            composition_graph,
            master_audio_path,
            output_video_path,
            profile=self.container.settings.runtime_profile,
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
        qa_critic_report = qa_plugin.evaluate(effective_spec, composition_graph)
        qa_passed = bool(linter_report.passed and qa_critic_report.passed)

        export_plugin: Any = self.container.registry.resolve(PluginKind.EXPORT)
        export_manifest = export_plugin.build_export_manifest(effective_spec, composition_graph)

        total_frames = max(
            1,
            round((composition_graph.total_duration_ms / 1000.0) * composition_graph.fps),
        )
        render_bundle: dict[str, Any] = {
            "schema_version": "1.0",
            "job_id": job_id,
            "project_id": project_id,
            "dry_run": opts.dry_run,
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
            "word_timeline": word_timeline.model_dump(),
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

        self._persist_step(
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

        self._persist_step(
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

        final_stage = JobStage.QA_PASS if opts.dry_run else JobStage.EXPORTED
        self._persist_step(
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

        self.container.db.append_audit_log(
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
