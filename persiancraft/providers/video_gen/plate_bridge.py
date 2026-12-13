"""External pre-pipeline plate materializer bridging shot_manifest.json -> Rec. 709 silent plates.

Runs strictly in the offline render worker / CLI context (NEVER imported by FastAPI API routes):
- Validates `shot_manifest.json` via `persiancraft.providers.render.plate_mux`.
- Applies hybrid cost routing (`max_ai_beats_per_project: 3`, CAS hits `$0`, rest `blender_local`).
- Enforces atomic WAI `CreditLedger` + heartbeat polling + `download_video_with_expiry_retry` +
  YouTube synthetic-media disclosure persistence for every `paid_cloud` AI clip.
- Normalizes clips to Rec. 709 silent MP4 (`normalize_video_plate`), writes canonical
  `<shot_id>_anchors.json` (`write_anchors_envelope`), and runs calibrated silent-plate QA
  (`run_silent_plate_qa`) with tamper-evident receipts.
"""

from __future__ import annotations

import asyncio
import functools
import json
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import httpx

from persiancraft.core.container import StudioContainer
from persiancraft.core.ledger import usd_to_canonical_credits
from persiancraft.pipeline.media_qa import run_silent_plate_qa, write_receipt
from persiancraft.providers.render.plate_mux import (
    normalize_video_plate,
    validate_shot_manifest,
    write_anchors_envelope,
)
from persiancraft.providers.video_gen.base import BaseVideoGenAdapter
from persiancraft.providers.video_gen.cas import compute_video_cas_key
from persiancraft.providers.video_gen.config import load_video_providers_catalog
from persiancraft.providers.video_gen.guard import download_video_with_expiry_retry
from persiancraft.providers.video_gen.models import (
    ConditioningInput,
    PollResult,
    SubmittedJob,
    VideoGenMode,
    VideoGenRequest,
)
from persiancraft.providers.video_gen.resilience import (
    VideoGenBulkheads,
    decorrelated_jitter_sleep,
    interruptible_sleep,
)
from persiancraft.providers.video_gen.router_policy import (
    BeatRoutingCandidate,
    route_manifest_beats,
)

HEARTBEAT_INTERVAL_S: float = 60.0
DEFAULT_POLL_TIMEOUT_S: float = 900.0


@dataclass(frozen=True)
class PlateBridgeOptions:
    """Configuration for external pre-pipeline plate materialization."""

    project_id: str
    output_dir: Path
    profile: Literal["4gb_safe", "6gb_studio"] = "6gb_studio"
    run_qa: bool = True
    poll_timeout_s: float = DEFAULT_POLL_TIMEOUT_S
    poll_base_s: float = 2.0
    heartbeat_interval_s: float = HEARTBEAT_INTERVAL_S
    ffmpeg_bin: str | None = None
    ffprobe_bin: str | None = None


def _build_shot_request(
    shot: Mapping[str, Any],
    *,
    width: int,
    height: int,
    fps: int,
) -> VideoGenRequest:
    raw_mode = str(shot.get("mode") or "t2v").strip().lower()
    mode: VideoGenMode = (
        raw_mode  # type: ignore[assignment]
        if raw_mode in {"t2v", "i2v", "v2v", "flf2v", "extend"}
        else "t2v"
    )
    prompt = str(shot.get("prompt") or f"3D studio cutaway shot {shot['id']}").strip()
    conditioning_raw = shot.get("conditioning")
    conditioning: list[ConditioningInput] = []
    if isinstance(conditioning_raw, list):
        for item in conditioning_raw:
            if isinstance(item, Mapping):
                conditioning.append(ConditioningInput.model_validate(item))
    aspect = f"{width}:{height}"
    if (width, height) == (1080, 1920):
        aspect = "9:16"
    elif (width, height) == (1920, 1080):
        aspect = "16:9"
    elif width == height:
        aspect = "1:1"
    return VideoGenRequest(
        prompt=prompt,
        mode=mode,
        model_id=str(shot["model_id"]) if shot.get("model_id") else None,
        duration_sec=float(shot["duration_s"]),
        aspect_ratio=aspect,
        width=width,
        height=height,
        fps=fps,
        seed=int(shot["seed"]) if shot.get("seed") is not None else None,
        negative_prompt=str(shot.get("negative_prompt") or ""),
        conditioning=conditioning,
        provider_params=dict(shot.get("provider_params") or {}),
    )


async def _poll_until_terminal(
    adapter: BaseVideoGenAdapter,
    job: SubmittedJob,
    *,
    container: StudioContainer,
    reservation_id: str,
    poll_timeout_s: float,
    poll_base_s: float,
    heartbeat_interval_s: float,
) -> PollResult:
    """Poll provider job with decorrelated jitter and periodic WAI heartbeats."""
    loop = asyncio.get_running_loop()
    started = time.monotonic()
    last_hb = started
    sleep_s = poll_base_s
    poll_cap = float(adapter.config.poll_cap_s or 15.0)

    while True:
        result = await adapter.poll_job(job)
        now = time.monotonic()
        if (now - last_hb) >= heartbeat_interval_s:
            await loop.run_in_executor(
                container.videogen_db_executor,
                lambda: container.ledger.refresh_intent_heartbeat(
                    reservation_id,
                    remote_job_id=job.remote_job_id,
                    poll_cursor=job.poll_cursor,
                ),
            )
            last_hb = now

        if result.status in {"succeeded", "failed", "nsfw_blocked", "cancelled"}:
            return result
        if (now - started) >= poll_timeout_s:
            raise TimeoutError(
                f"Video job '{job.remote_job_id}' on '{adapter.config.id}' "
                f"exceeded poll timeout ({poll_timeout_s}s)"
            )
        sleep_s = decorrelated_jitter_sleep(sleep_s, base_s=poll_base_s, cap_s=poll_cap)
        interrupted = await interruptible_sleep(
            sleep_s, shutdown_event=container.shutdown_event
        )
        if interrupted:
            raise RuntimeError("Plate bridge aborted due to server shutdown")


async def materialize_shot_manifest_plates(
    manifest_input: Path | Mapping[str, Any],
    container: StudioContainer,
    options: PlateBridgeOptions,
    *,
    resolver: Callable[[str], Iterable[str]] | None = None,
    cdn_transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Materialize a `shot_manifest.json` into Rec. 709 silent plates, anchors & QA receipts."""
    base_dir: Path | None = None
    if isinstance(manifest_input, Path):
        base_dir = manifest_input.resolve().parent
        raw_manifest = json.loads(manifest_input.read_text(encoding="utf-8"))
    else:
        raw_manifest = manifest_input

    manifest = validate_shot_manifest(raw_manifest, base_dir=base_dir)
    subject_id = str(manifest["subject_id"])
    fps = int(manifest["fps"])
    width, height = int(manifest["resolution"][0]), int(manifest["resolution"][1])
    out_dir = Path(options.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    catalog = load_video_providers_catalog(container.settings)
    candidates: list[BeatRoutingCandidate] = []
    shot_requests: dict[str, VideoGenRequest] = {}
    shot_by_id: dict[str, dict[str, Any]] = {}

    for shot in manifest["shots"]:
        sid = str(shot["id"])
        req = _build_shot_request(shot, width=width, height=height, fps=fps)
        shot_requests[sid] = req
        shot_by_id[sid] = shot
        candidates.append(
            BeatRoutingCandidate(
                beat_id=sid,
                request=req,
                requested_provider=str(shot.get("provider_id") or "").strip() or None,
                is_hook=bool(shot.get("is_hook", False)),
                scene_role=str(shot.get("scene_role") or "body"),
                workflow_hash=str(shot.get("workflow_hash") or ""),
            )
        )

    decisions = route_manifest_beats(
        candidates,
        policy=catalog.routing_policy,
        providers=catalog.providers,
        cas=container.video_cas,
    )

    bulkheads = VideoGenBulkheads()
    loop = asyncio.get_running_loop()
    results: list[dict[str, Any]] = []

    for dec in decisions:
        shot = shot_by_id[dec.beat_id]
        req = shot_requests[dec.beat_id]
        duration_s = float(shot["duration_s"])
        n_frames = max(1, round(duration_s * fps))
        plate_mp4 = out_dir / f"{dec.beat_id}.mp4"
        anchors_json = out_dir / f"{dec.beat_id}_anchors.json"
        qa_json = out_dir / f"{dec.beat_id}.qa.json"

        adapter = container.registry.get(dec.assigned_provider)
        if not isinstance(adapter, BaseVideoGenAdapter):
            raise RuntimeError(
                f"Assigned provider '{dec.assigned_provider}' is not a video_gen adapter"
            )

        raw_source_path: Path | None = None
        cas_hit = False
        credits_spent = 0
        paid_cloud_used = False

        # 1. Zero-cost Video CAS lookup (bypasses CreditLedger & kill-switch completely)
        key_lock = container.video_cas.get_key_lock(dec.cas_key)
        async with key_lock:
            cached = container.video_cas.lookup(dec.cas_key)
            if cached is not None:
                cas_hit = True
                raw_source_path = cached
                cached_meta = container.video_cas.read_metadata(dec.cas_key) or {}
                if cached_meta.get("billing_mode") == "paid_cloud":
                    paid_cloud_used = True
            elif adapter.config.billing_mode == "free_local":
                # Free local bypasses CreditLedger & kill-switch completely
                raw_local = shot.get("source_video") or req.provider_params.get("plate_path")
                if isinstance(raw_local, str) and raw_local.strip():
                    candidate_local = Path(raw_local.strip())
                    if not candidate_local.is_absolute() and base_dir is not None:
                        candidate_local = base_dir / candidate_local
                    if candidate_local.is_file():
                        raw_source_path = candidate_local
            else:
                # 2. Paid cloud execution with atomic WAI reserve_with_intent + fail-closed safety
                est = await adapter.estimate_l2(req, live_estimate=False)
                est_credits = max(1, est.estimated_credits)
                reservation_id = await loop.run_in_executor(
                    container.videogen_db_executor,
                    functools.partial(
                        container.ledger.reserve_with_intent,
                        options.project_id,
                        dec.cas_key,
                        adapter.config.id,
                        dec.model_id,
                        est_credits,
                    ),
                )
                submitted: SubmittedJob | None = None
                try:
                    async with bulkheads.jobs:
                        submitted = await adapter.submit_job(req)
                    await loop.run_in_executor(
                        container.videogen_db_executor,
                        functools.partial(
                            container.ledger.refresh_intent_heartbeat,
                            reservation_id,
                            remote_job_id=submitted.remote_job_id,
                            poll_cursor=submitted.poll_cursor,
                        ),
                    )
                    poll_res = await _poll_until_terminal(
                        adapter,
                        submitted,
                        container=container,
                        reservation_id=reservation_id,
                        poll_timeout_s=options.poll_timeout_s,
                        poll_base_s=options.poll_base_s,
                        heartbeat_interval_s=options.heartbeat_interval_s,
                    )
                except Exception as exc:
                    err_reason = f"{type(exc).__name__}: {str(exc)[:160]}"
                    rem_id = submitted.remote_job_id if submitted else None
                    await loop.run_in_executor(
                        container.videogen_db_executor,
                        functools.partial(
                            container.ledger.mark_unknown_outcome,
                            reservation_id,
                            reason=err_reason,
                            remote_job_id=rem_id,
                        ),
                    )
                    raise

                if poll_res.status != "succeeded" or not poll_res.download_url:
                    await loop.run_in_executor(
                        container.videogen_db_executor,
                        functools.partial(container.ledger.release, reservation_id),
                    )
                    raise RuntimeError(
                        f"Cloud video job '{submitted.remote_job_id}' ended with status "
                        f"'{poll_res.status}': {poll_res.error or 'missing download_url'}"
                    )

                # Persist download_url_expires_at in WAI job_steps before downloading
                if poll_res.download_url_expires_at:
                    await loop.run_in_executor(
                        container.videogen_db_executor,
                        functools.partial(
                            container.ledger.refresh_intent_heartbeat,
                            reservation_id,
                            remote_job_id=submitted.remote_job_id,
                            poll_cursor=submitted.poll_cursor,
                            extra_updates={
                                "download_url_expires_at": poll_res.download_url_expires_at
                            },
                        ),
                    )

                dl_tmp = out_dir / f".{dec.beat_id}_raw.mp4"
                try:
                    async with bulkheads.downloads:
                        dl_info = await download_video_with_expiry_retry(
                            poll_res.download_url,
                            dl_tmp,
                            download_url_expires_at=poll_res.download_url_expires_at,
                            resolver=resolver,
                            transport=cdn_transport,
                            shutdown_event=container.shutdown_event,
                        )
                    ext_map = {"mp4": "mp4", "webm": "webm", "matroska": "mkv"}
                    cas_ext = ext_map.get(str(dl_info["container"]), "mp4")
                    raw_source_path = container.video_cas.put_file(
                        dec.cas_key,
                        dl_tmp,
                        ext=cas_ext,
                        metadata={
                            "provider": adapter.config.id,
                            "model_id": dec.model_id,
                            "billing_mode": "paid_cloud",
                            "remote_job_id": submitted.remote_job_id,
                            "container": dl_info["container"],
                        },
                    )
                except Exception as exc:
                    dl_reason = (
                        f"post_success_download_error:{type(exc).__name__}: {str(exc)[:140]}"
                    )
                    await loop.run_in_executor(
                        container.videogen_db_executor,
                        functools.partial(
                            container.ledger.mark_unknown_outcome,
                            reservation_id,
                            reason=dl_reason,
                            remote_job_id=submitted.remote_job_id,
                        ),
                    )
                    raise
                finally:
                    dl_tmp.unlink(missing_ok=True)

                actual_usd: Decimal | None = poll_res.actual_cost_usd
                actual_credits = (
                    usd_to_canonical_credits(actual_usd)
                    if actual_usd is not None
                    else est_credits
                )
                await loop.run_in_executor(
                    container.videogen_db_executor,
                    functools.partial(container.ledger.commit, reservation_id, actual_credits),
                )
                credits_spent = actual_credits
                paid_cloud_used = True

        # Persist YouTube synthetic-media disclosure for any paid_cloud AI clip
        if paid_cloud_used:
            await loop.run_in_executor(
                container.videogen_db_executor,
                functools.partial(
                    container.db.upsert_disclosure_record,
                    options.project_id,
                    youtube_contains_synthetic_media=True,
                ),
            )

        # 3. Rec. 709 silent-plate normalization (NO -framerate, explicit -an)
        qa_receipt: dict[str, Any] | None = None
        if raw_source_path is not None and raw_source_path.is_file():
            await asyncio.to_thread(
                normalize_video_plate,
                raw_source_path,
                plate_mp4,
                fps=fps,
                width=width,
                height=height,
                n_frames=n_frames,
                profile=options.profile,
                ffmpeg_bin=options.ffmpeg_bin,
            )
            write_anchors_envelope(
                anchors_json,
                subject_id=subject_id,
                shot_id=dec.beat_id,
                fps=fps,
                width=width,
                height=height,
                n_frames=n_frames,
                telemetry_defaults={
                    "provider_id": dec.assigned_provider,
                    "routing_reason": dec.reason,
                    "cas_hit": cas_hit,
                },
            )
            if options.run_qa:
                async with bulkheads.ffprobe:
                    qa_receipt = await asyncio.to_thread(
                        run_silent_plate_qa,
                        plate_mp4,
                        width=width,
                        height=height,
                        fps=float(fps),
                        duration_s=duration_s,
                        ffmpeg_bin=options.ffmpeg_bin,
                        ffprobe_bin=options.ffprobe_bin,
                    )
                write_receipt(qa_receipt, qa_json)
                if qa_receipt.get("verdict") == "FAIL":
                    raise RuntimeError(
                        f"Silent-plate QA failed for '{dec.beat_id}': "
                        f"failed_ids={qa_receipt.get('failed_ids')}"
                    )

        # Recompute canonical key for provenance reporting
        _, eff_seed = compute_video_cas_key(
            provider=dec.assigned_provider,
            model_id=dec.model_id,
            req=req,
            workflow_hash=str(shot.get("workflow_hash") or ""),
        )
        results.append(
            {
                "shot_id": dec.beat_id,
                "provider_id": dec.assigned_provider,
                "model_id": dec.model_id,
                "routing_reason": dec.reason,
                "cas_key": dec.cas_key,
                "cas_hit": cas_hit,
                "effective_seed": eff_seed,
                "credits_spent": credits_spent,
                "plate_mp4": str(plate_mp4) if plate_mp4.is_file() else None,
                "anchors_json": str(anchors_json) if anchors_json.is_file() else None,
                "qa_receipt": str(qa_json) if qa_json.is_file() else None,
                "qa_verdict": qa_receipt.get("verdict") if qa_receipt else None,
            }
        )

    return {
        "project_id": options.project_id,
        "subject_id": subject_id,
        "fps": fps,
        "resolution": [width, height],
        "shots": results,
    }
