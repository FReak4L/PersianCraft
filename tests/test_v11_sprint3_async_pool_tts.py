"""Sprint 3 Track B tests: async offload, pooled httpx, lifespan cleanup & arbitrated TTS."""

from __future__ import annotations

import asyncio
import base64
import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from persiancraft.api.app import _run_maintenance_tick, create_app
from persiancraft.api.routers import audio as audio_router
from persiancraft.core import security as security_mod
from persiancraft.core.container import StudioContainer, build_container
from persiancraft.core.domain import (
    AudioBlockSpec,
    AudioConfigSpec,
    JobStage,
    PluginKind,
    ProjectSpecV1,
)
from persiancraft.core.security import hash_password
from persiancraft.core.settings import Settings
from persiancraft.pipeline import ModularPipelineRunner, PipelineExecutionError, PipelineRunOptions
from persiancraft.providers.voice.elevenlabs_rest import (
    ElevenLabsRestVoiceProvider,
    supports_request_stitching,
)


def _make_settings(tmp_path: Path, **overrides: Any) -> Settings:
    return Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        runtime_profile="6gb_studio",
        auth_disabled_in_tests=True,
        admin_username="admin",
        admin_password_hash=hash_password("TestPass!2026"),
        session_secret="test-session-secret-0123456789abcdef",
        elevenlabs_api_key="el_test_key_sprint3",
        min_free_disk_gib=0.01,
        min_free_ram_mib=1,
        **overrides,
    )


def _seed_multiblock_project(
    container: StudioContainer,
    *,
    project_id: str,
    model_id: str = "eleven_v4_turbo",
    body_block_count: int = 4,
    tts_suffix: str = "",
) -> ProjectSpecV1:
    """Seed a valid project with 1 Hook block + `body_block_count` distinct Body blocks."""
    beats: list[dict[str, Any]] = [
        {
            "id": "b0",
            "index": 0,
            "is_hook": True,
            "speaker_id": "narrator",
            "display_text": "چرا معماری ناهمگام سرعت را چند برابر می‌کند؟",
            "tts_text": f"چرا معماری ناهمگام سرعت را چند برابر می‌کند؟{tts_suffix}",
            "target_duration_ms": 2200,
            "visual_mode": "vector_motion",
        }
    ]
    for idx in range(1, body_block_count + 1):
        # Alternate speaker_id so build_semantic_audio_blocks creates distinct Body blocks.
        speaker = f"speaker_{idx % 2}"
        beats.append(
            {
                "id": f"b{idx}",
                "index": idx,
                "is_hook": False,
                "speaker_id": speaker,
                "display_text": f"نکته شماره {idx} برای اجرای سریع و بدون مکث.",
                "tts_text": f"نکته شماره {idx} برای اجرای سریع و بدون مکث.{tts_suffix}",
                "target_duration_ms": 2000,
                "visual_mode": "vector_motion",
            }
        )

    spec = ProjectSpecV1.model_validate(
        {
            "schema_version": "1.0",
            "project_meta": {
                "id": project_id,
                "title": "تست پردازش ناهمگام و دوخت صدا",
                "lang": "fa",
                "style_pack_id": "blueprint_puppet",
                "typography_pack_id": "fa_bold_lalezar",
                "safe_zone_profile": "universal",
                "fps": 60,
            },
            "beats": beats,
            "audio_config": {
                "voice_provider": "elevenlabs_rest",
                "voice_id": "inf_persian_clone_01",
                "model_id": model_id,
                "bgm_id": "ambient_tech_01",
            },
            "disclosure": {
                "voice_provenance": "own_clone",
                "realistic_synthetic_visuals": False,
                "has_paid_product_placement": False,
            },
        }
    )
    container.db.upsert_project(
        project_id=spec.project_meta.id,
        title=spec.project_meta.title,
        status=spec.project_meta.status.value,
        spec_json=spec.model_dump_json(),
        brand_kit_id=spec.project_meta.brand_kit_id,
        ad_campaign_id=spec.project_meta.ad_campaign_id,
    )
    return spec


# ----------------------------------------------------------------------
# 1. StudioContainer pooled httpx.AsyncClient, aclose() & lifespan
# ----------------------------------------------------------------------


async def test_container_http_pool_wiring_aclose_and_lifespan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    container = build_container(_make_settings(tmp_path / "c1"))
    assert isinstance(container.http_client, httpx.AsyncClient)
    assert container.http_client.is_closed is False
    assert container.http_client.timeout == httpx.Timeout(30.0)

    # ElevenLabsRestVoiceProvider receives the shared container.http_client automatically.
    voice_plugin = container.registry.resolve(PluginKind.VOICE, "elevenlabs_rest", strict=True)
    assert isinstance(voice_plugin, ElevenLabsRestVoiceProvider)
    assert voice_plugin._http_client is container.http_client

    # Hook optional db.close_all and security.shutdown_dns_executor and verify idempotent aclose().
    close_calls: list[str] = []
    monkeypatch.setattr(
        container.db, "close_all", lambda: close_calls.append("db_close_all"), raising=False
    )
    monkeypatch.setattr(
        security_mod,
        "shutdown_dns_executor",
        lambda: close_calls.append("dns_shutdown"),
        raising=False,
    )

    await container.aclose()
    assert container.http_client.is_closed is True
    assert close_calls == ["db_close_all", "dns_shutdown"]

    # Calling aclose() a second time stays safe and idempotent on closed httpx client.
    await container.aclose()
    assert container.http_client.is_closed is True

    # Maintenance tick runs PASSIVE wal_checkpoint off the event loop.
    ckpt_modes: list[str] = []
    monkeypatch.setattr(
        container.db,
        "wal_checkpoint",
        lambda mode="TRUNCATE": ckpt_modes.append(mode) or (0, 0, 0),
    )
    await _run_maintenance_tick(container)
    assert ckpt_modes == ["PASSIVE"]

    # FastAPI lifespan creates pooled client and closes it cleanly on shutdown.
    app = create_app(_make_settings(tmp_path / "c2"))
    with TestClient(app) as client:
        resp = client.get("/api/v1/health")
        assert resp.status_code == 200
        app_container: StudioContainer = app.state.container
        assert app_container.http_client.is_closed is False
    assert app.state.container.http_client.is_closed is True


# ----------------------------------------------------------------------
# 2. ElevenLabsRestVoiceProvider pool reuse, stitching & request-id
# ----------------------------------------------------------------------


async def test_elevenlabs_provider_reuses_pool_stitches_models_and_captures_request_id() -> None:
    captured_payloads: list[dict[str, Any]] = []
    req_counter = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal req_counter
        req_counter += 1
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(body)
        # Alternate between request-id and x-request-id headers to prove both are captured.
        header_name = "request-id" if req_counter % 2 == 1 else "x-request-id"
        return httpx.Response(
            200,
            headers={
                "character-cost": "10",
                header_name: f"req_hdr_{req_counter}",
            },
            json={
                "audio_base64": base64.b64encode(f"PCM_{req_counter}".encode()).decode("ascii"),
                "alignment": {"characters": list("سلام")},
            },
        )

    transport = httpx.MockTransport(_handler)
    shared_client = httpx.AsyncClient(transport=transport)
    provider = ElevenLabsRestVoiceProvider(http_client=shared_client)

    try:
        # 1. eleven_v4_turbo sends last 3 non-empty previous_request_ids & reuses client unclosed.
        block_v4 = AudioBlockSpec(
            block_index=1,
            is_hook_block=False,
            beat_ids=["b1"],
            combined_tts_text="سلام دنیا",
            voice_id="voice_fa_01",
            model_id="eleven_v4_turbo",
        )
        cfg_v4 = AudioConfigSpec(voice_id="voice_fa_01", model_id="eleven_v4_turbo")
        r1 = await provider.synthesize(
            block_v4,
            audio_config=cfg_v4,
            api_key="el_test_key",
            previous_request_ids=["", "r1", "r2", "r3", "r4"],
        )
        assert shared_client.is_closed is False
        assert captured_payloads[-1]["previous_request_ids"] == ["r2", "r3", "r4"]
        assert r1["request_id"] == "req_hdr_1"

        # 2. eleven_multilingual_v2 & eleven_flash_v2_5 also support previous_request_ids.
        for model_id in ("eleven_multilingual_v2", "eleven_flash_v2_5"):
            assert supports_request_stitching(model_id) is True
            blk = block_v4.model_copy(update={"model_id": model_id})
            cfg = AudioConfigSpec(voice_id="voice_fa_01", model_id=model_id)
            res = await provider.synthesize(
                blk,
                audio_config=cfg,
                api_key="el_test_key",
                previous_request_ids=["p_a", "p_b"],
            )
            assert captured_payloads[-1]["previous_request_ids"] == ["p_a", "p_b"]
            assert res["request_id"].startswith("req_hdr_")
        assert shared_client.is_closed is False

        # 3. eleven_v3 NEVER sends previous_request_ids.
        assert supports_request_stitching("eleven_v3") is False
        assert supports_request_stitching("eleven_v3_conversational") is False
        block_v3 = block_v4.model_copy(update={"model_id": "eleven_v3"})
        cfg_v3 = AudioConfigSpec(voice_id="voice_fa_01", model_id="eleven_v3", stability=0.5)
        r_v3 = await provider.synthesize(
            block_v3,
            audio_config=cfg_v3,
            api_key="el_test_key",
            previous_request_ids=["should_not_be_sent"],
        )
        assert "previous_request_ids" not in captured_payloads[-1]
        assert r_v3["request_id"] == "req_hdr_4"

        # 4. Custom transport kwarg bypasses shared_client cleanly.
        custom_hits = 0

        def _custom_handler(_request: httpx.Request) -> httpx.Response:
            nonlocal custom_hits
            custom_hits += 1
            return httpx.Response(
                200,
                headers={"x-request-id": "req_custom_transport"},
                json={"audio_base64": base64.b64encode(b"CUSTOM_PCM").decode("ascii")},
            )

        r_custom = await provider.synthesize(
            block_v4,
            audio_config=cfg_v4,
            api_key="el_test_key",
            transport=httpx.MockTransport(_custom_handler),
        )
        assert custom_hits == 1
        assert r_custom["request_id"] == "req_custom_transport"
        assert shared_client.is_closed is False
    finally:
        await shared_client.aclose()


# ----------------------------------------------------------------------
# 3. Arbitrated TTS: Parallel (eleven_v3) vs Stitched Body-only (eleven_v4_turbo)
# ----------------------------------------------------------------------


async def test_runner_parallel_tts_on_eleven_v3_and_cancellation_cleanup(tmp_path: Path) -> None:
    container = build_container(_make_settings(tmp_path))
    try:
        _seed_multiblock_project(
            container,
            project_id="proj_v3_par",
            model_id="eleven_v3",
            body_block_count=3,
        )
        runner = ModularPipelineRunner(container)

        active = 0
        peak = 0
        both_in_flight = asyncio.Event()
        received_prev_ids: dict[int, list[str] | None] = {}
        synth_starts: list[float] = []
        synth_ends: list[float] = []

        async def _concurrent_synth(
            block: AudioBlockSpec,
            previous_request_ids: list[str] | None = None,
        ) -> dict[str, Any]:
            nonlocal active, peak
            received_prev_ids[block.block_index] = previous_request_ids
            synth_starts.append(time.perf_counter())
            active += 1
            peak = max(peak, active)
            if active >= 2:
                both_in_flight.set()
            try:
                await asyncio.wait_for(both_in_flight.wait(), timeout=1.0)
                await asyncio.sleep(0.10)
            finally:
                active -= 1
                synth_ends.append(time.perf_counter())
            return {
                "audio_bytes": b"fLaC\x00\x00\x00\x22" + f"v3-{block.block_index}".encode(),
                "alignment": {
                    "characters": ["ت", "س", "ت"],
                    "character_start_times_seconds": [0.0, 0.1, 0.2],
                    "character_end_times_seconds": [0.1, 0.2, 0.3],
                },
                "request_id": f"req_v3_{block.block_index}",
                "ext": "flac",
            }

        result = await runner.run(
            "proj_v3_par",
            PipelineRunOptions(
                dry_run=False,
                expected_max_credits=5000,
                job_id="job_v3_parallel",
            ),
            synthesizer=_concurrent_synth,
        )
        tts_wall_ms = (max(synth_ends) - min(synth_starts)) * 1000.0

        assert result.final_stage == JobStage.EXPORTED
        assert result.blocks_total == 4
        assert result.blocks_synthesized == 4
        assert peak >= 2, f"Expected parallel TTS execution (peak >= 2), got {peak}"
        # 4 blocks * 100ms serial would be >= 400ms; parallel must finish well under 300ms.
        assert tts_wall_ms < 300.0, f"Expected parallel speedup, TTS wall took {tts_wall_ms:.1f}ms"
        # Exact block order preserved in render_bundle audio_blocks.
        indices = [b["block_index"] for b in result.render_bundle["audio_blocks"]]
        assert indices == [0, 1, 2, 3]
        # Parallel mode never passes previous_request_ids.
        assert all(v is None for v in received_prev_ids.values())
        assert result.credits_spent == result.credits_estimated

        # Explicit stitch_prosody=False also enables parallel mode on eleven_v4_turbo.
        _seed_multiblock_project(
            container,
            project_id="proj_v4_optout_par",
            model_id="eleven_v4_turbo",
            body_block_count=2,
            tts_suffix=" حالت موازی",
        )
        optout_active = 0
        optout_peak = 0
        optout_barrier = asyncio.Event()

        async def _optout_synth(block: AudioBlockSpec) -> bytes:
            nonlocal optout_active, optout_peak
            optout_active += 1
            optout_peak = max(optout_peak, optout_active)
            if optout_active >= 2:
                optout_barrier.set()
            try:
                await asyncio.wait_for(optout_barrier.wait(), timeout=1.0)
                await asyncio.sleep(0.05)
            finally:
                optout_active -= 1
            return b"fLaC\x00\x00\x00\x22" + f"optout-{block.block_index}".encode()

        optout_res = await runner.run(
            "proj_v4_optout_par",
            PipelineRunOptions(
                dry_run=False,
                expected_max_credits=5000,
                job_id="job_v4_optout_par",
                stitch_prosody=False,
            ),
            synthesizer=_optout_synth,
        )
        assert optout_res.final_stage == JobStage.EXPORTED
        assert optout_peak >= 2

        # Parallel failure cleanly cancels sibling tasks and releases uncommitted reservations.
        _seed_multiblock_project(
            container,
            project_id="proj_v3_fail",
            model_id="eleven_v3",
            body_block_count=3,
            tts_suffix=" تست لغو",
        )
        spent_before = container.ledger.daily_spent_or_reserved()

        async def _failing_parallel_synth(block: AudioBlockSpec) -> bytes:
            if block.block_index == 2:
                await asyncio.sleep(0.01)
                raise RuntimeError("boom_block_2")
            await asyncio.sleep(0.25)
            return b"fLaC\x00\x00\x00\x22" + f"ok-{block.block_index}".encode()

        with pytest.raises(PipelineExecutionError, match="boom_block_2"):
            await runner.run(
                "proj_v3_fail",
                PipelineRunOptions(dry_run=False, expected_max_credits=5000, job_id="job_v3_fail"),
                synthesizer=_failing_parallel_synth,
            )

        # Uncommitted reservations from cancelled sibling tasks must be released (0 leaked).
        assert container.ledger.daily_spent_or_reserved() == spent_before
    finally:
        await container.aclose()


async def test_runner_parallel_via_real_elevenlabs_provider_no_semaphore_deadlock(
    tmp_path: Path,
) -> None:
    """Verify parallel runner + ElevenLabsRestVoiceProvider never deadlocks on tts semaphore."""
    container = build_container(_make_settings(tmp_path))
    try:
        _seed_multiblock_project(
            container,
            project_id="proj_v3_provider",
            model_id="eleven_v3",
            body_block_count=5,  # 6 total blocks (> tts semaphore limit 4)
        )
        hits = 0

        async def _async_handler(request: httpx.Request) -> httpx.Response:
            nonlocal hits
            hits += 1
            await asyncio.sleep(0.01)
            body = json.loads(request.content.decode("utf-8"))
            assert "previous_request_ids" not in body
            return httpx.Response(
                200,
                headers={"character-cost": "12", "request-id": f"req_live_{hits}"},
                json={
                    "audio_base64": base64.b64encode(b"PCM_DATA").decode("ascii"),
                    "alignment": {
                        "characters": ["ت", "س", "ت"],
                        "character_start_times_seconds": [0.0, 0.1, 0.2],
                        "character_end_times_seconds": [0.1, 0.2, 0.3],
                    },
                },
            )

        mock_client = httpx.AsyncClient(transport=httpx.MockTransport(_async_handler))
        voice_plugin = container.registry.resolve(PluginKind.VOICE, "elevenlabs_rest", strict=True)
        assert isinstance(voice_plugin, ElevenLabsRestVoiceProvider)
        voice_plugin.set_http_client(mock_client)
        try:
            runner = ModularPipelineRunner(container)
            result = await asyncio.wait_for(
                runner.run(
                    "proj_v3_provider",
                    PipelineRunOptions(
                        dry_run=False,
                        expected_max_credits=5000,
                        job_id="job_v3_provider_6",
                    ),
                ),
                timeout=3.0,
            )
            assert result.final_stage == JobStage.EXPORTED
            assert result.blocks_synthesized == 6
            assert hits == 6
            assert mock_client.is_closed is False
        finally:
            await mock_client.aclose()
    finally:
        await container.aclose()


async def test_runner_stitched_body_only_previous_request_ids_with_hook_isolated(
    tmp_path: Path,
) -> None:
    container = build_container(_make_settings(tmp_path))
    try:
        _seed_multiblock_project(
            container,
            project_id="proj_v4_stitch",
            model_id="eleven_v4_turbo",
            body_block_count=5,
        )
        runner = ModularPipelineRunner(container)

        calls: list[tuple[int, bool, list[str] | None]] = []

        async def _stitched_synth(
            block: AudioBlockSpec,
            previous_request_ids: list[str] | None = None,
        ) -> dict[str, Any]:
            calls.append(
                (
                    block.block_index,
                    block.is_hook_block,
                    list(previous_request_ids) if previous_request_ids is not None else None,
                )
            )
            req_id = (
                "req_hook_isolated"
                if block.is_hook_block
                else f"req_body_{block.block_index}"
            )
            return {
                "audio_bytes": b"fLaC\x00\x00\x00\x22" + f"v4-{block.block_index}".encode(),
                "alignment": {
                    "characters": ["ت", "س", "ت"],
                    "character_start_times_seconds": [0.0, 0.1, 0.2],
                    "character_end_times_seconds": [0.1, 0.2, 0.3],
                },
                "request_id": req_id,
                "ext": "flac",
            }

        result = await runner.run(
            "proj_v4_stitch",
            PipelineRunOptions(
                dry_run=False,
                expected_max_credits=5000,
                job_id="job_v4_stitch",
                stitch_prosody=True,
            ),
            synthesizer=_stitched_synth,
        )
        assert result.final_stage == JobStage.EXPORTED
        assert result.blocks_total == 6
        assert result.blocks_synthesized == 6

        # Hook block 0 strictly isolated; Body blocks 1..5 receive sliding window [-3:].
        assert calls == [
            (0, True, None),
            (1, False, None),
            (2, False, ["req_body_1"]),
            (3, False, ["req_body_1", "req_body_2"]),
            (4, False, ["req_body_1", "req_body_2", "req_body_3"]),
            (5, False, ["req_body_2", "req_body_3", "req_body_4"]),
        ]
        # Verify Hook's request_id NEVER leaked into any Body call.
        for _idx, _is_hook, prev in calls:
            if prev is not None:
                assert "req_hook_isolated" not in prev

        # Mock synthesizer without previous_request_ids parameter still works cleanly!
        _seed_multiblock_project(
            container,
            project_id="proj_v4_legacy_cb",
            model_id="eleven_v4_turbo",
            body_block_count=2,
            tts_suffix=" نسخه کلاسیک",
        )
        seen_blocks: list[int] = []

        def _legacy_cb(block: AudioBlockSpec) -> bytes:
            seen_blocks.append(block.block_index)
            return b"fLaC\x00\x00\x00\x22" + f"legacy-{block.block_index}".encode()

        res_legacy = await runner.run(
            "proj_v4_legacy_cb",
            PipelineRunOptions(dry_run=False, expected_max_credits=5000, job_id="job_v4_legacy"),
            synthesizer=_legacy_cb,
        )
        assert res_legacy.final_stage == JobStage.EXPORTED
        assert seen_blocks == [0, 1, 2]
    finally:
        await container.aclose()


# ----------------------------------------------------------------------
# 4. Event-loop responsiveness (< 25ms max heartbeat lag)
# ----------------------------------------------------------------------


async def test_event_loop_responsiveness_during_runner_and_api_routes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app = create_app(_make_settings(tmp_path))
    container = build_container(_make_settings(tmp_path / "loop_container"))
    try:
        _seed_multiblock_project(
            container,
            project_id="proj_loop_01",
            model_id="eleven_v4_turbo",
            body_block_count=2,
        )
        runner = ModularPipelineRunner(container)

        # Warm up ASGI middleware stack & route validators once before steady-state timing.
        app.state.container = container
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            warm_compose = await client.post("/api/v1/projects/proj_loop_01/compose")
            assert warm_compose.status_code == 200
            warm_events = await client.get("/api/v1/jobs/job_loop_01/events")
            assert warm_events.status_code == 200

            # Inject a 40ms synchronous delay inside linter.lint, compositor.compile, and
            # db.get_job_steps to prove they are offloaded via asyncio.to_thread and never stall.
            orig_lint = container.linter.lint
            orig_compile = container.compositor.compile
            orig_get_steps = container.db.get_job_steps

            def _slow_lint(*args: Any, **kwargs: Any) -> Any:
                time.sleep(0.040)
                return orig_lint(*args, **kwargs)

            def _slow_compile(*args: Any, **kwargs: Any) -> Any:
                time.sleep(0.040)
                return orig_compile(*args, **kwargs)

            def _slow_get_steps(*args: Any, **kwargs: Any) -> Any:
                time.sleep(0.040)
                return orig_get_steps(*args, **kwargs)

            monkeypatch.setattr(container.linter, "lint", _slow_lint)
            monkeypatch.setattr(container.compositor, "compile", _slow_compile)
            monkeypatch.setattr(container.db, "get_job_steps", _slow_get_steps)

            stop_heartbeat = asyncio.Event()
            lags_ms: list[float] = []

            async def _heartbeat() -> None:
                interval = 0.002
                while not stop_heartbeat.is_set():
                    t0 = time.perf_counter()
                    await asyncio.sleep(interval)
                    lag = (time.perf_counter() - t0 - interval) * 1000.0
                    lags_ms.append(max(0.0, lag))

            hb_task = asyncio.create_task(_heartbeat())
            await asyncio.sleep(0.005)
            try:
                # 1. Run ModularPipelineRunner (with 40ms sync lint + compile offloaded)
                res = await runner.run(
                    "proj_loop_01",
                    PipelineRunOptions(dry_run=True, job_id="job_loop_01"),
                )
                assert res.final_stage == JobStage.QA_PASS

                # 2. Call async FastAPI routes (/compose and /jobs/{id}/events DB fallback)
                compose_resp = await client.post("/api/v1/projects/proj_loop_01/compose")
                assert compose_resp.status_code == 200
                events_resp = await client.get("/api/v1/jobs/job_loop_01/events")
                assert events_resp.status_code == 200
            finally:
                stop_heartbeat.set()
                await hb_task

        assert lags_ms, "Heartbeat task did not record any ticks"
        max_lag_ms = max(lags_ms)
        # Without asyncio.to_thread, 40ms sync sleeps would produce >= 40ms lag!
        assert max_lag_ms < 25.0, f"Event loop stalled: max heartbeat lag = {max_lag_ms:.2f}ms"
    finally:
        await container.aclose()


# ----------------------------------------------------------------------
# 5. /persian/prepare caches & reuses singleton PersianTextPipeline
# ----------------------------------------------------------------------


def test_persian_prepare_reuses_cached_pipeline_singleton(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    audio_router._get_persian_text_pipeline.cache_clear()
    init_count = 0
    orig_cls = audio_router.PersianTextPipeline

    class _CountingPipeline(orig_cls):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            nonlocal init_count
            init_count += 1
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(audio_router, "PersianTextPipeline", _CountingPipeline)
    try:
        p1 = audio_router._get_persian_text_pipeline()
        p2 = audio_router._get_persian_text_pipeline()
        assert p1 is p2
        assert init_count == 1

        app = create_app(_make_settings(tmp_path))
        with TestClient(app) as client:
            for _ in range(3):
                resp = client.post(
                    "/api/v1/persian/prepare",
                    json={"display_text": "سلام دنیا ۱۲۳", "tone_id": "conversational_tehrani"},
                )
                assert resp.status_code == 200
                assert "tts_text" in resp.json()
        assert init_count == 1
    finally:
        audio_router._get_persian_text_pipeline.cache_clear()
