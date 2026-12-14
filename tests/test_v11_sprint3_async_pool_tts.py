"""Sprint 3 Track B tests: async offload, pooled httpx, lifespan cleanup & arbitrated TTS."""

from __future__ import annotations

import asyncio
import base64
import json
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from persiancraft.api.app import _run_maintenance_tick, create_app
from persiancraft.core import security as security_mod
from persiancraft.core.cas import build_semantic_audio_blocks
from persiancraft.core.container import StudioContainer, build_container
from persiancraft.core.domain import (
    AudioBlockSpec,
    AudioConfigSpec,
    JobStage,
    PluginKind,
    ProjectSpecV1,
)
from persiancraft.core.ledger import estimate_tts_credits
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

    # Maintenance tick runs TRUNCATE wal_checkpoint off the event loop.
    ckpt_modes: list[str] = []
    monkeypatch.setattr(
        container.db,
        "wal_checkpoint",
        lambda mode="TRUNCATE": ckpt_modes.append(mode) or (0, 0, 0),
    )
    await _run_maintenance_tick(container)
    assert ckpt_modes == ["TRUNCATE"]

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

        # 2. eleven_multilingual_v2 & eleven_flash_v2_5 (non-Persian) also support stitching.
        for model_id, req_lang in (
            ("eleven_multilingual_v2", "fa"),
            ("eleven_flash_v2_5", "en"),
        ):
            assert supports_request_stitching(model_id) is True
            blk = block_v4.model_copy(update={"model_id": model_id})
            cfg = AudioConfigSpec(voice_id="voice_fa_01", model_id=model_id)
            res = await provider.synthesize(
                blk,
                audio_config=cfg,
                lang=req_lang,
                api_key="el_test_key",
                previous_request_ids=["p_a", "p_b"],
            )
            assert captured_payloads[-1]["previous_request_ids"] == ["p_a", "p_b"]
            assert res["request_id"].startswith("req_hdr_")
        assert shared_client.is_closed is False

        # Hard-reject eleven_flash_v2_5 on Persian (lang='fa').
        flash_blk = block_v4.model_copy(update={"model_id": "eleven_flash_v2_5"})
        flash_cfg = AudioConfigSpec(voice_id="voice_fa_01", model_id="eleven_flash_v2_5")
        with pytest.raises(ValueError, match="eleven_flash_v2_5 does not support Persian"):
            await provider.synthesize(
                flash_blk,
                audio_config=flash_cfg,
                lang="fa",
                api_key="el_test_key",
            )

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

        # Hard Guardrail #3: zero RESERVED rows left hanging; all dispatched blocks (including
        # failing block 2 and in-flight cancelled siblings) transition to UNKNOWN_OUTCOME
        # (never RELEASED after dispatch), while any pre-dispatch cancelled block releases.
        with container.db.read_connection() as conn:
            fail_rows = conn.execute(
                "SELECT status, est_credits FROM credit_ledger WHERE project_id = ?",
                ("proj_v3_fail",),
            ).fetchall()
        assert len(fail_rows) >= 1
        assert all(str(r["status"]) in ("RELEASED", "UNKNOWN_OUTCOME") for r in fail_rows)
        assert any(str(r["status"]) == "UNKNOWN_OUTCOME" for r in fail_rows)
        unknown_credits = sum(
            int(r["est_credits"]) for r in fail_rows if str(r["status"]) == "UNKNOWN_OUTCOME"
        )
        assert unknown_credits > 0
        assert container.ledger.daily_spent_or_reserved() == spent_before + unknown_credits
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
            PipelineRunOptions(
                dry_run=False,
                expected_max_credits=5000,
                job_id="job_v4_legacy",
                stitch_prosody=True,
            ),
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
# 6. Cancellation settlement (reserve, BUDGET_RESERVED, CAS put_atomic)
#    & Body stitching CAS cache identity (PR #17 CR fixes #4, #5, #6)
# ----------------------------------------------------------------------


async def test_runner_cancellation_during_reserve_and_budget_reserved_releases_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    container = build_container(_make_settings(tmp_path))
    timers: list[threading.Timer] = []
    try:
        runner = ModularPipelineRunner(container)

        # Part A: Cancel sibling while ledger.reserve() is executing in worker thread.
        spec_a = _seed_multiblock_project(
            container,
            project_id="proj_cancel_reserve",
            model_id="eleven_v3",
            body_block_count=1,
            tts_suffix=" لغو رزرو",
        )
        block0_key = build_semantic_audio_blocks(spec_a)[0].cache_key
        spent_before = container.ledger.daily_spent_or_reserved()

        reserve_entered = threading.Event()
        allow_reserve_finish = threading.Event()
        b0_reservation_ids: list[str] = []
        orig_reserve = container.ledger.reserve

        def _slow_reserve(*args: Any, **kwargs: Any) -> str:
            if kwargs.get("block_hash") == block0_key:
                reserve_entered.set()
                allow_reserve_finish.wait(timeout=2.0)
                res_id = orig_reserve(*args, **kwargs)
                b0_reservation_ids.append(res_id)
                return res_id
            return orig_reserve(*args, **kwargs)

        monkeypatch.setattr(container.ledger, "reserve", _slow_reserve)

        async def _synth_fail_during_reserve(block: AudioBlockSpec) -> bytes:
            if block.block_index == 1:
                entered = await asyncio.to_thread(reserve_entered.wait, 2.0)
                assert entered, "Expected block 0 to enter ledger.reserve()"
                timer = threading.Timer(0.03, allow_reserve_finish.set)
                timers.append(timer)
                timer.start()
                raise RuntimeError("boom_during_sibling_reserve")
            return b"fLaC\x00\x00\x00\x22b0"

        with pytest.raises(PipelineExecutionError, match="boom_during_sibling_reserve"):
            await runner.run(
                "proj_cancel_reserve",
                PipelineRunOptions(
                    dry_run=False,
                    expected_max_credits=5000,
                    job_id="job_cancel_reserve",
                ),
                synthesizer=_synth_fail_during_reserve,
            )

        assert len(b0_reservation_ids) == 1
        with container.db.read_connection() as conn:
            rows_a = conn.execute(
                "SELECT reservation_id, status, est_credits "
                "FROM credit_ledger WHERE project_id = ?",
                ("proj_cancel_reserve",),
            ).fetchall()
        statuses_a = {str(r["reservation_id"]): str(r["status"]) for r in rows_a}
        # Block 0 cancelled during reserve (before dispatch) -> MUST be RELEASED.
        assert statuses_a[b0_reservation_ids[0]] == "RELEASED"
        # Dispatched failing block 1 -> UNKNOWN_OUTCOME (Hard Guardrail #3).
        unknown_a = sum(
            int(r["est_credits"]) for r in rows_a if str(r["status"]) == "UNKNOWN_OUTCOME"
        )
        assert all(
            status == "UNKNOWN_OUTCOME"
            for rid, status in statuses_a.items()
            if rid != b0_reservation_ids[0]
        )
        assert container.ledger.daily_spent_or_reserved() == spent_before + unknown_a
        spent_after_a = container.ledger.daily_spent_or_reserved()

        # Restore reserve before Part B.
        monkeypatch.setattr(container.ledger, "reserve", orig_reserve)

        # Part B: Cancel sibling while persisting BUDGET_RESERVED step.
        _seed_multiblock_project(
            container,
            project_id="proj_cancel_budget_step",
            model_id="eleven_v3",
            body_block_count=1,
            tts_suffix=" لغو ثبت بودجه",
        )
        budget_step_entered = asyncio.Event()
        orig_persist = runner._persist_step_async

        async def _slow_budget_persist(
            job_id: str, step_key: str, stage: JobStage, detail: dict[str, Any]
        ) -> None:
            if step_key == "audio_block_0" and stage == JobStage.BUDGET_RESERVED:
                budget_step_entered.set()
                await asyncio.sleep(0.5)
            await orig_persist(job_id, step_key, stage, detail)

        monkeypatch.setattr(runner, "_persist_step_async", _slow_budget_persist)

        async def _synth_fail_during_budget_step(block: AudioBlockSpec) -> bytes:
            if block.block_index == 1:
                await asyncio.wait_for(budget_step_entered.wait(), timeout=2.0)
                raise RuntimeError("boom_during_budget_reserved")
            return b"fLaC\x00\x00\x00\x22b0"

        with pytest.raises(PipelineExecutionError, match="boom_during_budget_reserved"):
            await runner.run(
                "proj_cancel_budget_step",
                PipelineRunOptions(
                    dry_run=False,
                    expected_max_credits=5000,
                    job_id="job_cancel_budget_step",
                ),
                synthesizer=_synth_fail_during_budget_step,
            )

        with container.db.read_connection() as conn:
            rows_b = conn.execute(
                "SELECT reservation_id, status, est_credits "
                "FROM credit_ledger WHERE project_id = ?",
                ("proj_cancel_budget_step",),
            ).fetchall()
        assert len(rows_b) >= 2
        statuses_b = [str(r["status"]) for r in rows_b]
        # Block 0 cancelled during BUDGET_RESERVED (pre-dispatch) -> RELEASED;
        # Dispatched failing block 1 -> UNKNOWN_OUTCOME (Hard Guardrail #3).
        assert "RELEASED" in statuses_b
        assert "RESERVED" not in statuses_b
        unknown_b = sum(
            int(r["est_credits"]) for r in rows_b if str(r["status"]) == "UNKNOWN_OUTCOME"
        )
        assert container.ledger.daily_spent_or_reserved() == spent_after_a + unknown_b
    finally:
        for timer in timers:
            timer.cancel()
            timer.join(timeout=1.0)
        await container.aclose()


async def test_runner_cancellation_during_cas_put_atomic_settles_and_commits_paid_spend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    container = build_container(_make_settings(tmp_path))
    timers: list[threading.Timer] = []
    try:
        runner = ModularPipelineRunner(container)

        # Part A: put_atomic succeeds after sibling cancellation -> MUST commit actual_credits.
        spec_ok = _seed_multiblock_project(
            container,
            project_id="proj_cancel_put_ok",
            model_id="eleven_v3",
            body_block_count=1,
            tts_suffix=" لغو حین ذخیره موفق",
        )
        block0_key = build_semantic_audio_blocks(spec_ok)[0].cache_key
        spent_before = container.ledger.daily_spent_or_reserved()

        put_entered = threading.Event()
        allow_put_finish = threading.Event()
        orig_put_atomic = container.cas.put_atomic

        def _slow_put_atomic(*args: Any, **kwargs: Any) -> dict[str, Any]:
            if kwargs.get("key") == block0_key:
                put_entered.set()
                allow_put_finish.wait(timeout=2.0)
            return orig_put_atomic(*args, **kwargs)

        monkeypatch.setattr(container.cas, "put_atomic", _slow_put_atomic)

        async def _synth_put_ok(block: AudioBlockSpec) -> dict[str, Any]:
            if block.block_index == 0:
                return {
                    "audio_bytes": b"fLaC\x00\x00\x00\x22paid_b0",
                    "actual_credits": 77,
                    "ext": "flac",
                }
            entered = await asyncio.to_thread(put_entered.wait, 2.0)
            assert entered, "Expected block 0 to enter cas.put_atomic()"
            timer = threading.Timer(0.03, allow_put_finish.set)
            timers.append(timer)
            timer.start()
            raise RuntimeError("boom_during_cas_put_ok")

        with pytest.raises(PipelineExecutionError, match="boom_during_cas_put_ok"):
            await runner.run(
                "proj_cancel_put_ok",
                PipelineRunOptions(
                    dry_run=False,
                    expected_max_credits=5000,
                    job_id="job_cancel_put_ok",
                ),
                synthesizer=_synth_put_ok,
            )

        assert container.cas.has(block0_key) is True
        with container.db.read_connection() as conn:
            rows_ok = conn.execute(
                "SELECT block_hash, status, est_credits, actual_credits "
                "FROM credit_ledger WHERE project_id = ?",
                ("proj_cancel_put_ok",),
            ).fetchall()
        b0_rows = [r for r in rows_ok if str(r["block_hash"]) == block0_key]
        other_rows = [r for r in rows_ok if str(r["block_hash"]) != block0_key]
        assert len(b0_rows) == 1
        assert str(b0_rows[0]["status"]) == "COMMITTED"
        assert int(b0_rows[0]["actual_credits"]) == 77
        # Sibling block 1 dispatched & raised RuntimeError -> UNKNOWN_OUTCOME (Hard Guardrail #3)
        assert all(str(r["status"]) == "UNKNOWN_OUTCOME" for r in other_rows)
        other_ok_unknown = sum(int(r["est_credits"]) for r in other_rows)
        assert container.ledger.daily_spent_or_reserved() == spent_before + 77 + other_ok_unknown

        # Part B: put_atomic raises after sibling cancellation -> MUST release reservation.
        spec_fail = _seed_multiblock_project(
            container,
            project_id="proj_cancel_put_fail",
            model_id="eleven_v3",
            body_block_count=1,
            tts_suffix=" لغو حین ذخیره ناموفق",
        )
        block0_fail_key = build_semantic_audio_blocks(spec_fail)[0].cache_key
        spent_after_part_a = container.ledger.daily_spent_or_reserved()

        put_fail_entered = threading.Event()
        allow_put_fail = threading.Event()

        def _failing_put_atomic(*args: Any, **kwargs: Any) -> dict[str, Any]:
            if kwargs.get("key") == block0_fail_key:
                put_fail_entered.set()
                allow_put_fail.wait(timeout=2.0)
                raise OSError("simulated_disk_full")
            return orig_put_atomic(*args, **kwargs)

        monkeypatch.setattr(container.cas, "put_atomic", _failing_put_atomic)

        async def _synth_put_fail(block: AudioBlockSpec) -> dict[str, Any]:
            if block.block_index == 0:
                return {
                    "audio_bytes": b"fLaC\x00\x00\x00\x22unwritten_b0",
                    "actual_credits": 88,
                    "ext": "flac",
                }
            entered = await asyncio.to_thread(put_fail_entered.wait, 2.0)
            assert entered, "Expected block 0 to enter failing cas.put_atomic()"
            timer = threading.Timer(0.03, allow_put_fail.set)
            timers.append(timer)
            timer.start()
            raise RuntimeError("boom_during_cas_put_fail")

        with pytest.raises(PipelineExecutionError, match="boom_during_cas_put_fail"):
            await runner.run(
                "proj_cancel_put_fail",
                PipelineRunOptions(
                    dry_run=False,
                    expected_max_credits=5000,
                    job_id="job_cancel_put_fail",
                ),
                synthesizer=_synth_put_fail,
            )

        # Part B: put_atomic raises after paid synthesis & sibling cancellation ->
        # Hard Guardrail #3: block 0 (already synthesized) MUST transition to UNKNOWN_OUTCOME
        # (conservatively counted toward daily spend), while failed sibling releases cleanly.
        assert container.cas.has(block0_fail_key) is False
        with container.db.read_connection() as conn:
            rows_fail = conn.execute(
                "SELECT block_hash, status, est_credits "
                "FROM credit_ledger WHERE project_id = ?",
                ("proj_cancel_put_fail",),
            ).fetchall()
        b0_rows_fail = [r for r in rows_fail if str(r["block_hash"]) == block0_fail_key]
        other_rows_fail = [r for r in rows_fail if str(r["block_hash"]) != block0_fail_key]
        assert len(b0_rows_fail) == 1
        assert str(b0_rows_fail[0]["status"]) == "UNKNOWN_OUTCOME"
        assert int(b0_rows_fail[0]["est_credits"]) == 88
        # Sibling block 1 also dispatched before raising -> UNKNOWN_OUTCOME (Hard Guardrail #3)
        assert all(str(r["status"]) == "UNKNOWN_OUTCOME" for r in other_rows_fail)
        other_fail_unknown = sum(int(r["est_credits"]) for r in other_rows_fail)
        assert container.ledger.daily_spent_or_reserved() >= spent_after_part_a + 88
        assert container.ledger.daily_spent_or_reserved() == (
            spent_after_part_a + int(b0_rows_fail[0]["est_credits"]) + other_fail_unknown
        )
    finally:
        for timer in timers:
            timer.cancel()
            timer.join(timeout=1.0)
        await container.aclose()


async def test_stitched_body_context_hash_invalidates_downstream_body_while_isolating_hook(
    tmp_path: Path,
) -> None:
    container = build_container(_make_settings(tmp_path))
    try:
        runner = ModularPipelineRunner(container)
        spec = _seed_multiblock_project(
            container,
            project_id="proj_stitch_cas",
            model_id="eleven_v4_turbo",
            body_block_count=2,
        )

        def _upsert(updated_spec: ProjectSpecV1) -> None:
            container.db.upsert_project(
                project_id=updated_spec.project_meta.id,
                title=updated_spec.project_meta.title,
                status=updated_spec.project_meta.status.value,
                spec_json=updated_spec.model_dump_json(),
                brand_kit_id=updated_spec.project_meta.brand_kit_id,
                ad_campaign_id=updated_spec.project_meta.ad_campaign_id,
            )

        synth_counter = 0

        async def _synth(
            block: AudioBlockSpec,
            previous_request_ids: list[str] | None = None,
        ) -> dict[str, Any]:
            nonlocal synth_counter
            synth_counter += 1
            return {
                "audio_bytes": b"fLaC\x00\x00\x00\x22" + f"s{synth_counter}".encode(),
                "alignment": {
                    "characters": ["ت", "س", "ت"],
                    "character_start_times_seconds": [0.0, 0.1, 0.2],
                    "character_end_times_seconds": [0.1, 0.2, 0.3],
                },
                "request_id": f"req_stitch_{synth_counter}",
                "ext": "flac",
            }

        # 1. Initial stitched run on eleven_v4_turbo caches Hook 0, Body 1, Body 2.
        r1 = await runner.run(
            "proj_stitch_cas",
            PipelineRunOptions(
                dry_run=False,
                expected_max_credits=5000,
                job_id="job_stitch_1",
                stitch_prosody=True,
            ),
            synthesizer=_synth,
        )
        assert r1.blocks_synthesized == 3
        assert r1.blocks_cached == 0
        keys_initial = [b["cache_key"] for b in r1.render_bundle["audio_blocks"]]

        # 2. Editing Hook 0 ONLY keeps Body 1 & Body 2 CAS keys identical (zero-cost Body reuse).
        hook_edited_beats = [
            b.model_copy(update={"tts_text": b.tts_text + " نسخه هوک جدید"})
            if b.id == "b0"
            else b
            for b in spec.beats
        ]
        spec_hook_edit = spec.model_copy(update={"beats": hook_edited_beats})
        _upsert(spec_hook_edit)

        blocks_hook_edit = build_semantic_audio_blocks(spec_hook_edit, stitch_body_context=True)
        assert blocks_hook_edit[0].cache_key != keys_initial[0]
        assert blocks_hook_edit[1].cache_key == keys_initial[1]
        assert blocks_hook_edit[2].cache_key == keys_initial[2]

        r2 = await runner.run(
            "proj_stitch_cas",
            PipelineRunOptions(
                dry_run=False,
                expected_max_credits=5000,
                job_id="job_stitch_2",
                stitch_prosody=True,
            ),
            synthesizer=_synth,
        )
        assert r2.blocks_synthesized == 1
        assert r2.blocks_cached == 2
        expected_hook_est = estimate_tts_credits(
            blocks_hook_edit[0].combined_tts_text, "eleven_v4_turbo"
        )
        assert r2.credits_estimated == expected_hook_est

        # 3. Editing Body 1 invalidates Body 2's CAS key BEFORE preflight and CAS lookup.
        body1_edited_beats = [
            b.model_copy(update={"tts_text": b.tts_text + " جمله جدید بدنه اول"})
            if b.id == "b1"
            else b
            for b in spec_hook_edit.beats
        ]
        spec_body1_edit = spec_hook_edit.model_copy(update={"beats": body1_edited_beats})
        _upsert(spec_body1_edit)

        blocks_body1_edit = build_semantic_audio_blocks(spec_body1_edit, stitch_body_context=True)
        assert blocks_body1_edit[0].cache_key == blocks_hook_edit[0].cache_key
        assert blocks_body1_edit[1].cache_key != keys_initial[1]
        assert blocks_body1_edit[2].cache_key != keys_initial[2]

        r3 = await runner.run(
            "proj_stitch_cas",
            PipelineRunOptions(
                dry_run=False,
                expected_max_credits=5000,
                job_id="job_stitch_3",
                stitch_prosody=True,
            ),
            synthesizer=_synth,
        )
        assert r3.blocks_cached == 1  # Hook 0 only
        assert r3.blocks_synthesized == 2  # Body 1 + downstream Body 2
        expected_body_est = estimate_tts_credits(
            blocks_body1_edit[1].combined_tts_text, "eleven_v4_turbo"
        ) + estimate_tts_credits(
            blocks_body1_edit[2].combined_tts_text, "eleven_v4_turbo"
        )
        assert r3.credits_estimated == expected_body_est

        # 4. Toggling stitch_prosody=False separates Body 2's cache key from stitched Body 2.
        blocks_unstitched = build_semantic_audio_blocks(spec_body1_edit, stitch_body_context=False)
        assert blocks_unstitched[0].cache_key == blocks_body1_edit[0].cache_key
        assert blocks_unstitched[1].cache_key == blocks_body1_edit[1].cache_key
        assert blocks_unstitched[2].cache_key != blocks_body1_edit[2].cache_key

        r4 = await runner.run(
            "proj_stitch_cas",
            PipelineRunOptions(
                dry_run=False,
                expected_max_credits=5000,
                job_id="job_stitch_4_off",
                stitch_prosody=False,
            ),
            synthesizer=_synth,
        )
        assert r4.blocks_cached == 2  # Hook 0 + Body 1 (no preceding Body block)
        assert r4.blocks_synthesized == 1  # Body 2 unstitched

        # 5. On eleven_v3 (stitching unsupported), context_hash stays "" regardless of flag.
        spec_v3 = _seed_multiblock_project(
            container,
            project_id="proj_v3_nostitch_cas",
            model_id="eleven_v3",
            body_block_count=2,
        )
        rv3_1 = await runner.run(
            "proj_v3_nostitch_cas",
            PipelineRunOptions(
                dry_run=False,
                expected_max_credits=5000,
                job_id="job_v3_ns_1",
                stitch_prosody=True,
            ),
            synthesizer=_synth,
        )
        assert rv3_1.blocks_synthesized == 3
        rv3_2 = await runner.run(
            "proj_v3_nostitch_cas",
            PipelineRunOptions(
                dry_run=False,
                expected_max_credits=5000,
                job_id="job_v3_ns_2",
                stitch_prosody=False,
            ),
            synthesizer=_synth,
        )
        assert rv3_2.blocks_cached == 3
        assert rv3_2.blocks_synthesized == 0

        v3_body1_edited = spec_v3.model_copy(
            update={
                "beats": [
                    b.model_copy(update={"tts_text": b.tts_text + " تغییر بدنه"})
                    if b.id == "b1"
                    else b
                    for b in spec_v3.beats
                ]
            }
        )
        _upsert(v3_body1_edited)
        rv3_3 = await runner.run(
            "proj_v3_nostitch_cas",
            PipelineRunOptions(
                dry_run=False,
                expected_max_credits=5000,
                job_id="job_v3_ns_3",
                stitch_prosody=True,
            ),
            synthesizer=_synth,
        )
        assert rv3_3.blocks_cached == 2  # Hook 0 + Body 2 unchanged on eleven_v3
        assert rv3_3.blocks_synthesized == 1  # Only Body 1 re-synthesized
    finally:
        await container.aclose()


async def test_runner_hybrid_v4_hook_and_v4_turbo_body_stitching_savings(tmp_path: Path) -> None:
    """Verify eleven_v4 hybrid routing uses eleven_v4 on Hook and eleven_v4_turbo on Body."""
    container = build_container(_make_settings(tmp_path))
    try:
        spec = _seed_multiblock_project(
            container,
            project_id="proj_hybrid_v4",
            model_id="eleven_v4",
            body_block_count=4,
        )
        runner = ModularPipelineRunner(container)
        seen: list[tuple[int, bool, str, list[str] | None]] = []

        async def _hybrid_synth(
            block: AudioBlockSpec,
            previous_request_ids: list[str] | None = None,
        ) -> dict[str, Any]:
            seen.append(
                (
                    block.block_index,
                    block.is_hook_block,
                    block.model_id,
                    list(previous_request_ids) if previous_request_ids is not None else None,
                )
            )
            return {
                "audio_bytes": b"fLaC\x00\x00\x00\x22" + f"hyb-{block.block_index}".encode(),
                "alignment": {
                    "characters": ["ت", "س", "ت"],
                    "character_start_times_seconds": [0.0, 0.1, 0.2],
                    "character_end_times_seconds": [0.1, 0.2, 0.3],
                },
                "request_id": f"req_hyb_{block.block_index}",
                "ext": "flac",
            }

        result = await runner.run(
            "proj_hybrid_v4",
            PipelineRunOptions(
                dry_run=False,
                expected_max_credits=5000,
                job_id="job_hybrid_v4",
                stitch_prosody=True,
                hybrid_hook_body=True,
            ),
            synthesizer=_hybrid_synth,
        )
        assert result.final_stage == JobStage.EXPORTED
        assert seen[0] == (0, True, "eleven_v4", None)
        assert seen[1] == (1, False, "eleven_v4_turbo", None)
        assert seen[2] == (2, False, "eleven_v4_turbo", ["req_hyb_1"])
        assert seen[3] == (3, False, "eleven_v4_turbo", ["req_hyb_1", "req_hyb_2"])
        assert seen[4] == (4, False, "eleven_v4_turbo", ["req_hyb_1", "req_hyb_2", "req_hyb_3"])

        # Compare hybrid cost against full eleven_v4 cost (Body is ~80% of chars -> ~40% savings).
        full_v4_blocks = build_semantic_audio_blocks(spec, hybrid_hook_body=False)
        full_v4_credits = sum(
            estimate_tts_credits(b.combined_tts_text, "eleven_v4") for b in full_v4_blocks
        )
        assert result.credits_spent < full_v4_credits * 0.65
    finally:
        await container.aclose()


async def test_v7_wave4_default_stitch_prosody_false_prevents_body_cas_cascade(
    tmp_path: Path,
) -> None:
    """Default PipelineRunOptions.stitch_prosody is False so editing 1 Body beat never cascades."""
    assert PipelineRunOptions().stitch_prosody is False

    container = build_container(_make_settings(tmp_path))
    try:
        runner = ModularPipelineRunner(container)
        spec = _seed_multiblock_project(
            container,
            project_id="proj_default_nostitch",
            model_id="eleven_v4_turbo",
            body_block_count=2,
        )

        synth_count = 0
        synth_beat_ids: list[tuple[str, ...]] = []

        async def _synth(block: AudioBlockSpec) -> dict[str, Any]:
            nonlocal synth_count
            synth_count += 1
            synth_beat_ids.append(tuple(block.beat_ids))
            tag = f"ns-{block.block_index}-{synth_count}".encode()
            return {
                "audio_bytes": b"fLaC\x00\x00\x00\x22" + tag,
                "alignment": {
                    "characters": ["ت", "س", "ت"],
                    "character_start_times_seconds": [0.0, 0.1, 0.2],
                    "character_end_times_seconds": [0.1, 0.2, 0.3],
                },
                "request_id": f"req_ns_{synth_count}",
                "ext": "flac",
            }

        # 1. Default options synthesize Hook 0, Body 1, Body 2 without prosody cascade hashing.
        r1 = await runner.run(
            "proj_default_nostitch",
            PipelineRunOptions(dry_run=False, expected_max_credits=5000, job_id="job_ns_1"),
            synthesizer=_synth,
        )
        assert r1.blocks_synthesized == 3
        assert r1.blocks_cached == 0
        assert set(synth_beat_ids) == {("b0",), ("b1",), ("b2",)}

        # 2. Edit Body 1 ONLY -> Hook 0 AND downstream Body 2 BOTH stay 0-credit CAS hits!
        edited_beats = [
            b.model_copy(update={"tts_text": b.tts_text + " ویرایش بدنه اول"})
            if b.id == "b1"
            else b
            for b in spec.beats
        ]
        updated_spec = spec.model_copy(update={"beats": edited_beats})
        container.db.upsert_project(
            project_id=updated_spec.project_meta.id,
            title=updated_spec.project_meta.title,
            status=updated_spec.project_meta.status.value,
            spec_json=updated_spec.model_dump_json(),
            brand_kit_id=updated_spec.project_meta.brand_kit_id,
            ad_campaign_id=updated_spec.project_meta.ad_campaign_id,
        )
        synth_beat_ids.clear()
        r2 = await runner.run(
            "proj_default_nostitch",
            PipelineRunOptions(dry_run=False, expected_max_credits=5000, job_id="job_ns_2"),
            synthesizer=_synth,
        )
        assert r2.blocks_cached == 2  # Hook 0 + Body 2 untouched!
        assert r2.blocks_synthesized == 1  # ONLY edited Body 1 re-synthesized!
        assert synth_beat_ids == [("b1",)]
    finally:
        await container.aclose()
