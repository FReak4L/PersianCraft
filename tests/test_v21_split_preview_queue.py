"""Strict TDD tests for PersianCraft v2.1 Split Preview IPC Queue, Worker, CLI & MCP Wiring."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import stat
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import yaml

from persiancraft.cli import _build_parser as build_cli_parser
from persiancraft.cli import main as cli_main
from persiancraft.compositor.linter import ProjectLinter
from persiancraft.core.container import StudioContainer, build_container
from persiancraft.core.db import serialize_project_spec_json
from persiancraft.core.domain import (
    AdCampaignSpec,
    AnchorPosition,
    AudioConfigSpec,
    BeatSpec,
    BrandKitSpec,
    DisclosureProfile,
    OverlayLayerSpec,
    OverlayLayerType,
    PluginKind,
    ProjectMeta,
    ProjectSpecV1,
    RectPx,
    SafeZonePolicy,
    VoiceProvenance,
)
from persiancraft.core.security import (
    clear_runtime_secrets,
    hash_password,
    register_runtime_secret,
)
from persiancraft.core.settings import Settings
from persiancraft.mcp_server import PersianCraftMcpToolset
from persiancraft.pipeline import preview_queue as preview_queue_mod
from persiancraft.pipeline.preview_queue import (
    JOB_ID_RE,
    PROJECT_ID_RE,
    FileQueuePreviewDispatcher,
    PreviewQueueError,
    PreviewQueueSecurityError,
    PreviewQueueTimeoutError,
    PreviewQueueWorker,
    _read_json_nofollow,
    _require_regex_id,
    _safe_child,
    compute_project_revision_digest,
    purge_stale_files,
)
from persiancraft.pipeline.runner import (
    ModularPipelineRunner,
    PipelineExecutionError,
    PipelineRunOptions,
)
from persiancraft.providers.render.cdp_ffmpeg import resolve_chrome_binary

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_settings(
    tmp_path: Path,
    *,
    split_render_worker: bool = True,
) -> Settings:
    return Settings(
        env="test",
        data_dir=tmp_path / "data",
        assets_dir=tmp_path / "assets",
        backups_dir=tmp_path / "backups",
        runtime_profile="6gb_studio",
        split_render_worker=split_render_worker,
        auth_disabled_in_tests=True,
        admin_username="admin",
        admin_password_hash=hash_password("TestPass!2026"),
        session_secret="test-session-secret-0123456789abcdef",
        min_free_disk_gib=0.01,
        min_free_ram_mib=1,
    )


def _seed_project(
    container: StudioContainer,
    project_id: str = "proj_pq_01",
) -> ProjectSpecV1:
    spec = ProjectSpecV1.model_validate(
        {
            "schema_version": "1.0",
            "project_meta": {
                "id": project_id,
                "title": "تست صف پیش‌نمایش دوواحدی",
                "lang": "fa",
                "style_pack_id": "blueprint_puppet",
                "typography_pack_id": "fa_bold_lalezar",
                "safe_zone_profile": "universal",
                "fps": 30,
            },
            "beats": [
                {
                    "id": "b0",
                    "index": 0,
                    "is_hook": True,
                    "display_text": "پیش‌نمایش ایمن بین واحد API و رندر.",
                    "tts_text": "پیش‌نمایش ایمن بین واحد API و رندر.",
                    "target_duration_ms": 2000,
                    "visual_mode": "vector_motion",
                },
                {
                    "id": "b1",
                    "index": 1,
                    "is_hook": False,
                    "display_text": "صف فایل اتمیک بدون نیاز به کروم در API.",
                    "tts_text": "صف فایل اتمیک بدون نیاز به کروم در API.",
                    "target_duration_ms": 2200,
                    "visual_mode": "vector_motion",
                },
            ],
            "audio_config": {
                "voice_provider": "elevenlabs_rest",
                "voice_id": "inf_persian_clone_01",
                "model_id": "eleven_v4_turbo",
            },
        }
    )
    container.db.upsert_project(
        project_id=spec.project_meta.id,
        title=spec.project_meta.title,
        status=spec.project_meta.status.value,
        spec_json=serialize_project_spec_json(spec),
        brand_kit_id=None,
        ad_campaign_id=None,
    )
    return spec


def _install_mock_preview(
    container: StudioContainer,
    monkeypatch: pytest.MonkeyPatch,
    *,
    calls: list[dict[str, Any]] | None = None,
    sleep_s: float = 0.0,
) -> None:
    render_plugin: Any = container.registry.resolve(PluginKind.RENDER)

    def _mock_exec(
        bundle_payload: dict[str, Any],
        output_path: Path,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if sleep_s > 0:
            time.sleep(sleep_s)
        if calls is not None:
            calls.append({"bundle": bundle_payload, "output_path": output_path, "kwargs": kwargs})
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"\xff\xd8\xff\xe0" + b"\x11" * 256)
        return {
            "output_path": str(output_path),
            "images": [str(output_path)],
            "bytes": output_path.stat().st_size,
            "preview_frames": list(kwargs.get("preview_frames") or []),
            "contact_sheet": kwargs.get("contact_sheet"),
            "elapsed_ms": 12,
        }

    monkeypatch.setattr(render_plugin, "execute_preview_frames", _mock_exec)


# ---------------------------------------------------------------------------
# 1. Validation & Path Containment Security Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "short",
        "../escape123",
        "dir/file1234",
        "dir\\file1234",
        "job_id\x00null",
        "job id spaces",
        "bad!char_1234",
        "a" * 65,
    ],
)
def test_validate_job_id_rejects_malicious_and_invalid_ids(bad_id: str) -> None:
    with pytest.raises(PreviewQueueSecurityError):
        _require_regex_id(bad_id, JOB_ID_RE, code="invalid_job_id", message="bad job_id")


@pytest.mark.parametrize(
    "bad_proj",
    ["", "../etc/passwd", "a/b", "a\\b", "proj\x00x", "proj space", "p" * 65],
)
def test_validate_project_id_rejects_invalid_ids(bad_proj: str) -> None:
    with pytest.raises(PreviewQueueSecurityError):
        _require_regex_id(
            bad_proj, PROJECT_ID_RE, code="invalid_project_id", message="bad project_id"
        )


def test_safe_child_rejects_traversal_and_symlinks(tmp_path: Path) -> None:
    base = tmp_path / "requests"
    base.mkdir()
    outside = tmp_path / "secret.json"
    outside.write_text('{"secret": 1}', encoding="utf-8")

    # Traversal names
    for bad_name in ("../secret.json", "sub/job.json", "sub\\job.json", "..", ".", "a\x00b.json"):
        with pytest.raises(PreviewQueueSecurityError):
            _safe_child(base, bad_name)

    # Symlink file inside base
    link_file = base / "pq_symlink_job_01.json"
    link_file.symlink_to(outside)
    with pytest.raises(PreviewQueueSecurityError):
        _safe_child(base, link_file.name)

    # Symlink base directory
    link_dir = tmp_path / "symlink_requests"
    link_dir.symlink_to(base)
    with pytest.raises(PreviewQueueSecurityError):
        _safe_child(link_dir, "pq_valid_job_01.json")


# ---------------------------------------------------------------------------
# 2. Dispatcher + Worker Round-Trip, Atomic Perms & Non-Mutation
# ---------------------------------------------------------------------------


async def test_dispatcher_worker_roundtrip_frame_and_contact_sheet_with_split_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    container = build_container(_make_settings(tmp_path, split_render_worker=True))
    calls: list[dict[str, Any]] = []
    try:
        _seed_project(container, "proj_roundtrip")
        _install_mock_preview(container, monkeypatch, calls=calls)

        queue_dir = container.settings.resolved_data_dir() / "preview_queue"
        dispatcher = FileQueuePreviewDispatcher(
            queue_dir,
            timeout_seconds=10.0,
            poll_interval_seconds=0.02,
        )
        worker = PreviewQueueWorker(container, queue_dir=queue_dir)
        runner = ModularPipelineRunner(container, preview_dispatcher=dispatcher)

        # Verify container.settings.split_render_worker stays True (never mutated globally)
        assert container.settings.split_render_worker is True

        # Spy compositor.compile to verify split preview builds the bundle ONCE (not 2x!)
        compile_calls = {"n": 0}
        orig_compile = container.compositor.compile

        def _spy_compile(*args: Any, **kwargs: Any) -> Any:
            compile_calls["n"] += 1
            return orig_compile(*args, **kwargs)

        monkeypatch.setattr(container.compositor, "compile", _spy_compile)

        # Start worker task handling 2 jobs (frame + contact_sheet)
        worker_task = asyncio.create_task(worker.run_forever(poll_ms=20, max_jobs=2))

        frame_res = await runner.generate_preview_frames(
            "proj_roundtrip",
            preview_frames=[0, 1200],
            aspect_ratio="9:16",
            frame_format="jpeg",
            jpeg_quality=88,
        )
        assert frame_res["ok"] is True
        assert frame_res["mode"] == "dispatched"
        assert frame_res["delegated_to"] == "persiancraft-render"
        assert frame_res["credits_spent"] == 0
        assert len(frame_res["images"]) == 1
        assert Path(frame_res["images"][0]).is_file()

        sheet_res = await runner.generate_hero_contact_sheet(
            "proj_roundtrip",
            cols=3,
            rows=2,
            aspect_ratio="16:9",
            frame_format="jpeg",
            jpeg_quality=84,
        )
        assert sheet_res["ok"] is True
        assert sheet_res["mode"] == "dispatched"
        assert sheet_res["aspect_ratio"] == "16:9"
        assert sheet_res["width"] == 1920
        assert sheet_res["height"] == 1080
        assert sheet_res["contact_sheet_path"] is not None
        assert Path(sheet_res["contact_sheet_path"]).is_file()

        processed_count = await worker_task
        assert processed_count == 2
        assert len(calls) == 2
        # 2 dispatched jobs -> exactly 2 compiles total (1 per job, never rebuilt 2x in worker!)
        assert compile_calls["n"] == 2
        assert container.settings.split_render_worker is True

        # Queue subdirectories must be completely clean after completion
        assert list((queue_dir / "requests").iterdir()) == []
        assert list((queue_dir / "processing").iterdir()) == []
        assert list((queue_dir / "responses").iterdir()) == []
    finally:
        await container.aclose()


async def test_request_and_response_files_use_0600_permissions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    container = build_container(_make_settings(tmp_path, split_render_worker=True))
    try:
        _seed_project(container, "proj_perms")
        _install_mock_preview(container, monkeypatch)
        queue_dir = container.settings.resolved_data_dir() / "preview_queue"
        dispatcher = FileQueuePreviewDispatcher(
            queue_dir,
            timeout_seconds=5.0,
            poll_interval_seconds=0.02,
        )
        worker = PreviewQueueWorker(container, queue_dir=queue_dir)

        # Enqueue via background task and inspect request file perms before worker claims it
        runner = ModularPipelineRunner(container, preview_dispatcher=dispatcher)
        dispatch_task = asyncio.create_task(
            runner.generate_preview_frames("proj_perms", preview_frames=[0])
        )

        req_files: list[Path] = []
        for _ in range(100):
            req_files = [p for p in (queue_dir / "requests").iterdir() if p.suffix == ".json"]
            if req_files:
                break
            await asyncio.sleep(0.01)
        assert len(req_files) == 1
        req_mode = stat.S_IMODE(req_files[0].lstat().st_mode)
        assert req_mode == 0o600

        # Process the request with worker and verify response file is written atomically
        assert await worker.process_once() is True
        res = await dispatch_task
        assert res["ok"] is True
    finally:
        await container.aclose()


# ---------------------------------------------------------------------------
# 3. Concurrent Double-Claim Prevention
# ---------------------------------------------------------------------------


async def test_concurrent_workers_never_double_claim_requests(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    container = build_container(_make_settings(tmp_path, split_render_worker=True))
    calls: list[dict[str, Any]] = []
    try:
        _seed_project(container, "proj_race")
        _install_mock_preview(container, monkeypatch, calls=calls, sleep_s=0.05)

        queue_dir = container.settings.resolved_data_dir() / "preview_queue"
        workers = [PreviewQueueWorker(container, queue_dir=queue_dir) for _ in range(4)]

        # Drop 1 request directly into requests/
        req_payload = {
            "schema_version": 1,
            "job_id": "pq_single_race_0001",
            "kind": "frame",
            "project_id": "proj_race",
            "output_path": None,
            "params": {
                "preview_frames": [0],
                "contact_sheet": None,
                "frame_format": "jpeg",
                "jpeg_quality": 85,
                "aspect_ratio": "9:16",
                "timeout_seconds": 10.0,
            },
            "created_at_utc": "2026-12-12T00:00:00+00:00",
        }
        (queue_dir / "requests" / "pq_single_race_0001.json").write_text(
            json.dumps(req_payload), encoding="utf-8"
        )

        outcomes = await asyncio.gather(*(w.process_once() for w in workers))
        assert outcomes.count(True) == 1
        assert outcomes.count(False) == 3
        assert len(calls) == 1

        # Now enqueue 6 distinct jobs and race 4 workers until drained
        calls.clear()
        for idx in range(6):
            jid = f"pq_batch_race_{idx:04d}"
            p = dict(req_payload, job_id=jid)
            (queue_dir / "requests" / f"{jid}.json").write_text(
                json.dumps(p), encoding="utf-8"
            )

        async def _drain(worker: PreviewQueueWorker) -> int:
            count = 0
            while await worker.process_once():
                count += 1
            return count

        counts = await asyncio.gather(*(_drain(w) for w in workers))
        assert sum(counts) == 6
        assert len(calls) == 6
    finally:
        await container.aclose()


# ---------------------------------------------------------------------------
# 4. Timeout, Worker Error Propagation & Secret Redaction
# ---------------------------------------------------------------------------


async def test_dispatcher_timeout_cleans_up_pending_request_and_raises_504(
    tmp_path: Path,
) -> None:
    container = build_container(_make_settings(tmp_path, split_render_worker=True))
    try:
        _seed_project(container, "proj_timeout")
        queue_dir = container.settings.resolved_data_dir() / "preview_queue"
        dispatcher = FileQueuePreviewDispatcher(
            queue_dir,
            timeout_seconds=0.18,
            poll_interval_seconds=0.02,
        )
        runner = ModularPipelineRunner(container, preview_dispatcher=dispatcher)

        with pytest.raises(PreviewQueueTimeoutError) as exc_info:
            await runner.generate_preview_frames("proj_timeout", preview_frames=[0])

        err = exc_info.value
        assert isinstance(err, PipelineExecutionError)
        assert err.status_code == 504
        assert err.code == "preview_queue_timeout"
        assert err.details["project_id"] == "proj_timeout"
        # Stale pending request must be cleaned up on timeout
        assert list((queue_dir / "requests").iterdir()) == []
    finally:
        await container.aclose()


async def test_worker_error_propagates_code_status_and_redacts_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_val = "sk_preview_worker_secret_99887766"
    register_runtime_secret(secret_val)
    container = build_container(_make_settings(tmp_path, split_render_worker=True))
    try:
        _seed_project(container, "proj_err_prop")
        render_plugin: Any = container.registry.resolve(PluginKind.RENDER)

        def _boom(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
            raise RuntimeError(f"chromium crashed with token={secret_val}")

        monkeypatch.setattr(render_plugin, "execute_preview_frames", _boom)

        queue_dir = container.settings.resolved_data_dir() / "preview_queue"
        dispatcher = FileQueuePreviewDispatcher(
            queue_dir,
            timeout_seconds=5.0,
            poll_interval_seconds=0.02,
        )
        worker = PreviewQueueWorker(container, queue_dir=queue_dir)
        runner = ModularPipelineRunner(container, preview_dispatcher=dispatcher)

        worker_task = asyncio.create_task(worker.run_forever(poll_ms=20, max_jobs=1))

        with pytest.raises(PreviewQueueError) as exc_info:
            await runner.generate_preview_frames("proj_err_prop", preview_frames=[0])

        await worker_task
        err = exc_info.value
        assert err.code == "preview_render_failed"
        assert err.status_code == 422
        assert secret_val not in str(err)
        assert "[REDACTED]" in str(err)
        assert list((queue_dir / "processing").iterdir()) == []
    finally:
        clear_runtime_secrets()
        await container.aclose()


# ---------------------------------------------------------------------------
# 5. Worker Security Rejections (Path Traversal & Symlinks) + Stale Purge
# ---------------------------------------------------------------------------


async def test_worker_rejects_escaped_output_path_and_skips_symlinks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    container = build_container(_make_settings(tmp_path, split_render_worker=True))
    calls: list[dict[str, Any]] = []
    try:
        _seed_project(container, "proj_sec_01")
        _install_mock_preview(container, monkeypatch, calls=calls)
        queue_dir = container.settings.resolved_data_dir() / "preview_queue"
        worker = PreviewQueueWorker(container, queue_dir=queue_dir)

        # 1. Symlink inside requests/ MUST be skipped (never executed, never followed)
        outside_req = tmp_path / "outside_req.json"
        outside_req.write_text("{}", encoding="utf-8")
        symlink_req = queue_dir / "requests" / "pq_symlink_attack01.json"
        symlink_req.symlink_to(outside_req)
        assert await worker.process_once() is False
        assert calls == []
        symlink_req.unlink()

        # 2. Request with output_path escaping data_dir MUST fail with invalid_preview_path
        escaped_path = str((tmp_path / "escaped_preview.jpg").resolve())
        bad_req = {
            "schema_version": 1,
            "job_id": "pq_escape_path_01",
            "kind": "frame",
            "project_id": "proj_sec_01",
            "output_path": escaped_path,
            "params": {
                "preview_frames": [0],
                "contact_sheet": None,
                "frame_format": "jpeg",
                "jpeg_quality": 85,
                "aspect_ratio": "9:16",
                "timeout_seconds": 10.0,
            },
            "created_at_utc": "2026-12-12T00:00:00+00:00",
        }
        (queue_dir / "requests" / "pq_escape_path_01.json").write_text(
            json.dumps(bad_req), encoding="utf-8"
        )
        assert await worker.process_once() is True
        assert calls == []
        assert not Path(escaped_path).exists()

        resp_path = queue_dir / "responses" / "pq_escape_path_01.json"
        assert resp_path.is_file()
        resp = json.loads(resp_path.read_text(encoding="utf-8"))
        assert resp["ok"] is False
        assert resp["error"]["code"] == "invalid_preview_path"
        assert resp["error"]["status_code"] == 400
    finally:
        await container.aclose()


def test_purge_stale_files_cleans_old_entries_preserves_fresh_and_skips_symlinks(
    tmp_path: Path,
) -> None:
    queue_dir = tmp_path / "preview_queue"
    for sub in ("requests", "responses", "processing"):
        (queue_dir / sub).mkdir(parents=True, exist_ok=True)

    now = time.time()
    old_ts = now - 7200
    fresh_ts = now - 5

    old_req = queue_dir / "requests" / "pq_old_req_0001.json"
    fresh_req = queue_dir / "requests" / "pq_fresh_req_01.json"
    old_proc = queue_dir / "processing" / "pq_old_proc_001.json"
    old_resp = queue_dir / "responses" / "pq_old_resp_001.json"
    for p in (old_req, fresh_req, old_proc, old_resp):
        p.write_text("{}", encoding="utf-8")

    os.utime(old_req, (old_ts, old_ts))
    os.utime(old_proc, (old_ts, old_ts))
    os.utime(old_resp, (old_ts, old_ts))
    os.utime(fresh_req, (fresh_ts, fresh_ts))

    # Symlink to external file must NOT be followed or delete its target
    target = tmp_path / "important_target.json"
    target.write_text("keep", encoding="utf-8")
    link = queue_dir / "requests" / "pq_symlink_0001.json"
    link.symlink_to(target)

    counts = purge_stale_files(queue_dir, max_age_seconds=3600, now=now)
    assert counts["requests"] == 1
    assert counts["processing"] == 1
    assert counts["responses"] == 1
    assert counts["total"] == 3
    assert counts["skipped_symlinks"] == 1

    assert not old_req.exists()
    assert not old_proc.exists()
    assert not old_resp.exists()
    assert fresh_req.is_file()
    assert target.read_text(encoding="utf-8") == "keep"


# ---------------------------------------------------------------------------
# 6. MCP Server Wiring & CLI `preview-worker` Subcommand
# ---------------------------------------------------------------------------


async def test_mcp_toolset_preserves_default_split_block_and_supports_file_queue(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    container = build_container(_make_settings(tmp_path, split_render_worker=True))
    try:
        _seed_project(container, "proj_mcp_pq")
        _install_mock_preview(container, monkeypatch)

        # Default PersianCraftMcpToolset(split_container) still blocks with 409
        default_toolset = PersianCraftMcpToolset(container)
        blocked = await default_toolset.preview_frame("proj_mcp_pq", timestamps_ms="0")
        assert blocked["ok"] is False
        assert blocked["error"]["code"] == "split_render_worker_blocked"
        assert blocked["error"]["status_code"] == 409

        # With enable_file_queue=True, FileQueuePreviewDispatcher is auto-wired
        queued_toolset = PersianCraftMcpToolset(container, enable_file_queue=True)
        worker = PreviewQueueWorker(container)
        worker_task = asyncio.create_task(worker.run_forever(poll_ms=20, max_jobs=1))

        res = await queued_toolset.preview_frame("proj_mcp_pq", timestamps_ms="0,500")
        await worker_task
        assert res["ok"] is True
        assert res["mode"] == "dispatched"
        assert res["credits_spent"] == 0
        assert len(res["images"]) == 1
        assert Path(res["images"][0]).is_file()
    finally:
        await container.aclose()


def test_cli_preview_worker_parser_and_once_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = build_cli_parser()
    parsed = parser.parse_args(
        [
            "preview-worker",
            "--once",
            "--poll-ms",
            "75",
            "--max-jobs",
            "3",
            "--queue-dir",
            str(tmp_path / "q"),
            "--purge-stale-seconds",
            "120",
        ]
    )
    assert parsed.cmd == "preview-worker"
    assert parsed.once is True
    assert parsed.poll_ms == 75
    assert parsed.max_jobs == 3
    assert parsed.queue_dir == str(tmp_path / "q")
    assert parsed.purge_stale_seconds == 120.0

    # Prepare container + queued request, then invoke CLI `preview-worker --once`
    settings = _make_settings(tmp_path, split_render_worker=True)
    container = build_container(settings)
    _seed_project(container, "proj_cli_worker")
    _install_mock_preview(container, monkeypatch)

    queue_dir = settings.resolved_data_dir() / "preview_queue"
    (queue_dir / "requests").mkdir(parents=True, exist_ok=True)
    req_path = queue_dir / "requests" / "pq_cli_once_0001.json"
    req_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "job_id": "pq_cli_once_0001",
                "kind": "frame",
                "project_id": "proj_cli_worker",
                "output_path": None,
                "params": {
                    "preview_frames": [0],
                    "contact_sheet": None,
                    "frame_format": "jpeg",
                    "jpeg_quality": 85,
                    "aspect_ratio": "9:16",
                    "timeout_seconds": 15.0,
                },
                "created_at_utc": "2026-12-12T00:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr("persiancraft.cli.build_container", lambda _cfg=None: container)

    # Invalid --poll-ms returns exit code 2
    rc_bad = cli_main(["preview-worker", "--once", "--poll-ms", "1"])
    assert rc_bad == 2
    capsys.readouterr()

    # Valid --once processes the queued job and writes response JSON
    rc = cli_main(
        [
            "preview-worker",
            "--once",
            "--queue-dir",
            str(queue_dir),
            "--purge-stale-seconds",
            "3600",
        ]
    )
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["ok"] is True
    assert out_json["mode"] == "once"
    assert out_json["processed"] == 1

    resp_path = queue_dir / "responses" / "pq_cli_once_0001.json"
    assert resp_path.is_file()
    resp_data = json.loads(resp_path.read_text(encoding="utf-8"))
    assert resp_data["ok"] is True
    assert len(resp_data["result"]["images"]) == 1


# ---------------------------------------------------------------------------
# 7. REAL Live Headless Chrome 159 End-to-End Split IPC Preview Render
# ---------------------------------------------------------------------------


async def test_live_chrome_end_to_end_split_preview_frame_across_thread_worker(
    tmp_path: Path,
) -> None:
    chrome_bin = resolve_chrome_binary()
    node_bin = shutil.which("node")
    ffmpeg_bin = shutil.which("ffmpeg")
    if chrome_bin is None or node_bin is None or ffmpeg_bin is None:
        pytest.skip("Headless Chrome, Node.js, or FFmpeg binary not available in test environment")

    settings = _make_settings(tmp_path, split_render_worker=True)
    api_container = build_container(settings)
    worker_container = build_container(settings)
    worker_errors: list[BaseException] = []
    worker_processed: list[int] = []

    try:
        _seed_project(api_container, "proj_live_split_chrome")
        queue_dir = settings.resolved_data_dir() / "preview_queue"

        def _worker_thread_main() -> None:
            try:
                worker = PreviewQueueWorker(worker_container, queue_dir=queue_dir)
                count = asyncio.run(worker.run_forever(poll_ms=25, max_jobs=1))
                worker_processed.append(count)
            except BaseException as exc:  # pragma: no cover - surfaced in assertion
                worker_errors.append(exc)

        thread = threading.Thread(target=_worker_thread_main, daemon=True)
        thread.start()

        dispatcher = FileQueuePreviewDispatcher(
            queue_dir,
            timeout_seconds=60.0,
            poll_interval_seconds=0.05,
        )
        api_runner = ModularPipelineRunner(api_container, preview_dispatcher=dispatcher)

        res = await api_runner.generate_preview_frames(
            "proj_live_split_chrome",
            preview_frames=[0],
            aspect_ratio="9:16",
            frame_format="jpeg",
            jpeg_quality=85,
            timeout_seconds=60.0,
        )

        thread.join(timeout=15.0)
        assert not thread.is_alive(), "Background preview worker thread did not finish"
        assert worker_errors == [], f"Worker thread raised: {worker_errors}"
        assert worker_processed == [1]

        assert res["ok"] is True
        assert res["mode"] == "dispatched"
        assert res["delegated_to"] == "persiancraft-render"
        assert res["credits_spent"] == 0
        assert res["width"] == 1080
        assert res["height"] == 1920
        assert len(res["images"]) >= 1

        img_path = Path(res["images"][0])
        assert img_path.is_file()
        raw = img_path.read_bytes()
        assert len(raw) > 1024
        assert raw[:2] == b"\xff\xd8"  # Valid JPEG SOI header
    finally:
        await api_container.aclose()
        await worker_container.aclose()


# ---------------------------------------------------------------------------
# 8. GitHub Actions Workflow v2.0 Contract & Injection Guard
# ---------------------------------------------------------------------------


def test_render_studio_workflow_v20_inputs_and_zero_shell_interpolation() -> None:
    wf_path = REPO_ROOT / ".github" / "workflows" / "render-studio.yml"
    raw_text = wf_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text)

    assert data["permissions"] == {"contents": "read"}
    on_block = data.get("on") or data.get(True)
    inputs = on_block["workflow_dispatch"]["inputs"]

    assert inputs["aspect_ratio"]["type"] == "choice"
    assert inputs["aspect_ratio"]["default"] == "9:16"
    assert inputs["aspect_ratio"]["options"] == ["9:16", "16:9", "1:1", "4:5"]

    assert inputs["style_pack_id"]["type"] == "string"
    assert inputs["style_pack_id"]["default"] == "editorial_noir_gold"
    assert (
        Path(__file__).resolve().parents[1]
        / "config"
        / "style_packs"
        / f"{inputs['style_pack_id']['default']}.json"
    ).is_file()

    expected_scenes = [
        "blueprint_puppet",
        "kinetic_typo",
        "photo_kenburns",
        "split_compare",
        "data_kpi_chart",
        "whiteboard_stroke",
        "depth_cutout",
        "code_walkthrough",
        "comic_drama",
        "product_showcase",
    ]
    assert inputs["scene_type"]["type"] == "choice"
    assert inputs["scene_type"]["default"] == "blueprint_puppet"
    assert inputs["scene_type"]["options"] == expected_scenes

    registry_src = (REPO_ROOT / "renderer" / "scenes" / "registry.mjs").read_text(encoding="utf-8")
    for scene_id in inputs["scene_type"]["options"]:
        assert f'"{scene_id}"' in registry_src

    sz_options = inputs["safe_zone_profile"]["options"]
    assert "aparat_16x9" in sz_options
    assert "telegram" in sz_options
    assert "triple_safe" in sz_options

    # Zero ${{ inputs.* }} interpolation inside any `run:` block
    for job in data["jobs"].values():
        for step in job["steps"]:
            run_script = step.get("run", "")
            assert "${{ inputs." not in run_script


async def test_render_studio_workflow_watermark_passes_linter_across_safe_zones(
    tmp_path: Path,
) -> None:
    """Dynamic safe-zone watermark rect passes ProjectLinter (0 R08) across all profiles."""
    safe_zones_cfg = json.loads(
        (REPO_ROOT / "config" / "safe_zones.json").read_text(encoding="utf-8")
    )
    safe_zones_by_aspect = {
        "9:16": {"youtube_shorts", "instagram_reels", "tiktok", "universal", "triple_safe"},
        "16:9": {"youtube_16x9", "aparat_16x9"},
        "1:1": {"square_1x1"},
        "4:5": {"instagram_feed_4x5"},
    }
    default_safe_zone_by_aspect = {
        "9:16": "universal",
        "16:9": "youtube_16x9",
        "1:1": "square_1x1",
        "4:5": "instagram_feed_4x5",
    }
    cases = [
        ("9:16", "triple_safe"),
        ("9:16", "universal"),
        ("9:16", "telegram"),
        ("16:9", "youtube_16x9"),
        ("16:9", "aparat_16x9"),
        ("16:9", "telegram"),
        ("1:1", "square_1x1"),
        ("4:5", "instagram_feed_4x5"),
        ("16:9", "triple_safe"),
    ]
    container = build_container(_make_settings(tmp_path, split_render_worker=False))
    linter = ProjectLinter()
    runner = ModularPipelineRunner(container)
    try:
        for aspect_ratio, raw_safe_zone in cases:
            safe_zone_profile = (
                raw_safe_zone
                if raw_safe_zone in safe_zones_by_aspect[aspect_ratio]
                else default_safe_zone_by_aspect[aspect_ratio]
            )
            sa_cfg = safe_zones_cfg["profiles"][safe_zone_profile]["safe_area"]
            wm_x = sa_cfg["x"] + 12
            wm_y = sa_cfg["y"] + 12
            wm_w = min(160, max(1, (sa_cfg["x"] + sa_cfg["width"]) - wm_x))
            wm_h = min(64, max(1, (sa_cfg["y"] + sa_cfg["height"]) - wm_y))
            wm_rect = RectPx(x=wm_x, y=wm_y, width=wm_w, height=wm_h)

            bk = BrandKitSpec(
                id="gh_channel",
                name="PersianCraft GitHub Runner",
                style_pack_id="editorial_noir_gold",
                safe_zone_profile=safe_zone_profile,
                watermark_layer=OverlayLayerSpec(
                    id="channel_wm",
                    layer_type=OverlayLayerType.WATERMARK,
                    anchor=AnchorPosition.TOP_LEFT,
                    margin_x=wm_x,
                    margin_y=wm_y,
                    rect=wm_rect,
                    opacity=0.8,
                    safe_zone_policy=SafeZonePolicy.STRICT,
                    props={"label": "PersianCraft", "width": wm_w, "height": wm_h},
                ),
            )
            container.db.upsert_brand_kit(bk.id, bk.name, bk.model_dump_json())
            ad = AdCampaignSpec(
                id="gh_sponsor",
                name="GitHub Action Sponsor",
                sponsor_name="PersianCraft Cloud",
                enabled=True,
                placement="lower_third",
                cta_text="Sponsor: PersianCraft Cloud",
                promo_code="PERSIAN50",
                audio_duck_db=-8.0,
                sets_paid_product_placement=True,
            )
            container.db.upsert_ad_campaign(
                ad.id, ad.name, ad.sponsor_name, ad.enabled, ad.model_dump_json()
            )
            spec = ProjectSpecV1(
                project_meta=ProjectMeta(
                    id="gh_preview_001",
                    title="تست زنده زیرساخت ماژولار PersianCraft",
                    lang="fa",
                    brand_kit_id=bk.id,
                    ad_campaign_id=ad.id,
                    style_pack_id="editorial_noir_gold",
                    aspect_ratio=aspect_ratio,  # type: ignore[arg-type]
                    safe_zone_profile=safe_zone_profile,  # type: ignore[arg-type]
                    fps=60,
                ),
                beats=[
                    BeatSpec(
                        id="b0",
                        index=0,
                        is_hook=True,
                        display_text="چرا این معماری ۹لایه هر واترمارک و تبلیغی را مدیریت می‌کند؟",
                        tts_text="چرا این معماری ۹لایه هر واترمارک و تبلیغی را مدیریت می‌کند؟",
                        target_duration_ms=2500,
                        scene_type="blueprint_puppet",
                    ),
                    BeatSpec(
                        id="b1",
                        index=1,
                        is_hook=False,
                        display_text=(
                            "با PersianCraft بدون دستکاری هسته، اسپانسر و کپشن فارسی اضافه کن."
                        ),
                        tts_text=(
                            "با PersianCraft بدون دستکاری هسته، اسپانسر و کپشن فارسی اضافه کن."
                        ),
                        target_duration_ms=3000,
                        scene_type="blueprint_puppet",
                    ),
                ],
                audio_config=AudioConfigSpec(
                    voice_provider="elevenlabs_rest",
                    voice_id="inf_persian_preview",
                    model_id="eleven_v4_turbo",
                ),
                disclosure=DisclosureProfile(
                    voice_provenance=VoiceProvenance.OWN_CLONE,
                    has_paid_product_placement=True,
                ),
            )
            container.db.upsert_project(
                spec.project_meta.id,
                spec.project_meta.title,
                spec.project_meta.status.value,
                spec.model_dump_json(),
                brand_kit_id=bk.id,
                ad_campaign_id=ad.id,
            )
            graph = container.compositor.compile(
                spec,
                brand_kit=bk,
                ad_campaign=ad,
                safe_zones_path=container.safe_zones_path(),
            )
            report = linter.lint(spec, graph)
            r08_issues = [i for i in report.issues if i.rule_id == "R08_SAFE_ZONE_VIOLATION"]
            assert r08_issues == [], f"R08 failed for ({aspect_ratio}, {raw_safe_zone})"
            assert report.passed is True
            res = await runner.run(
                "gh_preview_001",
                PipelineRunOptions(dry_run=True, aspect_ratio=aspect_ratio),  # type: ignore[arg-type]
            )
            assert res.qa_passed is True
    finally:
        await container.aclose()


# ---------------------------------------------------------------------------
# 9. CodeRabbit PR #23 Hardening Tests (Findings #6, #7, #8, #9, #10)
# ---------------------------------------------------------------------------


def test_read_json_nofollow_rejects_fifo_without_blocking(tmp_path: Path) -> None:
    """Finding #6: O_NONBLOCK prevents hanging when opening a malicious FIFO queue file."""
    if not hasattr(os, "mkfifo"):
        pytest.skip("POSIX mkfifo not available on this platform")
    fifo_path = tmp_path / "pq_fifo_stall_01.json"
    os.mkfifo(fifo_path)

    t0 = time.monotonic()
    with pytest.raises(PreviewQueueSecurityError) as exc_info:
        _read_json_nofollow(fifo_path)
    elapsed = time.monotonic() - t0

    assert exc_info.value.code == "invalid_queue_file"
    assert elapsed < 1.0


async def test_dispatcher_cancel_during_enqueue_settles_write_before_unlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding #7: Cancelling mid-enqueue settles the write thread first and unlinks req_path."""
    queue_dir = tmp_path / "preview_queue"
    dispatcher = FileQueuePreviewDispatcher(
        queue_dir,
        timeout_seconds=5.0,
        poll_interval_seconds=0.02,
    )

    real_write = preview_queue_mod._write_json_atomic_secure
    write_started = threading.Event()
    allow_write_finish = threading.Event()
    write_completed = threading.Event()

    def _delayed_write(target_path: Path, payload: dict[str, Any]) -> None:
        write_started.set()
        allow_write_finish.wait(timeout=5.0)
        real_write(target_path, payload)
        write_completed.set()

    monkeypatch.setattr(preview_queue_mod, "_write_json_atomic_secure", _delayed_write)

    task = asyncio.create_task(
        dispatcher(
            bundle_payload={"project_id": "proj_cancel_01"},
            preview_frames=[0],
            job_id="pq_cancel_settle_01",
        )
    )
    # Wait until background thread is actively inside the enqueue write
    while not write_started.is_set():
        await asyncio.sleep(0.005)

    task.cancel()
    await asyncio.sleep(0.03)
    # Release the background write thread AFTER cancellation was requested
    allow_write_finish.set()

    with pytest.raises(asyncio.CancelledError):
        await task

    assert write_completed.is_set()
    # Orphaned request file MUST NOT remain after settled cleanup
    assert not (queue_dir / "requests" / "pq_cancel_settle_01.json").exists()
    assert list((queue_dir / "requests").iterdir()) == []


async def test_worker_rejects_directory_and_derived_symlink_output_cwe61(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding #8: Rejects CWE-61 symlinks planted at derived filenames inside output dirs."""
    container = build_container(_make_settings(tmp_path, split_render_worker=True))
    calls: list[dict[str, Any]] = []
    try:
        _seed_project(container, "proj_cwe61")
        _install_mock_preview(container, monkeypatch, calls=calls)
        queue_dir = container.settings.resolved_data_dir() / "preview_queue"
        worker = PreviewQueueWorker(container, queue_dir=queue_dir)

        outside_target = tmp_path / "outside_victim.jpg"
        outside_target.write_bytes(b"ORIGINAL_SENSITIVE_DATA")

        # Case 1: output_path is a directory containing symlink at contact_sheet.jpg
        dir_with_symlink = container.settings.resolved_data_dir() / "previews" / "cwe61_dir"
        dir_with_symlink.mkdir(parents=True, exist_ok=True)
        (dir_with_symlink / "contact_sheet.jpg").symlink_to(outside_target)

        req_dir_attack = {
            "schema_version": 1,
            "job_id": "pq_cwe61_dir_0001",
            "kind": "contact_sheet",
            "project_id": "proj_cwe61",
            "output_path": str(dir_with_symlink),
            "params": {
                "preview_frames": None,
                "contact_sheet": [3, 2],
                "frame_format": "jpeg",
                "jpeg_quality": 85,
                "aspect_ratio": "9:16",
                "timeout_seconds": 10.0,
            },
            "created_at_utc": "2026-12-12T00:00:00+00:00",
        }
        (queue_dir / "requests" / "pq_cwe61_dir_0001.json").write_text(
            json.dumps(req_dir_attack), encoding="utf-8"
        )
        assert await worker.process_once() is True
        assert calls == []
        assert outside_target.read_bytes() == b"ORIGINAL_SENSITIVE_DATA"
        resp1 = json.loads(
            (queue_dir / "responses" / "pq_cwe61_dir_0001.json").read_text(encoding="utf-8")
        )
        assert resp1["ok"] is False
        assert resp1["error"]["code"] == "symlink_not_allowed"
        assert resp1["error"]["status_code"] == 400

        # Case 2: output_path is a regular image path, but derived multi-frame filename is a symlink
        sibling_dir = container.settings.resolved_data_dir() / "previews" / "cwe61_multi"
        sibling_dir.mkdir(parents=True, exist_ok=True)
        (sibling_dir / "hero_f0000ms.jpg").symlink_to(outside_target)
        req_multi_attack = {
            "schema_version": 1,
            "job_id": "pq_cwe61_multi_01",
            "kind": "frame",
            "project_id": "proj_cwe61",
            "output_path": str(sibling_dir / "hero.jpg"),
            "params": {
                "preview_frames": [0, 1200],
                "contact_sheet": None,
                "frame_format": "jpeg",
                "jpeg_quality": 85,
                "aspect_ratio": "9:16",
                "timeout_seconds": 10.0,
            },
            "created_at_utc": "2026-12-12T00:00:00+00:00",
        }
        (queue_dir / "requests" / "pq_cwe61_multi_01.json").write_text(
            json.dumps(req_multi_attack), encoding="utf-8"
        )
        assert await worker.process_once() is True
        assert calls == []
        assert outside_target.read_bytes() == b"ORIGINAL_SENSITIVE_DATA"
        resp2 = json.loads(
            (queue_dir / "responses" / "pq_cwe61_multi_01.json").read_text(encoding="utf-8")
        )
        assert resp2["ok"] is False
        assert resp2["error"]["code"] == "symlink_not_allowed"

        # Case 3: Clean directory inside data_dir resolves safely to concrete contact_sheet.jpg
        clean_dir = container.settings.resolved_data_dir() / "previews" / "cwe61_clean"
        clean_dir.mkdir(parents=True, exist_ok=True)
        req_clean = dict(
            req_dir_attack,
            job_id="pq_cwe61_clean_01",
            output_path=str(clean_dir),
        )
        (queue_dir / "requests" / "pq_cwe61_clean_01.json").write_text(
            json.dumps(req_clean), encoding="utf-8"
        )
        assert await worker.process_once() is True
        assert len(calls) == 1
        assert Path(calls[0]["output_path"]) == (clean_dir / "contact_sheet.jpg").resolve()
        resp3 = json.loads(
            (queue_dir / "responses" / "pq_cwe61_clean_01.json").read_text(encoding="utf-8")
        )
        assert resp3["ok"] is True
    finally:
        await container.aclose()


async def test_revision_mismatch_returns_409_and_attempt_id_isolates_reused_job_id(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding #9 + Arch #6: Enforces spec revision binding (409) and per-attempt isolation."""
    container = build_container(_make_settings(tmp_path, split_render_worker=True))
    calls: list[dict[str, Any]] = []
    try:
        spec = _seed_project(container, "proj_rev_01")
        _install_mock_preview(container, monkeypatch, calls=calls)
        queue_dir = container.settings.resolved_data_dir() / "preview_queue"
        dispatcher = FileQueuePreviewDispatcher(
            queue_dir,
            timeout_seconds=5.0,
            poll_interval_seconds=0.02,
        )
        worker = PreviewQueueWorker(container, queue_dir=queue_dir)
        runner = ModularPipelineRunner(container, preview_dispatcher=dispatcher)

        # 1. Pre-existing stale response for a reused explicit job_id MUST be purged before enqueue
        stale_resp_path = queue_dir / "responses" / "pq_reused_id_0001.json"
        stale_resp_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "job_id": "pq_reused_id_0001",
                    "project_id": "proj_rev_01",
                    "attempt_id": "stale_old_attempt_id",
                    "ok": True,
                    "result": {"images": ["/stale/old.jpg"], "stale": True},
                }
            ),
            encoding="utf-8",
        )
        worker_task = asyncio.create_task(worker.run_forever(poll_ms=15, max_jobs=1))
        fresh_res = await dispatcher(
            bundle_payload={"project_id": "proj_rev_01"},
            preview_frames=[0],
            job_id="pq_reused_id_0001",
            expected_spec_digest=compute_project_revision_digest(spec),
        )
        await worker_task
        assert fresh_res["ok"] is True
        assert fresh_res.get("stale") is None
        assert len(calls) == 1

        # 2. _unwrap_response MUST reject mismatched attempt_id and mismatched project_id
        with pytest.raises(PreviewQueueError) as bad_attempt_exc:
            FileQueuePreviewDispatcher._unwrap_response(
                "pq_reused_id_0001",
                "proj_rev_01",
                {
                    "job_id": "pq_reused_id_0001",
                    "project_id": "proj_rev_01",
                    "attempt_id": "wrong_attempt",
                    "ok": True,
                    "result": {"images": ["/x.jpg"]},
                },
                expected_attempt_id="expected_attempt",
            )
        assert bad_attempt_exc.value.status_code == 502
        assert bad_attempt_exc.value.code == "preview_dispatch_invalid_response"

        with pytest.raises(PreviewQueueError) as bad_proj_exc:
            FileQueuePreviewDispatcher._unwrap_response(
                "pq_reused_id_0001",
                "proj_rev_01",
                {
                    "job_id": "pq_reused_id_0001",
                    "project_id": "other_project",
                    "attempt_id": "expected_attempt",
                    "ok": True,
                    "result": {"images": ["/x.jpg"]},
                },
                expected_attempt_id="expected_attempt",
            )
        assert bad_proj_exc.value.status_code == 502
        assert bad_proj_exc.value.code == "preview_dispatch_invalid_response"

        # 3. Mutating project spec after dispatch but before worker execution MUST return 409
        calls.clear()
        dispatch_task = asyncio.create_task(
            runner.generate_preview_frames("proj_rev_01", preview_frames=[0])
        )
        for _ in range(100):
            if any(p.suffix == ".json" for p in (queue_dir / "requests").iterdir()):
                break
            await asyncio.sleep(0.01)

        mutated = spec.model_copy(deep=True)
        mutated.beats[0].display_text = "متن تغییر یافته بعد از ارسال درخواست پیش‌نمایش"
        container.db.upsert_project(
            project_id=mutated.project_meta.id,
            title=mutated.project_meta.title,
            status=mutated.project_meta.status.value,
            spec_json=serialize_project_spec_json(mutated),
            brand_kit_id=None,
            ad_campaign_id=None,
        )

        assert await worker.process_once() is True
        assert calls == []  # Render MUST NOT execute on stale revision

        with pytest.raises(PreviewQueueError) as rev_exc:
            await dispatch_task
        assert rev_exc.value.status_code == 409
        assert rev_exc.value.code == "preview_project_revision_mismatch"
        assert rev_exc.value.details["project_id"] == "proj_rev_01"
    finally:
        await container.aclose()


async def test_worker_publish_retry_claim_preservation_and_run_forever_resilience(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding #10: Retries response publish without re-rendering, preserves claim on failure,
    and keeps run_forever alive across transient OSErrors."""
    container = build_container(_make_settings(tmp_path, split_render_worker=True))
    calls: list[dict[str, Any]] = []
    try:
        _seed_project(container, "proj_pub_retry")
        _install_mock_preview(container, monkeypatch, calls=calls)
        queue_dir = container.settings.resolved_data_dir() / "preview_queue"
        worker = PreviewQueueWorker(container, queue_dir=queue_dir)

        def _drop_request(job_id: str) -> None:
            payload = {
                "schema_version": 1,
                "job_id": job_id,
                "kind": "frame",
                "project_id": "proj_pub_retry",
                "output_path": None,
                "params": {
                    "preview_frames": [0],
                    "contact_sheet": None,
                    "frame_format": "jpeg",
                    "jpeg_quality": 85,
                    "aspect_ratio": "9:16",
                    "timeout_seconds": 10.0,
                },
                "created_at_utc": "2026-12-12T00:00:00+00:00",
            }
            (queue_dir / "requests" / f"{job_id}.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )

        # 1. Transient OSError on first 2 response writes succeeds on 3rd without re-rendering
        real_write = preview_queue_mod._write_json_atomic_secure
        write_attempts = 0

        def _flaky_write(path: Path, payload: dict[str, Any]) -> None:
            nonlocal write_attempts
            write_attempts += 1
            if write_attempts <= 2:
                raise OSError("simulated transient EIO")
            real_write(path, payload)

        monkeypatch.setattr(preview_queue_mod, "_write_json_atomic_secure", _flaky_write)
        _drop_request("pq_retry_ok_00001")
        assert await worker.process_once() is True
        assert write_attempts == 3
        assert len(calls) == 1  # Rendered only ONCE
        assert (queue_dir / "responses" / "pq_retry_ok_00001.json").is_file()
        assert not (queue_dir / "processing" / "pq_retry_ok_00001.json").exists()

        # 2. Persistent OSError across all 3 attempts preserves proc_path and returns False
        calls.clear()
        always_fail_attempts = 0

        def _always_fail_write(_path: Path, _payload: dict[str, Any]) -> None:
            nonlocal always_fail_attempts
            always_fail_attempts += 1
            raise OSError("simulated disk full")

        monkeypatch.setattr(preview_queue_mod, "_write_json_atomic_secure", _always_fail_write)
        _drop_request("pq_retry_fail_001")
        assert await worker.process_once() is False
        assert always_fail_attempts == 3
        assert len(calls) == 1  # Rendered only ONCE
        # Claim MUST be preserved in processing/ when response publication fails
        assert (queue_dir / "processing" / "pq_retry_fail_001.json").is_file()
        assert not (queue_dir / "responses" / "pq_retry_fail_001.json").exists()

        # Restore real writer and verify run_forever survives an unexpected OSError
        monkeypatch.setattr(preview_queue_mod, "_write_json_atomic_secure", real_write)
        calls.clear()
        _drop_request("pq_resilient_0001")

        real_process_once = worker.process_once
        injected_fault = False

        async def _faulty_once() -> bool:
            nonlocal injected_fault
            if not injected_fault:
                injected_fault = True
                raise OSError("transient directory stat error")
            return await real_process_once()

        monkeypatch.setattr(worker, "process_once", _faulty_once)
        processed = await worker.run_forever(poll_ms=10, max_jobs=1, purge_stale_seconds=None)
        assert injected_fault is True
        assert processed == 1
        assert (queue_dir / "responses" / "pq_resilient_0001.json").is_file()
    finally:
        await container.aclose()


async def test_wave5_m1_prebuilt_bundle_reuse_fails_closed_on_missing_digest_or_aspect_ratio(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """M1: Missing bundle_digest or canvas.aspect_ratio MUST rebuild instead of reusing bundle."""
    from persiancraft.pipeline.preview_queue import (
        compute_live_effective_composition_digest,
        compute_project_revision_digest,
    )

    container = build_container(_make_settings(tmp_path, split_render_worker=True))
    try:
        spec = _seed_project(container, "proj_m1_fail_closed")
        current_digest = compute_project_revision_digest(spec)
        current_comp_digest = compute_live_effective_composition_digest(container, spec)
        queue_dir = container.settings.resolved_data_dir() / "preview_queue"
        worker = PreviewQueueWorker(container, queue_dir=queue_dir)

        prebuilt_calls: list[dict[str, Any]] = []
        runner_calls: list[dict[str, Any]] = []

        async def _spy_prebuilt(
            project_id: str,
            bundle_payload: dict[str, Any],
            **kwargs: Any,
        ) -> dict[str, Any]:
            prebuilt_calls.append({"project_id": project_id, "bundle": bundle_payload, **kwargs})
            return {"dry_run": False, "mode": "preview_frames", "output_paths": []}

        async def _spy_runner(project_id: str, **kwargs: Any) -> dict[str, Any]:
            runner_calls.append({"project_id": project_id, **kwargs})
            return {"dry_run": False, "mode": "preview_frames", "output_paths": []}

        monkeypatch.setattr(worker, "_execute_prebuilt_bundle", _spy_prebuilt)
        monkeypatch.setattr(worker._runner, "generate_preview_frames", _spy_runner)

        bundles_dir = container.settings.resolved_data_dir() / "previews"
        bundles_dir.mkdir(parents=True, exist_ok=True)

        def _drop_bundle_request(
            job_id: str,
            bundle_path: Path,
            *,
            aspect_ratio: str | None = "9:16",
        ) -> None:
            payload = {
                "schema_version": 1,
                "job_id": job_id,
                "kind": "frame",
                "project_id": "proj_m1_fail_closed",
                "bundle_path": str(bundle_path),
                "output_path": None,
                "params": {
                    "preview_frames": [0],
                    "contact_sheet": None,
                    "frame_format": "jpeg",
                    "jpeg_quality": 85,
                    "aspect_ratio": aspect_ratio,
                    "timeout_seconds": 10.0,
                },
                "created_at_utc": "2026-12-14T00:00:00+00:00",
            }
            (queue_dir / "requests" / f"{job_id}.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )

        # 1. Valid prebuilt bundle with matching spec+composition digests & aspect_ratio IS reused
        valid_bundle = bundles_dir / "valid_bundle.json"
        valid_bundle.write_text(
            json.dumps(
                {
                    "project_id": "proj_m1_fail_closed",
                    "project_spec_digest": current_digest,
                    "effective_composition_digest": current_comp_digest,
                    "canvas": {"width": 1080, "height": 1920, "fps": 60, "aspect_ratio": "9:16"},
                }
            ),
            encoding="utf-8",
        )
        _drop_bundle_request("pq_m1_valid_00001", valid_bundle, aspect_ratio="9:16")
        assert await worker.process_once() is True
        assert len(prebuilt_calls) == 1
        assert len(runner_calls) == 0

        # 1b. Bundle with ONLY project_spec_digest (no effective_composition_digest) MUST rebuild
        prebuilt_calls.clear()
        runner_calls.clear()
        no_comp_bundle = bundles_dir / "no_comp_digest_bundle.json"
        no_comp_bundle.write_text(
            json.dumps(
                {
                    "project_id": "proj_m1_fail_closed",
                    "project_spec_digest": current_digest,
                    "canvas": {"width": 1080, "height": 1920, "fps": 60, "aspect_ratio": "9:16"},
                }
            ),
            encoding="utf-8",
        )
        _drop_bundle_request("pq_m1_nocomp_0001", no_comp_bundle, aspect_ratio="9:16")
        assert await worker.process_once() is True
        assert len(prebuilt_calls) == 0
        assert len(runner_calls) == 1

        # 2. Missing bundle_digest (when current_spec_digest is present) MUST rebuild, NOT reuse!
        prebuilt_calls.clear()
        runner_calls.clear()
        no_digest_bundle = bundles_dir / "no_digest_bundle.json"
        no_digest_bundle.write_text(
            json.dumps(
                {
                    "project_id": "proj_m1_fail_closed",
                    "effective_composition_digest": current_comp_digest,
                    "canvas": {"width": 1080, "height": 1920, "fps": 60, "aspect_ratio": "9:16"},
                }
            ),
            encoding="utf-8",
        )
        _drop_bundle_request("pq_m1_nodigest_01", no_digest_bundle, aspect_ratio="9:16")
        assert await worker.process_once() is True
        assert len(prebuilt_calls) == 0
        assert len(runner_calls) == 1

        # 3. Missing canvas.aspect_ratio (when aspect_ratio is requested) MUST rebuild, NOT reuse!
        prebuilt_calls.clear()
        runner_calls.clear()
        no_ar_bundle = bundles_dir / "no_ar_bundle.json"
        no_ar_bundle.write_text(
            json.dumps(
                {
                    "project_id": "proj_m1_fail_closed",
                    "project_spec_digest": current_digest,
                    "effective_composition_digest": current_comp_digest,
                    "canvas": {"width": 1080, "height": 1920, "fps": 60},
                }
            ),
            encoding="utf-8",
        )
        _drop_bundle_request("pq_m1_noar_000001", no_ar_bundle, aspect_ratio="16:9")
        assert await worker.process_once() is True
        assert len(prebuilt_calls) == 0
        assert len(runner_calls) == 1
    finally:
        await container.aclose()


async def test_pr48_fix_b_preview_queue_cwe61_large_bundle_digest_and_cancel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Finding #6: CWE-61 default target, oversized fallback only, full digest, lock hold."""
    import threading

    from persiancraft.core.domain import OverlayLayerSpec, OverlayLayerType
    from persiancraft.pipeline import preview_queue as pq_mod

    container = build_container(_make_settings(tmp_path, split_render_worker=True))
    try:
        spec = _seed_project(container, "proj_pr48_pq")
        base_digest = pq_mod.compute_project_revision_digest(spec)

        # 1. Minor 1200-1202: EVERY render-affecting composition edit MUST change digest
        variants = []
        m_props = spec.model_copy(deep=True)
        m_props.beats[0].scene_props["headline"] = "تیتر جدید"
        variants.append(("scene_props", m_props))

        m_ov = spec.model_copy(deep=True)
        m_ov.custom_overlays.append(
            OverlayLayerSpec(
                id="badge_new",
                layer_type=OverlayLayerType.SPONSOR_BANNER,
                props={"text": "حامی"},
            )
        )
        variants.append(("custom_overlays", m_ov))

        for ext_k, ext_v in (
            ("render_profile", {"caption_mode": "ass_rtl"}),
            ("theme_pack", "editorial_dark"),
            ("theme_id", "midnight_blue"),
            ("capsule_id", "cap_01"),
        ):
            m_ext = spec.model_copy(deep=True)
            m_ext.extensions[ext_k] = ext_v
            variants.append((ext_k, m_ext))

        m_ar = spec.model_copy(deep=True)
        m_ar.project_meta.aspect_ratio = "16:9"
        variants.append(("aspect_ratio", m_ar))

        for label, mutated in variants:
            assert pq_mod.compute_project_revision_digest(mutated) != base_digest, label

        queue_dir = container.settings.resolved_data_dir() / "preview_queue"
        worker = PreviewQueueWorker(container, queue_dir=queue_dir)
        bundles_dir = container.settings.resolved_data_dir() / "previews" / "pr48_b"
        bundles_dir.mkdir(parents=True, exist_ok=True)

        # 2. Security Major CWE-61: explicit dir output_path MUST reject derived symlink
        #    before rendering (while output_path=None isolates into an exclusive attempt dir).
        outside_file = tmp_path / "outside_secret.txt"
        outside_file.write_text("KEEP_ME", encoding="utf-8")
        sym_preview = bundles_dir / "preview.jpg"
        sym_preview.symlink_to(outside_file)
        valid_bundle = bundles_dir / "preview_bundle.json"
        base_comp_digest = pq_mod.compute_live_effective_composition_digest(container, spec)
        valid_bundle.write_text(
            json.dumps(
                {
                    "project_id": "proj_pr48_pq",
                    "project_spec_digest": base_digest,
                    "effective_composition_digest": base_comp_digest,
                    "canvas": {"width": 1080, "height": 1920, "fps": 60, "aspect_ratio": "9:16"},
                }
            ),
            encoding="utf-8",
        )
        render_called = False

        def _forbid_render(*_a: Any, **_kw: Any) -> dict[str, Any]:
            nonlocal render_called
            render_called = True
            return {"images": []}

        render_plugin = container.registry.resolve(PluginKind.RENDER)
        monkeypatch.setattr(render_plugin, "execute_preview_frames", _forbid_render)

        req_sym = {
            "schema_version": 1,
            "job_id": "pq_pr48_cwe61_01",
            "kind": "frame",
            "project_id": "proj_pr48_pq",
            "bundle_path": str(valid_bundle),
            "output_path": None,
            "params": {
                "preview_frames": [0],
                "contact_sheet": None,
                "frame_format": "jpeg",
                "jpeg_quality": 85,
                "aspect_ratio": "9:16",
                "timeout_seconds": 10.0,
            },
        }
        req_sym_dir = {**req_sym, "output_path": str(bundles_dir)}
        (queue_dir / "requests" / "pq_pr48_cwe61_01.json").write_text(
            json.dumps(req_sym_dir), encoding="utf-8"
        )
        assert await worker.process_once() is True
        assert render_called is False
        resp_sym = json.loads(
            (queue_dir / "responses" / "pq_pr48_cwe61_01.json").read_text(encoding="utf-8")
        )
        assert resp_sym["ok"] is False
        assert resp_sym["error"]["code"] == "symlink_not_allowed"
        assert outside_file.read_text(encoding="utf-8") == "KEEP_ME"
        sym_preview.unlink()

        # 3. Minor 1193-1194: queue_payload_too_large falls back to runner; bad JSON fails
        runner_fallback_calls: list[str] = []

        async def _spy_fallback(project_id: str, **_kw: Any) -> dict[str, Any]:
            runner_fallback_calls.append(project_id)
            return {"ok": True, "images": [str(bundles_dir / "fallback.jpg")]}

        monkeypatch.setattr(worker._runner, "generate_preview_frames", _spy_fallback)

        big_bundle = bundles_dir / "oversized_bundle.json"
        big_bundle.write_text(
            "{" + " " * (pq_mod.MAX_QUEUE_PAYLOAD_BYTES + 128) + "}",
            encoding="utf-8",
        )
        req_big = {**req_sym, "job_id": "pq_pr48_big_0001", "bundle_path": str(big_bundle)}
        (queue_dir / "requests" / "pq_pr48_big_0001.json").write_text(
            json.dumps(req_big), encoding="utf-8"
        )
        assert await worker.process_once() is True
        assert runner_fallback_calls == ["proj_pr48_pq"]

        bad_json_bundle = bundles_dir / "corrupt_bundle.json"
        bad_json_bundle.write_text("{not-json", encoding="utf-8")
        runner_fallback_calls.clear()
        req_bad = {**req_sym, "job_id": "pq_pr48_bad_0001", "bundle_path": str(bad_json_bundle)}
        (queue_dir / "requests" / "pq_pr48_bad_0001.json").write_text(
            json.dumps(req_bad), encoding="utf-8"
        )
        assert await worker.process_once() is True
        assert runner_fallback_calls == []
        resp_bad = json.loads(
            (queue_dir / "responses" / "pq_pr48_bad_0001.json").read_text(encoding="utf-8")
        )
        assert resp_bad["ok"] is False
        assert resp_bad["error"]["code"] == "invalid_queue_json"

        # 4. Minor 1271: Cancelling _execute_prebuilt_bundle holds governor lock until settled
        entered = threading.Event()
        release = threading.Event()
        settled = threading.Event()

        def _blocking_preview(*_a: Any, **_kw: Any) -> dict[str, Any]:
            entered.set()
            release.wait(timeout=5.0)
            settled.set()
            return {"images": [str(bundles_dir / "preview.jpg")]}

        monkeypatch.setattr(render_plugin, "execute_preview_frames", _blocking_preview)
        prebuilt_task = asyncio.create_task(
            worker._execute_prebuilt_bundle(
                "proj_pr48_pq",
                {
                    "project_id": "proj_pr48_pq",
                    "canvas": {"width": 1080, "height": 1920, "fps": 60, "aspect_ratio": "9:16"},
                },
                bundle_path=valid_bundle,
                preview_frames=[0],
                contact_sheet=None,
                aspect_ratio="9:16",
                output_path=None,
                frame_format="jpeg",
                jpeg_quality=85,
                timeout_seconds=10.0,
            )
        )
        for _ in range(100):
            if entered.is_set():
                break
            await asyncio.sleep(0.01)
        assert entered.is_set()
        assert container.governor._heavy_semaphore.locked()
        prebuilt_task.cancel()
        await asyncio.sleep(0.05)
        assert not prebuilt_task.done()
        assert not settled.is_set()
        assert container.governor._heavy_semaphore.locked()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await prebuilt_task
        assert settled.is_set()
        assert not container.governor._heavy_semaphore.locked()
    finally:
        await container.aclose()


async def test_pr48_r2_preview_queue_ref_norm_cwe61_effective_digest_deleted_and_bundle_copy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R2 Finding #4: whitespace ref norm, combined CWE-61, effective composition digest
    invalidation (BrandKit/AdCampaign edit & schedule flip), deleted project fail-closed,
    and worker-owned temp copy of prebuilt bundle JSON."""
    import stat
    from datetime import UTC, datetime, timedelta

    from persiancraft.core.domain import (
        AdCampaignSpec,
        BrandKitSpec,
        OverlayLayerSpec,
        OverlayLayerType,
    )
    from persiancraft.pipeline import preview_queue as pq_mod

    container = build_container(_make_settings(tmp_path, split_render_worker=True))
    try:
        # 4a. Inline #1 Major: Whitespace-only brand_kit_id / ad_campaign_id normalize to None
        legacy_spec = _seed_project(container, "proj_r2_ws_ref")
        ws_spec = legacy_spec.model_copy(
            update={
                "project_meta": legacy_spec.project_meta.model_copy(
                    update={"brand_kit_id": "   ", "ad_campaign_id": "\t "}
                )
            }
        )
        assert pq_mod.compute_project_revision_digest(ws_spec) == (
            pq_mod.compute_project_revision_digest(legacy_spec)
        )
        # Persist legacy whitespace-only IDs directly in DB and verify dispatch->worker succeeds!
        container.db.upsert_project(
            project_id=ws_spec.project_meta.id,
            title=ws_spec.project_meta.title,
            status=ws_spec.project_meta.status.value,
            spec_json=serialize_project_spec_json(ws_spec),
            brand_kit_id=None,
            ad_campaign_id=None,
        )
        queue_dir = container.settings.resolved_data_dir() / "preview_queue"
        dispatcher = FileQueuePreviewDispatcher(queue_dir, timeout_seconds=10.0)
        worker = PreviewQueueWorker(container, queue_dir=queue_dir)
        runner = ModularPipelineRunner(container, preview_dispatcher=dispatcher)
        _install_mock_preview(container, monkeypatch)

        worker_task = asyncio.create_task(worker.run_forever(poll_ms=10, max_jobs=1))
        ws_res = await runner.generate_preview_frames("proj_r2_ws_ref", preview_frames=[0])
        await worker_task
        assert ws_res["ok"] is True

        # 4b. Inline #2 Security Major CWE-61: Combined contact_sheet + preview_frames validates
        #     `<stem>_preview_f<ms>ms<ext>` symlinks for file, directory, AND output_path=None!
        cwe_dir = container.settings.resolved_data_dir() / "previews" / "r2_cwe61"
        cwe_dir.mkdir(parents=True, exist_ok=True)
        outside_target = tmp_path / "outside_r2.txt"
        outside_target.write_text("SECRET_INTACT", encoding="utf-8")

        sym_comb_file = cwe_dir / "sheet_preview_f0000ms.jpg"
        sym_comb_file.symlink_to(outside_target)
        with pytest.raises(PreviewQueueSecurityError) as exc_file:
            pq_mod._validate_preview_output_target(
                cwe_dir / "sheet.jpg",
                (container.settings.resolved_data_dir(),),
                kind="contact_sheet",
                preview_frames=[0, 1000],
                contact_sheet="2x2",
                frame_format="jpeg",
            )
        assert exc_file.value.code == "symlink_not_allowed"
        sym_comb_file.unlink()

        sym_comb_default = cwe_dir / "contact_sheet_preview_f1000ms.jpg"
        sym_comb_default.symlink_to(outside_target)
        with pytest.raises(PreviewQueueSecurityError) as exc_dir:
            pq_mod._validate_preview_output_target(
                cwe_dir,
                (container.settings.resolved_data_dir(),),
                kind="contact_sheet",
                preview_frames=[0, 1000],
                contact_sheet="2x2",
                frame_format="jpeg",
            )
        assert exc_dir.value.code == "symlink_not_allowed"
        with pytest.raises(PreviewQueueSecurityError) as exc_none_default:
            pq_mod._validate_preview_output_target(
                cwe_dir / "contact_sheet.jpg",
                (container.settings.resolved_data_dir(),),
                kind="contact_sheet",
                preview_frames=[0, 1000],
                contact_sheet="2x2",
                frame_format="jpeg",
            )
        assert exc_none_default.value.code == "symlink_not_allowed"
        sym_comb_default.unlink()
        assert outside_target.read_text(encoding="utf-8") == "SECRET_INTACT"

        # 4c. Arch Major: Effective composition digest invalidation on BrandKit edit,
        #     AdCampaign edit, and AdCampaign active/expiry window flip!
        now_utc = datetime.now(UTC)
        bk = BrandKitSpec(
            id="bk_pq_r2",
            name="Brand PQ R2",
            style_pack_id="blueprint_puppet",
            watermark_layer=OverlayLayerSpec(
                id="bk_wm",
                layer_type=OverlayLayerType.WATERMARK,
                props={"text": "نسخه ۱"},
            ),
        )
        ad = AdCampaignSpec(
            id="ad_pq_r2",
            name="Campaign PQ R2",
            sponsor_name="اسپانسر ۱",
            enabled=True,
            starts_at=now_utc - timedelta(hours=1),
            ends_at=now_utc + timedelta(hours=1),
        )
        container.db.upsert_brand_kit(bk.id, bk.name, bk.model_dump_json())
        container.db.upsert_ad_campaign(
            ad.id, ad.name, ad.sponsor_name, ad.enabled, ad.model_dump_json()
        )

        base_spec = _seed_project(container, "proj_r2_eff")
        linked_spec = base_spec.model_copy(
            update={
                "project_meta": base_spec.project_meta.model_copy(
                    update={"brand_kit_id": bk.id, "ad_campaign_id": ad.id}
                )
            }
        )
        container.db.upsert_project(
            project_id=linked_spec.project_meta.id,
            title=linked_spec.project_meta.title,
            status=linked_spec.project_meta.status.value,
            spec_json=serialize_project_spec_json(linked_spec),
            brand_kit_id=bk.id,
            ad_campaign_id=ad.id,
        )

        # Build a genuine prebuilt bundle via runner's effective composition helper
        spec_dig = pq_mod.compute_project_revision_digest(linked_spec)
        comp_dig = pq_mod.compute_live_effective_composition_digest(
            container, linked_spec, brand_kit=bk, ad_campaign=ad, now=now_utc
        )
        eff_bundle_path = cwe_dir / "eff_bundle.json"
        eff_bundle_payload = {
            "project_id": "proj_r2_eff",
            "project_spec_digest": spec_dig,
            "effective_composition_digest": comp_dig,
            "canvas": {"width": 1080, "height": 1920, "fps": 60, "aspect_ratio": "9:16"},
        }
        eff_bundle_path.write_text(json.dumps(eff_bundle_payload), encoding="utf-8")

        prebuilt_hits: list[str] = []
        rebuild_hits: list[str] = []

        async def _spy_prebuilt(project_id: str, *_a: Any, **_kw: Any) -> dict[str, Any]:
            prebuilt_hits.append(project_id)
            return {"ok": True, "images": [str(cwe_dir / "reused.jpg")]}

        async def _spy_rebuild(project_id: str, *_a: Any, **_kw: Any) -> dict[str, Any]:
            rebuild_hits.append(project_id)
            return {"ok": True, "images": [str(cwe_dir / "rebuilt.jpg")]}

        def _drop_eff_req(job_id: str, *, project_id: str = "proj_r2_eff") -> None:
            payload = {
                "schema_version": 1,
                "job_id": job_id,
                "kind": "frame",
                "project_id": project_id,
                "bundle_path": str(eff_bundle_path),
                "output_path": None,
                "params": {
                    "preview_frames": [0],
                    "contact_sheet": None,
                    "frame_format": "jpeg",
                    "jpeg_quality": 85,
                    "aspect_ratio": "9:16",
                    "timeout_seconds": 10.0,
                },
            }
            (queue_dir / "requests" / f"{job_id}.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )

        with monkeypatch.context() as mp:
            mp.setattr(worker, "_execute_prebuilt_bundle", _spy_prebuilt)
            mp.setattr(worker._runner, "generate_preview_frames", _spy_rebuild)

            # Unchanged -> REUSE prebuilt bundle
            _drop_eff_req("pq_r2_eff_reuse_1")
            assert await worker.process_once() is True
            assert prebuilt_hits == ["proj_r2_eff"] and rebuild_hits == []

            # BrandKit edited in place -> STALE -> REBUILD (NOT reused, NOT 409!)
            prebuilt_hits.clear()
            rebuild_hits.clear()
            bk_edited = bk.model_copy(
                update={
                    "watermark_layer": OverlayLayerSpec(
                        id="bk_wm",
                        layer_type=OverlayLayerType.WATERMARK,
                        props={"text": "نسخه ۲ جدید"},
                    )
                }
            )
            container.db.upsert_brand_kit(bk_edited.id, bk_edited.name, bk_edited.model_dump_json())
            _drop_eff_req("pq_r2_eff_bk_edit")
            assert await worker.process_once() is True
            assert prebuilt_hits == [] and rebuild_hits == ["proj_r2_eff"]

            # Restore BrandKit, then edit AdCampaign in place -> STALE -> REBUILD!
            container.db.upsert_brand_kit(bk.id, bk.name, bk.model_dump_json())
            prebuilt_hits.clear()
            rebuild_hits.clear()
            ad_edited = ad.model_copy(update={"sponsor_name": "اسپانسر ۲"})
            container.db.upsert_ad_campaign(
                ad_edited.id,
                ad_edited.name,
                ad_edited.sponsor_name,
                ad_edited.enabled,
                ad_edited.model_dump_json(),
            )
            _drop_eff_req("pq_r2_eff_ad_edit")
            assert await worker.process_once() is True
            assert prebuilt_hits == [] and rebuild_hits == ["proj_r2_eff"]

            # AdCampaign schedule window flip: bundle built with active=True, then campaign
            # expires (now > ends_at) -> STALE -> REBUILD!
            container.db.upsert_ad_campaign(
                ad.id, ad.name, ad.sponsor_name, ad.enabled, ad.model_dump_json()
            )
            prebuilt_hits.clear()
            rebuild_hits.clear()

            class _FutureDatetime(datetime):
                @classmethod
                def now(cls, tz: Any = None) -> datetime:
                    return now_utc + timedelta(hours=3)

            mp.setattr(pq_mod, "datetime", _FutureDatetime)
            _drop_eff_req("pq_r2_eff_ad_exp1")
            assert await worker.process_once() is True
            assert prebuilt_hits == [] and rebuild_hits == ["proj_r2_eff"]

        # 4d. Arch Minor #2: Deleted project NEVER authorizes prebuilt reuse even with NO
        #     expected_spec_digest — fails closed with 404 project_not_found!
        with container.db.connect() as conn:
            conn.execute("DELETE FROM projects WHERE id = ?", ("proj_r2_eff",))
            conn.commit()
        prebuilt_called_deleted = False

        async def _forbid_prebuilt(*_a: Any, **_kw: Any) -> dict[str, Any]:
            nonlocal prebuilt_called_deleted
            prebuilt_called_deleted = True
            return {"ok": True, "images": []}

        with monkeypatch.context() as mp:
            mp.setattr(worker, "_execute_prebuilt_bundle", _forbid_prebuilt)
            _drop_eff_req("pq_r2_deleted_001")
            assert await worker.process_once() is True
        assert prebuilt_called_deleted is False
        resp_del = json.loads(
            (queue_dir / "responses" / "pq_r2_deleted_001.json").read_text(encoding="utf-8")
        )
        assert resp_del["ok"] is False
        assert resp_del["error"]["code"] == "project_not_found"
        assert resp_del["error"]["status_code"] == 404

        # 4e. Arch Minor #1: _execute_prebuilt_bundle renders from a worker-owned temp copy
        #     (cleaned up in finally) and NEVER modifies the producer's bundle_path!
        prod_bundle = cwe_dir / "producer_bundle.json"
        prod_bytes = json.dumps(eff_bundle_payload).encode("utf-8")
        prod_bundle.write_bytes(prod_bytes)
        prod_bundle.chmod(0o644)
        st_prod_before = prod_bundle.stat()

        seen_staged_paths: list[Path] = []

        def _mutating_exec_preview(
            _payload: dict[str, Any], out_p: Path, *, bundle_path: Path | None = None, **_kw: Any
        ) -> dict[str, Any]:
            assert bundle_path is not None
            seen_staged_paths.append(bundle_path)
            assert bundle_path != prod_bundle
            # Simulate a renderer trying to overwrite whatever bundle_path it received
            bundle_path.write_text('{"clobbered": true}', encoding="utf-8")
            Path(out_p).write_bytes(b"\xff\xd8\xff\xe0img")
            return {"images": [str(out_p)], "elapsed_ms": 1}

        render_plugin = container.registry.resolve(PluginKind.RENDER)
        with monkeypatch.context() as mp:
            mp.setattr(render_plugin, "execute_preview_frames", _mutating_exec_preview)
            pb_res = await worker._execute_prebuilt_bundle(
                "proj_r2_eff",
                eff_bundle_payload,
                bundle_path=prod_bundle,
                preview_frames=[0],
                contact_sheet=None,
                aspect_ratio="9:16",
                output_path=None,
                frame_format="jpeg",
                jpeg_quality=85,
                timeout_seconds=10.0,
            )
        assert pb_res["ok"] is True
        assert len(seen_staged_paths) == 1
        assert not seen_staged_paths[0].exists()
        st_prod_after = prod_bundle.stat()
        assert st_prod_after.st_ino == st_prod_before.st_ino
        assert stat.S_IMODE(st_prod_after.st_mode) == 0o644
        assert prod_bundle.read_bytes() == prod_bytes
    finally:
        await container.aclose()


async def test_pr48_r3_preview_queue_scene_type_routes_oserror_staging_and_attempts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #48 R3 (#1, #3, #4, #5, #6): scene_type omission, prop_scene_routes order,
    OSError bundle fallback, staging write cancel-settle, and per-attempt output dirs."""
    from persiancraft.core.themes import RenderProfileSpec
    from persiancraft.pipeline import preview_queue as pq_mod

    container = build_container(_make_settings(tmp_path, split_render_worker=True))
    try:
        # #1: Omitted scene_type vs explicit "blueprint_puppet" on beats AND hook_variants
        raw_base: dict[str, Any] = {
            "schema_version": "1.0",
            "project_meta": {"id": "proj_r3_pq", "title": "تست R3 صف پیش‌نمایش"},
            "beats": [
                {
                    "id": "b0",
                    "index": 0,
                    "is_hook": True,
                    "display_text": "تیتر",
                    "tts_text": "تیتر",
                    "target_duration_ms": 1500,
                    "scene_props": {"left": "الف", "right": "ب"},
                }
            ],
            "hook_variants": [
                [
                    {
                        "id": "hv0",
                        "index": 0,
                        "is_hook": True,
                        "display_text": "نسخه دوم",
                        "tts_text": "نسخه دوم",
                        "target_duration_ms": 1500,
                    }
                ]
            ],
        }
        spec_omitted = ProjectSpecV1.model_validate(raw_base)
        raw_explicit_beat = json.loads(json.dumps(raw_base))
        raw_explicit_beat["beats"][0]["scene_type"] = "blueprint_puppet"
        spec_explicit_beat = ProjectSpecV1.model_validate(raw_explicit_beat)
        assert compute_project_revision_digest(spec_omitted) != compute_project_revision_digest(
            spec_explicit_beat
        )

        raw_explicit_hv = json.loads(json.dumps(raw_base))
        raw_explicit_hv["hook_variants"][0][0]["scene_type"] = "blueprint_puppet"
        spec_explicit_hv = ProjectSpecV1.model_validate(raw_explicit_hv)
        assert compute_project_revision_digest(spec_omitted) != compute_project_revision_digest(
            spec_explicit_hv
        )

        # #3: prop_scene_routes order affects both revision & composition digests,
        # while unrelated mapping key order remains canonical/invariant.
        raw_ext_ab = json.loads(json.dumps(raw_base))
        raw_ext_ab["extensions"] = {
            "render_profile": {
                "prop_scene_routes": {
                    "split_compare": ["left", "right"],
                    "kinetic_typo": ["left"],
                }
            },
            "meta_b": 2,
            "meta_a": 1,
        }
        raw_ext_ba = json.loads(json.dumps(raw_base))
        raw_ext_ba["extensions"] = {
            "render_profile": {
                "prop_scene_routes": {
                    "kinetic_typo": ["left"],
                    "split_compare": ["left", "right"],
                }
            },
            "meta_b": 2,
            "meta_a": 1,
        }
        raw_ext_ab_reordered_other = json.loads(json.dumps(raw_base))
        raw_ext_ab_reordered_other["extensions"] = {
            "meta_a": 1,
            "meta_b": 2,
            "render_profile": {
                "prop_scene_routes": {
                    "split_compare": ["left", "right"],
                    "kinetic_typo": ["left"],
                }
            },
        }
        s_ab = ProjectSpecV1.model_validate(raw_ext_ab)
        s_ba = ProjectSpecV1.model_validate(raw_ext_ba)
        s_ab_other = ProjectSpecV1.model_validate(raw_ext_ab_reordered_other)
        assert compute_project_revision_digest(s_ab) != compute_project_revision_digest(s_ba)
        assert compute_project_revision_digest(s_ab) == compute_project_revision_digest(s_ab_other)

        rp_ab = RenderProfileSpec(
            prop_scene_routes={"split_compare": ["left", "right"], "kinetic_typo": ["left"]}
        )
        rp_ba = RenderProfileSpec(
            prop_scene_routes={"kinetic_typo": ["left"], "split_compare": ["left", "right"]}
        )
        assert pq_mod.compute_effective_composition_digest(
            spec_omitted, render_profile=rp_ab
        ) != pq_mod.compute_effective_composition_digest(spec_omitted, render_profile=rp_ba)

        # #4: OSError / PermissionError reading prebuilt bundle falls back to runner rebuild
        spec_seeded = _seed_project(container, "proj_r3_oserr")
        queue_dir = container.settings.resolved_data_dir() / "preview_queue"
        worker = PreviewQueueWorker(container, queue_dir=queue_dir)
        bundles_dir = container.settings.resolved_data_dir() / "previews" / "r3_cases"
        bundles_dir.mkdir(parents=True, exist_ok=True)
        unreadable_bundle = bundles_dir / "unreadable_bundle.json"
        unreadable_bundle.write_text("{}", encoding="utf-8")

        rebuilt_projects: list[str] = []

        async def _spy_rebuild(project_id: str, **_kw: Any) -> dict[str, Any]:
            rebuilt_projects.append(project_id)
            return {"ok": True, "images": [str(bundles_dir / "rebuilt.jpg")]}

        real_read = pq_mod._read_json_nofollow

        def _failing_bundle_read(path: Path) -> dict[str, Any]:
            if path.resolve() == unreadable_bundle.resolve():
                raise PermissionError("EACCES reading prebuilt bundle")
            return real_read(path)

        req_oserr = {
            "schema_version": 1,
            "job_id": "pq_r3_oserr_0001",
            "attempt_id": "att_oserr_01",
            "kind": "frame",
            "project_id": "proj_r3_oserr",
            "bundle_path": str(unreadable_bundle),
            "output_path": None,
            "params": {
                "preview_frames": [0],
                "contact_sheet": None,
                "frame_format": "jpeg",
                "jpeg_quality": 85,
                "aspect_ratio": "9:16",
                "timeout_seconds": 10.0,
            },
        }
        (queue_dir / "requests" / "pq_r3_oserr_0001.json").write_text(
            json.dumps(req_oserr), encoding="utf-8"
        )
        with monkeypatch.context() as mp:
            mp.setattr(pq_mod, "_read_json_nofollow", _failing_bundle_read)
            mp.setattr(worker._runner, "generate_preview_frames", _spy_rebuild)
            assert await worker.process_once() is True
        assert rebuilt_projects == ["proj_r3_oserr"]
        resp_oserr = json.loads(
            (queue_dir / "responses" / "pq_r3_oserr_0001.json").read_text(encoding="utf-8")
        )
        assert resp_oserr["ok"] is True

        # #5: Cancellation during staging write settles thread before temp-dir cleanup
        write_entered = threading.Event()
        write_release = threading.Event()
        write_dir_existed_at_finish: list[bool] = []
        real_write_atomic = pq_mod._write_json_atomic_secure

        def _blocking_stage_write(path: Path, payload: dict[str, Any]) -> None:
            write_entered.set()
            write_release.wait(timeout=5.0)
            write_dir_existed_at_finish.append(path.parent.is_dir())
            real_write_atomic(path, payload)

        stage_bundle = bundles_dir / "stage_bundle.json"
        stage_payload = {
            "project_id": "proj_r3_oserr",
            "project_spec_digest": compute_project_revision_digest(spec_seeded),
            "effective_composition_digest": pq_mod.compute_live_effective_composition_digest(
                container, spec_seeded
            ),
            "canvas": {"width": 1080, "height": 1920, "fps": 30, "aspect_ratio": "9:16"},
        }
        stage_bundle.write_text(json.dumps(stage_payload), encoding="utf-8")

        with monkeypatch.context() as mp:
            mp.setattr(pq_mod, "_write_json_atomic_secure", _blocking_stage_write)
            stage_task = asyncio.create_task(
                worker._execute_prebuilt_bundle(
                    "proj_r3_oserr",
                    stage_payload,
                    bundle_path=stage_bundle,
                    preview_frames=[0],
                    contact_sheet=None,
                    aspect_ratio="9:16",
                    output_path=None,
                    frame_format="jpeg",
                    jpeg_quality=85,
                    timeout_seconds=10.0,
                    attempt_id="att_cancel_stage",
                )
            )
            assert await asyncio.to_thread(write_entered.wait, 5.0)
            stage_task.cancel()
            await asyncio.sleep(0.05)
            assert not stage_task.done()
            write_release.set()
            with pytest.raises(asyncio.CancelledError):
                await stage_task
        assert write_dir_existed_at_finish == [True]

        # #6: output_path=None writes into per-attempt subdirectories without clobbering
        #     and rejects symlinks on attempt_dir before creating/rendering.
        seen_outputs: list[Path] = []

        def _record_preview(_payload: dict[str, Any], out_p: Path, **_kw: Any) -> dict[str, Any]:
            seen_outputs.append(Path(out_p))
            Path(out_p).write_bytes(f"attempt:{Path(out_p).parent.name}".encode())
            return {"images": [str(out_p)], "elapsed_ms": 1}

        render_plugin = container.registry.resolve(PluginKind.RENDER)
        with monkeypatch.context() as mp:
            mp.setattr(render_plugin, "execute_preview_frames", _record_preview)
            res_a1 = await worker._execute_prebuilt_bundle(
                "proj_r3_oserr",
                stage_payload,
                bundle_path=stage_bundle,
                preview_frames=[0],
                contact_sheet=None,
                aspect_ratio="9:16",
                output_path=None,
                frame_format="jpeg",
                jpeg_quality=85,
                timeout_seconds=10.0,
                attempt_id="att_one",
            )
            res_a2 = await worker._execute_prebuilt_bundle(
                "proj_r3_oserr",
                stage_payload,
                bundle_path=stage_bundle,
                preview_frames=[0],
                contact_sheet=None,
                aspect_ratio="9:16",
                output_path=None,
                frame_format="jpeg",
                jpeg_quality=85,
                timeout_seconds=10.0,
                attempt_id="att_two",
            )
            # Missing attempt_id falls back to unique UUID-scoped directory
            res_a3 = await worker._execute_prebuilt_bundle(
                "proj_r3_oserr",
                stage_payload,
                bundle_path=stage_bundle,
                preview_frames=[0],
                contact_sheet=None,
                aspect_ratio="9:16",
                output_path=None,
                frame_format="jpeg",
                jpeg_quality=85,
                timeout_seconds=10.0,
            )
        assert res_a1["ok"] is True and res_a2["ok"] is True and res_a3["ok"] is True
        assert len({p.resolve() for p in seen_outputs}) == 3
        assert seen_outputs[0].parent.name.startswith("attempt_att_one_")
        assert seen_outputs[1].parent.name.startswith("attempt_att_two_")
        assert seen_outputs[2].parent.name.startswith("attempt_")
        assert seen_outputs[0].read_bytes() == f"attempt:{seen_outputs[0].parent.name}".encode()
        assert seen_outputs[1].read_bytes() == f"attempt:{seen_outputs[1].parent.name}".encode()

        # Reusing the same attempt_id still allocates a fresh exclusive attempt directory,
        # and an unrelated sibling symlink inside bundle_path.parent must not block omission.
        outside_dir = tmp_path / "outside_attempt"
        outside_dir.mkdir()
        unrelated_sibling_sym = bundles_dir / "unrelated_sibling_sym"
        unrelated_sibling_sym.symlink_to(outside_dir)
        with monkeypatch.context() as mp:
            mp.setattr(render_plugin, "execute_preview_frames", _record_preview)
            res_a1_dup = await worker._execute_prebuilt_bundle(
                "proj_r3_oserr",
                stage_payload,
                bundle_path=stage_bundle,
                preview_frames=[0],
                contact_sheet=None,
                aspect_ratio="9:16",
                output_path=None,
                frame_format="jpeg",
                jpeg_quality=85,
                timeout_seconds=10.0,
                attempt_id="att_one",
            )
        assert res_a1_dup["ok"] is True
        assert len({p.resolve() for p in seen_outputs}) == 4
        assert seen_outputs[3].parent != seen_outputs[0].parent
        unrelated_sibling_sym.unlink()

        # Real directory containing a symlinked preview.jpg pointing outside allowed roots
        # MUST be rejected by concrete output validation before the renderer ever runs.
        real_attempt_dir = bundles_dir / "real_attempt_with_sym_file"
        real_attempt_dir.mkdir()
        outside_target = outside_dir / "escape.jpg"
        outside_target.write_bytes(b"SECRET")
        (real_attempt_dir / "preview.jpg").symlink_to(outside_target)
        with pytest.raises(PreviewQueueSecurityError) as exc_sym_file:
            pq_mod._validate_preview_output_target(
                real_attempt_dir / "preview.jpg",
                worker._allowed_output_roots,
                kind="frame",
                preview_frames=[0],
                contact_sheet=None,
                frame_format="jpeg",
            )
        assert exc_sym_file.value.code == "symlink_not_allowed"
        with pytest.raises(PreviewQueueSecurityError) as exc_sym_dir:
            pq_mod._validate_preview_output_target(
                real_attempt_dir,
                worker._allowed_output_roots,
                kind="frame",
                preview_frames=[0],
                contact_sheet=None,
                frame_format="jpeg",
            )
        assert exc_sym_dir.value.code == "symlink_not_allowed"

        render_calls_on_sym: list[Path] = []

        def _forbid_render(_payload: dict[str, Any], out_p: Path, **_kw: Any) -> dict[str, Any]:
            render_calls_on_sym.append(Path(out_p))
            return {"images": [str(out_p)], "elapsed_ms": 1}

        req_sym_out = {
            "schema_version": 1,
            "job_id": "pq_r4_sym_out_001",
            "attempt_id": "att_sym_out",
            "kind": "frame",
            "project_id": "proj_r3_oserr",
            "bundle_path": str(stage_bundle),
            "output_path": str(real_attempt_dir),
            "params": {
                "preview_frames": [0],
                "contact_sheet": None,
                "frame_format": "jpeg",
                "jpeg_quality": 85,
                "aspect_ratio": "9:16",
                "timeout_seconds": 10.0,
            },
        }
        (queue_dir / "requests" / "pq_r4_sym_out_001.json").write_text(
            json.dumps(req_sym_out), encoding="utf-8"
        )
        with monkeypatch.context() as mp:
            mp.setattr(render_plugin, "execute_preview_frames", _forbid_render)
            assert await worker.process_once() is True
        assert render_calls_on_sym == []
        resp_sym_out = json.loads(
            (queue_dir / "responses" / "pq_r4_sym_out_001.json").read_text(encoding="utf-8")
        )
        assert resp_sym_out["ok"] is False
        assert resp_sym_out["error"]["code"] == "symlink_not_allowed"
    finally:
        await container.aclose()


async def test_pr48_r4_preview_queue_fallback_rev_safe_area_and_legacy_pinning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #48 R4 (Outside-diff, Inline #1, Arch Minor):
    1. Fallback generate_preview_frames validates expected_spec_digest before rendering
       (mutating Rev A -> Rev B after unreadable bundle fails with 409, never returning Rev B
       images labeled with Rev A spec_digest).
    2. Editing safe_zones.json for the active profile invalidates prebuilt bundle reuse,
       while editing an unrelated profile preserves reuse.
    3. Legacy FileQueuePreviewDispatcher bundle_payload without project_spec_digest still
       pins expected_legacy_spec_digest and rejects 409 on mid-flight project mutation."""
    from persiancraft.core.db import serialize_project_spec_json
    from persiancraft.core.domain import PluginKind
    from persiancraft.pipeline import preview_queue as pq_mod

    config_dir = tmp_path / "cfg"
    config_dir.mkdir(parents=True)
    safe_zones_file = config_dir / "safe_zones.json"
    base_zones = {
        "schema_version": "1.0",
        "profiles": {
            "universal": {"safe_area": {"x": 60, "y": 250, "width": 840, "height": 1120}},
            "youtube_16x9": {"safe_area": {"x": 96, "y": 64, "width": 1728, "height": 860}},
        },
    }
    safe_zones_file.write_text(json.dumps(base_zones), encoding="utf-8")

    settings = _make_settings(tmp_path, split_render_worker=True).model_copy(
        update={"config_dir": config_dir}
    )
    container = build_container(settings)
    try:
        spec_a = _seed_project(container, "proj_r4_pq")
        digest_a = compute_project_revision_digest(spec_a)
        comp_digest_a = pq_mod.compute_live_effective_composition_digest(container, spec_a)
        queue_dir = container.settings.resolved_data_dir() / "preview_queue"
        worker = PreviewQueueWorker(container, queue_dir=queue_dir)
        bundles_dir = container.settings.resolved_data_dir() / "previews"
        bundles_dir.mkdir(parents=True, exist_ok=True)

        # 1. Safe-area rect digest invalidation: unrelated profile edit keeps reuse;
        #    active universal profile edit invalidates reuse and forces rebuild.
        sa_bundle = bundles_dir / "sa_bundle.json"
        sa_bundle.write_text(
            json.dumps(
                {
                    "project_id": "proj_r4_pq",
                    "project_spec_digest": digest_a,
                    "effective_composition_digest": comp_digest_a,
                    "canvas": {"width": 1080, "height": 1920, "fps": 60, "aspect_ratio": "9:16"},
                }
            ),
            encoding="utf-8",
        )
        prebuilt_hits: list[str] = []
        rebuild_hits: list[str] = []

        async def _spy_prebuilt(
            project_id: str, _payload: dict[str, Any], **_kw: Any
        ) -> dict[str, Any]:
            prebuilt_hits.append(project_id)
            return {"ok": True, "images": [str(bundles_dir / "reused.jpg")]}

        async def _spy_rebuild(project_id: str, **_kw: Any) -> dict[str, Any]:
            rebuild_hits.append(project_id)
            return {"ok": True, "images": [str(bundles_dir / "rebuilt.jpg")]}

        def _drop_sa_req(job_id: str) -> None:
            (queue_dir / "requests" / f"{job_id}.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "job_id": job_id,
                        "attempt_id": f"att_{job_id}",
                        "kind": "frame",
                        "project_id": "proj_r4_pq",
                        "bundle_path": str(sa_bundle),
                        "output_path": None,
                        "expected_spec_digest": digest_a,
                        "params": {
                            "preview_frames": [0],
                            "contact_sheet": None,
                            "frame_format": "jpeg",
                            "jpeg_quality": 85,
                            "aspect_ratio": "9:16",
                            "timeout_seconds": 10.0,
                        },
                    }
                ),
                encoding="utf-8",
            )

        with monkeypatch.context() as mp:
            mp.setattr(worker, "_execute_prebuilt_bundle", _spy_prebuilt)
            mp.setattr(worker._runner, "generate_preview_frames", _spy_rebuild)

            # Edit unrelated 16:9 profile -> 9:16 universal safe_area unchanged -> REUSED!
            unrelated_zones = json.loads(json.dumps(base_zones))
            unrelated_zones["profiles"]["youtube_16x9"]["safe_area"]["x"] = 120
            safe_zones_file.write_text(json.dumps(unrelated_zones), encoding="utf-8")
            _drop_sa_req("pq_r4_sa_unrel_01")
            assert await worker.process_once() is True
            assert len(prebuilt_hits) == 1 and len(rebuild_hits) == 0

            # Edit active universal profile -> safe_area changed -> REBUILT!
            active_zones = json.loads(json.dumps(base_zones))
            active_zones["profiles"]["universal"]["safe_area"]["y"] = 300
            safe_zones_file.write_text(json.dumps(active_zones), encoding="utf-8")
            _drop_sa_req("pq_r4_sa_active_1")
            assert await worker.process_once() is True
            assert len(prebuilt_hits) == 1 and len(rebuild_hits) == 1

        # Restore safe_zones.json
        safe_zones_file.write_text(json.dumps(base_zones), encoding="utf-8")

        # 2. Outside-diff fallback race: prebuilt bundle raises OSError AND concurrent update
        #    mutates project Rev A -> Rev B before fallback generate_preview_frames runs ->
        #    MUST fail with 409 preview_project_revision_mismatch without invoking render plugin!
        race_bundle = bundles_dir / "race_bundle.json"
        race_bundle.write_text("{}", encoding="utf-8")
        spec_b = spec_a.model_copy(deep=True)
        spec_b.beats[0].display_text = "نسخه جدید همزمان در حین خطای باندل"

        real_read_nofollow = pq_mod._read_json_nofollow
        fallback_render_calls: list[Path] = []

        def _mutate_and_fail_bundle(path: Path) -> dict[str, Any]:
            if path.resolve() == race_bundle.resolve():
                container.db.upsert_project(
                    project_id=spec_b.project_meta.id,
                    title=spec_b.project_meta.title,
                    status=spec_b.project_meta.status.value,
                    spec_json=serialize_project_spec_json(spec_b),
                    brand_kit_id=None,
                    ad_campaign_id=None,
                )
                raise PermissionError("EACCES mid-flight bundle read")
            return real_read_nofollow(path)

        def _spy_render_plugin(_payload: dict[str, Any], out_p: Path, **_kw: Any) -> dict[str, Any]:
            fallback_render_calls.append(Path(out_p))
            return {"images": [str(out_p)], "elapsed_ms": 1}

        (queue_dir / "requests" / "pq_r4_race_fb_001.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "job_id": "pq_r4_race_fb_001",
                    "attempt_id": "att_race_fb",
                    "kind": "frame",
                    "project_id": "proj_r4_pq",
                    "bundle_path": str(race_bundle),
                    "output_path": None,
                    "expected_spec_digest": digest_a,
                    "params": {
                        "preview_frames": [0],
                        "contact_sheet": None,
                        "frame_format": "jpeg",
                        "jpeg_quality": 85,
                        "aspect_ratio": "9:16",
                        "timeout_seconds": 10.0,
                    },
                }
            ),
            encoding="utf-8",
        )
        render_plugin = container.registry.resolve(PluginKind.RENDER)
        with monkeypatch.context() as mp:
            mp.setattr(pq_mod, "_read_json_nofollow", _mutate_and_fail_bundle)
            mp.setattr(render_plugin, "execute_preview_frames", _spy_render_plugin)
            assert await worker.process_once() is True
        assert fallback_render_calls == []
        resp_race = json.loads(
            (queue_dir / "responses" / "pq_r4_race_fb_001.json").read_text(encoding="utf-8")
        )
        assert resp_race["ok"] is False
        assert resp_race["error"]["status_code"] == 409
        assert resp_race["error"]["code"] == "preview_project_revision_mismatch"
        assert resp_race["spec_digest"] == compute_project_revision_digest(spec_b)

        # 3. Legacy bundle dispatch pinning: FileQueuePreviewDispatcher given a legacy bundle
        #    (beats + canvas.fps, NO project_spec_digest) still pins expected_legacy_spec_digest
        #    and returns 409 if the project mutates before the worker executes!
        dispatcher = FileQueuePreviewDispatcher(
            queue_dir=queue_dir, timeout_seconds=5.0, poll_interval_seconds=0.02
        )
        legacy_bundle_payload = {
            "project_id": spec_b.project_meta.id,
            "lang": spec_b.project_meta.lang,
            "style_pack_id": spec_b.project_meta.style_pack_id,
            "typography_pack_id": spec_b.project_meta.typography_pack_id,
            "canvas": {"width": 1080, "height": 1920, "fps": int(spec_b.project_meta.fps)},
            "beats": [
                {
                    "id": b.id,
                    "index": b.index,
                    "is_hook": b.is_hook,
                    "display_text": b.display_text,
                    "tts_text": b.tts_text,
                    "target_duration_ms": b.target_duration_ms,
                    "visual_mode": b.visual_mode,
                    "scene_type": b.scene_type,
                }
                for b in spec_b.beats
            ],
        }
        dispatch_task = asyncio.create_task(
            dispatcher(
                bundle_payload=legacy_bundle_payload,
                preview_frames=[0],
                job_id="pq_r4_legacy_pin1",
            )
        )
        req_file = queue_dir / "requests" / "pq_r4_legacy_pin1.json"
        for _ in range(100):
            if req_file.is_file():
                break
            await asyncio.sleep(0.01)
        assert req_file.is_file()
        enqueued_legacy = json.loads(req_file.read_text(encoding="utf-8"))
        assert "expected_legacy_spec_digest" in enqueued_legacy

        # Mutate project to Rev C before worker runs -> MUST fail 409!
        spec_c = spec_b.model_copy(deep=True)
        spec_c.beats[0].display_text = "تغییر پس از ارسال باندل قدیمی"
        container.db.upsert_project(
            project_id=spec_c.project_meta.id,
            title=spec_c.project_meta.title,
            status=spec_c.project_meta.status.value,
            spec_json=serialize_project_spec_json(spec_c),
            brand_kit_id=None,
            ad_campaign_id=None,
        )
        assert await worker.process_once() is True
        with pytest.raises(PreviewQueueError) as exc_legacy:
            await dispatch_task
        assert exc_legacy.value.status_code == 409
        assert exc_legacy.value.code == "preview_project_revision_mismatch"
    finally:
        await container.aclose()


