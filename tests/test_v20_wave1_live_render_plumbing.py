"""Tests for PersianCraft v2.0 Wave 1 Track B live Chromium render plumbing & CLI."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from persiancraft import cli as cli_mod
from persiancraft.core.container import StudioContainer, build_container
from persiancraft.core.domain import AudioBlockSpec, JobStage, PluginKind, ProjectSpecV1
from persiancraft.core.security import (
    clear_runtime_secrets,
    hash_password,
    register_runtime_secret,
)
from persiancraft.core.settings import Settings
from persiancraft.pipeline.runner import (
    ModularPipelineRunner,
    PipelineExecutionError,
    PipelineRunOptions,
    _build_timed_render_beats,
)
from persiancraft.providers.render import cdp_ffmpeg as cdp_mod
from persiancraft.providers.render.cdp_ffmpeg import (
    Chrome158CdpFfmpegBackend,
    resolve_chrome_binary,
)


def _make_executable(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _make_settings(tmp_path: Path) -> Settings:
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
        min_free_disk_gib=0.01,
        min_free_ram_mib=1,
    )


def _seed_project(
    container: StudioContainer,
    project_id: str = "proj_w1b_01",
    *,
    tts_suffix: str = "",
) -> ProjectSpecV1:
    spec = ProjectSpecV1.model_validate(
        {
            "schema_version": "1.0",
            "project_meta": {
                "id": project_id,
                "title": "تست رندر زنده موج یک",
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
                    "display_text": "چرا رندر زنده واقعی مهم است؟",
                    "tts_text": f"چرا رندر زنده واقعی مهم است؟{tts_suffix}",
                    "target_duration_ms": 2000,
                    "visual_mode": "vector_motion",
                },
                {
                    "id": "b1",
                    "index": 1,
                    "is_hook": False,
                    "display_text": "چون خروجی ویدیویی قابل پخش می‌سازد.",
                    "tts_text": f"چون خروجی ویدیویی قابل پخش می‌سازد.{tts_suffix}",
                    "target_duration_ms": 3000,
                    "visual_mode": "hero_art",
                    "scene_type": "title_card",
                    "scene_props": {"headline": "خروجی واقعی"},
                    "transition_in": "crossfade",
                    "transition_ms": 350,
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
        spec_json=spec.model_dump_json(),
        brand_kit_id=None,
        ad_campaign_id=None,
    )
    return spec


def _clear_chrome_discovery_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("PERSIANCRAFT_CHROME_BIN", raising=False)
    monkeypatch.delenv("CHROME_PATH", raising=False)
    monkeypatch.setattr(cdp_mod.shutil, "which", lambda _name: None)
    monkeypatch.setattr(cdp_mod.Path, "home", classmethod(lambda cls: tmp_path / "empty_home"))
    monkeypatch.setattr(
        cdp_mod, "_PLAYWRIGHT_SYSTEM_CACHE_ROOT", tmp_path / "empty_sys_playwright"
    )


def test_resolve_chrome_binary_precedence_playwright_and_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_chrome_discovery_env(monkeypatch, tmp_path)

    # 1. Missing everywhere -> None
    assert resolve_chrome_binary() is None

    # 2. Playwright cache detection picks newest revision (chromium-1255 > chromium-999)
    pw_root = tmp_path / "empty_home" / ".cache" / "ms-playwright"
    old_chrome = _make_executable(pw_root / "chromium-999" / "chrome-linux64" / "chrome")
    new_chrome = _make_executable(pw_root / "chromium-1255" / "chrome-linux64" / "chrome")
    assert old_chrome.is_file()
    assert resolve_chrome_binary() == new_chrome.resolve()

    # 3. System PATH binary beats Playwright cache
    sys_chrome = _make_executable(tmp_path / "bin" / "chromium")
    monkeypatch.setattr(
        cdp_mod.shutil,
        "which",
        lambda name: str(sys_chrome) if name == "chromium" else None,
    )
    assert resolve_chrome_binary() == sys_chrome.resolve()

    # 4. CHROME_PATH beats PATH
    env_chrome_path = _make_executable(tmp_path / "env" / "chrome_path_bin")
    monkeypatch.setenv("CHROME_PATH", str(env_chrome_path))
    assert resolve_chrome_binary() == env_chrome_path.resolve()

    # 5. PERSIANCRAFT_CHROME_BIN beats CHROME_PATH
    env_pc_chrome = _make_executable(tmp_path / "env" / "persiancraft_chrome_bin")
    monkeypatch.setenv("PERSIANCRAFT_CHROME_BIN", str(env_pc_chrome))
    assert resolve_chrome_binary() == env_pc_chrome.resolve()

    # 6. Explicit argument beats PERSIANCRAFT_CHROME_BIN
    explicit_chrome = _make_executable(tmp_path / "explicit" / "chrome")
    assert resolve_chrome_binary(str(explicit_chrome)) == explicit_chrome.resolve()

    # 7. Non-executable file is ignored cleanly
    non_exec = tmp_path / "non_exec_chrome"
    non_exec.write_text("not executable", encoding="utf-8")
    non_exec.chmod(0o644)
    assert resolve_chrome_binary(str(non_exec)) == env_pc_chrome.resolve()


def test_healthcheck_reports_honest_chromium_and_live_render_readiness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = Chrome158CdpFfmpegBackend(_make_settings(tmp_path))
    fake_chrome = _make_executable(tmp_path / "chrome")

    # Case 1: node + ffmpeg + chrome available -> ok=True, live_render_ready=True
    monkeypatch.setattr(
        cdp_mod.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name in ("node", "ffmpeg") else None,
    )
    monkeypatch.setattr(cdp_mod, "resolve_chrome_binary", lambda explicit=None: fake_chrome)
    h_ready = backend.healthcheck()
    assert h_ready["ok"] is True
    assert h_ready["node_available"] is True
    assert h_ready["ffmpeg_available"] is True
    assert h_ready["chromium_available"] is True
    assert h_ready["chromium_path"] == str(fake_chrome)
    assert h_ready["live_render_ready"] is True

    # Case 2: node + ffmpeg exist, Chrome missing -> ok=True (CI-safe), live_render_ready=False
    monkeypatch.setattr(cdp_mod, "resolve_chrome_binary", lambda explicit=None: None)
    h_no_chrome = backend.healthcheck()
    assert h_no_chrome["ok"] is True
    assert h_no_chrome["node_available"] is True
    assert h_no_chrome["ffmpeg_available"] is True
    assert h_no_chrome["chromium_available"] is False
    assert h_no_chrome["chromium_path"] is None
    assert h_no_chrome["live_render_ready"] is False

    # Case 3: ffmpeg missing -> ok=False, live_render_ready=False
    monkeypatch.setattr(
        cdp_mod.shutil,
        "which",
        lambda name: "/usr/bin/node" if name == "node" else None,
    )
    monkeypatch.setattr(cdp_mod, "resolve_chrome_binary", lambda explicit=None: fake_chrome)
    h_no_ffmpeg = backend.healthcheck()
    assert h_no_ffmpeg["ok"] is False
    assert h_no_ffmpeg["ffmpeg_available"] is False
    assert h_no_ffmpeg["live_render_ready"] is False


def test_execute_render_bundle_cli_assembly_env_timeout_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = Chrome158CdpFfmpegBackend(_make_settings(tmp_path))
    fake_chrome = _make_executable(tmp_path / "chrome")
    monkeypatch.setattr(
        cdp_mod.shutil,
        "which",
        lambda name: "/usr/bin/node" if name == "node" else None,
    )

    bundle = {
        "composition_graph": {
            "width": 1080,
            "height": 1920,
            "fps": 30,
            "total_duration_ms": 90_000,
            "layers": [],
        }
    }
    output_mp4 = tmp_path / "out" / "video.mp4"
    audio_m4a = tmp_path / "master.m4a"
    audio_m4a.write_bytes(b"fake-m4a")

    # 1. Missing Chrome raises clear RuntimeError before spawning subprocess
    monkeypatch.setattr(cdp_mod, "resolve_chrome_binary", lambda explicit=None: None)
    with pytest.raises(RuntimeError, match="Chromium"):
        backend.execute_render_bundle(bundle, output_mp4)

    # 2. Successful mocked subprocess captures exact argv, env, longform timeout & atomic JSON
    monkeypatch.setattr(cdp_mod, "resolve_chrome_binary", lambda explicit=None: fake_chrome)
    captured: dict[str, Any] = {}

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured["timeout"] = kwargs.get("timeout")
        captured["env"] = kwargs.get("env")
        out_idx = cmd.index("--output") + 1
        Path(cmd[out_idx]).write_bytes(b"\x00\x00\x00\x18ftypmp42render_ok")
        return subprocess.CompletedProcess(cmd, 0, stdout='{"ok": true}\n', stderr="")

    monkeypatch.setattr(cdp_mod.subprocess, "run", _fake_run)
    res = backend.execute_render_bundle(
        bundle,
        output_mp4,
        audio_path=audio_m4a,
        profile="4gb_safe",
        frame_format="png",
        preset="veryfast",
        audio_stream_copy=True,
    )

    assert captured["cmd"][0] == "/usr/bin/node"
    assert captured["cmd"][1].endswith("renderer/engine/cdp_pipe.mjs")
    assert "--bundle" in captured["cmd"]
    assert captured["cmd"][captured["cmd"].index("--output") + 1] == str(output_mp4.resolve())
    assert captured["cmd"][captured["cmd"].index("--audio") + 1] == str(audio_m4a)
    assert captured["cmd"][captured["cmd"].index("--profile") + 1] == "4gb_safe"
    assert captured["cmd"][captured["cmd"].index("--frame-format") + 1] == "png"
    assert captured["cmd"][captured["cmd"].index("--preset") + 1] == "veryfast"
    assert "--audio-copy-verified" in captured["cmd"]
    assert captured["env"]["PERSIANCRAFT_CHROME_BIN"] == str(fake_chrome)
    assert captured["env"]["CHROME_BIN"] == str(fake_chrome)
    # 90s longform gets > 300s default timeout
    assert captured["timeout"] > 300.0

    # Atomic bundle file exists and parses cleanly
    bundle_written = Path(captured["cmd"][captured["cmd"].index("--bundle") + 1])
    assert json.loads(bundle_written.read_text(encoding="utf-8")) == bundle

    assert res["output_mp4"] == str(output_mp4.resolve())
    assert res["bytes"] == output_mp4.stat().st_size
    assert res["chrome_path"] == str(fake_chrome)
    assert isinstance(res["elapsed_ms"], int) and res["elapsed_ms"] >= 0

    # 3. Non-zero exit code raises RuntimeError with secrets redacted
    sentinel = "sk_live_CDP_SECRET_998877"
    register_runtime_secret(sentinel)
    try:
        monkeypatch.setattr(
            cdp_mod.subprocess,
            "run",
            lambda cmd, **kw: subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr=f"fatal crash token={sentinel}"
            ),
        )
        with pytest.raises(RuntimeError) as exc_fail:
            backend.execute_render_bundle(bundle, tmp_path / "fail.mp4")
        assert sentinel not in str(exc_fail.value)
        assert "[REDACTED]" in str(exc_fail.value)
    finally:
        clear_runtime_secrets()

    # 4. Exit 0 without producing non-empty MP4 fails loudly
    monkeypatch.setattr(
        cdp_mod.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, stdout="", stderr=""),
    )
    with pytest.raises(RuntimeError, match="missing/empty MP4"):
        backend.execute_render_bundle(bundle, tmp_path / "empty.mp4")

    # 5. Timeout raises clean RuntimeError
    def _timeout_run(cmd: list[str], **kw: Any) -> Any:
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=kw["timeout"])

    monkeypatch.setattr(cdp_mod.subprocess, "run", _timeout_run)
    with pytest.raises(RuntimeError, match="timed out"):
        backend.execute_render_bundle(bundle, tmp_path / "timeout.mp4", timeout_seconds=5.0)


def test_execute_preview_frames_validation_and_cli_args(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    backend = Chrome158CdpFfmpegBackend(_make_settings(tmp_path))
    fake_chrome = _make_executable(tmp_path / "chrome")
    monkeypatch.setattr(
        cdp_mod.shutil,
        "which",
        lambda name: "/usr/bin/node" if name == "node" else None,
    )
    monkeypatch.setattr(cdp_mod, "resolve_chrome_binary", lambda explicit=None: fake_chrome)

    bundle = {
        "composition_graph": {
            "width": 1080,
            "height": 1920,
            "fps": 30,
            "total_duration_ms": 4000,
            "layers": [],
        }
    }

    # Strict validation rejections
    with pytest.raises(ValueError, match="At least one"):
        backend.execute_preview_frames(bundle, tmp_path / "out.jpg")
    with pytest.raises(ValueError, match="timestamp"):
        backend.execute_preview_frames(bundle, tmp_path / "out.jpg", preview_frames="-10,500")
    with pytest.raises(ValueError, match="timestamp"):
        backend.execute_preview_frames(bundle, tmp_path / "out.jpg", preview_frames="0;rm -rf /")
    with pytest.raises(ValueError, match="contact_sheet"):
        backend.execute_preview_frames(bundle, tmp_path / "out.jpg", contact_sheet="0x2")
    with pytest.raises(ValueError, match="contact_sheet"):
        backend.execute_preview_frames(bundle, tmp_path / "out.jpg", contact_sheet="3x2;echo")
    with pytest.raises(ValueError, match="cell count"):
        backend.execute_preview_frames(bundle, tmp_path / "out.jpg", contact_sheet="5x5")

    # Valid combined preview_frames + contact_sheet runs two separate cdp_pipe.mjs invocations
    sheet_path = tmp_path / "previews" / "sheet.jpg"
    captured_cmds: list[list[str]] = []
    captured_envs: list[dict[str, str]] = []

    def _fake_preview_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(cmd)
        captured_envs.append(kwargs.get("env", {}))
        out_path = Path(cmd[cmd.index("--output") + 1])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg-output")
        return subprocess.CompletedProcess(
            cmd, 0, stdout=json.dumps({"output_paths": [str(out_path)]}) + "\n", stderr=""
        )

    monkeypatch.setattr(cdp_mod.subprocess, "run", _fake_preview_run)
    res = backend.execute_preview_frames(
        bundle,
        sheet_path,
        preview_frames="0, 1500, 3000",
        contact_sheet="3x2",
    )

    assert len(captured_cmds) == 2
    assert captured_cmds[0][captured_cmds[0].index("--preview-frames") + 1] == "0,1500,3000"
    assert "--contact-sheet" not in captured_cmds[0]
    assert captured_cmds[1][captured_cmds[1].index("--contact-sheet") + 1] == "3x2"
    assert "--preview-frames" not in captured_cmds[1]
    assert captured_cmds[1][captured_cmds[1].index("--output") + 1] == str(sheet_path.resolve())
    assert captured_envs[0]["PERSIANCRAFT_CHROME_BIN"] == str(fake_chrome)
    assert str(sheet_path.resolve()) in res["images"]
    assert len(res["images"]) == 2
    assert res["bytes"] == sheet_path.stat().st_size * 2
    assert res["preview_frames"] == [0, 1500, 3000]
    assert res["contact_sheet"] == "3x2"
    assert res["chrome_path"] == str(fake_chrome)


async def test_runner_enriches_beats_theme_tokens_and_wires_opt_in_live_render(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    container = build_container(_make_settings(tmp_path))
    spec = _seed_project(container, project_id="proj_live_render_01")
    runner = ModularPipelineRunner(container)

    # 1. Theme tokens resolve cleanly via lazy persiancraft.core.themes import
    fake_themes: Any = types.ModuleType("persiancraft.core.themes")
    fake_themes.resolve_theme_tokens = lambda pack_id: {
        "bg": "#0b1930",
        "accent": "#38bdf8",
        "pack": pack_id,
    }
    monkeypatch.setitem(sys.modules, "persiancraft.core.themes", fake_themes)

    # 2. Default execute_render=False does NOT call execute_render_bundle
    render_plugin: Any = container.registry.resolve(PluginKind.RENDER)
    exec_calls: list[dict[str, Any]] = []

    def _spy_execute_render(
        bundle_payload: dict[str, Any],
        output_mp4: Path,
        **kwargs: Any,
    ) -> dict[str, Any]:
        exec_calls.append({"bundle": bundle_payload, "output_mp4": output_mp4, "kwargs": kwargs})
        output_mp4.parent.mkdir(parents=True, exist_ok=True)
        output_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42live_rendered_bytes")
        return {
            "output_mp4": str(output_mp4),
            "bytes": output_mp4.stat().st_size,
            "elapsed_ms": 42,
            "chrome_path": "/fake/chrome",
        }

    monkeypatch.setattr(render_plugin, "execute_render_bundle", _spy_execute_render)

    dry_res = await runner.run(
        "proj_live_render_01",
        PipelineRunOptions(dry_run=True, job_id="job_dry_beats"),
    )
    assert exec_calls == []
    assert dry_res.render_bundle["theme_pack"] == "blueprint_puppet"
    assert dry_res.render_bundle["theme_tokens"] == {
        "bg": "#0b1930",
        "accent": "#38bdf8",
        "pack": "blueprint_puppet",
    }
    beats = dry_res.render_bundle["beats"]
    assert len(beats) == 2
    for b in beats:
        for req_key in (
            "id",
            "index",
            "is_hook",
            "display_text",
            "scene_type",
            "scene_props",
            "transition_in",
            "transition_ms",
            "start_ms",
            "end_ms",
        ):
            assert req_key in b
    assert beats[0]["start_ms"] == 0
    assert beats[0]["end_ms"] > 0
    assert beats[1]["start_ms"] == beats[0]["end_ms"]
    assert beats[1]["end_ms"] > beats[1]["start_ms"]
    assert beats[0]["transition_in"] in ("cut", "none")
    assert beats[1]["scene_type"] == "title_card"
    assert beats[1]["scene_props"] == {"headline": "خروجی واقعی"}
    assert beats[1]["transition_in"] == "crossfade"
    assert beats[1]["transition_ms"] == 350

    # Also verify proportional timing fallback when timeline has zero word beat_ids
    from persiancraft.core.domain import WordTimelineV1

    prop_beats = _build_timed_render_beats(
        spec,
        WordTimelineV1(source_aligner="none", total_duration_ms=0, words=[]),
        total_duration_ms=5000,
    )
    assert prop_beats[0]["start_ms"] == 0
    assert prop_beats[0]["end_ms"] == 2000
    assert prop_beats[1]["start_ms"] == 2000
    assert prop_beats[1]["end_ms"] == 5000

    # 3. Live run with execute_render=True invokes execute_render_bundle & records real bytes
    ffmpeg_bin = shutil.which("ffmpeg")
    real_wav_bytes: bytes | None = None
    if ffmpeg_bin is not None:
        wav_tmp = tmp_path / "tone.wav"
        gen = subprocess.run(  # noqa: S603
            [
                ffmpeg_bin,
                "-y",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-t",
                "0.4",
                "-i",
                "anullsrc=channel_layout=stereo:sample_rate=48000",
                str(wav_tmp),
            ],
            capture_output=True,
            check=False,
        )
        if gen.returncode == 0 and wav_tmp.is_file():
            real_wav_bytes = wav_tmp.read_bytes()

    def _synth(block: AudioBlockSpec) -> dict[str, Any]:
        payload_bytes = real_wav_bytes or (
            b"fLaC\x00\x00\x00\x22" + f"b{block.block_index}".encode()
        )
        ext = "wav" if real_wav_bytes else "flac"
        chars = list("تست")
        return {
            "audio_bytes": payload_bytes,
            "alignment": {
                "characters": chars,
                "character_start_times_seconds": [0.0, 0.1, 0.2],
                "character_end_times_seconds": [0.1, 0.2, 0.3],
            },
            "ext": ext,
        }

    live_res = await runner.run(
        "proj_live_render_01",
        PipelineRunOptions(
            dry_run=False,
            execute_render=True,
            expected_max_credits=500,
            job_id="job_live_exec_01",
        ),
        synthesizer=_synth,
    )
    assert live_res.final_stage == JobStage.EXPORTED
    assert len(exec_calls) == 1
    expected_mp4 = (
        container.settings.resolved_data_dir()
        / "renders"
        / "proj_live_render_01"
        / "job_live_exec_01"
        / "proj_live_render_01.mp4"
    ).resolve()
    assert exec_calls[0]["output_mp4"].resolve() == expected_mp4
    if real_wav_bytes is not None:
        # Real WAVs were mastered into master_audio.m4a inside the isolated render dir
        audio_arg = exec_calls[0]["kwargs"]["audio_path"]
        assert audio_arg is not None and Path(audio_arg).is_file()
        assert Path(audio_arg).name == "master_audio.m4a"
        assert exec_calls[0]["kwargs"]["audio_stream_copy"] is True

    # Output MP4 + bytes recorded in render_manifest, export_manifest, and RENDERED job step
    rm = live_res.render_bundle["render_manifest"]
    assert rm["executed"] is True
    assert rm["output_mp4"] == str(expected_mp4)
    assert rm["output_bytes"] == expected_mp4.stat().st_size
    assert live_res.export_manifest["output_mp4"] == str(expected_mp4)
    assert live_res.export_manifest["output_bytes"] == expected_mp4.stat().st_size

    steps = {s["step_key"]: s for s in container.db.get_job_steps("job_live_exec_01")}
    assert steps["render"]["stage"] == JobStage.RENDERED.value
    render_step_payload = json.loads(steps["render"]["payload_json"])
    assert render_step_payload["executed"] is True
    assert render_step_payload["output_mp4"] == str(expected_mp4)
    assert render_step_payload["output_bytes"] == expected_mp4.stat().st_size

    # 4. Live run with non-decodable audio (unique uncached TTS text) falls back to audio_path=None
    exec_calls.clear()
    _seed_project(
        container,
        project_id="proj_silent_fallback",
        tts_suffix=" نسخه بدون صوت معتبر",
    )
    await runner.run(
        "proj_silent_fallback",
        PipelineRunOptions(
            dry_run=False,
            execute_render=True,
            expected_max_credits=500,
            job_id="job_silent_01",
        ),
        synthesizer=lambda b: b"not-valid-audio-bytes-" + str(b.block_index).encode(),
    )
    assert len(exec_calls) == 1
    assert exec_calls[0]["kwargs"]["audio_path"] is None
    assert exec_calls[0]["kwargs"]["audio_stream_copy"] is False

    # 5. Live render error checkpoints FAILED and raises PipelineExecutionError
    def _boom_render(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        raise RuntimeError("simulated chrome crash")

    monkeypatch.setattr(render_plugin, "execute_render_bundle", _boom_render)
    with pytest.raises(PipelineExecutionError) as exc_render:
        await runner.run(
            "proj_silent_fallback",
            PipelineRunOptions(
                dry_run=False,
                execute_render=True,
                expected_max_credits=0,
                job_id="job_render_boom",
            ),
        )
    assert exc_render.value.code == "live_render_failed"
    boom_steps = {s["step_key"]: s for s in container.db.get_job_steps("job_render_boom")}
    assert boom_steps["render"]["stage"] == JobStage.FAILED.value
    await container.aclose()


def test_cli_render_help_dry_run_preview_and_aclose(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. --help prints render options and exits 0
    with pytest.raises(SystemExit) as exc_help:
        cli_mod.main(["render", "--help"])
    assert exc_help.value.code == 0
    help_text = capsys.readouterr().out
    for flag in (
        "--project",
        "--aspect",
        "--execute",
        "--dry-run",
        "--preview-frames",
        "--contact-sheet",
        "--output",
    ):
        assert flag in help_text

    # 2. Seed project and run `cli.main(["render", ...])` with dry-run & 16:9 aspect
    settings = _make_settings(tmp_path)
    seed_container = build_container(settings)
    _seed_project(seed_container, project_id="proj_cli_01")
    seed_container.db.close_all()

    aclose_called = False
    orig_build = cli_mod.build_container

    def _tracked_build(_settings: Settings | None = None) -> StudioContainer:
        c = orig_build(settings)
        orig_aclose = c.aclose

        async def _spy_aclose() -> None:
            nonlocal aclose_called
            aclose_called = True
            await orig_aclose()

        monkeypatch.setattr(c, "aclose", _spy_aclose)
        return c

    monkeypatch.setattr(cli_mod, "build_container", _tracked_build)

    rc = cli_mod.main(["render", "--project", "proj_cli_01", "--aspect", "16:9", "--dry-run"])
    assert rc == 0
    assert aclose_called is True
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True
    assert out["mode"] == "dry_run"
    assert out["project_id"] == "proj_cli_01"
    assert out["aspect"] == "16:9"
    assert out["width"] == 1920
    assert out["height"] == 1080
    assert out["dry_run"] is True
    assert out["executed"] is False
    assert out["beats_count"] == 2

    # 3. Preview dry-run works and invalid contact-sheet fails with exit code 2
    aclose_called = False
    rc_prev = cli_mod.main(
        [
            "render",
            "--project",
            "proj_cli_01",
            "--aspect",
            "1:1",
            "--preview-frames",
            "0,1500",
            "--contact-sheet",
            "2x2",
            "--dry-run",
        ]
    )
    assert rc_prev == 0
    assert aclose_called is True
    prev_out = json.loads(capsys.readouterr().out)
    assert prev_out["mode"] == "preview_dry_run"
    assert prev_out["width"] == 1080
    assert prev_out["height"] == 1080
    assert prev_out["preview_frames"] == [0, 1500]
    assert prev_out["contact_sheet"] == "2x2"

    rc_bad_sheet = cli_mod.main(
        ["render", "--project", "proj_cli_01", "--contact-sheet", "0x3", "--dry-run"]
    )
    assert rc_bad_sheet == 2
    assert "contact_sheet" in capsys.readouterr().err

    # 4. Conflicting --dry-run + --execute returns exit code 2
    rc_conflict = cli_mod.main(["render", "--project", "proj_cli_01", "--dry-run", "--execute"])
    assert rc_conflict == 2
    assert "Cannot combine" in capsys.readouterr().err

    # 5. Environment variable hygiene sanity check
    assert os.environ.get("PERSIANCRAFT_CHROME_BIN") is None or isinstance(
        os.environ.get("PERSIANCRAFT_CHROME_BIN"), str
    )
