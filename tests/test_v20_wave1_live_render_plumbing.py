"""Tests for PersianCraft v2.0 Wave 1 Track B live Chromium render plumbing & CLI."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
from datetime import UTC, datetime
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
from persiancraft.pipeline.media_qa import RECEIPT_SCHEMA, _canonical_sha256, sha256_file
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


@pytest.fixture(autouse=True)
def _stub_post_render_media_qa(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fake renderers in this module write placeholder bytes, not real media.

    Real ffmpeg-measured media QA and receipts are covered in tests/test_media_qa.py.
    """

    def _pass(video_path: Path, _expect: Any, **_kwargs: Any) -> dict[str, Any]:
        resolved = Path(video_path).resolve()
        receipt: dict[str, Any] = {
            "schema": RECEIPT_SCHEMA,
            "created_utc": datetime.now(UTC).isoformat(),
            "verdict": "PASS",
            "failed_ids": [],
            "warning_ids": [],
            "checks": [],
            "artifact": {
                "path": str(resolved),
                "bytes": resolved.stat().st_size,
                "sha256": sha256_file(resolved),
            },
        }
        receipt["receipt_sha256"] = _canonical_sha256(receipt)
        return receipt

    monkeypatch.setattr("persiancraft.pipeline.runner.run_media_qa", _pass)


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

    # 2. Successful mocked Popen captures exact argv, env, longform timeout & atomic JSON
    monkeypatch.setattr(cdp_mod, "resolve_chrome_binary", lambda explicit=None: fake_chrome)
    captured: dict[str, Any] = {}

    class _FakePopen:
        def __init__(
            self,
            cmd: list[str],
            *,
            returncode: int = 0,
            stdout: str = '{"ok": true}\n',
            stderr: str = "",
            write_mp4: bool = False,
            env: dict[str, str] | None = None,
        ) -> None:
            self.cmd = cmd
            self.returncode = returncode
            self._stdout = stdout
            self._stderr = stderr
            self._write_mp4 = write_mp4
            captured["cmd"] = cmd
            captured["env"] = env

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            captured["timeout"] = timeout
            if self._write_mp4:
                out_idx = self.cmd.index("--output") + 1
                Path(self.cmd[out_idx]).write_bytes(b"\x00\x00\x00\x18ftypmp42render_ok")
            return self._stdout, self._stderr

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            _ = timeout
            return self.returncode

    monkeypatch.setattr(
        cdp_mod.subprocess,
        "Popen",
        lambda cmd, **kw: _FakePopen(cmd, write_mp4=True, env=kw.get("env")),
    )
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
            "Popen",
            lambda cmd, **kw: _FakePopen(
                cmd,
                returncode=1,
                stdout="",
                stderr=f"fatal crash token={sentinel}",
                env=kw.get("env"),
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
        "Popen",
        lambda cmd, **kw: _FakePopen(
            cmd, returncode=0, stdout="", stderr="", write_mp4=False, env=kw.get("env")
        ),
    )
    with pytest.raises(RuntimeError, match="missing/empty MP4"):
        backend.execute_render_bundle(bundle, tmp_path / "empty.mp4")

    # 5. Timeout terminates gracefully (SIGTERM) and raises clean RuntimeError
    class _GracefulTimeoutPopen:
        def __init__(self, cmd: list[str], **kw: Any) -> None:
            self.cmd = cmd
            self.returncode = -15
            self.calls = 0
            self.terminated = False
            self.killed = False
            _ = kw

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired(cmd=self.cmd, timeout=float(timeout or 0))
            return "", "cleaned up chrome profile"

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            self.killed = True

        def wait(self, timeout: float | None = None) -> int:
            _ = timeout
            return self.returncode

    timeout_procs: list[_GracefulTimeoutPopen] = []

    def _spawn_timeout(cmd: list[str], **kw: Any) -> _GracefulTimeoutPopen:
        p = _GracefulTimeoutPopen(cmd, **kw)
        timeout_procs.append(p)
        return p

    monkeypatch.setattr(cdp_mod.subprocess, "Popen", _spawn_timeout)
    with pytest.raises(RuntimeError, match="timed out"):
        backend.execute_render_bundle(bundle, tmp_path / "timeout.mp4", timeout_seconds=5.0)
    assert len(timeout_procs) == 1
    assert timeout_procs[0].terminated is True
    assert timeout_procs[0].killed is False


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

    class _FakePreviewPopen:
        def __init__(self, cmd: list[str], **kwargs: Any) -> None:
            self.cmd = cmd
            self.returncode = 0
            captured_cmds.append(cmd)
            captured_envs.append(kwargs.get("env", {}))

        def communicate(self, timeout: float | None = None) -> tuple[str, str]:
            _ = timeout
            out_path = Path(self.cmd[self.cmd.index("--output") + 1])
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(b"\xff\xd8\xff\xe0fake-jpeg-output")
            return json.dumps({"output_paths": [str(out_path)]}) + "\n", ""

        def terminate(self) -> None:
            pass

        def kill(self) -> None:
            pass

        def wait(self, timeout: float | None = None) -> int:
            _ = timeout
            return 0

    monkeypatch.setattr(cdp_mod.subprocess, "Popen", _FakePreviewPopen)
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

    # 1. Theme tokens resolve directly via W3C DTCG v2.0 persiancraft.core.themes (no shim)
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
    monkeypatch.setattr(
        render_plugin,
        "healthcheck",
        lambda: {"ok": True, "live_render_ready": True},
    )

    dry_res = await runner.run(
        "proj_live_render_01",
        PipelineRunOptions(dry_run=True, job_id="job_dry_beats"),
    )
    assert exec_calls == []
    assert dry_res.render_bundle["style_pack_id"] == "blueprint_puppet"
    assert isinstance(dry_res.render_bundle["theme_pack"], dict)
    assert dry_res.render_bundle["theme_pack"]["id"] == "blueprint_puppet"
    assert dry_res.render_bundle["theme_pack"]["schema_version"] == "2.0"
    assert dry_res.render_bundle["theme_pack"]["source_schema_version"] == "2.0"
    assert dry_res.render_bundle["theme_tokens"]["--sc-bg"] == "#0B1F3A"
    assert dry_res.render_bundle["theme_tokens"]["--sc-primary"] == "#38BDF8"
    assert dry_res.render_bundle["locale"] == {"lang": "fa", "dir": "rtl"}
    assert isinstance(dry_res.render_bundle["render_profile"], dict)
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
    job_renders_root = (
        container.settings.resolved_data_dir()
        / "renders"
        / "proj_live_render_01"
        / "job_live_exec_01"
    ).resolve()
    actual_mp4 = exec_calls[0]["output_mp4"].resolve()
    assert actual_mp4.is_relative_to(job_renders_root)
    assert actual_mp4.parent.name.startswith("run_default_")
    assert actual_mp4.name == "proj_live_render_01.mp4"
    expected_mp4 = actual_mp4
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


def test_cr19_1_cli_preserves_saved_16x9_aspect_when_flag_omitted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """#1: Omitting --aspect keeps a saved 16:9 project's aspect ratio & reports it in JSON."""
    settings = _make_settings(tmp_path)
    container = build_container(settings)
    spec = ProjectSpecV1.model_validate(
        {
            "schema_version": "1.0",
            "project_meta": {
                "id": "proj_16x9_saved",
                "title": "پروژه افقی ذخیره‌شده",
                "lang": "fa",
                "aspect_ratio": "16:9",
                "safe_zone_profile": "youtube_16x9",
                "fps": 30,
            },
            "beats": [
                {
                    "id": "b0",
                    "index": 0,
                    "is_hook": True,
                    "display_text": "نسبت تصویر افقی باید حفظ شود.",
                    "tts_text": "نسبت تصویر افقی باید حفظ شود.",
                    "target_duration_ms": 2200,
                }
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
    container.db.close_all()

    orig_build = cli_mod.build_container
    monkeypatch.setattr(cli_mod, "build_container", lambda _s=None: orig_build(settings))

    # Omitting --aspect keeps 16:9 (1920x1080)
    rc = cli_mod.main(["render", "--project", "proj_16x9_saved", "--dry-run"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["aspect"] == "16:9"
    assert out["width"] == 1920
    assert out["height"] == 1080

    # Preview dry-run without --aspect also preserves 16:9
    rc_prev = cli_mod.main(
        ["render", "--project", "proj_16x9_saved", "--preview-frames", "0", "--dry-run"]
    )
    assert rc_prev == 0
    prev_out = json.loads(capsys.readouterr().out)
    assert prev_out["aspect"] == "16:9"
    assert prev_out["width"] == 1920
    assert prev_out["height"] == 1080

    # Explicit --aspect 1:1 overrides cleanly
    rc_override = cli_mod.main(
        ["render", "--project", "proj_16x9_saved", "--aspect", "1:1", "--dry-run"]
    )
    assert rc_override == 0
    override_out = json.loads(capsys.readouterr().out)
    assert override_out["aspect"] == "1:1"
    assert override_out["width"] == 1080
    assert override_out["height"] == 1080


async def test_cr19_2_live_expected_max_credits_blocks_mid_run_cas_eviction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#2: Mid-run CAS eviction between preflight and synthesis obeys expected_max_credits."""
    container = build_container(_make_settings(tmp_path))
    _seed_project(container, project_id="proj_cas_evict")
    runner = ModularPipelineRunner(container)

    # Preflight sees all blocks cached (has -> True -> uncached_credits == 0),
    # then CAS GC evicts entries before _process_audio_block calls get_entry (returns None).
    monkeypatch.setattr(container.cas, "has", lambda _key: True)
    monkeypatch.setattr(container.cas, "get_entry", lambda _key: None)

    synth_called = False
    reserve_called = False
    orig_reserve = container.ledger.reserve

    def _spy_reserve(*args: Any, **kwargs: Any) -> str:
        nonlocal reserve_called
        reserve_called = True
        return orig_reserve(*args, **kwargs)

    def _spy_synth(block: AudioBlockSpec) -> bytes:
        nonlocal synth_called
        synth_called = True
        return b"audio-" + block.cache_key.encode()

    monkeypatch.setattr(container.ledger, "reserve", _spy_reserve)

    with pytest.raises(PipelineExecutionError) as exc_info:
        await runner.run(
            "proj_cas_evict",
            PipelineRunOptions(
                dry_run=False,
                execute_render=False,
                expected_max_credits=0,
                job_id="job_evict_guard",
            ),
            synthesizer=_spy_synth,
        )

    assert exc_info.value.status_code == 409
    assert exc_info.value.code == "expected_max_credits_exceeded"
    assert reserve_called is False
    assert synth_called is False
    assert container.ledger.daily_spent_or_reserved() == 0
    await container.aclose()


async def test_cr19_3_pcm_24000_blocks_wrapped_and_mastered_into_m4a(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#3: Default ElevenLabs raw .pcm (pcm_24000) audio blocks are wrapped and mastered."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    container = build_container(_make_settings(tmp_path))
    _seed_project(container, project_id="proj_pcm_live", tts_suffix=" نسخه پی‌سی‌ام")
    runner = ModularPipelineRunner(container)
    render_plugin: Any = container.registry.resolve(PluginKind.RENDER)
    exec_calls: list[dict[str, Any]] = []

    def _spy_render(
        bundle_payload: dict[str, Any], output_mp4: Path, **kwargs: Any
    ) -> dict[str, Any]:
        exec_calls.append({"bundle": bundle_payload, "output_mp4": output_mp4, "kwargs": kwargs})
        output_mp4.parent.mkdir(parents=True, exist_ok=True)
        output_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42pcm_ok")
        return {
            "output_mp4": str(output_mp4),
            "bytes": output_mp4.stat().st_size,
            "elapsed_ms": 15,
            "chrome_path": "/fake/chrome",
        }

    monkeypatch.setattr(render_plugin, "execute_render_bundle", _spy_render)
    monkeypatch.setattr(
        render_plugin, "healthcheck", lambda: {"ok": True, "live_render_ready": True}
    )

    # 0.25s of signed 16-bit LE 24 kHz mono PCM (6000 samples * 2 bytes = 12000 bytes)
    raw_pcm_bytes = b"\x00\x00" * 6000

    def _pcm_synth(block: AudioBlockSpec) -> dict[str, Any]:
        _ = block
        return {
            "audio_bytes": raw_pcm_bytes,
            "output_format": "pcm_24000",
            "alignment": {
                "characters": list("تست"),
                "character_start_times_seconds": [0.0, 0.08, 0.16],
                "character_end_times_seconds": [0.08, 0.16, 0.24],
            },
        }

    res = await runner.run(
        "proj_pcm_live",
        PipelineRunOptions(
            dry_run=False,
            execute_render=True,
            expected_max_credits=500,
            job_id="job_pcm_01",
        ),
        synthesizer=_pcm_synth,
    )
    assert res.final_stage == JobStage.EXPORTED
    assert len(exec_calls) == 1
    assert all(
        str(art["audio_path"]).endswith(".flac")
        and Path(str(art["audio_path"])).read_bytes()[:4] == b"fLaC"
        for art in res.render_bundle["audio_blocks"]
    )
    mastered_path = exec_calls[0]["kwargs"]["audio_path"]
    assert mastered_path is not None
    assert Path(mastered_path).is_file()
    assert Path(mastered_path).name == "master_audio.m4a"
    assert Path(mastered_path).stat().st_size > 0
    assert exec_calls[0]["kwargs"]["audio_stream_copy"] is True
    await container.aclose()


async def test_cr19_4_post_atempo_below_one_stretches_composition_graph_and_frames(
    tmp_path: Path,
) -> None:
    """#4: post_atempo < 1.0 stretches composition_graph duration, layers, and total_frames."""
    container = build_container(_make_settings(tmp_path))
    spec = ProjectSpecV1.model_validate(
        {
            "schema_version": "1.0",
            "project_meta": {
                "id": "proj_slow_atempo",
                "title": "تست کشیدگی زمان",
                "lang": "fa",
                "fps": 30,
            },
            "beats": [
                {
                    "id": "b0",
                    "index": 0,
                    "is_hook": True,
                    "display_text": "بیت اول با سرعت کمتر.",
                    "tts_text": "بیت اول با سرعت کمتر.",
                    "target_duration_ms": 2000,
                },
                {
                    "id": "b1",
                    "index": 1,
                    "is_hook": False,
                    "display_text": "بیت دوم برای بررسی فریم‌ها.",
                    "tts_text": "بیت دوم برای بررسی فریم‌ها.",
                    "target_duration_ms": 3000,
                },
            ],
            "audio_config": {
                "voice_provider": "elevenlabs_rest",
                "voice_id": "inf_persian_clone_01",
                "model_id": "eleven_v4_turbo",
                "post_atempo": 0.85,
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
    runner = ModularPipelineRunner(container)

    def _aligned_synth(block: AudioBlockSpec) -> dict[str, Any]:
        dur = 2.0 if block.block_index == 0 else 3.0
        chars = list("تست")
        return {
            "audio_bytes": b"fLaC\x00\x00\x00\x22" + str(block.block_index).encode(),
            "ext": "flac",
            "alignment": {
                "characters": chars,
                "character_start_times_seconds": [0.0, dur * 0.4, dur * 0.8],
                "character_end_times_seconds": [dur * 0.4, dur * 0.8, dur],
            },
        }

    res = await runner.run(
        "proj_slow_atempo",
        PipelineRunOptions(
            dry_run=False,
            execute_render=False,
            expected_max_credits=500,
            job_id="job_slow_atempo",
        ),
        synthesizer=_aligned_synth,
    )

    # Base target duration is 5000ms; aligned 5000ms stretched at 0.85x -> 5882ms
    assert res.composition_graph.total_duration_ms >= 5880
    bundle = res.render_bundle
    assert bundle["canvas"]["total_duration_ms"] == res.composition_graph.total_duration_ms
    assert (
        bundle["composition_graph"]["total_duration_ms"]
        == res.composition_graph.total_duration_ms
    )
    beats = bundle["beats"]
    assert beats[-1]["end_ms"] <= res.composition_graph.total_duration_ms
    encoded_window_ms = (bundle["canvas"]["total_frames"] / bundle["canvas"]["fps"]) * 1000.0
    assert encoded_window_ms >= beats[-1]["end_ms"]

    captions = [
        ly for ly in res.composition_graph.layers if ly.id == "system_rtl_captions"
    ]
    assert len(captions) == 1
    assert captions[0].time_window.end_ms == res.composition_graph.total_duration_ms
    await container.aclose()


async def test_cr19_5_aspect_override_applied_before_linter_and_compositor(
    tmp_path: Path,
) -> None:
    """#5: opts.aspect_ratio updates ProjectMeta & safe_zone_profile BEFORE lint & compile."""
    container = build_container(_make_settings(tmp_path))
    _seed_project(container, project_id="proj_aspect_pre_layout")
    runner = ModularPipelineRunner(container)

    res = await runner.run(
        "proj_aspect_pre_layout",
        PipelineRunOptions(dry_run=True, aspect_ratio="16:9"),
    )
    assert res.qa_passed is True
    assert res.composition_graph.aspect_ratio == "16:9"
    assert res.composition_graph.width == 1920
    assert res.composition_graph.height == 1080
    assert res.composition_graph.safe_zone_profile == "youtube_16x9"
    assert res.composition_graph.safe_area.x2 <= 1920
    assert res.composition_graph.safe_area.y2 <= 1080
    # System captions layer must be laid out inside the 1920x1080 landscape canvas & safe area.
    for layer in res.composition_graph.layers:
        assert layer.rect.x2 <= 1920
        assert layer.rect.y2 <= 1080
        assert layer.safe_zone_ok is True
    await container.aclose()


async def test_cr19_6_and_7_split_worker_and_render_prereqs_fail_before_tts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#6 & #7: split_render_worker (409) and missing live_render_ready (503) fail before TTS."""
    # #6: split_render_worker=True blocks execute_render=True with 409 before TTS
    split_settings = _make_settings(tmp_path / "split").model_copy(
        update={"split_render_worker": True}
    )
    split_container = build_container(split_settings)
    _seed_project(split_container, project_id="proj_split_guard")
    split_runner = ModularPipelineRunner(split_container)
    synth_calls = 0

    def _never_synth(block: AudioBlockSpec) -> bytes:
        nonlocal synth_calls
        synth_calls += 1
        return b"audio-" + block.cache_key.encode()

    with pytest.raises(PipelineExecutionError) as exc_split:
        await split_runner.run(
            "proj_split_guard",
            PipelineRunOptions(
                dry_run=False,
                execute_render=True,
                expected_max_credits=500,
                job_id="job_split_409",
            ),
            synthesizer=_never_synth,
        )
    assert exc_split.value.status_code == 409
    assert exc_split.value.code == "split_render_worker_required"
    assert synth_calls == 0
    assert split_container.ledger.daily_spent_or_reserved() == 0
    await split_container.aclose()

    # #7a: live_render_ready=False fails fast with 503 BEFORE paid TTS synthesis
    c2 = build_container(_make_settings(tmp_path / "prereq"))
    _seed_project(c2, project_id="proj_prereq_guard")
    r2 = ModularPipelineRunner(c2)
    rp: Any = c2.registry.resolve(PluginKind.RENDER)
    monkeypatch.setattr(
        rp,
        "healthcheck",
        lambda: {"ok": True, "live_render_ready": False, "chromium_available": False},
    )

    with pytest.raises(PipelineExecutionError) as exc_prereq:
        await r2.run(
            "proj_prereq_guard",
            PipelineRunOptions(
                dry_run=False,
                execute_render=True,
                expected_max_credits=500,
                job_id="job_prereq_503",
            ),
            synthesizer=_never_synth,
        )
    assert exc_prereq.value.status_code == 503
    assert exc_prereq.value.code == "render_prerequisites_missing"
    assert synth_calls == 0
    assert c2.ledger.daily_spent_or_reserved() == 0

    # #7b: Mocked backend returning {"ok": True} (no live_render_ready key) still passes
    monkeypatch.setattr(rp, "healthcheck", lambda: {"ok": True})
    monkeypatch.setattr(
        rp,
        "execute_render_bundle",
        lambda _b, out_mp4, **_kw: (
            out_mp4.parent.mkdir(parents=True, exist_ok=True),
            out_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42ok"),
            {"output_mp4": str(out_mp4), "bytes": out_mp4.stat().st_size},
        )[2],
    )
    ok_res = await r2.run(
        "proj_prereq_guard",
        PipelineRunOptions(
            dry_run=False,
            execute_render=True,
            expected_max_credits=500,
            job_id="job_prereq_mock_ok",
        ),
        synthesizer=lambda b: b"not-audio-" + str(b.block_index).encode(),
    )
    assert ok_res.final_stage == JobStage.EXPORTED
    await c2.aclose()


async def test_cr19_8_concurrent_same_job_id_isolated_render_dirs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#8: Reusing the same project_id + job_id isolates per-execution render directories."""
    container = build_container(_make_settings(tmp_path))
    _seed_project(container, project_id="proj_iso_01")
    runner = ModularPipelineRunner(container)
    render_plugin: Any = container.registry.resolve(PluginKind.RENDER)
    captured_dirs: list[Path] = []

    def _spy_render(
        bundle_payload: dict[str, Any],
        output_mp4: Path,
        *,
        bundle_path: Path | None = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        target_bundle = bundle_path or (output_mp4.parent / "render_bundle.json")
        target_bundle.parent.mkdir(parents=True, exist_ok=True)
        target_bundle.write_text(json.dumps(bundle_payload), encoding="utf-8")
        output_mp4.write_bytes(
            f"mp4-{bundle_payload['canvas']['aspect_ratio']}".encode()
        )
        captured_dirs.append(output_mp4.parent.resolve())
        return {"output_mp4": str(output_mp4), "bytes": output_mp4.stat().st_size}

    monkeypatch.setattr(render_plugin, "execute_render_bundle", _spy_render)
    monkeypatch.setattr(
        render_plugin, "healthcheck", lambda: {"ok": True, "live_render_ready": True}
    )

    r1 = await runner.run(
        "proj_iso_01",
        PipelineRunOptions(
            dry_run=False,
            execute_render=True,
            aspect_ratio="9:16",
            expected_max_credits=500,
            job_id="shared_job_42",
        ),
        synthesizer=lambda b: b"fake-" + str(b.block_index).encode(),
    )
    r2 = await runner.run(
        "proj_iso_01",
        PipelineRunOptions(
            dry_run=False,
            execute_render=True,
            aspect_ratio="16:9",
            expected_max_credits=0,
            job_id="shared_job_42",
        ),
    )

    assert len(captured_dirs) == 2
    assert captured_dirs[0] != captured_dirs[1]
    assert captured_dirs[0].name.startswith("run_9x16_")
    assert captured_dirs[1].name.startswith("run_16x9_")
    # Neither run clobbered the other's MP4 or render_bundle.json
    mp4_1 = Path(r1.render_bundle["render_manifest"]["output_mp4"])
    mp4_2 = Path(r2.render_bundle["render_manifest"]["output_mp4"])
    assert mp4_1.read_bytes() == b"mp4-9:16"
    assert mp4_2.read_bytes() == b"mp4-16:9"
    assert json.loads((captured_dirs[0] / "render_bundle.json").read_text())["canvas"][
        "aspect_ratio"
    ] == "9:16"
    assert json.loads((captured_dirs[1] / "render_bundle.json").read_text())["canvas"][
        "aspect_ratio"
    ] == "16:9"
    await container.aclose()


def test_cr19_9_cdp_timeout_sigterm_then_sigkill_fallback_and_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#9: Timeout sends SIGTERM, waits 3s, escalates to SIGKILL+wait if stuck, and redacts."""
    backend = Chrome158CdpFfmpegBackend(_make_settings(tmp_path))
    fake_chrome = _make_executable(tmp_path / "chrome")
    monkeypatch.setattr(
        cdp_mod.shutil, "which", lambda name: "/usr/bin/node" if name == "node" else None
    )
    monkeypatch.setattr(cdp_mod, "resolve_chrome_binary", lambda explicit=None: fake_chrome)

    bundle = {
        "composition_graph": {
            "width": 1080,
            "height": 1920,
            "fps": 30,
            "total_duration_ms": 2000,
            "layers": [],
        }
    }

    sentinel = "sk_live_TIMEOUT_SECRET_4455"
    register_runtime_secret(sentinel)
    try:
        events: list[str] = []
        comm_timeouts: list[float | None] = []

        class _StubbornPopen:
            def __init__(self, cmd: list[str], **kw: Any) -> None:
                self.cmd = cmd
                self.returncode = -9
                self._comm_calls = 0
                _ = kw

            def communicate(self, timeout: float | None = None) -> tuple[str, str]:
                self._comm_calls += 1
                comm_timeouts.append(timeout)
                if self._comm_calls == 1:
                    raise subprocess.TimeoutExpired(cmd=self.cmd, timeout=float(timeout or 0))
                if self._comm_calls == 2:
                    raise subprocess.TimeoutExpired(cmd=self.cmd, timeout=float(timeout or 0))
                return "", f"stuck secret={sentinel}"

            def terminate(self) -> None:
                events.append("terminate")

            def kill(self) -> None:
                events.append("kill")

            def wait(self, timeout: float | None = None) -> int:
                _ = timeout
                events.append("wait")
                return self.returncode

        monkeypatch.setattr(cdp_mod.subprocess, "Popen", _StubbornPopen)

        with pytest.raises(RuntimeError) as exc_render:
            backend.execute_render_bundle(
                bundle, tmp_path / "stuck.mp4", timeout_seconds=4.0
            )
        assert "timed out" in str(exc_render.value)
        assert sentinel not in str(exc_render.value)
        assert "[REDACTED]" in str(exc_render.value)
        assert events == ["terminate", "kill", "wait"]
        assert comm_timeouts == [4.0, 3.0, 1.0]

        # Same graceful SIGTERM -> 3s wait -> SIGKILL behavior for execute_preview_frames
        events.clear()
        comm_timeouts.clear()
        with pytest.raises(RuntimeError, match="timed out"):
            backend.execute_preview_frames(
                bundle, tmp_path / "stuck_prev.jpg", preview_frames="0", timeout_seconds=2.5
            )
        assert events == ["terminate", "kill", "wait"]
        assert comm_timeouts == [2.5, 3.0, 1.0]
    finally:
        clear_runtime_secrets()


async def test_cr19_12_and_13_scene_props_asset_validation_and_unified_theme_pack(
    tmp_path: Path,
) -> None:
    """#12 & #13: Validate/map scene_props image refs & emit normalized theme_pack + flat tokens."""
    settings = _make_settings(tmp_path)
    assets_dir = settings.resolved_assets_dir()
    (assets_dir / "photos").mkdir(parents=True, exist_ok=True)
    (assets_dir / "photos" / "on_disk.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")

    container = build_container(settings)
    spec = ProjectSpecV1.model_validate(
        {
            "schema_version": "1.0",
            "project_meta": {
                "id": "proj_assets_theme",
                "title": "تست دارایی و تم سوئیسی",
                "lang": "fa",
                "style_pack_id": "swiss_minimal_paper",
                "fps": 30,
            },
            "beats": [
                {
                    "id": "b0",
                    "index": 0,
                    "is_hook": True,
                    "display_text": "تصویر اعلام‌شده باید به مسیر دارایی نگاشت شود.",
                    "tts_text": "تصویر اعلام‌شده باید به مسیر دارایی نگاشت شود.",
                    "target_duration_ms": 2000,
                    "visual_mode": "hero_art",
                    "asset_refs": ["photos/declared.jpg"],
                    "scene_props": {
                        "image_url": "photos/declared.jpg",
                        "media_ref": "/assets/photos/on_disk.png",
                        "headline": "کارت اول",
                    },
                },
                {
                    "id": "b1",
                    "index": 1,
                    "is_hook": False,
                    "display_text": "مسیرهای اعلام‌نشده نباید به سرور ارسال شوند.",
                    "tts_text": "مسیرهای اعلام‌نشده نباید به سرور ارسال شوند.",
                    "target_duration_ms": 2000,
                    "visual_mode": "hero_art",
                    "scene_props": {
                        "image_url": "undeclared_404.png",
                        "media_ref": "../../etc/passwd",
                        "headline": "کارت دوم",
                    },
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
    runner = ModularPipelineRunner(container)
    res = await runner.run("proj_assets_theme", PipelineRunOptions(dry_run=True))
    bundle = res.render_bundle

    # #12: Declared & safe on-disk assets mapped to /assets/<key>; undeclared/unsafe omitted
    assert "photos/declared.jpg" in bundle["assets"]
    assert "photos/on_disk.png" in bundle["assets"]
    assert "undeclared_404.png" not in bundle["assets"]

    b0_props = bundle["beats"][0]["scene_props"]
    assert b0_props["image_url"] == "/assets/photos/declared.jpg"
    assert b0_props["media_ref"] == "/assets/photos/on_disk.png"
    assert b0_props["headline"] == "کارت اول"

    b1_props = bundle["beats"][1]["scene_props"]
    assert "image_url" not in b1_props
    assert "media_ref" not in b1_props
    assert b1_props["headline"] == "کارت دوم"

    # #12b: On-disk scene_props media ref with unsupported ext is caught by _validate_media_assets
    (assets_dir / "photos" / "not_an_image.txt").write_text("plain text", encoding="utf-8")
    bad_ext_spec = ProjectSpecV1.model_validate(
        {
            "schema_version": "1.0",
            "project_meta": {"id": "proj_bad_scene_ext", "title": "فرمت نامعتبر", "lang": "fa"},
            "beats": [
                {
                    "id": "b0",
                    "index": 0,
                    "is_hook": True,
                    "display_text": "فایل متنی نباید به عنوان تصویر قبول شود.",
                    "tts_text": "فایل متنی نباید به عنوان تصویر قبول شود.",
                    "target_duration_ms": 2000,
                    "visual_mode": "hero_art",
                    "scene_props": {"image_url": "photos/not_an_image.txt"},
                }
            ],
            "audio_config": {
                "voice_provider": "elevenlabs_rest",
                "voice_id": "inf_persian_clone_01",
                "model_id": "eleven_v4_turbo",
            },
        }
    )
    container.db.upsert_project(
        project_id=bad_ext_spec.project_meta.id,
        title=bad_ext_spec.project_meta.title,
        status=bad_ext_spec.project_meta.status.value,
        spec_json=bad_ext_spec.model_dump_json(),
        brand_kit_id=None,
        ad_campaign_id=None,
    )
    with pytest.raises(PipelineExecutionError) as exc_media:
        await runner.run("proj_bad_scene_ext", PipelineRunOptions(dry_run=True))
    assert exc_media.value.code == "media_validation_failed"

    # #13: Unified theme_pack (full normalized dict) + theme_tokens (flat css_vars) + style_pack_id
    assert bundle["style_pack_id"] == "swiss_minimal_paper"
    assert isinstance(bundle["theme_pack"], dict)
    assert bundle["theme_pack"]["id"] == "swiss_minimal_paper"
    assert bundle["theme_pack"]["palette"]["background"] == "#F7F4EE"
    assert isinstance(bundle["theme_tokens"], dict)
    assert bundle["theme_tokens"]["--sc-bg"] == "#F7F4EE"
    assert bundle["theme_tokens"]["--sc-radius-md"] == "4px"
    await container.aclose()
