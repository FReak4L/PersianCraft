"""Post-render media QA: real ffmpeg measurements and a tamper-evident receipt."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from persiancraft.pipeline import media_qa
from persiancraft.pipeline.media_qa import (
    RECEIPT_SCHEMA,
    MediaExpectations,
    _canonical_sha256,
    measure_loudness,
    measure_video,
    probe_media,
    run_media_qa,
    verify_receipt,
    write_receipt,
)

FFMPEG = shutil.which("ffmpeg")
requires_ffmpeg = pytest.mark.skipif(
    FFMPEG is None or shutil.which("ffprobe") is None, reason="ffmpeg/ffprobe not available"
)


def _make_video(
    path: Path, *, seconds: float = 2.0, size: str = "320x568", black: bool = False,
    audio: str | None = "sine=frequency=440:sample_rate=48000",
    audio_filter: str = "volume=-12dB",
) -> Path:  # fmt: skip
    assert FFMPEG is not None
    video_src = f"color=c=black:s={size}:r=30" if black else f"testsrc2=s={size}:r=30"
    cmd = [FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i", f"{video_src}:d={seconds}"]
    if audio is not None:
        cmd += ["-f", "lavfi", "-i", f"{audio}:d={seconds}", "-af", audio_filter]
    cmd += [
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,"
        "setparams=range=tv:color_primaries=bt709:color_trc=bt709:colorspace=bt709",
        "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
        "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
        "-color_range", "tv",
        "-shortest",
    ]  # fmt: skip
    if audio is not None:
        cmd += ["-c:a", "aac", "-ar", "48000", "-ac", "2", "-b:a", "96k"]
    cmd.append(str(path))
    subprocess.run(cmd, check=True, timeout=60)  # noqa: S603
    return path


def _expect(**overrides: object) -> MediaExpectations:
    base: dict[str, object] = {
        "width": 320, "height": 568, "fps": 30, "duration_s": 2.0, "target_lufs": None,
    }  # fmt: skip
    base.update(overrides)
    return MediaExpectations(**base)  # type: ignore[arg-type]


def _check(receipt: dict, check_id: str) -> dict:
    return next(c for c in receipt["checks"] if c["id"] == check_id)


@requires_ffmpeg
def test_good_render_passes_and_receipt_verifies(tmp_path: Path) -> None:
    video = _make_video(tmp_path / "ok.mp4")
    receipt = run_media_qa(video, _expect(), spec_sha256="abc", tool_version="t")
    assert receipt["schema"] == RECEIPT_SCHEMA
    assert receipt["verdict"] == "PASS", receipt["checks"]
    assert receipt["probe"]["width"] == 320
    assert len(receipt["artifact"]["sha256"]) == 64
    path = write_receipt(receipt, tmp_path / "ok.qa_receipt.json")
    assert verify_receipt(path) == (True, [])


@requires_ffmpeg
def test_wrong_size_and_duration_fail(tmp_path: Path) -> None:
    video = _make_video(tmp_path / "small.mp4")
    receipt = run_media_qa(video, _expect(width=1080, height=1920, duration_s=10.0))
    assert receipt["verdict"] == "FAIL"
    assert {"dims", "duration_s"} <= set(receipt["failed_ids"])


@requires_ffmpeg
def test_black_video_fails(tmp_path: Path) -> None:
    video = _make_video(tmp_path / "black.mp4", black=True)
    receipt = run_media_qa(video, _expect())
    assert receipt["verdict"] == "FAIL"
    assert "black_longest_s" in receipt["failed_ids"]


@requires_ffmpeg
def test_missing_audio_fails_when_required(tmp_path: Path) -> None:
    video = _make_video(tmp_path / "silent.mp4", audio=None)
    receipt = run_media_qa(video, _expect())
    assert "audio_stream" in receipt["failed_ids"]
    relaxed = run_media_qa(video, _expect(require_audio=False))
    assert relaxed["verdict"] == "PASS"


@requires_ffmpeg
def test_loudness_is_measured_against_target(tmp_path: Path) -> None:
    video = _make_video(tmp_path / "loud.mp4")
    receipt = run_media_qa(video, _expect(target_lufs=-40.0))
    lufs = _check(receipt, "lufs_i")
    assert isinstance(lufs["value"], float)
    assert lufs["pass"] is False
    assert "lufs_i" in receipt["failed_ids"]


@requires_ffmpeg
def test_unreadable_or_missing_file_fails(tmp_path: Path) -> None:
    fake = tmp_path / "fake.mp4"
    fake.write_bytes(b"not really an mp4")
    assert run_media_qa(fake, _expect())["failed_ids"] == ["readable"]
    assert run_media_qa(tmp_path / "nope.mp4", _expect())["failed_ids"] == ["file_exists"]


@requires_ffmpeg
def test_tampering_is_detected(tmp_path: Path) -> None:
    video = _make_video(tmp_path / "t.mp4")
    path = write_receipt(run_media_qa(video, _expect()), tmp_path / "t.json")

    edited = json.loads(path.read_text(encoding="utf-8"))
    edited["verdict"] = "PASS" if edited["verdict"] == "FAIL" else "FAIL"
    forged = tmp_path / "forged.json"
    forged.write_text(json.dumps(edited), encoding="utf-8")
    ok, problems = verify_receipt(forged)
    assert ok is False and any("edited" in p for p in problems)

    with video.open("ab") as handle:
        handle.write(b"\x00")
    ok, problems = verify_receipt(path)
    assert ok is False and any("file changed" in p for p in problems)


@requires_ffmpeg
def test_unverified_when_tools_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video = _make_video(tmp_path / "u.mp4")
    monkeypatch.setattr("persiancraft.pipeline.media_qa.shutil.which", lambda _name: None)
    receipt = run_media_qa(video, _expect())
    assert receipt["verdict"] == "UNVERIFIED"
    assert receipt["checks"] == []


# --------------------------------------------------------------------------------------
# End to end through MCP: the receipt decides video_ready; a failing file is refused
# --------------------------------------------------------------------------------------


async def _mcp_live_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, seconds: float) -> dict:
    from persiancraft.core.container import build_container
    from persiancraft.core.domain import AudioBlockSpec, PluginKind
    from persiancraft.core.security import hash_password
    from persiancraft.core.settings import Settings
    from persiancraft.mcp_server import PersianCraftMcpToolset

    settings = Settings(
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
    container = build_container(settings)
    render_plugin: Any = container.registry.resolve(PluginKind.RENDER)

    def _render(_bundle: dict[str, Any], output_mp4: Path, **_kwargs: Any) -> dict[str, Any]:
        _make_video(
            output_mp4,
            seconds=seconds,
            size="1080x1920",
            audio_filter="loudnorm=I=-14:TP=-1.5:LRA=7",
        )
        return {"output_mp4": str(output_mp4), "bytes": output_mp4.stat().st_size}

    monkeypatch.setattr(render_plugin, "execute_render_bundle", _render)
    monkeypatch.setattr(
        render_plugin, "healthcheck", lambda: {"ok": True, "live_render_ready": True}
    )

    def _synth(block: AudioBlockSpec) -> dict[str, Any]:
        return {
            "audio_bytes": b"fLaC\x00\x00\x00\x22" + f"blk-{block.block_index}".encode(),
            "alignment": {
                "characters": list("تست"),
                "character_start_times_seconds": [0.0, 0.1, 0.2],
                "character_end_times_seconds": [0.1, 0.2, 0.3],
            },
            "ext": "flac",
        }

    toolset = PersianCraftMcpToolset(container, synthesizer=_synth)
    try:
        video_md = (
            "---\ntitle: آزمون کیفیت\nrequire_hero_approval: false\nfps: 30\n---\n"
            "## Beat b1 [hook]\n- display: سلام دنیا\n- duration_ms: 2000\n"
        )
        created = await toolset.project_create_or_update(video_md=video_md, project_id="qa_e2e")
        assert created["ok"] is True, created
        return await toolset.approve_and_render(
            "qa_e2e", expected_max_credits=5000, execute_render=True
        )
    finally:
        await container.aclose()


@requires_ffmpeg
async def test_mcp_live_render_with_wrong_length_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    res = await _mcp_live_run(tmp_path, monkeypatch, seconds=8.0)
    assert res["ok"] is False
    assert res["error"]["code"] == "media_qa_failed"
    assert "duration_s" in res["error"]["details"]["media_qa_failed_ids"]
    assert res["error"]["details"]["hint"]
    receipt_path = Path(res["error"]["details"]["qa_receipt_path"])
    assert verify_receipt(receipt_path) == (False, ["receipt verdict is not PASS (got 'FAIL')"])


@requires_ffmpeg
async def test_mcp_good_render_is_video_ready_with_verifiable_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    res = await _mcp_live_run(tmp_path, monkeypatch, seconds=2.0)
    assert res["ok"] is True, res.get("error")
    assert res["media_qa_verdict"] == "PASS"
    assert res["video_ready"] is True
    assert verify_receipt(Path(res["qa_receipt_path"])) == (True, [])


# --------------------------------------------------------------------------------------
# Regression tests for PR #26 audit findings (P0-1..P0-3, P1-1..P1-4, P2-2)
# --------------------------------------------------------------------------------------


@requires_ffmpeg
def test_digital_silence_anullsrc_emits_strict_json_and_fails_loudness(tmp_path: Path) -> None:
    video = _make_video(
        tmp_path / "silence.mp4",
        audio="anullsrc=r=48000:cl=stereo",
        audio_filter="anull",
    )
    receipt = run_media_qa(video, _expect(target_lufs=-14.0))
    assert receipt["verdict"] == "FAIL"
    assert {"lufs_i", "true_peak_dbtp"} <= set(receipt["failed_ids"])
    lufs = _check(receipt, "lufs_i")
    peak = _check(receipt, "true_peak_dbtp")
    assert lufs["pass"] is False
    assert lufs["value"] is None or lufs["value"] <= -60.0
    assert peak["value"] is None and peak["pass"] is False

    out_path = write_receipt(receipt, tmp_path / "silence.qa_receipt.json")
    raw_text = out_path.read_text(encoding="utf-8")
    assert "Infinity" not in raw_text and "NaN" not in raw_text
    json.loads(raw_text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert verify_receipt(out_path, expected_artifact=video) == (
        False,
        ["receipt verdict is not PASS (got 'FAIL')"],
    )


def test_measure_loudness_maps_inf_and_nan_to_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stderr = (
        "Summary:\n  Integrated loudness:\n    I: -inf LUFS\n    LRA: 0.0 LU\n"
        "  True peak:\n    Peak: -inf dBFS\n"
    )
    monkeypatch.setattr(
        media_qa,
        "_run",
        lambda _cmd: subprocess.CompletedProcess([], 0, "", stderr),
    )
    res = measure_loudness(tmp_path / "silent.mp4", "ffmpeg")
    assert res == {"lufs_i": None, "lra": 0.0, "true_peak_dbtp": None}


def test_canonical_sha256_and_write_receipt_reject_non_finite_floats(tmp_path: Path) -> None:
    bad = {"schema": RECEIPT_SCHEMA, "val": float("-inf")}
    with pytest.raises(ValueError):
        _canonical_sha256(bad)
    with pytest.raises(ValueError):
        write_receipt(bad, tmp_path / "bad.json")


def test_measure_video_and_loudness_fail_on_nonzero_exit_or_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "dummy.mp4"
    video.write_bytes(b"mp4")

    def _boom_timeout(cmd: list[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise subprocess.TimeoutExpired(cmd, 180)

    monkeypatch.setattr(media_qa.subprocess, "run", _boom_timeout)
    probe_timeout = probe_media(video, "ffprobe")
    assert "timed out" in probe_timeout["error"]

    monkeypatch.setattr(
        media_qa,
        "_run",
        lambda _cmd: subprocess.CompletedProcess([], 1, "", "corrupt frame"),
    )
    assert measure_video(video, "ffmpeg", 2.0) == {"error": "corrupt frame"}
    assert measure_loudness(video, "ffmpeg") == {"error": "corrupt frame"}

    def _fake_probe(_path: Path, _bin: str) -> dict[str, Any]:
        return {
            "width": 1080,
            "height": 1920,
            "fps": 30.0,
            "duration_s": 2.0,
            "acodec": "aac",
        }

    monkeypatch.setattr(media_qa, "probe_media", _fake_probe)
    monkeypatch.setattr(media_qa.shutil, "which", lambda name: f"/usr/bin/{name}")
    receipt = run_media_qa(video, MediaExpectations(1080, 1920, 30.0, 2.0, target_lufs=-14.0))
    assert receipt["verdict"] == "FAIL"
    assert {"video_decode", "audio_decode"} <= set(receipt["failed_ids"])


def test_probe_media_handles_bad_json_na_values_vfr_and_zero_duration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "v.mp4"
    video.write_bytes(b"mp4")

    monkeypatch.setattr(
        media_qa,
        "_run",
        lambda _cmd: subprocess.CompletedProcess([], 0, "not json", ""),
    )
    assert "invalid ffprobe JSON" in probe_media(video, "ffprobe")["error"]

    # VFR stream: avg_frame_rate=0/0, nb_frames=60, duration=2.0 -> 30.0 fps; N/A sample_rate
    vfr_payload = {
        "streams": [
            {
                "codec_type": "video",
                "width": "1080",
                "height": "1920",
                "avg_frame_rate": "0/0",
                "r_frame_rate": "90000/1",
                "nb_frames": "60",
                "duration": "2.0",
            },
            {"codec_type": "audio", "codec_name": "aac", "sample_rate": "N/A", "channels": 2},
        ],
        "format": {"duration": "N/A"},
    }
    monkeypatch.setattr(
        media_qa,
        "_run",
        lambda _cmd: subprocess.CompletedProcess([], 0, json.dumps(vfr_payload), ""),
    )
    probed = probe_media(video, "ffprobe")
    assert probed["fps"] == 30.0
    assert probed["duration_s"] == 2.0
    assert probed["sample_rate"] == 0

    # Absurd r_frame_rate (>240) without nb_frames falls back to 0.0; duration_s <= 0 fails
    vfr_payload["streams"][0]["nb_frames"] = "N/A"  # type: ignore[index]
    vfr_payload["streams"][0]["duration"] = "0"  # type: ignore[index]
    probed_zero = probe_media(video, "ffprobe")
    assert probed_zero["fps"] == 0.0
    assert probed_zero["duration_s"] == 0.0
    assert measure_video(video, "ffmpeg", 0.0) == {"error": "non-positive duration_s"}


def test_measure_video_short_blackdetect_threshold_and_trailing_freeze(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_cmds: list[list[str]] = []

    def _fake_run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        captured_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "freeze_start: 0.05\n")

    monkeypatch.setattr(media_qa, "_run", _fake_run)
    res = measure_video(tmp_path / "short.mp4", "ffmpeg", 0.16)
    cmd = captured_cmds[0]
    assert "-xerror" in cmd
    vf_arg = cmd[cmd.index("-vf") + 1]
    assert "blackdetect=d=0:" in vf_arg
    assert res["freeze_longest_s"] == 0.11

    # measure_loudness also passes -xerror
    measure_loudness(tmp_path / "short.mp4", "ffmpeg")
    assert "-xerror" in captured_cmds[1]


@requires_ffmpeg
def test_short_black_segments_under_quarter_sec_are_counted_in_black_ratio(
    tmp_path: Path,
) -> None:
    video = _make_video(tmp_path / "short_black.mp4", seconds=0.2, black=True)
    res = measure_video(video, FFMPEG or "ffmpeg", 0.2)
    assert "error" not in res
    assert res["black_ratio"] > 0.5


def test_verify_receipt_guards_malformed_json_paths_size_and_mtime(tmp_path: Path) -> None:
    list_path = tmp_path / "list.json"
    list_path.write_text("[]", encoding="utf-8")
    ok, problems = verify_receipt(list_path)
    assert ok is False and "object" in problems[0]

    artifact = tmp_path / "clip.mp4"
    artifact.write_bytes(b"hello")
    created_dt = datetime.now(UTC) - timedelta(seconds=10)
    receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "created_utc": created_dt.isoformat(),
        "artifact": {
            "path": "relative/clip.mp4",
            "bytes": 999,
            "sha256": media_qa.sha256_file(artifact),
        },
        "verdict": "PASS",
    }
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    rpath = write_receipt(receipt, tmp_path / "r.json")
    ok, problems = verify_receipt(rpath)
    assert ok is False
    assert any("absolute" in p for p in problems)

    # Fix path to absolute, touch artifact mtime newer than created_utc + 1s, wrong size
    os.utime(artifact, None)
    receipt["artifact"]["path"] = str(artifact.resolve())
    receipt["receipt_sha256"] = _canonical_sha256(receipt)
    write_receipt(receipt, rpath)
    ok, problems = verify_receipt(rpath, expected_artifact=tmp_path / "other.mp4")
    assert ok is False
    assert any("expected artifact" in p for p in problems)
    assert any("size mismatch" in p for p in problems)
    assert any("mtime_utc > created_utc" in p for p in problems)

    # Reject bool `bytes: True` even on a 1-byte artifact (in Python, True == 1)
    one_byte = tmp_path / "one.mp4"
    one_byte.write_bytes(b"x")
    bool_receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "created_utc": datetime.now(UTC).isoformat(),
        "artifact": {
            "path": str(one_byte.resolve()),
            "bytes": True,
            "sha256": media_qa.sha256_file(one_byte),
        },
        "verdict": "PASS",
    }
    bool_receipt["receipt_sha256"] = _canonical_sha256(bool_receipt)
    bool_path = write_receipt(bool_receipt, tmp_path / "bool.json")
    ok_bool, problems_bool = verify_receipt(bool_path)
    assert ok_bool is False
    assert any("size mismatch" in p for p in problems_bool)


async def test_runner_checkpoints_failed_on_media_qa_exception_and_requires_audio_for_tts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persiancraft.core.container import build_container
    from persiancraft.core.domain import AudioBlockSpec, JobStage, PluginKind
    from persiancraft.core.security import hash_password
    from persiancraft.core.settings import Settings
    from persiancraft.mcp_server import PersianCraftMcpToolset
    from persiancraft.pipeline import runner as runner_mod

    settings = Settings(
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
    container = build_container(settings)
    render_plugin: Any = container.registry.resolve(PluginKind.RENDER)

    def _render(_bundle: dict[str, Any], output_mp4: Path, **_kwargs: Any) -> dict[str, Any]:
        output_mp4.parent.mkdir(parents=True, exist_ok=True)
        output_mp4.write_bytes(b"fake-mp4")
        return {"output_mp4": str(output_mp4), "bytes": output_mp4.stat().st_size}

    monkeypatch.setattr(render_plugin, "execute_render_bundle", _render)
    monkeypatch.setattr(
        render_plugin, "healthcheck", lambda: {"ok": True, "live_render_ready": True}
    )
    monkeypatch.setattr(
        runner_mod, "_master_live_audio_for_render", lambda *_a, **_kw: (None, False)
    )

    seen_expect: list[MediaExpectations] = []

    def _exploding_qa(_path: Path, expect: MediaExpectations, **_kw: Any) -> dict[str, Any]:
        seen_expect.append(expect)
        raise RuntimeError("qa crashed")

    monkeypatch.setattr(runner_mod, "run_media_qa", _exploding_qa)

    def _synth(block: AudioBlockSpec) -> dict[str, Any]:
        return {
            "audio_bytes": b"fLaC\x00\x00\x00\x22" + f"blk-{block.block_index}".encode(),
            "alignment": {
                "characters": list("تست"),
                "character_start_times_seconds": [0.0, 0.1, 0.2],
                "character_end_times_seconds": [0.1, 0.2, 0.3],
            },
            "ext": "flac",
        }

    toolset = PersianCraftMcpToolset(container, synthesizer=_synth)
    try:
        video_md = (
            "---\ntitle: آزمون\nrequire_hero_approval: false\nfps: 30\n---\n"
            "## Beat b1 [hook]\n- display: سلام دنیا\n- duration_ms: 2000\n"
        )
        await toolset.project_create_or_update(video_md=video_md, project_id="qa_exc")
        res = await toolset.approve_and_render(
            "qa_exc", expected_max_credits=5000, execute_render=True
        )
        assert res["ok"] is False
        assert res["error"]["code"] == "media_qa_failed"
        assert seen_expect and seen_expect[0].require_audio is True
        step_row = container.db._fetch_one(
            "SELECT stage FROM job_steps WHERE step_key = ?", ("media_qa",)
        )
        assert step_row is not None and step_row["stage"] == JobStage.FAILED.value
    finally:
        await container.aclose()


async def test_render_multi_aspect_surfaces_media_qa_verdict(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persiancraft.core.container import build_container
    from persiancraft.core.domain import JobStage, PluginKind
    from persiancraft.core.security import hash_password
    from persiancraft.core.settings import Settings
    from persiancraft.mcp_server import PersianCraftMcpToolset

    settings = Settings(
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
    container = build_container(settings)
    render_plugin: Any = container.registry.resolve(PluginKind.RENDER)
    monkeypatch.setattr(
        render_plugin, "healthcheck", lambda: {"ok": True, "live_render_ready": True}
    )

    mp4_file = tmp_path / "out.mp4"
    mp4_file.write_bytes(b"mp4-content")

    class _FakeRunRes:
        def __init__(self, ratio: str) -> None:
            self.composition_graph = type(
                "G", (), {"width": 1080, "height": 1920}
            )()
            self.job_id = f"job_{ratio}"
            self.final_stage = JobStage.EXPORTED
            self.qa_passed = True
            self.blocks_total = 1
            self.blocks_cached = 1
            self.blocks_synthesized = 0
            self.credits_estimated = 0
            self.credits_spent = 0
            self.render_bundle = {
                "render_manifest": {
                    "executed": True,
                    "output_mp4": str(mp4_file),
                    "qa_receipt_path": str(tmp_path / "qa_receipt.json"),
                    "media_qa_verdict": "PASS",
                }
            }

    async def _fake_run(_pid: str, opts: Any, **_kw: Any) -> _FakeRunRes:
        return _FakeRunRes(opts.aspect_ratio)

    toolset = PersianCraftMcpToolset(container)
    monkeypatch.setattr(toolset.runner, "run", _fake_run)
    try:
        out = await toolset.render_multi_aspect(
            "p1", aspect_ratios=["9:16"], dry_run=False, execute_render=True, hero_approved=True
        )
        assert out["ok"] is True
        assert out["runs"][0]["media_qa_verdict"] == "PASS"
        assert out["runs"][0]["video_ready"] is True
    finally:
        await container.aclose()


async def test_runner_checkpoints_media_qa_pass_and_unverified_and_multi_aspect_credits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persiancraft.core.container import build_container
    from persiancraft.core.domain import AudioBlockSpec, JobStage, PluginKind
    from persiancraft.core.security import hash_password
    from persiancraft.core.settings import Settings
    from persiancraft.mcp_server import PersianCraftMcpToolset
    from persiancraft.pipeline import runner as runner_mod

    settings = Settings(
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
    container = build_container(settings)
    render_plugin: Any = container.registry.resolve(PluginKind.RENDER)

    def _render(_bundle: dict[str, Any], output_mp4: Path, **_kwargs: Any) -> dict[str, Any]:
        output_mp4.parent.mkdir(parents=True, exist_ok=True)
        output_mp4.write_bytes(b"fake-mp4")
        return {"output_mp4": str(output_mp4), "bytes": output_mp4.stat().st_size}

    monkeypatch.setattr(render_plugin, "execute_render_bundle", _render)
    monkeypatch.setattr(
        render_plugin, "healthcheck", lambda: {"ok": True, "live_render_ready": True}
    )
    monkeypatch.setattr(
        runner_mod, "_master_live_audio_for_render", lambda *_a, **_kw: (None, False)
    )

    verdict_box = {"verdict": "PASS"}

    def _stub_qa(path: Path, _expect: MediaExpectations, **_kw: Any) -> dict[str, Any]:
        v = verdict_box["verdict"]
        receipt: dict[str, Any] = {
            "schema": RECEIPT_SCHEMA,
            "created_utc": datetime.now(UTC).isoformat(),
            "artifact": {
                "path": str(path.resolve()),
                "bytes": path.stat().st_size,
                "sha256": media_qa.sha256_file(path),
            },
            "checks": [],
            "verdict": v,
            "failed_ids": ["audio_stream"] if v == "FAIL" else [],
            "warning_ids": [],
        }
        receipt["receipt_sha256"] = _canonical_sha256(receipt)
        return receipt

    monkeypatch.setattr(runner_mod, "run_media_qa", _stub_qa)

    def _synth(block: AudioBlockSpec) -> dict[str, Any]:
        return {
            "audio_bytes": b"fLaC\x00\x00\x00\x22" + f"blk-{block.block_index}".encode(),
            "alignment": {
                "characters": list("تست"),
                "character_start_times_seconds": [0.0, 0.1, 0.2],
                "character_end_times_seconds": [0.1, 0.2, 0.3],
            },
            "ext": "flac",
            "credits_spent": 42,
        }

    toolset = PersianCraftMcpToolset(container, synthesizer=_synth)
    try:
        video_md = (
            "---\ntitle: آزمون\nrequire_hero_approval: false\nfps: 30\n---\n"
            "## Beat b1 [hook]\n- display: سلام دنیا\n- duration_ms: 2000\n"
        )
        await toolset.project_create_or_update(video_md=video_md, project_id="qa_stages")

        # 1. PASS checkpoints media_qa -> QA_PASS
        ok_res = await toolset.approve_and_render(
            "qa_stages", expected_max_credits=5000, execute_render=True
        )
        assert ok_res["ok"] is True
        row_pass = container.db._fetch_one(
            "SELECT stage FROM job_steps WHERE step_key = ? ORDER BY updated_at DESC LIMIT 1",
            ("media_qa",),
        )
        assert row_pass is not None and row_pass["stage"] == JobStage.QA_PASS.value

        # 2. UNVERIFIED checkpoints media_qa -> RENDERED
        verdict_box["verdict"] = "UNVERIFIED"
        unv_res = await toolset.approve_and_render(
            "qa_stages", expected_max_credits=5000, execute_render=True
        )
        assert unv_res["ok"] is True and unv_res["video_ready"] is False
        row_unv = container.db._fetch_one(
            "SELECT stage FROM job_steps WHERE step_key = ? ORDER BY updated_at DESC LIMIT 1",
            ("media_qa",),
        )
        assert row_unv is not None and row_unv["stage"] == JobStage.RENDERED.value

        # 3. render_multi_aspect aggregates run_credits_spent on media_qa_failed without clobbering
        from persiancraft.pipeline.runner import PipelineExecutionError

        async def _fail_with_spend(_pid: str, opts: Any, **_kw: Any) -> Any:
            if opts.aspect_ratio == "9:16":
                return type(
                    "R",
                    (),
                    {
                        "composition_graph": type("G", (), {"width": 1080, "height": 1920})(),
                        "job_id": "j1",
                        "final_stage": JobStage.EXPORTED,
                        "qa_passed": True,
                        "blocks_total": 1,
                        "blocks_cached": 0,
                        "blocks_synthesized": 1,
                        "credits_estimated": 42,
                        "credits_spent": 42,
                        "render_bundle": {
                            "render_manifest": {
                                "executed": True,
                                "output_mp4": str(tmp_path / "x.mp4"),
                                "qa_receipt_path": str(tmp_path / "x.json"),
                                "media_qa_verdict": "PASS",
                            }
                        },
                    },
                )()
            raise PipelineExecutionError(
                "failed",
                status_code=422,
                code="media_qa_failed",
                details={"run_credits_spent": 17, "credits_spent": 0},
            )

        monkeypatch.setattr(toolset.runner, "run", _fail_with_spend)
        multi_err = await toolset.render_multi_aspect(
            "qa_stages",
            aspect_ratios=["9:16", "16:9"],
            dry_run=False,
            execute_render=True,
            hero_approved=True,
        )
        assert multi_err["ok"] is False
        assert multi_err["error"]["details"]["credits_spent"] == 59
    finally:
        await container.aclose()


@requires_ffmpeg
def test_trailing_black_tail_vs_final_nonblack_frame(tmp_path: Path) -> None:
    assert FFMPEG is not None
    # (a) 6s @ 30fps: 5s testsrc2 + 1.0s (30 frames) trailing black -> black_longest_s >= 1.0 (FAIL)
    tail_black = tmp_path / "tail_black.mp4"
    subprocess.run(  # noqa: S603
        [
            FFMPEG, "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc2=s=320x568:r=30:d=5",
            "-f", "lavfi", "-i", "color=c=black:s=320x568:r=30:d=1",
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(tail_black),
        ],
        check=True,
        timeout=60,
    )
    res_fail = run_media_qa(tail_black, _expect(duration_s=6.0, require_audio=False))
    assert res_fail["verdict"] == "FAIL"
    assert "black_longest_s" in res_fail["failed_ids"]
    assert _check(res_fail, "black_longest_s")["value"] >= 1.0

    # (b) 2s @ 30fps: 29 black frames (0.967s) followed by white frames (ends non-black) -> < 1.0s
    short_tail = tmp_path / "short_tail.mp4"
    subprocess.run(  # noqa: S603
        [
            FFMPEG, "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=c=black:s=320x568:r=30:d=0.96",
            "-f", "lavfi", "-i", "color=c=white:s=320x568:r=30:d=1.04",
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(short_tail),
        ],
        check=True,
        timeout=60,
    )
    meas = measure_video(short_tail, FFMPEG, 2.0)
    assert "error" not in meas
    assert meas["black_longest_s"] < 1.0
    assert meas["black_ratio"] <= 1.0


def test_verify_receipt_handles_invalid_utf8_max_timestamp_and_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad_utf8 = tmp_path / "bad_utf8.json"
    bad_utf8.write_bytes(b"\xff")
    ok_utf8, problems_utf8 = verify_receipt(bad_utf8)
    assert ok_utf8 is False and problems_utf8[0].startswith("unreadable receipt:")

    artifact = tmp_path / "clip.mp4"
    artifact.write_bytes(b"hello")
    max_ts_receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "created_utc": "9999-12-31T23:59:59+00:00",
        "artifact": {
            "path": str(artifact.resolve()),
            "bytes": artifact.stat().st_size,
            "sha256": media_qa.sha256_file(artifact),
        },
        "verdict": "PASS",
    }
    max_ts_receipt["receipt_sha256"] = "tampered"
    max_ts_path = write_receipt(max_ts_receipt, tmp_path / "max_ts.json")
    ok_ts, problems_ts = verify_receipt(max_ts_path)
    assert ok_ts is False
    assert any("receipt_sha256 mismatch" in p for p in problems_ts)

    orig_open = media_qa.os.open
    target_art = str(artifact.resolve())

    def _deny_artifact_open(path: Any, flags: int, *args: Any, **kwargs: Any) -> int:
        if str(path) == target_art:
            raise PermissionError("denied")
        return orig_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(media_qa.os, "open", _deny_artifact_open)
    ok_perm, problems_perm = verify_receipt(max_ts_path)
    assert ok_perm is False
    assert any("unreadable artifact" in p for p in problems_perm)


async def test_runner_replaces_stale_finalize_checkpoint_on_same_job_rerun(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from persiancraft.core.container import build_container
    from persiancraft.core.domain import AudioBlockSpec, JobStage, PluginKind
    from persiancraft.core.security import hash_password
    from persiancraft.core.settings import Settings
    from persiancraft.mcp_server import PersianCraftMcpToolset
    from persiancraft.pipeline import runner as runner_mod
    from persiancraft.pipeline.runner import PipelineExecutionError, PipelineRunOptions

    settings = Settings(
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
    container = build_container(settings)
    render_plugin: Any = container.registry.resolve(PluginKind.RENDER)

    def _render(_bundle: dict[str, Any], output_mp4: Path, **_kwargs: Any) -> dict[str, Any]:
        output_mp4.parent.mkdir(parents=True, exist_ok=True)
        output_mp4.write_bytes(b"fake-mp4")
        return {"output_mp4": str(output_mp4), "bytes": output_mp4.stat().st_size}

    monkeypatch.setattr(render_plugin, "execute_render_bundle", _render)
    monkeypatch.setattr(
        render_plugin, "healthcheck", lambda: {"ok": True, "live_render_ready": True}
    )
    monkeypatch.setattr(
        runner_mod, "_master_live_audio_for_render", lambda *_a, **_kw: (None, False)
    )

    state = {"verdict": "PASS"}

    def _stub_qa(path: Path, _expect: MediaExpectations, **_kw: Any) -> dict[str, Any]:
        v = state["verdict"]
        receipt: dict[str, Any] = {
            "schema": RECEIPT_SCHEMA,
            "created_utc": datetime.now(UTC).isoformat(),
            "artifact": {
                "path": str(path.resolve()),
                "bytes": path.stat().st_size,
                "sha256": media_qa.sha256_file(path),
            },
            "checks": [],
            "verdict": v,
            "failed_ids": ["black_longest_s"] if v == "FAIL" else [],
            "warning_ids": [],
        }
        receipt["receipt_sha256"] = _canonical_sha256(receipt)
        return receipt

    monkeypatch.setattr(runner_mod, "run_media_qa", _stub_qa)

    def _synth(block: AudioBlockSpec) -> dict[str, Any]:
        return {
            "audio_bytes": b"fLaC\x00\x00\x00\x22" + f"blk-{block.block_index}".encode(),
            "alignment": {
                "characters": list("تست"),
                "character_start_times_seconds": [0.0, 0.1, 0.2],
                "character_end_times_seconds": [0.1, 0.2, 0.3],
            },
            "ext": "flac",
        }

    toolset = PersianCraftMcpToolset(container, synthesizer=_synth)
    try:
        video_md = (
            "---\ntitle: آزمون\nrequire_hero_approval: false\nfps: 30\n---\n"
            "## Beat b1 [hook]\n- display: سلام دنیا\n- duration_ms: 2000\n"
        )
        await toolset.project_create_or_update(video_md=video_md, project_id="qa_rerun")
        opts = PipelineRunOptions(
            dry_run=False,
            execute_render=True,
            expected_max_credits=5000,
            hero_approved=True,
            job_id="fixed_job_id",
        )
        # Run 1: PASS -> finalize: EXPORTED
        await toolset.runner.run("qa_rerun", opts, synthesizer=_synth)
        row1 = container.db._fetch_one(
            "SELECT stage FROM job_steps WHERE job_id = ? AND step_key = ?",
            ("fixed_job_id", "finalize"),
        )
        assert row1 is not None and row1["stage"] == JobStage.EXPORTED.value

        # Run 2: FAIL -> finalize: FAILED and disclosure not rewritten
        disclosure_calls = 0
        orig_finalize = container.db.finalize_live_export_with_disclosure

        def _spy_finalize(*args: Any, **kwargs: Any) -> Any:
            nonlocal disclosure_calls
            disclosure_calls += 1
            return orig_finalize(*args, **kwargs)

        monkeypatch.setattr(container.db, "finalize_live_export_with_disclosure", _spy_finalize)
        state["verdict"] = "FAIL"
        with pytest.raises(PipelineExecutionError) as exc_info:
            await toolset.runner.run("qa_rerun", opts, synthesizer=_synth)
        assert exc_info.value.code == "media_qa_failed"
        assert disclosure_calls == 0
        row2 = container.db._fetch_one(
            "SELECT stage FROM job_steps WHERE job_id = ? AND step_key = ?",
            ("fixed_job_id", "finalize"),
        )
        assert row2 is not None and row2["stage"] == JobStage.FAILED.value

        # Run 3: PASS -> finalize returns to EXPORTED
        state["verdict"] = "PASS"
        await toolset.runner.run("qa_rerun", opts, synthesizer=_synth)
        assert disclosure_calls == 1
        row3 = container.db._fetch_one(
            "SELECT stage FROM job_steps WHERE job_id = ? AND step_key = ?",
            ("fixed_job_id", "finalize"),
        )
        assert row3 is not None and row3["stage"] == JobStage.EXPORTED.value

        # (g) Exception-path rerun after initial PASS replaces finalize: EXPORTED -> FAILED
        state["verdict"] = "BOOM"

        def _boom_qa(_path: Path, _expect: MediaExpectations, **_kw: Any) -> dict[str, Any]:
            if state["verdict"] == "BOOM":
                raise RuntimeError("boom during qa")
            return _stub_qa(_path, _expect, **_kw)

        monkeypatch.setattr(runner_mod, "run_media_qa", _boom_qa)
        with pytest.raises(PipelineExecutionError) as exc_boom:
            await toolset.runner.run("qa_rerun", opts, synthesizer=_synth)
        assert exc_boom.value.code == "media_qa_failed"
        assert disclosure_calls == 1
        row4 = container.db._fetch_one(
            "SELECT stage FROM job_steps WHERE job_id = ? AND step_key = ?",
            ("fixed_job_id", "finalize"),
        )
        assert row4 is not None and row4["stage"] == JobStage.FAILED.value
    finally:
        await container.aclose()


def test_video_duration_used_for_black_ratio_and_zero_byte_fails_verifiable_and_symlink_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # (a) Longer container/audio duration vs 6s video stream -> black_ratio uses video_duration_s
    dummy = tmp_path / "mismatched.mp4"
    dummy.write_bytes(b"mp4")
    probe_payload = {
        "streams": [
            {
                "codec_type": "video",
                "width": 1080,
                "height": 1920,
                "avg_frame_rate": "30/1",
                "duration": "6.0",
            },
            {"codec_type": "audio", "codec_name": "aac", "sample_rate": 48000, "channels": 2},
        ],
        "format": {"duration": "12.0"},
    }
    monkeypatch.setattr(
        media_qa,
        "_run",
        lambda _cmd: subprocess.CompletedProcess([], 0, json.dumps(probe_payload), ""),
    )
    probed = probe_media(dummy, "ffprobe")
    assert probed["duration_s"] == 12.0
    assert probed["video_duration_s"] == 6.0

    seen_durations: list[float] = []

    def _fake_measure_video(
        _p: Path, _bin: str, dur: float, *, start_s: float = 0.0
    ) -> dict[str, Any]:
        seen_durations.append(dur)
        return {"black_longest_s": 0.0, "black_ratio": 0.0, "freeze_longest_s": 0.0}

    monkeypatch.setattr(media_qa, "measure_video", _fake_measure_video)
    monkeypatch.setattr(media_qa, "probe_media", lambda _p, _b: probed)
    monkeypatch.setattr(media_qa.shutil, "which", lambda name: f"/usr/bin/{name}")
    mismatched_receipt = run_media_qa(
        dummy, MediaExpectations(1080, 1920, 30.0, 12.0, target_lufs=None)
    )
    assert seen_durations == [6.0]
    assert mismatched_receipt["verdict"] == "FAIL"
    assert "video_duration_s" in mismatched_receipt["failed_ids"]

    # (c) Zero-byte existing file -> verdict == FAIL (even without ffmpeg/ffprobe) and verifies
    zero = tmp_path / "empty.mp4"
    zero.write_bytes(b"")
    monkeypatch.setattr(media_qa.shutil, "which", lambda _name: None)
    zero_receipt = run_media_qa(zero, _expect(), ffmpeg_bin=None, ffprobe_bin=None)
    assert zero_receipt["verdict"] == "FAIL"
    assert zero_receipt["failed_ids"] == ["file_exists"]
    assert zero_receipt["artifact"]["bytes"] == 0
    assert len(zero_receipt["artifact"]["sha256"]) == 64
    zero_path = write_receipt(zero_receipt, tmp_path / "zero.qa_receipt.json")
    assert verify_receipt(zero_path) == (False, ["receipt verdict is not PASS (got 'FAIL')"])

    # (b) Symlink self-loop handled cleanly by verify_receipt with expected_artifact
    loop = tmp_path / "loop.mp4"
    loop.symlink_to(loop)
    loop_receipt: dict[str, Any] = {
        "schema": RECEIPT_SCHEMA,
        "created_utc": datetime.now(UTC).isoformat(),
        "artifact": {"path": str(loop), "bytes": 1, "sha256": "abc"},
        "verdict": "PASS",
    }
    loop_receipt["receipt_sha256"] = _canonical_sha256(loop_receipt)
    loop_rpath = write_receipt(loop_receipt, tmp_path / "loop.json")
    ok_loop, problems_loop = verify_receipt(loop_rpath, expected_artifact=dummy)
    assert ok_loop is False
    assert any("artifact missing" in p or "unreadable artifact" in p for p in problems_loop)

    def _raise_runtime_loop(_self: Path) -> Path:
        raise RuntimeError("Symlink loop")

    monkeypatch.setattr(Path, "resolve", _raise_runtime_loop)
    ok_rt, problems_rt = verify_receipt(loop_rpath, expected_artifact=dummy)
    assert ok_rt is False
    assert any("unreadable artifact" in p for p in problems_rt)


async def test_runner_concurrency_guard_render_checkpoint_and_finalize_error_resilience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio

    from persiancraft.core.container import build_container
    from persiancraft.core.domain import AudioBlockSpec, JobStage, PluginKind
    from persiancraft.core.security import hash_password
    from persiancraft.core.settings import Settings
    from persiancraft.mcp_server import PersianCraftMcpToolset
    from persiancraft.pipeline import runner as runner_mod
    from persiancraft.pipeline.runner import PipelineExecutionError, PipelineRunOptions

    settings = Settings(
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
    container = build_container(settings)
    render_plugin: Any = container.registry.resolve(PluginKind.RENDER)
    attempt = {"n": 0}

    def _render(_bundle: dict[str, Any], output_mp4: Path, **_kwargs: Any) -> dict[str, Any]:
        attempt["n"] += 1
        target = output_mp4.parent / f"attempt_{attempt['n']}.mp4"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(f"mp4-{attempt['n']}".encode())
        return {"output_mp4": str(target), "bytes": target.stat().st_size}

    monkeypatch.setattr(render_plugin, "execute_render_bundle", _render)
    monkeypatch.setattr(
        render_plugin, "healthcheck", lambda: {"ok": True, "live_render_ready": True}
    )
    monkeypatch.setattr(
        runner_mod, "_master_live_audio_for_render", lambda *_a, **_kw: (None, False)
    )

    def _synth(block: AudioBlockSpec) -> dict[str, Any]:
        return {
            "audio_bytes": b"fLaC\x00\x00\x00\x22" + f"blk-{block.block_index}".encode(),
            "alignment": {
                "characters": list("تست"),
                "character_start_times_seconds": [0.0, 0.1, 0.2],
                "character_end_times_seconds": [0.1, 0.2, 0.3],
            },
            "ext": "flac",
            "credits_spent": 11,
        }

    toolset = PersianCraftMcpToolset(container, synthesizer=_synth)
    try:
        video_md = (
            "---\ntitle: آزمون\nrequire_hero_approval: false\nfps: 30\n---\n"
            "## Beat b1 [hook]\n- display: سلام دنیا\n- duration_ms: 2000\n"
        )
        await toolset.project_create_or_update(video_md=video_md, project_id="qa_cr3")
        opts = PipelineRunOptions(
            dry_run=False,
            execute_render=True,
            expected_max_credits=5000,
            hero_approved=True,
            job_id="cr3_job",
        )

        # (d) + (f) Finalize checkpoint write failure still raises media_qa_failed with
        # run_credits_spent, and render checkpoint already recorded current attempt's MP4
        def _fail_qa(path: Path, _expect: MediaExpectations, **_kw: Any) -> dict[str, Any]:
            return {
                "schema": RECEIPT_SCHEMA,
                "created_utc": datetime.now(UTC).isoformat(),
                "artifact": {
                    "path": str(path.resolve()),
                    "bytes": path.stat().st_size,
                    "sha256": media_qa.sha256_file(path),
                },
                "checks": [],
                "verdict": "FAIL",
                "failed_ids": ["black_longest_s"],
                "warning_ids": [],
                "receipt_sha256": "deadbeef",
            }

        monkeypatch.setattr(runner_mod, "run_media_qa", _fail_qa)
        orig_checkpoint = toolset.runner._checkpoint_stage

        async def _flaky_checkpoint(
            ctx: Any, step_key: str, stage: JobStage, event_type: str, payload: dict[str, Any]
        ) -> None:
            if step_key == "finalize" and stage == JobStage.FAILED:
                raise OSError("sqlite locked")
            await orig_checkpoint(ctx, step_key, stage, event_type, payload)

        monkeypatch.setattr(toolset.runner, "_checkpoint_stage", _flaky_checkpoint)
        with pytest.raises(PipelineExecutionError) as exc_fail:
            await toolset.runner.run("qa_cr3", opts, synthesizer=_synth)
        assert exc_fail.value.code == "media_qa_failed"
        assert exc_fail.value.details["run_credits_spent"] == 11

        render_row = container.db._fetch_one(
            "SELECT payload_json FROM job_steps WHERE job_id = ? AND step_key = ?",
            ("cr3_job", "render"),
        )
        assert render_row is not None
        render_payload = json.loads(render_row["payload_json"])
        assert render_payload["output_mp4"].endswith("attempt_1.mp4")

        # (e) Concurrent runner.run() with same job_id raises job_already_running (409)
        monkeypatch.setattr(toolset.runner, "_checkpoint_stage", orig_checkpoint)
        orig_preflight = toolset.runner._run_lint_and_preflight_phase
        entered = asyncio.Event()
        release = asyncio.Event()

        async def _blocking_preflight(ctx: Any) -> Any:
            entered.set()
            await release.wait()
            raise RuntimeError("stop")

        monkeypatch.setattr(toolset.runner, "_run_lint_and_preflight_phase", _blocking_preflight)
        first_task = asyncio.create_task(toolset.runner.run("qa_cr3", opts))
        await entered.wait()
        with pytest.raises(PipelineExecutionError) as exc_conc:
            await toolset.runner.run("qa_cr3", opts)
        assert exc_conc.value.code == "job_already_running"
        assert exc_conc.value.status_code == 409
        release.set()
        with pytest.raises(RuntimeError, match="stop"):
            await first_task
        monkeypatch.setattr(toolset.runner, "_run_lint_and_preflight_phase", orig_preflight)

        # DB error on early render or media_qa checkpoint does not skip run_media_qa or
        # mask media_qa_failed + run_credits_spent
        qa_calls = {"count": 0}

        def _fail_qa_counting(
            path: Path, _expect: MediaExpectations, **_kw: Any
        ) -> dict[str, Any]:
            qa_calls["count"] += 1
            return _fail_qa(path, _expect, **_kw)

        monkeypatch.setattr(runner_mod, "run_media_qa", _fail_qa_counting)

        async def _broken_early_and_media_qa_cp(
            ctx: Any, step_key: str, stage: JobStage, event_type: str, payload: dict[str, Any]
        ) -> None:
            if step_key in ("render", "media_qa"):
                raise OSError("db locked on render/media_qa")
            await orig_checkpoint(ctx, step_key, stage, event_type, payload)

        monkeypatch.setattr(
            toolset.runner, "_checkpoint_stage", _broken_early_and_media_qa_cp
        )
        with pytest.raises(PipelineExecutionError) as exc_db_err:
            await toolset.runner.run("qa_cr3", opts, synthesizer=_synth)
        assert qa_calls["count"] == 1
        assert exc_db_err.value.code == "media_qa_failed"
        assert exc_db_err.value.details["run_credits_spent"] == 0
    finally:
        await container.aclose()


def test_probe_fps_uses_video_duration_and_measure_video_respects_start_s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dummy = tmp_path / "delayed.mp4"
    dummy.write_bytes(b"mp4")
    probe_payload = {
        "streams": [
            {
                "codec_type": "video",
                "width": 1080,
                "height": 1920,
                "avg_frame_rate": "0/0",
                "r_frame_rate": "90000/1",
                "nb_frames": "180",
                "duration": "6.0",
                "start_time": "2.0",
            },
            {"codec_type": "audio", "codec_name": "aac", "sample_rate": 48000, "channels": 2},
        ],
        "format": {"duration": "12.0"},
    }
    monkeypatch.setattr(
        media_qa,
        "_run",
        lambda _cmd: subprocess.CompletedProcess([], 0, json.dumps(probe_payload), ""),
    )
    probed = probe_media(dummy, "ffprobe")
    assert probed["fps"] == 30.0
    assert probed["video_duration_s"] == 6.0
    assert probed["video_start_s"] == 2.0

    # Delayed stream [2.0, 8.0]: black at [6.5, 8.2] clips to [6.5, 8.0] = 1.5s;
    # trailing freeze starting at 7.0 extends to 8.0 = 1.0s
    stderr = "black_start: 6.5 black_end: 8.2\nfreeze_start: 7.0\n"
    monkeypatch.setattr(
        media_qa,
        "_run",
        lambda _cmd: subprocess.CompletedProcess([], 0, "", stderr),
    )
    meas = measure_video(dummy, "ffmpeg", 6.0, start_s=2.0)
    assert meas["black_longest_s"] == 1.5
    assert meas["black_ratio"] == 0.25
    assert meas["freeze_longest_s"] == 1.0


@requires_ffmpeg
def test_master_live_audio_pads_short_narration_and_cdp_pipe_adds_apad(
    tmp_path: Path,
) -> None:
    import wave

    from persiancraft.core.domain import BeatSpec, ProjectMeta, ProjectSpecV1
    from persiancraft.pipeline.runner import _master_live_audio_for_render
    from persiancraft.providers.audio.master import FfmpegTwoPassAudioMaster

    short_wav = tmp_path / "short.wav"
    sr = 48000
    with wave.open(str(short_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * int(sr * 1.5))

    spec = ProjectSpecV1(
        project_meta=ProjectMeta(id="pad_test", title="آزمون"),
        beats=[
            BeatSpec(
                id="b1",
                index=0,
                is_hook=True,
                display_text="سلام",
                tts_text="سلام",
                target_duration_ms=6000,
            )
        ],
    )
    master_out = tmp_path / "render" / "master.m4a"
    out_path, copy_ok = _master_live_audio_for_render(
        spec,
        [{"audio_path": str(short_wav)}],
        FfmpegTwoPassAudioMaster(),
        [],
        tmp_path / "render",
        master_out,
        min_duration_s=6.0,
    )
    assert out_path == master_out
    assert copy_ok is True
    ffprobe_bin = shutil.which("ffprobe")
    assert ffprobe_bin is not None
    dur_res = subprocess.run(  # noqa: S603
        [
            ffprobe_bin, "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(master_out),
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    assert float(dur_res.stdout.strip()) >= 5.95

    node_bin = shutil.which("node")
    if node_bin is not None:
        cdp_path = Path(__file__).resolve().parents[1] / "renderer" / "engine" / "cdp_pipe.mjs"
        cdp_url = cdp_path.as_uri()
        js = f"""
import assert from "node:assert/strict";
import {{ buildFfmpegArgs }} from {json.dumps(cdp_url)};
const withAudio = buildFfmpegArgs({{
  width: 1080, height: 1920, fps: 30, profile: "6gb_studio",
  audioPath: "/tmp/a.wav", audioCopyVerified: false, outputPath: "/tmp/out.mp4",
}});
assert.equal(withAudio[withAudio.indexOf("-af") + 1], "aresample=async=1:first_pts=0,apad");
const noAudio = buildFfmpegArgs({{
  width: 1080, height: 1920, fps: 30, profile: "6gb_studio",
  audioPath: null, audioCopyVerified: false, outputPath: "/tmp/out.mp4",
}});
assert.equal(noAudio[noAudio.indexOf("-af") + 1], "aresample=async=1:first_pts=0");
"""
        proc = subprocess.run(  # noqa: S603
            [node_bin, "--input-type=module", "-e", js],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        assert proc.returncode == 0, proc.stderr


@requires_ffmpeg
def test_wave5_single_pass_audio_qa_and_precomputed_sha256_tamper_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Wave 5: single-pass silencedetect->ebur128 + precomputed_sha256 without weakening Gate 4."""
    from persiancraft.pipeline.media_qa import measure_audio_qa, sha256_file

    video = _make_video(tmp_path / "single_pass.mp4", seconds=2.0, audio_filter="volume=+8dB")

    # 1. Verify run_media_qa invokes ONLY ONE audio FFmpeg command with silencedetect BEFORE ebur128
    audio_cmds: list[list[str]] = []
    orig_run = media_qa._run

    def _spy_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if "-vn" in cmd and "-af" in cmd:
            audio_cmds.append(list(cmd))
        return orig_run(cmd, **kwargs)

    monkeypatch.setattr(media_qa, "_run", _spy_run)
    receipt = run_media_qa(video, _expect(duration_s=2.0, target_lufs=-14.0))
    assert receipt["verdict"] == "PASS", receipt["checks"]
    assert len(audio_cmds) == 1, f"Expected 1 fused audio pass, got {len(audio_cmds)}"
    af_val = audio_cmds[0][audio_cmds[0].index("-af") + 1]
    assert "silencedetect=" in af_val and "ebur128=peak=true" in af_val
    assert af_val.index("silencedetect=") < af_val.index("ebur128=peak=true")

    # Direct measure_audio_qa returns both silence and loudness fields
    direct_res = measure_audio_qa(video, shutil.which("ffmpeg") or "ffmpeg")
    assert "silence_longest_s" in direct_res and "lufs_i" in direct_res
    assert direct_res["true_peak_dbtp"] is not None

    # 2. precomputed_sha256 skips redundant disk hash ONLY in run_media_qa; verify_receipt ALWAYS
    #    recomputes _sha256_fd over the O_NOFOLLOW descriptor from disk (zero bypass!).
    expected_sha = sha256_file(video)
    sha_calls = {"file": 0, "fd": 0}
    orig_sha_file = media_qa.sha256_file
    orig_sha_fd = media_qa._sha256_fd

    def _spy_sha_file(p: Path) -> str:
        sha_calls["file"] += 1
        return orig_sha_file(p)

    def _spy_sha_fd(fd: int) -> str:
        sha_calls["fd"] += 1
        return orig_sha_fd(fd)

    monkeypatch.setattr(media_qa, "sha256_file", _spy_sha_file)
    monkeypatch.setattr(media_qa, "_sha256_fd", _spy_sha_fd)

    rec_pre = run_media_qa(video, _expect(duration_s=2.0), precomputed_sha256=expected_sha)
    assert sha_calls["file"] == 0
    assert rec_pre["artifact"]["sha256"] == expected_sha
    rpath = write_receipt(rec_pre, tmp_path / "pre_receipt.json")

    # verify_receipt MUST NOT accept precomputed_sha256 at all (B4)
    with pytest.raises(TypeError):
        verify_receipt(  # type: ignore[call-arg]
            rpath, expected_artifact=video, precomputed_sha256=expected_sha
        )

    # verify_receipt unconditionally re-hashes the O_NOFOLLOW descriptor from disk!
    ok_valid, probs_valid = verify_receipt(rpath, expected_artifact=video)
    assert (ok_valid, probs_valid) == (True, [])
    assert sha_calls["fd"] == 1

    # In-place tamper keeping EXACT same byte size AND restoring original mtime via os.utime()
    # MUST still be caught unconditionally by verify_receipt!
    orig_stat = video.stat()
    raw = bytearray(video.read_bytes())
    raw[-1] ^= 0xFF
    video.write_bytes(bytes(raw))
    os.utime(video, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
    tampered_stat = video.stat()
    assert tampered_stat.st_size == orig_stat.st_size
    assert tampered_stat.st_mtime_ns == orig_stat.st_mtime_ns

    ok_tamper, probs_tamper = verify_receipt(rpath, expected_artifact=video)
    assert ok_tamper is False
    assert any("sha256 mismatch" in p for p in probs_tamper), probs_tamper
    assert sha_calls["fd"] == 2

    # Invalid precomputed_sha256 rejected fail-closed in run_media_qa
    with pytest.raises(ValueError, match="precomputed_sha256"):
        run_media_qa(video, _expect(duration_s=2.0), precomputed_sha256="not-a-hex-digest")

