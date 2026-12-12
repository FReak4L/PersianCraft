"""Post-render media QA: real ffmpeg measurements and a tamper-evident receipt."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from persiancraft.pipeline.media_qa import (
    RECEIPT_SCHEMA,
    MediaExpectations,
    run_media_qa,
    verify_receipt,
    write_receipt,
)

FFMPEG = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(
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
    cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-shortest"]
    if audio is not None:
        cmd += ["-c:a", "aac", "-b:a", "96k"]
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


def test_good_render_passes_and_receipt_verifies(tmp_path: Path) -> None:
    video = _make_video(tmp_path / "ok.mp4")
    receipt = run_media_qa(video, _expect(), spec_sha256="abc", tool_version="t")
    assert receipt["schema"] == RECEIPT_SCHEMA
    assert receipt["verdict"] == "PASS", receipt["checks"]
    assert receipt["probe"]["width"] == 320
    assert len(receipt["artifact"]["sha256"]) == 64
    path = write_receipt(receipt, tmp_path / "ok.qa_receipt.json")
    assert verify_receipt(path) == (True, [])


def test_wrong_size_and_duration_fail(tmp_path: Path) -> None:
    video = _make_video(tmp_path / "small.mp4")
    receipt = run_media_qa(video, _expect(width=1080, height=1920, duration_s=10.0))
    assert receipt["verdict"] == "FAIL"
    assert {"dims", "duration_s"} <= set(receipt["failed_ids"])


def test_black_video_fails(tmp_path: Path) -> None:
    video = _make_video(tmp_path / "black.mp4", black=True)
    receipt = run_media_qa(video, _expect())
    assert receipt["verdict"] == "FAIL"
    assert "black_longest_s" in receipt["failed_ids"]


def test_missing_audio_fails_when_required(tmp_path: Path) -> None:
    video = _make_video(tmp_path / "silent.mp4", audio=None)
    receipt = run_media_qa(video, _expect())
    assert "audio_stream" in receipt["failed_ids"]
    relaxed = run_media_qa(video, _expect(require_audio=False))
    assert relaxed["verdict"] == "PASS"


def test_loudness_is_measured_against_target(tmp_path: Path) -> None:
    video = _make_video(tmp_path / "loud.mp4")
    receipt = run_media_qa(video, _expect(target_lufs=-40.0))
    lufs = _check(receipt, "lufs_i")
    assert isinstance(lufs["value"], float)
    assert lufs["pass"] is False
    assert "lufs_i" in receipt["failed_ids"]


def test_unreadable_or_missing_file_fails(tmp_path: Path) -> None:
    fake = tmp_path / "fake.mp4"
    fake.write_bytes(b"not really an mp4")
    assert run_media_qa(fake, _expect())["failed_ids"] == ["readable"]
    assert run_media_qa(tmp_path / "nope.mp4", _expect())["failed_ids"] == ["file_exists"]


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
    from typing import Any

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


async def test_mcp_live_render_with_wrong_length_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    res = await _mcp_live_run(tmp_path, monkeypatch, seconds=8.0)
    assert res["ok"] is False
    assert res["error"]["code"] == "media_qa_failed"
    assert "duration_s" in res["error"]["details"]["media_qa_failed_ids"]
    assert res["error"]["details"]["hint"]
    receipt_path = Path(res["error"]["details"]["qa_receipt_path"])
    assert verify_receipt(receipt_path) == (True, [])


async def test_mcp_good_render_is_video_ready_with_verifiable_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    res = await _mcp_live_run(tmp_path, monkeypatch, seconds=2.0)
    assert res["ok"] is True, res.get("error")
    assert res["media_qa_verdict"] == "PASS"
    assert res["video_ready"] is True
    assert verify_receipt(Path(res["qa_receipt_path"])) == (True, [])
